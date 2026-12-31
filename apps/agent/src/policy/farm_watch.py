"""Which farms nobody works on, judged over a while.

A farmer leaves the farm to bring the food away, and other villagers walk over it, so one
view says little: on 2026-12-29 the number of free farms went from 0 to 4 and back within a
second. The agent chose a new farm because none was free, and refused to place it a moment
later because one was. So a farm is free only once villagers were seldom on it for a while.

Other things can look like a farm: on 2026-12-31 bare trees in the snow did, from the first
second on. Nobody was ever on them, so they counted as a free farm, and no real one was built
for 5 minutes. So a farm is free only where villagers worked before, on it or beside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..placement_rules import TownPlace

# A farm is 3 tiles wide; its detected middle moves less than this between two views.
_SAME_FARM_TILES = 0.8
# Only the looks of the last seconds count, one a second at most: the camera can stay at
# the farms for many views in a row.
_WINDOW_SECONDS = 45.0
_SECONDS_BETWEEN_LOOKS = 1.0
# This many looks over this long say something. In 48 frames of one game a villager was on
# each worked farm in at least half of its looks.
_LEAST_LOOKS = 4
_LEAST_SECONDS = 15.0
# With a villager on it in at most this share of the looks nobody works there, and from
# the other share on somebody does.
_LEFT_ALONE_SHARE = 0.25
_WORKED_SHARE = 0.5
# The next farm lies this far away. Farms side by side are often detected as one, whose
# middle lies between them.
_NEXT_FARM_TILES = 3.0
# A villager sent to a farm is there after this long.
_WALK_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class FarmLook:
    """One farm in one view."""

    place: TownPlace
    # Whether a villager was on it.
    worked: bool


@dataclass(frozen=True, slots=True)
class _TimedLook:
    at: float
    worked: bool


@dataclass(frozen=True, slots=True)
class _Farm:
    place: TownPlace
    # The looks of the last seconds, the newest last.
    looks: tuple[_TimedLook, ...]
    # Until when a villager is on the way to it.
    awaits_until: float = -math.inf

    def is_at(self, place: TownPlace) -> bool:
        return math.dist(self.place, place) <= _SAME_FARM_TILES

    def is_at_or_beside(self, place: TownPlace) -> bool:
        return math.dist(self.place, place) <= _NEXT_FARM_TILES

    def seen(self, look: _TimedLook) -> _Farm:
        if look.at - self.looks[-1].at < _SECONDS_BETWEEN_LOOKS:
            return self
        return replace(self, looks=(*self._looks_since(look.at - _WINDOW_SECONDS), look))

    def is_known(self, now: float) -> bool:
        return bool(self._looks_since(now - _WINDOW_SECONDS))

    def is_left_alone(self, now: float) -> bool:
        """Whether villagers were seldom on it, and none is on the way."""
        share = self._worked_share(now)
        return now >= self.awaits_until and share is not None and share <= _LEFT_ALONE_SHARE

    def has_farmer(self, now: float) -> bool:
        share = self._worked_share(now)
        return share is not None and share >= _WORKED_SHARE

    def _worked_share(self, now: float) -> float | None:
        """In what part of the last looks a villager was on it; None if they say too little."""
        looks = self._looks_since(now - _WINDOW_SECONDS)
        if len(looks) < _LEAST_LOOKS or looks[-1].at - looks[0].at < _LEAST_SECONDS:
            return None
        return sum(look.worked for look in looks) / len(looks)

    def _looks_since(self, start: float) -> tuple[_TimedLook, ...]:
        return tuple(look for look in self.looks if look.at >= start)


@dataclass(slots=True)
class FarmWatch:
    """The farms around the Town Center and the last looks at each."""

    _farms: tuple[_Farm, ...] = ()
    # Where a farmer was seen at work in this game.
    _worked_places: tuple[TownPlace, ...] = ()

    def observe(self, looks: Sequence[FarmLook], at: float) -> None:
        """Take in the farms of one view."""
        self._farms = tuple(farm for farm in self._farms if farm.is_known(at))
        for look in looks:
            self._note_look(look.place, _TimedLook(at, look.worked))
        self._note_farmers(at)

    def _note_look(self, place: TownPlace, look: _TimedLook) -> None:
        if not any(farm.is_at(place) for farm in self._farms):
            self._farms = (*self._farms, _Farm(place, (look,)))
            return
        self._farms = tuple(farm.seen(look) if farm.is_at(place) else farm for farm in self._farms)

    def _note_farmers(self, at: float) -> None:
        """Remember where a farmer works, each place once."""
        known = self._worked_places
        new = tuple(
            farm.place
            for farm in self._farms
            if farm.has_farmer(at) and not any(farm.is_at(place) for place in known)
        )
        self._worked_places = known + new

    def note_farmer_sent(self, place: TownPlace, at: float) -> None:
        """A villager is on the way to the farm at `place`, so it is not free any more."""
        self._farms = tuple(
            replace(farm, awaits_until=at + _WALK_SECONDS) if farm.is_at(place) else farm
            for farm in self._farms
        )

    def is_free(self, place: TownPlace, now: float) -> bool:
        return any(farm.is_at(place) for farm in self._free_farms(now))

    def free_count(self, now: float) -> int:
        """How many farms nobody works on, in view or not."""
        return len(self._free_farms(now))

    def _free_farms(self, now: float) -> tuple[_Farm, ...]:
        return tuple(
            farm for farm in self._farms if farm.is_left_alone(now) and self._is_real(farm)
        )

    def _is_real(self, farm: _Farm) -> bool:
        """Whether somebody worked there or on the next farm: nobody works on what only looks
        like one."""
        return any(farm.is_at_or_beside(place) for place in self._worked_places)


__all__ = ["FarmLook", "FarmWatch"]
