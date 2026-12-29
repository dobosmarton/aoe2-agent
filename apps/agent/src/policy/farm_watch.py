"""Which farms nobody works on, judged over a while.

A farmer leaves the farm to bring the food away, and other villagers walk over it, so one
view says little: on 2026-12-29 the number of free farms went from 0 to 4 and back within a
second. The agent chose a new farm because none was free, and refused to place it a moment
later because one was. So a farm is free only once villagers were seldom on it for a while.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Sequence

# Where a farm lies from the Town Center, in tiles.
FarmPlace: TypeAlias = tuple[float, float]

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
_MOST_WORKED_SHARE = 0.25
# A villager sent to a farm is there after this long.
_WALK_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class FarmLook:
    """One farm in one view."""

    place: FarmPlace
    # Whether a villager was on it.
    worked: bool


@dataclass(frozen=True, slots=True)
class _TimedLook:
    at: float
    worked: bool


@dataclass(frozen=True, slots=True)
class _Farm:
    place: FarmPlace
    # The looks of the last seconds, the newest last.
    looks: tuple[_TimedLook, ...]
    # Until when a villager is on the way to it.
    awaits_until: float = -math.inf

    def is_at(self, place: FarmPlace) -> bool:
        return math.dist(self.place, place) <= _SAME_FARM_TILES

    def seen(self, look: _TimedLook) -> _Farm:
        if look.at - self.looks[-1].at < _SECONDS_BETWEEN_LOOKS:
            return self
        return replace(self, looks=(*self._looks_since(look.at - _WINDOW_SECONDS), look))

    def is_known(self, now: float) -> bool:
        return bool(self._looks_since(now - _WINDOW_SECONDS))

    def is_free(self, now: float) -> bool:
        looks = self._looks_since(now - _WINDOW_SECONDS)
        if now < self.awaits_until or len(looks) < _LEAST_LOOKS:
            return False
        worked = sum(look.worked for look in looks)
        long_enough = looks[-1].at - looks[0].at >= _LEAST_SECONDS
        return long_enough and worked <= len(looks) * _MOST_WORKED_SHARE

    def _looks_since(self, start: float) -> tuple[_TimedLook, ...]:
        return tuple(look for look in self.looks if look.at >= start)


@dataclass(slots=True)
class FarmWatch:
    """The farms around the Town Center and the last looks at each."""

    _farms: tuple[_Farm, ...] = ()

    def observe(self, looks: Sequence[FarmLook], at: float) -> None:
        """Take in the farms of one view."""
        self._farms = tuple(farm for farm in self._farms if farm.is_known(at))
        for look in looks:
            self._note_look(look.place, _TimedLook(at, look.worked))

    def _note_look(self, place: FarmPlace, look: _TimedLook) -> None:
        if not any(farm.is_at(place) for farm in self._farms):
            self._farms = (*self._farms, _Farm(place, (look,)))
            return
        self._farms = tuple(farm.seen(look) if farm.is_at(place) else farm for farm in self._farms)

    def note_farmer_sent(self, place: FarmPlace, at: float) -> None:
        """A villager is on the way to the farm at `place`, so it is not free any more."""
        self._farms = tuple(
            replace(farm, awaits_until=at + _WALK_SECONDS) if farm.is_at(place) else farm
            for farm in self._farms
        )

    def is_free(self, place: FarmPlace, now: float) -> bool:
        return any(farm.is_at(place) and farm.is_free(now) for farm in self._farms)

    def free_count(self, now: float) -> int:
        """How many farms nobody works on, in view or not."""
        return sum(farm.is_free(now) for farm in self._farms)


__all__ = ["FarmLook", "FarmPlace", "FarmWatch"]
