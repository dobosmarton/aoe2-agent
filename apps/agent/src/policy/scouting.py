"""Which unseen parts of the map are worth a look: near the base for a mine to work, and
anywhere for an enemy whose town the map doesn't show.

A soldier sent there shows what lies on its way. A place that stays dark after a visit
can't be reached, so it is left alone for a while.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .sites import MINE_REACH

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..players import DarkPlace, MapPlace, PlayerGroup

# How long one scout gets to arrive before the next one goes.
_TRIP_SECONDS = 60.0
# How long a place that was visited is left alone.
_VISITED_SECONDS = 600.0
# An enemy square this close to a place would cost the scout.
_DANGER_DISTANCE = 0.1
# The search for an enemy crosses the whole map, with a few scouts at a time.
_SEARCH_TRIP_SECONDS = 120.0
_SEARCHERS = 3
# What one scout shows on its way: no other goes this close to where it went.
_SEARCH_REACH = 0.2


@dataclass(slots=True)
class ScoutBook:
    """Where scouts were sent this game, and when."""

    _sent: dict[MapPlace, float] = field(default_factory=dict)

    @property
    def last_sent_at(self) -> float:
        """When the last scout left; long ago while none did."""
        return max(self._sent.values(), default=-math.inf)

    def note_sent(self, place: MapPlace, at: float) -> None:
        self._sent[place] = at

    def worth_a_look(
        self,
        dark: Sequence[DarkPlace],
        base: MapPlace,
        enemies: Sequence[PlayerGroup],
        now: float,
    ) -> tuple[DarkPlace, ...]:
        """The dark places to send a scout to, nearest `base` first; none while one is
        on its way."""
        if any(now - at < _TRIP_SECONDS for at in self._sent.values()):
            return ()
        open_places = [
            spot
            for spot in dark
            if math.dist(spot.place, base) <= MINE_REACH
            and now - self._sent.get(spot.place, -math.inf) >= _VISITED_SECONDS
            and all(math.dist(spot.place, enemy.place) > _DANGER_DISTANCE for enemy in enemies)
        ]
        return tuple(sorted(open_places, key=lambda spot: math.dist(spot.place, base)))

    def worth_a_search(
        self, dark: Sequence[DarkPlace], base: MapPlace, now: float
    ) -> tuple[DarkPlace, ...]:
        """The dark places anywhere on the map to look for an enemy at: the middle of the
        largest dark part first. None while enough scouts are on their way.

        Enemies on the way don't matter here: a scout that finds them has done its work.
        """
        on_the_way = sum(now - at < _SEARCH_TRIP_SECONDS for at in self._sent.values())
        if on_the_way >= _SEARCHERS:
            return ()
        looked_at = [place for place, at in self._sent.items() if now - at < _VISITED_SECONDS]
        open_places = [
            spot
            for spot in dark
            if all(math.dist(spot.place, place) > _SEARCH_REACH for place in looked_at)
        ]

        def order(spot: DarkPlace) -> tuple[int, float]:
            around = sum(math.dist(spot.place, other.place) <= _SEARCH_REACH for other in dark)
            return (-around, math.dist(spot.place, base))

        return tuple(sorted(open_places, key=order))


__all__ = ["ScoutBook"]
