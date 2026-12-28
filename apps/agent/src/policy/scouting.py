"""Which unseen parts of the map near the base are worth a look, for a mine to work.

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


@dataclass(slots=True)
class ScoutBook:
    """Where scouts were sent this game, and when."""

    _sent: dict[MapPlace, float] = field(default_factory=dict)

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


__all__ = ["ScoutBook"]
