"""Which sides of the base attacks come from, and where a building that shoots belongs.

Attackers mostly take the same way each time: they come from their own town. A castle or a
tower on that side meets them before they reach the houses. The sides are learned from the
minimap, one reading at a time, so the rule needs no knowledge of the map or the enemies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..players import MapPlace, PlayerGroup

# The base is seen as this many sides.
_SIDES = 8
# Map widths from the middle of the base. Enemies further in than the first already are
# between the houses, where their side says little.
_LEAST_DISTANCE = 0.08
# Where a building that shoots belongs: at the edge of the houses.
_GUARD_DISTANCE = 0.1
# One that stands this close to such a place guards it.
_GUARD_REACH = 0.08
# A side counts once enemies covered this many minimap pixels there, summed over the
# readings: a lone scout that rides by stays below it.
_LEAST_PRESSURE = 400.0


@dataclass(frozen=True, slots=True)
class GuardPost:
    """A place for a building that shoots, as a minimap point and on the map."""

    point: tuple[int, int]
    place: MapPlace


@dataclass(slots=True)
class _Side:
    """Where the enemies on one side of the base were, on average, from its middle."""

    pressure: float = 0.0
    point: tuple[float, float] = (0.0, 0.0)
    place: tuple[float, float] = (0.0, 0.0)

    def add(self, base: PlayerGroup, raider: PlayerGroup) -> None:
        total = self.pressure + raider.area
        share = raider.area / total
        self.point = _moved(self.point, _offset(base.point, raider.point), share)
        self.place = _moved(self.place, _offset(base.place, raider.place), share)
        self.pressure = total

    def post(self, base: PlayerGroup) -> GuardPost:
        """The place to guard this side from."""
        return _on_the_way(base, self.point, self.place)


@dataclass(slots=True)
class Frontline:
    """How often enemies stood on each side of the base, and what guards it."""

    _sides: list[_Side] = field(default_factory=lambda: [_Side() for _ in range(_SIDES)])
    # What was built to guard a side, and where.
    _guards: list[tuple[str, MapPlace]] = field(default_factory=list)

    def note_raiders(self, base: PlayerGroup, raiders: Sequence[PlayerGroup]) -> None:
        """Take in where the enemies near the base are in one minimap reading."""
        for raider in raiders:
            if base.distance_to(raider) >= _LEAST_DISTANCE:
                self._sides[_side_of(base, raider)].add(base, raider)

    def note_guard(self, building: str, place: MapPlace) -> None:
        """Note that a building that shoots goes up at `place`."""
        self._guards.append((building, place))

    def forget_guards(self, building: str) -> None:
        """Note that no `building` stands any more."""
        self._guards = [guard for guard in self._guards if guard[0] != building]

    def open_post(self, base: PlayerGroup) -> GuardPost | None:
        """Where the next one belongs: on the side with the most enemies so far that none
        guards yet. None while no side had enough of them, or all have a guard."""
        pressed = (side for side in self._sides if side.pressure >= _LEAST_PRESSURE)
        by_pressure = sorted(pressed, key=lambda side: side.pressure, reverse=True)
        posts = (side.post(base) for side in by_pressure)
        return next((post for post in posts if not self._guarded(post)), None)

    def post_towards(self, base: PlayerGroup, enemy: PlayerGroup) -> GuardPost | None:
        """The place at the edge of the base on the way to `enemy`, unless it has a guard."""
        post = edge_towards(base, enemy)
        return None if self._guarded(post) else post

    def _guarded(self, post: GuardPost) -> bool:
        return any(math.dist(post.place, place) <= _GUARD_REACH for _, place in self._guards)


def edge_towards(base: PlayerGroup, enemy: PlayerGroup) -> GuardPost:
    """The place at the edge of the base on the way to `enemy`."""
    return _on_the_way(base, _offset(base.point, enemy.point), _offset(base.place, enemy.place))


def _side_of(base: PlayerGroup, raider: PlayerGroup) -> int:
    across, down = _offset(base.place, raider.place)
    turns = math.atan2(down, across) / math.tau
    return round(turns * _SIDES) % _SIDES


def _on_the_way(
    base: PlayerGroup, point: tuple[float, float], place: tuple[float, float]
) -> GuardPost:
    """The place at the edge of the base on the way to what lies at these offsets."""
    share = min(_GUARD_DISTANCE / max(math.hypot(*place), _GUARD_DISTANCE), 1.0)
    return GuardPost(
        (round(base.point[0] + point[0] * share), round(base.point[1] + point[1] * share)),
        (base.place[0] + place[0] * share, base.place[1] + place[1] * share),
    )


def _offset(start: tuple[float, float], end: tuple[float, float]) -> tuple[float, float]:
    return (end[0] - start[0], end[1] - start[1])


def _moved(
    mean: tuple[float, float], value: tuple[float, float], share: float
) -> tuple[float, float]:
    """`mean` after one more value that is `share` of the whole."""
    return (mean[0] + (value[0] - mean[0]) * share, mean[1] + (value[1] - mean[1]) * share)


__all__ = ["Frontline", "GuardPost", "edge_towards"]
