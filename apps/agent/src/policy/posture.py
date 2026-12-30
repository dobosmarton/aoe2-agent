"""Whether the base is at peace, under threat or under attack.

The minimap shows enemy squares near the base long before the detector can name an
enemy: on 2026-12-27 it showed them 8 minutes before the stable was lost, while no
detection was ever tagged as an enemy's. A square that stays in one place for minutes
is a building, such as an outpost; squares that move are soldiers.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ..game_profile import PlayerColor
    from ..players import MapPlace, PlayerGroup

Posture: TypeAlias = Literal["peace", "threat", "attack"]
_SEVERITY: Mapping[Posture, int] = {"peace": 0, "threat": 1, "attack": 2}

# Map widths from the centre of the base. A full base reaches about 0.15.
_ATTACK_DISTANCE = 0.2
_THREAT_DISTANCE = 0.3
# Minimap pixels of moving enemies that count: less than one unit's square, as the squares
# of the own side can cover a part of it.
_MIN_MOVING_AREA = 8
# Enemies near the base that cover this many minimap pixels, about 10 units, are a large raid.
LARGE_RAID_PIXELS = 80
# A square within this distance of its earlier place, for this long, is a building.
_SAME_PLACE = 0.012
_SETTLED_SECONDS = 90.0
# A square missing for longer starts anew when it shows again.
_FORGET_SECONDS = 30.0
# A worse posture must hold this long before it counts: a scout passes sooner.
_RAISE_SECONDS = 10.0
# A better one must hold longer, so a fight's quiet moments don't end it.
_LOWER_SECONDS = 60.0
# Harm to the own side, such as villagers that die, counts for this long.
_HARM_SECONDS = 20.0
# Enemies near the base count this long after the last reading that showed them: units that
# fight cover each other's squares. On 2026-12-29 every second reading of an attack showed
# no enemy, and each time a turn went to an upgrade or a farm.
_NEAR_SECONDS = 20.0


@dataclass(frozen=True, slots=True)
class PostureChange:
    posture: Posture
    # Minimap pixels of moving enemies near the base, by colour.
    near: Mapping[PlayerColor, int]


@dataclass(frozen=True, slots=True)
class _Square:
    """An enemy square, kept at the place where it was first seen."""

    color: PlayerColor
    place: MapPlace
    first_seen: float
    last_seen: float

    def is_of(self, group: PlayerGroup) -> bool:
        return self.color == group.color and math.dist(self.place, group.place) <= _SAME_PLACE


@dataclass(frozen=True, slots=True)
class _Near:
    """The moving enemies near the base in one reading that showed some."""

    at: float
    groups: tuple[PlayerGroup, ...]
    # The one the soldiers go to first.
    main_group: PlayerGroup


@dataclass(frozen=True, slots=True)
class _Trend:
    """A run of readings that all point above, or all below, the posture in force."""

    worsening: bool
    since: float
    # Of the postures the run showed, the one nearest the posture in force: the only
    # one that every reading of the run supports.
    supported: Posture

    def joined_by(self, shown: Posture) -> _Trend:
        nearest = min if self.worsening else max
        return replace(self, supported=nearest(self.supported, shown, key=_SEVERITY.__getitem__))

    def held_long_enough(self, now: float) -> bool:
        return now - self.since >= (_RAISE_SECONDS if self.worsening else _LOWER_SECONDS)


@dataclass(slots=True)
class PostureTracker:
    posture: Posture = "peace"
    # The moving enemies near the base in the last reading, and the enemy squares anywhere
    # that stay in one place.
    raiders: tuple[PlayerGroup, ...] = ()
    buildings: tuple[PlayerGroup, ...] = ()
    # When a reading last showed a large raid near the base.
    large_raid_at: float = -math.inf
    # The readings of the last seconds that showed enemies near the base, the newest last.
    _near: tuple[_Near, ...] = ()
    _squares: tuple[_Square, ...] = ()
    _trend: _Trend | None = None
    _harmed_at: float = -math.inf

    @property
    def intruder(self) -> PlayerGroup | None:
        """The moving enemies the soldiers go to first, as they were last seen: the largest
        group in the base, or else the largest near it. A ship only where nobody came by
        land, as most soldiers can't reach it."""
        return self._near[-1].main_group if self._near else None

    @property
    def near_area(self) -> int:
        """The most minimap pixels moving enemies near the base covered lately."""
        return max((_total_area(near.groups) for near in self._near), default=0)

    def note_harm(self, at: float) -> None:
        """Note evidence of an attack on the base from outside the minimap."""
        self._harmed_at = max(self._harmed_at, at)

    def observe(
        self, base: MapPlace, enemies: Sequence[PlayerGroup], at: float
    ) -> PostureChange | None:
        """Take in one minimap reading. The change it completes, or None."""
        self._squares = _tracked(self._squares, enemies, at)
        moving = _moving(self._squares, enemies, at)
        near = _within(base, moving, _THREAT_DISTANCE)
        self.raiders = tuple(near)
        self._near = _near_lately(self._near, at)
        if self.raiders:
            newest = _Near(at, self.raiders, _main_group(base, self.raiders))
            self._near = (*self._near, newest)
        if _total_area(self.raiders) >= LARGE_RAID_PIXELS:
            self.large_raid_at = at
        self.buildings = tuple(group for group in enemies if group not in moving)
        harmed = at - self._harmed_at <= _HARM_SECONDS
        shown = _shown_with_harm(near) if harmed else _shown(base, moving)
        self._trend = self._trend_with(shown, at)
        if self._trend is None or not self._trend.held_long_enough(at):
            return None
        self.posture = self._trend.supported
        self._trend = None
        return PostureChange(self.posture, _area_by_color(near))

    def _trend_with(self, shown: Posture, at: float) -> _Trend | None:
        """The trend once a reading showed `shown`; None when it confirms the posture."""
        if shown == self.posture:
            return None
        worsening = _SEVERITY[shown] > _SEVERITY[self.posture]
        if self._trend is None or self._trend.worsening != worsening:
            return _Trend(worsening, at, shown)
        return self._trend.joined_by(shown)


def _near_lately(readings: Sequence[_Near], at: float) -> tuple[_Near, ...]:
    """`readings` without those too old to count."""
    return tuple(near for near in readings if at - near.at <= _NEAR_SECONDS)


def meets_at_edge(base: PlayerGroup, raiders: PlayerGroup) -> bool:
    """Whether the soldiers wait for `raiders` at the edge of `base`: no soldier reaches a
    ship, and nobody sees how many stand outside the base. On 2026-12-30 the minimap showed
    one unit of an army there, and the 21 soldiers sent to it fell within 50 seconds."""
    return raiders.afloat or base.distance_to(raiders) > _ATTACK_DISTANCE


def _main_group(base: MapPlace, raiders: Sequence[PlayerGroup]) -> PlayerGroup:
    """Those by land before ships, those in the base before those outside, then by size."""
    inside = _within(base, raiders, _ATTACK_DISTANCE)
    return max(raiders, key=lambda group: (not group.afloat, group in inside, group.area))


def _tracked(
    squares: Sequence[_Square], enemies: Sequence[PlayerGroup], at: float
) -> tuple[_Square, ...]:
    """`squares` as this reading updates them: seen again, new, or too old to keep."""
    recent = [square for square in squares if at - square.last_seen <= _FORGET_SECONDS]
    kept = [
        replace(square, last_seen=at) if any(square.is_of(group) for group in enemies) else square
        for square in recent
    ]
    new = [
        _Square(group.color, group.place, first_seen=at, last_seen=at)
        for group in enemies
        if not any(square.is_of(group) for square in recent)
    ]
    return (*kept, *new)


def _moving(
    squares: Sequence[_Square], enemies: Sequence[PlayerGroup], at: float
) -> list[PlayerGroup]:
    """The enemy groups that haven't stood in one place long enough to be buildings."""
    settled = [square for square in squares if at - square.first_seen >= _SETTLED_SECONDS]
    return [group for group in enemies if not any(square.is_of(group) for square in settled)]


def _shown(base: MapPlace, moving: Sequence[PlayerGroup]) -> Posture:
    """The posture one reading alone points to."""
    if _total_area(_within(base, moving, _ATTACK_DISTANCE)) >= _MIN_MOVING_AREA:
        return "attack"
    if _total_area(_within(base, moving, _THREAT_DISTANCE)) >= _MIN_MOVING_AREA:
        return "threat"
    return "peace"


def _shown_with_harm(near: Sequence[PlayerGroup]) -> Posture:
    """The posture while the own side is harmed: any enemy near the base did it. With none
    in sight it happened elsewhere, or hidden, so it is only a threat."""
    return "attack" if near else "threat"


def _within(base: MapPlace, groups: Sequence[PlayerGroup], distance: float) -> list[PlayerGroup]:
    return [group for group in groups if math.dist(base, group.place) <= distance]


def _total_area(groups: Sequence[PlayerGroup]) -> int:
    return sum(group.area for group in groups)


def _area_by_color(groups: Sequence[PlayerGroup]) -> Counter[PlayerColor]:
    areas: Counter[PlayerColor] = Counter()
    for group in groups:
        areas[group.color] += group.area
    return areas


__all__ = [
    "LARGE_RAID_PIXELS",
    "Posture",
    "PostureChange",
    "PostureTracker",
    "meets_at_edge",
]
