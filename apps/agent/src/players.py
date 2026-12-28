"""The players on the map as the minimap shows them: each one's colour, and the
groups its units and buildings stand in.

Every colour but the player's own is an enemy: the user's games have no allies,
so the roster in `game_profile` is not consulted (2026-12-17). Pure data, so the
policy can reason about players without loading the minimap reader.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, get_args

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from .game_profile import PlayerColor

# Where something lies on the map, along its two edges, each 0 to 1: the minimap is
# the square map turned by 45 degrees.
MapPlace: TypeAlias = tuple[float, float]

OWN_COLOR: Final[PlayerColor] = "blue"
# The other colours the minimap reader knows. Purple, gray and orange were not in
# the game the colours were measured in.
EnemyColor = Literal["red", "green", "yellow", "cyan"]
ENEMY_COLORS: Final[tuple[EnemyColor, ...]] = get_args(EnemyColor)
# Map widths from the base's centre to the army's meeting point: at the base's edge.
_MEETING_DISTANCE = 0.12


@dataclass(frozen=True, slots=True)
class PlayerGroup:
    """Squares of one player's colour that lie together on the minimap."""

    color: PlayerColor
    # The group's centre, in frame pixels: where a minimap click sends units.
    point: tuple[int, int]
    # How many minimap pixels the group covers.
    area: int
    # The centre on the map itself.
    place: MapPlace
    # Whether water lies around it: ships, which only units with a range reach.
    afloat: bool = False

    @property
    def is_enemy(self) -> bool:
        return self.color != OWN_COLOR

    def distance_to(self, other: PlayerGroup) -> float:
        """How far apart two groups are on the map, in map widths."""
        return math.dist(self.place, other.place)


@dataclass(frozen=True, slots=True)
class MinimapReading:
    """Every player's groups on the minimap of one frame, and when it was taken."""

    groups: tuple[PlayerGroup, ...]
    captured_at: float


MineKind: TypeAlias = Literal["gold", "stone"]
MINE_KINDS: Final[tuple[MineKind, ...]] = get_args(MineKind)


@dataclass(frozen=True, slots=True)
class MineSquare:
    """A gold or stone mine as the minimap draws it."""

    kind: MineKind
    # Its centre in frame pixels, and on the map itself.
    point: tuple[int, int]
    place: MapPlace
    # How many minimap pixels it covers: fewer as the villagers use it up.
    area: int = 0


@dataclass(frozen=True, slots=True)
class DarkPlace:
    """The middle of a part of the map that nobody has seen yet."""

    # Where a minimap click sends units to it.
    point: tuple[int, int]
    place: MapPlace


@dataclass(frozen=True, slots=True)
class Surroundings:
    """What the minimap shows besides the players' large groups.

    `enemies` holds enemy squares of every size: the attack that took the stable on
    2026-12-27 showed as groups too small for `PlayerGroup` readings to keep.
    """

    enemies: tuple[PlayerGroup, ...] = ()
    mines: tuple[MineSquare, ...] = ()
    dark: tuple[DarkPlace, ...] = ()

    def without(self, out: Collection[PlayerColor]) -> Surroundings:
        """These surroundings without the squares of the players in `out`."""
        return replace(self, enemies=without_players(self.enemies, out))


@dataclass(frozen=True, slots=True)
class EnemySighting:
    """One enemy as the minimap shows it now, against the most of it ever shown."""

    color: EnemyColor
    # Minimap pixels of its colour now, and the most of them one reading showed.
    area: int
    peak_area: int
    # Map widths from the own base to its largest group; None while it shows nothing.
    distance: float | None

    @property
    def share_left(self) -> float:
        """How much of the most it ever showed still shows, from 0 to 1."""
        return min(self.area / self.peak_area, 1.0) if self.peak_area else 0.0


@dataclass(frozen=True, slots=True)
class AttackOrder:
    """The enemy the army was last sent against, when (monotonic seconds), and the
    minimap pixels it covered then."""

    color: EnemyColor
    at: float
    target_area: int

    def seconds_ago(self, now: float) -> int:
        return round(now - self.at)


def without_players(
    groups: tuple[PlayerGroup, ...], out: Collection[PlayerColor]
) -> tuple[PlayerGroup, ...]:
    """`groups` without those of the players in `out`."""
    return tuple(group for group in groups if group.color not in out)


def largest_group(groups: tuple[PlayerGroup, ...], color: PlayerColor) -> PlayerGroup | None:
    """The largest group of one player's colour, if it shows."""
    return max((group for group in groups if group.color == color), key=_group_area, default=None)


def own_base(groups: tuple[PlayerGroup, ...]) -> PlayerGroup | None:
    """The largest group of the player's own colour."""
    return largest_group(groups, OWN_COLOR)


def meeting_point(groups: tuple[PlayerGroup, ...]) -> tuple[int, int] | None:
    """Where the army gathers: beside the own base, on the side of the nearest enemy.

    A minimap point; None while the base or every enemy is out of sight.
    """
    base = own_base(groups)
    enemies = [group for group in groups if group.is_enemy]
    if base is None or not enemies:
        return None
    nearest = min(enemies, key=base.distance_to)
    # Never more than half the way, where the enemy stands close.
    part_of_way = _MEETING_DISTANCE / max(base.distance_to(nearest), 2 * _MEETING_DISTANCE)
    return (
        round(base.point[0] + (nearest.point[0] - base.point[0]) * part_of_way),
        round(base.point[1] + (nearest.point[1] - base.point[1]) * part_of_way),
    )


def raised_peaks(
    peaks: Mapping[EnemyColor, int], groups: tuple[PlayerGroup, ...]
) -> dict[EnemyColor, int]:
    """`peaks` raised to the minimap pixels each enemy covers in `groups`.

    A reading without the own base is skipped, as `enemy_sightings` skips it.
    """
    if own_base(groups) is None:
        return dict(peaks)
    areas = _enemy_areas(groups)
    return {color: max(peaks.get(color, 0), areas[color]) for color in ENEMY_COLORS}


def enemy_sightings(
    groups: tuple[PlayerGroup, ...], peaks: Mapping[EnemyColor, int]
) -> tuple[EnemySighting, ...]:
    """Each enemy the minimap has shown this game, as `groups` show it now.

    None at all while the own base is missing: such a reading shows nothing
    reliably, and an enemy missing from it is not an enemy destroyed.
    """
    base = own_base(groups)
    if base is None:
        return ()
    areas = _enemy_areas(groups)
    return tuple(
        EnemySighting(color, areas[color], peak, _distance(base, largest_group(groups, color)))
        for color, peak in raised_peaks(peaks, groups).items()
        if peak > 0
    )


def sighting_of(
    color: EnemyColor | None, enemies: tuple[EnemySighting, ...]
) -> EnemySighting | None:
    """The sighting of one enemy colour, if the minimap has shown it."""
    return next((enemy for enemy in enemies if enemy.color == color), None)


def enemy_named(text: str) -> EnemyColor | None:
    """The enemy colour a goal target names ("red", "the yellow player"), if any."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    return next((color for color in ENEMY_COLORS if color in words), None)


def _enemy_areas(groups: tuple[PlayerGroup, ...]) -> dict[EnemyColor, int]:
    """The minimap pixels each enemy colour covers, over all its groups."""
    return {
        color: sum(group.area for group in groups if group.color == color) for color in ENEMY_COLORS
    }


def _distance(base: PlayerGroup, group: PlayerGroup | None) -> float | None:
    return None if group is None else base.distance_to(group)


def _group_area(group: PlayerGroup) -> int:
    return group.area
