"""The players on the map as the minimap shows them: each one's colour, and the
groups its units and buildings stand in.

Every colour but the player's own is an enemy: the user's games have no allies,
so the roster in `game_profile` is not consulted (2026-12-17). Pure data, so the
policy can reason about players without loading the minimap reader.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, get_args

if TYPE_CHECKING:
    from .game_profile import PlayerColor

OWN_COLOR: Final[PlayerColor] = "blue"
# The other colours the minimap reader knows. Purple, gray and orange were not in
# the game the colours were measured in.
EnemyColor = Literal["red", "green", "yellow", "cyan"]
ENEMY_COLORS: Final[tuple[EnemyColor, ...]] = get_args(EnemyColor)


@dataclass(frozen=True, slots=True)
class PlayerGroup:
    """Squares of one player's colour that lie together on the minimap."""

    color: PlayerColor
    # The group's centre, in frame pixels: where a minimap click sends units.
    point: tuple[int, int]
    # How many minimap pixels the group covers.
    area: int
    # The centre on the map itself, along its two edges, each 0 to 1: the minimap
    # is the square map turned by 45 degrees.
    place: tuple[float, float]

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
