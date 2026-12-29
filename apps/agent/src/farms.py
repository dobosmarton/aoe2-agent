"""The farms in view, and whether a villager is on each.

After the attack of 2026-12-28 many farms stood empty, and the few villagers left built
new ones: an order to a farm was never given, because one farm feeds one villager only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .entity_snapshot import snapshot_entities
from .placement_rules import tiles_between

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .entity_snapshot import EntitySnapshot
    from .hud_layout import Rect

_FARM = "farm"
_VILLAGER = "villager"
# Bare ground is taken for a farm now and then, but rarely with this much confidence.
_LEAST_CONFIDENCE = 0.6
_FARM_TILES = 3.0
_NARROWEST_TILES = 2.0
# A farmer walks the whole farm, up to 1.5 tiles from its middle.
_FARMER_REACH_TILES = 1.7


@dataclass(frozen=True, slots=True)
class FarmInView:
    id: str
    center: tuple[float, float]
    # Whether a villager stands on it, or walks to it as its builder.
    worked: bool


def farms_in_view(
    entities: Sequence[object], tile_width: float, builders_ground: Sequence[Rect] = ()
) -> tuple[FarmInView, ...]:
    """The farms in view, each with whether it is worked.

    Farms side by side are often detected as one wide box. With a villager on it nobody can
    tell which of them is free; without one they all are, and the box counts as one farm.
    """
    scene = snapshot_entities(entities)
    farmers = [_feet(entity) for entity in scene if entity.class_name == _VILLAGER]
    return tuple(
        FarmInView(
            entity.id,
            entity.center,
            worked=any(ground.contains(entity.center) for ground in builders_ground)
            or _has_farmer(entity, farmers, tile_width),
        )
        for entity in scene
        if _is_farm(entity) and _tiles_wide(entity, tile_width) >= _NARROWEST_TILES
    )


def _has_farmer(
    farm: EntitySnapshot, farmers: Sequence[tuple[float, float]], tile_width: float
) -> bool:
    farms_across = max(_tiles_wide(farm, tile_width) / _FARM_TILES, 1.0)
    reach = _FARMER_REACH_TILES * farms_across
    return any(tiles_between(farm.center, feet, tile_width) <= reach for feet in farmers)


def _is_farm(entity: EntitySnapshot) -> bool:
    return entity.class_name == _FARM and entity.confidence >= _LEAST_CONFIDENCE


def _tiles_wide(entity: EntitySnapshot, tile_width: float) -> float:
    if entity.bbox is None:
        return 0.0
    left, _, right, _ = entity.bbox
    return (right - left) / tile_width


def _feet(villager: EntitySnapshot) -> tuple[float, float]:
    """Where a villager stands: the middle of the lower edge of its box."""
    if villager.bbox is None:
        return villager.center
    left, _, right, bottom = villager.bbox
    return ((left + right) / 2, bottom)


__all__ = ["FarmInView", "farms_in_view"]
