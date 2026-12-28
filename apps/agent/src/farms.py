"""Farms in view that nobody works on.

After the attack of 2026-12-28 many farms stood empty, and the few villagers left built
new ones: an order to a farm was never given, because one farm feeds one villager only.
"""

from __future__ import annotations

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
# A farm is 3 tiles wide. Several farms side by side are often detected as one wide box,
# which doesn't tell where each of them is.
_NARROWEST_TILES = 2.0
_WIDEST_TILES = 3.6
# A farmer walks the whole farm, up to 1.5 tiles from its middle.
_FARMER_REACH_TILES = 1.7


def free_farms(
    entities: Sequence[object], tile_width: float, builders_ground: Sequence[Rect] = ()
) -> frozenset[str]:
    """The ids of the farms in view that no villager stands on, or walks to as its builder."""
    scene = snapshot_entities(entities)
    farmers = [_feet(entity) for entity in scene if entity.class_name == _VILLAGER]
    return frozenset(
        entity.id
        for entity in scene
        if _is_one_farm(entity, tile_width)
        and not any(ground.contains(entity.center) for ground in builders_ground)
        and not _is_worked(entity, farmers, tile_width)
    )


def _is_worked(
    farm: EntitySnapshot, farmers: Sequence[tuple[float, float]], tile_width: float
) -> bool:
    return any(
        tiles_between(farm.center, feet, tile_width) <= _FARMER_REACH_TILES for feet in farmers
    )


def _is_one_farm(entity: EntitySnapshot, tile_width: float) -> bool:
    if entity.class_name != _FARM or entity.bbox is None or entity.confidence < _LEAST_CONFIDENCE:
        return False
    left, _, right, _ = entity.bbox
    return _NARROWEST_TILES <= (right - left) / tile_width <= _WIDEST_TILES


def _feet(villager: EntitySnapshot) -> tuple[float, float]:
    """Where a villager stands: the middle of the lower edge of its box."""
    if villager.bbox is None:
        return villager.center
    left, _, right, bottom = villager.bbox
    return ((left + right) / 2, bottom)


__all__ = ["free_farms"]
