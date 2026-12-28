"""Where a building does its work: what it must stand near to, or apart from.

A farm away from every place that takes in food costs its farmer a long walk with each
load: on 2026-12-27 farms went up where an enemy's base had been. A second place that
takes in food is only worth its price away from the first, where new farms fit. Other
buildings leave the ground around such a place free: on 2026-12-28 houses filled it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from .entity_utils import iter_attrs

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .ground_search import Point

_TAKES_IN_FOOD = frozenset({"mill", "town_center"})
# Farms around such a place reach this far from its middle, in map tiles.
_FARM_GROUND_TILES = 6.5


@dataclass(frozen=True, slots=True)
class _Distance:
    """How far a building stands from the nearest of `classes`, in map tiles between centres."""

    classes: frozenset[str]
    at_least: float = 0.0
    at_most: float = math.inf


_BESIDE: Mapping[str, _Distance] = MappingProxyType(
    {"farm": _Distance(_TAKES_IN_FOOD, at_most=_FARM_GROUND_TILES)}
)
_APART: Mapping[str, _Distance] = MappingProxyType(
    {"mill": _Distance(_TAKES_IN_FOOD, at_least=8.0, at_most=24.0)}
)
# A map tile is half as tall as it is wide.
_TILE_ASPECT = 0.5


@dataclass(frozen=True, slots=True)
class PlacementRule:
    """How far a building's centre must be from the nearest of the places in view."""

    places: tuple[tuple[float, float], ...]
    distance: _Distance
    tile_width: float

    def allows(self, point: tuple[int, int]) -> bool:
        nearest = _tiles_to_nearest(point, self.places, self.tile_width)
        return self.distance.at_least <= nearest <= self.distance.at_most


def tiles_between(
    point: tuple[float, float], place: tuple[float, float], tile_width: float
) -> float:
    """The distance along the map's own edges, which lie at an angle on the screen."""
    across = (point[0] - place[0]) / tile_width
    down = (point[1] - place[1]) / (tile_width * _TILE_ASPECT)
    return max(abs(across + down), abs(across - down))


def _tiles_to_nearest(
    point: tuple[float, float], places: Sequence[tuple[float, float]], tile_width: float
) -> float:
    return min((tiles_between(point, place, tile_width) for place in places), default=math.inf)


def farm_ground_last(
    points: Sequence[Point], entities: list[object], tile_width: float
) -> list[Point]:
    """`points` in their order, but those where farms fit after all others."""
    places = _places_of(_TAKES_IN_FOOD, entities)
    return sorted(
        points,
        key=lambda point: _tiles_to_nearest(point, places, tile_width) <= _FARM_GROUND_TILES,
    )


def _places_of(classes: frozenset[str], entities: list[object]) -> tuple[tuple[float, float], ...]:
    return tuple(seen.center for seen in iter_attrs(entities) if seen.class_name in classes)


def placement_rule(
    building: str | None,
    entities: list[object],
    tile_width: float,
    remembered: Sequence[tuple[float, float]] = (),
) -> PlacementRule | None:
    """The rule for `building` in the view `entities` show, or None if it has none.

    What it keeps apart from can also be `remembered`: a mill between houses is often not
    detected.
    """
    if building is None:
        return None
    if near := _BESIDE.get(building):
        return PlacementRule(_places_of(near.classes, entities), near, tile_width)
    if apart := _APART.get(building):
        places = (*_places_of(apart.classes, entities), *remembered)
        return PlacementRule(places, apart, tile_width)
    return None


def keeps_apart(building: str) -> bool:
    """Whether another `building` belongs away from those that stand."""
    return building in _APART


def needs_neighbour(building: str | None) -> bool:
    """Whether `building` is worth nothing away from what it must stand beside."""
    return building in _BESIDE


__all__ = [
    "PlacementRule",
    "farm_ground_last",
    "keeps_apart",
    "needs_neighbour",
    "placement_rule",
    "tiles_between",
]
