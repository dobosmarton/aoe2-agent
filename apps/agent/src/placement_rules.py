"""Where a building does its work: what it must stand near to, or apart from.

A farm away from every place that takes in food costs its farmer a long walk with each
load: on 2026-12-27 farms went up where an enemy's base had been. A second place that
takes in food is only worth its price away from the first, where new farms fit, and a
second camp only at other trees or another mine. Other buildings leave the ground around
a place for farms free: on 2026-12-28 houses filled it. A building that shoots stands where
villagers work: on 2026-12-30 a castle went up outside the town, and protected nobody.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias

from .entity_utils import DROP_OFF_CLASSES_BY_KIND, iter_attrs

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .ground_search import Point

# Where something lies from the Town Center, in tile widths.
TownPlace: TypeAlias = tuple[float, float]

_TAKES_IN_FOOD = DROP_OFF_CLASSES_BY_KIND["food"]
# Farms around such a place reach this far from its middle, in map tiles.
_FARM_GROUND_TILES = 6.5
# Trees and mines this close to a camp are worked from it: another camp there adds nothing.
CAMP_GROUND_TILES = 7.0
# A castle and a tower shoot this far, in map tiles.
_SHOT_TILES = 8.0
_WORKPLACES = frozenset({"farm"}).union(*DROP_OFF_CLASSES_BY_KIND.values())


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
    {
        "mill": _Distance(_TAKES_IN_FOOD, at_least=8.0, at_most=24.0),
        "lumber_camp": _Distance(frozenset({"lumber_camp"}), at_least=CAMP_GROUND_TILES),
        "mining_camp": _Distance(frozenset({"mining_camp"}), at_least=CAMP_GROUND_TILES),
    }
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
        nearest = tiles_to_nearest(point, self.places, self.tile_width)
        return self.distance.at_least <= nearest <= self.distance.at_most


def tiles_between(
    point: tuple[float, float], place: tuple[float, float], tile_width: float
) -> float:
    """The distance along the map's own edges, which lie at an angle on the screen."""
    across = (point[0] - place[0]) / tile_width
    down = (point[1] - place[1]) / (tile_width * _TILE_ASPECT)
    return max(abs(across + down), abs(across - down))


def tiles_to_nearest(
    point: tuple[float, float], places: Sequence[tuple[float, float]], tile_width: float
) -> float:
    """The way from `point` to the nearest of `places`; endless without one."""
    return min((tiles_between(point, place, tile_width) for place in places), default=math.inf)


def farm_ground_last(
    points: Sequence[Point], entities: list[object], tile_width: float
) -> list[Point]:
    """`points` in their order, but those where farms fit after all others."""
    places = _places_of(_TAKES_IN_FOOD, entities)
    return sorted(
        points,
        key=lambda point: tiles_to_nearest(point, places, tile_width) <= _FARM_GROUND_TILES,
    )


def most_protected_first(
    points: Sequence[Point], entities: list[object], tile_width: float
) -> list[Point]:
    """`points` in their order, but those with more workplaces within a shot before others."""
    workplaces = _places_of(_WORKPLACES, entities)

    def protected(point: Point) -> int:
        return sum(tiles_between(point, place, tile_width) <= _SHOT_TILES for place in workplaces)

    return sorted(points, key=protected, reverse=True)


def _places_of(classes: frozenset[str], entities: list[object]) -> tuple[tuple[float, float], ...]:
    return tuple(seen.center for seen in iter_attrs(entities) if seen.class_name in classes)


def placement_rule(
    building: str | None,
    entities: list[object],
    tile_width: float,
    remembered: Sequence[tuple[str, tuple[float, float]]] = (),
) -> PlacementRule | None:
    """The rule for `building` in the view `entities` show, or None if it has none.

    What it keeps apart from can also be `remembered`, each building with its place: a
    mill between houses is often not detected.
    """
    if building is None:
        return None
    if near := _BESIDE.get(building):
        return PlacementRule(_places_of(near.classes, entities), near, tile_width)
    if apart := _APART.get(building):
        known = (place for name, place in remembered if name in apart.classes)
        return PlacementRule((*_places_of(apart.classes, entities), *known), apart, tile_width)
    return None


def keeps_apart(building: str) -> bool:
    """Whether another `building` belongs away from those that stand."""
    return building in _APART


def needs_neighbour(building: str | None) -> bool:
    """Whether `building` is worth nothing away from what it must stand beside."""
    return building in _BESIDE


def builds_beside(building: str) -> tuple[str, ...]:
    """The buildings that belong beside `building`: a new one gives them new ground."""
    return tuple(name for name, near in _BESIDE.items() if building in near.classes)


__all__ = [
    "CAMP_GROUND_TILES",
    "PlacementRule",
    "TownPlace",
    "builds_beside",
    "farm_ground_last",
    "keeps_apart",
    "most_protected_first",
    "needs_neighbour",
    "placement_rule",
    "tiles_between",
    "tiles_to_nearest",
]
