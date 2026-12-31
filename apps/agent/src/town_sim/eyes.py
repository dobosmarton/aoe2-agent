"""What the agent sees of the simulated world: the resource bar, the minimap and the view
of its base, in the form perception gives them."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ..players import OWN_COLOR, DarkPlace, MineSquare, PlayerGroup, Surroundings
from ..policy.state import CROWDING, UNIT_PIXELS
from ..policy.traits import WORKER_HOME

if TYPE_CHECKING:
    from ..players import MapPlace
    from ..resource_ocr import ResourceReadings
    from .war import Neighbour, Squad
    from .world import World

# The minimap's pixels for one map width.
_MAP_PIXELS = 1000
# The minimap pixels of a building, and what a mine holds for each of its own.
_BUILDING_PIXELS = 14
_MINE_PIXELS_PER = 195.0
# Between the buildings of the base the own squares cover a part of the enemies': on
# 2026-12-29 about 12 riders showed 40 pixels there.
_BETWEEN_BUILDINGS = 0.1
_SHOWN_BETWEEN_BUILDINGS = 0.45
# Map widths from the base to the edge of its view.
_VIEW_REACH = 0.1
# Groups smaller than this are too small for the minimap reading to keep as a player's.
_SMALLEST_GROUP = 20


def point_at(place: MapPlace) -> tuple[int, int]:
    """Where a click on the minimap reaches `place`."""
    return (round(place[0] * _MAP_PIXELS), round(place[1] * _MAP_PIXELS))


def place_at(point: tuple[int, int]) -> MapPlace:
    return (point[0] / _MAP_PIXELS, point[1] / _MAP_PIXELS)


def resource_bar(world: World) -> ResourceReadings:
    town = world.town
    workers = town.workers
    return {
        "food": int(town.bank["food"]),
        "wood": int(town.bank["wood"]),
        "gold": int(town.bank["gold"]),
        "stone": int(town.bank["stone"]),
        "population": f"{world.population}/{town.room}",
        "age": town.age,
        "idle_present": town.idle > 0,
        "idle_count": town.idle,
        "villagers": town.villagers,
        "food_workers": workers["food"],
        "wood_workers": workers["wood"],
        "gold_workers": workers["gold"],
        "stone_workers": workers["stone"],
    }


def minimap_groups(world: World) -> tuple[PlayerGroup, ...]:
    """The groups of every player large enough to be told apart."""
    town = world.town
    base = PlayerGroup(
        color=OWN_COLOR,
        point=point_at(town.place),
        area=_BUILDING_PIXELS * (len(town.buildings) + town.farms),
        place=town.place,
    )
    army = (
        PlayerGroup(OWN_COLOR, point_at(squad.place), _pixels_of(squad.size), squad.place)
        for squad in world.army
        if not world.near_base(squad)
    )
    return tuple(
        group for group in (base, *army, *_enemies(world)) if group.area >= _SMALLEST_GROUP
    )


def surroundings(world: World) -> Surroundings:
    """The enemy squares of every size, the mines, and the parts nobody has seen."""
    mines = (
        MineSquare(
            kind=mine.kind,
            point=point_at(mine.place),
            place=mine.place,
            area=max(round(mine.amount / _MINE_PIXELS_PER), 1),
        )
        for mine in world.town.mines
        if mine.amount > 0 and not mine.hidden
    )
    dark = (DarkPlace(point_at(place), place) for place in world.dark)
    return Surroundings(tuple(_enemies(world)), tuple(mines), tuple(dark))


def free_farms(world: World) -> int:
    """How many farms look free: those nobody works on, and what only looks like one."""
    return world.town.free_farms + world.town.false_farms


def classes_in_view(world: World) -> frozenset[str]:
    """What the detector finds in the view of the base."""
    town = world.town
    classes = {building.kind for building in town.buildings if building.stands}
    classes.add("tree")
    if town.villagers > town.inside:
        classes.add("villager")
    if town.wild_food > 0:
        classes.add("sheep")
    if town.farms or town.false_farms:
        classes.add("farm")
    classes.update(
        f"{mine.kind}_mine"
        for mine in town.mines
        if mine.has_room and math.dist(mine.place, town.place) <= _VIEW_REACH
    )
    return frozenset(classes)


def entities_in_view(world: World) -> list[dict[str, object]]:
    """The Town Center, by which the ledger tells one place in the base from another."""
    if not world.town.count(WORKER_HOME):
        return []
    return [{"id": WORKER_HOME, "class": WORKER_HOME, "center": (0, 0)}]


def _pixels_of(units: float) -> int:
    """What units that stand together cover on the minimap."""
    return round(UNIT_PIXELS * math.pow(units, CROWDING))


def _shown_of(raid: Squad, world: World) -> int:
    """What raiders show on the minimap: less of them between the own buildings, and a part
    of some groups outside, where nobody of the own side sees the others."""
    pixels = _pixels_of(raid.size)
    if raid.is_at(world.town.place, _BETWEEN_BUILDINGS):
        return round(pixels * _SHOWN_BETWEEN_BUILDINGS)
    if raid.glimpsed is not None and not world.near_base(raid):
        return min(round(raid.glimpsed), pixels)
    return pixels


def _shown_of_town(enemy: Neighbour) -> int:
    """What the minimap shows of a town and the soldiers in it: a part, until somebody was
    near it."""
    if enemy.glimpsed is not None:
        return round(enemy.glimpsed)
    return round(enemy.size) + _pixels_of(enemy.soldiers)


def _enemies(world: World) -> list[PlayerGroup]:
    towns = [
        PlayerGroup(
            color=each.color,
            point=point_at(each.place),
            area=_shown_of_town(each),
            place=each.place,
        )
        for each in world.neighbours
        if not each.hidden and each.size > 0
    ]
    raiders = [
        PlayerGroup(
            color=raid.color,
            point=point_at(raid.place),
            area=_shown_of(raid, world),
            place=raid.place,
            afloat=raid.afloat,
        )
        for raid in world.raiders
    ]
    return [*towns, *raiders]


__all__ = [
    "classes_in_view",
    "entities_in_view",
    "minimap_groups",
    "place_at",
    "point_at",
    "resource_bar",
    "surroundings",
]
