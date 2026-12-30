"""How near to a drop-off a farm goes, how far from it the next mill, and what a castle
protects."""

from __future__ import annotations

import pytest
from gameplay_agent.placement_rules import (
    farm_ground_last,
    most_protected_first,
    placement_rule,
)

_TILE = 50.0
_TOWN_CENTER = {"id": "tc", "class": "town_center", "center": (1500, 900)}
_MILL = {"id": "mill", "class": "mill", "center": (2200, 900)}


@pytest.mark.parametrize(
    ("point", "allowed"),
    [((1650, 900), True), ((1500, 1070), False), ((2300, 900), True), ((1850, 900), False)],
    ids=["beside the Town Center", "too far down", "beside the mill", "between them"],
)
def test_a_farm_stands_beside_a_place_that_takes_in_food(
    point: tuple[int, int], allowed: bool
) -> None:
    rule = placement_rule("farm", [_TOWN_CENTER, _MILL], _TILE)
    assert rule is not None and rule.allows(point) is allowed


def test_without_such_a_place_in_view_no_ground_is_good_for_a_farm() -> None:
    rule = placement_rule("farm", [{"id": "h", "class": "house", "center": (1500, 900)}], _TILE)
    assert rule is not None and not rule.allows((1500, 900))


@pytest.mark.parametrize(
    ("point", "allowed"), [((1700, 900), False), ((2000, 900), True)], ids=["near", "away"]
)
def test_the_next_mill_keeps_away_from_the_first_place(
    point: tuple[int, int], allowed: bool
) -> None:
    rule = placement_rule("mill", [_TOWN_CENTER], _TILE)
    assert rule is not None and rule.allows(point) is allowed


def test_other_buildings_go_anywhere() -> None:
    assert placement_rule("barracks", [_TOWN_CENTER], _TILE) is None


def test_the_next_mill_needs_a_place_that_takes_in_food_in_view() -> None:
    rule = placement_rule("mill", [{"id": "h", "class": "house", "center": (1500, 900)}], _TILE)
    assert rule is not None and not rule.allows((2000, 900))


def test_the_next_mill_keeps_away_from_one_nobody_detects() -> None:
    rule = placement_rule("mill", [_TOWN_CENTER], _TILE, remembered=[("mill", (2000, 900))])
    assert rule is not None and not rule.allows((2050, 900))


def test_other_buildings_leave_the_farm_ground_for_the_last() -> None:
    near, far = (1650, 900), (2000, 900)
    assert farm_ground_last([near, far], [_TOWN_CENTER], _TILE) == [far, near]


def test_the_order_stays_where_no_farm_ground_is_in_view() -> None:
    points = [(1650, 900), (2000, 900)]
    assert farm_ground_last(points, [], _TILE) == points


def test_a_castle_goes_where_it_protects_the_most_workplaces() -> None:
    outside, between = (3000, 900), (1850, 900)
    ranked = most_protected_first([outside, between], [_TOWN_CENTER, _MILL], _TILE)
    assert ranked == [between, outside]


def test_houses_are_no_workplaces() -> None:
    house = {"id": "h", "class": "house", "center": (1500, 900)}
    points = [(3000, 900), (1600, 900)]
    assert most_protected_first(points, [house], _TILE) == points
