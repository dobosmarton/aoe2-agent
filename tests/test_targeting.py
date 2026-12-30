"""Where a click reaches an object: off the HUD panels and clear of other objects."""

from __future__ import annotations

import pytest
from gameplay_agent.entity_snapshot import EntitySnapshot
from gameplay_agent.hud_layout import hud_layout_for
from gameplay_agent.targeting import click_point, gather_target, takes_click_from

_LAYOUT = hud_layout_for(3024, 1898)
_TILE = 88.0


def _thing(
    identifier: str, cls: str, box: tuple[float, float, float, float], confidence: float = 0.9
) -> EntitySnapshot:
    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    return EntitySnapshot(identifier, cls, box, center, confidence)


_MINE_UNDER_TOP_BORDER = _thing("mine", "gold_mine", (1980, 20, 2110, 110))


def test_an_object_partly_under_a_panel_is_clicked_on_its_visible_part() -> None:
    found = click_point(_MINE_UNDER_TOP_BORDER, [], _LAYOUT)
    assert found is not None and _LAYOUT.on_map(found.point)


def test_an_object_wholly_under_a_panel_has_no_click_point() -> None:
    under_resource_bar = _thing("mine", "gold_mine", (500, 10, 600, 80))
    assert click_point(under_resource_bar, [], _LAYOUT) is None


_TREE = _thing("tree", "tree", (1000, 700, 1100, 900))
_HOUSE_IN_FRONT = _thing("house", "house", (950, 780, 1150, 950))


def test_a_click_point_moves_off_a_building_in_front() -> None:
    found = click_point(_TREE, [_HOUSE_IN_FRONT], _LAYOUT)
    assert found is not None and found.point[1] < 780


def test_a_point_moved_off_a_building_in_front_is_clear() -> None:
    found = click_point(_TREE, [_HOUSE_IN_FRONT], _LAYOUT)
    assert found is not None and found.clear


def test_a_villager_with_a_soldier_in_front_is_not_clear() -> None:
    villager = _thing("v", "villager", (1000, 700, 1030, 750))
    spearman = _thing("s", "spearman_line", (995, 695, 1035, 755))
    found = click_point(villager, [spearman], _LAYOUT)
    assert found is not None and not found.clear


def test_a_point_a_pixel_off_another_box_is_not_clear() -> None:
    # Boxes are a few pixels off the drawn sprite, so a sliver beside one is no target.
    villager = _thing("v", "villager", (990, 685, 1010, 715))
    cow = _thing("cow", "cow", (985, 690, 1030, 720))
    found = click_point(villager, [cow], _LAYOUT)
    assert found is not None and not found.clear


@pytest.mark.parametrize(
    ("target", "other", "takes"),
    [
        ("tree", "tree", False),
        ("sheep", "goat", False),  # Either serves a click meant for food.
        ("villager", "tree", False),  # A unit is drawn above the ground it stands on.
        ("villager", "farm", True),  # A farmer walks its field off the click.
        ("villager", "spearman_line", True),
        ("villager", "cow", True),
        ("tree", "villager", True),
        ("gold_mine", "mining_camp", True),
        ("sheep", "town_center", False),  # It is eaten in front of the building.
        ("villager", "town_center", True),
    ],
)
def test_which_objects_take_a_click(target: str, other: str, takes: bool) -> None:
    assert takes_click_from(target, other) is takes


def test_the_nearest_reachable_resource_is_the_gather_target() -> None:
    near_but_hidden = _thing("near", "gold_mine", (500, 10, 600, 80))
    far = _thing("far", "gold_mine", (2000, 1000, 2100, 1080))
    target = gather_target([near_but_hidden, far], "gold", (700, 300), _LAYOUT, _TILE)
    assert target is not None and target.entity_id == "far"


def test_a_resource_covered_by_another_object_is_not_a_gather_target() -> None:
    sheep = _thing("sheep", "sheep", (1470, 770, 1530, 830))
    villager = _thing("v", "villager", (1465, 765, 1535, 835))
    assert gather_target([sheep, villager], "food", (1500, 800), _LAYOUT, _TILE) is None


def test_an_unsure_detection_is_not_a_gather_target() -> None:
    tree = _thing("tree", "tree", (1000, 700, 1100, 900), confidence=0.3)
    assert gather_target([tree], "wood", (1000, 800), _LAYOUT, _TILE) is None


_CAMP = _thing("camp", "lumber_camp", (1900, 850, 2060, 950))


def test_a_tree_beside_a_camp_goes_before_a_nearer_one() -> None:
    near = _thing("near", "tree", (900, 800, 1000, 900))
    beside_camp = _thing("beside", "tree", (2100, 800, 2200, 900))
    target = gather_target([_CAMP, near, beside_camp], "wood", (950, 850), _LAYOUT, _TILE)
    assert target is not None and target.entity_id == "beside"


def test_a_forest_is_as_far_from_a_camp_as_the_click_on_it() -> None:
    lone_tree = _thing("lone", "tree", (1500, 850, 1560, 950))
    forest = _thing("forest", "tree", (2080, 300, 2900, 900))  # The click goes to its middle.
    target = gather_target([_CAMP, lone_tree, forest], "wood", (2400, 600), _LAYOUT, _TILE)
    assert target is not None and target.entity_id == "lone"


def test_a_camp_of_another_kind_draws_no_woodcutter() -> None:
    mining_camp = _thing("mines", "mining_camp", (1900, 850, 2060, 950))
    near = _thing("near", "tree", (900, 800, 1000, 900))
    beside_mines = _thing("beside", "tree", (2100, 800, 2200, 900))
    target = gather_target([mining_camp, near, beside_mines], "wood", (950, 850), _LAYOUT, _TILE)
    assert target is not None and target.entity_id == "near"
