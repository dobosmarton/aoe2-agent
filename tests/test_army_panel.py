"""Which soldiers a selection holds, by the pictures in the selection panel."""

from __future__ import annotations

import pytest
from gameplay_agent.army_panel import SelectedArmy, count_pictures, read_selected_army
from gameplay_agent.policy.traits import is_siege_name

from tests.army_frames import blank, panel, paste

_PICTURE = (1000, 1700)
_FIVE = (_PICTURE,) * 5


def test_the_soldiers_of_a_mixed_army_are_counted() -> None:
    assert read_selected_army(paste(blank(), "selection_49")).fighters == 38


def test_its_siege_units_are_told_from_them() -> None:
    assert len(read_selected_army(paste(blank(), "selection_49")).siege) == 11


@pytest.mark.parametrize(("name", "pictures"), [("barracks_4", 4), ("life_full", 0)])
def test_several_buildings_show_a_picture_each(name: str, pictures: int) -> None:
    assert count_pictures(panel(name)) == pictures


@pytest.mark.parametrize("name", ["life_full", "life_777_of_2100", "nothing_selected"])
def test_a_panel_without_a_group_shows_no_army(name: str) -> None:
    assert read_selected_army(panel(name)) == SelectedArmy()


@pytest.mark.parametrize(
    ("before", "after", "worked"),
    [
        (SelectedArmy(_FIVE, (_PICTURE, _PICTURE)), SelectedArmy(_FIVE, (_PICTURE,)), True),
        (SelectedArmy(_FIVE, (_PICTURE,)), SelectedArmy(_FIVE), True),
        (SelectedArmy((_PICTURE,), (_PICTURE,)), SelectedArmy(), True),
        (SelectedArmy(_FIVE, (_PICTURE,)), SelectedArmy(_FIVE, (_PICTURE,)), False),
        (SelectedArmy(_FIVE, (_PICTURE,)), SelectedArmy(), False),
    ],
    ids=["one kind gone", "all gone", "one soldier left", "nothing changed", "soldiers gone"],
)
def test_a_click_worked_if_only_siege_units_left(
    before: SelectedArmy, after: SelectedArmy, worked: bool
) -> None:
    assert after.lost_only_siege_of(before) is worked


@pytest.mark.parametrize(
    ("name", "siege"),
    [("Capped Ram", True), ("Trebuchet (Packed)", True), ("Champion", False), (None, False)],
)
def test_a_siege_unit_is_known_by_its_name(name: str | None, siege: bool) -> None:
    assert is_siege_name(name) is siege
