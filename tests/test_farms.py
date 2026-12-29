"""Which farms are in view, and which of them a villager works."""

from __future__ import annotations

import pytest
from gameplay_agent.farms import farms_in_view
from gameplay_agent.hud_layout import Rect

_TILE = 100.0


def _farm(identifier: str, x: int, *, tiles: float = 2.8, sure: float = 0.8) -> dict[str, object]:
    half = tiles * _TILE / 2
    return {
        "id": identifier,
        "class": "farm",
        "bbox": (x - half, 1000 - half / 2, x + half, 1000 + half / 2),
        "center": (x, 1000),
        "confidence": sure,
    }


def _villager(x: int, feet: int) -> dict[str, object]:
    return {
        "id": f"v{x}",
        "class": "villager",
        "bbox": (x - 15, feet - 50, x + 15, feet),
        "center": (x, feet - 25),
        "confidence": 0.7,
    }


def _worked(*entities: dict[str, object]) -> list[bool]:
    return [farm.worked for farm in farms_in_view(entities, _TILE)]


@pytest.mark.parametrize(
    ("villager", "worked"),
    [((1000, 1000), True), ((1100, 1020), True), ((1300, 1000), False)],
    ids=["in the middle", "near the edge", "beside it"],
)
def test_a_farm_with_a_villager_on_it_is_worked(villager: tuple[int, int], worked: bool) -> None:
    assert _worked(_farm("f", 1000), _villager(*villager)) == [worked]


@pytest.mark.parametrize(
    "farm",
    [_farm("f", 1000, sure=0.5), _farm("f", 1000, tiles=1.5)],
    ids=["unsure", "too small"],
)
def test_only_a_sure_farm_counts(farm: dict[str, object]) -> None:
    assert _worked(farm) == []


@pytest.mark.parametrize(
    ("villager", "worked"),
    [((1250, 1000), True), ((1500, 1000), False)],
    ids=["on one of them", "beside them"],
)
def test_farms_in_one_box_are_worked_with_a_villager_on_them(
    villager: tuple[int, int], worked: bool
) -> None:
    assert _worked(_farm("f", 1000, tiles=6.6), _villager(*villager)) == [worked]


def test_a_farm_that_goes_up_is_worked_by_its_builder() -> None:
    (farm,) = farms_in_view([_farm("f", 1000)], _TILE, [Rect(800, 900, 1200, 1100)])
    assert farm.worked
