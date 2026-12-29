"""Which farms in view nobody works on."""

from __future__ import annotations

import pytest
from gameplay_agent.farms import free_farms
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


@pytest.mark.parametrize(
    ("villager", "free"),
    [((1000, 1000), False), ((1100, 1020), False), ((1300, 1000), True)],
    ids=["in the middle", "near the edge", "beside it"],
)
def test_a_farm_is_free_without_a_villager_on_it(villager: tuple[int, int], free: bool) -> None:
    found = free_farms([_farm("f", 1000), _villager(*villager)], _TILE)
    assert ("f" in found) is free


@pytest.mark.parametrize(
    "farm",
    [_farm("f", 1000, sure=0.5), _farm("f", 1000, tiles=1.5)],
    ids=["unsure", "too small"],
)
def test_only_a_sure_farm_counts(farm: dict[str, object]) -> None:
    assert not free_farms([farm], _TILE)


@pytest.mark.parametrize(
    ("villager", "free"),
    [((1250, 1000), False), ((1500, 1000), True)],
    ids=["on one of them", "beside them"],
)
def test_farms_in_one_box_are_free_without_a_villager(
    villager: tuple[int, int], free: bool
) -> None:
    found = free_farms([_farm("f", 1000, tiles=6.6), _villager(*villager)], _TILE)
    assert ("f" in found) is free


def test_a_farm_that_goes_up_waits_for_its_builder() -> None:
    assert not free_farms([_farm("f", 1000)], _TILE, [Rect(800, 900, 1200, 1100)])
