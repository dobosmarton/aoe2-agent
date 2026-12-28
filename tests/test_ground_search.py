"""Free ground anywhere in view, ranked, and a spread of it to hover."""

from __future__ import annotations

from math import dist

import numpy as np
import pytest
from gameplay_agent.ground_search import Ground, diamonds_meet, free_spots, spread
from gameplay_agent.hud_layout import Rect

_GROUND = Ground(half_width=50, half_height=25, area=Rect(0, 0, 1000, 600), step=25)


def _anywhere(_point: tuple[int, int]) -> bool:
    return True


def test_a_spot_whose_footprint_meets_an_obstacle_is_not_free() -> None:
    wall = (0.0, 0.0, 1000.0, 300.0)
    spots = free_spots(_GROUND, [wall], _anywhere, (500, 100))
    assert spots and all(y - _GROUND.half_height >= 300 for _x, y in spots)


def test_the_nearest_free_spot_comes_first() -> None:
    spots = free_spots(_GROUND, [], _anywhere, (500, 300))
    assert spots[0] == (500, 300)


def test_spots_the_caller_rules_out_are_left_out() -> None:
    spots = free_spots(_GROUND, [], lambda point: point[0] > 600, (500, 300))
    assert spots and all(x > 600 for x, _y in spots)


def test_no_room_in_the_area_means_no_spots() -> None:
    tiny = Ground(half_width=50, half_height=25, area=Rect(0, 0, 60, 40), step=25)
    assert free_spots(tiny, [], _anywhere, (30, 20)) == []


def test_a_spread_skips_neighbours_of_spots_taken() -> None:
    ranked = [(0, 0), (10, 0), (200, 0), (210, 0), (400, 0)]
    assert spread(ranked, spacing=100, limit=3) == [(0, 0), (200, 0), (400, 0)]


def test_a_spread_fills_up_with_neighbours_when_too_few_are_apart() -> None:
    ranked = [(0, 0), (10, 0), (20, 0)]
    taken = spread(ranked, spacing=100, limit=3)
    assert sorted(taken) == sorted(ranked)


def test_a_spread_of_free_spots_covers_the_view() -> None:
    spots = spread(free_spots(_GROUND, [], _anywhere, (500, 300)), spacing=100, limit=8)
    assert min(dist(a, b) for a in spots for b in spots if a != b) >= 100


@pytest.mark.parametrize(
    "box",
    [
        (440.0, 290.0, 460.0, 310.0),
        (540.0, 290.0, 560.0, 310.0),
        (490.0, 270.0, 510.0, 280.0),
        (490.0, 320.0, 510.0, 330.0),
    ],
    ids=["left", "right", "top", "bottom"],
)
def test_an_obstacle_on_any_side_of_the_footprint_blocks_it(
    box: tuple[float, float, float, float],
) -> None:
    # Each box reaches into one edge of the footprint at (500, 300).
    assert (500, 300) not in free_spots(_GROUND, [box], _anywhere, (500, 300))


# A farm of 280x140 pixels on the screen, and a Town Center as the detector boxes it.
_FARM_BOX = (1000.0, 500.0, 1280.0, 640.0)
_TOWN_CENTER_BOX = (1327.0, 852.0, 1693.0, 1074.0)


@pytest.mark.parametrize(
    ("box", "point", "meets"),
    [
        (_FARM_BOX, (1280, 640), False),
        (_FARM_BOX, (1210, 640), True),
        (_TOWN_CENTER_BOX, (1510, 800), False),
        (_TOWN_CENTER_BOX, (1510, 860), True),
    ],
    ids=["farm side by side", "farm overlaps", "behind the Town Center", "under its roof"],
)
def test_slanted_grounds_meet_only_where_they_overlap(
    box: tuple[float, float, float, float], point: tuple[int, int], meets: bool
) -> None:
    points, boxes = np.array([point]), np.array([box])
    assert bool(diamonds_meet(points, 140.0, 70.0, boxes)[0]) is meets
