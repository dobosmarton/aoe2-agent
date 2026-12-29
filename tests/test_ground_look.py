"""Smooth ground goes first, rough ground last, and nothing is built on water."""

from __future__ import annotations

import numpy as np
from gameplay_agent.ground_look import Plot, smooth_ground_first

_PLOT = Plot(tiles=3, tile_width=95.0)
_FARM, _GRASS, _LAKE, _FAR_GRASS = (500, 500), (1200, 500), (1900, 500), (1200, 1200)


def _frame() -> np.ndarray:
    """Grass with a field of rows around `_FARM` and water around `_LAKE`."""
    frame = np.full((1898, 3024, 3), (90, 120, 60), dtype=np.uint8)
    for row in range(350, 650, 10):
        frame[row : row + 4, 300:700] = (190, 170, 90)
    frame[350:650, 1700:2100] = (60, 90, 165)
    return frame


def test_rough_ground_comes_after_all_smooth_ground() -> None:
    points = [_FARM, _GRASS, _FAR_GRASS]
    assert smooth_ground_first(_frame(), points, _PLOT) == [_GRASS, _FAR_GRASS, _FARM]


def test_water_is_left_out() -> None:
    assert smooth_ground_first(_frame(), [_LAKE, _GRASS], _PLOT) == [_GRASS]


def test_a_field_under_a_part_of_the_plot_makes_it_rough() -> None:
    beside = (_FARM[0] + 200, _FARM[1])
    assert smooth_ground_first(_frame(), [beside, _GRASS], _PLOT) == [_GRASS, beside]


def test_without_a_spot_there_is_nothing_to_rank() -> None:
    assert smooth_ground_first(_frame(), [], _PLOT) == []
