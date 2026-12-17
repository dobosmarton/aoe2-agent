"""Each player's groups on the minimap, as the probe frame and drawn frames show them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import pytest
from gameplay_agent.minimap import read_minimap
from gameplay_agent.players import ENEMY_COLORS, OWN_COLOR, PlayerGroup

from tests.army_frames import blank, minimap

if TYPE_CHECKING:
    import numpy as np

# Inside the probe frame's minimap diamond, away from every player.
_EMPTY_GROUND = (2724, 1880)


def _largest(groups: tuple[PlayerGroup, ...], color: str) -> PlayerGroup:
    return next(group for group in groups if group.color == color)


def _with_square(rgb: tuple[int, int, int], centre: tuple[int, int], side: int) -> np.ndarray:
    pixels = blank()
    x, y = centre
    half = side // 2
    pixels[y - half : y - half + side, x - half : x - half + side] = rgb
    return pixels


def test_every_player_in_the_probe_game_shows() -> None:
    colors = {group.color for group in read_minimap(minimap())}
    assert colors == {"blue", "red", "green", "yellow", "cyan"}


def test_the_largest_group_is_the_own_base() -> None:
    assert read_minimap(minimap())[0].color == OWN_COLOR


@pytest.mark.parametrize(
    ("color", "point"),
    [("red", (2846, 1713)), ("yellow", (2688, 1829)), ("cyan", (2684, 1675))],
)
def test_a_base_is_found_where_the_probe_showed_it(color: str, point: tuple[int, int]) -> None:
    found = _largest(read_minimap(minimap()), color).point
    assert abs(found[0] - point[0]) <= 2 and abs(found[1] - point[1]) <= 2


def test_a_gold_mine_is_no_yellow_player() -> None:
    assert read_minimap(_with_square((245, 201, 68), _EMPTY_GROUND, 12)) == ()


def test_the_river_is_no_blue_player() -> None:
    assert read_minimap(_with_square((48, 80, 176), _EMPTY_GROUND, 12)) == ()


def test_a_lone_square_is_no_group() -> None:
    assert read_minimap(_with_square((232, 51, 35), _EMPTY_GROUND, 3)) == ()


def test_colour_outside_the_diamond_is_not_read() -> None:
    """The box around the diamond holds the HUD's corners, not the map."""
    assert read_minimap(_with_square((232, 51, 35), (2475, 1625), 12)) == ()


def test_a_group_is_read_inside_the_diamond() -> None:
    groups = read_minimap(_with_square((232, 51, 35), _EMPTY_GROUND, 12))
    assert [group.color for group in groups] == ["red"]


def test_the_minimap_is_found_on_a_smaller_frame() -> None:
    small = cv2.resize(minimap(), (2690, 1672), interpolation=cv2.INTER_AREA)
    assert {group.color for group in read_minimap(small)} == set(ENEMY_COLORS) | {OWN_COLOR}


def test_the_diamond_s_top_corner_is_the_map_s_corner() -> None:
    groups = read_minimap(_with_square((232, 51, 35), (2724, 1622), 8))
    assert groups[0].place == pytest.approx((0.0, 0.0), abs=0.05)


def test_distance_is_measured_in_map_widths() -> None:
    groups = read_minimap(minimap())
    base, yellow = groups[0], _largest(groups, "yellow")
    assert base.distance_to(yellow) == pytest.approx(0.44, abs=0.02)
