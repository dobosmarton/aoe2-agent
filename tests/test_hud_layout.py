"""The HUD panels scale with the window height and stay against their edges."""

from __future__ import annotations

import pytest
from gameplay_agent.hud_layout import Rect, hud_layout_for


@pytest.mark.parametrize(
    ("point", "on_map"),
    [
        ((1500, 900), True),
        ((2046, 62), True),  # Below the thin top border between the corner panels.
        ((2046, 30), False),  # On the top border.
        ((600, 50), False),  # The resource bar.
        ((700, 1700), False),  # The selection panel.
        ((2100, 1700), True),  # Map between the bottom-left panels and the minimap.
        ((1600, 1560), False),  # The hint a command shows while it waits for a click.
        ((1600, 1860), False),  # The bottom border.
        ((2700, 1700), False),  # The minimap.
        ((20, 900), False),  # The left edge, where the camera scrolls.
    ],
)
def test_the_panels_of_a_native_size_frame_are_not_map(
    point: tuple[int, int], on_map: bool
) -> None:
    assert hud_layout_for(3024, 1898).on_map(point) is on_map


@pytest.mark.parametrize(
    ("point", "on_map"),
    [
        ((3600 - 300, 1700), False),  # The minimap, kept in its corner.
        ((2700, 1700), True),  # Where the minimap is in a narrower window.
    ],
)
def test_a_wider_window_keeps_the_minimap_in_its_corner(
    point: tuple[int, int], on_map: bool
) -> None:
    assert hud_layout_for(3600, 1898).on_map(point) is on_map


@pytest.mark.parametrize(
    ("point", "on_map"),
    [
        ((300, 25), False),  # The resource bar, half as deep.
        ((1023, 31), True),  # Below the top border, half as deep.
    ],
)
def test_a_smaller_window_scales_the_panels(point: tuple[int, int], on_map: bool) -> None:
    assert hud_layout_for(1512, 949).on_map(point) is on_map


def test_a_building_reaching_under_a_panel_is_not_clear_of_it() -> None:
    layout = hud_layout_for(3024, 1898)
    assert not layout.clear_of_panels(Rect(1300, 1550, 1500, 1650))


def test_a_building_on_open_map_is_clear_of_the_panels() -> None:
    layout = hud_layout_for(3024, 1898)
    assert layout.clear_of_panels(Rect(1400, 800, 1600, 950))


def test_the_selection_panel_point_is_on_a_panel() -> None:
    layout = hud_layout_for(3024, 1672)
    assert not layout.on_map(layout.selection_panel_point)


def test_ground_beyond_the_frame_is_not_clear_of_the_panels() -> None:
    layout = hud_layout_for(3024, 1898)
    assert not layout.clear_of_panels(Rect(-300, 800, -100, 950))


def test_the_selection_panel_point_scales_with_the_window() -> None:
    assert hud_layout_for(1512, 949).selection_panel_point == (378, 879)
