"""A command button's help panel says what the button buys and at what price."""

from __future__ import annotations

from gameplay_agent.help_panel import ButtonHelp, Unread, button_point, read_help_panel

from tests.help_panel_frames import FRAME_HEIGHT, HUSZAR, frame, reading


def _help(name: str) -> ButtonHelp:
    help_ = reading(name)
    assert isinstance(help_, ButtonHelp), help_
    return help_


# ---------------------------------------------------------------------------
# What the panel says
# ---------------------------------------------------------------------------


def test_the_unique_unit_panel_names_the_unit() -> None:
    assert _help("castle_q").name == HUSZAR.name


def test_the_unique_unit_panel_gives_its_price() -> None:
    assert _help("castle_q").cost == HUSZAR.cost


def test_the_description_leaves_out_the_grey_upgrade_notes_and_the_stats() -> None:
    assert _help("castle_q").description == HUSZAR.description


def test_the_panel_names_its_hotkey() -> None:
    assert _help("castle_q").hotkey == "q"


def test_a_cost_wrapped_onto_the_next_line_is_read_whole() -> None:
    assert _help("castle_a").cost == (("food", 800), ("gold", 600))


def test_an_icon_is_not_read_as_an_amount() -> None:
    """Without blanking, OCR read this panel's meat icon as a "2"."""
    assert _help("castle_s").cost == (("food", 200), ("gold", 300))


def test_wood_and_stone_icons_are_told_apart() -> None:
    assert _help("university_w").cost == (("wood", 200), ("stone", 50))


def test_a_map_tooltip_is_not_a_button_panel() -> None:
    """With the cursor over a building, the panel says only "Click to select this building."."""
    assert isinstance(reading("castle_selected"), Unread)


def test_a_price_whose_icon_is_missing_is_not_guessed() -> None:
    pixels = frame("castle_q")
    pixels[1083:1119, 684:725] = 0  # The gold icon.
    assert isinstance(read_help_panel(pixels), Unread)


# ---------------------------------------------------------------------------
# Where each button is
# ---------------------------------------------------------------------------


def test_the_first_button_is_at_the_bottom_left() -> None:
    assert button_point("q", FRAME_HEIGHT) == (66, 1682)


def test_the_last_button_ends_the_third_row() -> None:
    assert button_point("b", FRAME_HEIGHT) == (362, 1824)


def test_buttons_move_with_the_window_height() -> None:
    assert button_point("q", 949) == (33, 841)


def test_a_key_outside_the_grid_has_no_button() -> None:
    assert button_point("p", FRAME_HEIGHT) is None
