"""A menu or popup dims the game's fixed HUD artwork, and that is what is checked."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gameplay_agent import game_screen
from gameplay_agent.game_screen import game_result, hud_brightness, popup_open
from gameplay_agent.resource_ocr import Box, TextPiece
from PIL import Image

_FIXTURES = Path(__file__).parent / "fixtures" / "game_screen"


def _frame(bar: int, panel: int, *, world: int = 120) -> np.ndarray:
    """A 3024x1898 frame with the resource bar, bottom panel and world at set levels."""
    frame = np.full((1898, 3024, 3), world, dtype=np.uint8)
    frame[:80, :1288] = bar
    frame[1640:, 429:1400] = panel
    return frame


def test_the_hud_regions_are_measured() -> None:
    bar, panel = hud_brightness(_frame(66, 150))
    assert (bar, panel) == pytest.approx((66, 150), abs=1)


@pytest.mark.parametrize("world", [0, 120, 255])  # Night, grass, snow: the world doesn't count.
def test_a_normal_hud_is_not_a_popup(world: int) -> None:
    assert not popup_open(_frame(66, 150, world=world))


def test_the_main_menu_dims_both_regions() -> None:
    assert popup_open(_frame(13, 31))  # Measured with the Main Menu open.


def test_one_dark_region_alone_is_not_a_popup() -> None:
    assert not popup_open(_frame(13, 150))
    assert not popup_open(_frame(66, 31))


def _titled(monkeypatch: pytest.MonkeyPatch, *lines: str) -> None:
    pieces = [TextPiece(Box(0, 0, 1, 1), line) for line in lines]
    monkeypatch.setattr(game_screen, "read_text_lines", lambda _image: pieces)


def test_the_real_victory_title_is_read() -> None:
    """The title band of the game won on 2026-12-24, which the agent took for a stall."""
    title = np.asarray(Image.open(_FIXTURES / "victory_title.png").convert("RGB"))
    frame = _frame(28, 33, world=20)
    top, left = round(1898 * 0.36), round(3024 * 0.15)
    frame[top : top + title.shape[0], left : left + title.shape[1]] = title

    assert game_result(frame) == "victory"


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (("You have been defeated!",), "defeat"),
        (("YOU HAVE BEEN", "DEFEATED!"), "defeat"),
        (("YOUAREVICTORIOUS!",), "victory"),
        (("Quit Current Game", "Resign", "Save Game"), None),  # The Main Menu, as read.
        ((), None),
    ],
)
def test_the_title_tells_a_result_from_a_menu(
    monkeypatch: pytest.MonkeyPatch, lines: tuple[str, ...], expected: str | None
) -> None:
    _titled(monkeypatch, *lines)
    assert game_result(_frame(28, 33)) == expected


def test_a_bright_map_behind_the_result_does_not_hide_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the game won on 2026-12-29 the resource bar's place measured 40.4."""
    _titled(monkeypatch, "YOU ARE VICTORIOUS!")
    assert game_result(_frame(41, 4)) == "victory"


def test_a_lit_game_is_never_a_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """Text over play, such as a chat line, cannot end the game."""
    _titled(monkeypatch, "You are victorious!")
    assert game_result(_frame(66, 150)) is None
