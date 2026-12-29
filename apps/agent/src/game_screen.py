"""Whether the game is showing a menu, a popup or its result over play.

AoE2 dims everything behind its in-game menus. The resource bar and the bottom
panel are fixed HUD artwork, so their brightness doesn't depend on the map: on the
Mac at 3024x1898 they measured 66 and 150-156 across eight scenes, and 13 and 31
with the Main Menu open. Input sent then lands on the menu instead (the screen's
centre is its Load Game button), and Escape doesn't close it.

The victory and defeat screens hide that artwork and show the dimmed map in its place, so
without this check a finished game looks like a stalled economy. The resource bar's place
then is as bright as the map behind it: it measured 28 after one game, and 40 over grass
and water after another. The panel's place measured 33 and 4.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

import numpy as np

from .resource_ocr import read_text_lines

Frame: TypeAlias = np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]
GameResult: TypeAlias = Literal["victory", "defeat"]

HUD_BAR_ROWS = 80
HUD_BAR_WIDTH = 0.426  # Share of the frame's width the resource bar covers.
PANEL_ROWS = 258  # The bottom panel, counted up from the frame's bottom edge.
PANEL_COLUMNS = (0.142, 0.463)
# Halfway between dimmed and normal, in mean RGB brightness.
HUD_BAR_LIT = 40.0
PANEL_LIT = 90.0

# Where the result screen puts its title, as shares of the frame.
TITLE_ROWS = (0.36, 0.50)
TITLE_COLUMNS = (0.15, 0.85)
# The game's own titles are "You are victorious!" and "You have been defeated!". Menus
# dim the game too, so only the title tells them apart.
_TITLES: tuple[tuple[str, GameResult], ...] = (
    ("victorious", "victory"),
    ("defeated", "defeat"),
)


def hud_brightness(rgb: Frame) -> tuple[float, float]:
    """Mean brightness of the resource bar and of the bottom panel."""
    height, width, _ = rgb.shape
    bar = rgb[:HUD_BAR_ROWS, : round(width * HUD_BAR_WIDTH)]
    panel = rgb[
        max(0, height - PANEL_ROWS) :,
        round(width * PANEL_COLUMNS[0]) : round(width * PANEL_COLUMNS[1]),
    ]
    return float(np.mean(bar)), float(np.mean(panel))


def popup_open(rgb: Frame) -> bool:
    """True when the game is dimmed behind a menu or popup."""
    bar, panel = hud_brightness(rgb)
    return bar < HUD_BAR_LIT and panel < PANEL_LIT


def game_result(rgb: Frame) -> GameResult | None:
    """How the game ended, read from the result screen's title. None while it is on."""
    _, panel = hud_brightness(rgb)
    if panel >= PANEL_LIT:
        return None

    title = _title(rgb)
    return next((result for word, result in _TITLES if word in title), None)


def _title(rgb: Frame) -> str:
    """The text where the result screen puts its title, in small letters."""
    height, width, _ = rgb.shape
    band = rgb[
        round(height * TITLE_ROWS[0]) : round(height * TITLE_ROWS[1]),
        round(width * TITLE_COLUMNS[0]) : round(width * TITLE_COLUMNS[1]),
    ]
    return " ".join(piece.text for piece in read_text_lines(band)).lower()


__all__ = ["GameResult", "game_result", "hud_brightness", "popup_open"]
