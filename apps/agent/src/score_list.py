"""Which players are out of the game, as the score list beside the minimap shows it.

The list has one row for each player, with the name and the score in the player's
colour. The game crosses out the row of a player that is defeated or that resigned: a
thin line in the same colour runs from the icons to well left of the row. The buildings
of such a player can stay on the minimap for the rest of the game, so the minimap doesn't
tell: on 2026-12-27 the army went 17 times to a player that was already out.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np

from .hud_layout import REFERENCE_HEIGHT, HudArea, Rect

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from .players import EnemyColor

# The list on a 3024x1898 frame, with room for eight rows, up to its civilization icons.
_LIST = HudArea("right", "bottom", Rect(2380, 1258, 2930, 1608))
# A line is 2 to 3 pixels thick. Beside the row's text it stands alone for 40 or more
# pixels, and no letter has a stroke that long.
_LINE_LENGTH = 32
# This many rows above and below the line it is darker by this much, in the brightest
# channel. The panel behind the list darkens the map, so little else is that bright.
_LINE_MARGIN = 5
_LEAST_LINE_MARGIN = 2
_LINE_CONTRAST = 60
# The hue of each colour's line, in OpenCV's half degrees, and how far off it can be.
_HUES: Mapping[EnemyColor, int] = MappingProxyType(
    {"red": 0, "yellow": 30, "green": 52, "cyan": 84}
)
_HUE_TOLERANCE = 9
_HUES_AROUND = 180
# The panel's own border is a line too, but it is grey.
_MIN_SATURATION = 60


def players_out(frame: NDArray[np.uint8]) -> frozenset[EnemyColor]:
    """The enemies whose row of an RGB frame's score list is crossed out."""
    rows = _LIST.cut_from(frame)
    scale = cast("int", frame.shape[0]) / REFERENCE_HEIGHT  # numpy types shape as Any
    colored = cv2.cvtColor(rows, cv2.COLOR_RGB2HSV).astype(np.int16)
    thin = _thin_bright(colored[:, :, 2], max(round(_LINE_MARGIN * scale), _LEAST_LINE_MARGIN))
    thin &= colored[:, :, 1] >= _MIN_SATURATION
    length = round(_LINE_LENGTH * scale)
    return frozenset(
        color for color, hue in _HUES.items() if _has_run(thin & _of_hue(colored, hue), length)
    )


def _thin_bright(brightness: NDArray[np.int16], margin: int) -> NDArray[np.bool_]:
    """The pixels much brighter than those `margin` rows above and below them."""
    thin = np.zeros(brightness.shape, dtype=np.bool_)
    middle = brightness[margin:-margin]
    around = np.maximum(brightness[: -2 * margin], brightness[2 * margin :])
    thin[margin:-margin] = middle - around >= _LINE_CONTRAST
    return thin


def _of_hue(colored: NDArray[np.int16], hue: int) -> NDArray[np.bool_]:
    """The pixels whose hue is near `hue`; hues go around, so red is at both ends."""
    away = np.abs(colored[:, :, 0] - hue)
    return np.minimum(away, _HUES_AROUND - away) <= _HUE_TOLERANCE


def _has_run(matches: NDArray[np.bool_], length: int) -> bool:
    """Whether `length` pixels side by side in one row match."""
    runs = cv2.erode(matches.astype(np.uint8), np.ones((1, length), np.uint8), borderValue=(0,))
    return int(np.count_nonzero(runs)) > 0


__all__ = ["players_out"]
