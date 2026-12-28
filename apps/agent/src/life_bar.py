"""How much life the selected unit or building has left, from the bar under its picture.

The game draws no other sign the agent can read: a building that burns looks the same to
the detector. The bar is filled from the left in the player's own light blue, and the
rest is dark.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from .hud_layout import HudArea, Rect

if TYPE_CHECKING:
    from numpy.typing import NDArray

# The inside of the bar on a 3024x1898 frame.
_BAR = HudArea("left", "bottom", Rect(464, 1779, 554, 1783))
# The filled part is about (120, 155, 225), and the empty part (55, 28, 28).
_MIN_FILLED_BLUE = 140
_MAX_EMPTY_BLUE = 80
# How many of the bar's columns must be clearly one or the other: else no bar shows.
_MIN_CLEAR_SHARE = 0.9


def life_left(frame: NDArray[np.uint8]) -> float | None:
    """The share of life the selection on an RGB frame has left, from 0 to 1; None when
    no bar shows, as with nothing selected."""
    # numpy's stubs type median() and tolist() as Any
    blues = cast("NDArray[np.float64]", np.median(_BAR.cut_from(frame)[:, :, 2], axis=0))
    columns = cast("list[float]", blues.tolist())
    filled = [blue >= _MIN_FILLED_BLUE for blue in columns]
    count = sum(filled)
    clear = count + sum(blue <= _MAX_EMPTY_BLUE for blue in columns)
    # The fill starts at the left edge: a light patch elsewhere is no bar.
    if count == 0 or not all(filled[:count]) or clear < len(columns) * _MIN_CLEAR_SHARE:
        return None
    return count / len(columns)


__all__ = ["life_left"]
