"""The messages the game writes at the top left of the map, such as an attack warning.

On 67 frames of the game of 2026-12-27 the warning was read in every minute of the 2
attacks on the base, and never in the quiet minutes between them. It is evidence the
minimap can't give: it also shows when the attackers are too few to see there.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .hud_layout import HudArea, Rect
from .resource_ocr import read_text_lines

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

# Room for the 6 lines the game shows at most, measured on 3024x1898 frames.
_MESSAGES = HudArea("left", "top", Rect(20, 262, 640, 448))
# "--Warning: You are being attacked by": a letter or two is sometimes read wrongly.
_ATTACK_WARNING = re.compile(r"warning.*attack", re.IGNORECASE)


def attack_warned(frame: NDArray[np.uint8]) -> bool:
    """Whether an RGB frame shows the game's warning that the player is attacked."""
    lines = read_text_lines(_MESSAGES.cut_from(frame))
    return any(_ATTACK_WARNING.search(line.text) for line in lines)


__all__ = ["attack_warned"]
