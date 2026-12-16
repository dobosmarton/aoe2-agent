"""Help panels the game drew in the probe of 2026-12-15, Magyars in the Imperial Age.

Each fixture is a crop of a 3024x1898 frame, named `<button>_<left>_<top>.png` by
where it was cut. The crop is put back there on a black frame.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
from gameplay_agent.help_panel import ButtonHelp, Unread, read_help_panel
from gameplay_agent.policy.civilization import UniqueUnit
from PIL import Image

FRAME_SIZE = (3024, 1898)
FRAME_HEIGHT = FRAME_SIZE[1]
_FIXTURES = Path(__file__).parent / "fixtures/help_panel"
# The unique unit as the castle's Q panel (castle_q) shows it.
HUSZAR = UniqueUnit(
    "Magyar Huszar",
    "Magyar unique Cavalry. Strong vs. Siege Weapons. Weak vs. Spearman-line and Camel Riders.",
    (("food", 35), ("gold", 45)),
)


def frame(name: str) -> np.ndarray:
    """The probe frame with the panel of `name` (castle_q, ...) and black elsewhere."""
    path = next(_FIXTURES.glob(f"{name}_*.png"))
    left, top = (int(edge) for edge in path.stem.rsplit("_", 2)[1:])
    crop = np.asarray(Image.open(path).convert("RGB"))
    pixels = np.zeros((FRAME_HEIGHT, FRAME_SIZE[0], 3), dtype=np.uint8)
    pixels[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
    return pixels


@functools.cache
def reading(name: str) -> ButtonHelp | Unread:
    """The panel of `name` as the reader reads it; OCR runs once per panel."""
    return read_help_panel(frame(name))
