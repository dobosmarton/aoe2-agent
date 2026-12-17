"""Command grids and a minimap the game drew in the army probe of 2026-12-17.

Each fixture is a crop of a 3024x1898 frame, named `<what>_<left>_<top>.png` by
where it was cut. The crop is put back there on a black frame.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

FRAME_SIZE = (3024, 1898)
_FIXTURES = Path(__file__).parent / "fixtures/army"
# What the command grid showed in each state.
GRIDS = (
    "idle_group",  # soldiers selected: Patrol in Q, nothing in G
    "attack_armed",  # attack-move waiting for a target: only the cancel X
    "ordered",  # soldiers with an order: Patrol and Stop
    "nothing_selected",  # an empty grid
    "town_center",  # the Town Center's own buttons
    "one_militia",  # one soldier, selected with comma alone
)


def blank() -> np.ndarray:
    return np.zeros((FRAME_SIZE[1], FRAME_SIZE[0], 3), dtype=np.uint8)


def paste(pixels: np.ndarray, name: str) -> np.ndarray:
    """`pixels` with the crop called `name` put back where it was cut."""
    path = next(_FIXTURES.glob(f"{name}_*.png"))
    left, top = (int(edge) for edge in path.stem.rsplit("_", 2)[1:])
    crop = np.asarray(Image.open(path).convert("RGB"))
    pasted = pixels.copy()
    pasted[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
    return pasted


def grid(state: str) -> np.ndarray:
    """A frame whose command grid is the one the game drew in `state`."""
    return paste(blank(), f"grid_{state}")


def minimap() -> np.ndarray:
    """A frame with the probe's minimap: five players in the Imperial Age."""
    return paste(blank(), "minimap_imperial")
