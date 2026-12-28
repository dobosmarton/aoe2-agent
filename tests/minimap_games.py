"""The minimap of 2 whole games, one lost to the Standard AI and one won.

`standard_ai_loss.json` and `easy_ai_win.json` hold what the reader found on each
saved screenshot: the own base, every enemy square and every mine, with its area in the
lost game. The crops are the
minimap alone, cut from a 3024x1898 frame and named as in `army_frames`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from gameplay_agent.players import MineSquare, PlayerGroup, Surroundings
from PIL import Image

from tests.army_frames import blank

if TYPE_CHECKING:
    from collections.abc import Iterator

_FIXTURES = Path(__file__).parent / "fixtures/minimap"


@dataclass(frozen=True)
class Reading:
    seconds: float
    base: tuple[float, float]
    surroundings: Surroundings


def readings(game: str) -> Iterator[Reading]:
    """Every reading of `game` that shows the own base."""
    for row in json.loads((_FIXTURES / f"{game}.json").read_text()):
        if row["base"] is None:
            continue
        enemies = tuple(
            PlayerGroup(color, (0, 0), area, (x, y)) for color, area, x, y in row["enemies"]
        )
        mines = tuple(MineSquare(kind, (0, 0), (x, y), *area) for kind, x, y, *area in row["mines"])
        yield Reading(row["t"], tuple(row["base"]), Surroundings(enemies, mines))


def frame(name: str) -> np.ndarray:
    """A frame with the minimap crop called `name` where it was cut."""
    path = next(_FIXTURES.glob(f"{name}_*.png"))
    left, top = (int(edge) for edge in path.stem.rsplit("_", 2)[1:])
    crop = np.asarray(Image.open(path).convert("RGB"))
    pixels = blank()
    pixels[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
    return pixels
