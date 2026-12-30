"""Which soldiers a selection holds, by the pictures the selection panel shows.

With several units selected the panel shows one picture for each, 15 in a row and 60 at
most, sorted by unit. The number of them covers the upper left of the first picture. A
click on a picture with ctrl and shift held takes every unit of its kind out of the
selection, so the agent can order those that fight units and leave the siege units. With
ctrl alone it takes out that one unit, so a guard can stay at home.
Several buildings of one kind show in the same way, so the pictures also count them.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias, cast

import cv2
import numpy as np
from PIL import Image

from .hud_layout import REFERENCE_HEIGHT
from .policy.traits import SIEGE_UNITS

if TYPE_CHECKING:
    from numpy.typing import NDArray

_PORTRAIT_DIR = Path(__file__).parent / "resource_ocr_assets" / "templates" / "unit_portraits"
# The pictures on a 3024x1898 frame: the first one's corner, the way to the next one and
# the next row, and the size of one.
_FIRST_CORNER = (477, 1660)
_STEP = (55.2, 51.6)
_PICTURE_SIZE = 46
_PER_ROW = 15
_ROWS = 4
# The samples are cut from inside a picture, clear of the number and the life bar. They are
# looked for this far around their place.
_SAMPLE_CORNER = (16, 8)
_SEARCH_REACH = 4
# Lowest match that counts as that unit. In 296 frames of selected soldiers the 212 siege
# units matched at 0.77 or more, and the other 1,476 below 0.5.
_MATCH_THRESHOLD = 0.65
# At the lower edge of each picture a life bar runs from side to side, blue for the life
# left and black for the life lost: these rows, and this share of their pixels. Below it
# the light panel shows again. The panel of a single unit has no such bar there.
_BAR_ROWS = (38, 41)
_PANEL_ROWS = (45, 47)
# The columns inside a picture's border.
_INNER_COLUMNS = (4, 42)
_BAR_BLUE = (125, 163, 228)
_BAR_TOLERANCE = 40
_DARK_LEVEL = 60
_LIGHT_LEVEL = 90
_BAR_SHARE = 0.9


_Point: TypeAlias = tuple[int, int]


@dataclass(frozen=True, slots=True)
class SelectedArmy:
    """The soldiers in a selection: the middle of the picture of each one that fights units,
    and of each siege unit. None of either for a single unit, whose panel has another
    layout."""

    fighting: tuple[_Point, ...] = ()
    siege: tuple[_Point, ...] = ()

    @property
    def fighters(self) -> int:
        return len(self.fighting)

    @property
    def soldiers(self) -> int:
        return self.fighters + len(self.siege)

    def lost_only_siege_of(self, before: SelectedArmy) -> bool:
        """Whether this is `before` without some of its siege units and with all others.
        One soldier left alone shows no picture."""
        alone = before.fighters == 1 and self.soldiers == 0
        kept = self.fighters == before.fighters and len(self.siege) < len(before.siege)
        return alone or kept


def count_pictures(frame: NDArray[np.uint8]) -> int:
    """How many units or buildings the selection panel of an RGB frame shows a picture of:
    0 for a single one, whose panel has another layout."""
    return len(_pictures(frame))


def read_selected_army(frame: NDArray[np.uint8]) -> SelectedArmy:
    """The soldiers the selection panel of an RGB frame shows."""
    half = _picture_size(len(frame)) // 2
    fighting: list[_Point] = []
    siege: list[_Point] = []
    for corner in _pictures(frame):
        group = siege if _shows_siege(frame, corner) else fighting
        group.append((corner[0] + half, corner[1] + half))
    return SelectedArmy(tuple(fighting), tuple(siege))


def _pictures(frame: NDArray[np.uint8]) -> list[_Point]:
    """The upper left corner of each picture the panel shows."""
    return list(
        itertools.takewhile(lambda corner: _shows_picture(frame, corner), _corners(len(frame)))
    )


def _corners(frame_height: int) -> list[_Point]:
    """The upper left corner of every place a picture can be at."""
    scale = frame_height / REFERENCE_HEIGHT
    return [
        (
            round((_FIRST_CORNER[0] + column * _STEP[0]) * scale),
            round((_FIRST_CORNER[1] + row * _STEP[1]) * scale),
        )
        for row in range(_ROWS)
        for column in range(_PER_ROW)
    ]


def _picture_size(frame_height: int) -> int:
    return round(_PICTURE_SIZE * frame_height / REFERENCE_HEIGHT)


def _shows_picture(frame: NDArray[np.uint8], corner: _Point) -> bool:
    """Whether a picture with its life bar is at `corner`."""
    bar = _rows(frame, corner, _BAR_ROWS)
    near_blue = np.abs(bar - np.asarray(_BAR_BLUE)) <= _BAR_TOLERANCE
    left = np.asarray(np.all(near_blue, axis=2), dtype=np.bool_)
    lost = np.asarray(np.all(bar < _DARK_LEVEL, axis=2), dtype=np.bool_)
    if np.mean(left | lost) < _BAR_SHARE:
        return False
    return bool(np.mean(_rows(frame, corner, _PANEL_ROWS)) >= _LIGHT_LEVEL)


def _rows(frame: NDArray[np.uint8], corner: _Point, rows: tuple[int, int]) -> NDArray[np.int16]:
    """The pixels inside a picture between two of its rows, given at the reference height."""
    scale = len(frame) / REFERENCE_HEIGHT
    top, bottom = (corner[1] + round(row * scale) for row in rows)
    left, right = (corner[0] + round(column * scale) for column in _INNER_COLUMNS)
    return frame[top:bottom, left:right].astype(np.int16)


def _shows_siege(frame: NDArray[np.uint8], corner: _Point) -> bool:
    """Whether the picture at `corner` is that of a siege unit."""
    scale = len(frame) / REFERENCE_HEIGHT
    reach = max(round(_SEARCH_REACH * scale), 1)
    x = corner[0] + round(_SAMPLE_CORNER[0] * scale) - reach
    y = corner[1] + round(_SAMPLE_CORNER[1] * scale) - reach
    return any(
        _best_match(frame[y : y + len(sample) + 2 * reach, x : x + len(sample) + 2 * reach], sample)
        >= _MATCH_THRESHOLD
        for sample in _siege_samples(len(frame))
    )


def _best_match(window: NDArray[np.uint8], sample: NDArray[np.uint8]) -> float:
    if len(window) < len(sample) or window.shape[1] < sample.shape[1]:
        return 0.0
    scores = cv2.matchTemplate(np.ascontiguousarray(window), sample, cv2.TM_CCOEFF_NORMED)
    _, best, _, _ = cv2.minMaxLoc(scores)
    return best


@functools.cache
def _siege_samples(frame_height: int) -> tuple[NDArray[np.uint8], ...]:
    """The samples of the siege units' pictures, scaled to a frame of this height."""
    scale = frame_height / REFERENCE_HEIGHT
    samples: list[NDArray[np.uint8]] = []
    for unit in sorted(SIEGE_UNITS):
        sample = np.asarray(
            Image.open(_PORTRAIT_DIR / f"{unit}.png").convert("RGB"), dtype=np.uint8
        )
        side = round(cast("int", sample.shape[0]) * scale)  # numpy types shape as Any
        resized = cv2.resize(sample, (side, side), interpolation=cv2.INTER_AREA)
        samples.append(np.asarray(resized, dtype=np.uint8))
    return tuple(samples)


__all__ = ["SelectedArmy", "count_pictures", "read_selected_army"]
