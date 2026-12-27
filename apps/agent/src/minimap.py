"""Read the minimap: where each player's colour shows on it.

The minimap is a diamond in the frame's bottom-right corner. The game draws every
unit and building on it as a small square in its player's colour, so a base or an
army shows as a group of squares. Each group found here is a place an attack-move
can be sent to: a click on the minimap while attack-move waits for its target
orders it there without moving the camera (army probe, 2026-12-17).

The geometry and colours were measured on 3024x1898 Mac frames of one game: five
players on Highland, in the Imperial Age. Like the rest of the HUD (`hud_layout`),
the diamond keeps to the right and bottom edges and scales with the frame height.
Only the colours seen in that game are listed: purple, gray and orange were not
in it, and gray would first need telling apart from stone, which also shows grey.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple, cast

import cv2
import numpy as np

from .hud_layout import REFERENCE_HEIGHT
from .players import OWN_COLOR, MapPlace, MineKind, MineSquare, PlayerGroup, Surroundings

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from .game_profile import PlayerColor

# The diamond's centre as distances from the frame's right and bottom edges, and its
# half width and half height, at the reference height.
_CENTRE_FROM_RIGHT = 300.5
_CENTRE_FROM_BOTTOM = 145.0
_HALF_WIDTH = 273.5
_HALF_HEIGHT = 141.5

# The colour of each player's squares: the own colour and every enemy colour.
_PALETTE: Mapping[PlayerColor, tuple[int, int, int]] = MappingProxyType(
    {
        "blue": (0, 0, 245),
        "red": (232, 51, 35),
        "green": (116, 248, 75),
        "yellow": (253, 253, 84),
        "cyan": (117, 251, 226),
    }
)
# How far each channel of a pixel may be from a player's colour. Gold mines show as
# (245, 201, 68), 52 from yellow in green alone; the river as (48, 80, 176), 48 or
# more from blue in every channel.
_CHANNEL_TOLERANCE = 28
# Squares this close belong to one group, at the reference height.
_GROUP_GAP = 12
# A group covers at least this many pixels at the reference height: a lone square
# or two is a scout or a stray sheep, not a place worth an attack.
_MIN_GROUP_AREA = 20
# A mine's colour, and how far a channel may be from it. Measured on the frames of 2
# games. Stray grey pixels pass for stone too: `policy.sites` sorts them out over time.
_MINE_PALETTE: Mapping[MineKind, tuple[int, int, int]] = MappingProxyType(
    {"gold": (245, 201, 68), "stone": (150, 150, 150)}
)
_MINE_TOLERANCE = 16
# One mine's square, and one enemy unit's, at the reference height.
_MIN_MINE_AREA = 8
_MIN_SQUARE_AREA = 4


def read_minimap(frame: NDArray[np.uint8]) -> tuple[PlayerGroup, ...]:
    """Every player's groups on an RGB frame's minimap, largest first."""
    region, diamond = _minimap_region(frame)
    groups = [
        _group(color, blob, diamond)
        for color, rgb in _PALETTE.items()
        for blob in _blobs(_near(region, rgb), diamond, diamond.min_group_area)
    ]
    return tuple(sorted(groups, key=lambda group: group.area, reverse=True))


def read_surroundings(frame: NDArray[np.uint8]) -> Surroundings:
    """The enemies' squares of every size and the mines on an RGB frame's minimap."""
    region, diamond = _minimap_region(frame)
    enemies = tuple(
        _group(color, blob, diamond)
        for color, rgb in _PALETTE.items()
        if color != OWN_COLOR
        for blob in _blobs(_near(region, rgb), diamond, diamond.min_square_area)
    )
    mines = tuple(
        MineSquare(kind, blob.point, diamond.place(blob.x, blob.y))
        for kind, rgb in _MINE_PALETTE.items()
        for blob in _blobs(_near(region, rgb, _MINE_TOLERANCE), diamond, diamond.min_mine_area)
    )
    return Surroundings(enemies, mines)


def _minimap_region(frame: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], _Diamond]:
    """The box of an RGB frame that holds the minimap, and the diamond in it."""
    height, width = cast("tuple[int, int]", frame.shape[:2])
    diamond = _diamond(width, height)
    left, top, right, bottom = diamond.box
    return np.ascontiguousarray(frame[top:bottom, left:right]), diamond


@dataclass(frozen=True, slots=True)
class _Diamond:
    """The minimap on one frame size."""

    box: tuple[int, int, int, int]  # left, top, right, bottom in frame pixels
    inside: NDArray[np.bool_]  # which pixels of the box lie in the diamond
    centre: tuple[float, float]
    half_size: tuple[float, float]  # half width, half height
    group_gap: int
    min_group_area: int
    min_square_area: int
    min_mine_area: int

    def place(self, x: float, y: float) -> MapPlace:
        """Where a frame point lies on the map, along its edges from the top corner."""
        across = (x - self.centre[0]) / self.half_size[0]
        down = (y - self.centre[1]) / self.half_size[1]
        return ((1 + across + down) / 2, (1 - across + down) / 2)


@functools.cache
def _diamond(width: int, height: int) -> _Diamond:
    scale = height / REFERENCE_HEIGHT
    centre_x = width - _CENTRE_FROM_RIGHT * scale
    centre_y = height - _CENTRE_FROM_BOTTOM * scale
    half_width, half_height = _HALF_WIDTH * scale, _HALF_HEIGHT * scale
    left, top = max(int(centre_x - half_width), 0), max(int(centre_y - half_height), 0)
    right = min(int(centre_x + half_width) + 1, width)
    bottom = min(int(centre_y + half_height) + 1, height)
    rows = np.arange(top, bottom, dtype=np.float64).reshape(-1, 1)
    columns = np.arange(left, right, dtype=np.float64).reshape(1, -1)
    inside = np.abs(columns - centre_x) / half_width + np.abs(rows - centre_y) / half_height <= 1
    inside.setflags(write=False)
    return _Diamond(
        (left, top, right, bottom),
        inside,
        (centre_x, centre_y),
        (half_width, half_height),
        max(round(_GROUP_GAP * scale), 2),
        _scaled_area(_MIN_GROUP_AREA, scale),
        _scaled_area(_MIN_SQUARE_AREA, scale),
        _scaled_area(_MIN_MINE_AREA, scale),
    )


def _scaled_area(area: int, scale: float) -> int:
    """An area at the reference height as pixels of a frame `scale` times as high."""
    return max(round(area * scale * scale), 1)


def _near(
    region: NDArray[np.uint8], rgb: tuple[int, int, int], tolerance: int = _CHANNEL_TOLERANCE
) -> NDArray[np.bool_]:
    """Which pixels of an RGB region are within the tolerance of one colour."""
    low = np.array([max(value - tolerance, 0) for value in rgb], dtype=np.uint8)
    high = np.array([min(value + tolerance, 255) for value in rgb], dtype=np.uint8)
    return cv2.inRange(region, low, high).astype(bool)


class _Blob(NamedTuple):
    """Pixels of one colour that lie together: their centre on the frame, and how many."""

    x: float
    y: float
    area: int

    @property
    def point(self) -> tuple[int, int]:
        return (round(self.x), round(self.y))


def _blobs(matches: NDArray[np.bool_], diamond: _Diamond, min_area: int) -> list[_Blob]:
    """The blobs of at least `min_area` pixels among those of the minimap's box that
    match a colour: pixels within the gap of each other join."""
    mask = matches & diamond.inside
    if not mask.any():
        return []
    gap = diamond.group_gap
    count, labels = cv2.connectedComponents(
        cv2.dilate(mask.astype(np.uint8), np.ones((gap, gap), np.uint8))
    )
    rows, columns = np.nonzero(mask)
    owners = np.asarray(labels, dtype=np.intp)[rows, columns]
    areas = _label_totals(owners, count)
    column_sums = _label_totals(owners, count, columns)
    row_sums = _label_totals(owners, count, rows)
    left, top = diamond.box[:2]
    return [
        _Blob(left + column_sums[label] / area, top + row_sums[label] / area, round(area))
        # Label 0, the background, holds none of the mask's pixels: its area is 0.
        for label, area in enumerate(areas)
        if area >= min_area
    ]


def _label_totals(
    owners: NDArray[np.intp], count: int, weights: NDArray[np.intp] | None = None
) -> list[float]:
    """For each label, how many pixels carry it, or the sum of their `weights`."""
    totals = np.bincount(owners, weights=weights, minlength=count)
    return cast("list[float]", totals.tolist())  # numpy's stubs type tolist() as Any


def _group(color: PlayerColor, blob: _Blob, diamond: _Diamond) -> PlayerGroup:
    return PlayerGroup(color, blob.point, blob.area, diamond.place(blob.x, blob.y))
