"""How the ground looks where a building could stand, on the frame before the first hover.

The detector misses farms and the lower parts of buildings, so ground it calls free is
often taken: on 2026-12-28, 418 of 493 spots hovered for a farm lay on another farm.
Grass is smooth and what stands on it is not, so smooth ground goes first. The game's
own preview still has the last word on each spot.
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np

from .hud_layout import REFERENCE_HEIGHT

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from .ground_search import Point

# Blur before the edges are measured, in pixels at the reference height: it takes the
# grain of the grass away.
_BLUR = 1.5
# Each tile is judged by the middle of it, this far to each side in tile widths.
_CELL_REACH = (0.27, 0.15)
# Mean edge strength of the rougher half of the tiles. On the farm spots measured on frames
# of 2026-12-28, 10 of 11 accepted ones lie below it, and 107 of 130 refused ones above.
_ROUGH = 47.0
# How much more blue than red a tile of water is; the player's own blue units reach 54.
_WATER_BLUE = 60.0


@dataclass(frozen=True, slots=True)
class Plot:
    """The ground a building takes: how many tiles along each edge, and a tile's width."""

    tiles: int
    tile_width: float


def smooth_ground_first(
    frame: NDArray[np.uint8], points: Sequence[Point], plot: Plot
) -> list[Point]:
    """`points` in their order, but rough ground after all smooth ground, and no water."""
    if not points:
        return []
    centres = np.asarray(points, dtype=np.float64)
    roughness = _rougher_half(_cell_means(_edges(frame), centres, plot))
    water = _cell_means(_blueness(frame), centres, plot) > _WATER_BLUE
    # numpy's stubs type tolist() as Any.
    rough = cast("list[bool]", (roughness > _ROUGH).tolist())
    wet = cast("list[bool]", np.asarray(np.any(water, axis=1), dtype=np.bool_).tolist())
    ground = [(rough[index], point) for index, point in enumerate(points) if not wet[index]]
    return [point for _, point in sorted(ground, key=itemgetter(0))]


def _edges(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    """How strongly the brightness changes at each pixel."""
    grey = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY).astype(np.float32)
    blurred = cv2.GaussianBlur(grey, (0, 0), _BLUR * len(frame) / REFERENCE_HEIGHT)
    across = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
    down = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    return np.asarray(cv2.magnitude(across, down), dtype=np.float32)


def _blueness(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    return frame[:, :, 2].astype(np.float32) - frame[:, :, 0].astype(np.float32)


def _cell_means(
    image: NDArray[np.float32], centres: NDArray[np.float64], plot: Plot
) -> NDArray[np.float64]:
    """The mean of `image` on each tile of the plot, one row for each centre."""
    sums = np.asarray(cv2.integral(image, sdepth=cv2.CV_64F), dtype=np.float64)
    height, width = cast("tuple[int, int]", image.shape)  # numpy types shape as Any
    cells = centres[:, None, :] + _cell_offsets(plot)
    reach_x, reach_y = (share * plot.tile_width for share in _CELL_REACH)
    left = np.clip(cells[:, :, 0] - reach_x, 0, width - 1).astype(np.int64)
    right = np.clip(cells[:, :, 0] + reach_x, 1, width).astype(np.int64)
    top = np.clip(cells[:, :, 1] - reach_y, 0, height - 1).astype(np.int64)
    bottom = np.clip(cells[:, :, 1] + reach_y, 1, height).astype(np.int64)
    right, bottom = np.maximum(right, left + 1), np.maximum(bottom, top + 1)
    total = sums[bottom, right] - sums[top, right] - sums[bottom, left] + sums[top, left]
    # numpy's stubs type the result of indexing with arrays as Any.
    return cast("NDArray[np.float64]", total / ((right - left) * (bottom - top)))


def _cell_offsets(plot: Plot) -> NDArray[np.float64]:
    """The way from the middle of the plot to the middle of each of its tiles. A tile is
    half as tall as it is wide, and its edges run at an angle on the screen."""
    steps = np.arange(plot.tiles) - (plot.tiles - 1) / 2
    along, other = (axis.ravel() for axis in np.meshgrid(steps, steps, indexing="ij"))
    half_width = plot.tile_width / 2
    return np.stack([(along - other) * half_width, (along + other) * half_width / 2], axis=1)


def _rougher_half(cells: NDArray[np.float64]) -> NDArray[np.float64]:
    """The mean of the rougher half of each row: a farm under a third of a plot takes it,
    while the smooth tiles would hide that in the mean of all."""
    ordered = np.sort(cells, axis=1)
    # numpy's stubs allow a scalar here, though an axis was given.
    return cast("NDArray[np.float64]", ordered[:, ordered.shape[1] // 2 :].mean(axis=1))


__all__ = ["Plot", "smooth_ground_first"]
