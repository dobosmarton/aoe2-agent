"""Where in view a building could stand, and which of those spots to try.

The game's placement preview is the judge of a spot, and each look at it costs a
capture, so a placement can afford about eight. In game 13, once no point of the
ring around the Town Center was free, the eight tried were ring points on houses
and fields, and all eight were red in half the placements after minute 20. This
module offers every free footprint in view, nearest the base first, and picks a
spread of them.

Free means no detected object meets the footprint. The detector misses most of a
forest's trees, so free ground far from the base is often forest: nearness to the
base, where the ground has been cleared, is the better guide than room.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from .entity_snapshot import Box
    from .hud_layout import Rect

Point = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Ground:
    """A building's half extents, the area in view it must stay inside, and the grid step."""

    half_width: float
    half_height: float
    area: Rect
    step: int


def free_spots(
    ground: Ground,
    obstacles: Sequence[Box],
    allowed: Callable[[Point], bool],
    anchor: Point,
) -> list[Point]:
    """Every grid point whose footprint misses all `obstacles` and that `allowed`
    accepts, nearest `anchor` first. `allowed` runs only on the free points."""
    points = _grid(ground)
    if not len(points):
        return []
    boxes = np.asarray(obstacles, dtype=np.float64).reshape(-1, 4)
    free = ~_overlapping(points, ground.half_width, ground.half_height, boxes)
    distance = np.hypot(points[:, 0] - anchor[0], points[:, 1] - anchor[1])
    nearest_first = np.argsort(distance)
    free_points = points[nearest_first][free[nearest_first]]
    # numpy's stubs type tolist() as Any.
    ranked = [(x, y) for x, y in cast("list[list[int]]", free_points.tolist())]
    return [point for point in ranked if allowed(point)]


def spread(ranked: Sequence[Point], spacing: float, limit: int) -> list[Point]:
    """Up to `limit` of `ranked`, each at least `spacing` from those taken before.

    Taken in rank order, so the best spot always comes first. When too few are far
    enough apart, the closest remaining ones fill the rest.
    """
    taken: list[Point] = []
    for point in ranked:
        if len(taken) == limit:
            return taken
        if all(math.dist(point, earlier) >= spacing for earlier in taken):
            taken.append(point)
    rest = [point for point in ranked if point not in taken]
    return [*taken, *rest[: limit - len(taken)]]


def _grid(ground: Ground) -> NDArray[np.int64]:
    area = ground.area
    half_width, half_height = int(ground.half_width), int(ground.half_height)
    xs = np.arange(int(area.x0) + half_width, int(area.x1) - half_width + 1, ground.step)
    ys = np.arange(int(area.y0) + half_height, int(area.y1) - half_height + 1, ground.step)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)


def _overlapping(
    points: NDArray[np.int64], half_width: float, half_height: float, boxes: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """For each point, whether a footprint of these half extents there meets a box."""
    if not len(boxes):
        return np.zeros(len(points), dtype=bool)
    x = points[:, 0:1]
    y = points[:, 1:2]
    meets = (
        (x - half_width < boxes[:, 2])
        & (boxes[:, 0] < x + half_width)
        & (y - half_height < boxes[:, 3])
        & (boxes[:, 1] < y + half_height)
    )
    # numpy's stubs allow a scalar here, though an axis was given.
    return cast("NDArray[np.bool_]", meets.any(axis=1))
