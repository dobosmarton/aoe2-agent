"""Places on the map, and where they are on the screen."""

from __future__ import annotations

import math
from typing import NamedTuple, TypeAlias

# A place on the map, in tiles along its two edges.
Place: TypeAlias = tuple[float, float]

# A tile as the game draws it, in frame pixels.
TILE_WIDTH = 96
TILE_HEIGHT = 48
# The directions a unit is drawn in, clockwise from the right.
FACINGS = 16


class Pixel(NamedTuple):
    x: float
    y: float


def on_ground(place: Place) -> Pixel:
    """`place` in pixels from the middle of the map."""
    a, b = place
    return Pixel((a - b) * TILE_WIDTH / 2, (a + b) * TILE_HEIGHT / 2)


def place_at(pixel: Pixel) -> Place:
    """The place shown at `pixel`, counted from the middle of the map."""
    across, down = pixel.x / (TILE_WIDTH / 2), pixel.y / (TILE_HEIGHT / 2)
    return ((down + across) / 2, (down - across) / 2)


def facing(start: Place, end: Place) -> int:
    """The direction a unit looks on its way from `start` to `end`."""
    here, there = on_ground(start), on_ground(end)
    turn = math.atan2(there.y - here.y, there.x - here.x) / math.tau
    return round(turn * FACINGS) % FACINGS


def overlap(one: Place, one_tiles: float, other: Place, other_tiles: float) -> bool:
    """Whether two square plots, given by their middle and edge, share ground."""
    reach = (one_tiles + other_tiles) / 2
    return abs(one[0] - other[0]) < reach and abs(one[1] - other[1]) < reach


__all__ = [
    "FACINGS",
    "TILE_HEIGHT",
    "TILE_WIDTH",
    "Pixel",
    "Place",
    "facing",
    "on_ground",
    "overlap",
    "place_at",
]
