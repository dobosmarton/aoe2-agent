"""Where the game's HUD panels cover the map, so a click there would not reach it."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, assert_never, cast

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

# The frame size the panels were measured on: a Mac game at its native resolution.
REFERENCE_WIDTH = 3024
REFERENCE_HEIGHT = 1898

Horizontal = Literal["left", "right", "full"]
Vertical = Literal["top", "bottom"]


@dataclass(frozen=True, slots=True)
class Rect:
    """A rectangle in frame pixels, the right and bottom edges excluded."""

    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, point: tuple[float, float]) -> bool:
        x, y = point
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

    def encloses(self, other: Rect) -> bool:
        return (
            self.x0 <= other.x0
            and other.x1 <= self.x1
            and self.y0 <= other.y0
            and other.y1 <= self.y1
        )

    def intersects(self, other: Rect) -> bool:
        return (
            self.x0 < other.x1 and other.x0 < self.x1 and self.y0 < other.y1 and other.y0 < self.y1
        )


@dataclass(frozen=True, slots=True)
class HudArea:
    """An area measured on a reference frame, and the screen edges it is anchored to.

    The game scales its HUD with the window height and keeps each panel against its
    edges, so an area is scaled by height and placed from the edges it touches.
    """

    horizontal: Horizontal
    vertical: Vertical
    area: Rect  # In reference-frame pixels.

    def on(self, width: int, height: int) -> Rect:
        """This area in a `width` by `height` frame."""
        scale = height / REFERENCE_HEIGHT
        match self.horizontal:
            case "full":
                x0, x1 = 0, width
            case "left":
                x0, x1 = round(self.area.x0 * scale), round(self.area.x1 * scale)
            case "right":
                x0 = width - round((REFERENCE_WIDTH - self.area.x0) * scale)
                x1 = width - round((REFERENCE_WIDTH - self.area.x1) * scale)
            case _:
                assert_never(self.horizontal)
        match self.vertical:
            case "top":
                y0, y1 = round(self.area.y0 * scale), round(self.area.y1 * scale)
            case "bottom":
                y0 = height - round((REFERENCE_HEIGHT - self.area.y0) * scale)
                y1 = height - round((REFERENCE_HEIGHT - self.area.y1) * scale)
            case _:
                assert_never(self.vertical)
        return Rect(x0, y0, x1, y1)

    def cut_from(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """The part of `frame` this area covers."""
        height, width = cast("tuple[int, int]", frame.shape[:2])  # numpy types shape as Any
        area = self.on(width, height)
        return np.ascontiguousarray(frame[int(area.y0) : int(area.y1), int(area.x0) : int(area.x1)])


# Measured on 90 frames of game 13 as the pixels that never changed, then widened by
# a few pixels. The top border is only 44 px deep between the resource bar and the
# menu panel: a gold mine just below it was refused 151 times by a flat 160 px margin.
_TOP_BORDER = HudArea("full", "top", Rect(0, 0, REFERENCE_WIDTH, 44))
_BOTTOM_BORDER = HudArea("full", "bottom", Rect(0, 1840, REFERENCE_WIDTH, REFERENCE_HEIGHT))
# The screen edges scroll the camera, and detections there are mostly cut off.
_LEFT_EDGE = HudArea("left", "top", Rect(0, 0, 40, REFERENCE_HEIGHT))
_RIGHT_EDGE = HudArea(
    "right", "top", Rect(REFERENCE_WIDTH - 40, 0, REFERENCE_WIDTH, REFERENCE_HEIGHT)
)
_PANELS: tuple[HudArea, ...] = (
    _TOP_BORDER,
    _BOTTOM_BORDER,
    _LEFT_EDGE,
    _RIGHT_EDGE,
    HudArea("left", "top", Rect(0, 0, 1310, 94)),  # Resource bar.
    HudArea("left", "top", Rect(0, 0, 180, 150)),  # Notification buttons.
    HudArea("right", "top", Rect(2440, 0, REFERENCE_WIDTH, 96)),  # Menu buttons.
    HudArea("right", "top", Rect(2970, 0, REFERENCE_WIDTH, 190)),  # Top-right ornament.
    # Command and selection panels.
    HudArea("left", "bottom", Rect(0, 1594, 1440, REFERENCE_HEIGHT)),
    # Minimap.
    HudArea("right", "bottom", Rect(2396, 1608, REFERENCE_WIDTH, REFERENCE_HEIGHT)),
    # The hint shown while a command waits for its click, such as "Click where you
    # want to build the building". Whether a click passes through it is untested.
    HudArea("left", "bottom", Rect(1380, 1504, 1960, 1620)),
    # The scoreboard, with room for eight players' rows; whether a click passes
    # through it is untested.
    HudArea("right", "bottom", Rect(2460, 1258, REFERENCE_WIDTH, 1608)),
)
# A spot on the selection panel, where the game draws no placement preview.
_SELECTION_PANEL_SPOT = HudArea("left", "bottom", Rect(756, 1758, 757, 1759))


@dataclass(frozen=True, slots=True)
class HudLayout:
    """The HUD panels of one frame size, and the map they leave uncovered."""

    panels: tuple[Rect, ...]
    map_bounds: Rect  # The smallest rectangle holding all the uncovered map.
    selection_panel_point: tuple[int, int]

    def on_map(self, point: tuple[float, float]) -> bool:
        """Whether a click at `point` reaches the map rather than a panel."""
        return self.map_bounds.contains(point) and not any(
            panel.contains(point) for panel in self.panels
        )

    def clear_of_panels(self, area: Rect) -> bool:
        """Whether all of `area` is uncovered map, as a building preview needs."""
        return self.map_bounds.encloses(area) and not any(
            panel.intersects(area) for panel in self.panels
        )


@functools.cache
def hud_layout_for(width: int, height: int) -> HudLayout:
    """The HUD of a `width` by `height` frame."""
    spot = _SELECTION_PANEL_SPOT.on(width, height)
    return HudLayout(
        panels=tuple(panel.on(width, height) for panel in _PANELS),
        map_bounds=Rect(
            _LEFT_EDGE.on(width, height).x1,
            _TOP_BORDER.on(width, height).y1,
            _RIGHT_EDGE.on(width, height).x0,
            _BOTTOM_BORDER.on(width, height).y0,
        ),
        selection_panel_point=(int(spot.x0), int(spot.y0)),
    )
