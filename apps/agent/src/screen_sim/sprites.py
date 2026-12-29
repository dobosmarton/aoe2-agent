"""The game's own pictures, from the sheet that the landing page's village uses."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image
from pydantic import BaseModel

from .ground import TILE_HEIGHT, TILE_WIDTH

if TYPE_CHECKING:
    from collections.abc import Mapping

_WALKTHROUGH = Path(__file__).resolve().parents[4] / "apps/landing/public/walkthrough"
_GAME_ART = _WALKTHROUGH / "aoe2"
# A picture pixel that covers less than this lets a click through.
_SOLID = 128
_FARM_TILES = 3


class _Sheet(BaseModel):
    # Each frame of a sprite: x, y, width and height on the sheet, and its anchor.
    sprites: dict[str, list[tuple[int, int, int, int, int, int]]]


@dataclass(frozen=True, slots=True)
class Picture:
    """One frame of a sprite, and the point of it that stands on its place."""

    image: Image.Image
    anchor: tuple[int, int]

    def corner(self, x: float, y: float) -> tuple[int, int]:
        """Where its top left corner goes when it stands at (x, y)."""
        return (round(x) - self.anchor[0], round(y) - self.anchor[1])

    def covers(self, x: float, y: float) -> bool:
        """Whether it shows something at (x, y), counted from its anchor."""
        spot = (round(x) + self.anchor[0], round(y) + self.anchor[1])
        inside = 0 <= spot[0] < self.image.width and 0 <= spot[1] < self.image.height
        return inside and self.image.getchannel("A").getpixel(spot) >= _SOLID  # pyright: ignore[reportOperatorIssue]  # An "L" band gives an int.

    def surrounds(self, x: float, y: float, reach: float) -> bool:
        """Whether (x, y), counted from its anchor, is on it or at most `reach` beside it."""
        across, down = x + self.anchor[0], y + self.anchor[1]
        return (
            -reach <= across <= self.image.width + reach
            and -reach <= down <= self.image.height + reach
        )


@cache
def sprites() -> Mapping[str, tuple[Picture, ...]]:
    """Every sprite by its name, frame by frame."""
    sheet = Image.open(_GAME_ART / "sprites.webp").convert("RGBA")
    listed = _Sheet.model_validate_json((_GAME_ART / "sprites.json").read_text()).sprites
    cut = {
        name: tuple(
            Picture(sheet.crop((x, y, x + width, y + height)), (left, top))
            for x, y, width, height, left, top in frames
        )
        for name, frames in listed.items()
    }
    return {**cut, "farm": (_farm(),)}


def art(name: str) -> Image.Image:
    """A picture of the game's surroundings, such as its grass or its panels."""
    return Image.open(_GAME_ART / f"{name}.webp").convert("RGBA")


def resource_bar() -> Image.Image:
    """The bar at the top of the screen, as a game showed it."""
    return Image.open(_WALKTHROUGH / "hud.webp").convert("RGBA")


def _farm() -> Picture:
    """A field seen from the game's angle: its texture turned by 45 degrees and flattened."""
    width, height = _FARM_TILES * TILE_WIDTH, _FARM_TILES * TILE_HEIGHT
    turned = art("farm").rotate(45, expand=True, resample=Image.Resampling.BICUBIC)
    return Picture(turned.resize((width, height)), (width // 2, height // 2))


__all__ = ["Picture", "art", "resource_bar", "sprites"]
