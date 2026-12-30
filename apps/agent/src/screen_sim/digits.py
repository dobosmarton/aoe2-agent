"""Numbers in the game's own font, put together from digits its resource bar shows.

The agent reads a value by comparing each digit with the game's font: 900 stone drawn in
another font was read as 0. The bar's picture shows no 7 and no 8.
"""

from __future__ import annotations

from functools import cache
from itertools import groupby
from types import MappingProxyType
from typing import TYPE_CHECKING

from PIL import Image

from .sprites import resource_bar

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# What the bar's picture shows, and where.
_SHOWN: tuple[tuple[str, tuple[int, int, int, int]], ...] = (
    ("2249", (80, 28, 134, 62)),
    ("2610", (235, 28, 290, 62)),
    ("35", (702, 28, 727, 62)),  # Of the population: the stroke after it touches the 5.
)
_INK = 110  # A column of pixels brighter than this belongs to a digit.
_GAP = 1  # Pixels between two digits.


def number(value: int, background: tuple[int, int, int]) -> Image.Image:
    """`value` as the bar would show it, on `background`."""
    digits = [_digits()[digit] for digit in str(value)]
    width = sum(digit.width + _GAP for digit in digits)
    picture = Image.new("RGB", (width, digits[0].height), background)
    left = 0
    for digit in digits:
        picture.paste(digit, (left, 0))
        left += digit.width + _GAP
    return picture


@cache
def _digits() -> Mapping[str, Image.Image]:
    bar = resource_bar().convert("RGB")
    cut: dict[str, Image.Image] = {}
    for text, box in _SHOWN:
        value = bar.crop(box)
        for sign, (left, right) in zip(text, _columns(value), strict=True):
            cut[sign] = value.crop((left, 0, right, value.height))
    return MappingProxyType(cut)


def _columns(value: Image.Image) -> Sequence[tuple[int, int]]:
    """The left and right edge of each sign: runs of columns that hold ink."""
    ink = value.convert("L").point([255 * (grey > _INK) for grey in range(256)])
    inked = [ink.crop((x, 0, x + 1, ink.height)).getbbox() is not None for x in range(ink.width)]
    runs = groupby(range(ink.width), key=inked.__getitem__)
    columns = [list(run) for has_ink, run in runs if has_ink]
    return [(run[0], run[-1] + 1) for run in columns]


__all__ = ["number"]
