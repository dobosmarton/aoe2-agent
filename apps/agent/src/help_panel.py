"""Read the game's help panel: what a command button says while the cursor rests on it.

The panel opens above the command grid, at the left edge, and grows upward. It
names the unit or research and its cost, says what it does, and ends with the
button's hotkey:

    Create Magyar Huszar (Cost: 35 [meat], 45 [gold])
    Magyar unique Cavalry. Strong vs. Siege Weapons. Weak vs. ...
    (Hotkey: Q)

The amounts are text, but which resource each one is shows only as an icon. The
icons are found by matching them against samples cut from the game, then blanked
before OCR: left in, OCR read the meat icon as a "2" ("Cost: 200 2, 300").

The geometry and the icon samples were measured on 3024x1898 Mac frames. The
game's interface grows with the window's height, so both scale with it.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, TypeVar, cast

import cv2
import numpy as np
from PIL import Image

from .entity_utils import RESOURCE_KINDS
from .hud_layout import REFERENCE_HEIGHT, HudArea, Rect
from .resource_ocr import Box, TextPiece, read_text_lines

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import NDArray

    from .policy.catalog import Cost, Resource

_ICON_DIR = Path(__file__).parent / "resource_ocr_assets" / "templates" / "cost_icons"
# Icons are searched for at half size, a quarter of the pixels: it took 0.73 s of
# a 2.3 s reading with the game in front and drawing.
_ICON_SEARCH_SCALE = 0.5
# Lowest template match that counts as an icon. At half size, over 18 probe frames
# the icons matched at 0.908 or more, and nothing else, map included, above 0.677.
_ICON_MATCH = 0.8

# The command grid's hotkeys, row by row, in the game's default layout.
_GRID = ("qwert", "asdfg", "zxcvb")
# The centre of the top-left button (Q): its distance from the frame's left edge
# and from its bottom edge. Then the step to the next column and the next row.
_FIRST_BUTTON = (66, 216)
_BUTTON_STEP = (74, 71)

# Where the panel can be: from the left edge 900 px across, and from 1200 to 300 px
# above the bottom edge. Its bottom sits just above the grid.
_PANEL_AREA = HudArea(
    "left", "bottom", Rect(0, REFERENCE_HEIGHT - 1200, 900, REFERENCE_HEIGHT - 300)
)

_COST = re.compile(r"\(\s*Cost\b")
_HEADER = re.compile(r"^(?P<title>.*?)\s*\(\s*Cost\s*:?(?P<amounts>[^)]*)")
# "1,000" is one amount. After the icons are blanked, the comma between two amounts
# stands apart from them, so it never joins two into one.
_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})+|\d+")
_HOTKEY = re.compile(r"\(\s*Hotkey\s*:?\s*([A-Za-z0-9])\s*\)")
_VERB = re.compile(r"^(?:Create|Build|Train|Research|Upgrade to)\s+")
# OCR returns some punctuation in its full-width form, a comma before 45 as U+FF0C.
_FULL_WIDTH = str.maketrans("\uff0c\uff1a\uff08\uff09", ",:()")
# Text this bright is the panel's white text. Its grey italic lines ("Upgrades:
# attack, armor (Blacksmith)...") list other research, not what the button does.
_WHITE_TEXT = 220
# A line is as bright as its brightest pixels, the cores of its glyphs.
_GLYPH_PERCENTILE = 99


@dataclass(frozen=True, slots=True)
class ButtonHelp:
    """What the help panel says about one command button."""

    # The unit or research the button buys: "Magyar Huszar", from "Create Magyar Huszar".
    name: str
    cost: Cost
    # "Magyar unique Cavalry. Strong vs. Siege Weapons. Weak vs. ..."
    description: str
    # The button's key, lower case.
    hotkey: str


@dataclass(frozen=True, slots=True)
class Unread:
    """Why no help could be read from a frame."""

    reason: str


# The frame shows no help panel at all: the hovered button, if there is one, drew none.
NO_PANEL: Final = Unread("no help panel")


class _Boxed(Protocol):
    @property
    def box(self) -> Box: ...


_Item = TypeVar("_Item", bound=_Boxed)


@dataclass(frozen=True, slots=True)
class _Icon:
    kind: Resource
    box: Box


class _Match(NamedTuple):
    score: float
    icon: _Icon


@dataclass(frozen=True, slots=True)
class _Row:
    """Pieces of text OCR found on one line, left to right."""

    pieces: tuple[TextPiece, ...]

    @property
    def text(self) -> str:
        return " ".join(piece.text for piece in self.pieces)

    @property
    def top(self) -> int:
        return min(piece.box.y0 for piece in self.pieces)


class _Header(NamedTuple):
    """What the panel's first line or two say: the button's title and its price."""

    title: str
    cost: Cost


def button_point(key: str, frame_height: int) -> tuple[int, int] | None:
    """The centre of the command button with this hotkey, in frame pixels.

    Like the rest of the HUD (`HudArea`), the grid scales with the frame height and
    keeps to the left and bottom edges.
    """
    scale = frame_height / REFERENCE_HEIGHT
    for row, keys in enumerate(_GRID):
        if key in keys:
            x = _FIRST_BUTTON[0] + keys.index(key) * _BUTTON_STEP[0]
            above_bottom = _FIRST_BUTTON[1] - row * _BUTTON_STEP[1]
            return (round(x * scale), round(frame_height - above_bottom * scale))
    return None


def read_help_panel(frame: np.ndarray) -> ButtonHelp | Unread:
    """The help panel in an RGB frame, or why it couldn't be read."""
    scale = len(frame) / REFERENCE_HEIGHT
    region = _panel_region(frame)
    icons = _find_icons(region, scale)
    pieces = [
        piece._replace(text=piece.text.translate(_FULL_WIDTH))
        for piece in read_text_lines(_without(icons, region))
    ]
    return _parse(_rows(pieces), icons, region)


def _panel_region(frame: np.ndarray) -> np.ndarray:
    """The part of the frame the panel can be in."""
    height, width = cast("tuple[int, int]", frame.shape[:2])
    area = _PANEL_AREA.on(width, height)
    return np.ascontiguousarray(frame[int(area.y0) : int(area.y1), int(area.x0) : int(area.x1)])


def _without(icons: Sequence[_Icon], region: np.ndarray) -> np.ndarray:
    """The region with the icons blanked, so that OCR reads none of them as text."""
    blanked = region.copy()
    for icon in icons:
        blanked[icon.box.y0 : icon.box.y1, icon.box.x0 : icon.box.x1] = 0
    return blanked


def _parse(rows: Sequence[_Row], icons: Sequence[_Icon], region: np.ndarray) -> ButtonHelp | Unread:
    hotkey = _hotkey(rows)
    if hotkey is None:
        return NO_PANEL
    hotkey_at, key = hotkey
    cost_at = next((i for i, row in enumerate(rows[:hotkey_at]) if _COST.search(row.text)), None)
    if cost_at is None:
        return Unread("the help panel shows no cost")
    # The cost can wrap onto the next line; the description starts at the first
    # line after it with words.
    described_at = next(
        (i for i in range(cost_at + 1, hotkey_at) if _has_words(rows[i].text)), hotkey_at
    )
    header = _header(rows, icons, cost_at, described_at)
    if isinstance(header, Unread):
        return header
    return ButtonHelp(
        name=_VERB.sub("", header.title),
        cost=header.cost,
        description=_description(rows[described_at:hotkey_at], region),
        hotkey=key,
    )


def _hotkey(rows: Sequence[_Row]) -> tuple[int, str] | None:
    """The line that names the button's hotkey, and the key in lower case."""
    for index, row in enumerate(rows):
        if found := _HOTKEY.search(row.text):
            return index, found[1].lower()
    return None


def _header(
    rows: Sequence[_Row], icons: Sequence[_Icon], cost_at: int, described_at: int
) -> _Header | Unread:
    """The title and price, read from the cost line, a title line above it and the
    lines the cost wrapped onto."""
    title_rows = rows[cost_at - 1 : cost_at] if _continues_title(rows, cost_at) else ()
    text = " ".join(row.text for row in (*title_rows, *rows[cost_at:described_at]))
    parsed = _HEADER.match(text)
    if parsed is None:
        return Unread(f"unreadable cost line: {text!r}")
    amounts = [int(found[0].replace(",", "")) for found in _AMOUNT.finditer(parsed["amounts"])]
    priced = _icons_between(icons, rows[cost_at].top, rows[described_at].top)
    kinds: list[Resource] = [icon.kind for icon in priced]
    if not _one_icon_each(amounts, kinds):
        return Unread(f"{len(amounts)} amounts but icons {kinds} in {text!r}")
    return _Header(parsed["title"].strip(), tuple(zip(kinds, amounts, strict=True)))


def _one_icon_each(amounts: Sequence[int], kinds: Sequence[Resource]) -> bool:
    """Whether every amount has its own resource icon, and no resource is priced twice."""
    return bool(amounts) and len(kinds) == len(amounts) == len(set(kinds))


def _description(rows: Sequence[_Row], region: np.ndarray) -> str:
    """The white lines of prose: not the grey upgrade notes, not the stats line."""
    return " ".join(row.text for row in rows if _has_words(row.text) and _is_white(row, region))


def _rows(pieces: Iterable[TextPiece]) -> list[_Row]:
    """The pieces grouped into lines, top to bottom."""
    return [_Row(tuple(line)) for line in _lines(pieces)]


def _icons_between(icons: Iterable[_Icon], top: int, bottom: int) -> list[_Icon]:
    """The icons whose middle lies between two heights, line by line, left to right."""
    inside = [icon for icon in icons if top <= icon.box.middle_y < bottom]
    return [icon for line in _lines(inside) for icon in line]


def _lines(items: Iterable[_Item]) -> list[list[_Item]]:
    """The items grouped into lines, top to bottom, each line left to right.

    An item joins the line above when its middle is within half its height of
    that line's middle.
    """
    lines: list[list[_Item]] = []
    for item in sorted(items, key=lambda item: item.box.middle_y):
        if lines and abs(item.box.middle_y - _middle(lines[-1])) <= item.box.height / 2:
            lines[-1].append(item)
        else:
            lines.append([item])
    return [sorted(line, key=lambda item: item.box.x0) for line in lines]


def _middle(line: Sequence[_Boxed]) -> float:
    return sum(item.box.middle_y for item in line) / len(line)


def _has_words(text: str) -> bool:
    """A line of prose, not amounts, a stray bracket or the unit's stats line.

    OCR read the stats line (heart 80, sword 10, ...) as "80 V10 0E2 C 0".
    """
    letters = sum(character.isalpha() for character in text)
    return letters > 1 and letters > sum(character.isdigit() for character in text)


def _continues_title(rows: Sequence[_Row], cost_at: int) -> bool:
    """Whether a long title began on the line above the one with the cost."""
    return (
        cost_at > 0
        and not _VERB.match(rows[cost_at].text)
        and bool(_VERB.match(rows[cost_at - 1].text))
    )


def _is_white(row: _Row, region: np.ndarray) -> bool:
    return max(_brightness(region, piece.box) for piece in row.pieces) >= _WHITE_TEXT


def _brightness(region: np.ndarray, box: Box) -> float:
    # numpy's stubs type a reduction over an axis as Any.
    pixels = cast("NDArray[np.uint8]", region[box.y0 : box.y1, box.x0 : box.x1].max(axis=2))
    return float(np.percentile(pixels, _GLYPH_PERCENTILE))


def _find_icons(region: np.ndarray, scale: float) -> list[_Icon]:
    """Each resource icon in the region."""
    small = cv2.resize(
        region, None, fx=_ICON_SEARCH_SCALE, fy=_ICON_SEARCH_SCALE, interpolation=cv2.INTER_AREA
    )
    matches: list[_Match] = []
    # Rounded so that one window size shares one set of templates.
    small_height, small_width = cast("tuple[int, int]", small.shape[:2])
    for kind, template in _templates(round(scale * _ICON_SEARCH_SCALE, 3)).items():
        height, width = cast("tuple[int, int]", template.shape[:2])
        if small_height < height or small_width < width:
            continue
        scores = np.asarray(
            cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED), dtype=np.float32
        )
        # numpy's stubs type tolist() as Any.
        hits = cast("list[list[int]]", np.argwhere(scores >= _ICON_MATCH).tolist())
        for y, x in hits:
            box = _full_size(Box(x, y, x + width, y + height))
            matches.append(_Match(scores.item(y, x), _Icon(kind, box)))
    return _strongest_apart(matches)


def _strongest_apart(matches: Iterable[_Match]) -> list[_Icon]:
    """The icons of the matches; where two overlap, only the stronger one's."""
    kept: list[_Icon] = []
    for match in sorted(matches, key=lambda match: match.score, reverse=True):
        if not any(Rect(*match.icon.box).intersects(Rect(*icon.box)) for icon in kept):
            kept.append(match.icon)
    return kept


def _full_size(box: Box) -> Box:
    x0, y0, x1, y1 = (round(edge / _ICON_SEARCH_SCALE) for edge in box)
    return Box(x0, y0, x1, y1)


@functools.cache
def _templates(scale: float) -> Mapping[Resource, np.ndarray]:
    templates: dict[Resource, np.ndarray] = {}
    for kind in RESOURCE_KINDS:
        sample = Image.open(_ICON_DIR / f"{kind}.png").convert("RGB")
        if scale != 1:
            size = (max(1, round(sample.width * scale)), max(1, round(sample.height * scale)))
            sample = sample.resize(size, Image.Resampling.LANCZOS)
        templates[kind] = np.ascontiguousarray(np.asarray(sample))
    return MappingProxyType(templates)


__all__ = ["NO_PANEL", "ButtonHelp", "Unread", "button_point", "read_help_panel"]
