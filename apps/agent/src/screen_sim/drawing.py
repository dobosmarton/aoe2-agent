"""One picture of the scene, as the game would show it."""

from __future__ import annotations

import math
from functools import cache
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFont

from .digits import number
from .ground import on_ground
from .scene import HEIGHT, WIDTH
from .sprites import art, resource_bar, sprites

if TYPE_CHECKING:
    from .scene import Scene

# The panels at the bottom: where they stand, and how much smaller than their pictures.
_PANEL_TOP = 1594
_PANEL_SCALE = (HEIGHT - _PANEL_TOP) / 413
_CLOTH_LEFT = round((560 - 34) * _PANEL_SCALE)
_NAME_AT = (452, 1652)
_NAME_SIZE = 32
_NAME_INK = (20, 14, 8)
_RESOURCE_BAR = (0, 0, 1286, 92)  # The picture also holds some of the map beside it.
# Where the bar shows each value, and the plain part of the bar around it.
_WOOD_BOX = (80, 26, 162, 64)
_VALUE_INSET = 5  # From the left edge of its box to a value.
_NUMBERS_TOP = 28  # Where the bar's own digits start.
_POPULATION_BOX = (706, 26, 800, 64)
_FULL_HOUSES = "35/35"  # So the agent wants a house.
_STONE_BOX = (546, 26, 626, 64)
_AGE_BOX = (1030, 26, 1210, 64)
_IDLE_BADGE = (820, 20, 870, 68)
_IDLE_COUNT_AT = (846, 42)
_IDLE_YELLOW = (236, 190, 30)
_VALUE_SIZE = 27
_VALUE_INK = (255, 255, 255)
_BAR_BLACK = (10, 8, 7)
_MINIMAP_MIDDLE = (2710, 1753)
_MINIMAP_REACH = (290, 135)
_MINIMAP_GREEN = (54, 92, 34)
_FRAME_WOOD = (58, 40, 26)
# The building on the cursor: white where it can stand, red where it cannot.
_ACCEPTED = (255, 255, 255)
_REFUSED = (255, 20, 20)
_TINT = 0.7
_PREVIEW_ALPHA = 0.85


def draw(scene: Scene) -> Image.Image:
    frame = _ground(scene)
    _draw_things(frame, scene)
    if scene.placing:
        _draw_building_on_cursor(frame, scene)
    _draw_hud(frame, scene)
    return frame


def _ground(scene: Scene) -> Image.Image:
    middle = on_ground(scene.camera)
    left, top = round(middle.x) % _grass_size(), round(middle.y) % _grass_size()
    return _meadow().crop((left, top, left + WIDTH, top + HEIGHT))


def _draw_things(frame: Image.Image, scene: Scene) -> None:
    """Fields first, then everything that stands, from the back to the front."""
    fields = [thing for thing in scene.village.things if thing.flat]
    standing = [thing for thing in scene.village.things if not thing.flat]
    from_the_back = sorted([*standing, *scene.village.villagers], key=lambda each: sum(each.place))
    for each in (*fields, *from_the_back):
        picture = scene.picture_of(each)
        frame.paste(picture.image, picture.corner(*scene.on_screen(each.place)), picture.image)


def _draw_building_on_cursor(frame: Image.Image, scene: Scene) -> None:
    sprite = scene.ordered.sprite
    corner = sprites()[sprite][0].corner(*scene.on_screen(scene.building_place()))
    picture = _tinted(sprite, _ACCEPTED if scene.building_fits() else _REFUSED)
    frame.paste(picture, corner, picture)


@cache
def _tinted(sprite: str, colour: tuple[int, int, int]) -> Image.Image:
    image = sprites()[sprite][0].image
    alpha = image.getchannel("A").point(lambda value: value * _PREVIEW_ALPHA)
    tinted = Image.blend(image.convert("RGB"), Image.new("RGB", image.size, colour), _TINT)
    tinted.putalpha(alpha)
    return tinted


def _draw_hud(frame: Image.Image, scene: Scene) -> None:
    hud = _hud()
    frame.paste(hud, (0, 0), hud)
    _write_number(frame, _WOOD_BOX, scene.bank["wood"])
    _write_number(frame, _STONE_BOX, scene.bank["stone"])
    _write_text(frame, _AGE_BOX, scene.ordered.age)
    _write_text(frame, _POPULATION_BOX, _FULL_HOUSES)
    if scene.idle_count:
        _light_idle_badge(frame, scene.idle_count)
    if scene.selected is not None:
        ImageDraw.Draw(frame).text(_NAME_AT, scene.selected.name, _NAME_INK, _font(_NAME_SIZE))


def _write_number(frame: Image.Image, box: tuple[int, int, int, int], value: int) -> None:
    """Write over the value that the bar's picture shows."""
    ImageDraw.Draw(frame).rectangle(box, _BAR_BLACK)
    frame.paste(number(value, _BAR_BLACK), (box[0] + _VALUE_INSET, _NUMBERS_TOP))


def _write_text(frame: Image.Image, box: tuple[int, int, int, int], text: str) -> None:
    pen = ImageDraw.Draw(frame)
    pen.rectangle(box, _BAR_BLACK)
    middle = (box[1] + box[3]) / 2
    pen.text((box[0] + _VALUE_INSET, middle), text, _VALUE_INK, _font(_VALUE_SIZE), anchor="lm")


def _light_idle_badge(frame: Image.Image, count: int) -> None:
    """The badge is yellow while somebody is idle, and grey, as in the picture, otherwise."""
    pen = ImageDraw.Draw(frame)
    pen.ellipse(_IDLE_BADGE, _IDLE_YELLOW)
    pen.text(
        _IDLE_COUNT_AT, str(count), _VALUE_INK, _font(_VALUE_SIZE), stroke_width=2, stroke_fill=0
    )


@cache
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size)


@cache
def _hud() -> Image.Image:
    """The parts of the HUD that stay the same in one order."""
    hud = Image.new("RGBA", (WIDTH, HEIGHT))
    pen = ImageDraw.Draw(hud)
    hud.paste(resource_bar().crop(_RESOURCE_BAR), (0, 0))
    cloth = art("panel-info")
    commands = art("panel-commands")
    hud.alpha_composite(_scaled(cloth), (_CLOTH_LEFT, _PANEL_TOP))
    hud.alpha_composite(_scaled(commands), (0, _PANEL_TOP))
    pen.rectangle((2396, 1608, WIDTH, HEIGHT), _FRAME_WOOD)
    (x, y), (across, down) = _MINIMAP_MIDDLE, _MINIMAP_REACH
    pen.polygon([(x, y - down), (x + across, y), (x, y + down), (x - across, y)], _MINIMAP_GREEN)
    return hud


def _scaled(picture: Image.Image) -> Image.Image:
    return picture.resize(
        (round(picture.width * _PANEL_SCALE), round(picture.height * _PANEL_SCALE)),
        Image.Resampling.LANCZOS,
    )


@cache
def _grass_size() -> int:
    return art("grass").width


@cache
def _meadow() -> Image.Image:
    """Grass with room to move the view over one repeat of its texture."""
    grass = art("grass").convert("RGB")
    size = grass.width
    meadow = Image.new("RGB", (WIDTH + size, HEIGHT + size))
    columns, rows = math.ceil(meadow.width / size), math.ceil(meadow.height / size)
    for column in range(columns):
        for row in range(rows):
            meadow.paste(grass, (column * size, row * size))
    return meadow


__all__ = ["draw"]
