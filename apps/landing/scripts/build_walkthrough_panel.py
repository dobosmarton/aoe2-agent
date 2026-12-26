"""Build the selection panel of the home page village from a local game install.

A visitor can select anything in the village and sees the game's own bottom panel for
it. This writes, under public/walkthrough/aoe2/:

- panel-commands.webp and panel-info.webp: the wood panel for the command buttons and
  the cloth panel for the object's name, portrait and values, in the art set of the
  recorded game, with the civilization's emblem
- panel-info-narrow.webp: the cloth panel with its middle taken out, for phones
- panel-icons.webp: one square cell per portrait, command and value icon

and, for the scene, components/walkthrough/selection-data.json: per kind of object its
name, health, values, portrait and command buttons. Names come from the game's English
strings and numbers from its unit data, both for the recorded age (Feudal). The recorded
Town Center panel is the check: other values than it shows stop the build.

    uv run python apps/landing/scripts/build_walkthrough_panel.py \
        --game "<Steam>/steamapps/common/AoE2DE/AgeOfEmpires2Data"

The game files themselves are not in the repository; the output is committed.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

import numpy as np
from build_walkthrough_sprites import OUT, PLAYER_BLUE
from PIL import Image
from sld import Frame, Layer, tint

if TYPE_CHECKING:
    from collections.abc import Iterator

SELECTION_DATA = (
    Path(__file__).resolve().parent.parent / "src/components/walkthrough/selection-data.json"
)

# Where the parts lie in the game's panel art (x0, y0, x1, y1 px of the source images).
COMMANDS_BOX = (0, 0, 560, 413)
INFO_BOX = (0, 0, 1330, 413)
# The emblem behind the text: x, y, width, height (widgetui/commandpanel.json, CivEmblem).
EMBLEM_BOX = (403, 93, 450, 280)
# The phone version keeps this much of the cloth's left and right side, px, and blends
# one into the other over NARROW_BLEND.
NARROW_LEFT, NARROW_RIGHT = 720, 180
NARROW_BLEND = 160
NARROW_EMBLEM_X = 300
CELL = 128
ICON_COLUMNS = 8

# The panel of the recorded Town Center: health, melee and pierce armour, attack, range.
RECORDED_TOWN_CENTER = (2400, 4, 6, 5, 6)

# Unit data types (genieutils): what kind of record a unit id has.
EYE_CANDY, CREATABLE, BUILDING = 10, 70, 80
# Damage classes every combat record lists: pierce, melee, and all units (31).
PIERCE, MELEE = 3, 4
ARMOUR_CLASSES = {PIERCE, MELEE, 31}
RESOURCES = ("food", "wood", "stone", "gold")

NEEDS_HOUSES = 3005


class Command(TypedDict):
    icon: str
    # Column and row in the 5 x 3 button grid, from 0.
    column: int
    row: int
    # Red: the resources are missing. Dark: not available now. Both as in the recording.
    state: NotRequired[str]


class Stat(TypedDict):
    icon: str
    value: str


class Selectable(TypedDict):
    name: str
    icon: str
    health: int
    stats: list[Stat]
    commands: list[Command]


class Icons(TypedDict):
    columns: int
    rows: int
    cells: dict[str, int]


class SelectionData(TypedDict):
    icons: Icons
    needsHouses: str
    objects: dict[str, Selectable]


@dataclass(frozen=True, slots=True)
class Source:
    """One kind of object in the game's unit data."""

    kind: int
    unit: int
    name: int
    icon: str
    commands: tuple[Command, ...] = ()
    garrison: int = 0


@dataclass(frozen=True, slots=True)
class Combat:
    melee_armour: int
    pierce_armour: int
    attack: int
    range: float


@dataclass(frozen=True, slots=True)
class UnitRecord:
    health: int
    resource: tuple[str, int] | None
    combat: Combat | None


def button(icon: str, column: int, row: int, state: str | None = None) -> Command:
    command: Command = {"icon": icon, "column": column, "row": row}

    if state is not None:
        command["state"] = state

    return command


# The buttons a selected villager, Town Center and mill have in the recordings.
VILLAGER_COMMANDS = (
    button("build_economy", 0, 0),
    button("build_military", 1, 0),
    button("repair", 2, 0),
    button("garrison_in", 4, 0),
    button("seek_shelter", 3, 1),
    button("stop", 4, 1),
)
TOWN_CENTER_COMMANDS = (
    button("villager_m", 0, 0),
    button("gather_point", 4, 0),
    button("loom", 0, 1),
    button("wheelbarrow", 1, 1),
    button("town_watch", 2, 1),
    button("castle_age", 0, 2, "red"),
    button("town_bell", 4, 2),
)
MILL_COMMANDS = (
    button("horse_collar", 0, 0, "dark"),
    button("farm", 3, 0),
    button("reseed", 4, 0),
)

SOURCES = {
    "town_center": Source(BUILDING, 71, 5164, "town_center", TOWN_CENTER_COMMANDS, garrison=15),
    "house": Source(BUILDING, 463, 5344, "house"),
    "mill": Source(BUILDING, 129, 5157, "mill", MILL_COMMANDS),
    "lumber_camp": Source(BUILDING, 563, 5464, "lumber_camp", (button("double_bit_axe", 0, 0),)),
    "mining_camp": Source(
        BUILDING,
        585,
        5487,
        "mining_camp",
        (button("gold_mining", 0, 0), button("stone_mining", 1, 0)),
    ),
    "tower": Source(BUILDING, 598, 5504, "outpost"),
    "farm": Source(BUILDING, 50, 5149, "farm"),
    "lumberjack_m": Source(CREATABLE, 123, 5125, "lumberjack_m", VILLAGER_COMMANDS),
    "lumberjack_f": Source(CREATABLE, 218, 5125, "lumberjack_f", VILLAGER_COMMANDS),
    "farmer_m": Source(CREATABLE, 259, 5123, "farmer_m", VILLAGER_COMMANDS),
    "farmer_f": Source(CREATABLE, 214, 5123, "farmer_f", VILLAGER_COMMANDS),
    "gold_miner_m": Source(CREATABLE, 579, 5482, "gold_miner_m", VILLAGER_COMMANDS),
    "gold_miner_f": Source(CREATABLE, 581, 5482, "gold_miner_f", VILLAGER_COMMANDS),
    "stone_miner_m": Source(CREATABLE, 124, 5126, "stone_miner_m", VILLAGER_COMMANDS),
    "stone_miner_f": Source(CREATABLE, 220, 5126, "stone_miner_f", VILLAGER_COMMANDS),
    "builder_m": Source(CREATABLE, 118, 5122, "builder_m", VILLAGER_COMMANDS),
    "builder_f": Source(CREATABLE, 212, 5122, "builder_f", VILLAGER_COMMANDS),
    "deer": Source(CREATABLE, 65, 5071, "deer"),
    "boar": Source(CREATABLE, 48, 5406, "boar"),
    "gold_mine": Source(EYE_CANDY, 66, 5400, "gold_mine"),
    "stone_mine": Source(EYE_CANDY, 102, 5252, "stone_mine"),
    "oak": Source(EYE_CANDY, 411, 5277, "tree"),
    "pine": Source(EYE_CANDY, 350, 5399, "tree"),
}

# Icon files under widgetui/textures/ingame, by the number they start with.
PORTRAITS = {
    "town_center": ("buildings", 28),
    "house": ("buildings", 34),
    "mill": ("buildings", 20),
    "lumber_camp": ("buildings", 40),
    "mining_camp": ("buildings", 39),
    "outpost": ("buildings", 38),
    "farm": ("buildings", 35),
    "villager_m": ("units", 15),
    "villager_f": ("units", 16),
    "lumberjack_m": ("units", 339),
    "lumberjack_f": ("units", 338),
    "farmer_m": ("units", 332),
    "farmer_f": ("units", 331),
    "gold_miner_m": ("units", 334),
    "gold_miner_f": ("units", 333),
    "stone_miner_m": ("units", 336),
    "stone_miner_f": ("units", 335),
    "builder_m": ("units", 330),
    "builder_f": ("units", 329),
    "deer": ("units", 3),
    "boar": ("units", 98),
    "gold_mine": ("units", 14),
    "stone_mine": ("units", 9),
    "tree": ("units", 32),
    "build_economy": ("actions", 30),
    "build_military": ("actions", 31),
    "repair": ("actions", 28),
    "garrison_in": ("actions", 2),
    "drop_off": ("actions", 87),
    "seek_shelter": ("actions", 88),
    "stop": ("actions", 3),
    "gather_point": ("actions", 45),
    "town_bell": ("actions", 49),
    "reseed": ("actions", 70),
    "loom": ("tech", 6),
    "wheelbarrow": ("tech", 79),
    "town_watch": ("tech", 69),
    "castle_age": ("tech", 31),
    "horse_collar": ("tech", 2),
    "double_bit_axe": ("tech", 70),
    "gold_mining": ("tech", 15),
    "stone_mining": ("tech", 87),
}
# Only these keep the player-colour mask in their alpha channel.
MASKED_FOLDERS = ("units", "buildings")
STAT_ICONS = ("garrison", "armor", "damage", "range", *RESOURCES)


def class_values(data: bytes, offset: int) -> dict[int, int] | None:
    """A counted list of (damage class, amount) at `offset`, if one is there."""
    (count,) = struct.unpack_from("<h", data, offset)

    if not 0 <= count <= 40:
        return None

    values = struct.unpack_from(f"<{2 * count}h", data, offset + 2)
    pairs = dict(zip(values[::2], values[1::2], strict=True))

    if len(pairs) != count or any(not 0 <= c < 70 for c in pairs):
        return None

    return pairs


def read_combat(data: bytes, record: int) -> Combat:
    """The first armour list of the record and the values the panel shows, after it."""
    for offset in range(record + 100, record + 2000):
        armour = class_values(data, offset)

        if armour is None or not armour.keys() >= ARMOUR_CLASSES:
            continue

        end = offset + 2 + 4 * len(armour)
        (attack,) = struct.unpack_from("<h", data, end + 50)
        (reach,) = struct.unpack_from("<f", data, end + 52)

        return Combat(armour[MELEE], armour[PIERCE], attack, reach)

    raise ValueError(f"no armour list in the unit record at {record}")


def read_unit(data: bytes, source: Source) -> UnitRecord:
    record = data.find(struct.pack("<Bhi", source.kind, source.unit, source.name))

    if record < 0:
        raise ValueError(f"unit {source.unit} is not in the unit data")

    (health,) = struct.unpack_from("<h", data, record + 22)
    # What a mine, tree or animal holds: resource type, then amount.
    kind, amount = struct.unpack_from("<hf", data, record + 136)
    holds = source.kind == EYE_CANDY or source.icon in ("deer", "boar")
    resource = (RESOURCES[kind], round(amount)) if holds else None
    combat = None if source.kind == EYE_CANDY else read_combat(data, record)

    return UnitRecord(health, resource, combat)


def combat_stats(combat: Combat) -> Iterator[Stat]:
    """The panel leaves out values of zero."""
    armour = (combat.melee_armour, combat.pierce_armour)

    if any(armour):
        yield {"icon": "armor", "value": f"{armour[0]}/{armour[1]}"}
    if combat.attack:
        yield {"icon": "damage", "value": str(combat.attack)}
    if combat.range:
        yield {"icon": "range", "value": f"{combat.range:g}"}


def describe(source: Source, unit: UnitRecord, names: dict[int, str]) -> Selectable:
    stats: list[Stat] = []

    if source.garrison:
        stats.append({"icon": "garrison", "value": f"0/{source.garrison}"})
    if unit.combat is not None:
        stats.extend(combat_stats(unit.combat))
    if unit.resource is not None:
        stats.append({"icon": unit.resource[0], "value": str(unit.resource[1])})

    return {
        "name": names[source.name],
        "icon": source.icon,
        # The panel shows no health for trees and mines, only what they hold.
        "health": 0 if source.kind == EYE_CANDY else unit.health,
        "stats": stats,
        "commands": list(source.commands),
    }


def check_town_center(unit: UnitRecord) -> None:
    combat = unit.combat
    values = combat and (
        unit.health,
        combat.melee_armour,
        combat.pierce_armour,
        combat.attack,
        combat.range,
    )

    if values != RECORDED_TOWN_CENTER:
        raise ValueError(f"Town Center is {values}, the recording shows {RECORDED_TOWN_CENTER}")


def read_names(game: Path) -> dict[int, str]:
    path = game / "resources/en/strings/key-value/key-value-strings-utf8.txt"
    lines = re.findall(r'^(\d+) "(.*)"', path.read_text(encoding="utf-8-sig"), re.MULTILINE)

    return {int(number): text for number, text in lines}


def read_objects(game: Path, names: dict[int, str]) -> dict[str, Selectable]:
    packed = (game / "resources/_common/dat/empires2_x2_p1.dat").read_bytes()
    data = zlib.decompress(packed, -zlib.MAX_WBITS)
    units = {key: read_unit(data, source) for key, source in SOURCES.items()}

    check_town_center(units["town_center"])

    return {key: describe(source, units[key], names) for key, source in SOURCES.items()}


def numbered_file(folder: Path, number: int) -> Path:
    found = [path for path in folder.iterdir() if path.name.startswith(f"{number:03d}_")]

    if len(found) != 1:
        raise ValueError(f"{len(found)} icons with number {number} in {folder}")

    return found[0]


def paint_player_colour(icon: Image.Image) -> Image.Image:
    """The icon with its mask painted: an alpha of 0 is player colour."""
    pixels = np.asarray(icon.convert("RGBA")).copy()
    mask = 255 - pixels[:, :, 3]

    pixels[:, :, 3] = 255
    size = (icon.width, icon.height)
    frame = Frame(size, (0, 0), main=Layer(0, 0, pixels), player=Layer(0, 0, mask))

    return Image.fromarray(tint(frame, PLAYER_BLUE), "RGBA")


def load_icons(textures: Path) -> dict[str, Image.Image]:
    size = (CELL, CELL)
    border = Image.open(textures / "icons/icon_overlay_normal.png").convert("RGBA")
    border = border.resize(size, Image.Resampling.LANCZOS)
    icons: dict[str, Image.Image] = {}

    for name, (folder, number) in PORTRAITS.items():
        source = Image.open(numbered_file(textures / folder, number))
        painted = paint_player_colour(source) if folder in MASKED_FOLDERS else source
        icon = Image.new("RGBA", size, (0, 0, 0, 255))
        icon.alpha_composite(painted.convert("RGBA").resize(size, Image.Resampling.LANCZOS))
        icon.alpha_composite(border)
        icons[name] = icon

    for name in STAT_ICONS:
        icon = Image.open(textures / f"staticons/{name}.png").convert("RGBA")
        icons[f"stat_{name}"] = icon.resize(size, Image.Resampling.LANCZOS)

    return icons


def write_icons(textures: Path) -> Icons:
    icons = load_icons(textures)
    rows = -(-len(icons) // ICON_COLUMNS)
    sheet = Image.new("RGBA", (ICON_COLUMNS * CELL, rows * CELL), (0, 0, 0, 0))

    for index, icon in enumerate(icons.values()):
        sheet.paste(icon, (index % ICON_COLUMNS * CELL, index // ICON_COLUMNS * CELL))

    sheet.save(OUT / "panel-icons.webp", quality=88, method=6)

    return {
        "columns": ICON_COLUMNS,
        "rows": rows,
        "cells": {name: index for index, name in enumerate(icons)},
    }


def with_emblem(cloth: Image.Image, emblem: Image.Image, x: int) -> Image.Image:
    _, y, width, height = EMBLEM_BOX
    result = cloth.copy()

    result.alpha_composite(emblem.resize((width, height), Image.Resampling.LANCZOS), (x, y))

    return result


def narrowed(cloth: Image.Image) -> Image.Image:
    """The cloth's left and right side, without the middle."""
    right_side = NARROW_RIGHT + NARROW_BLEND
    result = cloth.crop((0, 0, NARROW_LEFT + NARROW_RIGHT, cloth.height))
    right = cloth.crop((cloth.width - right_side, 0, cloth.width, cloth.height))
    ramp = np.clip(np.arange(right_side) / NARROW_BLEND, 0, 1) * 255
    mask = Image.fromarray(np.tile(ramp.astype(np.uint8), (cloth.height, 1)), "L")

    result.paste(right, (result.width - right_side, 0), mask)

    return result


def write_panels(textures: Path) -> None:
    art = textures / "panels/SLAV"
    commands = Image.open(art / "command-panel_extended.png").convert("RGBA").crop(COMMANDS_BOX)
    cloth = Image.open(art / "single-selection-panel.png").convert("RGBA").crop(INFO_BOX)
    emblem = Image.open(textures / "emblems/magyars.png").convert("RGBA")

    panels = {
        "panel-commands": commands,
        "panel-info": with_emblem(cloth, emblem, EMBLEM_BOX[0]),
        "panel-info-narrow": with_emblem(narrowed(cloth), emblem, NARROW_EMBLEM_X),
    }

    for name, image in panels.items():
        image.save(OUT / f"{name}.webp", quality=84, method=6)
        print(f"{name} {image.width}x{image.height}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--game", type=Path, required=True, help="AgeOfEmpires2Data folder of the game install"
    )
    game: Path = parser.parse_args().game
    textures = game / "widgetui/textures/ingame"
    names = read_names(game)

    write_panels(textures)
    selection: SelectionData = {
        "icons": write_icons(textures),
        "needsHouses": names[NEEDS_HOUSES],
        "objects": read_objects(game, names),
    }
    SELECTION_DATA.write_text(json.dumps(selection, indent=2) + "\n")
    print(f"{len(selection['objects'])} kinds, {len(selection['icons']['cells'])} icons")


if __name__ == "__main__":
    main()
