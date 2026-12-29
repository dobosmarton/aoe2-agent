"""Write what each civilization lacks from the aoe2techtree data.

Usage:
    uv run python -I scripts/build_civilizations.py path/to/data.json

The file is
https://raw.githubusercontent.com/SiegeEngineers/aoe2techtree/master/data/data.json.
Actions are matched by game ID: the data's internal names are unreliable (unit 74,
the militia, is called "SPRMN"). A unit upgrade is available when the unit it
produces is. The castle's unique unit is not written: the agent reads it from the
game.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

from gameplay_agent.policy.catalog import PURCHASE_KINDS, SPECS, UNIQUE_UNIT_ACTIONS
from pydantic import TypeAdapter
from typing_extensions import TypedDict  # pydantic needs it below Python 3.12

TreeGroup = Literal["Building", "Unit", "Tech"]


class CivilizationTree(TypedDict):
    """The game IDs one civilization can build, train and research."""

    Building: list[int]
    Unit: list[int]
    Tech: list[int]


class TechTreeData(TypedDict):
    """The part of aoe2techtree's data.json this script reads."""

    civs: dict[str, CivilizationTree]


# The game object behind each catalog action that has one.
_GAME_OBJECTS: dict[str, tuple[TreeGroup, int]] = {
    "advance_to_feudal": ("Tech", 101),
    "advance_to_castle": ("Tech", 102),
    "advance_to_imperial": ("Tech", 103),
    "build_house": ("Building", 70),
    "build_mill": ("Building", 68),
    "build_lumber_camp": ("Building", 562),
    "build_mining_camp": ("Building", 584),
    "build_farm": ("Building", 50),
    "build_barracks": ("Building", 12),
    "build_archery_range": ("Building", 87),
    "build_stable": ("Building", 101),
    "build_blacksmith": ("Building", 103),
    "build_market": ("Building", 84),
    "build_siege_workshop": ("Building", 49),
    "build_monastery": ("Building", 104),
    "build_university": ("Building", 209),
    "build_castle": ("Building", 82),
    "build_tower": ("Building", 79),
    "build_town_center": ("Building", 621),
    "queue_villager": ("Unit", 83),
    "train_militia": ("Unit", 74),
    "train_spearman": ("Unit", 93),
    "train_archer": ("Unit", 4),
    "train_skirmisher": ("Unit", 7),
    "train_scout_cavalry": ("Unit", 448),
    "train_knight": ("Unit", 38),
    "research_loom": ("Tech", 22),
    "research_wheelbarrow": ("Tech", 213),
    "research_horse_collar": ("Tech", 14),
    "research_double_bit_axe": ("Tech", 202),
    "research_gold_mining": ("Tech", 55),
    "research_hand_cart": ("Tech", 249),
    "research_heavy_plow": ("Tech", 13),
    "research_crop_rotation": ("Tech", 12),
    "research_bow_saw": ("Tech", 203),
    "research_two_man_saw": ("Tech", 221),
    "research_gold_shaft_mining": ("Tech", 182),
    "research_stone_mining": ("Tech", 278),
    "research_stone_shaft_mining": ("Tech", 279),
    "research_man_at_arms": ("Unit", 75),
    "research_long_swordsman": ("Unit", 77),
    "research_two_handed_swordsman": ("Unit", 473),
    "research_champion": ("Unit", 567),
    "research_pikeman": ("Unit", 358),
    "research_halberdier": ("Unit", 359),
    "research_arson": ("Tech", 602),
    "research_crossbowman": ("Unit", 24),
    "research_arbalester": ("Unit", 492),
    "research_elite_skirmisher": ("Unit", 6),
    "research_thumb_ring": ("Tech", 437),
    "research_light_cavalry": ("Unit", 546),
    "research_hussar": ("Unit", 441),
    "research_cavalier": ("Unit", 283),
    "research_paladin": ("Unit", 569),
    "research_bloodlines": ("Tech", 435),
    "research_husbandry": ("Tech", 39),
    "train_battering_ram": ("Unit", 1258),
    "train_mangonel": ("Unit", 280),
    "train_scorpion": ("Unit", 279),
    "research_forging": ("Tech", 67),
    "research_iron_casting": ("Tech", 68),
    "research_blast_furnace": ("Tech", 75),
    "research_scale_mail_armor": ("Tech", 74),
    "research_chain_mail_armor": ("Tech", 76),
    "research_plate_mail_armor": ("Tech", 77),
    "research_scale_barding_armor": ("Tech", 81),
    "research_chain_barding_armor": ("Tech", 82),
    "research_plate_barding_armor": ("Tech", 80),
    "research_fletching": ("Tech", 199),
    "research_bodkin_arrow": ("Tech", 200),
    "research_bracer": ("Tech", 201),
    "research_padded_archer_armor": ("Tech", 211),
    "research_leather_archer_armor": ("Tech", 212),
    "research_ring_archer_armor": ("Tech", 219),
    "research_capped_ram": ("Unit", 422),
    "research_siege_ram": ("Unit", 548),
    "research_onager": ("Unit", 550),
    "research_siege_onager": ("Unit", 588),
    "research_heavy_scorpion": ("Unit", 542),
    "train_trebuchet": ("Unit", 331),
    "train_petard": ("Unit", 440),
    "research_masonry": ("Tech", 50),
    "research_architecture": ("Tech", 51),
    "research_treadmill_crane": ("Tech", 54),
    "research_ballistics": ("Tech", 93),
    "research_chemistry": ("Tech", 47),
    "research_siege_engineers": ("Tech", 377),
    "research_murder_holes": ("Tech", 322),
    "research_heated_shot": ("Tech", 380),
    "research_hoardings": ("Tech", 379),
    "research_sappers": ("Tech", 321),
    "research_conscription": ("Tech", 315),
}


def unavailable_actions(tree: CivilizationTree) -> list[str]:
    """The catalog actions one civilization cannot buy: its tree lacks the game object."""
    return sorted(
        action for action, (group, game_id) in _GAME_OBJECTS.items() if game_id not in tree[group]
    )


def unmapped_actions() -> list[str]:
    """Catalog actions in the game that have no game ID here, so can't be looked up.

    Every civilization's castle trains a unique unit, so those actions need none.
    """
    return [
        spec.id
        for spec in SPECS
        if spec.kind in PURCHASE_KINDS
        and spec.id not in _GAME_OBJECTS
        and spec.id not in UNIQUE_UNIT_ACTIONS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="aoe2techtree data.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[1] / "apps/agent/src/policy/civilizations.json",
    )
    arguments = parser.parse_args()
    data_path: Path = arguments.data
    output: Path = arguments.output
    if unmapped := unmapped_actions():
        raise SystemExit(f"catalog actions without a game ID: {', '.join(unmapped)}")
    data = TypeAdapter(TechTreeData).validate_json(data_path.read_bytes())
    lacking = {name: unavailable_actions(tree) for name, tree in sorted(data["civs"].items())}
    output.write_text(json.dumps(lacking, indent=2) + "\n", encoding="utf-8")
    print(f"{output}: {len(lacking)} civilizations")


if __name__ == "__main__":
    main()
