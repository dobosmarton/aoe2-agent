"""Named, bounded actions shared by policy choices and execution adapters.

Bindings describe the shipped AoE2 hotkey profile. They still require an
in-game smoke test: static metadata cannot prove a player's layout matches it.
Prices are the base game's; `civilization.py` holds what each civilization
lacks or pays differently.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeAlias

from ..players import ENEMY_COLORS, EnemyColor

if TYPE_CHECKING:
    from collections.abc import Mapping

Resource = Literal["food", "wood", "gold", "stone"]
Cost: TypeAlias = tuple[tuple[Resource, int], ...]
Age = Literal["Dark Age", "Feudal Age", "Castle Age", "Imperial Age"]
ActionKind = Literal[
    "wait", "build", "research", "train", "assign", "reassign", "attack", "handoff"
]
# The kinds that buy something from the game, as the planner and each civilization see them.
PURCHASE_KINDS: frozenset[ActionKind] = frozenset({"build", "train", "research"})


@dataclass(frozen=True, slots=True)
class ActionSpec:
    id: str
    description: str
    kind: ActionKind
    cost: Cost = ()
    age: Age = "Dark Age"
    requires: frozenset[str] = frozenset()
    subject: str = ""
    menu: str = ""
    key: str = ""
    goto_key: str = ""
    goto_modifiers: tuple[str, ...] = ()
    unique: bool = False
    # The research that must be finished first: an upgrade takes over its slot.
    after: str = ""
    # How long it takes: a research once its building starts it, a building with
    # one villager building it (aoe2techtree data).
    seconds: int = 0

    def price(self, resource: Resource) -> int:
        return next((amount for kind, amount in self.cost if kind == resource), 0)


# Buildings reached with a ctrl "go to building" key, to train or research at.
ProductionBuilding = Literal[
    "barracks", "archery_range", "stable", "blacksmith", "siege_workshop", "university", "castle"
]
_GOTO_KEY_BY_BUILDING: Mapping[ProductionBuilding, str] = MappingProxyType(
    {
        "barracks": "b",
        "archery_range": "a",
        "stable": "l",
        "blacksmith": "s",
        "siege_workshop": "k",
        "university": "u",
        "castle": "v",
    }
)

# The game's population limit: villagers and army share it, and houses past it add nothing.
POPULATION_LIMIT = 200
# Units one training order queues at most, and the share of the uncommitted bank
# it may spend: an order must not empty what an age-up or a building is saved for.
TRAINING_BATCH_LIMIT = 5
TRAINING_BANK_SHARE = 0.5
_GATHERED: tuple[Resource, ...] = ("food", "wood", "gold", "stone")


def _upgrade(
    subject: str,
    description: str,
    cost: Cost,
    *,
    age: Age,
    building: ProductionBuilding,
    key: str,
    seconds: int,
    after: str = "",
) -> ActionSpec:
    """A research at a military building, blacksmith, university or castle, in slot `key`.

    Slots read off the panels in game 12 and the probe of 2026-12-12: a unit's
    upgrade sits in the second row under the unit (a, s, d), and the building's
    technologies in the third (z, x, c). The blacksmith has one slot per line:
    q melee attack, w infantry armor, e cavalry armor, a archer attack, s archer
    armor. The next upgrade of a line appears in the same slot once the one
    before it is finished. University and castle slots are from the game's hotkey
    settings. Costs and research times are from the aoe2techtree data.
    """
    return ActionSpec(
        f"research_{subject}",
        description,
        "research",
        cost,
        age=age,
        requires=frozenset({building}),
        subject=subject,
        key=key,
        goto_key=_GOTO_KEY_BY_BUILDING[building],
        goto_modifiers=("ctrl",),
        after=after,
        seconds=seconds,
    )


def _train(
    subject: str,
    description: str,
    cost: Cost,
    *,
    building: ProductionBuilding,
    key: str,
    age: Age = "Dark Age",
) -> ActionSpec:
    """Training `subject` at `building`, in slot `key`: one order queues a batch."""
    return ActionSpec(
        f"train_{subject}",
        f"{description}; one order queues up to {TRAINING_BATCH_LIMIT} and the cost is for each.",
        "train",
        cost,
        age=age,
        requires=frozenset({building}),
        subject=subject,
        key=key,
        goto_key=_GOTO_KEY_BY_BUILDING[building],
        goto_modifiers=("ctrl",),
    )


def attack_action(color: EnemyColor) -> str:
    """The id of the action that sends the army against `color`."""
    return f"attack_{color}"


SPECS: tuple[ActionSpec, ...] = (
    ActionSpec("wait", "Preserve resources while the economy gathers.", "wait"),
    ActionSpec(
        "advance_to_feudal",
        "Research Feudal Age after the Dark Age buildings.",
        "research",
        (("food", 500),),
        subject="feudal_age",
        key="z",
        goto_key="h",
    ),
    ActionSpec(
        "advance_to_castle",
        "Research Castle Age after two Feudal buildings.",
        "research",
        (("food", 800), ("gold", 200)),
        age="Feudal Age",
        subject="castle_age",
        key="z",
        goto_key="h",
    ),
    ActionSpec(
        "advance_to_imperial",
        "Research Imperial Age after two Castle buildings.",
        "research",
        (("food", 1000), ("gold", 800)),
        age="Castle Age",
        subject="imperial_age",
        key="z",
        goto_key="h",
    ),
    ActionSpec(
        "build_house",
        "Add population capacity when production needs room.",
        "build",
        (("wood", 25),),
        subject="house",
        menu="q",
        key="q",
        seconds=25,
    ),
    ActionSpec(
        "build_mill",
        "Build a mill to unlock farms and Feudal progress.",
        "build",
        (("wood", 100),),
        subject="mill",
        menu="q",
        key="w",
        unique=True,
        seconds=35,
    ),
    ActionSpec(
        "build_lumber_camp",
        "Build a lumber camp at a visible forest.",
        "build",
        (("wood", 100),),
        subject="lumber_camp",
        menu="q",
        key="r",
        unique=True,
        seconds=35,
    ),
    ActionSpec(
        "build_mining_camp",
        "Build a mining camp at a visible mine.",
        "build",
        (("wood", 100),),
        subject="mining_camp",
        menu="q",
        key="e",
        unique=True,
        seconds=35,
    ),
    ActionSpec(
        "build_farm",
        "Build one farm when the mill stands and food sources are scarce.",
        "build",
        (("wood", 60),),
        subject="farm",
        menu="q",
        key="a",
        requires=frozenset({"mill"}),
        seconds=15,
    ),
    ActionSpec(
        "build_barracks",
        "Build a barracks for infantry and Feudal military access.",
        "build",
        (("wood", 175),),
        subject="barracks",
        menu="w",
        key="q",
        unique=True,
        seconds=50,
    ),
    ActionSpec(
        "build_archery_range",
        "Build an archery range after a barracks.",
        "build",
        (("wood", 175),),
        age="Feudal Age",
        requires=frozenset({"barracks"}),
        subject="archery_range",
        menu="w",
        key="w",
        unique=True,
        seconds=50,
    ),
    ActionSpec(
        "build_stable",
        "Build a stable after a barracks.",
        "build",
        (("wood", 175),),
        age="Feudal Age",
        requires=frozenset({"barracks"}),
        subject="stable",
        menu="w",
        key="e",
        unique=True,
        seconds=50,
    ),
    ActionSpec(
        "build_blacksmith",
        "Build a blacksmith for Castle prerequisites and upgrades.",
        "build",
        (("wood", 150),),
        age="Feudal Age",
        subject="blacksmith",
        menu="q",
        key="s",
        unique=True,
        seconds=40,
    ),
    ActionSpec(
        "build_market",
        "Build a market for Castle prerequisites and trade.",
        "build",
        (("wood", 175),),
        age="Feudal Age",
        subject="market",
        # The economic menu's second row: farm a, blacksmith s, market d, monastery f.
        # Live, "v" opened nothing and 7 of 8 markets were clicked with none on the cursor.
        menu="q",
        key="d",
        unique=True,
        seconds=60,
    ),
    ActionSpec(
        "build_siege_workshop",
        "Build a siege workshop in Castle Age.",
        "build",
        (("wood", 200),),
        age="Castle Age",
        subject="siege_workshop",
        menu="w",
        key="r",
        unique=True,
        seconds=40,
    ),
    ActionSpec(
        "build_monastery",
        "Build a monastery in Castle Age.",
        "build",
        (("wood", 175),),
        age="Castle Age",
        subject="monastery",
        menu="q",
        key="f",
        unique=True,
        seconds=40,
    ),
    ActionSpec(
        "build_university",
        "Build a university in Castle Age.",
        "build",
        (("wood", 200),),
        age="Castle Age",
        subject="university",
        menu="q",
        key="g",
        unique=True,
        seconds=60,
    ),
    ActionSpec(
        "build_castle",
        "Build a castle: a strong defence that fires on attackers.",
        "build",
        (("stone", 650),),
        age="Castle Age",
        subject="castle",
        menu="w",
        key="c",
        unique=True,
        seconds=200,
    ),
    ActionSpec(
        "queue_villager",
        "Queue one villager when food and housing permit.",
        "train",
        (("food", 50),),
        subject="villager",
        key="q",
        goto_key="h",
    ),
    _train(
        "militia",
        "Train militia at a barracks",
        (("food", 50), ("gold", 20)),
        building="barracks",
        key="q",
    ),
    _train(
        "spearman",
        "Train spearmen at a barracks",
        (("food", 35), ("wood", 25)),
        age="Feudal Age",
        building="barracks",
        key="w",
    ),
    _train(
        "archer",
        "Train archers at an archery range",
        (("wood", 25), ("gold", 45)),
        age="Feudal Age",
        building="archery_range",
        key="q",
    ),
    _train(
        "skirmisher",
        "Train skirmishers at an archery range",
        (("food", 25), ("wood", 35)),
        age="Feudal Age",
        building="archery_range",
        key="w",
    ),
    _train(
        "scout_cavalry",
        "Train scout cavalry at a stable",
        (("food", 80),),
        age="Feudal Age",
        building="stable",
        key="q",
    ),
    _train(
        "knight",
        "Train knights at a stable",
        (("food", 60), ("gold", 75)),
        age="Castle Age",
        building="stable",
        key="w",
    ),
    _train(
        "battering_ram",
        "Train battering rams at a siege workshop: they break buildings and gates and "
        "shrug off arrows",
        (("wood", 160), ("gold", 75)),
        age="Castle Age",
        building="siege_workshop",
        key="q",
    ),
    _train(
        "mangonel",
        "Train mangonels at a siege workshop: their shot hits every unit in a small area",
        (("wood", 160), ("gold", 135)),
        age="Castle Age",
        building="siege_workshop",
        key="w",
    ),
    _train(
        "scorpion",
        "Train scorpions at a siege workshop: their bolt pierces every unit in a line",
        (("wood", 75), ("gold", 75)),
        age="Castle Age",
        building="siege_workshop",
        key="e",
    ),
    _train(
        "trebuchet",
        "Train trebuchets at a castle: they outrange castles and towers and smash "
        "buildings, but must unpack before firing and cannot hit units next to them",
        (("wood", 200), ("gold", 200)),
        age="Imperial Age",
        building="castle",
        key="w",
    ),
    _train(
        "petard",
        "Train petards at a castle: each blows itself up against a building or wall for "
        "heavy damage",
        (("food", 65), ("gold", 20)),
        age="Castle Age",
        building="castle",
        key="e",
    ),
    # Its price is the civilization's, read from the castle's help panel.
    _train(
        "unique_unit",
        "Train the civilization's unique unit at a castle",
        (),
        age="Castle Age",
        building="castle",
        key="q",
    ),
    ActionSpec(
        "research_loom",
        "Research Loom at the Town Center.",
        "research",
        (("gold", 50),),
        subject="loom",
        seconds=25,
        key="a",
        goto_key="h",
    ),
    ActionSpec(
        "research_wheelbarrow",
        "Research Wheelbarrow at the Town Center.",
        "research",
        (("food", 175), ("wood", 50)),
        age="Feudal Age",
        subject="wheelbarrow",
        seconds=75,
        key="s",
        goto_key="h",
    ),
    ActionSpec(
        "research_horse_collar",
        "Research Horse Collar at the mill.",
        "research",
        (("food", 75), ("wood", 75)),
        age="Feudal Age",
        subject="horse_collar",
        seconds=20,
        key="q",
        goto_key="i",
        goto_modifiers=("ctrl",),
        requires=frozenset({"mill"}),
    ),
    ActionSpec(
        "research_double_bit_axe",
        "Research Double-Bit Axe at the lumber camp.",
        "research",
        (("food", 100), ("wood", 50)),
        age="Feudal Age",
        subject="double_bit_axe",
        seconds=25,
        key="q",
        goto_key="z",
        goto_modifiers=("ctrl",),
        requires=frozenset({"lumber_camp"}),
    ),
    ActionSpec(
        "research_gold_mining",
        "Research Gold Mining at the mining camp.",
        "research",
        (("food", 100), ("wood", 75)),
        age="Feudal Age",
        subject="gold_mining",
        seconds=30,
        key="q",
        goto_key="g",
        goto_modifiers=("ctrl",),
        requires=frozenset({"mining_camp"}),
    ),
    _upgrade(
        "man_at_arms",
        "Upgrade militia to men-at-arms at the barracks.",
        (("food", 100), ("gold", 40)),
        age="Feudal Age",
        building="barracks",
        key="a",
        seconds=40,
    ),
    _upgrade(
        "long_swordsman",
        "Upgrade men-at-arms to long swordsmen at the barracks.",
        (("food", 150), ("gold", 65)),
        age="Castle Age",
        building="barracks",
        key="a",
        seconds=40,
        after="man_at_arms",
    ),
    _upgrade(
        "two_handed_swordsman",
        "Upgrade long swordsmen to two-handed swordsmen at the barracks.",
        (("food", 200), ("gold", 100)),
        age="Imperial Age",
        building="barracks",
        key="a",
        seconds=45,
        after="long_swordsman",
    ),
    _upgrade(
        "champion",
        "Upgrade two-handed swordsmen to champions at the barracks.",
        (("food", 650), ("gold", 350)),
        age="Imperial Age",
        building="barracks",
        key="a",
        seconds=70,
        after="two_handed_swordsman",
    ),
    _upgrade(
        "pikeman",
        "Upgrade spearmen to pikemen at the barracks.",
        (("food", 160), ("gold", 90)),
        age="Castle Age",
        building="barracks",
        key="s",
        seconds=35,
    ),
    _upgrade(
        "halberdier",
        "Upgrade pikemen to halberdiers at the barracks.",
        (("food", 300), ("gold", 600)),
        age="Imperial Age",
        building="barracks",
        key="s",
        seconds=50,
        after="pikeman",
    ),
    _upgrade(
        "arson",
        "Research Arson at the barracks: infantry damage buildings faster.",
        (("food", 75), ("gold", 25)),
        age="Castle Age",
        building="barracks",
        key="c",
        seconds=25,
    ),
    _upgrade(
        "crossbowman",
        "Upgrade archers to crossbowmen at the archery range.",
        (("food", 175), ("gold", 100)),
        age="Castle Age",
        building="archery_range",
        key="a",
        seconds=35,
    ),
    _upgrade(
        "arbalester",
        "Upgrade crossbowmen to arbalesters at the archery range.",
        (("food", 450), ("gold", 350)),
        age="Imperial Age",
        building="archery_range",
        key="a",
        seconds=50,
        after="crossbowman",
    ),
    _upgrade(
        "elite_skirmisher",
        "Upgrade skirmishers to elite skirmishers at the archery range.",
        (("wood", 230), ("gold", 130)),
        age="Castle Age",
        building="archery_range",
        key="s",
        seconds=50,
    ),
    _upgrade(
        "thumb_ring",
        "Research Thumb Ring at the archery range: archers fire faster and hit.",
        (("food", 300), ("wood", 250)),
        age="Castle Age",
        building="archery_range",
        key="z",
        seconds=45,
    ),
    _upgrade(
        "light_cavalry",
        "Upgrade scout cavalry to light cavalry at the stable.",
        (("food", 150), ("gold", 50)),
        age="Castle Age",
        building="stable",
        key="a",
        seconds=45,
    ),
    _upgrade(
        "hussar",
        "Upgrade light cavalry to hussars at the stable.",
        (("food", 500), ("gold", 600)),
        age="Imperial Age",
        building="stable",
        key="a",
        seconds=50,
        after="light_cavalry",
    ),
    _upgrade(
        "cavalier",
        "Upgrade knights to cavaliers at the stable.",
        (("food", 300), ("gold", 300)),
        age="Imperial Age",
        building="stable",
        key="s",
        seconds=80,
    ),
    _upgrade(
        "paladin",
        "Upgrade cavaliers to paladins at the stable.",
        (("food", 1300), ("gold", 750)),
        age="Imperial Age",
        building="stable",
        key="s",
        seconds=170,
        after="cavalier",
    ),
    _upgrade(
        "bloodlines",
        "Research Bloodlines at the stable: mounted units gain hit points.",
        (("food", 150), ("gold", 100)),
        age="Feudal Age",
        building="stable",
        key="z",
        seconds=50,
    ),
    _upgrade(
        "husbandry",
        "Research Husbandry at the stable: mounted units move faster.",
        (("food", 150),),
        age="Castle Age",
        building="stable",
        key="x",
        seconds=40,
    ),
    _upgrade(
        "forging",
        "Research Forging at the blacksmith: infantry and cavalry attack +1.",
        (("food", 150),),
        age="Feudal Age",
        building="blacksmith",
        key="q",
        seconds=50,
    ),
    _upgrade(
        "iron_casting",
        "Research Iron Casting at the blacksmith: infantry and cavalry attack +1.",
        (("food", 220), ("gold", 120)),
        age="Castle Age",
        building="blacksmith",
        key="q",
        seconds=75,
        after="forging",
    ),
    _upgrade(
        "blast_furnace",
        "Research Blast Furnace at the blacksmith: infantry and cavalry attack +2.",
        (("food", 275), ("gold", 225)),
        age="Imperial Age",
        building="blacksmith",
        key="q",
        seconds=100,
        after="iron_casting",
    ),
    _upgrade(
        "scale_mail_armor",
        "Research Scale Mail Armor at the blacksmith: infantry armor +1/+1.",
        (("food", 100),),
        age="Feudal Age",
        building="blacksmith",
        key="w",
        seconds=40,
    ),
    _upgrade(
        "chain_mail_armor",
        "Research Chain Mail Armor at the blacksmith: infantry armor +1/+1.",
        (("food", 200), ("gold", 100)),
        age="Castle Age",
        building="blacksmith",
        key="w",
        seconds=55,
        after="scale_mail_armor",
    ),
    _upgrade(
        "plate_mail_armor",
        "Research Plate Mail Armor at the blacksmith: infantry armor +1/+2.",
        (("food", 300), ("gold", 150)),
        age="Imperial Age",
        building="blacksmith",
        key="w",
        seconds=70,
        after="chain_mail_armor",
    ),
    _upgrade(
        "scale_barding_armor",
        "Research Scale Barding Armor at the blacksmith: cavalry armor +1/+1.",
        (("food", 150),),
        age="Feudal Age",
        building="blacksmith",
        key="e",
        seconds=45,
    ),
    _upgrade(
        "chain_barding_armor",
        "Research Chain Barding Armor at the blacksmith: cavalry armor +1/+1.",
        (("food", 250), ("gold", 150)),
        age="Castle Age",
        building="blacksmith",
        key="e",
        seconds=60,
        after="scale_barding_armor",
    ),
    _upgrade(
        "plate_barding_armor",
        "Research Plate Barding Armor at the blacksmith: cavalry armor +1/+2.",
        (("food", 350), ("gold", 200)),
        age="Imperial Age",
        building="blacksmith",
        key="e",
        seconds=75,
        after="chain_barding_armor",
    ),
    _upgrade(
        "fletching",
        "Research Fletching at the blacksmith: archers, towers and Town Centers get +1 attack and +1 range.",
        (("food", 100), ("gold", 50)),
        age="Feudal Age",
        building="blacksmith",
        key="a",
        seconds=30,
    ),
    _upgrade(
        "bodkin_arrow",
        "Research Bodkin Arrow at the blacksmith: archers, towers and Town Centers get +1 attack and +1 range.",
        (("food", 200), ("gold", 100)),
        age="Castle Age",
        building="blacksmith",
        key="a",
        seconds=35,
        after="fletching",
    ),
    _upgrade(
        "bracer",
        "Research Bracer at the blacksmith: archers, towers and Town Centers get +1 attack and +1 range.",
        (("food", 300), ("gold", 200)),
        age="Imperial Age",
        building="blacksmith",
        key="a",
        seconds=40,
        after="bodkin_arrow",
    ),
    _upgrade(
        "padded_archer_armor",
        "Research Padded Archer Armor at the blacksmith: archer armor +1/+1.",
        (("food", 100),),
        age="Feudal Age",
        building="blacksmith",
        key="s",
        seconds=40,
    ),
    _upgrade(
        "leather_archer_armor",
        "Research Leather Archer Armor at the blacksmith: archer armor +1/+1.",
        (("food", 150), ("gold", 150)),
        age="Castle Age",
        building="blacksmith",
        key="s",
        seconds=55,
        after="padded_archer_armor",
    ),
    _upgrade(
        "ring_archer_armor",
        "Research Ring Archer Armor at the blacksmith: archer armor +1/+2.",
        (("food", 250), ("gold", 250)),
        age="Imperial Age",
        building="blacksmith",
        key="s",
        seconds=70,
        after="leather_archer_armor",
    ),
    _upgrade(
        "capped_ram",
        "Upgrade battering rams to capped rams at the siege workshop, existing ones included.",
        (("food", 300),),
        age="Castle Age",
        building="siege_workshop",
        key="a",
        seconds=50,
    ),
    _upgrade(
        "siege_ram",
        "Upgrade capped rams to siege rams at the siege workshop, existing ones included.",
        (("food", 1000),),
        age="Imperial Age",
        building="siege_workshop",
        key="a",
        seconds=75,
        after="capped_ram",
    ),
    _upgrade(
        "onager",
        "Upgrade mangonels to onagers at the siege workshop, existing ones included.",
        (("food", 800), ("gold", 500)),
        age="Imperial Age",
        building="siege_workshop",
        key="s",
        seconds=75,
    ),
    _upgrade(
        "siege_onager",
        "Upgrade onagers to siege onagers at the siege workshop, existing ones included.",
        (("food", 1450), ("gold", 1000)),
        age="Imperial Age",
        building="siege_workshop",
        key="s",
        seconds=150,
        after="onager",
    ),
    _upgrade(
        "heavy_scorpion",
        "Upgrade scorpions to heavy scorpions at the siege workshop, existing ones included.",
        (("food", 800), ("wood", 750)),
        age="Imperial Age",
        building="siege_workshop",
        key="d",
        seconds=50,
    ),
    _upgrade(
        "masonry",
        "Research Masonry at the university: buildings +10% hit points, +1/+1 armor and +3 building armor.",
        (("food", 150), ("wood", 175)),
        age="Castle Age",
        building="university",
        key="q",
        seconds=50,
    ),
    _upgrade(
        "architecture",
        "Research Architecture at the university: buildings +10% hit points, +1/+1 armor and +3 building armor.",
        (("food", 300), ("wood", 200)),
        age="Imperial Age",
        building="university",
        key="q",
        seconds=70,
        after="masonry",
    ),
    _upgrade(
        "treadmill_crane",
        "Research Treadmill Crane at the university: villagers construct buildings 20% faster.",
        (("wood", 200), ("stone", 50)),
        age="Castle Age",
        building="university",
        key="w",
        seconds=20,
    ),
    _upgrade(
        "ballistics",
        "Research Ballistics at the university: archers, skirmishers, cavalry archers, castles and towers aim at where a moving target will be.",
        (("wood", 300), ("gold", 175)),
        age="Castle Age",
        building="university",
        key="r",
        seconds=60,
    ),
    _upgrade(
        "chemistry",
        "Research Chemistry at the university: archers, skirmishers, cavalry archers, castles and towers +1 attack.",
        (("food", 300), ("gold", 200)),
        age="Imperial Age",
        building="university",
        key="t",
        seconds=100,
    ),
    _upgrade(
        "siege_engineers",
        "Research Siege Engineers at the university: mangonels, scorpions and trebuchets +1 range; all siege +20% attack against buildings.",
        (("food", 500), ("wood", 600)),
        age="Imperial Age",
        building="university",
        key="a",
        seconds=45,
    ),
    _upgrade(
        "murder_holes",
        "Research Murder Holes at the university: castles and towers can shoot enemies standing at their base.",
        (("food", 200), ("stone", 100)),
        age="Castle Age",
        building="university",
        key="s",
        seconds=35,
    ),
    _upgrade(
        "heated_shot",
        "Research Heated Shot at the university: towers, castles and docks do more damage to ships, and only to ships.",
        (("food", 350), ("gold", 100)),
        age="Castle Age",
        building="university",
        key="e",
        seconds=30,
    ),
    _upgrade(
        "elite_unique_unit",
        "Upgrade the civilization's unique unit to its elite version at the castle, existing ones included.",
        (),
        age="Imperial Age",
        building="castle",
        key="a",
        # The longest of any civilization; no later upgrade waits on it.
        seconds=75,
    ),
    _upgrade(
        "hoardings",
        "Research Hoardings at the castle: castles +1000 hit points.",
        (("food", 400), ("wood", 400)),
        age="Imperial Age",
        building="castle",
        key="z",
        seconds=75,
    ),
    _upgrade(
        "sappers",
        "Research Sappers at the castle: villagers +15 attack against buildings.",
        (("food", 400), ("wood", 200)),
        age="Imperial Age",
        building="castle",
        key="x",
        seconds=10,
    ),
    _upgrade(
        "conscription",
        "Research Conscription at the castle: barracks, archery ranges, stables and castles train 33% faster.",
        (("food", 150), ("gold", 150)),
        age="Imperial Age",
        building="castle",
        key="c",
        seconds=60,
    ),
    *(
        ActionSpec(
            f"assign_{kind}", f"Send one idle villager to visible {kind}.", "assign", subject=kind
        )
        for kind in _GATHERED
    ),
    *(
        ActionSpec(
            f"reassign_to_{kind}",
            f"Move one working villager to visible {kind} from the resource most over its "
            "share of the villager allocation.",
            "reassign",
            subject=kind,
        )
        for kind in _GATHERED
    ),
    *(
        ActionSpec(
            attack_action(color),
            f"Send every idle soldier, 60 at a time, to attack-move to the {color} player's "
            "largest group on the minimap. They fight what they meet on the way.",
            "attack",
            subject=color,
        )
        for color in ENEMY_COLORS
    ),
    ActionSpec(
        "tactical_handoff", "Ask the deliberate controller to use the existing army.", "handoff"
    ),
)

BY_ID = {spec.id: spec for spec in SPECS}
BUILDINGS = {(spec.menu, spec.key): spec for spec in SPECS if spec.kind == "build"}
RESEARCH = {spec.subject: spec for spec in SPECS if spec.kind == "research"}
UNITS = {spec.subject: spec for spec in SPECS if spec.kind == "train"}
# The castle's unique unit and its elite upgrade: each civilization sets the unit
# and its price, and the base game has neither.
UNIQUE_UNIT = UNITS["unique_unit"]
ELITE_UNIQUE_UNIT = RESEARCH["elite_unique_unit"]
UNIQUE_UNIT_ACTIONS = frozenset({UNIQUE_UNIT.id, ELITE_UNIQUE_UNIT.id})

AGE_ORDER: tuple[Age, ...] = ("Dark Age", "Feudal Age", "Castle Age", "Imperial Age")


def age_reached(age: str, target: Age) -> bool:
    """Whether `age` is `target` or a later one; an age not read has reached none."""
    return age in AGE_ORDER and AGE_ORDER.index(age) >= AGE_ORDER.index(target)


DARK_BUILDINGS = frozenset({"mill", "lumber_camp", "mining_camp", "barracks"})
FEUDAL_BUILDINGS = frozenset({"archery_range", "stable", "blacksmith", "market"})
CASTLE_BUILDINGS = frozenset({"siege_workshop", "monastery", "university", "castle"})


@dataclass(frozen=True, slots=True)
class AgeUp:
    """The research that leaves an age, and the buildings it asks for first."""

    action_id: str
    buildings: frozenset[str]
    buildings_needed: int = 2


AGE_UPS: dict[str, AgeUp] = {
    "Dark Age": AgeUp("advance_to_feudal", DARK_BUILDINGS),
    "Feudal Age": AgeUp("advance_to_castle", FEUDAL_BUILDINGS),
    "Castle Age": AgeUp("advance_to_imperial", CASTLE_BUILDINGS),
}
