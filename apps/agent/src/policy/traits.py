"""What the catalog's entries are good for, so that no rule names one of them.

The planner reasons about traits: what trains workers, what adds room, what brings in
a resource, what an upgrade improves. A new building or unit takes part in every rule
once it is listed here.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from .catalog import RESEARCH, UNIQUE_UNIT, UNITS, Resource

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .civilization import Civilization

# What trains a worker, and where: the building every game starts with.
TRAIN_WORKER: Final = "queue_villager"
WORKER_HOME: Final = UNITS["villager"].producer
# What adds room for the population.
ADD_ROOM: Final = "build_house"

# The builds that let more workers gather a resource, the most direct first.
INCOME_BUILDS: Mapping[Resource, tuple[str, ...]] = MappingProxyType(
    {
        "food": ("build_farm", "build_mill"),
        "wood": ("build_lumber_camp",),
        "gold": ("build_mining_camp",),
        "stone": ("build_mining_camp",),
    }
)
# The buildings that shoot at attackers and hold ground, the strongest first, and those
# that do nothing else.
DEFENSIVE_BUILDINGS: Final = ("castle", "tower")
ONLY_DEFENSIVE: Final = frozenset({"tower"})
# How many villagers find shelter inside one of each building.
PLACES_INSIDE: Final[Mapping[str, int]] = MappingProxyType(
    {WORKER_HOME: 15, "castle": 20, "tower": 5}
)
# The resources whose sources have room for any number of workers.
ROOM_FOR_ALL: Final[frozenset[Resource]] = frozenset({"wood"})

_INFANTRY = frozenset({"militia", "spearman"})
_CAVALRY = frozenset({"scout_cavalry", "knight"})
_ARCHERS = frozenset({"archer", "skirmisher"})
_RAMS = frozenset({"battering_ram"})
# Units that break buildings and need soldiers around them.
SIEGE_UNITS: Final = _RAMS | {"mangonel", "scorpion", "trebuchet", "petard"}
# What the selection panel calls them and their upgrades, one word of each name.
_SIEGE_NAMES: Final = frozenset({"ram", "mangonel", "onager", "scorpion", "trebuchet", "petard"})
# Siege units that stand packed until they are told what to attack.
NEEDS_TARGET: Final = frozenset({"trebuchet"})
# Units that hit from afar, and so reach a ship.
RANGED_UNITS: Final = _ARCHERS
SOLDIERS: Final = tuple(unit for unit in UNITS if unit != "villager")
SOLDIER_BUILDINGS: Final = frozenset(UNITS[unit].producer for unit in SOLDIERS)

# The units each upgrade makes stronger. One not listed here is bought only when a
# goal asks for it.
_UNITS_IMPROVED: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        **dict.fromkeys(
            ("man_at_arms", "long_swordsman", "two_handed_swordsman", "champion"),
            frozenset({"militia"}),
        ),
        **dict.fromkeys(("pikeman", "halberdier"), frozenset({"spearman"})),
        **dict.fromkeys(("crossbowman", "arbalester", "thumb_ring"), frozenset({"archer"})),
        "elite_skirmisher": frozenset({"skirmisher"}),
        **dict.fromkeys(("light_cavalry", "hussar"), frozenset({"scout_cavalry"})),
        **dict.fromkeys(("cavalier", "paladin"), frozenset({"knight"})),
        **dict.fromkeys(("bloodlines", "husbandry"), _CAVALRY),
        **dict.fromkeys(("forging", "iron_casting", "blast_furnace"), _INFANTRY | _CAVALRY),
        **dict.fromkeys(("scale_mail_armor", "chain_mail_armor", "plate_mail_armor"), _INFANTRY),
        **dict.fromkeys(
            ("scale_barding_armor", "chain_barding_armor", "plate_barding_armor"), _CAVALRY
        ),
        **dict.fromkeys(("fletching", "bodkin_arrow", "bracer", "ballistics"), _ARCHERS),
        **dict.fromkeys(
            ("padded_archer_armor", "leather_archer_armor", "ring_archer_armor"), _ARCHERS
        ),
        **dict.fromkeys(("capped_ram", "siege_ram"), _RAMS),
        **dict.fromkeys(("onager", "siege_onager"), frozenset({"mangonel"})),
        "heavy_scorpion": frozenset({"scorpion"}),
        "elite_unique_unit": frozenset({UNIQUE_UNIT.subject}),
    }
)
# The words of a unique unit's description that tell which class of units it is in.
_UNIQUE_UNIT_CLASSES: Mapping[str, frozenset[str]] = MappingProxyType(
    {"cavalry": _CAVALRY, "infantry": _INFANTRY, "archer": _ARCHERS}
)

_EVERY_RESOURCE: frozenset[Resource] = frozenset({"food", "wood", "gold", "stone"})
# The resources each economic upgrade brings in faster.
_RESOURCES_IMPROVED: Mapping[str, frozenset[Resource]] = MappingProxyType(
    {
        **dict.fromkeys(("wheelbarrow", "hand_cart"), _EVERY_RESOURCE),
        **dict.fromkeys(("horse_collar", "heavy_plow", "crop_rotation"), frozenset({"food"})),
        **dict.fromkeys(("double_bit_axe", "bow_saw", "two_man_saw"), frozenset({"wood"})),
        **dict.fromkeys(("gold_mining", "gold_shaft_mining"), frozenset({"gold"})),
        **dict.fromkeys(("stone_mining", "stone_shaft_mining"), frozenset({"stone"})),
    }
)

ARMY_UPGRADES: Final = tuple(RESEARCH[name].id for name in _UNITS_IMPROVED)
ECONOMY_UPGRADES: Final = tuple(RESEARCH[name].id for name in _RESOURCES_IMPROVED)


def is_siege_name(name: str | None) -> bool:
    """Whether the selection panel's name is that of a siege unit, such as "Capped Ram"."""
    return name is not None and not _SIEGE_NAMES.isdisjoint(re.findall(r"[a-z]+", name.lower()))


def units_improved(upgrade: str, civilization: Civilization) -> frozenset[str]:
    """The units research `upgrade` makes stronger, the civilization's own unit among
    them when it is of their class."""
    units = _UNITS_IMPROVED.get(upgrade, frozenset())
    own = civilization.unique_unit
    if own is None:
        return units
    description = own.description.lower()
    shares_class = any(
        word in description and members <= units for word, members in _UNIQUE_UNIT_CLASSES.items()
    )
    return units | {UNIQUE_UNIT.subject} if shares_class else units


def resources_improved(upgrade: str) -> frozenset[Resource]:
    """The resources research `upgrade` brings in faster."""
    return _RESOURCES_IMPROVED.get(upgrade, frozenset())


__all__ = [
    "ADD_ROOM",
    "ARMY_UPGRADES",
    "DEFENSIVE_BUILDINGS",
    "ECONOMY_UPGRADES",
    "INCOME_BUILDS",
    "NEEDS_TARGET",
    "ONLY_DEFENSIVE",
    "PLACES_INSIDE",
    "RANGED_UNITS",
    "ROOM_FOR_ALL",
    "SIEGE_UNITS",
    "SOLDIERS",
    "SOLDIER_BUILDINGS",
    "TRAIN_WORKER",
    "WORKER_HOME",
    "is_siege_name",
    "resources_improved",
    "units_improved",
]
