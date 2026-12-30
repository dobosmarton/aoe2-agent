"""What one civilization changes in the base game's action catalog.

The catalog holds the base game. A civilization can lack some of its actions (the
Aztecs have no stable, the Huns build no houses), get some research for free
(the Magyars' Forging line), and pay another price for some (Magyar scout cavalry
costs 15% less food).

Which actions each civilization lacks comes from the aoe2techtree data through
`scripts/build_civilizations.py` at the repository root. Free research and price
changes come from the civilization bonuses and are listed by hand. A civilization
without a listed price change pays the base price, which keeps affordability
checks safe and leaves a cheaper purchase to be proven by delivery.

Its castle's unique unit is listed nowhere: the agent reads it from the game's
help panel once a castle stands. Until then the unique unit's actions are not
offered, since nothing says what they cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from pydantic import TypeAdapter

from .catalog import UNIQUE_UNIT, UNIQUE_UNIT_ACTIONS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .catalog import ActionSpec, Cost

_AVAILABILITY_FILE = Path(__file__).with_name("civilizations.json")

# Catalog actions whose price a civilization bonus changes, by civilization.
_PRICE_CHANGES: Mapping[str, Mapping[str, Cost]] = MappingProxyType(
    {
        # "Scout Cavalry-line costs -15%": 80 food becomes 68.
        "Magyars": MappingProxyType({"train_scout_cavalry": (("food", 68),)}),
    }
)
_NO_PRICE_CHANGES: Mapping[str, Cost] = MappingProxyType({})

# Research a civilization bonus grants for nothing, so it is never bought: its
# button never appears.
_FREE_RESEARCH: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        # "Forging, Iron Casting, Blast Furnace free".
        "Magyars": frozenset(
            {"research_forging", "research_iron_casting", "research_blast_furnace"}
        ),
    }
)


def _no_price_changes() -> Mapping[str, Cost]:
    return _NO_PRICE_CHANGES


@dataclass(frozen=True, slots=True)
class UniqueUnit:
    """The unit only this civilization's castle trains, as the game describes it."""

    name: str
    # "Magyar unique Cavalry. Strong vs. Siege Weapons. Weak vs. Spearman-line ..."
    description: str
    cost: Cost
    # Read in the Imperial Age, when the castle shows the upgrade's button.
    elite_cost: Cost | None = None

    def facts(self) -> str:
        return f"{self.name}: {self.description}".strip()


@dataclass(frozen=True, slots=True)
class Civilization:
    """The catalog actions one civilization lacks or gets free, the prices it pays
    differently, and its unique unit once read from the game."""

    name: str
    unavailable: frozenset[str] = frozenset()
    prices: Mapping[str, Cost] = field(default_factory=_no_price_changes)
    free: frozenset[str] = frozenset()
    unique_unit: UniqueUnit | None = None

    def offers(self, spec: ActionSpec) -> bool:
        """Whether the player can buy the action, at a price the agent knows."""
        if spec.id in self.unavailable or spec.id in self.free:
            return False
        if spec.id in UNIQUE_UNIT_ACTIONS:
            return self._unique_unit_price(spec.id) is not None
        return True

    def cost_of(self, spec: ActionSpec) -> Cost:
        """What the player pays for `spec`, which it `offers`.

        Raises ValueError for a unique-unit action whose price is unread: the
        catalog's empty cost would read as free.
        """
        if spec.id in UNIQUE_UNIT_ACTIONS:
            price = self._unique_unit_price(spec.id)
            if price is None:
                raise ValueError(f"{spec.id} has no price until the castle's panel is read")
            return price
        return self.prices.get(spec.id, spec.cost)

    def total_cost_of(self, spec: ActionSpec) -> int:
        """What `cost_of` asks for, all resources together."""
        return sum(amount for _, amount in self.cost_of(spec))

    def description_of(self, spec: ActionSpec) -> str:
        """The catalog description, naming the unit when the action is the unique unit's."""
        if self.unique_unit is None or spec.id not in UNIQUE_UNIT_ACTIONS:
            return spec.description
        return f"{spec.description} Here it is the {self.unique_unit.facts()}"

    def with_unique_unit(self, unit: UniqueUnit) -> Civilization:
        """This civilization once its unique unit has been read from the game."""
        return replace(self, unique_unit=unit)

    def _unique_unit_price(self, action_id: str) -> Cost | None:
        unit = self.unique_unit
        if unit is None:
            return None
        return unit.cost if action_id == UNIQUE_UNIT.id else unit.elite_cost


# Every action at its base price, for a game whose civilization is not known.
BASE_GAME = Civilization("base game")


def _load_civilizations() -> Mapping[str, Civilization]:
    """Each civilization in the data, with its hand-listed bonuses.

    Raises ValueError when a bonus names a civilization the data doesn't know.
    """
    lacking = TypeAdapter(dict[str, list[str]]).validate_json(_AVAILABILITY_FILE.read_bytes())
    if unknown := (_PRICE_CHANGES.keys() | _FREE_RESEARCH.keys()) - lacking.keys():
        raise ValueError(f"bonuses listed for unknown civilizations: {sorted(unknown)}")
    return MappingProxyType(
        {
            name: Civilization(
                name,
                unavailable=frozenset(actions),
                prices=_PRICE_CHANGES.get(name, _NO_PRICE_CHANGES),
                free=_FREE_RESEARCH.get(name, frozenset()),
            )
            for name, actions in lacking.items()
        }
    )


_BY_NAME = _load_civilizations()
CIVILIZATION_NAMES: frozenset[str] = frozenset(_BY_NAME)


def civilization_named(name: str) -> Civilization:
    """The named civilization. Raises KeyError for one the data does not know."""
    return _BY_NAME[name]


__all__ = [
    "BASE_GAME",
    "CIVILIZATION_NAMES",
    "Civilization",
    "UniqueUnit",
    "civilization_named",
]
