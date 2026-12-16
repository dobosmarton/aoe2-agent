"""What the agent reads from the game instead of knowing it in advance.

Each civilization's castle trains its own unique unit, at its own price. The
castle's buttons say which unit and what it costs: their help panel names it,
gives its price and what it is strong and weak against. So once a castle stands,
the agent reads the unit there, and the elite upgrade's price once the Imperial
Age shows its button. The planner doesn't choose this; it runs when due.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from .candidates import ActionCandidate
from .catalog import ELITE_UNIQUE_UNIT, UNIQUE_UNIT, age_reached

if TYPE_CHECKING:
    from .state import PolicyState

READ_UNIQUE_UNIT = "read_unique_unit"

READ_UNIQUE_UNIT_CANDIDATE = ActionCandidate(
    id=READ_UNIQUE_UNIT,
    description="Read the castle's unique unit and its price from the game's help panel.",
    cost=MappingProxyType({}),
    actions=(MappingProxyType({"type": READ_UNIQUE_UNIT, "intent": READ_UNIQUE_UNIT}),),
)


def unique_unit_reading_due(state: PolicyState) -> bool:
    """Whether a castle stands and its unique unit, or its elite upgrade, is unread."""
    if (
        not UNIQUE_UNIT.requires <= state.buildings_seen
        or READ_UNIQUE_UNIT in state.suppressed_actions
    ):
        return False
    return state.civilization.unique_unit is None or elite_upgrade_unread(state)


def elite_upgrade_unread(state: PolicyState) -> bool:
    """Whether the castle shows the elite upgrade's button and its price is unread.

    The button appears in the upgrade's age and goes once it is bought.
    """
    unit = state.civilization.unique_unit
    return (
        (unit is None or unit.elite_cost is None)
        and state.age_known
        and age_reached(state.age, ELITE_UNIQUE_UNIT.age)
        and ELITE_UNIQUE_UNIT.subject not in state.researched | state.research_purchases
    )


__all__ = [
    "READ_UNIQUE_UNIT",
    "READ_UNIQUE_UNIT_CANDIDATE",
    "elite_upgrade_unread",
    "unique_unit_reading_due",
]
