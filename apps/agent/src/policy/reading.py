"""What the agent reads from the game instead of knowing it in advance.

Each civilization's castle trains its own unique unit, at its own price. The
castle's buttons say which unit and what it costs: their help panel names it,
gives its price and what it is strong and weak against. So once a castle stands,
the agent reads the unit there, and the elite upgrade's price once the Imperial
Age shows its button. While soldiers exist, it also reads whether any of them is
idle: an army sent to attack stops where its targets end, and only a look shows
it. The planner doesn't choose these; they run when due.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from .candidates import ATTACK_SIZE, ActionCandidate, search_due, strong_enough
from .catalog import ELITE_UNIQUE_UNIT, UNIQUE_UNIT, age_reached
from .home_guard import soldiers_to_keep

if TYPE_CHECKING:
    from .state import PolicyState

READ_UNIQUE_UNIT = "read_unique_unit"

READ_UNIQUE_UNIT_CANDIDATE = ActionCandidate(
    id=READ_UNIQUE_UNIT,
    description="Read the castle's unique unit and its price from the game's help panel.",
    cost=MappingProxyType({}),
    actions=(MappingProxyType({"type": READ_UNIQUE_UNIT, "intent": READ_UNIQUE_UNIT}),),
)

READ_ARMY = "read_army"

READ_ARMY_CANDIDATE = ActionCandidate(
    id=READ_ARMY,
    description="Select the idle soldiers and see whether there are any.",
    cost=MappingProxyType({}),
    actions=(MappingProxyType({"type": READ_ARMY, "intent": READ_ARMY}),),
)

# How long a look holds that found too few idle soldiers for an attack: others end their
# fight or their way meanwhile. One that found enough holds until the army is ordered:
# nothing but the agent orders it.
ARMY_READING_SECONDS = 30.0
# In danger it holds much shorter: raiders ride on, and the soldiers sent after them stand
# where they were. On 2026-12-29 the next order to defend came 37 s after the last one.
_READING_IN_DANGER_SECONDS = 8.0


def due_reading(state: PolicyState) -> ActionCandidate | None:
    """The reading that runs before the planner is asked, if one is due."""
    if unique_unit_reading_due(state):
        return READ_UNIQUE_UNIT_CANDIDATE
    if army_reading_due(state):
        return READ_ARMY_CANDIDATE
    return None


def army_reading_due(state: PolicyState) -> bool:
    """Whether idle soldiers would get an order now, and nothing known says whether any
    soldier is idle.

    Without an enemy near the base, or one the army is strong enough for, the answer
    could change nothing: 9% of the decisions on 2026-12-27 were such readings.
    """
    if (
        not state.military
        or not _has_order_for_army(state)
        or READ_ARMY in state.suppressed_actions
    ):
        return False
    army = state.army
    if army is None:
        return True
    holds = _READING_IN_DANGER_SECONDS if state.base_in_danger else ARMY_READING_SECONDS
    outdated = state.captured_at - army.at >= holds
    return outdated and not (army.idle and army.soldiers >= _enough_for_any_order(state))


def _enough_for_any_order(state: PolicyState) -> int:
    """How many idle soldiers no other look has to find more of."""
    return min(state.military or 0, ATTACK_SIZE + soldiers_to_keep(state))


def _has_order_for_army(state: PolicyState) -> bool:
    """Whether idle soldiers would be sent somewhere: to defend, to attack, home from a
    town they won, or out to look for an enemy. An order for all soldiers takes the others
    too, so it needs no look."""
    if state.base_in_danger:
        return state.intruder is not None and not state.full_defence_due
    if state.army_away or (search_due(state) and state.search_places):
        return True
    if state.whole_army_free or not strong_enough(state):
        return False
    return any(
        enemy.area > 0 and enemy.color not in state.fruitless_targets for enemy in state.enemies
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
    "ARMY_READING_SECONDS",
    "READ_ARMY",
    "READ_ARMY_CANDIDATE",
    "READ_UNIQUE_UNIT",
    "READ_UNIQUE_UNIT_CANDIDATE",
    "army_reading_due",
    "due_reading",
    "elite_upgrade_unread",
    "unique_unit_reading_due",
]
