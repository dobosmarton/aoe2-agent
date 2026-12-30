"""How many soldiers stay at home when the army leaves for an attack.

Each enemy that is still in the game can attack meanwhile. On 2026-12-30 the whole army left
for the furthest of four, and the nearest one came. The last enemy gets all the soldiers.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

from ..players import ENEMY_COLORS
from .catalog import UNITS, age_reached
from .state import LARGE_RAID_GUARD
from .strong_point import has_strong_point
from .traits import SIEGE_UNITS, SOLDIERS

if TYPE_CHECKING:
    from .catalog import ActionSpec
    from .state import PolicyState

_MOST_OTHERS = len(ENEMY_COLORS) - 1
# With every other enemy in the game, enough soldiers stay for a large raid.
GUARD_PER_ENEMY: Final = math.ceil(LARGE_RAID_GUARD / _MOST_OTHERS)
# A bank that pays for this many soldiers at once answers a raid beside a strong point.
SOLDIERS_AT_ONCE: Final = 10


def home_guard(state: PolicyState) -> int:
    """The soldiers that stay: some for each enemy but the one that is attacked, and none
    where a strong point and the bank can answer a raid."""
    if has_strong_point(state) and _trains_at_once(state):
        return 0
    return GUARD_PER_ENEMY * _others_in_the_game(state)


def soldiers_to_keep(state: PolicyState) -> int:
    """The soldiers an attack leaves at home: the guard, or enough for what moves near the
    base now, if that is more."""
    against_near = 0 if state.posture == "peace" else math.ceil(state.guard_needed)
    return max(against_near, home_guard(state))


def _others_in_the_game(state: PolicyState) -> int:
    """How many enemies can attack while the army is at another one's town. Until one is
    out, there can be some that nobody has seen."""
    others = len(state.enemies_in_the_game) - 1
    return max(others, 0 if state.players_out else 1)


def _trains_at_once(state: PolicyState) -> bool:
    """Whether the bank and the houses have enough for a group of soldiers now."""
    if state.room_left < SOLDIERS_AT_ONCE:
        return False
    return any(_bank_pays(UNITS[unit], state) for unit in SOLDIERS if unit not in SIEGE_UNITS)


def _bank_pays(unit: ActionSpec, state: PolicyState) -> bool:
    return (
        state.civilization.offers(unit)
        and age_reached(state.age, unit.age)
        and state.count_of(unit.producer) > 0
        and all(
            state.uncommitted(kind) >= price * SOLDIERS_AT_ONCE
            for kind, price in state.civilization.cost_of(unit)
        )
    )


__all__ = ["GUARD_PER_ENEMY", "SOLDIERS_AT_ONCE", "home_guard", "soldiers_to_keep"]
