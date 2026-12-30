"""The building that lets the base defend itself, while there is none.

Both the needs and the shares of the villagers ask for it: a price nobody gathers for is
never saved. On 2026-12-29 one villager on stone took 4 minutes for what a castle lacked.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .catalog import BY_ID, ActionSpec, age_reached
from .traits import DEFENSIVE_BUILDINGS

if TYPE_CHECKING:
    from .state import PolicyState


def missing_strong_point(state: PolicyState) -> ActionSpec | None:
    """The strongest building that shoots, once the age allows it and while none shoots.

    It doesn't wait for an alarm: gathering for it and building it take minutes, and on
    2026-12-29 two bases were lost to a raid within one.
    """
    if any(state.count_of(building) for building in DEFENSIVE_BUILDINGS):
        return None
    strongest = BY_ID[f"build_{DEFENSIVE_BUILDINGS[0]}"]
    return strongest if age_reached(state.age, strongest.age) else None


__all__ = ["missing_strong_point"]
