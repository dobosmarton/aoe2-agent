"""The building that lets the base defend itself: the strongest of those that shoot.

Both the needs and the shares of the villagers ask for it: a price nobody gathers for is
never saved. On 2026-12-29 one villager on stone took 4 minutes for what a castle lacked.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .catalog import BY_ID, ActionSpec, age_reached
from .traits import DEFENSIVE_BUILDINGS

if TYPE_CHECKING:
    from .state import PolicyState


_STRONG_POINT = DEFENSIVE_BUILDINGS[0]


def has_strong_point(state: PolicyState) -> bool:
    """Whether it stands. A weaker one doesn't stand in for it: on 2026-12-30 nobody
    gathered for a castle beside 2 towers, and it was paid in the middle of the last raid."""
    return state.count_of(_STRONG_POINT) > 0


def defends_itself(state: PolicyState) -> bool:
    """Whether the base survives a large raid: beside its strong point, or with enough soldiers.

    On 2026-12-31 the last age was paid with neither, and a raid took the base 2.4 minutes later.
    """
    return has_strong_point(state) or state.base_holds


def missing_strong_point(state: PolicyState) -> ActionSpec | None:
    """What to build for it, once the age allows it and while it doesn't stand.

    It doesn't wait for an alarm: gathering for it and building it take minutes, and on
    2026-12-29 two bases were lost to a raid within one.
    """
    if has_strong_point(state):
        return None
    build = BY_ID[f"build_{_STRONG_POINT}"]
    return build if age_reached(state.age, build.age) else None


__all__ = ["defends_itself", "has_strong_point", "missing_strong_point"]
