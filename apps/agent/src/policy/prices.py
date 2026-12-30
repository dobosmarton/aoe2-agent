"""How soon the villagers gather the price of a purchase."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from .catalog import ActionSpec, Resource
    from .state import PolicyState

# What one villager gathers in a second, roughly the same for every resource.
GATHER_RATE: Final = 0.33
# A purchase the income pays for within this long is saved for.
PATIENCE_SECONDS: Final = 90.0


def seconds_to_afford(kind: Resource, price: int, state: PolicyState) -> float:
    """How long the villagers on `kind` need to gather what is missing of `price`."""
    missing = price - state.uncommitted(kind)
    if missing <= 0:
        return 0.0
    workers = state.villager_jobs.get(kind, 0)
    return missing / (workers * GATHER_RATE) if workers else math.inf


def is_soon_affordable(purchase: ActionSpec, state: PolicyState) -> bool:
    """Whether the bank pays for `purchase` now, or the income will within moments."""
    return all(
        seconds_to_afford(kind, price, state) <= PATIENCE_SECONDS
        for kind, price in state.civilization.cost_of(purchase)
    )


__all__ = ["GATHER_RATE", "PATIENCE_SECONDS", "is_soon_affordable", "seconds_to_afford"]
