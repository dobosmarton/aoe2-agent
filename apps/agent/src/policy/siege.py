"""When to give a siege unit that needs a target of its own its order.

Such a unit marches with the army and then stands packed. The order is due once the army
can have arrived, and a few tries are made for each attack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .traits import NEEDS_TARGET

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..players import AttackOrder

# How long after an attack order the slow units can be there, and the army still is.
_ARRIVED_SECONDS = 75.0
_GONE_SECONDS = 360.0
_SECONDS_BETWEEN_TRIES = 45.0


@dataclass(slots=True)
class SiegeWatch:
    # Whether a unit ever took such an order.
    worked: bool = False
    _tried_at: float = -math.inf

    def note_try(self, at: float) -> None:
        self._tried_at = at

    def order_due(self, bought: Mapping[str, int], attack: AttackOrder | None, now: float) -> bool:
        """Whether to look for such a unit where the army was last sent."""
        if attack is None or not any(bought.get(unit, 0) for unit in NEEDS_TARGET):
            return False
        there = _ARRIVED_SECONDS <= now - attack.at <= _GONE_SECONDS
        return there and now - self._tried_at >= _SECONDS_BETWEEN_TRIES


__all__ = ["SiegeWatch"]
