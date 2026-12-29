"""How fast the agent was in a game: its orders, its pictures and its Town Center."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

from .policy.catalog import BY_ID
from .policy.traits import TRAIN_WORKER

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .decision_log import DecisionRecord
    from .policy.catalog import ActionSpec
    from .policy.state import PolicyState

# An order is slow when this share of them took less time.
_SLOW_FROM_SHARE = 0.9
# Between two decisions further apart than this, nobody knows what the Town Center did.
_MAX_GAP_SECONDS = 12.0
# Later the agent has enough villagers, and an unused Town Center is no fault.
OPENING_MINUTES = 20


class OrderRun(NamedTuple):
    """One order, from the decision to its end, and the age of the picture it was made on."""

    began: float  # Minutes since the log began.
    ended: float
    picture_age_ms: float

    @property
    def seconds(self) -> float:
        return (self.ended - self.began) * 60


class _Span(NamedTuple):
    """The time from one decision to the next, and the state that held in it."""

    seconds: float
    state: PolicyState


@dataclass(frozen=True, slots=True)
class Pace:
    """What the orders of a game took."""

    mean_seconds: float
    slow_seconds: float  # One order in ten took longer.
    per_minute: float
    # The share of the game in which an order ran.
    busy: float
    picture_age_ms: float


def pace_of(orders: Sequence[OrderRun], minutes: float) -> Pace | None:
    """The pace of a game of `minutes`, or None when it had no order."""
    if not orders or minutes <= 0:
        return None
    seconds = sorted(order.seconds for order in orders)
    return Pace(
        mean_seconds=statistics.fmean(seconds),
        slow_seconds=seconds[int(len(seconds) * _SLOW_FROM_SHARE)],
        per_minute=len(orders) / minutes,
        busy=sum(seconds) / (minutes * 60),
        picture_age_ms=statistics.median(order.picture_age_ms for order in orders),
    )


def unused_town_center(records: Sequence[DecisionRecord]) -> float | None:
    """The share of the opening in which no villager was in training although one was
    possible, or None without decisions to tell it from."""
    spans = _opening_spans(records)
    total = sum(span.seconds for span in spans)
    if total == 0:
        return None
    return sum(span.seconds for span in spans if _could_train(span.state)) / total


def _opening_spans(records: Sequence[DecisionRecord]) -> list[_Span]:
    return [
        _Span(min(after.now - before.now, _MAX_GAP_SECONDS), before.state)
        for before, after in pairwise(records)
        if before.now - records[0].now < OPENING_MINUTES * 60
    ]


def _could_train(state: PolicyState) -> bool:
    is_free = state.pending_villagers == 0 and not state.age_up_paid
    return is_free and state.room_left > 0 and _can_pay(BY_ID[TRAIN_WORKER], state)


def _can_pay(spec: ActionSpec, state: PolicyState) -> bool:
    prices = state.civilization.cost_of(spec)
    return all(state.uncommitted(kind) >= price for kind, price in prices)


__all__ = ["OPENING_MINUTES", "OrderRun", "Pace", "pace_of", "unused_town_center"]
