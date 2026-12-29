"""One run minute by minute, for a person who wants to know why a check failed."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .play import Ordered, Played, Sample
    from .world import Happening

# What happened to the town; what the agent built, trained or researched shows in its orders.
_SHOWN_EVENTS = frozenset({"lost", "raid", "attack", "beaten", "event"})


def timeline(played: Played) -> list[str]:
    """The state at the start of each minute, and what happened and was ordered in it."""
    lines: list[str] = []
    minutes = int(played.samples[-1].second // 60) + 1
    for minute in range(minutes):
        samples = [each for each in played.samples if each.second // 60 == minute]
        if not samples:
            continue
        lines.append(_state(samples[0]))
        lines.extend(_events([each for each in played.happened if each.second // 60 == minute]))
        lines.extend(_orders([each for each in played.orders if each.second // 60 == minute]))
    return lines


def _state(sample: Sample) -> str:
    bank = " ".join(f"{kind} {amount}" for kind, amount in sample.bank.items())
    return (
        f"{sample.second / 60:5.1f}  {sample.age}, {sample.villagers} villagers"
        f" ({sample.idle} idle), {sample.soldiers} soldiers, room {sample.room}; {bank}"
    )


def _events(happened: Sequence[Happening]) -> list[str]:
    shown = [each for each in happened if each.kind in _SHOWN_EVENTS]
    lines = [
        f"         * {each.kind} {each.subject}" + (f" ({each.soldiers})" if each.soldiers else "")
        for each in shown
    ]
    died = sum(each.kind == "villager_died" for each in happened)
    return [*lines, f"         * {died} villagers died"] if died else lines


def _orders(orders: Sequence[Ordered]) -> list[str]:
    """Each action once, with how often it was ordered and how often it failed."""
    if not orders:
        return []
    asked = Counter(order.action for order in orders)
    failed = Counter(order.action for order in orders if not order.worked)
    texts = [
        action
        + (f" x{count}" if count > 1 else "")
        + (f" ({failed[action]} failed)" if failed[action] else "")
        for action, count in asked.items()
    ]
    return [f"         {', '.join(texts)}"]


__all__ = ["timeline"]
