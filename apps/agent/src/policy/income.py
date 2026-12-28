"""The ways to a resource, and how long the villagers need to gather a price."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ..entity_utils import RESOURCE_KINDS, ResourceKind
from ..players import MINE_KINDS
from .allocation import gatherable_kinds, seeded
from .candidates import blocked_by, lasting_mine_known
from .catalog import BY_ID, SCOUT_DARK_AREA, SPECS, TRADE_GOLD_PRICE, TRADE_LOT, Resource
from .traits import INCOME_BUILDS

if TYPE_CHECKING:
    from .state import PolicyState

# What one villager gathers in a second, roughly the same for every resource.
_GATHER_RATE = 0.33
# What stays in the bank of a resource that is sold for another.
_KEPT_WHEN_SOLD = 300
# More than this of a resource, with nothing saved for it, is a stock nobody uses. Each
# trade lowers the price of the next, so less of it is kept for when the mines end.
_UNUSED_STOCK = 1000


def income_ways(kind: Resource, state: PolicyState) -> tuple[str, ...]:
    """How to bring in `kind`: workers to a known source, a new source, a search for one
    when the known ones end, and trade only while nobody can be sent to gather it.

    The market pays less with every trade, so gathering always comes first.
    """
    gathering = _gathering_ways(kind, state)
    if not _source_ends(kind, state):
        return gathering
    if any(_open(way, state) for way in gathering):
        return (*gathering, SCOUT_DARK_AREA)
    return (*gathering, SCOUT_DARK_AREA, *_trades_for(kind, state))


def quick_income_ways(kind: Resource, state: PolicyState) -> tuple[str, ...]:
    """How to bring in the little of `kind` an important purchase waits for: trade first."""
    return (*_trades_for(kind, state), *_gathering_ways(kind, state))


def _gathering_ways(kind: Resource, state: PolicyState) -> tuple[str, ...]:
    return (f"assign_{kind}", f"reassign_to_{kind}", *new_sources(kind, state))


def new_sources(kind: Resource, state: PolicyState) -> tuple[str, ...]:
    """The builds that open a place to gather `kind`, where one is missing.

    A build that takes villagers off other work waits for an idle one, or for a stall.
    """
    counted = all(BY_ID[build].counted for build in INCOME_BUILDS[kind])
    workers_wait = bool(state.idle_present) or state.food_stalled
    return INCOME_BUILDS[kind] if counted or workers_wait else ()


def _source_ends(kind: Resource, state: PolicyState) -> bool:
    """Whether the known sources of `kind` end soon, or the ways to them keep failing.
    Only mines end: the minimap can show one that nobody reaches."""
    if kind not in MINE_KINDS:
        return False
    failing = state.resting_actions.intersection(_gathering_ways(kind, state))
    return bool(failing) or not lasting_mine_known(kind, state)


def _open(way: str, state: PolicyState) -> bool:
    """Whether `way` is possible now and doesn't keep failing."""
    return way not in state.resting_actions and blocked_by(BY_ID[way], state) is None


def _trades_for(kind: Resource, state: PolicyState) -> tuple[str, ...]:
    """The market trades that bring `kind`, paid with what the bank has most of. Everything
    but gold is bought with gold, so without enough of it, that is what they bring first."""
    if kind != "gold" and state.spare("gold") >= TRADE_GOLD_PRICE + _KEPT_WHEN_SOLD:
        return (f"buy_{kind}",)
    sold: list[Resource] = [
        other
        for other in RESOURCE_KINDS
        if other not in (kind, "gold") and state.spare(other) >= TRADE_LOT + _KEPT_WHEN_SOLD
    ]
    return tuple(f"sell_{other}" for other in sorted(sold, key=state.spare, reverse=True))


def surplus_trades(state: PolicyState) -> tuple[str, ...]:
    """Trades of a stock nobody uses for the resource the bank has least of."""
    scarce = min(RESOURCE_KINDS, key=state.spare)
    if state.spare(scarce) >= _KEPT_WHEN_SOLD:
        return ()
    paid_with: dict[str, Resource] = {
        trade: BY_ID[trade].cost[0][0] for trade in _trades_for(scarce, state)
    }
    return tuple(trade for trade, kind in paid_with.items() if state.spare(kind) >= _UNUSED_STOCK)


def drop_offs(state: PolicyState) -> tuple[str, ...]:
    """The drop-off buildings of every resource the allocation sends villagers to."""
    allocation = state.allocation or seeded(state.age)
    builds = dict.fromkeys(
        build
        for kind in gatherable_kinds(state.age)
        if allocation.share(kind) > 0
        for build in INCOME_BUILDS[kind]
        if BY_ID[build].counted
    )
    return tuple(builds)


def _ending(state: PolicyState) -> list[ResourceKind]:
    """The resources villagers should gather whose known sources end."""
    allocation = state.allocation or seeded(state.age)
    return [
        kind
        for kind in gatherable_kinds(state.age)
        if allocation.share(kind) > 0 and _source_ends(kind, state)
    ]


def searches(state: PolicyState) -> tuple[str, ...]:
    """The search for a new source, once villagers should gather a resource whose known
    sources end: it starts before the resource is short."""
    return (SCOUT_DARK_AREA,) if _ending(state) else ()


def trading_places(state: PolicyState) -> tuple[str, ...]:
    """The builds that let the agent trade for a resource whose known sources end, so that
    the trade can start when they do."""
    ending = _ending(state)
    return tuple(
        dict.fromkeys(
            f"build_{spec.producer}"
            for spec in SPECS
            if spec.kind == "trade" and spec.subject in ending
        )
    )


def seconds_to_afford(kind: Resource, price: int, state: PolicyState) -> float:
    """How long the villagers on `kind` need to gather what is missing of `price`."""
    missing = price - state.uncommitted(kind)
    if missing <= 0:
        return 0.0
    workers = state.villager_jobs.get(kind, 0)
    return missing / (workers * _GATHER_RATE) if workers else math.inf


__all__ = [
    "drop_offs",
    "income_ways",
    "new_sources",
    "quick_income_ways",
    "searches",
    "seconds_to_afford",
    "surplus_trades",
    "trading_places",
]
