"""The ways to a resource, and how long the villagers need to gather a price."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ..entity_utils import RESOURCE_KINDS, ResourceKind
from ..players import MINE_KINDS
from .allocation import GATHER_RATE, gatherable_kinds, move_source, seeded
from .candidates import blocked_by, lasting_mine_known, source_known, workers_without_camp
from .catalog import BY_ID, SCOUT_DARK_AREA, SPECS, TRADE_GOLD_PRICE, TRADE_LOT, Resource
from .traits import INCOME_BUILDS

if TYPE_CHECKING:
    from .state import PolicyState

# What stays in the bank of a resource that is sold for another.
_KEPT_WHEN_SOLD = 300
# More than this of a resource, with nothing saved for it, is a stock nobody uses. Each
# trade lowers the price of the next, so less of it is kept for when the mines end.
_UNUSED_STOCK = 1000
# The part of its income a villager loses without a camp beside it, and how soon a camp has
# to bring its price back to go before other purchases.
_LOST_BY_WALKING = 0.5
_PAYS_BACK_SECONDS = 90.0
# With less than this part of its villagers, a resource has almost no income.
_HARDLY_ANYBODY = 0.25


def income_ways(kind: Resource, state: PolicyState) -> tuple[str, ...]:
    """How to bring in `kind`: workers to a known source, a new source, a search for one
    when the known ones end, and trade only while nobody can be sent to gather it.

    The market pays less with every trade, so gathering always comes first.
    """
    gathering = _gathering_ways(kind, state)
    if not _source_ends(kind, state):
        return gathering
    if _gatherable_now(kind, state):
        return (*gathering, SCOUT_DARK_AREA)
    return (*gathering, SCOUT_DARK_AREA, *_trades_for(kind, state))


def quick_income_ways(kind: Resource, state: PolicyState) -> tuple[str, ...]:
    """How to bring in the little of `kind` an important purchase waits for: trade first."""
    return (*_trades_for(kind, state), *_gathering_ways(kind, state))


def unused_gold_buys(kind: Resource, amount: int, state: PolicyState) -> bool:
    """Whether gold that nothing else needs buys `amount` of `kind` at the market. Gold
    itself is never bought this way: a new mine goes before a sale."""
    lots = math.ceil(amount / TRADE_LOT)
    return kind != "gold" and state.spare("gold") >= lots * TRADE_GOLD_PRICE + _KEPT_WHEN_SOLD


def _gathering_ways(kind: Resource, state: PolicyState) -> tuple[str, ...]:
    return (*_sending_ways(kind), *new_sources(kind, state))


def _sending_ways(kind: Resource) -> tuple[str, ...]:
    """The orders that send a villager to a known source of `kind`."""
    return (f"assign_{kind}", f"reassign_to_{kind}")


def new_sources(kind: Resource, state: PolicyState) -> tuple[str, ...]:
    """The builds that open a place to gather `kind`, where one is missing.

    A build whose builder stays to work there waits for an idle villager, for a stall, or
    until `kind` has no source and fewer villagers than its share. Without the last one,
    all those that ate up the sheep and the berries went to the trees, and food income ended.
    """
    counted = all(BY_ID[build].counted for build in INCOME_BUILDS[kind])
    source_gone = not source_known(kind, state) and _move_due(kind, state)
    workers_wait = bool(state.idle_present) or state.food_stalled or source_gone
    return INCOME_BUILDS[kind] if counted or workers_wait else ()


def _move_due(kind: ResourceKind, state: PolicyState) -> bool:
    """Whether a villager on another resource should gather `kind`."""
    if state.allocation is None:
        return False
    return move_source(state.allocation, state.villager_jobs, kind, RESOURCE_KINDS) is not None


def _source_ends(kind: Resource, state: PolicyState) -> bool:
    """Whether the known sources of `kind` end soon, or the ways to them keep failing.
    Only mines end: the minimap can show one that nobody reaches."""
    if kind not in MINE_KINDS:
        return False
    failing = state.resting_actions.intersection(_gathering_ways(kind, state))
    return bool(failing) or not lasting_mine_known(kind, state)


def _gatherable_now(kind: Resource, state: PolicyState) -> bool:
    """Whether somebody can be sent to gather `kind`, or a new place for it can be built.

    Every order to send one goes to the same sources: if one of them keeps failing, the
    others only look possible.
    """
    sending = _sending_ways(kind)
    unreachable = not state.resting_actions.isdisjoint(sending)
    ways = new_sources(kind, state) if unreachable else _gathering_ways(kind, state)
    return any(_open(way, state) for way in ways)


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
    return _unused_stock_for(scarce, state) if state.spare(scarce) < _KEPT_WHEN_SOLD else ()


def relief_ways(state: PolicyState) -> tuple[str, ...]:
    """The ways to a resource that is almost gone and that hardly anybody gathers: villagers
    if they can be sent, else a search for a new source and a trade of a stock nobody uses.

    A goal that has a way without it never asks for it. On 2026-12-28 soldiers that cost
    food alone hid that the gold was gone, beside 9,000 wood.
    """
    kind = min(_running_dry(state), key=state.spare, default=None)
    if kind is None:
        return ()
    if _gatherable_now(kind, state):
        return _gathering_ways(kind, state)
    return (*_searches_for(kind), *_unused_stock_for(kind, state), *_places_to_make(kind))


def _places_to_make(kind: Resource) -> tuple[str, ...]:
    """The builds that make a new source of `kind`, however often they failed: ground for
    a farm is somewhere, while a mine ends for good."""
    return () if kind in MINE_KINDS else INCOME_BUILDS[kind]


def _searches_for(kind: Resource) -> tuple[str, ...]:
    """The search for a new source of `kind`: only a mine can lie where nobody was yet."""
    return (SCOUT_DARK_AREA,) if kind in MINE_KINDS else ()


def _running_dry(state: PolicyState) -> list[ResourceKind]:
    allocation = state.allocation or seeded(state.age)
    staffed = sum(state.villager_jobs.get(kind, 0) for kind in RESOURCE_KINDS)

    def hardly_gathered(kind: ResourceKind) -> bool:
        wanted = allocation.share(kind) * staffed
        return state.villager_jobs.get(kind, 0) < wanted * _HARDLY_ANYBODY

    return [
        kind
        for kind in gatherable_kinds(state.age)
        if state.spare(kind) < _KEPT_WHEN_SOLD and hardly_gathered(kind)
    ]


def _unused_stock_for(kind: Resource, state: PolicyState) -> tuple[str, ...]:
    """The trades that bring `kind`, paid with a stock nobody uses."""
    paid_with: dict[str, Resource] = {
        trade: BY_ID[trade].cost[0][0] for trade in _trades_for(kind, state)
    }
    return tuple(trade for trade, paid in paid_with.items() if state.spare(paid) >= _UNUSED_STOCK)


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


def drop_offs_that_pay_back(state: PolicyState) -> tuple[str, ...]:
    """The drop-off buildings that so many villagers lack that what their walks cost soon
    exceeds the price.

    On 2026-12-29 up to 25 villagers shared one lumber camp for 6 minutes: farms and houses
    took the wood of the second one, and the next age came 4 minutes late.
    """
    allocation = state.allocation or seeded(state.age)
    builds = dict.fromkeys(
        build
        for kind in gatherable_kinds(state.age)
        if allocation.share(kind) > 0
        for build in INCOME_BUILDS[kind]
        if _pays_back_soon(build, kind, state)
    )
    return tuple(builds)


def _pays_back_soon(build: str, kind: ResourceKind, state: PolicyState) -> bool:
    lost = workers_without_camp(kind, state) * GATHER_RATE * _LOST_BY_WALKING
    return lost * _PAYS_BACK_SECONDS >= state.civilization.total_cost_of(BY_ID[build])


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
    return missing / (workers * GATHER_RATE) if workers else math.inf


__all__ = [
    "drop_offs",
    "drop_offs_that_pay_back",
    "income_ways",
    "new_sources",
    "quick_income_ways",
    "relief_ways",
    "searches",
    "seconds_to_afford",
    "surplus_trades",
    "trading_places",
    "unused_gold_buys",
]
