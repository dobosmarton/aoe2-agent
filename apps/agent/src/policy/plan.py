"""From a need to an action: the ways to it, and what the ways lack.

A way that isn't possible says why (`blocked_by`), and that reason is the next need: the
building, the age, the room or the income it lacks. So one rule covers a building that
never stood and one that was lost.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias

from ..entity_utils import resource_kind
from .candidates import Block, BlockKind, blocked_by
from .catalog import AGE_UPS, BY_ID, RESEARCH, TRADE_LOT, UNITS, ActionSpec, Resource
from .forces import soldiers
from .income import income_ways, quick_income_ways, seconds_to_afford, unused_gold_buys
from .traits import ADD_ROOM, INCOME_BUILDS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .aims import Aims
    from .state import PolicyState

# What each better way costs a way in its need's order.
WAY_STEP = 0.1
# How far a need is followed to what it lacks, and to what that lacks in turn.
_MAX_DEPTH = 4
# A purchase the income pays for within this long is saved for; the next age, the
# largest purchase that everything else waits for, may take longer.
_PATIENCE_SECONDS = 90.0
_AGE_PATIENCE_SECONDS = 240.0
# The last part of a large price is bought at the market when the purchase waits for it:
# at most one lot, and no more than this share of the price.
_SMALL_SHORTFALL_SHARE = 0.25
# A larger part of a large price, up to this share of it, is bought with gold that lies
# unused: on 2026-12-29 the castle waited for stone beside 1,000 gold.
_LARGE_PRICE = 3 * TRADE_LOT
_BOUGHT_SHARE = 0.5
# Blocks that end by themselves within moments: they don't make a need hopeless.
_PASSING_BLOCKS: frozenset[BlockKind] = frozenset(
    {"pending", "held", "unread", "worker", "not_due", "enough"}
)
_REASONS_TOLD = 2


class Rank(IntEnum):
    """The class of a need. A lower one always goes first."""

    SURVIVE = 0
    UNBLOCK = 1
    GOALS = 2
    GROW = 3
    SPEND = 4


@dataclass(frozen=True, slots=True)
class Need:
    """A fact that must become true, and the actions that lead to it, the best first."""

    name: str
    rank: Rank
    ways: tuple[str, ...]
    # How much it matters among the needs of its class, from 0 to 1.
    weight: float
    # Whether to go after what its ways lack. A need for what is possible now doesn't.
    chained: bool = True
    patience: float = _PATIENCE_SECONDS


@dataclass(frozen=True, slots=True)
class Option:
    """One action possible now, and the need it serves."""

    action: str
    need: str
    rank: Rank
    weight: float
    # How many better ways the need has.
    place: int
    # The needs between the action and the one it serves, for the log.
    path: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Saving:
    """A purchase the income will soon pay for, and its price."""

    action: str
    need: str
    rank: Rank
    weight: float
    cost: Mapping[Resource, int]
    path: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Plan:
    """What serves the needs now, what is worth saving for, and what has no way."""

    options: tuple[Option, ...] = ()
    savings: tuple[Saving, ...] = ()
    # Goals and more urgent needs nothing can be done for, each with the reason.
    stuck: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Resolved:
    options: tuple[Option, ...] = ()
    savings: tuple[Saving, ...] = ()
    reason: str = ""

    @property
    def leads_somewhere(self) -> bool:
        return bool(self.options or self.savings)


_NextStep: TypeAlias = Need | Saving | None


def resolve(need: Need, state: PolicyState, aims: Aims, path: tuple[str, ...]) -> Resolved:
    """The possible ways to `need`; if there is none, what brings one closer."""
    if need.name in path or len(path) >= _MAX_DEPTH:
        return Resolved()
    ways = [BY_ID[way] for way in _rested_last(need.ways, state)]
    blocks = [blocked_by(way, state) for way in ways]
    here = (*path, need.name)
    possible = tuple(
        Option(way.id, here[0], need.rank, need.weight, place, here)
        for place, (way, block) in enumerate(zip(ways, blocks, strict=True))
        if block is None
    )
    if possible or not need.chained:
        return Resolved(options=possible)
    lacking: list[str] = []
    for way, block in zip(ways, blocks, strict=True):
        if block is None:
            continue
        if block.kind not in _PASSING_BLOCKS:
            lacking.append(f"{way.id} lacks {' '.join((block.kind, block.subject)).strip()}")
        closer = _follow(_next_step(way, block, need, state, aims), state, aims, here)
        if closer.leads_somewhere:
            kept = _price_kept(way, block, need, state)
            savings = () if kept is None else (replace(kept, need=here[0], path=here),)
            return replace(closer, savings=(*closer.savings, *savings))
    return Resolved(reason="; ".join(lacking[:_REASONS_TOLD]))


def _follow(step: _NextStep, state: PolicyState, aims: Aims, path: tuple[str, ...]) -> Resolved:
    if step is None:
        return Resolved()
    if isinstance(step, Saving):
        return Resolved(savings=(replace(step, need=path[0], path=path),))
    return resolve(step, state, aims, path)


def _rested_last(ways: tuple[str, ...], state: PolicyState) -> list[str]:
    """`ways` with those that failed several times in a row after all the others."""
    return sorted(ways, key=state.resting_actions.__contains__)


def _next_step(
    way: ActionSpec, block: Block, need: Need, state: PolicyState, aims: Aims
) -> _NextStep:
    """What `way` lacks, as the next need, or as a purchase to save for."""
    match block.kind:
        case "building":
            return _building_step(block.subject, need, state)
        case "age":
            return age_need(need.rank, need.weight, state)
        case "age_buildings":
            return replace(
                need, name="buildings for the next age", ways=_age_buildings(state, aims)
            )
        case "research":
            return replace(need, name=block.subject, ways=(RESEARCH[block.subject].id,))
        case "room":
            return replace(need, name="room", ways=(ADD_ROOM,))
        case "source":
            kind = resource_kind(block.subject)
            if kind is None:
                return None
            return replace(need, name=f"a place to gather {kind}", ways=INCOME_BUILDS[kind])
        case "strength":
            return replace(need, name="soldiers", ways=soldiers(state, aims))
        case "stock":
            return _stock_step(way, need, state)
        case "held":
            return _kept_for_next_try(way, need, state)
        case _:
            return None


def _kept_for_next_try(way: ActionSpec, need: Need, state: PolicyState) -> Saving | None:
    """The price of an urgent `way` that failed and waits for its next try.

    The wait is short for these, but it was enough: in the first seconds of a simulated
    game a mining camp and a mill took the wood of a house that found no ground at first,
    and the town had no room for 17 minutes.
    """
    if need.rank > Rank.UNBLOCK:
        return None
    cost: dict[Resource, int] = dict(state.civilization.cost_of(way))
    return _saving(way, need, cost) if cost else None


def _building_step(building: str, need: Need, state: PolicyState) -> Need | None:
    """The building a way is bought at. One that a goal needs and that was lost comes
    before other goals, but not while the enemies that took it are still there."""
    lost = building in state.lost_buildings
    if lost and state.base_in_danger and need.rank is not Rank.SURVIVE:
        return None
    rank = Rank.UNBLOCK if lost and need.rank is Rank.GOALS else need.rank
    return replace(need, name=building, rank=rank, ways=(f"build_{building}",))


def age_need(rank: Rank, weight: float, state: PolicyState) -> Need | None:
    age_up = AGE_UPS.get(state.age)
    if age_up is None:
        return None
    return Need("the next age", rank, (age_up.action_id,), weight, patience=_AGE_PATIENCE_SECONDS)


def _age_buildings(state: PolicyState, aims: Aims) -> tuple[str, ...]:
    """The buildings the next age still asks for: those a goal needs, then the cheapest."""
    missing = AGE_UPS[state.age].buildings - state.buildings_seen
    producers = {UNITS[unit].producer for unit in aims.units} | aims.buildings

    def order(building: str) -> tuple[bool, int, str]:
        price = state.civilization.total_cost_of(BY_ID[f"build_{building}"])
        return (building not in producers, price, building)

    return tuple(f"build_{building}" for building in sorted(missing, key=order))


def _stock_step(way: ActionSpec, need: Need, state: PolicyState) -> _NextStep:
    """Save for `way` if the income pays for it soon; else that income is the need."""
    cost: dict[Resource, int] = dict(state.civilization.cost_of(way))
    waits: dict[Resource, float] = {
        kind: seconds_to_afford(kind, price, state) for kind, price in cost.items()
    }
    slowest = max(waits, key=waits.__getitem__)
    if waits[slowest] <= need.patience:
        return _saving(way, need, cost)
    no_income = state.villager_jobs.get(slowest) == 0
    rank = Rank.UNBLOCK if no_income and need.rank is Rank.GOALS else need.rank
    buys = _market_completes(slowest, cost[slowest], state)
    ways = quick_income_ways(slowest, state) if buys else income_ways(slowest, state)
    return replace(need, name=f"{slowest} income", rank=rank, ways=ways)


def _saving(way: ActionSpec, need: Need, cost: dict[Resource, int]) -> Saving:
    return Saving(way.id, need.name, need.rank, need.weight, MappingProxyType(cost))


def _market_completes(kind: Resource, price: int, state: PolicyState) -> bool:
    """Whether what is missing of `price` is small, or gold nobody uses pays for it."""
    lacking = price - state.uncommitted(kind)
    if lacking <= min(TRADE_LOT, price * _SMALL_SHORTFALL_SHARE):
        return True
    in_reach = price >= _LARGE_PRICE and lacking <= price * _BOUGHT_SHARE
    return in_reach and unused_gold_buys(kind, lacking, state)


def _price_kept(way: ActionSpec, block: Block, need: Need, state: PolicyState) -> Saving | None:
    """The price of `way` while the building it waits for goes up, if it can be paid soon.

    Otherwise less important purchases take it, and the building stands unused.
    """
    if block.kind not in ("building", "age_buildings"):
        return None
    step = _stock_step(way, need, state)
    return step if isinstance(step, Saving) else None


__all__ = [
    "WAY_STEP",
    "Need",
    "Option",
    "Plan",
    "Rank",
    "Resolved",
    "Saving",
    "age_need",
    "resolve",
]
