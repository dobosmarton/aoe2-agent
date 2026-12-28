"""Target villager allocation, and the shortfall routing that enforces it."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

from ..entity_utils import RESOURCE_KINDS, ResourceKind

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from .state import PolicyState

# Default per-age targets used until the strategist answers, including when
# the model is unavailable.
_SEED_BY_AGE: dict[str, dict[ResourceKind, int]] = {
    "Dark Age": {"food": 3, "wood": 2, "gold": 0, "stone": 0},
    "Feudal Age": {"food": 2, "wood": 2, "gold": 1, "stone": 0},
    "Castle Age": {"food": 2, "wood": 1, "gold": 2, "stone": 1},
    "Imperial Age": {"food": 1, "wood": 1, "gold": 2, "stone": 1},
}

_FOOD_CRISIS_THRESHOLD = 60
# A farm's cost plus margin. Below this the famine override keeps a wood slot,
# or the farm economy that ENDS the famine becomes unreachable (F-21).
_FARM_AFFORDABLE_WOOD = 80
_CASTLE_GOLD_COST = 200
# A resource keeps its full share of the villagers up to the first amount in the bank, and
# the smallest share from the second one on. On 2026-12-28 14 villagers cut wood and 3
# worked on farms, with 15,700 wood in the bank.
_BANK_IS_ENOUGH: Final = 1500
_BANK_IS_FULL: Final = 3000
_SMALLEST_SHARE: Final = 0.2
# Targets are whole numbers: this keeps the parts of a share.
_PARTS: Final = 10
# How far both ends of a move must be from their target share, in villagers. At one,
# a move never overshoots, so the next move never takes the villager back.
_MOVE_GAP = 1.0

# Gold and stone wait for the Feudal Age.
_DARK_AGE_GATHERING: tuple[ResourceKind, ...] = ("food", "wood")

AllocationFocus = Literal["balanced", "food", "wood", "gold", "stone"]
ALLOCATION_FOCI: tuple[AllocationFocus, ...] = ("balanced", "food", "wood", "gold", "stone")


@dataclass(frozen=True, slots=True)
class Allocation:
    """How many villagers each resource should have."""

    targets: Mapping[ResourceKind, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", MappingProxyType(dict(self.targets)))

    def share(self, kind: ResourceKind) -> float:
        """This resource's fraction of the total target; 0.0 when unallocated."""
        total = sum(self.targets.values())
        return self.targets.get(kind, 0) / total if total else 0.0


def gatherable_kinds(age: str) -> tuple[ResourceKind, ...]:
    """The resources the agent sends idle villagers to in this age."""
    return _DARK_AGE_GATHERING if age == "Dark Age" else RESOURCE_KINDS


def _gatherable(allocation: Allocation, age: str) -> Allocation:
    """`allocation` without targets no villager can be sent to in this age.

    A gold target in the Dark Age stayed the furthest below its share forever, so
    idle villagers were routed past food and farms.
    """
    kinds = gatherable_kinds(age)
    targets: dict[ResourceKind, int] = {
        kind: count for kind, count in allocation.targets.items() if kind in kinds
    }
    return Allocation(targets=targets) if any(targets.values()) else seeded(age)


def seeded(age: str) -> Allocation:
    """The default target for `age`, before the strategist has said anything."""
    return Allocation(targets=_SEED_BY_AGE.get(age, _SEED_BY_AGE["Dark Age"]))


def focused(age: str, focus: AllocationFocus) -> Allocation:
    """The stable age mix with one extra share on the selected resource."""
    base = seeded(age)
    return base if focus == "balanced" else _with_extra(base, focus)


def is_famine(state: PolicyState) -> bool:
    """Whether food is short enough to override everything else.

    A famine also suspends the wood bank: banking toward a building while
    villagers starve is how run 1 lost its production (F-8). The famine mix
    below already reserves the wood a farm needs.
    """
    return "food" in state.known_resources and state.food < _FOOD_CRISIS_THRESHOLD


def for_state(
    state: PolicyState, strategist: Allocation | None, wood_target: int | None = None
) -> Allocation:
    """The target in force this tick, with the famine and bank overrides applied.

    A famine outranks everything, and its two branches are a matched pair whose
    order is load-bearing: all-food starved wood to 0 and locked out the farming
    that ends the famine (F-8 then F-21).

    A pending build the stock cannot cover adds ONE wood slot — not every slot.
    Banking to the exclusion of food is the same failure in another costume.
    """
    if is_famine(state):
        if state.wood < _FARM_AFFORDABLE_WOOD:
            return Allocation(targets={"food": 2, "wood": 1, "gold": 0, "stone": 0})
        return Allocation(targets={"food": 1, "wood": 0, "gold": 0, "stone": 0})

    base = seeded(state.age) if strategist is None else _gatherable(strategist, state.age)
    if wood_target is not None and "wood" in state.known_resources and state.wood < wood_target:
        base = _with_extra(base, "wood")
    if state.age == "Feudal Age" and state.gold < _CASTLE_GOLD_COST:
        base = _with_extra(base, "gold")
    return _less_of_the_banked(base, state)


def _less_of_the_banked(base: Allocation, state: PolicyState) -> Allocation:
    """`base` with a smaller share for each resource the bank has much of."""
    shares = {kind: _share_kept(state.banked(kind)) for kind in base.targets}
    if all(share == 1.0 for share in shares.values()):
        return base
    return Allocation(
        targets={
            kind: math.ceil(count * _PARTS * shares[kind]) for kind, count in base.targets.items()
        }
    )


def _share_kept(banked: int) -> float:
    """The part of its share a resource keeps with this much of it in the bank."""
    unused = (banked - _BANK_IS_ENOUGH) / (_BANK_IS_FULL - _BANK_IS_ENOUGH)
    return max(1.0 - max(unused, 0.0), _SMALLEST_SHARE)


def _with_extra(base: Allocation, kind: ResourceKind) -> Allocation:
    """`base` with one more villager wanted on `kind`."""
    targets = dict(base.targets)
    targets[kind] = targets.get(kind, 0) + 1
    return Allocation(targets=targets)


def next_kind(allocation: Allocation, jobs: Mapping[str, int]) -> ResourceKind:
    """The resource furthest below its target share of the current workforce.

    Ties break by the fixed `RESOURCE_KINDS` order so routing is deterministic.
    Callers routing a batch must fold each choice back into `jobs`, or the whole
    batch goes to the same resource.
    """
    staffed = sum(jobs.get(kind, 0) for kind in RESOURCE_KINDS) + 1
    eligible: tuple[ResourceKind, ...] = tuple(
        kind for kind in RESOURCE_KINDS if allocation.targets.get(kind, 0) > 0
    )
    if not eligible:
        return RESOURCE_KINDS[0]
    return min(
        eligible,
        key=lambda kind: (
            jobs.get(kind, 0) - allocation.share(kind) * staffed,
            RESOURCE_KINDS.index(kind),
        ),
    )


def move_source(
    allocation: Allocation,
    jobs: Mapping[str, int],
    target: ResourceKind,
    sources: Collection[ResourceKind],
) -> ResourceKind | None:
    """Which of `sources` gives a working villager to `target`, or None when no move is due.

    A move is due when `target` is at least one villager short of its share of the
    current workforce, and a source is at least one over its own. The source
    furthest over gives; ties break by the fixed `RESOURCE_KINDS` order. The mirror
    of `next_kind`, for villagers already working.
    """
    staffed = sum(jobs.get(kind, 0) for kind in RESOURCE_KINDS)

    def excess(kind: ResourceKind) -> float:
        return jobs.get(kind, 0) - allocation.share(kind) * staffed

    if excess(target) > -_MOVE_GAP:
        return None
    over: list[ResourceKind] = [
        kind for kind in sources if kind != target and excess(kind) >= _MOVE_GAP
    ]
    if not over:
        return None
    return max(over, key=lambda kind: (excess(kind), -RESOURCE_KINDS.index(kind)))


def misplaced_share(allocation: Allocation, jobs: Mapping[str, int]) -> float:
    """The part of the working villagers that other resources should have."""
    staffed = sum(jobs.get(kind, 0) for kind in RESOURCE_KINDS)
    if staffed == 0:
        return 0.0
    over = (jobs.get(kind, 0) - allocation.share(kind) * staffed for kind in RESOURCE_KINDS)
    return sum(max(villagers, 0.0) for villagers in over) / staffed


def with_one_more(jobs: Mapping[str, int], kind: ResourceKind) -> dict[str, int]:
    """`jobs` with `kind` incremented — the fold for routing a batch."""
    return {**jobs, kind: jobs.get(kind, 0) + 1}
