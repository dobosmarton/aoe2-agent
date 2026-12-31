"""What must become true next, and the plan of actions that make it true.

A need is a fact the agent wants: a goal of the strategist, free room, work for an idle
villager, safety. Each one lists the ways to it, and `policy.plan` follows a way that
isn't possible to what it lacks.

No rule here names a building or a unit. What a thing is good for comes from
`policy.traits`, and what it needs from the catalog.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from ..entity_utils import RESOURCE_KINDS, ResourceKind, resource_kind
from ..players import enemy_named
from .aims import read_aims
from .allocation import gatherable_kinds, is_famine, misplaced_share, seeded
from .army import building_goal, unit_goal
from .candidates import (
    blocked_by,
    crowd_waits,
    housing_needed,
    source_known,
    takes_crowd,
    workers_lost,
)
from .catalog import (
    AGE_UPS,
    AIM_SIEGE,
    BUILDINGS,
    BY_ID,
    CALL_VILLAGERS_BACK,
    DEFEND_BASE,
    FINISH_BUILDING,
    GATHER_ARMY,
    REPAIR_BUILDING,
    RESEARCH,
    SEARCH_ENEMY,
    SHELTER_VILLAGERS,
    attack_action,
)
from .forces import army_short_of, attacks_possible, defenders, soldiers, upgrade_values
from .income import (
    drop_offs,
    drop_offs_that_pay_back,
    income_ways,
    new_sources,
    relief_ways,
    searches,
    surplus_trades,
    trading_places,
)
from .plan import WAY_STEP, Need, Option, Plan, Rank, Saving, age_need, resolve
from .strong_point import has_strong_point, missing_strong_point
from .traits import ADD_ROOM, DEFENSIVE_BUILDINGS, INCOME_BUILDS, TRAIN_WORKER, WORKER_HOME

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from .advice import PolicyGoal
    from .aims import Aims
    from .state import PolicyState

# Villagers that come before the goals of each age: until then no price is kept from them.
FIRST_WORKERS: Mapping[str, int] = MappingProxyType(
    {"Dark Age": 26, "Feudal Age": 36, "Castle Age": 60, "Imperial Age": 60}
)
# Past this share of the villager target no other place for villagers is built.
_ENOUGH_WORKERS_SHARE = 0.8
# A bank this large pays for soldiers no goal asks for.
_SPARE_STOCK = 400
# With this much of what they cost, they are as urgent as growth: on 2026-12-28 the agent
# lost with 9,000 food, 9,000 wood and 6,000 gold in the bank.
_LARGE_STOCK = 2000

# How much each need matters among those of its class, from 0 to 1. Only the order inside
# a class counts; a goal's own weight is its priority.
_WORKER_HOME_WEIGHT = 1.0
_SAFE_BASE_WEIGHT = 0.9
_SHELTER_WEIGHT = 0.9
_BACK_TO_WORK_WEIGHT = 1.0
_FAMINE_WEIGHT = 0.8

_NO_ROOM_WEIGHT = 0.9
_LITTLE_ROOM_WEIGHT = 0.6
_IDLE_WEIGHT = 0.5
_WEIGHT_PER_IDLE = 0.05
_FIRST_WORKERS_WEIGHT = 0.5
# Added when all the villagers there once were are gone, and a part of it for a part of them.
_LOST_WORKERS_WEIGHT = 0.5
_UNFINISHED_WEIGHT = 0.7
_RELIEF_WEIGHT = 0.8
# After all the others of its class: no villager stands still without it.
_LONG_WALKS_WEIGHT = 0.45
# The less life a damaged building has left, the more its repair matters: from 0.55 for
# one just worth it, to 1.
_LIFE_WEIGHT = 0.5

# What the next age and the army are worth to a goal's priority, by the danger.
_PEACE_WEIGHT = 0.8
_AGE_IN_DANGER_WEIGHT = 0.4
_ARMY_IN_DANGER_WEIGHT = 1.0
# So little that a goal for soldiers of priority 10 counts less than one for the age of 4.
_ARMY_ONCE_SAFE_WEIGHT = 0.3
# The priority of a goal that matters most.
_TOP_PRIORITY = 10
# The next age counts as a goal this important when the strategist names none.
_AGE_IMPORTANCE = 0.5
_STRONG_POINT_WEIGHT = 0.85
_ATTACK_WEIGHT = 0.6
_SIEGE_WEIGHT = 0.8
_TRADING_PLACE_WEIGHT = 0.6
_IDLE_ARMY_WEIGHT = 0.9
_DANGER_ARMY_WEIGHT = 0.9

_NO_WORKER_COMING_WEIGHT = 0.9
_MORE_WORKERS_WEIGHT = 0.5
_BALANCE_WEIGHT = 0.6
# Added when no villager works where it should, and a part of it for a part of them.
_MISPLACED_WEIGHT = 0.6
_DROP_OFF_WEIGHT = 0.7
_EXPANSION_WEIGHT = 0.6
_PEACE_ARMY_WEIGHT = 0.4
_GATHER_WEIGHT = 0.65
_SEARCH_WEIGHT = 0.65
_LOOK_WEIGHT = 0.65
_ENEMY_SEARCH_WEIGHT = 0.8
_GUARD_WEIGHT = 0.75
_UPGRADE_WEIGHT = 0.4
_WEIGHT_PER_UPGRADE_VALUE = 0.1
_MOST_UPGRADE_WEIGHT = 0.85

_STOCK_WEIGHT = 0.5
_LARGE_STOCK_WEIGHT = 0.85
_SURPLUS_WEIGHT = 0.4


# The buildings that shoot, the strongest first.
_DEFENCES = tuple(f"build_{building}" for building in DEFENSIVE_BUILDINGS)


def plan_for(state: PolicyState, goals: Sequence[PolicyGoal]) -> Plan:
    """Every action that serves a need now, and what the other needs wait for."""
    aims = read_aims(goals, state)
    options: dict[str, Option] = {}
    savings: list[Saving] = []
    stuck: list[str] = []
    for need in _needs(state, aims):
        found = resolve(need, state, aims, ())
        for option in found.options:
            _keep_most_urgent(options, option)
        savings.extend(found.savings)
        if need.rank <= Rank.GOALS and need.chained and found.reason:
            stuck.append(f"{need.name}: {found.reason}")
    return Plan(tuple(options.values()), tuple(savings), tuple(stuck))


def _keep_most_urgent(options: dict[str, Option], option: Option) -> None:
    """Keep one option for each action: the one its most important need gives."""
    held = options.get(option.action)
    if held is None or _standing(option) < _standing(held):
        options[option.action] = option


def _standing(option: Option) -> tuple[int, float]:
    """An option's place in the order before any other evidence: the lowest goes first."""
    return (option.rank, option.place * WAY_STEP - option.weight)


def _needs(state: PolicyState, aims: Aims) -> Iterator[Need]:
    yield from _survival_needs(state, aims)
    yield from _unblocking_needs(state, aims)
    yield from _goal_needs(state, aims)
    yield from _growth_needs(state, aims)
    yield from _spending_needs(state, aims)


def _survival_needs(state: PolicyState, aims: Aims) -> Iterator[Need]:
    if state.count_of(WORKER_HOME) == 0:
        yield Need(
            "a place to train villagers",
            Rank.SURVIVE,
            (f"build_{WORKER_HOME}",),
            _WORKER_HOME_WEIGHT,
        )
    if state.posture == "attack":
        ways = (DEFEND_BASE, *_reinforcements(state, aims))
        yield Need("a safe base", Rank.SURVIVE, ways, _SAFE_BASE_WEIGHT, chained=False)
        # The bell costs the whole economy: it isn't one more way, but what is left when
        # there is none.
        if all(blocked_by(BY_ID[way], state) is not None for way in ways):
            yield Need(
                "shelter for the last villagers",
                Rank.SURVIVE,
                (SHELTER_VILLAGERS,),
                _SHELTER_WEIGHT,
                chained=False,
            )
    yield Need(
        "villagers back at work",
        Rank.SURVIVE,
        (CALL_VILLAGERS_BACK,),
        _BACK_TO_WORK_WEIGHT,
        chained=False,
    )
    if is_famine(state) and state.food_stalled:
        yield Need("food income", Rank.SURVIVE, income_ways("food", state), _FAMINE_WEIGHT)


def _reinforcements(state: PolicyState, aims: Aims) -> tuple[str, ...]:
    """What the defence asks for besides the soldiers there are: nothing, once they are
    clearly more than the enemies near the base, or the next age goes before more of them.

    The strong point comes before more soldiers: on 2026-12-29 the bank held its price for
    5 minutes, and each new group of soldiers was lost to the raid. One that is paid for and
    waits for builders comes before all others.
    """
    if not state.base_in_danger or _age_goes_before_army(state):
        return ()
    paid = (FINISH_BUILDING,) if state.unfinished in DEFENSIVE_BUILDINGS else ()
    fighters = defenders(state, aims)
    if has_strong_point(state):
        return (*paid, *fighters, *_DEFENCES)
    strongest, *others = _DEFENCES
    return (*paid, strongest, *fighters, *others)


def _unblocking_needs(state: PolicyState, aims: Aims) -> Iterator[Need]:
    if housing_needed(state):
        weight = _LITTLE_ROOM_WEIGHT if state.room_left > 0 else _NO_ROOM_WEIGHT
        yield Need("room", Rank.UNBLOCK, (ADD_ROOM,), weight)
    if state.idle_present:
        idle = state.idle_count or 1
        yield Need(
            "work for idle villagers",
            Rank.UNBLOCK,
            _work_for_idle(state),
            min(_IDLE_WEIGHT + idle * _WEIGHT_PER_IDLE, 1.0),
        )
    yield Need(
        "a resource almost gone", Rank.UNBLOCK, relief_ways(state), _RELIEF_WEIGHT, chained=False
    )
    yield Need(
        "an end to long walks", Rank.UNBLOCK, drop_offs_that_pay_back(state), _LONG_WALKS_WEIGHT
    )
    if state.repair is not None and state.repair.life is not None:
        weight = 1.0 - state.repair.life * _LIFE_WEIGHT
        yield Need("buildings in repair", Rank.UNBLOCK, (REPAIR_BUILDING,), weight, chained=False)
    if state.unfinished:
        yield Need(
            "buildings to finish",
            Rank.UNBLOCK,
            (FINISH_BUILDING,),
            _UNFINISHED_WEIGHT,
            chained=False,
        )
    if _worker_home_unused(state) and _workers_come_first(state):
        weight = _FIRST_WORKERS_WEIGHT + _share_lost(state) * _LOST_WORKERS_WEIGHT
        yield Need("villagers", Rank.UNBLOCK, (TRAIN_WORKER,), weight, chained=False)


def _worker_home_unused(state: PolicyState) -> bool:
    """Whether there are more places to train villagers than villagers in training."""
    return state.pending_villagers < max(state.count_of(WORKER_HOME), 1)


def _workers_come_first(state: PolicyState) -> bool:
    """Whether there are too few villagers for the age, or many were lost."""
    first = FIRST_WORKERS.get(state.age, 0)
    return state.villagers is None or state.villagers < first or workers_lost(state)


def _share_lost(state: PolicyState) -> float:
    """The part of the most villagers there were that is gone."""
    if state.villagers is None or state.most_villagers == 0:
        return 0.0
    return max(1.0 - state.villagers / state.most_villagers, 0.0)


def _work_for_idle(state: PolicyState) -> tuple[str, ...]:
    """The jobs for an idle villager, the resource furthest below its share first.

    A resource without a share is a job only when no wanted one has a source: with the
    order to wood held back for 5 s, villagers went to stone at 28 food and 40 wood.
    For a crowd, the sources with room for all of it come first: any work is better than
    none, and villagers move to their shares later.
    """
    allocation = state.allocation or seeded(state.age)
    staffed = sum(state.villager_jobs.get(kind, 0) for kind in RESOURCE_KINDS) + 1

    def excess(kind: ResourceKind) -> float:
        return state.villager_jobs.get(kind, 0) - allocation.share(kind) * staffed

    kinds = sorted(gatherable_kinds(state.age), key=excess)
    wanted: list[ResourceKind] = [kind for kind in kinds if allocation.share(kind) > 0]
    unwanted: list[ResourceKind] = [kind for kind in kinds if allocation.share(kind) == 0]
    if not any(source_known(kind, state) for kind in wanted):
        wanted += unwanted
    if crowd_waits(state):
        wanted.sort(key=lambda kind: not takes_crowd(kind, state))
    ways: list[tuple[ResourceKind, str]] = [
        (kind, way) for kind in wanted for way in (f"assign_{kind}", *new_sources(kind, state))
    ]
    return tuple(way for _, way in sorted(ways, key=lambda each: _takes_the_saved(*each, state)))


def _takes_the_saved(kind: ResourceKind, way: str, state: PolicyState) -> bool:
    """Whether a new source of `kind` is paid with what a more important purchase lacks,
    and brings nothing that purchase lacks: free work goes first then.

    On 2026-12-29 idle villagers built 8 farms beside 1,000 food, while the next age waited
    for the wood of a market.
    """
    paid = {resource for resource, _ in BY_ID[way].cost}
    return kind not in state.lacking and not paid.isdisjoint(state.lacking)


def _goal_needs(state: PolicyState, aims: Aims) -> Iterator[Need]:
    needs = [_need_of(goal, state, aims) for goal in aims.goals]
    if all(goal.metric != "age" for goal in aims.goals):
        needs.append(_next_age(_AGE_IMPORTANCE, state))
    yield from (need for need in needs if need is not None)
    strong_point = missing_strong_point(state)
    if strong_point is not None:
        yield Need(
            "a base that defends itself", Rank.GOALS, (strong_point.id,), _STRONG_POINT_WEIGHT
        )
    if not state.army_needed_at_home:
        yield Need(
            "fewer enemies", Rank.GOALS, attacks_possible(state), _ATTACK_WEIGHT, chained=False
        )
        yield Need("siege at work", Rank.GOALS, (AIM_SIEGE,), _SIEGE_WEIGHT, chained=False)
        if state.army_rests_away:
            ways = (*attacks_possible(state), GATHER_ARMY)
            yield Need("work for the army away", Rank.GOALS, ways, _IDLE_ARMY_WEIGHT, chained=False)
    yield Need("a place to trade", Rank.GOALS, trading_places(state), _TRADING_PLACE_WEIGHT)


def _need_of(goal: PolicyGoal, state: PolicyState, aims: Aims) -> Need | None:
    """What `goal` asks for now, or None where no action advances it."""
    ways = _ways_to(goal, state, aims)
    if not ways:
        return None
    importance = goal.priority / _TOP_PRIORITY
    if goal.metric == "age":
        return _next_age(importance, state)
    if goal.metric in ("unit", "military"):
        return Need(goal.name, Rank.GOALS, ways, importance * _army_weight(state))
    return Need(goal.name, Rank.GOALS, ways, importance)


def _next_age(importance: float, state: PolicyState) -> Need | None:
    return age_need(Rank.GOALS, importance * _age_weight(state), state)


def _age_weight(state: PolicyState) -> float:
    """How much the next age counts: less while more soldiers are urgent."""
    return _PEACE_WEIGHT if _army_can_wait(state) else _AGE_IN_DANGER_WEIGHT


def _army_weight(state: PolicyState) -> float:
    """How much more soldiers count: most in danger, and least while the next age goes first."""
    if _age_goes_before_army(state):
        return _ARMY_ONCE_SAFE_WEIGHT
    return _PEACE_WEIGHT if state.calm else _ARMY_IN_DANGER_WEIGHT


def _army_can_wait(state: PolicyState) -> bool:
    """Whether nothing makes more soldiers urgent."""
    return state.calm or _age_goes_before_army(state)


def _age_goes_before_army(state: PolicyState) -> bool:
    """Whether the base holds, so that more soldiers wait until the next age is paid."""
    return state.base_holds and state.age in AGE_UPS and not state.age_up_paid


def _ways_to(goal: PolicyGoal, state: PolicyState, aims: Aims) -> tuple[str, ...]:
    """The actions that advance a goal, the most direct first."""
    metric = goal.metric
    if kind := resource_kind(metric):
        return income_ways(kind, state)
    if kind := resource_kind(metric.removesuffix("_workers")):
        return (*income_ways(kind, state), TRAIN_WORKER)
    match metric:
        case "villagers":
            return (TRAIN_WORKER,)
        case "population":
            enough = (state.villagers or 0) >= aims.workers
            return soldiers(state, aims) if enough else (TRAIN_WORKER,)
        case "military":
            return soldiers(state, aims)
        case "age":
            return tuple(up.action_id for age, up in AGE_UPS.items() if age == state.age)
        case "building":
            building = building_goal(goal.target)
            return () if building is None else (f"build_{building.building}",)
        case "research":
            research = RESEARCH.get(goal.target)
            return () if research is None else (research.id,)
        case "unit":
            unit = unit_goal(goal.target)
            return () if unit is None else (unit.train_action,)
        case "enemy":
            color = enemy_named(goal.target)
            return () if color is None or state.army_needed_at_home else (attack_action(color),)
        case _:
            return ()


def _growth_needs(state: PolicyState, aims: Aims) -> Iterator[Need]:
    villagers = state.villagers or 0
    if state.villagers is not None and villagers < aims.workers:
        weight = _NO_WORKER_COMING_WEIGHT if _worker_home_unused(state) else _MORE_WORKERS_WEIGHT
        yield Need("villagers", Rank.GROW, (TRAIN_WORKER,), weight, chained=False)
    yield _balanced_work(state)
    yield Need("short walks", Rank.GROW, drop_offs(state), _DROP_OFF_WEIGHT)
    yield Need("sources that last", Rank.GROW, searches(state), _SEARCH_WEIGHT, chained=False)
    yield Need("a hidden enemy", Rank.GROW, (SEARCH_ENEMY,), _ENEMY_SEARCH_WEIGHT, chained=False)
    if state.guard_post is not None:
        yield Need(
            "a guard on the attacked side", Rank.GROW, _DEFENCES, _GUARD_WEIGHT, chained=False
        )
    yield Need(
        "a look at the buildings", Rank.GROW, (REPAIR_BUILDING,), _LOOK_WEIGHT, chained=False
    )
    for name, value in upgrade_values(state, aims).items():
        weight = min(_UPGRADE_WEIGHT + value * _WEIGHT_PER_UPGRADE_VALUE, _MOST_UPGRADE_WEIGHT)
        yield Need(BY_ID[name].subject, Rank.GROW, (name,), weight)
    yield Need(
        "more production", Rank.GROW, _expansions(state, aims), _EXPANSION_WEIGHT, chained=False
    )
    yield Need("the army in one place", Rank.GROW, (GATHER_ARMY,), _GATHER_WEIGHT, chained=False)
    if army_short_of(state, aims):
        rank, weight = (
            (Rank.GROW, _PEACE_ARMY_WEIGHT)
            if _army_can_wait(state)
            else (Rank.GOALS, _DANGER_ARMY_WEIGHT)
        )
        yield Need("an army", rank, soldiers(state, aims), weight)


def _balanced_work(state: PolicyState) -> Need:
    """Moves of villagers, which matter more the more of them work at the wrong resource."""
    moves = (
        *(f"reassign_to_{kind}" for kind in RESOURCE_KINDS),
        *new_sources("food", state),
    )
    misplaced = misplaced_share(state.allocation or seeded(state.age), state.villager_jobs)
    weight = _BALANCE_WEIGHT + misplaced * _MISPLACED_WEIGHT
    return Need("balanced work", Rank.GROW, moves, weight, chained=False)


def _expansions(state: PolicyState, aims: Aims) -> tuple[str, ...]:
    """One more of the buildings that stand, where the stock pays for keeping it busy.

    Another place for villagers waits once their number is close to its target.
    """
    drop_offs = {build for builds in INCOME_BUILDS.values() for build in builds}
    enough_workers = (state.villagers or 0) >= aims.workers * _ENOUGH_WORKERS_SHARE
    return tuple(
        spec.id
        for spec in BUILDINGS.values()
        if spec.counted
        and spec.id not in drop_offs
        and state.count_of(spec.subject) > 0
        and not (spec.subject == WORKER_HOME and enough_workers)
    )


def _spending_needs(state: PolicyState, aims: Aims) -> Iterator[Need]:
    large = _paid_from(_LARGE_STOCK, state, aims)
    yield Need("use of a large stock", Rank.GROW, large, _LARGE_STOCK_WEIGHT, chained=False)
    spare = _paid_from(_SPARE_STOCK, state, aims)
    yield Need("use of the stock", Rank.SPEND, spare, _STOCK_WEIGHT, chained=False)
    yield Need(
        "use of a surplus", Rank.SPEND, surplus_trades(state), _SURPLUS_WEIGHT, chained=False
    )


def _paid_from(stock: int, state: PolicyState, aims: Aims) -> tuple[str, ...]:
    """The soldiers the bank pays for with at least `stock` of each resource they cost."""
    return tuple(
        way
        for way in soldiers(state, aims)
        if all(state.spare(kind) >= stock for kind, _ in BY_ID[way].cost)
    )


__all__ = ["FIRST_WORKERS", "plan_for"]
