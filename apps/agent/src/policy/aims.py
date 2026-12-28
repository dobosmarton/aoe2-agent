"""What the strategist's open goals ask for, read once for all rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .army import building_goal, unit_goal
from .catalog import AGE_ORDER, age_reached

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from .advice import PolicyGoal
    from .state import PolicyState

# Villagers to grow to, of the population limit, and the most a goal can raise it to.
WORKER_TARGET = 110
MOST_WORKERS = 140


@dataclass(frozen=True, slots=True)
class Aims:
    """The open goals, and what they add up to."""

    # Those not met yet.
    goals: tuple[PolicyGoal, ...]
    # Soldiers the goals still want, by unit.
    units: Mapping[str, int]
    # Buildings the goals name.
    buildings: frozenset[str]
    # Villagers to grow to.
    workers: int = WORKER_TARGET


def read_aims(goals: Sequence[PolicyGoal], state: PolicyState) -> Aims:
    """What the goals that are still open ask for."""
    unmet = tuple(goal for goal in goals if goal.progress < 1.0 and not _age_met(goal, state))
    return Aims(
        goals=unmet,
        units=_units_wanted(unmet, state),
        buildings=frozenset(building_targets(unmet)),
        workers=worker_target(goals),
    )


def worker_target(goals: Sequence[PolicyGoal]) -> int:
    """How many villagers to grow to: the usual number, or more if a goal asks for more."""
    asked = (_number(goal.target) for goal in goals if goal.metric == "villagers")
    return min(max(WORKER_TARGET, *asked, 0), MOST_WORKERS)


def building_targets(goals: Sequence[PolicyGoal]) -> dict[str, int]:
    """How many of each building the goals ask for."""
    wanted = [building_goal(goal.target) for goal in goals if goal.metric == "building"]
    return {goal.building: goal.count for goal in wanted if goal is not None}


def _age_met(goal: PolicyGoal, state: PolicyState) -> bool:
    if goal.metric != "age":
        return False
    return any(age == goal.target and age_reached(state.age, age) for age in AGE_ORDER)


def _units_wanted(goals: Iterable[PolicyGoal], state: PolicyState) -> Mapping[str, int]:
    """The soldiers the goals still want, less those bought already."""
    wanted = [unit_goal(goal.target) for goal in goals if goal.metric == "unit"]
    missing = {
        goal.unit: goal.count - state.units_bought.get(goal.unit, 0)
        for goal in wanted
        if goal is not None
    }
    return {unit: count for unit, count in missing.items() if count > 0}


def _number(target: str) -> int:
    """The number a goal's target gives, or 0."""
    digits = "".join(sign for sign in target.split(".")[0] if sign.isdigit())
    return int(digits) if digits else 0


__all__ = [
    "MOST_WORKERS",
    "WORKER_TARGET",
    "Aims",
    "building_targets",
    "read_aims",
    "worker_target",
]
