"""A town, its neighbours and its goals, for the tests of the needs."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gameplay_agent.players import DarkPlace, PlayerGroup
from gameplay_agent.policy.advice import PolicyGoal
from gameplay_agent.policy.allocation import Allocation
from gameplay_agent.policy.arbiter import Arbiter
from gameplay_agent.policy.needs import plan_for
from gameplay_agent.policy.state import PolicyState

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gameplay_agent.policy.arbiter import Choice

JOBS = {"food": 30, "wood": 20, "gold": 20, "stone": 10}
BASE = PlayerGroup("blue", (2800, 1700), 900, (0.8, 0.4))
RED = PlayerGroup("red", (2600, 1750), 200, (0.3, 0.4))
# About 15 units that stand together.
RAIDERS = PlayerGroup("cyan", (2790, 1710), 100, (0.75, 0.4))
# A base with a building that shoots: it asks for no castle of its own.
GUARDED: Mapping[str, object] = {"building_counts": {"lumber_camp": 2, "tower": 1}}
DARK = DarkPlace((2690, 1690), (0.65, 0.4))


def town(**changes: object) -> PolicyState:
    """A Castle Age town with 80 villagers, all at work, and a full bank."""
    state = PolicyState(
        age="Castle Age",
        food=900,
        wood=900,
        gold=900,
        stone=900,
        population=100,
        population_cap=140,
        villagers=80,
        pending_villagers=1,
        villager_jobs=JOBS,
        allocation=Allocation({"food": 30, "wood": 20, "gold": 20, "stone": 10}),
        idle_present=False,
        buildings_seen=frozenset(
            {"mill", "lumber_camp", "mining_camp", "barracks", "stable", "blacksmith", "market"}
        ),
        building_counts={"lumber_camp": 2},
        visible_classes=frozenset({"villager", "tree", "gold_mine", "stone_mine", "farm"}),
        captured_at=1000.0,
    )
    return replace(state, **changes)


def goal_of(metric: str, target: str, priority: int = 9) -> PolicyGoal:
    return PolicyGoal(f"{metric} {target}", metric, target, priority, 0.0)


def choose(state: PolicyState, *goals: PolicyGoal) -> Choice:
    return Arbiter().choose(plan_for(state, goals), state, state.captured_at)
