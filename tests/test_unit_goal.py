"""Both models see how many of each unit the agent bought, and the strategist can ask
for a number of one unit.

Game 17 never trained its unique unit, and bought the Elite Huszar upgrade (800
food, 600 gold) with no Huszar: neither model was told what the army was made of.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from gameplay_agent.goals import Goal, GoalManager
from gameplay_agent.memory import GameState
from gameplay_agent.policy.advice import PolicyGoal
from gameplay_agent.policy.army import UnitGoal, unit_goal
from gameplay_agent.policy.candidates import candidate_by_id, feasible_candidates
from gameplay_agent.policy.civilization import UniqueUnit, civilization_named
from gameplay_agent.policy.fallback import select_fallback
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.providers.strategist import StrategistGoal
from gameplay_agent.strategist_brief import strategist_brief

from tests.jev_state import as_mapping, jev_game

_HUSZAR = UniqueUnit(
    "Magyar Huszar",
    "Magyar unique Cavalry. Strong vs. Siege Weapons. Weak vs. Spearman-line and Camel Riders.",
    (("food", 35), ("gold", 45)),
    elite_cost=(("food", 800), ("gold", 600)),
)


def _imperial(**changes: object) -> PolicyState:
    """Game 17 at 18:27: a castle with its Huszar read, 26 knights and no Huszar."""
    state = PolicyState(
        age="Imperial Age",
        food=7504,
        wood=11783,
        gold=1823,
        stone=626,
        population=187,
        population_cap=200,
        villagers=96,
        buildings_seen=frozenset({"castle", "stable", "barracks"}),
        civilization=civilization_named("Magyars").with_unique_unit(_HUSZAR),
        units_bought={"knight": 26, "spearman": 4},
    )
    return replace(state, **changes)


# ---------------------------------------------------------------------------
# The goal's target
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "goal"),
    [
        ("unique_unit 20", UnitGoal("unique_unit", 20)),
        ("40 knights", UnitGoal("knight", 40)),
        ("Train 15 Battering Rams", UnitGoal("battering_ram", 15)),
        ("30 spearmen", UnitGoal("spearman", 30)),
        ("knight", None),
        ("40 paladins", None),
        ("10 villagers", None),
    ],
)
def test_a_goal_target_names_a_unit_and_a_count(target: str, goal: UnitGoal | None) -> None:
    assert unit_goal(target) == goal


def test_the_strategist_may_set_a_unit_goal() -> None:
    goal = StrategistGoal(
        name="Huszars", type="global", metric="unit", target="unique_unit 20", priority=8
    )
    assert goal.metric == "unit"


def _evaluated(target: str, bought: dict[str, int]) -> Goal:
    manager = GoalManager()
    goal = Goal(
        name="Army", type="global", metric="unit", target=target, priority=8, created_turn=0
    )
    manager.set_goals([goal])
    manager.evaluate_progress(GameState(units_bought=bought), turn=1)
    return goal


def test_a_unit_goal_counts_the_units_bought() -> None:
    assert _evaluated("unique_unit 20", {"unique_unit": 5}).progress == pytest.approx(0.25)


def test_a_unit_goal_is_met_once_enough_are_bought() -> None:
    assert _evaluated("knight 20", {"knight": 26}).completed


def test_a_target_naming_no_unit_makes_no_progress() -> None:
    assert _evaluated("lots of cavalry", {"knight": 26}).progress == 0.0


# ---------------------------------------------------------------------------
# An unsure Jev follows the strategist's unit goal
# ---------------------------------------------------------------------------


def _fallback(state: PolicyState, target: str) -> str:
    goal = PolicyGoal(name="Army", metric="unit", target=target, priority=10, progress=0.0)
    return select_fallback(feasible_candidates(state), state, None, (goal,)).id


def test_the_fallback_trains_the_unit_the_top_goal_names() -> None:
    assert _fallback(_imperial(), "unique_unit 20") == "train_unique_unit"


def test_the_fallback_trains_nothing_at_the_population_limit() -> None:
    assert _fallback(_imperial(population=200), "unique_unit 20") != "train_unique_unit"


# ---------------------------------------------------------------------------
# What the models are told
# ---------------------------------------------------------------------------


def _description(action: str, state: PolicyState) -> str:
    candidate = candidate_by_id(action, state)
    assert candidate is not None
    return candidate.description


def test_a_unit_s_option_says_how_many_were_bought() -> None:
    assert _description("train_knight", _imperial()).endswith("Bought so far this game: 26.")


def test_the_elite_upgrade_says_how_many_unique_units_were_bought() -> None:
    assert _description("research_elite_unique_unit", _imperial()).endswith(
        "Unique units bought so far this game: 0."
    )


def test_the_brief_names_the_unique_unit_never_bought() -> None:
    assert "unique_unit (Magyar Huszar) 0" in strategist_brief(_imperial(), [])


def test_jev_sees_every_unit_bought_with_the_ones_never_bought() -> None:
    bought = as_mapping(as_mapping(jev_game(_imperial())["army"])["units_bought"])
    assert (bought["knight"], bought["unique_unit"], bought["trebuchet"]) == (26, 0, 0)
