"""How fast the agent was: its orders, and the Town Center at the start of a game."""

from __future__ import annotations

from dataclasses import replace

import pytest
from gameplay_agent.decision_log import DecisionRecord
from gameplay_agent.pace import OPENING_MINUTES, OrderRun, Pace, pace_of, unused_town_center
from gameplay_agent.policy.state import PolicyState

_FREE = PolicyState(food=50, population=10, population_cap=15)
_TRAINING = replace(_FREE, pending_villagers=1)


def _decisions(*states: PolicyState, began: float = 0.0) -> list[DecisionRecord]:
    """One decision each 10 s, the last with a state that no longer counts."""
    return [
        DecisionRecord(began + 10.0 * step, state, "wait", "none")
        for step, state in enumerate((*states, PolicyState()))
    ]


def test_the_pace_of_a_game() -> None:
    orders = [OrderRun(0.0, 0.1, 300), OrderRun(0.5, 0.7, 500), OrderRun(1.0, 1.1, 400)]

    assert pace_of(orders, minutes=2.0) == Pace(
        mean_seconds=pytest.approx(8.0),
        slow_seconds=pytest.approx(12.0),
        per_minute=1.5,
        busy=pytest.approx(0.2),
        picture_age_ms=400,
    )


def test_a_game_without_orders_has_no_pace() -> None:
    assert pace_of([], minutes=2.0) is None


@pytest.mark.parametrize(
    "state",
    [
        replace(_FREE, food=49),
        replace(_FREE, population=15),
        _TRAINING,
        replace(_FREE, age_up_paid=frozenset({"feudal_age"})),
    ],
    ids=["no food", "no room", "a villager in training", "an age in research"],
)
def test_a_town_center_that_cannot_train_is_not_unused(state: PolicyState) -> None:
    assert unused_town_center(_decisions(_FREE, state)) == pytest.approx(0.5)


def test_an_unused_town_center_counts_only_in_the_opening() -> None:
    late = _decisions(_FREE, began=OPENING_MINUTES * 60.0)

    assert unused_town_center([*_decisions(_TRAINING), *late]) == pytest.approx(0.0)


def test_without_decisions_nothing_is_known_of_the_town_center() -> None:
    assert unused_town_center([]) is None
