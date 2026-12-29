"""How the arbiter weighs the options."""

from __future__ import annotations

from collections import Counter
from types import MappingProxyType

import pytest
from gameplay_agent.policy.arbiter import Arbiter
from gameplay_agent.policy.plan import Option, Plan, Rank, Saving
from gameplay_agent.policy.state import PolicyState

_RICH = PolicyState(food=1000, wood=1000, gold=1000, stone=1000)


def _option(action: str, need: str, rank: Rank = Rank.GOALS, weight: float = 0.5) -> Option:
    return Option(action, need, rank, weight, 0)


def _plan(*options: Option, savings: tuple[Saving, ...] = ()) -> Plan:
    return Plan(options, savings)


def test_the_class_decides_before_the_score() -> None:
    plan = _plan(
        _option("train_knight", "army", Rank.GROW, 1.0), _option("build_house", "room", weight=0.1)
    )
    choice = Arbiter().choose(plan, _RICH, 0.0, {"train_knight": 1.0})
    assert choice.action == "build_house"


def test_the_advisor_changes_the_order_inside_a_class() -> None:
    plan = _plan(_option("train_knight", "army", weight=0.6), _option("build_castle", "castle"))
    choice = Arbiter().choose(plan, _RICH, 0.0, {"build_castle": 0.5})
    assert choice.action == "build_castle"


def test_a_need_that_waits_gets_more_urgent() -> None:
    arbiter = Arbiter()
    old, new = _option("build_castle", "castle", weight=0.3), _option("train_knight", "army")
    for second in range(0, 41, 10):
        arbiter.choose(_plan(old), _RICH, float(second))
    assert arbiter.choose(_plan(old, new), _RICH, 41.0).action == "build_castle"


def test_waiting_never_moves_a_need_to_another_class() -> None:
    arbiter = Arbiter()
    low = _option("train_knight", "army", Rank.GROW, 1.0)
    for second in range(0, 600, 10):
        arbiter.choose(_plan(low), _RICH, float(second))
    high = _option("build_castle", "castle", Rank.GOALS, 0.0)
    assert arbiter.choose(_plan(low, high), _RICH, 600.0).action == "build_castle"


def test_a_slightly_better_need_does_not_change_the_direction() -> None:
    arbiter = Arbiter()
    current = _option("train_knight", "army", weight=0.5)
    arbiter.record_attempt(current, 0.0)
    better = _option("build_castle", "castle", weight=0.6)
    assert arbiter.choose(_plan(current, better), _RICH, 0.0).action == "train_knight"


def test_another_need_is_served_after_three_turns_of_one() -> None:
    arbiter = Arbiter()
    first = _option("assign_wood", "idle", Rank.UNBLOCK, 1.0)
    other = _option("train_knight", "army")
    for _ in range(3):
        arbiter.record_attempt(first, 0.0)
    assert arbiter.choose(_plan(first, other), _RICH, 0.0).action == "train_knight"


def _after_turns(rank: Rank, turns: int) -> Arbiter:
    """An arbiter that served one need of `rank` after another."""
    arbiter = Arbiter()
    for turn in range(turns):
        arbiter.record_attempt(_option("train_knight", f"need {turn}", rank), 0.0)
    return arbiter


@pytest.mark.parametrize(
    ("rank", "turns", "action"),
    [
        (Rank.GOALS, 2, "build_castle"),
        (Rank.GOALS, 3, "queue_villager"),
        (Rank.UNBLOCK, 3, "queue_villager"),
        (Rank.SURVIVE, 9, "build_castle"),
    ],
    ids=["too early", "after goals", "after what blocks", "never before safety"],
)
def test_growth_gets_a_turn_after_a_few_of_what_matters_more(
    rank: Rank, turns: int, action: str
) -> None:
    plan = _plan(
        _option("build_castle", "castle", rank), _option("queue_villager", "villagers", Rank.GROW)
    )
    assert _after_turns(rank, turns).choose(plan, _RICH, 0.0).action == action


@pytest.mark.parametrize(
    ("rank", "turns", "action"),
    [
        (Rank.UNBLOCK, 2, "assign_wood"),
        (Rank.UNBLOCK, 3, "build_castle"),
        (Rank.SURVIVE, 9, "assign_wood"),
    ],
    ids=["too early", "after what blocks", "never before safety"],
)
def test_a_goal_gets_a_turn_after_a_few_of_what_matters_more(
    rank: Rank, turns: int, action: str
) -> None:
    plan = _plan(_option("assign_wood", "idle", rank, 1.0), _option("build_castle", "castle"))
    assert _after_turns(rank, turns).choose(plan, _RICH, 0.0).action == action


def test_goals_and_growth_both_get_their_turn() -> None:
    arbiter = Arbiter()
    plan = _plan(
        *(_option("assign_wood", f"work {index}", Rank.UNBLOCK) for index in range(4)),
        _option("build_castle", "castle"),
        _option("queue_villager", "villagers", Rank.GROW),
    )
    served: list[str] = []
    for turn in range(10):
        choice = arbiter.choose(plan, _RICH, float(turn))
        assert choice.option is not None
        arbiter.record_attempt(choice.option, float(turn))
        served.append(choice.action)
    assert Counter(served) == {"assign_wood": 6, "build_castle": 2, "queue_villager": 2}


def test_growth_gets_only_one_turn_at_a_time() -> None:
    arbiter = _after_turns(Rank.GOALS, 3)
    growth = _option("queue_villager", "villagers", Rank.GROW)
    arbiter.record_attempt(growth, 0.0)
    plan = _plan(_option("build_castle", "castle"), growth)
    assert arbiter.choose(plan, _RICH, 0.0).action == "build_castle"


def test_growth_needs_take_turns() -> None:
    arbiter = Arbiter()
    weights = {"forging": 0.85, "husbandry": 0.85, "villagers": 0.9, "balance": 0.6}
    plan = _plan(*(_option(f"do {need}", need, Rank.GROW, w) for need, w in weights.items()))
    served: list[str] = []
    for turn in range(10):
        choice = arbiter.choose(plan, _RICH, turn * 15.0)
        assert choice.option is not None
        arbiter.record_attempt(choice.option, turn * 15.0)
        served.append(choice.option.need)
    assert set(served) == weights.keys()


def test_the_only_need_keeps_its_turns() -> None:
    arbiter = Arbiter()
    only = _option("assign_wood", "idle")
    for _ in range(9):
        arbiter.record_attempt(only, 0.0)
    assert arbiter.choose(_plan(only), _RICH, 0.0).action == "assign_wood"


def _castle_saving(rank: Rank = Rank.GOALS) -> Saving:
    return Saving("build_castle", "castle", rank, 0.9, MappingProxyType({"stone": 650}))


def test_a_lower_need_can_not_spend_what_is_saved() -> None:
    state = PolicyState(food=1000, wood=1000, gold=1000, stone=600)
    seller = _option("sell_stone", "surplus", Rank.SPEND)
    choice = Arbiter().choose(_plan(seller, savings=(_castle_saving(),)), state, 0.0)
    assert (choice.action, choice.saved) == ("wait", {"stone": 650})


def test_a_lower_need_can_spend_what_is_not_saved() -> None:
    state = PolicyState(food=1000, wood=1000, gold=1000, stone=600)
    knight = _option("train_knight", "army", Rank.GROW)
    choice = Arbiter().choose(_plan(knight, savings=(_castle_saving(),)), state, 0.0)
    assert choice.action == "train_knight"


def test_a_higher_need_can_spend_what_is_saved() -> None:
    state = PolicyState(food=1000, wood=1000, gold=1000, stone=600)
    seller = _option("sell_stone", "safety", Rank.SURVIVE)
    choice = Arbiter().choose(_plan(seller, savings=(_castle_saving(),)), state, 0.0)
    assert choice.action == "sell_stone"


def test_every_purchase_of_the_first_need_keeps_its_price() -> None:
    later = Saving("train_trebuchet", "castle", Rank.GOALS, 0.9, MappingProxyType({"gold": 200}))
    other = Saving("research_loom", "loom", Rank.GROW, 0.9, MappingProxyType({"gold": 50}))
    plan = _plan(savings=(_castle_saving(), later, other))
    assert Arbiter().choose(plan, _RICH, 0.0).saved == {"stone": 650, "gold": 200}


def test_nothing_to_do_is_to_wait() -> None:
    assert Arbiter().choose(Plan(), _RICH, 0.0).action == "wait"
