"""What the agent does after it lost villagers, and with a bank it doesn't use."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from gameplay_agent.policy.allocation import Allocation, for_state, misplaced_share
from gameplay_agent.policy.candidates import training_batch
from gameplay_agent.policy.catalog import BY_ID
from gameplay_agent.policy.losses import VillagerWatch
from gameplay_agent.policy.needs import plan_for
from gameplay_agent.policy.plan import Rank

from tests.needs_town import GUARDED, RAIDERS, choose, goal_of, town

if TYPE_CHECKING:
    from gameplay_agent.policy.state import PolicyState

_KNIGHTS = goal_of("unit", "40 knights", 10)
_VILLAGER = BY_ID["queue_villager"]


def _after_losses(villagers: int, most: int, **changes: object) -> PolicyState:
    return town(
        villagers=villagers,
        most_villagers=most,
        population=villagers + 20,
        pending_villagers=0,
        **changes,
    )


def _rank_of(action: str, state: PolicyState) -> Rank | None:
    plan = plan_for(state, [_KNIGHTS])
    return next((option.rank for option in plan.options if option.action == action), None)


@pytest.mark.parametrize(
    ("villagers", "most", "age", "rank"),
    [
        (23, 59, "Imperial Age", Rank.UNBLOCK),
        (70, 110, "Castle Age", Rank.UNBLOCK),
        (100, 110, "Imperial Age", Rank.GROW),
    ],
    ids=["most are lost", "a third is lost", "a few are lost"],
)
def test_lost_villagers_are_replaced_before_the_goals(
    villagers: int, most: int, age: str, rank: Rank
) -> None:
    assert _rank_of("queue_villager", _after_losses(villagers, most, age=age)) is rank


def test_the_more_villagers_are_lost_the_more_they_matter() -> None:
    weights = [
        next(
            option.weight
            for option in plan_for(_after_losses(villagers, 100), []).options
            if option.action == "queue_villager"
        )
        for villagers in (20, 50)
    ]
    assert weights[0] > weights[1]


def test_villagers_or_defence_the_defence_goes_first() -> None:
    state = _after_losses(23, 59, posture="attack", intruder=RAIDERS)
    choice = choose(state, _KNIGHTS)
    assert choice.option is not None and choice.option.rank is Rank.SURVIVE


@pytest.mark.parametrize(
    ("changes", "queued"),
    [
        ({"age": "Castle Age", "most_villagers": 80}, 2),
        ({"age": "Castle Age", "most_villagers": 200}, 5),
        ({"age": "Imperial Age"}, 5),
        ({"age": "Imperial Age", "food": 300}, 3),
        ({"age": "Imperial Age", "pending_villagers": 3}, 2),
    ],
    ids=["an age-up waits", "many are lost", "no age-up left", "a small bank", "some on order"],
)
def test_the_villagers_one_order_queues(changes: dict[str, object], queued: int) -> None:
    assert training_batch(_VILLAGER, town(**{"pending_villagers": 0, **changes})) == queued


def test_the_most_villagers_need_2_readings_that_agree() -> None:
    watch = VillagerWatch()
    for second, villagers in enumerate((50, 59, 95, 59, 23, 23)):
        watch.observe(villagers, float(second))
    assert watch.most == 59


# ---------------------------------------------------------------------------
# A bank nobody uses
# ---------------------------------------------------------------------------

_TARGETS = Allocation({"food": 30, "wood": 20, "gold": 20, "stone": 10})


def _share(kind: str, **banked: int) -> float:
    """The share while no large purchase lies ahead, which would pull villagers too."""
    return for_state(town(age="Imperial Age", **GUARDED, **banked), _TARGETS).share(kind)


@pytest.mark.parametrize(
    ("wood", "less"), [(1000, False), (2000, True), (15700, True)], ids=["some", "much", "full"]
)
def test_a_resource_the_bank_has_much_of_gets_fewer_villagers(wood: int, less: bool) -> None:
    assert (_share("wood", wood=wood) < _TARGETS.share("wood")) is less


def test_what_the_bank_lacks_gets_the_villagers() -> None:
    assert _share("food", wood=15700, food=300) > _TARGETS.share("food")


def test_a_bank_full_of_everything_changes_no_share() -> None:
    full = {"food": 9000, "wood": 9000, "gold": 6000, "stone": 6000}
    assert _share("food", **full) == pytest.approx(_TARGETS.share("food"))


@pytest.mark.parametrize(("bank", "used"), [(900, False), (3000, True)], ids=["some", "much"])
def test_a_large_stock_is_as_urgent_as_growth(bank: int, used: bool) -> None:
    state = town(food=bank, wood=bank, gold=bank, population=135, population_cap=190)
    growing = {option.need for option in plan_for(state, []).options if option.rank is Rank.GROW}
    assert ("use of a large stock" in growing) is used


@pytest.mark.parametrize(
    ("jobs", "share"),
    [
        ({"food": 30, "wood": 20, "gold": 20, "stone": 10}, 0.0),
        ({"food": 0, "wood": 80, "gold": 0, "stone": 0}, 0.75),
        ({}, 0.0),
    ],
    ids=["as wanted", "all on wood", "nobody works"],
)
def test_villagers_at_the_wrong_resource_are_counted(jobs: dict[str, int], share: float) -> None:
    assert misplaced_share(_TARGETS, jobs) == pytest.approx(share)
