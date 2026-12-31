"""What keeps an economy growing: work near its drop-offs, villagers on what the large
purchases lack, and prices that small purchases don't use up.

Each rule answers a cause of the game lost on 2026-12-29: 25 woodcutters at one lumber
camp, farms that took the wood of the next age, and no castle at minute 36.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from gameplay_agent.policy.allocation import Allocation, for_state
from gameplay_agent.policy.candidates import Block, blocked_by, workers_without_camp
from gameplay_agent.policy.catalog import BY_ID, next_age
from gameplay_agent.policy.income import drop_offs_that_pay_back, new_sources
from gameplay_agent.policy.needs import plan_for
from gameplay_agent.policy.plan import Rank
from gameplay_agent.policy.prices import is_soon_affordable
from gameplay_agent.policy.strong_point import missing_strong_point

from tests.needs_town import BASE, GUARDED, JOBS, RAIDERS, goal_of, town

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gameplay_agent.policy.plan import Option
    from gameplay_agent.policy.state import PolicyState

_SHARES = Allocation({"food": 40, "wood": 30, "gold": 20, "stone": 10})


def _options(state: PolicyState, need: str) -> list[Option]:
    return [option for option in plan_for(state, []).options if option.need == need]


def _ways(state: PolicyState, need: str) -> list[str]:
    return [option.action for option in _options(state, need)]


# ---------------------------------------------------------------------------
# Work near a drop-off
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("woodcutters", "camps", "without"), [(25, 1, 13), (25, 2, 1), (10, 1, 0), (5, 0, 5)]
)
def test_villagers_beyond_the_places_at_camps_walk_far(
    woodcutters: int, camps: int, without: int
) -> None:
    state = town(
        villager_jobs={**JOBS, "wood": woodcutters}, building_counts={"lumber_camp": camps}
    )
    assert workers_without_camp("wood", state) == without


def test_farmers_never_walk_far() -> None:
    assert workers_without_camp("food", town(building_counts={"mill": 0})) == 0


def test_a_camp_is_built_once_the_walks_cost_more_than_it() -> None:
    crowded = town(villager_jobs={**JOBS, "wood": 25}, building_counts={"lumber_camp": 1})
    assert "build_lumber_camp" in drop_offs_that_pay_back(crowded)


def test_a_few_long_walks_are_cheaper_than_a_camp() -> None:
    state = town(villager_jobs={**JOBS, "wood": 14}, building_counts={"lumber_camp": 1})
    assert "build_lumber_camp" not in drop_offs_that_pay_back(state)


def test_an_end_to_long_walks_goes_before_the_goals() -> None:
    crowded = town(villager_jobs={**JOBS, "wood": 25}, building_counts={"lumber_camp": 1})
    ranks = {option.rank for option in _options(crowded, "an end to long walks")}
    assert ranks == {Rank.UNBLOCK}


# ---------------------------------------------------------------------------
# Villagers on what the large purchases lack
# ---------------------------------------------------------------------------


def _on_the_way_to_imperial(**bank: int) -> PolicyState:
    return town(**{**dict.fromkeys(("food", "wood", "gold", "stone"), 900), **bank}, **GUARDED)


def test_villagers_go_to_what_the_next_age_lacks() -> None:
    poor_in_gold = _on_the_way_to_imperial(food=1400, gold=0)
    assert for_state(poor_in_gold, _SHARES).share("gold") > _SHARES.share("gold")


def test_a_small_gap_moves_few_villagers() -> None:
    small, large = (_on_the_way_to_imperial(food=1400, gold=gold) for gold in (790, 100))
    assert for_state(small, _SHARES).share("gold") < for_state(large, _SHARES).share("gold")


def test_no_villager_is_pulled_away_while_the_base_is_in_danger() -> None:
    attacked = town(
        food=1400,
        gold=0,
        population=85,
        posture="attack",
        intruder=RAIDERS,
        minimap_groups=(BASE, RAIDERS),
        **GUARDED,
    )
    assert for_state(attacked, _SHARES).share("gold") == pytest.approx(_SHARES.share("gold"))


# ---------------------------------------------------------------------------
# A base that defends itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("age", "counts", "expected"),
    [
        ("Castle Age", {}, "build_castle"),
        ("Castle Age", {"tower": 2}, "build_castle"),
        ("Castle Age", {"castle": 1}, None),
        ("Feudal Age", {}, None),
    ],
    ids=["none shoots", "only towers shoot", "a castle shoots", "too early"],
)
def test_the_strong_point_a_base_lacks(
    age: str, counts: dict[str, int], expected: str | None
) -> None:
    missing = missing_strong_point(town(age=age, building_counts=counts))
    assert (None if missing is None else missing.id) == expected


def test_a_base_asks_for_a_strong_point_without_an_alarm() -> None:
    assert _ways(town(), "a base that defends itself") == ["build_castle"]


_TO_THE_LAST_AGE = BY_ID["advance_to_imperial"]
_READY_FOR_IT: Mapping[str, object] = {
    "food": 1500,
    "gold": 1500,
    "buildings_seen": frozenset({"mill", "barracks", "monastery", "siege_workshop"}),
}


@pytest.mark.parametrize(
    ("population", "counts", "block"),
    [
        (80, {}, Block("strength")),
        (97, {}, Block("strength")),
        (98, {}, None),
        (80, {"castle": 1}, None),
        (80, {"tower": 2}, Block("strength")),
    ],
    ids=["nothing", "17 soldiers", "18 soldiers", "a castle", "only towers"],
)
def test_the_last_age_waits_for_a_base_that_defends_itself(
    population: int, counts: dict[str, int], block: Block | None
) -> None:
    """On 2026-12-31 it was paid with no soldier, 2.4 minutes before the raid that won."""
    state = town(population=population, building_counts=counts, **_READY_FOR_IT)
    assert blocked_by(_TO_THE_LAST_AGE, state) == block


def test_an_age_before_the_army_waits_for_no_soldiers() -> None:
    feudal = town(age="Feudal Age", population=80, food=1500, gold=1500)
    assert blocked_by(BY_ID["advance_to_castle"], feudal) is None


def test_the_last_age_asks_for_the_soldiers_it_waits_for() -> None:
    state = town(population=80, **_READY_FOR_IT)
    assert "train_militia" in _ways(state, "the next age")


def _stone_share(state: PolicyState) -> float:
    return for_state(state, _SHARES).share("stone")


def test_villagers_go_to_the_stone_a_strong_point_lacks() -> None:
    assert _stone_share(town(stone=0)) > _SHARES.share("stone")


def test_the_next_age_waits_with_its_price_for_the_strong_point() -> None:
    """On 2026-12-30 it left 3 of 47 villagers for the stone of the castle."""
    poor = town(food=100, gold=0, stone=0)
    assert _stone_share(poor) == pytest.approx(_stone_share(town(food=1500, gold=1500, stone=0)))


@pytest.mark.parametrize(
    ("paid", "pulled"), [(frozenset({"castle_age"}), True), (frozenset(), False)]
)
def test_the_stone_is_gathered_from_the_moment_the_age_is_paid(
    paid: frozenset[str], pulled: bool
) -> None:
    feudal = town(age="Feudal Age", food=1500, gold=1500, stone=0, age_up_paid=paid)
    assert (_stone_share(feudal) > _SHARES.share("stone")) is pulled


@pytest.mark.parametrize(
    ("stone", "soon"), [(650, True), (580, True), (150, False)], ids=["there", "near", "far"]
)
def test_a_price_is_near_when_the_income_brings_it_within_moments(stone: int, soon: bool) -> None:
    state = town(stone=stone, villager_jobs={**JOBS, "stone": 5})
    assert is_soon_affordable(BY_ID["build_castle"], state) is soon


def test_a_price_nobody_gathers_for_is_far() -> None:
    state = town(stone=600, villager_jobs={**JOBS, "stone": 0})
    assert not is_soon_affordable(BY_ID["build_castle"], state)


@pytest.mark.parametrize(
    ("age", "following"),
    [("Feudal Age", "Castle Age"), ("Imperial Age", "Imperial Age"), ("Unknown", "Unknown")],
)
def test_the_age_that_follows(age: str, following: str) -> None:
    assert next_age(age) == following


# ---------------------------------------------------------------------------
# Prices that small purchases don't use up
# ---------------------------------------------------------------------------


def test_what_a_saved_purchase_lacks() -> None:
    state = town(food=1000, wood=100, saved_resources={"food": 800, "wood": 175})
    assert state.lacking == {"wood"}


def _first_idle_way(state: PolicyState) -> str:
    return _ways(state, "work for idle villagers")[0]


def test_an_idle_villager_cuts_wood_before_it_builds_a_farm_with_the_saved_wood() -> None:
    state = town(
        idle_present=True,
        wood=100,
        saved_resources={"wood": 175},
        visible_classes=frozenset({"villager", "tree"}),
        allocation=Allocation({"food": 90, "wood": 10}),
        **GUARDED,
    )
    assert _first_idle_way(state) == "assign_wood"


@pytest.mark.parametrize(
    ("in_view", "farm"), [({"tree"}, True), ({"tree", "berry_bush"}, False)], ids=["gone", "left"]
)
def test_a_villager_leaves_other_work_for_a_farm_once_natural_food_is_gone(
    in_view: set[str], farm: bool
) -> None:
    short_of_farmers = town(
        villager_jobs={**JOBS, "food": 5}, visible_classes=frozenset({"villager", *in_view})
    )
    assert bool(new_sources("food", short_of_farmers)) is farm


def test_an_urgent_purchase_that_failed_keeps_its_price() -> None:
    no_room = town(population=140, suppressed_actions=frozenset({"build_house"}))
    kept = [saving.action for saving in plan_for(no_room, []).savings]
    assert "build_house" in kept


def test_a_goal_that_failed_keeps_no_price() -> None:
    state = town(suppressed_actions=frozenset({"research_forging"}), **GUARDED)
    plan = plan_for(state, [goal_of("research", "forging")])
    assert "research_forging" not in [saving.action for saving in plan.savings]


# ---------------------------------------------------------------------------
# Every Town Center trains
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("in_training", "homes", "trains"), [(0, 1, True), (1, 1, False), (1, 2, True), (2, 2, False)]
)
def test_each_town_center_trains_after_a_loss(in_training: int, homes: int, trains: bool) -> None:
    state = town(
        villagers=20,
        most_villagers=80,
        pending_villagers=in_training,
        building_counts={"town_center": homes, "lumber_camp": 2, "tower": 1},
    )
    urgent = [option for option in _options(state, "villagers") if option.rank is Rank.UNBLOCK]
    assert bool(urgent) is trains
