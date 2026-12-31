"""The strategist's facts come from the agent's records and the action catalog."""

from __future__ import annotations

from dataclasses import replace

import pytest
from gameplay_agent.policy.candidates import ATTACK_SIZE
from gameplay_agent.policy.home_guard import soldiers_to_keep
from gameplay_agent.policy.sites import KnownMine
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.policy.upkeep import RepairJob
from gameplay_agent.strategist_brief import strategist_brief

_LATE_DARK_AGE = PolicyState(
    food=411,
    wood=836,
    population=32,
    population_cap=35,
    pending_population=1,
    villagers=31,
    idle_count=7,
    villager_jobs={"food": 6, "wood": 18, "gold": 0, "stone": 0},
    buildings_seen=frozenset({"house", "mill", "lumber_camp", "farm"}),
    building_purchases=frozenset({"house"}),
    pending_buildings=frozenset({"house", "barracks"}),
    visible_classes=frozenset({"villager", "tree", "farm"}),
)


def _brief(state: PolicyState = _LATE_DARK_AGE, failures: tuple[str, ...] = ()) -> str:
    return strategist_brief(state, failures)


def test_villagers_are_shown_with_their_jobs_and_idle_count() -> None:
    assert "Villagers: 31 (food 6, wood 18, gold 0, stone 0, idle 7)." in _brief()


def test_the_next_age_cost_is_shown_against_the_bank() -> None:
    assert "Feudal Age costs 500 food (have 411)." in _brief()


def test_a_met_building_requirement_is_called_met() -> None:
    assert "2 standing (lumber_camp, mill), requirement met." in _brief()


def test_a_short_building_requirement_says_how_many_more() -> None:
    one_building = replace(_LATE_DARK_AGE, buildings_seen=frozenset({"house", "mill"}))
    assert "1 standing (mill), 1 more needed." in _brief(one_building)


def test_a_castle_alone_meets_the_building_requirement() -> None:
    castle_only = replace(_LATE_DARK_AGE, age="Castle Age", buildings_seen=frozenset({"castle"}))
    assert "or a castle alone: 1 standing (castle), requirement met." in _brief(castle_only)


def test_an_unread_resource_is_not_shown_as_zero() -> None:
    food_unread = replace(_LATE_DARK_AGE, known_resources=frozenset({"wood"}))
    assert "Feudal Age costs 500 food (have not read)." in _brief(food_unread)


def test_an_unread_job_count_is_not_shown_as_zero() -> None:
    wood_only = replace(_LATE_DARK_AGE, villager_jobs={"wood": 18})
    assert "food not read, wood 18" in _brief(wood_only)


def test_a_paid_building_is_not_also_listed_as_unpaid() -> None:
    assert "Placed, payment not yet seen: barracks." in _brief()


def test_gold_and_stone_are_not_gathered_in_the_dark_age() -> None:
    assert "Resources the agent gathers in this age: food, wood." in _brief()


def test_a_farm_is_not_natural_food() -> None:
    assert "Natural food in view (sheep, berries, ...): none." in _brief()


def test_a_paid_building_not_yet_seen_finished_is_listed() -> None:
    assert "Paid for, not yet seen finished: house." in _brief()


def test_actions_show_their_cost_and_requirements() -> None:
    assert "- build_farm: 60 wood; needs mill." in _brief()


def test_actions_of_a_later_age_are_left_out() -> None:
    assert "build_blacksmith" not in _brief()


def test_recent_failures_are_passed_on() -> None:
    brief = _brief(failures=("assign_food: no food target with verified bounds",))
    assert "Recent failed actions: assign_food: no food target with verified bounds." in brief


def test_an_unread_villager_count_is_not_guessed() -> None:
    assert "Villagers: count not read." in _brief(PolicyState(villagers=None))


def test_an_unread_population_is_not_guessed() -> None:
    assert "Population: not read." in _brief(PolicyState(population_known=False))


def test_an_unread_age_still_lists_the_dark_age_purchases() -> None:
    unread = PolicyState(age="", age_known=False)
    assert "- build_mill: 100 wood." in strategist_brief(unread, ())


# ---------------------------------------------------------------------------
# What stands in the way
# ---------------------------------------------------------------------------


def test_lost_buildings_are_named() -> None:
    lost = replace(_LATE_DARK_AGE, lost_buildings=frozenset({"stable", "mill"}))
    assert "Buildings lost and not rebuilt: mill, stable." in _brief(lost)


def test_players_out_of_the_game_are_named() -> None:
    out = replace(_LATE_DARK_AGE, players_out=frozenset({"red", "green"}))
    assert "Out of the game, no target any more: green, red." in _brief(out)


@pytest.mark.parametrize(("life", "told"), [(0.4, True), (None, False)], ids=["seen", "unseen"])
def test_a_damaged_building_is_named(life: float | None, told: bool) -> None:
    damaged = replace(_LATE_DARK_AGE, repair=RepairJob("castle", life))
    assert ("Damaged: castle, 40% of its life left." in _brief(damaged)) is told


def test_an_attack_on_the_base_is_told() -> None:
    assert "The base is under attack" in _brief(replace(_LATE_DARK_AGE, posture="attack"))


def test_the_known_mines_are_listed_with_their_state() -> None:
    mines = (
        KnownMine("gold", (0, 0), (0.7, 0.4), 0.17, safe=True, has_camp=False),
        KnownMine("stone", (0, 0), (0.6, 0.4), 0.29, safe=False, has_camp=False),
    )
    brief = _brief(replace(_LATE_DARK_AGE, mines=mines))
    assert "gold at 0.17 (free), stone at 0.29 (enemies near)" in brief


def test_a_mine_that_ends_is_named_so() -> None:
    mine = KnownMine("gold", (0, 0), (0.7, 0.4), 0.17, safe=True, has_camp=True, running_low=True)
    assert "gold at 0.17 (nearly used up)" in _brief(replace(_LATE_DARK_AGE, mines=(mine,)))


def test_a_stock_nobody_uses_is_told() -> None:
    assert "Banked and not used: wood." in _brief(replace(_LATE_DARK_AGE, wood=6000))


def test_a_need_without_a_way_is_told_with_its_reason() -> None:
    brief = strategist_brief(_LATE_DARK_AGE, (), ("gold 500: assign_gold lacks source gold",))
    assert "No action can serve these now: gold 500: assign_gold lacks source gold." in brief


def test_buildings_that_stand_more_than_once_are_counted() -> None:
    castles = replace(
        _LATE_DARK_AGE, buildings_seen=frozenset({"castle", "mill"}), building_counts={"castle": 2}
    )
    assert "Buildings standing: castle x2, mill." in _brief(castles)


# ---------------------------------------------------------------------------
# The next age, and what is still open
# ---------------------------------------------------------------------------

_CASTLE_AGE = replace(
    _LATE_DARK_AGE,
    age="Castle Age",
    population=72,
    population_cap=90,
    villagers=60,
    pending_population=0,
    buildings_seen=frozenset({"barracks", "monastery", "university"}),
)


_FEUDAL_AGE_PAID = replace(_LATE_DARK_AGE, age_up_paid=frozenset({"feudal_age"}))


def test_the_present_age_is_named() -> None:
    assert "Current age: Dark Age." in _brief()


def test_an_age_that_is_paid_is_told() -> None:
    assert "Feudal Age is paid for and under way" in _brief(_FEUDAL_AGE_PAID)


def test_an_age_that_is_paid_shows_no_price() -> None:
    assert "Feudal Age costs" not in _brief(_FEUDAL_AGE_PAID)


@pytest.mark.parametrize(
    ("changes", "verdict"),
    [
        ({}, "not met, so the age waits"),
        ({"population": 78}, "requirement met"),
        ({"buildings_seen": frozenset({"castle"})}, "requirement met"),
    ],
    ids=["12 soldiers", "18 soldiers", "a castle"],
)
def test_the_protection_the_last_age_waits_for_is_told(
    changes: dict[str, object], verdict: str
) -> None:
    lines = _brief(replace(_CASTLE_AGE, **changes)).splitlines()
    protection = next(line for line in lines if line.startswith("It also waits"))
    assert protection.endswith(f": {verdict}.")


def test_no_protection_is_asked_for_before_there_is_an_army() -> None:
    assert "It also waits until" not in _brief(replace(_LATE_DARK_AGE, age="Feudal Age"))


def test_the_soldiers_an_attack_needs_are_told() -> None:
    needed = ATTACK_SIZE + soldiers_to_keep(_CASTLE_AGE)
    assert f"the army needs {needed} soldiers now" in _brief(_CASTLE_AGE)


@pytest.mark.parametrize("action", ["build_barracks", "train_militia"])
@pytest.mark.parametrize(
    ("state", "is_listed"), [(_LATE_DARK_AGE, False), (_CASTLE_AGE, True)], ids=["Dark", "Castle"]
)
def test_the_army_is_an_action_from_its_age_on(
    state: PolicyState, is_listed: bool, action: str
) -> None:
    assert (f"- {action}:" in _brief(state)) is is_listed


@pytest.mark.parametrize("action", ["advance_to_feudal", "advance_to_castle", "research_loom"])
def test_what_was_bought_for_good_is_no_action(action: str) -> None:
    assert f"- {action}:" not in _brief(replace(_CASTLE_AGE, researched=frozenset({"loom"})))


def test_an_age_that_is_paid_is_no_action() -> None:
    paid = replace(_CASTLE_AGE, age_up_paid=frozenset({"imperial_age"}))
    assert "- advance_to_imperial:" not in _brief(paid)
