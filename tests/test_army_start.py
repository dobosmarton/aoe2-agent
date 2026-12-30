"""When the army, the camps at the mines and the scouts may start."""

from __future__ import annotations

import pytest
from gameplay_agent.policy.candidates import Block, blocked_by
from gameplay_agent.policy.catalog import BY_ID

from tests.needs_town import DARK, RAIDERS, choose, goal_of, town

_ARMY_WAITS = Block("age", "Castle Age")


@pytest.mark.parametrize(
    "action", ["build_barracks", "build_stable", "train_militia", "train_spearman"]
)
def test_the_army_waits_for_the_castle_age(action: str) -> None:
    """On 2026-12-30 about 3,000 food went into soldiers of the Feudal Age."""
    feudal = town(age="Feudal Age", buildings_seen=frozenset({"mill"}))
    assert blocked_by(BY_ID[action], feudal) == _ARMY_WAITS


@pytest.mark.parametrize(
    "changes",
    [
        {"posture": "attack", "intruder": RAIDERS, "intruders_area": 40},
        {"posture": "threat", "intruder": RAIDERS, "intruders_area": 100},
    ],
    ids=["an attack", "a large group near"],
)
def test_a_base_in_danger_trains_soldiers_in_any_age(changes: dict[str, object]) -> None:
    feudal = town(age="Feudal Age", **changes)
    assert blocked_by(BY_ID["train_spearman"], feudal) is None


def test_a_scout_near_the_base_does_not_start_the_army() -> None:
    scouted = town(age="Feudal Age", posture="threat", intruder=RAIDERS, intruders_area=20)
    assert blocked_by(BY_ID["train_spearman"], scouted) == _ARMY_WAITS


def test_the_barracks_goes_up_while_the_castle_age_is_researched() -> None:
    paid = town(
        age="Feudal Age",
        age_up_paid=frozenset({"castle_age"}),
        buildings_seen=frozenset({"mill"}),
    )
    assert blocked_by(BY_ID["build_barracks"], paid) is None


def test_a_goal_for_soldiers_brings_the_castle_age() -> None:
    feudal = town(
        age="Feudal Age",
        buildings_seen=frozenset({"mill", "lumber_camp", "mining_camp", "blacksmith", "market"}),
        villagers=40,
        population=45,
    )
    assert choose(feudal, goal_of("military", "20")).action == "advance_to_castle"


def test_no_wood_is_kept_for_a_stable_that_has_to_wait() -> None:
    """In simulated games it kept the wood of the market, and with it the Castle Age."""
    feudal = town(
        age="Feudal Age",
        buildings_seen=frozenset({"mill", "lumber_camp", "mining_camp", "blacksmith"}),
        villagers=40,
        population=45,
        wood=200,
    )
    assert choose(feudal, goal_of("building", "stable")).action == "build_market"


@pytest.mark.parametrize(("age", "waits"), [("Dark Age", True), ("Feudal Age", False)])
def test_a_mining_camp_waits_for_the_age_that_needs_it(age: str, waits: bool) -> None:
    """On 2026-12-30 it took the first 100 wood, and stood empty for 10 minutes."""
    start = town(age=age, buildings_seen=frozenset({"mill"}), building_counts={})
    blocked = blocked_by(BY_ID["build_mining_camp"], start)
    assert (blocked == Block("age", "Feudal Age")) is waits


@pytest.mark.parametrize(("age", "goes"), [("Feudal Age", False), ("Castle Age", True)])
def test_no_soldier_leaves_to_look_around_before_the_castle_age(age: str, goes: bool) -> None:
    state = town(age=age, dark_places=(DARK,), new_soldiers=3)
    assert (blocked_by(BY_ID["scout_dark_area"], state) is None) is goes
