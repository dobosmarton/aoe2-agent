"""A belief is doubted at the first contradiction and given up at a later second one."""

from __future__ import annotations

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.policy.beliefs import Beliefs

_BUILDINGS = ("stable", "mill", "castle", "town_center")


def _state(beliefs: Beliefs, name: str) -> str | None:
    belief = beliefs.get(name)
    return None if belief is None else belief.state


@pytest.mark.parametrize("building", _BUILDINGS)
def test_two_contradictions_at_different_moments_lose_any_building(building: str) -> None:
    beliefs = Beliefs()
    beliefs.support(building, 0.0, "seen")
    beliefs.contradict(building, 100.0, "its key selected something else")
    assert _state(beliefs, building) == "doubtful"
    beliefs.contradict(building, 130.0, "its key selected something else")
    assert beliefs.named("lost") == {building}


def test_a_quick_retry_is_the_same_moment() -> None:
    beliefs = Beliefs()
    beliefs.support("stable", 0.0, "seen")
    beliefs.contradict("stable", 100.0, "missed")
    assert beliefs.contradict("stable", 103.0, "missed") is None
    assert _state(beliefs, "stable") == "doubtful"


@pytest.mark.parametrize("contradictions", [1, 2])
def test_new_evidence_restores_a_belief(contradictions: int) -> None:
    beliefs = Beliefs()
    beliefs.support("stable", 0.0, "seen")
    for index in range(contradictions):
        beliefs.contradict("stable", 100.0 + 60 * index, "missed")
    beliefs.support("stable", 300.0, "its key selected it")
    assert _state(beliefs, "stable") == "standing"


def test_a_thing_never_seen_cannot_be_lost() -> None:
    beliefs = Beliefs()
    assert beliefs.contradict("castle", 10.0, "missed") is None
    assert beliefs.get("castle") is None


def _select(ledger: ex.ActionLedger, shown: str | None) -> None:
    ledger.selected_unit = shown
    ledger.selected_at_revision = ledger.input_revision


def test_a_go_to_key_that_selects_another_building_is_evidence(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    _select(ledger, "stable")
    ledger.weigh_selection("stable")
    for _ in range(2):
        clock[0] += 60.0
        _select(ledger, "town_center")
        ledger.weigh_selection("stable")
    assert ledger.beliefs.named("lost") == {"stable"}


def test_an_unread_or_old_selection_is_no_evidence(ledger: ex.ActionLedger) -> None:
    _select(ledger, "stable")
    ledger.weigh_selection("stable")
    _select(ledger, None)
    ledger.weigh_selection("stable")
    _select(ledger, "town_center")
    ledger.note_input()
    ledger.weigh_selection("stable")
    assert ledger.beliefs.named("standing") == {"stable"}


@pytest.mark.parametrize("building", ["stable", "mill", "castle"])
def test_a_lost_building_no_longer_stands(
    ledger: ex.ActionLedger, clock: list[float], building: str
) -> None:
    ex.record_confirmed_buildings([building])
    for _ in range(2):
        clock[0] += 60.0
        _select(ledger, "town_center")
        ledger.weigh_selection(building)
    assert ledger.beliefs.named("lost") == {building}
    assert building not in ex.confirmed_buildings()
    assert ex.ledger_policy_state(ledger).count_of(building) == 0


def _lose(ledger: ex.ActionLedger, clock: list[float], building: str) -> None:
    """Its key selects something else at two moments."""
    for _ in range(2):
        clock[0] += 60.0
        _select(ledger, "town_center")
        ledger.weigh_selection(building)


def _see(clock: list[float], building: str, times: int) -> None:
    for _ in range(times):
        clock[0] += 5.0
        ex.record_observed_buildings([(f"{building}_1", building)])


@pytest.mark.parametrize(("times", "stands"), [(1, False), (5, True)], ids=["once", "often"])
def test_a_lost_building_stands_again_once_seen_often(
    ledger: ex.ActionLedger, clock: list[float], times: int, stands: bool
) -> None:
    ex.record_confirmed_buildings(["stable"])
    _lose(ledger, clock, "stable")
    _see(clock, "stable", times)
    assert ("stable" in ex.confirmed_buildings()) is stands


def test_sightings_do_not_bring_a_building_back_a_second_time(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    ex.record_confirmed_buildings(["stable"])
    _lose(ledger, clock, "stable")
    _see(clock, "stable", 5)
    _lose(ledger, clock, "stable")
    _see(clock, "stable", 20)
    assert "stable" not in ex.confirmed_buildings()


def test_a_new_purchase_restores_what_sightings_no_longer_can(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    ex.record_confirmed_buildings(["stable"])
    _lose(ledger, clock, "stable")
    _see(clock, "stable", 5)
    _lose(ledger, clock, "stable")
    ex.record_confirmed_buildings(["stable"])
    assert "stable" in ex.confirmed_buildings()
