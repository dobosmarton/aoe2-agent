"""The agent reads whether soldiers are idle, and offers an attack only while some are.

Game 17 sent its army once, found no idle soldier a minute later, and never looked
again: for 18 minutes the army stood at red's ruins while red still showed.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.players import AttackOrder, PlayerGroup
from gameplay_agent.policy.army import ArmyReading
from gameplay_agent.policy.candidates import candidate_by_id
from gameplay_agent.policy.reading import (
    ARMY_READING_SECONDS,
    READ_ARMY,
    READ_ARMY_CANDIDATE,
    READ_UNIQUE_UNIT_CANDIDATE,
    army_reading_due,
    due_reading,
)
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.strategist_brief import strategist_brief

from tests.army_frames import ArmyGame, play
from tests.jev_state import as_mapping, jev_game

if TYPE_CHECKING:
    from gameplay_agent.game_profile import PlayerColor

_NOW = 1000.0


def _group(color: PlayerColor, area: int, place: tuple[float, float]) -> PlayerGroup:
    return PlayerGroup(color, (0, 0), area, place)


_BASE = _group("blue", 900, (0.2, 0.2))
_RED = _group("red", 48, (0.6, 0.2))


def _army(**changes: object) -> PolicyState:
    """Game 17's stall: 101 soldiers away, red at 48 of the 136 pixels it covered."""
    state = PolicyState(
        age="Castle Age",
        population=200,
        population_cap=200,
        villagers=99,
        minimap_groups=(_BASE, _RED),
        enemy_peaks={"red": 136},
        soldiers_since_departure=0,
        captured_at=_NOW,
    )
    return replace(state, **changes)


def _read(seconds_ago: float, *, idle: bool) -> ArmyReading:
    return ArmyReading(idle=idle, at=_NOW - seconds_ago, soldiers=60 if idle else 0)


# ---------------------------------------------------------------------------
# When the army is read
# ---------------------------------------------------------------------------


def test_an_army_never_read_is_read() -> None:
    assert army_reading_due(_army())


def test_an_army_is_not_read_before_an_enemy_shows() -> None:
    unseen = _army(minimap_groups=(_BASE,), enemy_peaks={}, soldiers_since_departure=None)
    assert not army_reading_due(unseen)


def test_an_army_that_is_all_free_is_not_read() -> None:
    assert not army_reading_due(_army(soldiers_since_departure=None))


@pytest.mark.parametrize(("raid_ago", "due"), [(30.0, True), (600.0, False)])
def test_an_army_is_read_while_a_large_raid_keeps_it_at_home(raid_ago: float, due: bool) -> None:
    raider = _group("cyan", 20, (0.25, 0.2))
    state = _army(soldiers_since_departure=None, intruder=raider, seconds_since_large_raid=raid_ago)
    assert army_reading_due(state) is due


def test_no_army_is_not_read() -> None:
    assert not army_reading_due(_army(villagers=200))


def test_idle_soldiers_are_not_read_again() -> None:
    assert not army_reading_due(_army(army=_read(600, idle=True)))


def test_an_army_with_a_few_idle_soldiers_is_read_again_after_a_while() -> None:
    few = replace(_read(ARMY_READING_SECONDS, idle=True), soldiers=5)
    assert army_reading_due(_army(army=few))


def test_a_busy_army_is_read_again_after_a_while() -> None:
    assert army_reading_due(_army(army=_read(ARMY_READING_SECONDS, idle=False)))


def test_a_busy_army_just_read_is_not_read_again() -> None:
    assert not army_reading_due(_army(army=_read(ARMY_READING_SECONDS - 1, idle=False)))


@pytest.mark.parametrize(("seconds_ago", "due"), [(5, False), (10, True)])
def test_a_busy_army_is_read_again_soon_while_the_base_is_in_danger(
    seconds_ago: float, due: bool
) -> None:
    raiders = _group("red", 100, (0.25, 0.2))
    attacked = _army(posture="attack", intruder=raiders, army=_read(seconds_ago, idle=False))
    assert army_reading_due(attacked) is due


def test_a_failed_reading_waits() -> None:
    assert not army_reading_due(_army(suppressed_actions=frozenset({READ_ARMY})))


def test_the_army_reading_is_the_reading_due() -> None:
    assert due_reading(_army()) is READ_ARMY_CANDIDATE


def test_the_unique_unit_is_read_first() -> None:
    castle = _army(age="Castle Age", buildings_seen=frozenset({"castle"}))
    assert due_reading(castle) is READ_UNIQUE_UNIT_CANDIDATE


# ---------------------------------------------------------------------------
# Reading it
# ---------------------------------------------------------------------------


def _reading(monkeypatch: pytest.MonkeyPatch, game: ArmyGame) -> ex.ActionResult:
    play(monkeypatch, game)
    monkeypatch.setattr(ex, "_now", lambda: _NOW)
    return asyncio.run(ex._handle_read_army({}, READ_ARMY))


def test_idle_soldiers_are_read_as_idle(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _reading(monkeypatch, ArmyGame(idle_groups=1))
    assert ledger.army.idle


def test_an_army_with_no_idle_soldier_is_read_as_busy(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _reading(monkeypatch, ArmyGame(idle_groups=0))
    assert ledger.army == ArmyReading(idle=False, at=_NOW)


@pytest.mark.usefixtures("ledger")
def test_reading_the_army_presses_one_key_and_clicks_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = ArmyGame(idle_groups=1)
    _reading(monkeypatch, game)
    assert (game.keys, game.clicks) == (["ctrl+,"], [])


def test_an_army_that_cannot_be_read_waits(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    monkeypatch.setattr(ex, "_preview_capture_fn", None)
    _ = asyncio.run(ex._handle_read_army({}, READ_ARMY))
    assert READ_ARMY in ledger.retry_after


# ---------------------------------------------------------------------------
# What it changes
# ---------------------------------------------------------------------------


def test_idle_soldiers_may_attack() -> None:
    assert candidate_by_id("attack_red", _army(army=_read(5, idle=True))) is not None


def test_a_busy_army_may_not_attack() -> None:
    assert candidate_by_id("attack_red", _army(army=_read(5, idle=False))) is None


_SENT = AttackOrder("red", _NOW - 240, 136)


def test_the_attack_says_how_big_the_enemy_was_when_last_attacked() -> None:
    candidate = candidate_by_id("attack_red", _army(army=_read(5, idle=True), last_attack=_SENT))
    assert candidate is not None
    assert candidate.description.endswith(
        "The army was last sent against it 240 s ago, when it covered 136 minimap pixels."
    )


def test_the_brief_says_the_soldiers_are_idle_again() -> None:
    brief = strategist_brief(_army(army=_read(5, idle=True), last_attack=_SENT), [])
    assert "Soldiers are idle (checked 5 s ago)." in brief


def test_the_brief_says_how_big_the_enemy_was_when_last_attacked() -> None:
    brief = strategist_brief(_army(army=_read(5, idle=True), last_attack=_SENT), [])
    assert "last sent against red 240 s ago, when red covered 136 minimap pixels" in brief


def test_jev_sees_whether_soldiers_are_idle_and_when_that_was_read() -> None:
    army = as_mapping(jev_game(_army(army=_read(5, idle=True), last_attack=_SENT))["army"])
    assert (army["idle_soldiers"], army["idle_checked_seconds_ago"]) == (True, 5)
