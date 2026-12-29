"""The measures of a game, from the events of its run log."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from gameplay_agent.game_report import (
    ActDecided,
    ActionOutcome,
    BeliefChanged,
    GameReport,
    HudReading,
    Loss,
    OrderEnded,
    PostureChanged,
    Timed,
    read_log,
    report_on,
    rows,
)

if TYPE_CHECKING:
    from pathlib import Path

    from gameplay_agent.policy.beliefs import BeliefState


def _minute_of(hud: HudReading) -> GameReport:
    """One minute in which every reading, each 10 s, shows `hud`."""
    return report_on(Timed(step / 6, hud) for step in range(7))


def _after(*outcomes: tuple[str, str]) -> GameReport:
    return report_on(
        Timed(0.0, ActionOutcome(action=action, status=status)) for action, status in outcomes
    )


def _belief(minute: float, name: str, state: BeliefState) -> Timed:
    return Timed(minute, BeliefChanged(name=name, state=state))


def test_idle_villagers_add_up() -> None:
    assert _minute_of(HudReading(idle_count=3)).idle_villager_minutes == pytest.approx(3.0)


def test_soldiers_are_the_population_without_villagers() -> None:
    assert _minute_of(HudReading(population="20/25", villagers=15)).peak_army == 5


@pytest.mark.parametrize(
    ("population", "minutes"),
    [("20/20", 1.0), ("19/20", 0.0), ("200/200", 0.0), ("2O/20", 0.0)],
    ids=["full", "room left", "at the game's limit", "misread"],
)
def test_time_without_room(population: str, minutes: float) -> None:
    report = _minute_of(HudReading(population=population))
    assert report.housed_minutes == pytest.approx(minutes)


def _with_gold_income(rates: list[int]) -> GameReport:
    """A game whose gold rises by each of `rates` a minute, for 5 minutes each."""
    per_minute = [rate for rate in rates for _ in range(5)]
    banked = [
        Timed(m + 0.9, HudReading(gold=sum(per_minute[: m + 1]))) for m in range(len(per_minute))
    ]
    return report_on(
        [Timed(0.0, HudReading(gold=0)), *banked, Timed(5.0 * len(rates), HudReading())]
    )


@pytest.mark.parametrize(
    ("rates", "weak_from"),
    [([0, 10, 150, 150, 20, 0], [20, 25]), ([0, 150, 150], []), ([0, 10, 10], [])],
    ids=["fell off", "stayed strong", "never strong"],
)
def test_weak_gold_income_counts_only_after_a_strong_one(
    rates: list[int], weak_from: list[int]
) -> None:
    assert _with_gold_income(rates).weak_gold == weak_from


def test_only_failures_in_a_row_count() -> None:
    fail, buy = ("train_knight", "failed"), ("train_knight", "purchased")
    other = ("build_house", "confirmed")
    assert _after(fail, fail, buy, fail, other, fail, fail).failure_runs == {"train_knight": 3}


def test_blacksmith_upgrades_are_told_from_other_research() -> None:
    report = _after(("research_forging", "purchased"), ("research_loom", "purchased"))
    assert report.blacksmith_upgrades == 1


def test_a_lost_building_shows_when_it_came_back() -> None:
    report = report_on(
        [
            _belief(10, "stable", "lost"),
            _belief(12, "stable", "standing"),
            _belief(20, "mill", "lost"),
        ]
    )
    assert report.losses == [Loss("stable", 10, back_after=2), Loss("mill", 20)]


def test_only_attacks_are_alarms() -> None:
    changes = [
        Timed(5.0, PostureChanged(posture="threat")),
        Timed(6.0, PostureChanged(posture="attack")),
    ]
    assert report_on(changes).alarms == [6.0]


def _write_log(path: Path, *events: dict[str, object], cut_off: str = "") -> Path:
    path.write_text("".join(f"{json.dumps(event)}\n" for event in events) + cut_off)
    return path


def test_a_log_is_read_past_the_events_the_report_ignores(tmp_path: Path) -> None:
    log = _write_log(
        tmp_path / "game.jsonl",
        {"event": "game_loop_start", "timestamp": "2026-12-27T12:00:00Z"},
        {"event": "ownership_classified", "timestamp": "2026-12-27T12:00:01Z"},
        {"event": "ocr_readings", "population": "4/5", "timestamp": "2026-12-27T12:02:00Z"},
    )
    assert list(read_log(log)) == [Timed(2.0, HudReading(population="4/5"))]


def test_a_line_cut_off_by_a_stopped_agent_is_left_out(tmp_path: Path) -> None:
    log = _write_log(
        tmp_path / "game.jsonl",
        {"event": "game_loop_start", "timestamp": "2026-12-27T12:00:00Z"},
        cut_off='{"event": "ocr_readings", "popul',
    )
    assert list(read_log(log)) == []


def test_a_game_without_events_still_has_every_row() -> None:
    assert dict(rows(report_on([])))["Buildings lost"] == "none"


def test_an_order_lasts_from_the_decision_to_its_end() -> None:
    report = report_on(
        [
            Timed(0.0, ActDecided(action="build_house", state_age_ms=400)),
            Timed(0.1, OrderEnded()),
            Timed(0.9, ActDecided(action="queue_villager", state_age_ms=400)),
            Timed(1.0, HudReading()),
        ]
    )
    assert dict(rows(report))["Time per order"] == "6.0 s, 1 in 10 over 6.0 s"
