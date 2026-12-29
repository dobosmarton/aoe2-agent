"""A recorded decision reads back as it was, and is made the same way again."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.decision_log import DecisionLog, as_json, log_of_run, read_decisions
from gameplay_agent.decision_replay import differences, explanation, nearest, replay
from gameplay_agent.loops import act
from gameplay_agent.players import AttackOrder, DarkPlace
from gameplay_agent.policy.arbiter import Arbiter
from gameplay_agent.policy.army import ArmyReading
from gameplay_agent.policy.civilization import civilization_named
from gameplay_agent.policy.decide import decide
from gameplay_agent.policy.frontline import GuardPost
from gameplay_agent.policy.sites import KnownMine
from gameplay_agent.policy.upkeep import RepairJob

from tests.act_fakes import SilentAdvisor, act_context, idle_frame
from tests.needs_town import BASE, DARK, RAIDERS, RED, goal_of, town

if TYPE_CHECKING:
    from pathlib import Path

    from gameplay_agent.policy.state import PolicyState

_GOALS = (goal_of("unit", "knight 40"), goal_of("enemy", "red", 7))
_MINE = KnownMine("gold", (2700, 1700), (0.7, 0.3), 0.15, safe=True, has_camp=False)
# A state with a value in every kind of field a game fills.
_FULL = town(
    minimap_groups=(BASE, RED),
    raiders=(RAIDERS,),
    intruder=RAIDERS,
    enemy_buildings=(RED,),
    dark_places=(DARK,),
    search_places=(DarkPlace((1, 2), (0.1, 0.9)),),
    mines=(_MINE,),
    guard_post=GuardPost((3, 4), (0.5, 0.5)),
    repair=RepairJob("castle", 0.4),
    last_attack=AttackOrder("red", 900.0, 200),
    army=ArmyReading(idle=True, at=990.0, soldiers=12),
    enemy_peaks={"red": 300},
    players_out=frozenset({"green"}),
    lost_buildings=frozenset({"stable"}),
    building_counts={"mill": 2},
    units_bought={"knight": 12},
    civilization=civilization_named("Magyars"),
    seconds_since_bell=700.0,
    posture="attack",
)


def _recorded(tmp_path: Path, *states: PolicyState) -> Path:
    """A decision log of `states`, a minute apart, with one arbiter for all."""
    arbiter = Arbiter()
    decisions = DecisionLog(tmp_path / "states/game.jsonl")
    for minute, state in enumerate(states):
        now = 1000.0 + 60 * minute
        remembered = decisions.snapshot(arbiter)
        decided = decide(state, _GOALS, arbiter, now, {"build_house": 0.4})
        decisions.write(
            now=now,
            state=state,
            goals=_GOALS,
            probabilities={"build_house": 0.4},
            remembered=remembered,
            decided=decided,
        )
        if decided.option is not None:
            arbiter.record_attempt(decided.option, now)
    decisions.close()
    return decisions.path


@pytest.mark.parametrize("state", [town(), _FULL], ids=["plain", "full"])
def test_a_state_reads_back_as_it_was(tmp_path: Path, state: PolicyState) -> None:
    (record,) = read_decisions(_recorded(tmp_path, state))
    assert record.state == state


def test_goals_and_probabilities_read_back(tmp_path: Path) -> None:
    (record,) = read_decisions(_recorded(tmp_path, town()))
    assert (record.goals, dict(record.probabilities)) == (_GOALS, {"build_house": 0.4})


def test_what_the_arbiter_remembered_before_the_choice_reads_back(tmp_path: Path) -> None:
    first, second = read_decisions(_recorded(tmp_path, town(), town()))
    assert (first.arbiter, second.arbiter == Arbiter()) == (Arbiter(), False)


def test_the_same_code_decides_the_same(tmp_path: Path) -> None:
    states = (town(), _FULL, town(gold=20), town(population=139), town(idle_present=True))
    replayed = list(replay(read_decisions(_recorded(tmp_path, *states))))
    assert differences(replayed) == ["5 decisions, 0 changed"]


def test_asking_twice_gives_one_answer(tmp_path: Path) -> None:
    records = list(read_decisions(_recorded(tmp_path, town(), town())))
    first, second = list(replay(records)), list(replay(records))
    assert [each.after for each in first] == [each.after for each in second]


def test_a_decision_the_code_no_longer_makes_is_listed(tmp_path: Path) -> None:
    path = _recorded(tmp_path, town())
    path.write_text(path.read_text().replace('"action":"', '"action":"old_', 1))
    summary, kind, change = differences(list(replay(read_decisions(path))))
    assert (summary, "old_" in kind, "old_" in change) == ("1 decisions, 1 changed", True, True)


def test_an_older_line_reads_with_defaults_for_what_it_lacks(tmp_path: Path) -> None:
    path = _recorded(tmp_path, town())
    line = json.loads(path.read_text())
    line["state"]["a_field_that_is_gone"] = 1
    del line["state"]["wood"]
    path.write_text(json.dumps(line) + "\n")
    (record,) = read_decisions(path)
    assert record.state == replace(town(), wood=0)


def test_a_line_cut_off_is_left_out(tmp_path: Path) -> None:
    path = _recorded(tmp_path, town(), town())
    path.write_text(path.read_text()[:-20])
    assert len(list(read_decisions(path))) == 1


def test_infinite_seconds_can_be_written() -> None:
    assert as_json((math.inf, -math.inf)) == ["Infinity", "-Infinity"]


def test_something_unknown_is_refused() -> None:
    with pytest.raises(TypeError, match="object"):
        as_json(object())


def test_a_log_that_cannot_be_written_does_not_stop_the_game(tmp_path: Path) -> None:
    (tmp_path / "states").write_text("a file where the folder should be")
    assert not _recorded(tmp_path, town(), town()).exists()


def test_the_decisions_of_a_run_have_its_name(tmp_path: Path) -> None:
    decisions = log_of_run(tmp_path / "runs/2026-12-28T12-15-55Z.jsonl")
    assert decisions.path == tmp_path / "states/2026-12-28T12-15-55Z.jsonl"


def test_the_explanation_names_the_options_and_the_goals(tmp_path: Path) -> None:
    replayed = list(replay(read_decisions(_recorded(tmp_path, town(), _FULL))))
    text = "\n".join(explanation(nearest(replayed, 0.9)))
    assert all(part in text for part in ("Minute 1.0", "knight 40", "## Options", "SURVIVE"))


def test_the_game_records_what_it_decides(tmp_path: Path) -> None:
    ledger = ex.current_ledger()
    decisions = DecisionLog(tmp_path / "states/game.jsonl")
    ctx = replace(act_context(tmp_path, ledger=ledger), decisions=decisions)
    frame = replace(idle_frame(), input_revision=ledger.input_revision)
    asyncio.run(act.act_once(ctx, SilentAdvisor(), frame, tick=1))
    (each,) = replay(read_decisions(decisions.path))
    assert (each.changed, each.record.need) == (False, "work for idle villagers")
