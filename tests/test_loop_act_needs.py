"""The act loop with the needs decider in charge."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.config import Config, config
from gameplay_agent.loops import act
from gameplay_agent.policy.allocation import Allocation
from gameplay_agent.policy.plan import Option, Rank

from tests.act_fakes import FixedAdvisor, SilentAdvisor, act_context, idle_frame
from tests.factories import make_entity as _ent
from tests.loop_fakes import FakeActuator

if TYPE_CHECKING:
    from pathlib import Path

    from gameplay_agent.loops.snapshot import Perception


@pytest.fixture(autouse=True)
def _needs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "decider", "needs")
    ex.reset_build_gates()


def _played(
    tmp_path: Path, advisor: FixedAdvisor, frame: Perception
) -> tuple[list[dict[str, object]], FixedAdvisor]:
    actuator = FakeActuator()
    asyncio.run(act.act_once(act_context(tmp_path, actuator), advisor, frame, tick=1))
    return actuator.actions, advisor


def _with_world(frame: Perception, **changes: object) -> Perception:
    assert frame.world is not None
    return replace(frame, world=replace(frame.world, **changes))


def _two_ways_for_an_idle_villager() -> Perception:
    """Two villagers' worth of work: food and wood are both in view and wanted."""
    frame = _with_world(idle_frame(), food=20, wood=20)
    return replace(frame, entities=(*frame.entities, _ent("tree", (200.0, 100.0))))


def test_an_urgent_need_is_served(tmp_path: Path) -> None:
    actions, _ = _played(tmp_path, FixedAdvisor(action="wait"), idle_frame())
    assert [action["type"] for action in actions] == ["assign_idle"]


def test_one_urgent_way_is_taken_without_a_question(tmp_path: Path) -> None:
    full = _with_world(idle_frame(), population=30, idle_present=False)
    frame = replace(full, entities=(*full.entities, _ent("villager", (300.0, 100.0))))
    actions, advisor = _played(tmp_path, FixedAdvisor(action="wait"), frame)
    assert ([action["type"] for action in actions], advisor.requests) == (["build"], [])


def _full_town() -> Perception:
    """No room is left, and a house is the only way to more."""
    full = _with_world(idle_frame(), population=30, idle_present=False)
    return replace(full, entities=(*full.entities, _ent("villager", (300.0, 100.0))))


def test_an_action_held_after_the_frame_was_made_is_not_ordered(tmp_path: Path) -> None:
    ledger = ex.current_ledger()
    actuator = FakeActuator()
    frame = replace(_full_town(), input_revision=ledger.input_revision)
    ledger.defer_action("build_house", 5.0, "no builder in view")
    ctx = act_context(tmp_path, actuator, ledger)
    asyncio.run(act.act_once(ctx, SilentAdvisor(), frame, tick=1))
    assert "build" not in [action["type"] for action in actuator.actions]


@pytest.mark.parametrize(
    ("rank", "longest"), [(Rank.SURVIVE, 15.0), (Rank.UNBLOCK, 15.0), (Rank.GOALS, 240.0)]
)
def test_only_the_way_to_an_urgent_need_is_tried_again_soon(rank: Rank, longest: float) -> None:
    option = Option("build_house", "room", rank, weight=1.0, place=0)
    assert act.longest_hold(option) == longest


def test_the_executor_learns_what_too_few_villagers_gather(tmp_path: Path) -> None:
    """On 2026-12-31 it never did, and farmers were taken to build."""
    ledger = ex.current_ledger()
    ctx = act_context(tmp_path, FakeActuator(), ledger)
    ctx.goal_manager.set_allocation(Allocation({"food": 10, "wood": 10}))
    frame = _with_world(_full_town(), villager_jobs={"food": 2, "wood": 18, "gold": 0, "stone": 0})
    asyncio.run(act.act_once(ctx, FixedAdvisor(action="wait"), frame, tick=1))
    assert ledger.short_resources == {"food"}


def test_the_strategist_keeps_its_allocation(tmp_path: Path) -> None:
    """A sure advisor would replace it with the default mix of the age."""
    ctx = act_context(tmp_path, FakeActuator(), ex.current_ledger())
    asked_for = Allocation({"food": 10, "wood": 10})
    ctx.goal_manager.set_allocation(asked_for)
    frame = _two_ways_for_an_idle_villager()
    asyncio.run(act.act_once(ctx, FixedAdvisor(action="assign_food"), frame, tick=1))
    assert ctx.goal_manager.allocation == asked_for


def test_the_advisor_is_asked_only_about_ways_to_a_need(tmp_path: Path) -> None:
    advisor = FixedAdvisor(action="wait")
    _played(tmp_path, advisor, _two_ways_for_an_idle_villager())
    assert advisor.requests
    for request in advisor.requests:
        assert request.plan is not None
        serving = {option.action for option in request.plan.options}
        assert {candidate.id for candidate in request.candidates} <= serving | {"wait"}


def test_a_silent_advisor_does_not_stop_the_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "policy_timeout", 0.05)
    started = time.monotonic()
    actions, _ = _played(tmp_path, SilentAdvisor(), _two_ways_for_an_idle_villager())
    assert [action["type"] for action in actions] == ["assign_idle"]
    assert time.monotonic() - started < 2.0


@pytest.mark.parametrize(
    ("value", "decider"), [(None, "needs"), ("", "needs"), ("ladder", "ladder"), ("Needs", "needs")]
)
def test_the_decider_is_a_setting(
    monkeypatch: pytest.MonkeyPatch, value: str | None, decider: str
) -> None:
    monkeypatch.delenv("AOE2_DECIDER", raising=False)
    if value is not None:
        monkeypatch.setenv("AOE2_DECIDER", value)
    assert Config.from_env().decider == decider


def test_an_unknown_decider_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AOE2_DECIDER", "dice")
    with pytest.raises(ValueError, match="AOE2_DECIDER"):
        Config.from_env()
