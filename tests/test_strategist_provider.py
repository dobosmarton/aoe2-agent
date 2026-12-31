"""StrategistProvider.generate_goals perception source (T-203).

The game loop owns the per-turn HUD OCR; the strategist consumes the passed-in
reading and only self-OCRs on the standalone/eval path (readings=None).
"""

from __future__ import annotations

import asyncio
import contextlib
import time

import pytest
from gameplay_agent.memory import GameState
from gameplay_agent.policy.candidates import ATTACK_SIZE
from gameplay_agent.policy.home_guard import GUARD_PER_ENEMY
from gameplay_agent.policy.state import LARGE_RAID_GUARD
from gameplay_agent.providers import strategist as strat_mod
from gameplay_agent.providers.strategist import (
    StrategistGoal,
    StrategistProvider,
    StrategistResponse,
    VillagerTargets,
    as_allocation,
    get_default_goals,
)
from pydantic import ValidationError


class _RecordingApi:
    """Stands in for _call_api: records prompts, returns an empty goal set."""

    def __init__(self) -> None:
        self.contents: list[list[dict]] = []

    async def __call__(self, content: list[dict]) -> StrategistResponse:
        self.contents.append(content)
        return StrategistResponse(reasoning="r", goals=[])


@pytest.fixture
def api() -> _RecordingApi:
    return _RecordingApi()


@pytest.fixture
def provider(api: _RecordingApi, monkeypatch: pytest.MonkeyPatch) -> StrategistProvider:
    p = StrategistProvider(model="test-model")
    monkeypatch.setattr(p, "_call_api", api)
    return p


def _forbid_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fail(_screenshot: bytes) -> tuple[dict, None]:
        raise AssertionError("strategist must not re-OCR the frame")

    monkeypatch.setattr(strat_mod, "read_hud_readings", _fail)


def _prompt_text(api: _RecordingApi) -> str:
    return str(api.contents[0][0]["text"])


def test_passed_readings_skip_ocr(
    provider: StrategistProvider, api: _RecordingApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_ocr(monkeypatch)
    _goals, readings = asyncio.run(
        provider.generate_goals(GameState(), "", "", turn=1, readings={"food": 42})
    )
    assert readings == {"food": 42}
    assert "Food=42" in _prompt_text(api)


def test_empty_readings_mean_bad_frame_not_reocr(
    provider: StrategistProvider, api: _RecordingApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_ocr(monkeypatch)
    asyncio.run(provider.generate_goals(GameState(), "", "", turn=1, readings={}))
    assert "Food=200" in _prompt_text(api)  # game_state fallback fills the gaps


def test_no_readings_self_ocr_eval_path(
    provider: StrategistProvider, api: _RecordingApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_calls: list[bytes] = []

    async def _ocr(screenshot: bytes) -> tuple[dict, None]:
        ocr_calls.append(screenshot)
        return {"food": 7}, None

    monkeypatch.setattr(strat_mod, "read_hud_readings", _ocr)
    _goals, readings = asyncio.run(
        provider.generate_goals(GameState(), "", "", turn=1, screenshot_bytes=b"png")
    )
    assert ocr_calls == [b"png"]
    assert readings == {"food": 7}


# ---------------------------------------------------------------------------
# as_allocation — the fixed-key model back into the policy tier's Allocation
# ---------------------------------------------------------------------------
#
# `allocation` was a dict[str, int] until 2026-08-20, which 400'd every OpenAI
# call (an open object has no `properties`). A fixed-key model can never be
# empty, so the all-zero answer must still route to the seeded per-age mix.


def test_an_all_zero_target_falls_back_to_the_seeded_mix() -> None:
    """The model says nothing by leaving every field at 0."""
    assert as_allocation(VillagerTargets()) is None


def test_a_declared_target_becomes_an_allocation() -> None:
    targets = VillagerTargets(food=6, wood=4)
    assert as_allocation(targets).targets == {"food": 6, "wood": 4}


def test_a_zero_resource_is_left_out_rather_than_targeted_at_zero() -> None:
    """`share()` divides by the total, so a 0 entry would only add noise."""
    assert "stone" not in as_allocation(VillagerTargets(food=6)).targets


# ---------------------------------------------------------------------------
# Planning inputs and cadence
# ---------------------------------------------------------------------------


def test_the_brief_reaches_the_prompt(provider: StrategistProvider, api: _RecordingApi) -> None:
    brief = "## Next age\nFeudal Age costs 500 food (have 411)."
    asyncio.run(provider.generate_goals(GameState(), "", "", turn=1, readings={}, brief=brief))
    assert brief in _prompt_text(api)


def test_the_prompt_names_the_age_only_in_the_brief(
    provider: StrategistProvider, api: _RecordingApi
) -> None:
    """The HUD names the next age while it is researched, and the brief the present one."""
    readings = {"age": "Castle Age"}
    brief = "Current age: Feudal Age."
    asyncio.run(
        provider.generate_goals(GameState(), "", "", turn=1, readings=readings, brief=brief)
    )
    assert "Castle Age" not in _prompt_text(api)


def test_an_alarm_asks_for_what_the_defence_lacks(
    provider: StrategistProvider, api: _RecordingApi
) -> None:
    """The defence comes before the goals, so none of them has to ask for it."""
    asyncio.run(provider.generate_goals(GameState(), "", "", turn=1, readings={}, alarm=True))
    assert "The agent defends it before any goal." in _prompt_text(api)


def test_a_goal_metric_the_agent_cannot_measure_is_refused() -> None:
    with pytest.raises(ValidationError):
        StrategistGoal(name="Farms", type="local", metric="farm", target="8", priority=9)


def _planned(provider: StrategistProvider) -> StrategistProvider:
    asyncio.run(provider.generate_goals(GameState(), "", "", turn=1, readings={}))
    return provider


def _failed_after_planning(
    provider: StrategistProvider, monkeypatch: pytest.MonkeyPatch
) -> StrategistProvider:
    planned = _planned(provider)
    monkeypatch.setattr(planned, "_call_api", _failing_api)
    with contextlib.suppress(RuntimeError):
        asyncio.run(planned.generate_goals(GameState(), "", "", turn=2, readings={}))
    return planned


async def _failing_api(_content: list[dict]) -> StrategistResponse:
    raise RuntimeError("model unavailable")


def _seconds_from_now(seconds: float) -> float:
    return time.monotonic() + seconds


def test_goals_are_not_replanned_within_the_period(provider: StrategistProvider) -> None:
    planned = _planned(provider)
    assert not planned.should_run(age="Dark Age", now=_seconds_from_now(5))


def test_goals_are_replanned_after_the_period(provider: StrategistProvider) -> None:
    planned = _planned(provider)
    assert planned.should_run(age="Dark Age", now=_seconds_from_now(planned.period_seconds))


def test_a_new_age_replans_at_once(provider: StrategistProvider) -> None:
    planned = _planned(provider)
    assert planned.should_run(age="Feudal Age", now=_seconds_from_now(1))


def test_an_alarm_replans_at_once(provider: StrategistProvider) -> None:
    planned = _planned(provider)
    assert planned.should_run(alarm=True, age="Dark Age", now=_seconds_from_now(1))


def test_a_lasting_alarm_waits_for_its_cooldown(provider: StrategistProvider) -> None:
    planned = _planned(provider)
    asyncio.run(planned.generate_goals(GameState(), "", "", turn=2, alarm=True, readings={}))
    assert not planned.should_run(alarm=True, age="Dark Age", now=_seconds_from_now(2))


def test_asking_whether_to_run_changes_nothing(provider: StrategistProvider) -> None:
    planned = _planned(provider)
    soon = _seconds_from_now(1)
    planned.should_run(alarm=True, age="Dark Age", now=soon)
    assert planned.should_run(alarm=True, age="Dark Age", now=soon)


def test_met_goals_are_replaced_without_waiting_for_the_period(
    provider: StrategistProvider,
) -> None:
    planned = _planned(provider)
    soon = _seconds_from_now(strat_mod._RETRY_SECONDS)
    assert planned.should_run(age="Dark Age", goals_left=False, now=soon)


def test_a_failed_first_run_falls_back_to_the_default_goals(
    provider: StrategistProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(provider, "_call_api", _failing_api)
    goals, _readings = asyncio.run(provider.generate_goals(GameState(), "", "", turn=1))
    assert [goal.name for goal in goals] == [goal.name for goal in get_default_goals()]


def test_a_failed_later_run_leaves_the_goals_to_the_caller(
    provider: StrategistProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    planned = _planned(provider)
    monkeypatch.setattr(planned, "_call_api", _failing_api)
    with pytest.raises(RuntimeError):
        asyncio.run(planned.generate_goals(GameState(), "", "", turn=2, readings={}))


def test_a_failed_run_is_retried_before_the_period(
    provider: StrategistProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = _failed_after_planning(provider, monkeypatch)
    soon = _seconds_from_now(strat_mod._RETRY_SECONDS)
    assert failed.should_run(age="Dark Age", now=soon)


def test_the_system_prompt_states_the_catalogs_numbers(provider: StrategistProvider) -> None:
    assert "A castle costs 650 stone." in provider.get_system_prompt()


def test_the_system_prompt_states_the_size_of_an_attack(provider: StrategistProvider) -> None:
    assert f"only when it has {ATTACK_SIZE} soldiers" in provider.get_system_prompt()


def test_the_system_prompt_states_the_guard_of_the_base(provider: StrategistProvider) -> None:
    guard = f"guard is {GUARD_PER_ENEMY} soldiers for each enemy"
    assert guard in provider.get_system_prompt()


def test_the_system_prompt_states_what_the_last_age_waits_for(
    provider: StrategistProvider,
) -> None:
    waits = f"until a castle stands or {LARGE_RAID_GUARD}"
    assert waits in provider.get_system_prompt()


def test_the_system_prompt_states_when_the_base_holds(provider: StrategistProvider) -> None:
    assert f"With {LARGE_RAID_GUARD} soldiers at home" in provider.get_system_prompt()
