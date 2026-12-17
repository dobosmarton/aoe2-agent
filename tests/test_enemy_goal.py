"""Attacking an enemy is a goal the strategist can set and measure, and the models
see each enemy's size on the minimap against the most of it ever shown.

Game 17 stalled for 15 minutes with "attack" as the strategist's top goal: it had
no metric for it, so it wrote `military -> 120` at the population limit, and Jev
saw nothing of any enemy.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from gameplay_agent.goals import Goal, GoalManager
from gameplay_agent.memory import GameState
from gameplay_agent.players import (
    AttackOrder,
    EnemySighting,
    PlayerGroup,
    enemy_named,
    enemy_sightings,
    raised_peaks,
    sighting_of,
)
from gameplay_agent.policy.advice import PolicyGoal, PolicyRequest
from gameplay_agent.policy.candidates import candidate_by_id, feasible_candidates
from gameplay_agent.policy.fallback import select_fallback
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.providers.strategist import StrategistGoal
from gameplay_agent.providers.typesafe_policy import TypeSafePolicyAdvisor
from gameplay_agent.strategist_brief import strategist_brief
from typesafe_sdk import ChoiceAnswer, SystemOneResponse, Usage

if TYPE_CHECKING:
    from gameplay_agent.executor import ActionLedger
    from gameplay_agent.game_profile import PlayerColor
    from gameplay_agent.players import EnemyColor
    from typesafe_sdk import JSONContent, Question


def _group(color: PlayerColor, area: int, place: tuple[float, float]) -> PlayerGroup:
    return PlayerGroup(color, (0, 0), area, place)


_BASE = _group("blue", 900, (0.2, 0.2))
# Red's ruins as game 17 ended: two small groups where 136 pixels had stood.
_RED_RUINS = (_group("red", 24, (0.6, 0.2)), _group("red", 24, (0.7, 0.2)))
_YELLOW = _group("yellow", 198, (0.2, 0.8))
_GROUPS = (_BASE, *_RED_RUINS, _YELLOW)
_PEAKS: Mapping[EnemyColor, int] = {"red": 136, "yellow": 198}


def _sighting(color: EnemyColor) -> EnemySighting:
    sighting = sighting_of(color, enemy_sightings(_GROUPS, _PEAKS))
    assert sighting is not None
    return sighting


# ---------------------------------------------------------------------------
# What the minimap shows of each enemy
# ---------------------------------------------------------------------------


def test_an_enemy_covers_the_sum_of_its_groups() -> None:
    assert _sighting("red").area == 48


def test_the_share_left_is_against_the_most_ever_shown() -> None:
    assert _sighting("red").share_left == pytest.approx(48 / 136)


def test_an_enemy_shown_now_counts_even_without_a_peak() -> None:
    assert [enemy.color for enemy in enemy_sightings(_GROUPS, {})] == ["red", "yellow"]


def test_an_enemy_seen_before_but_gone_now_shows_nothing_left() -> None:
    peaks: Mapping[EnemyColor, int] = {"green": 142}
    green = sighting_of("green", enemy_sightings((_BASE,), peaks))
    assert green == EnemySighting("green", 0, 142, None)


def test_a_reading_without_the_own_base_shows_no_enemy() -> None:
    assert enemy_sightings((_YELLOW,), _PEAKS) == ()


@pytest.mark.parametrize(
    ("target", "color"),
    [("red", "red"), ("Destroy the Yellow player", "yellow"), ("ordered", None), ("", None)],
)
def test_a_goal_target_names_an_enemy_by_its_colour(target: str, color: str | None) -> None:
    assert enemy_named(target) == color


def test_a_reading_without_the_own_base_raises_no_peak() -> None:
    assert raised_peaks(_PEAKS, (_group("red", 900, (0.6, 0.2)),)) == _PEAKS


def test_the_ledger_keeps_the_most_each_enemy_showed(ledger: ActionLedger) -> None:
    ledger.observe_minimap((_BASE, _group("red", 136, (0.6, 0.2))), 1.0)
    ledger.observe_minimap(_GROUPS, 2.0)
    assert ledger.enemy_peaks["red"] == 136


# ---------------------------------------------------------------------------
# The goal
# ---------------------------------------------------------------------------


def test_the_strategist_may_set_an_enemy_goal() -> None:
    goal = StrategistGoal(
        name="Destroy red", type="global", metric="enemy", target="red", priority=9
    )
    assert goal.metric == "enemy"


def _evaluated(target: str, enemies: tuple[EnemySighting, ...]) -> Goal:
    manager = GoalManager()
    goal = Goal(
        name="Destroy", type="global", metric="enemy", target=target, priority=9, created_turn=0
    )
    manager.set_goals([goal])
    manager.evaluate_progress(GameState(enemies=enemies), turn=1)
    return goal


def test_an_enemy_goal_counts_what_is_gone() -> None:
    assert _evaluated("red", (_sighting("red"),)).progress == pytest.approx(1 - 48 / 136)


def test_an_enemy_goal_is_met_once_none_of_it_shows() -> None:
    gone = EnemySighting("red", 0, 136, None)
    assert _evaluated("red", (gone,)).completed


def test_an_enemy_never_seen_is_not_destroyed() -> None:
    assert not _evaluated("green", (_sighting("red"),)).completed


# ---------------------------------------------------------------------------
# What the models are told
# ---------------------------------------------------------------------------


def _army(**changes: object) -> PolicyState:
    """Game 17's stall: 200 people, 99 of them villagers, red in ruins."""
    state = PolicyState(
        population=200,
        population_cap=200,
        villagers=99,
        minimap_groups=_GROUPS,
        enemy_peaks=_PEAKS,
        last_attack=AttackOrder("red", 100.0),
        captured_at=700.0,
    )
    return replace(state, **changes)


def test_the_attack_says_how_much_of_the_enemy_is_left() -> None:
    candidate = candidate_by_id("attack_red", _army())
    assert candidate is not None
    assert "It covers 48 minimap pixels, of the 136 it covered at most." in candidate.description


def test_the_brief_names_each_enemy_s_size() -> None:
    assert "red 0.40 map widths from your base, 48 of the 136" in strategist_brief(_army(), [])


def test_the_brief_names_an_enemy_that_is_gone() -> None:
    gone = _army(enemy_peaks={**_PEAKS, "green": 142})
    assert "green, 0 of the 142" in strategist_brief(gone, [])


def test_the_brief_says_when_the_army_last_attacked() -> None:
    assert "last sent against red 600 s ago" in strategist_brief(_army(), [])


class _Client:
    def __init__(self) -> None:
        self.states: list[JSONContent] = []

    async def system_one(
        self, state: JSONContent, questions: Mapping[str, Question], *, model: str | None = None
    ) -> SystemOneResponse:
        del questions, model
        self.states.append(state)
        answers = {
            question: ChoiceAnswer(choice=choice, confidence=0.9, probabilities={choice: 0.9})
            for question, choice in (("gameplay_action", "wait"), ("allocation_focus", "gold"))
        }
        return SystemOneResponse(
            model="jev", usage=Usage(input_tokens=1, output_tokens=1), answers=answers
        )

    async def aclose(self) -> None:
        return None


def _jev_game(state: PolicyState) -> Mapping[str, object]:
    client = _Client()
    advisor = TypeSafePolicyAdvisor(
        api_key="unused", model="jev", timeout_seconds=1.0, client=client
    )
    request = PolicyRequest(1, 1.0, state, feasible_candidates(state), ())
    asyncio.run(advisor.advise(request))
    return _as_mapping(_as_mapping(client.states[0])["game"])


def _as_mapping(value: object) -> Mapping[str, object]:
    """Narrow an SDK JSON value after validating the shape under test."""
    assert isinstance(value, Mapping)
    return cast("Mapping[str, object]", value)


def test_jev_sees_each_enemy() -> None:
    enemies = _jev_game(_army())["enemies"]
    assert isinstance(enemies, list)
    assert enemies[0] == {
        "color": "red",
        "minimap_pixels": 48,
        "most_minimap_pixels_seen": 136,
        "share_still_showing": 0.35,
        "map_widths_from_base": 0.4,
    }


def test_jev_sees_the_army_and_its_last_attack() -> None:
    assert _jev_game(_army())["army"] == {
        "soldiers": 101,
        "last_attack": {"target": "red", "seconds_ago": 600},
    }


# ---------------------------------------------------------------------------
# An unsure Jev follows the strategist's enemy goal
# ---------------------------------------------------------------------------


def _goal(target: str, priority: int = 10, progress: float = 0.0) -> PolicyGoal:
    return PolicyGoal(
        name="Destroy", metric="enemy", target=target, priority=priority, progress=progress
    )


def _fallback(state: PolicyState, *goals: PolicyGoal) -> str:
    return select_fallback(feasible_candidates(state), state, None, goals).id


def test_the_fallback_attacks_the_enemy_the_top_goal_names() -> None:
    assert _fallback(_army(), _goal("yellow")) == "attack_yellow"


def test_a_held_attack_leaves_the_goal_to_the_next_one() -> None:
    held = _army(suppressed_actions=frozenset({"attack_yellow"}))
    age = PolicyGoal(name="Age", metric="age", target="Imperial Age", priority=5, progress=0.0)
    assert _fallback(held, _goal("yellow"), age) != "attack_yellow"


def test_a_met_enemy_goal_sends_nobody() -> None:
    assert _fallback(_army(), _goal("yellow", progress=1.0)) != "attack_yellow"
