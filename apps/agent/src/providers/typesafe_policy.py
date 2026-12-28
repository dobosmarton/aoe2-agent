"""TypeSafe System One adapter for bounded economic policy judgments."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, TypedDict, cast

from typesafe_sdk import (
    AsyncTypeSafeClient,
    Choice,
    ChoiceAnswer,
    JSONContent,
    Question,
    RetryPolicy,
    SystemOneResponse,
    TypeSafeError,
)

from ..policy.advice import PolicyAdvice, readonly_probabilities
from ..policy.allocation import ALLOCATION_FOCI, is_famine
from ..policy.army import units_on_record
from ..policy.catalog import POPULATION_LIMIT
from .policy import PolicyAdvisorError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..players import EnemyColor, EnemySighting
    from ..policy.advice import PolicyRequest
    from ..policy.allocation import AllocationFocus
    from ..policy.candidates import ActionCandidate, CandidateId
    from ..policy.plan import Plan
    from ..policy.state import PolicyState

_ACTION_QUESTION = "gameplay_action"
_ALLOCATION_QUESTION = "allocation_focus"
_ALLOCATION_CRITERIA: Mapping[str, str] = {
    "balanced": "Keep the normal age-appropriate balance across useful resources.",
    "food": "Bias new or idle villagers toward food for production and age advancement.",
    "wood": "Bias new or idle villagers toward wood for buildings, farms and infrastructure.",
    "gold": "Bias workers toward gold for Castle Age or gold-cost units, not the Dark Age opening.",
    "stone": "Bias new or idle villagers toward stone for castles, towers or extra Town Centers.",
}


class _SystemOneClient(Protocol):
    async def system_one(
        self,
        state: JSONContent,
        questions: Mapping[str, Question],
        *,
        model: str | None = None,
    ) -> SystemOneResponse: ...

    async def aclose(self) -> None: ...


class TypeSafePolicyAdvisor:
    """Ask Jev two narrow questions and convert the response to domain data."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float,
        client: _SystemOneClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("TYPESAFE_API_KEY is required for the actor policy")
        self._model = model
        if client is None:
            sdk_client = AsyncTypeSafeClient(
                api_key=api_key,
                model=model,
                retry=RetryPolicy(max_retries=0),
                timeout=timeout_seconds,
            )
            # The SDK overload returns SystemOneResponse when response_model is
            # omitted. The Protocol records the narrower contract used here.
            self._client = cast("_SystemOneClient", sdk_client)
        else:
            self._client = client

    async def advise(self, request: PolicyRequest) -> PolicyAdvice:
        """Evaluate all useful questions for one frame in a single request."""
        try:
            response = await self._client.system_one(
                _request_state(request),
                _questions(request),
                model=self._model,
            )
        except TypeSafeError as exc:
            raise PolicyAdvisorError(str(exc)) from exc

        action = _action_answer(request, response)
        allocation = _required_choice(response, _ALLOCATION_QUESTION)
        candidate_ids: frozenset[CandidateId] = frozenset(
            candidate.id for candidate in request.candidates
        )
        return PolicyAdvice(
            source_tick=request.source_tick,
            source_captured_at=request.source_captured_at,
            model=response.model,
            action_choice=_candidate_id(action.choice, candidate_ids),
            action_confidence=action.confidence,
            action_probabilities=readonly_probabilities(action.probabilities),
            allocation_focus=_allocation_focus(allocation.choice),
            allocation_confidence=allocation.confidence,
            allocation_probabilities=readonly_probabilities(allocation.probabilities),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _questions(request: PolicyRequest) -> dict[str, Question]:
    questions: dict[str, Question] = {
        _ALLOCATION_QUESTION: Choice(
            instructions=(
                "Choose the resource focus that best advances `active_goals` from the current "
                "`game` state. The result changes only the normal allocation bias; emergency "
                "food protection remains deterministic."
            ),
            criteria=_ALLOCATION_CRITERIA,
        )
    }
    if len(request.candidates) > 1:
        questions[_ACTION_QUESTION] = Choice(
            instructions=(
                "Choose the single available named action that best advances `active_goals` "
                "from the current `game` state. Every option is executable now. Choose `wait` "
                "when spending now would delay a more important goal. `needs`, when given, says "
                "what each option is for, the most important first. Consider age progression, "
                "the army in `game.army` (the units bought, whether soldiers are idle, the last "
                "attack) and its upgrades, the enemies in `game.enemies`, and recent failed "
                "actions."
            ),
            criteria={
                candidate.id: _candidate_description(candidate) for candidate in request.candidates
            },
        )
    return questions


def _request_state(request: PolicyRequest) -> JSONContent:
    state = request.state
    payload: dict[str, object] = {
        "game": {
            "age": state.age if state.age_known else None,
            "resources": {
                "food": state.food if "food" in state.known_resources else None,
                "wood": state.wood if "wood" in state.known_resources else None,
                "gold": state.gold if "gold" in state.known_resources else None,
                "stone": state.stone if "stone" in state.known_resources else None,
            },
            "population": {
                "current": state.population if state.population_known else None,
                "capacity": state.population_cap if state.population_known else None,
                "villagers_observed": state.villagers,
                "military_observed": state.military,
                "limit": POPULATION_LIMIT,
                "villagers_ordered": state.villagers_ordered,
                "villagers_committed": state.pending_villagers,
                "committed_unobserved": state.pending_population,
            },
            "buildings": sorted(state.buildings_seen),
            "building_purchases_awaiting_completion": sorted(state.building_purchases),
            "age_advancements_underway": sorted(state.age_up_paid),
            "research_purchases_completion_unobserved": sorted(state.research_purchases),
            "completed_research": sorted(state.researched),
            "pending_actions": sorted(state.pending_actions),
            "reserved_resources": dict(state.reserved_resources),
            "known_resources": sorted(state.known_resources),
            "visible_classes": sorted(state.visible_classes),
            "villager_jobs": dict(state.villager_jobs),
            "villager_targets": (
                None if state.allocation is None else dict(state.allocation.targets)
            ),
            "idle_villagers_present": state.idle_present,
            "lost_buildings": sorted(state.lost_buildings),
            "danger_at_the_base": state.posture,
            "enemies": [_enemy_facts(enemy) for enemy in state.enemies],
            "army": _army_facts(state),
        },
        "computed_signals": {
            "food_crisis": is_famine(state),
            "food_progress_stalled": state.food_stalled,
            "town_center_progress_stalled": state.tc_stalled,
            "idle_assignment_pending": state.assignment_pending,
            "population_blocked": state.population_known
            and state.population_cap > 0
            and state.population + state.pending_population >= state.population_cap,
        },
        "active_goals": [
            {
                "name": goal.name,
                "metric": goal.metric,
                "target": goal.target,
                "priority": goal.priority,
                "progress": goal.progress,
            }
            for goal in request.goals
        ],
        "recent_failures": list(request.recent_failures),
    }
    if request.plan is not None:
        payload["needs"] = _need_facts(request.plan)
    # Every nested value above is JSON-compatible; the cast bridges the SDK's
    # recursive JSON alias without weakening internal types to Any.
    return cast("JSONContent", payload)


class _NeedFacts(TypedDict):
    need: str
    importance: str
    actions: list[str]


def _need_facts(plan: Plan) -> list[_NeedFacts]:
    """What each action offered is for, the most important needs first."""
    ranked = sorted(plan.options, key=lambda option: (option.rank, -option.weight))
    needs = dict.fromkeys((option.need, option.rank) for option in ranked)
    return [
        {
            "need": need,
            "importance": rank.name.lower(),
            "actions": [
                option.action for option in ranked if (option.need, option.rank) == (need, rank)
            ],
        }
        for need, rank in needs
    ]


class _EnemyFacts(TypedDict):
    color: EnemyColor
    minimap_pixels: int
    most_minimap_pixels_seen: int
    share_still_showing: float
    map_widths_from_base: float | None


class _ArmyFacts(TypedDict):
    soldiers: int | None
    idle_soldiers: bool | None
    idle_checked_seconds_ago: int | None
    units_bought: dict[str, int]
    last_attack: _AttackFacts | None


class _AttackFacts(TypedDict):
    target: EnemyColor
    seconds_ago: int
    target_minimap_pixels_then: int


def _enemy_facts(enemy: EnemySighting) -> _EnemyFacts:
    return {
        "color": enemy.color,
        "minimap_pixels": enemy.area,
        "most_minimap_pixels_seen": enemy.peak_area,
        "share_still_showing": round(enemy.share_left, 2),
        "map_widths_from_base": None if enemy.distance is None else round(enemy.distance, 2),
    }


def _army_facts(state: PolicyState) -> _ArmyFacts:
    army = state.army
    return {
        "soldiers": state.military,
        "idle_soldiers": None if army is None else army.idle,
        "idle_checked_seconds_ago": None if army is None else army.seconds_ago(state.captured_at),
        "units_bought": units_on_record(state),
        "last_attack": _last_attack(state),
    }


def _last_attack(state: PolicyState) -> _AttackFacts | None:
    order = state.last_attack
    if order is None:
        return None
    return {
        "target": order.color,
        "seconds_ago": order.seconds_ago(state.captured_at),
        "target_minimap_pixels_then": order.target_area,
    }


def _candidate_description(candidate: ActionCandidate) -> str:
    if not candidate.cost:
        return candidate.description
    cost = ", ".join(f"{amount} {resource}" for resource, amount in candidate.cost.items())
    return f"{candidate.description} Immediate cost: {cost}."


def _action_answer(request: PolicyRequest, response: SystemOneResponse) -> ChoiceAnswer:
    if len(request.candidates) == 1:
        only = request.candidates[0]
        return ChoiceAnswer(choice=only.id, confidence=1.0, probabilities={only.id: 1.0})
    return _required_choice(response, _ACTION_QUESTION)


def _required_choice(response: SystemOneResponse, name: str) -> ChoiceAnswer:
    answer = response.choices.get(name)
    if answer is None:
        raise PolicyAdvisorError(f"TypeSafe response omitted {name!r}")
    return answer


def _candidate_id(choice: str, available: frozenset[CandidateId]) -> CandidateId:
    if choice not in available:
        raise PolicyAdvisorError(f"TypeSafe selected unavailable action {choice!r}")
    return cast("CandidateId", choice)


def _allocation_focus(choice: str) -> AllocationFocus:
    if choice not in ALLOCATION_FOCI:
        raise PolicyAdvisorError(f"TypeSafe selected unknown allocation focus {choice!r}")
    return cast("AllocationFocus", choice)


__all__ = ["TypeSafePolicyAdvisor"]
