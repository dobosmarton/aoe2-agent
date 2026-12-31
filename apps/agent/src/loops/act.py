"""The actor: ask once, revalidate against current facts, execute one named action."""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING

import structlog

from ..config import config
from ..executor import REST_LIMIT_SECONDS, ActionOutcome, stock_is_due, take_stock
from ..models import validate_actions
from ..policy.aims import building_targets
from ..policy.allocation import focused, short_resources
from ..policy.candidates import feasible_candidates, find_candidate
from ..policy.decide import decide
from ..policy.fallback import select_fallback
from ..policy.needs import plan_for
from ..policy.plan import Rank
from ..policy.reading import due_reading
from ..policy.request import open_goals, policy_request, state_for_frame
from ..providers.policy import PolicyAdvisorError
from ..turn_timing import ACT_LOOP
from .perceive import save_action_evidence

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ..executor import ActionLedger, ActionResult
    from ..policy.advice import PolicyAdvice, PolicyGoal, PolicyRequest
    from ..policy.arbiter import Choice
    from ..policy.candidates import ActionCandidate
    from ..policy.decide import Decided
    from ..policy.plan import Option, Plan
    from ..policy.state import PolicyState
    from ..providers.policy import PolicyAdvisor
    from .context import LoopContext
    from .snapshot import Perception

log = structlog.stdlib.get_logger()
_STOP_POLL = 0.5
_POLICY_START_INTERVAL = 0.5
_POLICY_PREEMPT_POLL = 0.1
# How long to wait for a frame that shows the last input's result.
_NEWER_FRAME_SECONDS = 1.0
# Below this confidence Jev's answer adds nothing to the scores.
_LEAST_CONFIDENCE = 0.3
# An urgent need often has one way only, and the game stands still without it: on
# 2026-12-27 a house rested for 4 minutes at 10/10 population.
_LONGEST_URGENT_HOLD_SECONDS = 15.0


async def act_loop(ctx: LoopContext, advisor: PolicyAdvisor) -> None:
    """Consume the execution frame, not merely the frame that started the ask."""
    consumed_version = 0
    last_started_at = -_POLICY_START_INTERVAL
    tick = 0
    try:
        while not ctx.stopping:
            try:
                frame = await asyncio.wait_for(
                    ctx.frames.after_version(consumed_version), timeout=_STOP_POLL
                )
            except TimeoutError:
                continue
            remaining = last_started_at + _POLICY_START_INTERVAL - time.monotonic()
            if remaining > 0 and not frame.alarm:
                await asyncio.sleep(remaining)
                frame = ctx.frames.latest() or frame
            if ctx.stopping:
                return
            if stock_is_due():
                async with ctx.input_lock:
                    await take_stock()
                frame = ctx.frames.latest() or frame
            last_started_at = time.monotonic()
            tick += 1
            consumed_version = max(consumed_version, await act_once(ctx, advisor, frame, tick))
    finally:
        await advisor.aclose()


async def act_once(
    ctx: LoopContext,
    advisor: PolicyAdvisor,
    frame: Perception,
    tick: int,
) -> int:
    """One bounded judgment, with the latest observation checked under input ownership."""
    if ctx.stopping:
        return frame.publication_version
    if frame.alarm or ctx.input_lock.locked():
        log.debug(
            "act_skipped", reason="alarm" if frame.alarm else "input_locked", frame_tick=frame.tick
        )
        return frame.publication_version

    request = policy_request(ctx, frame)
    started_at = time.monotonic()
    with ctx.latency.tick(ACT_LOOP, tick) as timings:
        with timings.phase("policy"):
            advice, failure = await _ask(ctx, advisor, request, frame)

        turn = _Turn(frame, request, started_at, advice, failure)
        if failure == "shutdown":
            return _drop(turn, ctx.frames.latest() or frame, "shutdown")

        if request.plan is not None:
            await _frame_after_last_input(ctx)
        if ctx.input_lock.locked():
            return _drop(turn, ctx.frames.latest() or frame, "input_locked")

        with timings.phase("execute"):
            async with ctx.input_lock:
                return await _act_on_latest(ctx, turn)


@dataclass(frozen=True, slots=True)
class _Turn:
    """One question to Jev, about one frame, and what came of it."""

    source: Perception
    request: PolicyRequest
    started_at: float
    advice: PolicyAdvice | None
    # Why there is no answer, if there is none.
    failure: str | None


async def _ask(
    ctx: LoopContext, advisor: PolicyAdvisor, request: PolicyRequest, frame: Perception
) -> tuple[PolicyAdvice | None, str | None]:
    """Jev's answer, or the reason there is none."""
    reason = _reason_not_to_ask(ctx, request)
    if reason is not None:
        return None, reason
    return await _await_advice(ctx, advisor, request, frame)


def _drop(turn: _Turn, latest: Perception, reason: str) -> int:
    """End a turn without an action. The version of the frame it consumed."""
    _log_outcome(turn.source, latest, turn.started_at, "superseded", reason)
    return latest.publication_version


async def _act_on_latest(ctx: LoopContext, turn: _Turn) -> int:
    """Decide on the newest frame and act. The version of the frame it consumed."""
    latest = ctx.frames.latest() or turn.source
    if latest.alarm:
        return _drop(turn, latest, "alarm")
    if _crossed_input(ctx, latest):
        return _drop(turn, latest, "observation_crossed_input")

    state = state_for_frame(ctx, latest)
    decision = _choose_action(
        ctx, _Evidence(turn.request, turn.advice, turn.failure, latest, state)
    )
    _log_outcome(
        turn.source,
        latest,
        turn.started_at,
        decision.status,
        decision.reason,
        action=decision.candidate.id,
        other_decider=decision.other_decider,
        model=turn.advice.model if turn.advice is not None else None,
        **_advice_details(turn.advice),
    )
    await _carry_out(ctx, turn, latest, decision)
    return latest.publication_version


def _crossed_input(ctx: LoopContext, latest: Perception) -> bool:
    """Whether `latest` shows the screen from before the last input, or no usable screen."""
    if not latest.spatial_valid and not latest.hud_only:
        return True
    return ctx.ledger is not None and latest.input_revision != ctx.ledger.input_revision


async def _carry_out(
    ctx: LoopContext, turn: _Turn, latest: Perception, decision: _Decision
) -> None:
    """Send the input of the chosen action, or call the LLM executor for a handoff."""
    action = decision.candidate.id
    if action == "tactical_handoff":
        ctx.tactical_requested.set()
        return
    commands = decision.candidate.render()
    if not commands:
        return
    actions = validate_actions(commands)
    if len(actions) != len(commands):
        _refuse_render(ctx, action)
        return

    log.info(
        "act_decided",
        action=action,
        source_tick=turn.source.tick,
        execution_tick=latest.tick,
        source_input_revision=turn.request.source_input_revision,
        state_age_ms=round(latest.age_ms),
        reservations=ctx.ledger.reservations() if ctx.ledger is not None else {},
    )
    operation_before = ctx.ledger.next_operation_id if ctx.ledger is not None else 0
    results = await ctx.actuator.execute(actions)
    _record_attempt(ctx, decision, results, operation_before)
    log.info(
        "act_execution_outcome",
        action=action,
        source_tick=turn.source.tick,
        execution_tick=latest.tick,
        success=_all_succeeded(results),
        outcome_pending=(ctx.ledger is not None and ctx.ledger.has_pending_since(operation_before)),
        details=[result.detail for result in results],
    )


def _refuse_render(ctx: LoopContext, action: str) -> None:
    """Record an action whose own catalog entry gives input the executor doesn't accept."""
    log.error("catalog_render_invalid", action=action)
    if ctx.ledger is None:
        return
    ctx.ledger.record_outcome(
        ActionOutcome(ctx.ledger.new_operation_id(), action, "failed", "invalid catalog render")
    )
    ctx.ledger.hold_after_failure(action)
    save_action_evidence(ctx, ctx.frames.evidence_screenshot())


def _record_attempt(
    ctx: LoopContext, decision: _Decision, results: Sequence[ActionResult], operation_before: int
) -> None:
    """Tell everyone who keeps count of attempts what this one came to."""
    action = decision.candidate.id
    ctx.controller.record_attempt(action)
    if decision.option is not None:
        ctx.arbiter.record_attempt(decision.option, time.monotonic())
    ctx.memory.record_action_results(sum(result.success for result in results), len(results))
    if ctx.ledger is not None:
        settle_attempt(ctx.ledger, action, results, operation_before, longest_hold(decision.option))
        save_action_evidence(ctx, ctx.frames.evidence_screenshot())


def _all_succeeded(results: Sequence[ActionResult]) -> bool:
    return bool(results) and all(result.success for result in results)


def _reason_not_to_ask(ctx: LoopContext, request: PolicyRequest) -> str | None:
    """Why Jev isn't asked about this frame, or None to ask."""
    if request.plan is None and ctx.controller.overdue(
        request.state, request.candidates, ctx.goal_manager.allocation
    ):
        return "obligation_overdue"
    if due_reading(request.state) is not None:
        return "reading_due"
    if request.plan is not None and _one_urgent_way(request.plan):
        return "one_urgent_way"
    return None


def _one_urgent_way(plan: Plan) -> bool:
    """Whether the most important class is not Jev's to decline and leaves no choice."""
    first = min((option.rank for option in plan.options), default=Rank.SPEND)
    return first <= Rank.UNBLOCK and sum(option.rank == first for option in plan.options) == 1


async def _frame_after_last_input(ctx: LoopContext) -> None:
    """Wait shortly for a frame taken after the last input.

    A decision on an older frame is dropped: 387 were on 2026-12-27.
    """
    deadline = time.monotonic() + _NEWER_FRAME_SECONDS
    while ctx.ledger is not None and not ctx.stopping:
        latest = ctx.frames.latest()
        remaining = deadline - time.monotonic()
        if latest is None or latest.input_revision == ctx.ledger.input_revision or remaining <= 0:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(
                ctx.frames.after_version(latest.publication_version), timeout=remaining
            )


def longest_hold(option: Option | None) -> float:
    """How long the way to a need can be held back after it failed."""
    urgent = option is not None and option.rank <= Rank.UNBLOCK
    return _LONGEST_URGENT_HOLD_SECONDS if urgent else REST_LIMIT_SECONDS


def settle_attempt(
    ledger: ActionLedger,
    action: str,
    results: Sequence[ActionResult],
    operation_before: int,
    longest_hold: float,
) -> None:
    """Hold a failed attempt's action back, recording the failure if its handler didn't."""
    if _all_succeeded(results):
        ledger.forget_failures(action)
        return
    if not any(outcome.operation_id >= operation_before for outcome in ledger.outcomes):
        detail = next((result.detail for result in results if not result.success), "no result")
        ledger.record_outcome(ActionOutcome(ledger.new_operation_id(), action, "failed", detail))
    ledger.hold_after_failure(action, longest_hold)


async def _await_advice(
    ctx: LoopContext,
    advisor: PolicyAdvisor,
    request: PolicyRequest,
    source: Perception,
) -> tuple[PolicyAdvice | None, str | None]:
    """Await one model call while observations may make it unsafe or overdue."""
    advice_task = asyncio.create_task(advisor.advise(request))
    stop_task = asyncio.create_task(ctx.stop.wait())
    seen_version = source.publication_version
    deadline = time.monotonic() + config.policy_timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, "provider_timeout"
            frame_task = asyncio.create_task(ctx.frames.after_version(seen_version))
            try:
                done, _ = await asyncio.wait(
                    {advice_task, stop_task, frame_task},
                    timeout=min(remaining, _POLICY_PREEMPT_POLL),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if stop_task in done:
                    return None, "shutdown"
                latest = ctx.frames.latest() or source
                if latest.alarm:
                    return None, "alarm"
                if ctx.ledger is not None and latest.input_revision != ctx.ledger.input_revision:
                    return None, "intervening_execution"
                if latest.input_revision != request.source_input_revision:
                    return None, "intervening_execution"
                state = state_for_frame(ctx, latest)
                candidates = feasible_candidates(state)
                if request.plan is None and ctx.controller.overdue(
                    state, candidates, ctx.goal_manager.allocation
                ):
                    return None, "obligation_overdue"
                if advice_task in done:
                    try:
                        return advice_task.result(), None
                    except PolicyAdvisorError as exc:
                        return None, f"provider_error:{type(exc).__name__}"
                    except Exception as exc:
                        log.warning("policy_provider_failed", error=repr(exc))
                        return None, f"provider_error:{type(exc).__name__}"
                if frame_task in done:
                    seen_version = frame_task.result().publication_version
            finally:
                frame_task.cancel()
                await asyncio.gather(frame_task, return_exceptions=True)
    finally:
        advice_task.cancel()
        stop_task.cancel()
        await asyncio.gather(advice_task, stop_task, return_exceptions=True)


@dataclass(frozen=True, slots=True)
class _Judgment:
    """Jev's answer, checked against the latest frame."""

    reason: str
    choice: ActionCandidate | None = None
    confident: bool = False

    @property
    def confident_choice(self) -> ActionCandidate | None:
        return self.choice if self.confident else None


@dataclass(frozen=True, slots=True)
class _Decision:
    """The action to run, and why."""

    candidate: ActionCandidate
    status: str
    reason: str
    # The need it serves; None when no need chose it.
    option: Option | None = None
    # What the decider not in charge would do, to compare the two in the log.
    other_decider: str | None = None


@dataclass(frozen=True, slots=True)
class _Evidence:
    """What a decision is made from: the question, Jev's answer, and the latest frame."""

    request: PolicyRequest
    advice: PolicyAdvice | None
    # Why there is no answer, if there is none.
    failure: str | None
    latest: Perception
    # The state of the latest frame.
    state: PolicyState

    def unusable_reason(self, goal_revision: int) -> str | None:
        """Why Jev's answer can't be used as it is, or None if it can."""
        return self.failure or _stale_reason(
            self.request, self.advice, self.latest, self.state, goal_revision
        )


def _choose_action(ctx: LoopContext, evidence: _Evidence) -> _Decision:
    """The decider in charge picks; the other one's pick is only logged."""
    if config.decider == "needs":
        return _choose_by_need(ctx, evidence)
    return _choose_by_ladder(ctx, evidence)


def _choose_by_need(ctx: LoopContext, evidence: _Evidence) -> _Decision:
    """A due reading, then the arbiter's choice among the ways to every need.

    Jev's probabilities are a part of each score. They stay valid after another input:
    the options are taken from the latest frame. Its allocation focus is not used: the
    strategist owns the allocation, and a focus would replace it.
    """
    state = evidence.state
    unusable = evidence.unusable_reason(ctx.goal_manager.revision)
    advice = evidence.advice if unusable in (None, "input_revision_changed") else None
    goals = open_goals(ctx)
    decided = _decide_and_record(ctx, state, goals, _probabilities(advice))
    if decided.plan is None or decided.choice is None:
        return _Decision(decided.candidate, "reading", decided.need)
    if ctx.ledger is not None:
        ctx.ledger.saved_resources = decided.choice.saved
        ctx.ledger.short_resources = short_resources(state)
        ctx.ledger.building_targets = building_targets(goals)
    _log_need(decided.choice, decided.plan)
    ladder = select_fallback(feasible_candidates(state), state, ctx.goal_manager.allocation, goals)
    return _Decision(
        decided.candidate,
        "applied" if advice is not None else "unadvised",
        decided.need,
        option=decided.option,
        other_decider=ladder.id,
    )


def _decide_and_record(
    ctx: LoopContext,
    state: PolicyState,
    goals: tuple[PolicyGoal, ...],
    probabilities: Mapping[str, float],
) -> Decided:
    """The decision, written to the decision log with all it was made from."""
    now = time.monotonic()
    remembered = None if ctx.decisions is None else ctx.decisions.snapshot(ctx.arbiter)
    decided = decide(state, goals, ctx.arbiter, now, probabilities)
    if ctx.decisions is not None:
        ctx.decisions.write(
            now=now,
            state=state,
            goals=goals,
            probabilities=probabilities,
            remembered=remembered,
            decided=decided,
        )
    return decided


def _probabilities(advice: PolicyAdvice | None) -> Mapping[str, float]:
    """What Jev's answer adds to the scores: nothing when it wasn't sure."""
    if advice is None or advice.action_confidence < _LEAST_CONFIDENCE:
        return {}
    return advice.action_probabilities


def _log_need(choice: Choice, plan: Plan) -> None:
    option, saving = choice.option, choice.saving
    log.info(
        "need_chosen",
        action=choice.action,
        need=None if option is None else option.need,
        rank=None if option is None else option.rank.name,
        path=[] if option is None else list(option.path),
        score=round(choice.score, 2),
        options=len(plan.options),
        saving_for=None if saving is None else saving.action,
        stuck=list(plan.stuck),
    )


def _follow_allocation_focus(ctx: LoopContext, state: PolicyState, advice: PolicyAdvice) -> None:
    if advice.allocation_confidence >= config.policy_min_confidence:
        ctx.goal_manager.set_allocation(focused(state.age, advice.allocation_focus))


def _choose_by_ladder(ctx: LoopContext, evidence: _Evidence) -> _Decision:
    """An overdue obligation runs first; then a due reading (the castle's unique
    unit, or whether soldiers are idle); then Jev's confident pick; then the
    fallback list.

    The obligations are not Jev's to decline. For one game Jev could skip an
    overdue villager, and it did so for 18 s at 74-84 food with 12 villagers,
    against the strategist's own goal to keep the Town Center producing.
    """
    request, advice, state = evidence.request, evidence.advice, evidence.state
    candidates = feasible_candidates(state)
    if overdue := ctx.controller.overdue(state, candidates, ctx.goal_manager.allocation):
        return _Decision(overdue, "fallback", "obligation_overdue")
    if reading := due_reading(state):
        return _Decision(reading, "reading", "reading_due")
    unusable = evidence.unusable_reason(ctx.goal_manager.revision)
    if advice is not None and unusable is None:
        _follow_allocation_focus(ctx, state, advice)
    plan = plan_for(state, request.goals)
    by_need = ctx.arbiter.choose(plan, state, time.monotonic()).action
    judgment = _judge(advice, unusable, candidates)
    if judgment.confident_choice is not None:
        return _Decision(
            judgment.confident_choice, "applied", judgment.reason, other_decider=by_need
        )
    fallback = select_fallback(candidates, state, ctx.goal_manager.allocation, request.goals)
    if fallback.id == "wait" and judgment.choice is not None and judgment.choice.id != "wait":
        # The list had nothing to do; Jev's best guess beats doing nothing.
        return _Decision(judgment.choice, "applied", "fallback_had_nothing", other_decider=by_need)
    return _Decision(
        fallback, _fallback_status(evidence.failure, advice), judgment.reason, other_decider=by_need
    )


def _stale_reason(
    request: PolicyRequest,
    advice: PolicyAdvice | None,
    latest: Perception,
    state: PolicyState,
    goal_revision: int,
) -> str | None:
    """Why Jev's answer no longer fits the latest frame, or None if it still does."""
    if advice is None:
        return "no_advice"
    if (
        advice.source_tick != request.source_tick
        or advice.source_captured_at != request.source_captured_at
    ):
        return "source_frame_mismatch"
    if request.source_input_revision != latest.input_revision:
        return "input_revision_changed"
    if request.goal_revision != goal_revision:
        return "goal_revision_changed"
    if request.state.age != state.age:
        return "age_changed"
    return None


def _judge(
    advice: PolicyAdvice | None,
    unusable_reason: str | None,
    candidates: tuple[ActionCandidate, ...],
) -> _Judgment:
    """Jev's pick on the latest frame, and whether it was sure enough to act on."""
    if advice is None or unusable_reason is not None:
        return _Judgment(unusable_reason or "no_advice")
    choice = find_candidate(candidates, advice.action_choice)
    if choice is None:
        return _Judgment("candidate_unavailable")
    if advice.action_confidence < config.policy_min_confidence:
        return _Judgment("low_confidence", choice)
    return _Judgment("eligible_on_latest_frame", choice, confident=True)


def _fallback_status(failure: str | None, advice: PolicyAdvice | None) -> str:
    if failure == "provider_timeout":
        return "timed_out"
    return "fallback" if failure is not None or advice is None else "rejected"


_RANKED_IN_LOG = 3


def _advice_details(advice: PolicyAdvice | None) -> dict[str, object]:
    """Jev's own answer, so a run review can see what it ranked, not just what ran."""
    if advice is None:
        return {}
    ranked = sorted(advice.action_probabilities.items(), key=itemgetter(1), reverse=True)
    return {
        "advised": advice.action_choice,
        "advised_confidence": round(advice.action_confidence, 2),
        "advised_ranking": {action: round(p, 2) for action, p in ranked[:_RANKED_IN_LOG]},
        "allocation_focus": advice.allocation_focus,
    }


def _log_outcome(
    source: Perception,
    execution: Perception,
    started_at: float,
    status: str,
    reason: str,
    **details: object,
) -> None:
    log.info(
        "policy_advice_outcome",
        status=status,
        reason=reason,
        source_tick=source.tick,
        execution_tick=execution.tick,
        revalidated=execution.tick != source.tick,
        state_age_ms=round(execution.age_ms),
        latency_ms=round((time.monotonic() - started_at) * 1000),
        **details,
    )


__all__ = ["act_loop", "act_once", "longest_hold", "settle_attempt"]
