"""Pure construction of frame-local policy requests."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING

from ..config import config
from ..entity_snapshot import POLICY_SPATIAL_AGE_SECONDS
from ..entity_utils import extract_attrs
from ..executor import pending_placement_counts
from .advice import PolicyGoal, PolicyRequest
from .allocation import for_state
from .candidates import candidate_for, feasible_candidates
from .catalog import BY_ID
from .needs import plan_for
from .state import PolicyState, from_game_state

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..goals import Goal
    from ..loops.context import LoopContext
    from ..loops.snapshot import Perception
    from .candidates import ActionCandidate
    from .plan import Plan


def policy_request(ctx: LoopContext, frame: Perception) -> PolicyRequest:
    """Build the narrow, immutable question for one exact perception frame."""
    state = state_for_frame(ctx, frame)
    goals = open_goals(ctx)
    return build_policy_request(
        source_tick=frame.tick,
        source_captured_at=frame.captured_at,
        state=state,
        goals=goals,
        source_input_revision=frame.input_revision,
        goal_revision=ctx.goal_manager.revision,
        recent_failures=tuple(ctx.ledger.recent_failures) if ctx.ledger is not None else (),
        plan=plan_for(state, goals) if config.decider == "needs" else None,
    )


def open_goals(ctx: LoopContext) -> tuple[PolicyGoal, ...]:
    """The strategist's active goals, as the policy reads them."""
    return policy_goals(ctx.goal_manager.active_goals)


def policy_goals(goals: Iterable[Goal]) -> tuple[PolicyGoal, ...]:
    """What the policy reads of each goal."""
    return tuple(
        PolicyGoal(
            name=goal.name,
            metric=goal.metric,
            target=str(goal.target),
            priority=goal.priority,
            progress=goal.progress,
        )
        for goal in goals
    )


def build_policy_request(
    *,
    source_tick: int,
    source_captured_at: float,
    state: PolicyState,
    goals: tuple[PolicyGoal, ...],
    source_input_revision: int = 0,
    goal_revision: int = 0,
    recent_failures: tuple[str, ...] = (),
    plan: Plan | None = None,
) -> PolicyRequest:
    """Build a request from immutable domain values without side effects.

    With a plan, only the actions that serve a need are asked about.
    """
    return PolicyRequest(
        source_tick=source_tick,
        source_captured_at=source_captured_at,
        state=state,
        candidates=feasible_candidates(state) if plan is None else serving_candidates(plan, state),
        goals=goals,
        source_input_revision=source_input_revision,
        goal_revision=goal_revision,
        recent_failures=recent_failures,
        plan=plan,
    )


def serving_candidates(plan: Plan, state: PolicyState) -> tuple[ActionCandidate, ...]:
    """The plan's options as candidates, and the choice to wait."""
    actions = ("wait", *(option.action for option in plan.options))
    return tuple(candidate_for(BY_ID[action], state) for action in actions)


def state_for_frame(ctx: LoopContext, frame: Perception) -> PolicyState:
    """Create the actor and advisor's common state from one perception."""
    entities = list(frame.entities)
    visible_classes = frozenset(extract_attrs(entity).class_name for entity in entities)
    spatial_valid = frame.spatial_valid and (
        frame.capture_id < 0
        or (
            frame.spatial_captured_at is not None
            and time.monotonic() - frame.spatial_captured_at <= POLICY_SPATIAL_AGE_SECONDS
        )
    )
    if frame.world is not None:
        state = replace(frame.world, visible_classes=visible_classes, spatial_valid=spatial_valid)
    else:
        state = replace(
            from_game_state(
                ctx.memory.game_state,
                captured_at=frame.captured_at,
                villager_jobs=ctx.memory.game_state.worker_counts,
                pending_buildings=frozenset(pending_placement_counts()),
                known_resources=ctx.goal_manager.observed_resource_fields,
            ),
            population_known=ctx.goal_manager.observed_population,
            visible_classes=visible_classes,
            spatial_valid=spatial_valid,
        )
    if ctx.ledger is not None:
        # A hold set after this frame was made counts too: without it, an action that
        # just failed was ordered again at once, and the refusal counted as a failure.
        held_now = ctx.ledger.held_actions(time.monotonic())
        state = replace(state, suppressed_actions=state.suppressed_actions | held_now)
    return replace(state, allocation=for_state(state, ctx.goal_manager.allocation))


__all__ = [
    "build_policy_request",
    "open_goals",
    "policy_request",
    "serving_candidates",
    "state_for_frame",
]
