"""A context, a frame and policy advisors for the tests of the act loop."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from gameplay_agent.goal_logger import GoalLogger
from gameplay_agent.goals import GoalManager
from gameplay_agent.loops.context import LoopContext
from gameplay_agent.loops.snapshot import Perception
from gameplay_agent.memory import AgentMemory
from gameplay_agent.policy.advice import PolicyAdvice, readonly_probabilities
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.providers.policy import PolicyAdvisorError

from tests.factories import make_entity as _ent
from tests.loop_fakes import FakeActuator, FakeSource

if TYPE_CHECKING:
    from pathlib import Path

    from gameplay_agent.executor import ActionLedger
    from gameplay_agent.policy.advice import PolicyRequest


def act_context(
    tmp_path: Path, actuator: FakeActuator | None = None, ledger: ActionLedger | None = None
) -> LoopContext:
    return LoopContext(
        memory=AgentMemory(),
        goal_manager=GoalManager(),
        goal_logger=GoalLogger(tmp_path),
        source=FakeSource(),
        actuator=actuator if actuator is not None else FakeActuator(),
        ledger=ledger,
    )


def idle_frame(tick: int = 1) -> Perception:
    """A frame with a known idle worker and visible food."""
    return Perception(
        entities=(_ent("town_center", (0.0, 0.0)), _ent("sheep", (10.0, 10.0))),
        world=PolicyState(
            food=100,
            wood=100,
            population=22,
            population_cap=30,
            villagers_ordered=30,
            buildings_seen=frozenset({"mill", "lumber_camp"}),
            idle_present=True,
        ),
        tick=tick,
    )


def advice_for(
    request: PolicyRequest,
    *,
    action: str = "build_house",
    confidence: float = 0.9,
) -> PolicyAdvice:
    return PolicyAdvice(
        source_tick=request.source_tick,
        source_captured_at=request.source_captured_at,
        model="jev-1.13.0",
        action_choice=action,  # pyright: ignore[reportArgumentType]
        action_confidence=confidence,
        action_probabilities=readonly_probabilities({action: confidence}),
        allocation_focus="wood",
        allocation_confidence=0.9,
        allocation_probabilities=readonly_probabilities({"wood": 0.9}),
    )


class FixedAdvisor:
    def __init__(
        self, *, confidence: float = 0.9, fail: bool = False, action: str = "build_house"
    ) -> None:
        self.confidence = confidence
        self.fail = fail
        self.action = action
        self.requests: list[PolicyRequest] = []
        self.closed = False

    async def advise(self, request: PolicyRequest) -> PolicyAdvice:
        self.requests.append(request)
        if self.fail:
            raise PolicyAdvisorError("service unavailable")
        return advice_for(request, action=self.action, confidence=self.confidence)

    async def aclose(self) -> None:
        self.closed = True


class SilentAdvisor(FixedAdvisor):
    async def advise(self, request: PolicyRequest) -> PolicyAdvice:
        self.requests.append(request)
        await asyncio.Event().wait()
        raise AssertionError("unreachable")
