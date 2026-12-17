"""What the TypeSafe adapter sends Jev for a policy state, caught by a fake client."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

from gameplay_agent.policy.advice import PolicyRequest
from gameplay_agent.policy.candidates import feasible_candidates
from gameplay_agent.providers.typesafe_policy import TypeSafePolicyAdvisor
from typesafe_sdk import ChoiceAnswer, SystemOneResponse, Usage

if TYPE_CHECKING:
    from gameplay_agent.policy.state import PolicyState
    from typesafe_sdk import JSONContent, Question


class _Client:
    """Keeps each state it is sent and answers wait."""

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


def as_mapping(value: object) -> Mapping[str, object]:
    """Narrow an SDK JSON value after validating the shape under test."""
    assert isinstance(value, Mapping)
    return cast("Mapping[str, object]", value)


def jev_game(state: PolicyState) -> Mapping[str, object]:
    """The `game` object Jev is sent for `state`, with every feasible action offered."""
    client = _Client()
    advisor = TypeSafePolicyAdvisor(
        api_key="unused", model="jev", timeout_seconds=1.0, client=client
    )
    _ = asyncio.run(advisor.advise(PolicyRequest(1, 1.0, state, feasible_candidates(state), ())))
    return as_mapping(as_mapping(client.states[0])["game"])
