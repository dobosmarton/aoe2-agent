"""Who decides in a simulated town: the needs and the arbiter of the agent, or the ladder
it decided with before. The ladder lost to the Standard AI, so a scenario that both pass
proves little."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from ..policy.arbiter import Arbiter
from ..policy.candidates import feasible_candidates
from ..policy.controller import AgentController
from ..policy.decide import Decided, decide
from ..policy.fallback import select_fallback
from ..policy.reading import due_reading

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..policy.advice import PolicyGoal
    from ..policy.state import PolicyState


class Decider(Protocol):
    @property
    def arbiter(self) -> Arbiter:
        """What the decider remembers, for the decision log."""
        ...

    def decide(self, state: PolicyState, goals: Sequence[PolicyGoal], now: float) -> Decided: ...

    def record_attempt(self, decided: Decided, now: float) -> None: ...


@dataclass(slots=True)
class ByNeed:
    """The decider of the game, without Jev's probabilities."""

    arbiter: Arbiter = field(default_factory=Arbiter)

    def decide(self, state: PolicyState, goals: Sequence[PolicyGoal], now: float) -> Decided:
        return decide(state, goals, self.arbiter, now, {})

    def record_attempt(self, decided: Decided, now: float) -> None:
        if decided.option is not None:
            self.arbiter.record_attempt(decided.option, now)


@dataclass(slots=True)
class ByLadder:
    """The obligations and the fallback list that decided until 2026-12-27."""

    controller: AgentController = field(default_factory=AgentController)
    # The ladder has none; an empty one stands in the decision log.
    arbiter: Arbiter = field(default_factory=Arbiter)

    def decide(self, state: PolicyState, goals: Sequence[PolicyGoal], now: float) -> Decided:
        candidates = feasible_candidates(state)
        due = self.controller.overdue(state, candidates, state.allocation, now=now)
        return Decided(
            due
            or due_reading(state)
            or select_fallback(candidates, state, state.allocation, tuple(goals))
        )

    def record_attempt(self, decided: Decided, now: float) -> None:
        self.controller.record_attempt(decided.candidate.id)


__all__ = ["ByLadder", "ByNeed", "Decider"]
