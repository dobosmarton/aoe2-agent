"""One decision from one state.

The game, the replay of a recorded game and the town simulator all decide with this
function, so what a replay or a simulated town shows is what the agent does in a game.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .candidates import candidate_for
from .catalog import BY_ID
from .needs import plan_for
from .reading import due_reading

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .advice import PolicyGoal
    from .arbiter import Arbiter, Choice
    from .candidates import ActionCandidate
    from .plan import Option, Plan
    from .state import PolicyState


@dataclass(frozen=True, slots=True)
class Decided:
    """The action to run, and what it was chosen from."""

    candidate: ActionCandidate
    # Both are None for a due reading: it runs before any need is weighed.
    plan: Plan | None = None
    choice: Choice | None = None

    @property
    def option(self) -> Option | None:
        return None if self.choice is None else self.choice.option

    @property
    def need(self) -> str:
        """What the action serves, for people and logs."""
        if self.choice is None:
            return "reading_due"
        return "waiting" if self.choice.option is None else self.choice.option.need


def decide(
    state: PolicyState,
    goals: Sequence[PolicyGoal],
    arbiter: Arbiter,
    now: float,
    probabilities: Mapping[str, float],
) -> Decided:
    """A due reading, or else the arbiter's choice among the ways to every need."""
    if reading := due_reading(state):
        return Decided(reading)
    plan = plan_for(state, goals)
    choice = arbiter.choose(plan, state, now, probabilities)
    return Decided(candidate_for(BY_ID[choice.action], state), plan, choice)


__all__ = ["Decided", "decide"]
