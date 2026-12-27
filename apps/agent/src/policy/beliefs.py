"""What the agent believes stands, and when it must stop believing it.

Evidence supports a belief or contradicts it. One contradiction only raises a doubt:
a key press can miss and a reading can lag. A second one, at another moment, makes
the thing count as lost. New supporting evidence restores it at any time. The rule
is the same for every building: nothing here knows one building from another.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias

BeliefState: TypeAlias = Literal["standing", "doubtful", "lost"]

# Contradictions this close together are one moment: a retry of the same press.
_SAME_MOMENT_SECONDS = 10.0


@dataclass(frozen=True, slots=True)
class Belief:
    state: BeliefState
    # When the state last changed (monotonic seconds), and what changed it.
    since: float
    evidence: str


@dataclass(slots=True)
class Beliefs:
    """The things the agent has seen evidence of, by name."""

    _held: dict[str, Belief] = field(default_factory=dict)

    def get(self, name: str) -> Belief | None:
        return self._held.get(name)

    def named(self, state: BeliefState) -> frozenset[str]:
        """Everything believed to be in `state`."""
        return frozenset(name for name, belief in self._held.items() if belief.state == state)

    def support(self, name: str, at: float, evidence: str) -> Belief | None:
        """Believe `name` stands. The new belief, or None if nothing changed."""
        held = self._held.get(name)
        if held is not None and held.state == "standing":
            return None
        return self._become(name, Belief("standing", at, evidence))

    def contradict(self, name: str, at: float, evidence: str) -> Belief | None:
        """Doubt `name`, or give it up. The new belief, or None if nothing changed.

        A thing never believed to stand can't be lost.
        """
        held = self._held.get(name)
        if held is None or held.state == "lost":
            return None
        if held.state == "standing":
            return self._become(name, Belief("doubtful", at, evidence))
        if at - held.since < _SAME_MOMENT_SECONDS:
            return None
        return self._become(name, Belief("lost", at, evidence))

    def _become(self, name: str, belief: Belief) -> Belief:
        self._held[name] = belief
        return belief


__all__ = ["Belief", "BeliefState", "Beliefs"]
