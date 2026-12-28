"""What the agent believes stands, and when it must stop believing it.

Evidence supports a belief or contradicts it. One contradiction only raises a doubt:
a key press can miss and a reading can lag. A second one, at another moment, makes
the thing count as lost. Strong evidence restores it at any time. A sighting is weak
evidence: the detector takes one building for another, and on 2026-12-27 a single look
brought a lost market back 9 times. So it takes several sightings over a while, and none
restores a thing that was once lost again after them. The rule is the same for every
building: nothing here knows one building from another.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, TypeAlias

BeliefState: TypeAlias = Literal["standing", "doubtful", "lost"]

# Contradictions this close together are one moment: a retry of the same press.
_SAME_MOMENT_SECONDS = 10.0
# How often, and over how long, a lost thing must be seen before it may stand again.
_SIGHTINGS_TO_DOUBT_LOSS = 5
_SIGHTED_SECONDS = 20.0


@dataclass(frozen=True, slots=True)
class Belief:
    state: BeliefState
    # When the state last changed (monotonic seconds), and what changed it.
    since: float
    evidence: str


@dataclass(frozen=True, slots=True)
class _Sightings:
    """How often a lost thing was seen since its loss, and when first."""

    count: int
    since: float

    def enough(self, now: float) -> bool:
        return self.count >= _SIGHTINGS_TO_DOUBT_LOSS and now - self.since >= _SIGHTED_SECONDS


@dataclass(slots=True)
class Beliefs:
    """The things the agent has seen evidence of, by name."""

    _held: dict[str, Belief] = field(default_factory=dict)
    _sightings: dict[str, _Sightings] = field(default_factory=dict)
    # Things that sightings brought back, and that were then lost all the same.
    _mistaken: set[str] = field(default_factory=set)
    _back_by_sight: set[str] = field(default_factory=set)

    def get(self, name: str) -> Belief | None:
        return self._held.get(name)

    def named(self, state: BeliefState) -> frozenset[str]:
        """Everything believed to be in `state`."""
        return frozenset(name for name, belief in self._held.items() if belief.state == state)

    def support(self, name: str, at: float, evidence: str) -> Belief | None:
        """Believe `name` stands. The new belief, or None if nothing changed."""
        self._mistaken.discard(name)
        self._back_by_sight.discard(name)
        held = self._held.get(name)
        if held is not None and held.state == "standing":
            return None
        return self._become(name, Belief("standing", at, evidence))

    def sight(self, name: str, at: float) -> Belief | None:
        """Take in a sighting of `name`, believed lost. Its belief once it may stand
        again, or None. It is then doubtful: one contradiction loses it again."""
        held = self._held.get(name)
        if held is None or held.state != "lost" or name in self._mistaken:
            return None
        earlier = self._sightings.get(name, _Sightings(0, at))
        seen = self._sightings[name] = replace(earlier, count=earlier.count + 1)
        if not seen.enough(at):
            return None
        self._back_by_sight.add(name)
        return self._become(name, Belief("doubtful", at, "seen standing"))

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
        if name in self._back_by_sight:
            self._back_by_sight.discard(name)
            self._mistaken.add(name)
        self._sightings.pop(name, None)
        return self._become(name, Belief("lost", at, evidence))

    def _become(self, name: str, belief: Belief) -> Belief:
        self._held[name] = belief
        return belief


__all__ = ["Belief", "BeliefState", "Beliefs"]
