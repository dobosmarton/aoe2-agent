"""Whether villagers die: they work in and around the base, so then it is under attack.

Soldiers don't count: they also die in the agent's own attacks. In the 2 recorded games
villagers died only while enemies were in the base.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

# This many villagers lost within this long are an attack; a boar or a wolf takes one.
_LOSSES_THAT_COUNT = 2
_WINDOW_SECONDS = 60.0


@dataclass(slots=True)
class VillagerWatch:
    """The number of villagers, the most there were, and those lost lately."""

    _level: int | None = None
    _previous: int = 0
    # The most villagers 2 readings in a row agreed on.
    most: int = 0
    # When each villager was lost, the latest last.
    _lost_at: deque[float] = field(default_factory=lambda: deque(maxlen=_LOSSES_THAT_COUNT))

    def observe(self, villagers: int, at: float) -> bool:
        """Take in one reading; whether it shows that villagers are dying.

        A single low reading can be a digit read wrongly, so 2 in a row must agree.
        """
        if self._level is None:
            self._level = self._previous = villagers
            return False
        lower, higher = sorted((villagers, self._previous))
        lost = self._level - higher
        self._previous = villagers
        self._level = higher if lost > 0 else max(self._level, lower)
        self.most = max(self.most, lower)
        self._lost_at.extend([at] * max(lost, 0))
        return lost > 0 and self._many_lately(at)

    def dying(self, at: float) -> bool:
        """Whether so many villagers were lost within the last minute that it is an attack."""
        return self._many_lately(at)

    def _many_lately(self, at: float) -> bool:
        enough = len(self._lost_at) == _LOSSES_THAT_COUNT
        return enough and at - self._lost_at[0] <= _WINDOW_SECONDS


__all__ = ["VillagerWatch"]
