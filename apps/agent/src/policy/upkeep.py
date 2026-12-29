"""Which building to repair next, and which to look at for damage.

A building's life shows only while it is selected, so every selection is a reading. After
enemies were near, each building that a key reaches gets one more look, and one every few
minutes while they stay. Several buildings of a kind take turns. Nothing here knows one
building from another, except those that defend the base, which come first.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from .traits import DEFENSIVE_BUILDINGS

if TYPE_CHECKING:
    from collections.abc import Mapping

# Below this share of its life a building is worth a villager's time.
WORTH_REPAIR = 0.9
# How long one more villager gets to change something before the next one is sent.
_WORK_SECONDS = 40.0
# After this many tries in a row that raised nothing, the building is left alone.
_TRIES_IN_VAIN = 3
_REST_SECONDS = 300.0
# Enemies can stay near the base for an hour: a look at each building this often is enough.
_SECONDS_BETWEEN_LOOKS = 240.0


@dataclass(frozen=True, slots=True)
class RepairJob:
    """A building to go to, and the life it had when last seen; None to look at it."""

    building: str
    life: float | None = None


@dataclass(frozen=True, slots=True)
class _Record:
    life: float
    seen_at: float
    # When a repair was last tried, and the tries since the life last rose.
    tried_at: float = -math.inf
    tries: int = 0

    def resting(self, now: float) -> bool:
        wait = _REST_SECONDS if self.tries >= _TRIES_IN_VAIN else _WORK_SECONDS
        return now - self.tried_at < wait


@dataclass(slots=True)
class UpkeepBook:
    """The life of each building as last seen, and when the base was last in danger."""

    _records: dict[str, _Record] = field(default_factory=dict)
    # Looks that found a building of each kind in order: the next look is at the next one.
    _looks: Counter[str] = field(default_factory=Counter)
    _danger_at: float = -math.inf

    def note_danger(self, at: float) -> None:
        """Enemies are near the base: what was seen before says little about its state."""
        self._danger_at = at

    def note_life(self, building: str, life: float, at: float) -> None:
        """`building` was selected and showed this share of its life."""
        earlier = self._records.get(building)
        if earlier is None:
            self._records[building] = _Record(life, at)
            return
        tries = 0 if life > earlier.life else earlier.tries
        self._records[building] = replace(earlier, life=life, seen_at=at, tries=tries)

    def note_in_order(self, building: str) -> None:
        """A look found the `building` it was at in order."""
        self._looks[building] += 1

    def buildings_to_pass(self, building: str, standing: int) -> int:
        """How many of the kind come before the one to look at: they take turns, and one
        that is damaged keeps its turn until it is repaired."""
        return self._looks[building] % max(standing, 1)

    def note_try(self, building: str, at: float) -> None:
        """The agent tries to repair `building`. It counts even when no villager could be
        sent, so that another building gets its turn."""
        record = self._records.get(building)
        if record is not None:
            self._records[building] = replace(record, tried_at=at, tries=record.tries + 1)

    def tries_in_vain(self, building: str) -> int:
        """How many tries in a row left the life of `building` as it was."""
        record = self._records.get(building)
        return 0 if record is None else record.tries

    def next_job(self, standing: Mapping[str, int], now: float) -> RepairJob | None:
        """The most damaged building, else one nobody looked at since the last danger.
        `standing` is how many there are of each kind."""
        damaged = [
            RepairJob(name, record.life)
            for name, record in self._records.items()
            if name in standing and record.life < WORTH_REPAIR and not record.resting(now)
        ]
        if damaged:
            return min(damaged, key=lambda job: (job.building not in DEFENSIVE_BUILDINGS, job.life))
        unseen = [name for name, count in standing.items() if self._look_due(name, count, now)]
        if not unseen:
            return None
        return RepairJob(min(unseen, key=self._look_order))

    def _look_due(self, building: str, count: int, now: float) -> bool:
        seen_at = self._seen_at(building)
        wait = _SECONDS_BETWEEN_LOOKS / max(count, 1)
        return seen_at < self._danger_at and now - seen_at >= wait

    def _seen_at(self, building: str) -> float:
        record = self._records.get(building)
        return -math.inf if record is None else record.seen_at

    def _look_order(self, building: str) -> tuple[bool, float, str]:
        return (building not in DEFENSIVE_BUILDINGS, self._seen_at(building), building)


__all__ = ["WORTH_REPAIR", "RepairJob", "UpkeepBook"]
