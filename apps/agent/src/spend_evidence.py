"""How much of a purchase income can hide between two HUD readings.

A purchase is proved paid when its resources fall by its full price between the
reading before it and a reading after. Gathering adds to the bank in between, so a
paid purchase often shows a smaller drop: in game 13, 42 paid purchases stayed
"uncertain" with one resource 1-19% short (Castle Age 787 of 800 food, a Capped Ram
243 of 300 wood). The allowance is what the income seen just before the purchase
could have added in the time between the two readings, capped at a share of the
price, so a purchase that wasn't paid can't be confirmed by income alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .policy.catalog import Resource

# Income is measured over the readings in this long before the purchase.
_RATE_WINDOW_SECONDS = 20.0
# Long enough to hold the rate window before any purchase still being settled.
_KEPT_SECONDS = 60.0
# Deliveries come in bursts of a villager's load, so the income between two
# readings can run above its average.
_INCOME_MARGIN = 1.5
# The most of what is owed income may account for: a drop under three quarters of
# it proves nothing.
_ALLOWANCE_SHARE = 0.25
# A fall is judged on the reading before a purchase and at least three after it.
_FALL_READINGS = 4


@dataclass(frozen=True, slots=True)
class ResourceReading:
    """The resources one HUD reading showed, and when."""

    snapshot: int
    at: float
    amounts: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class ResourceTrace:
    """The HUD readings of the last minute."""

    readings: tuple[ResourceReading, ...] = ()

    def with_reading(self, reading: ResourceReading) -> ResourceTrace:
        since = reading.at - _KEPT_SECONDS
        kept = tuple(earlier for earlier in self.readings if earlier.at >= since)
        return ResourceTrace((*kept, reading))

    def income_rate(self, kind: Resource, until: float) -> float:
        """What `kind` rose by per second over the window ending at `until`.

        Only rises count: a fall is a purchase, which tells nothing of income.
        """
        window = [
            reading
            for reading in self.readings
            if until - _RATE_WINDOW_SECONDS <= reading.at <= until and kind in reading.amounts
        ]
        if len(window) < 2 or window[-1].at <= window[0].at:
            return 0.0
        rises = sum(
            max(after.amounts[kind] - before.amounts[kind], 0) for before, after in pairwise(window)
        )
        return rises / (window[-1].at - window[0].at)

    def allowance(self, kind: Resource, owed: int, since_snapshot: int, now: float) -> int:
        """How much of `owed` income could hide since the reading `since_snapshot`.

        `owed` is all that was bought against that reading: purchases sharing it
        share one drop, so they share one allowance.
        """
        baseline = next(
            (reading for reading in self.readings if reading.snapshot == since_snapshot), None
        )
        if baseline is None:
            return 0
        hidden = self.income_rate(kind, baseline.at) * max(now - baseline.at, 0.0)
        return min(int(hidden * _INCOME_MARGIN), int(owed * _ALLOWANCE_SHARE))

    def largest_fall(self, kind: Resource, since_snapshot: int) -> int | None:
        """The most `kind` fell between two readings in a row, from the reading
        `since_snapshot` on; None with too few readings of it to tell.

        A purchase shows as one fall of about its price, whatever income adds
        before and after, so this is read where the net drop is hidden by income.
        """
        start = next(
            (
                index
                for index, reading in enumerate(self.readings)
                if reading.snapshot == since_snapshot
            ),
            None,
        )
        if start is None:
            return None
        amounts = [
            reading.amounts[kind] for reading in self.readings[start:] if kind in reading.amounts
        ]
        if len(amounts) < _FALL_READINGS:
            return None
        return max(max(before - after for before, after in pairwise(amounts)), 0)
