"""Notice when macOS slows the agent down.

macOS turns on Game Mode while a game fills the screen, and moves other programs to the
background class. On 2026-12-29 a wait of 10 ms then took 104 ms, and the text reader
1,242 ms instead of 108 ms. A program can't refuse it: asking macOS for a latency-critical
activity changed nothing. Only the player can turn Game Mode off.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

import structlog

from .background import in_background

if TYPE_CHECKING:
    from collections.abc import Callable

log = structlog.stdlib.get_logger()

_WAIT_SECONDS = 0.01
_WAITS = 9
# At full speed the wait takes about 12 ms, and in the background class over 100 ms.
SLOWED_ABOVE_MS = 40.0
_BETWEEN_READINGS_SECONDS = 30.0
GAME_MODE_FIX = "press Command-Esc in the game, open the settings and turn Game Mode off"


@dataclass(frozen=True, slots=True)
class SpeedReading:
    """How long a wait of 10 ms really takes now."""

    wait_ms: float

    @property
    def is_slowed(self) -> bool:
        return self.wait_ms > SLOWED_ABOVE_MS


def measure_speed(
    sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.perf_counter
) -> SpeedReading:
    """The middle of a few short waits. It blocks its thread for about 0.1 s, or 1 s when
    the agent is slowed."""
    return SpeedReading(statistics.median(_waited_ms(sleep, clock) for _ in range(_WAITS)))


def _waited_ms(sleep: Callable[[float], None], clock: Callable[[], float]) -> float:
    started = clock()
    sleep(_WAIT_SECONDS)
    return (clock() - started) * 1000


async def watch_speed(stop: asyncio.Event) -> None:
    """Log the speed twice a minute until `stop`, with a warning while macOS slows the
    agent."""
    while not stop.is_set():
        _report(await in_background(measure_speed))
        with suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=_BETWEEN_READINGS_SECONDS)


def _report(reading: SpeedReading) -> None:
    said = log.bind(wait_ms=round(reading.wait_ms, 1))
    if reading.is_slowed:
        said.warning("agent_slowed", fix=GAME_MODE_FIX)
        return
    said.info("agent_speed")


__all__ = ["GAME_MODE_FIX", "SLOWED_ABOVE_MS", "SpeedReading", "measure_speed", "watch_speed"]
