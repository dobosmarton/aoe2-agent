"""How the agent notices that macOS slows it down."""

from __future__ import annotations

import asyncio
from itertools import cycle
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import process_speed
from gameplay_agent.process_speed import SpeedReading, measure_speed, watch_speed
from structlog.testing import capture_logs

if TYPE_CHECKING:
    from collections.abc import Iterable


class _SlowClock:
    """A clock on which each wait takes the next of the given times."""

    def __init__(self, waits: Iterable[float]) -> None:
        self._waits = cycle(waits)
        self._now = 0.0

    def sleep(self, _seconds: float) -> None:
        self._now += next(self._waits)

    def read(self) -> float:
        return self._now


def test_the_reading_is_the_middle_wait() -> None:
    clock = _SlowClock([0.012, 0.013, 0.9])

    assert measure_speed(clock.sleep, clock.read).wait_ms == pytest.approx(13)


@pytest.mark.parametrize(("wait_ms", "slowed"), [(13.0, False), (40.0, False), (104.0, True)])
def test_only_long_waits_mean_that_the_agent_is_slowed(wait_ms: float, slowed: bool) -> None:
    assert SpeedReading(wait_ms).is_slowed is slowed


async def _watch_until_logged() -> None:
    stop = asyncio.Event()
    watch = asyncio.create_task(watch_speed(stop))
    await asyncio.sleep(0.05)
    stop.set()
    await watch


@pytest.mark.parametrize(
    ("wait_ms", "event", "level"),
    [(12.0, "agent_speed", "info"), (104.0, "agent_slowed", "warning")],
    ids=["full speed", "slowed"],
)
def test_the_speed_is_logged_during_a_game(
    monkeypatch: pytest.MonkeyPatch, wait_ms: float, event: str, level: str
) -> None:
    monkeypatch.setattr(process_speed, "measure_speed", lambda: SpeedReading(wait_ms))
    with capture_logs() as logs:
        asyncio.run(_watch_until_logged())
    assert [(entry["event"], entry["log_level"]) for entry in logs] == [(event, level)]
