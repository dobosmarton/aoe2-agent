"""What the log says about the memory of the Mac before a game."""

from __future__ import annotations

import asyncio

import pytest
from gameplay_agent import game_loop
from gameplay_agent.mac_memory import MemoryReading
from structlog.testing import capture_logs


@pytest.mark.parametrize(
    ("reading", "event", "level"),
    [
        (MemoryReading(12, 5000.0), "memory_low", "warning"),
        (MemoryReading(61, 500.0), "memory_ok", "info"),
        (None, "memory_unread", "debug"),
    ],
    ids=["little is left", "enough is left", "unread"],
)
def test_the_memory_is_reported_before_a_game(
    monkeypatch: pytest.MonkeyPatch, reading: MemoryReading | None, event: str, level: str
) -> None:
    monkeypatch.setattr(game_loop, "read_memory", lambda: reading)
    with capture_logs() as logs:
        asyncio.run(game_loop._report_memory())
    assert [(entry["event"], entry["log_level"]) for entry in logs] == [(event, level)]


async def _watch_until_logged() -> None:
    stop = asyncio.Event()
    watch = asyncio.create_task(game_loop._watch_memory(stop))
    await asyncio.sleep(0.05)
    stop.set()
    await watch


@pytest.mark.parametrize(
    ("reading", "logged"), [(MemoryReading(61, 500.0), 1), (None, 0)], ids=["a Mac", "unread"]
)
def test_the_memory_is_logged_during_a_game(
    monkeypatch: pytest.MonkeyPatch, reading: MemoryReading | None, logged: int
) -> None:
    monkeypatch.setattr(game_loop, "read_memory", lambda: reading)
    with capture_logs() as logs:
        asyncio.run(_watch_until_logged())
    assert sum(entry["event"] == "memory_use" for entry in logs) == logged
