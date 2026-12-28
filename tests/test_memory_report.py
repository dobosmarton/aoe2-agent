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
