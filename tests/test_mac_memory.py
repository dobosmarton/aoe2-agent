"""How the agent reads the memory the Mac has left."""

from __future__ import annotations

import sys

import pytest
from gameplay_agent.mac_memory import MemoryReading, agent_memory_mb, parse_reading

_HELD_MB = 200


def _printed(free: int, swap: float) -> str:
    return f"{free}\ntotal = 6144.00M  used = {swap:.2f}M  free = 1116.88M  (encrypted)\n"


def test_the_free_share_and_the_swap_are_read() -> None:
    assert parse_reading(_printed(61, 5027.12)) == MemoryReading(61, 5027.12)


@pytest.mark.parametrize("output", ["", "61", "unknown oid", "x\nused = 5.00M"])
def test_other_output_gives_no_reading(output: str) -> None:
    assert parse_reading(output) is None


@pytest.mark.parametrize(
    ("free", "swap", "low"),
    [(61, 500.0, False), (12, 500.0, True), (61, 9800.0, True)],
    ids=["room", "little memory", "much swap"],
)
def test_memory_is_low_with_little_free_or_much_swap(free: int, swap: float, low: bool) -> None:
    reading = parse_reading(_printed(free, swap))
    assert reading is not None and reading.is_low is low


@pytest.mark.skipif(sys.platform != "darwin", reason="reads a macOS counter")
def test_the_memory_of_the_agent_grows_with_what_it_holds() -> None:
    before = agent_memory_mb() or 0
    held = bytearray(b"x") * _HELD_MB * 1024 * 1024
    after = agent_memory_mb() or 0
    del held
    assert after - before >= 0.9 * _HELD_MB
