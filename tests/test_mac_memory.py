"""How the agent reads the memory the Mac has left."""

from __future__ import annotations

import pytest
from gameplay_agent.mac_memory import MemoryReading, parse_reading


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
