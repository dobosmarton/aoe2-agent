"""When a fall in the number of villagers means that the base is attacked."""

from __future__ import annotations

import pytest
from gameplay_agent.policy.losses import VillagerWatch


def _dying(counts: list[int], every: float = 5.0) -> bool:
    watch = VillagerWatch()
    return any(watch.observe(count, index * every) for index, count in enumerate(counts))


@pytest.mark.parametrize(
    ("counts", "dying"),
    [
        ([60, 60, 57, 57], True),
        ([60, 60, 59, 59, 58, 58], True),
        ([60, 60, 59, 59, 59], False),
        ([60, 60, 6, 60, 60], False),
        ([60, 60, 90, 60, 60, 60], False),
        ([60, 61, 62, 63], False),
    ],
    ids=["three", "one after another", "only one", "read too low", "read too high", "growth"],
)
def test_villagers_die_when_the_count_falls_and_stays_down(counts: list[int], dying: bool) -> None:
    assert _dying(counts) is dying


def test_two_losses_far_apart_are_no_attack() -> None:
    assert not _dying([60, 60, 59, 59, 58, 58], every=60.0)
