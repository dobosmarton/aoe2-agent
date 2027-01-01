"""A resource reading that jumps is held back until it has held steady."""

from __future__ import annotations

import pytest
from gameplay_agent.reading_filter import ReadingFilter


def _feed(
    *readings: dict[str, object], every: float = 1.0, owed: dict[str, int] | None = None
) -> list[frozenset[str]]:
    """What each reading held back, the readings taken `every` seconds apart."""
    reading_filter = ReadingFilter()
    held: list[frozenset[str]] = []
    for number, reading in enumerate(readings):
        reading_filter, held_back = reading_filter.admit(reading, number * every, owed or {})
        held.append(held_back)
    return held


def test_the_first_reading_is_accepted() -> None:
    assert _feed({"food": 4383}) == [frozenset()]


def test_a_small_change_is_accepted() -> None:
    assert _feed({"food": 4383}, {"food": 4200})[-1] == frozenset()


def test_a_dropped_digit_is_held_back() -> None:
    # Game 13: 4,383 food read as 35 for one frame.
    assert _feed({"food": 4383}, {"food": 35})[-1] == {"food"}


def test_after_a_misread_the_true_value_is_accepted() -> None:
    assert _feed({"food": 4383}, {"food": 35}, {"food": 4390})[-1] == frozenset()


def test_a_real_jump_is_accepted_once_it_has_held_steady() -> None:
    # Castle Age spends 800 of 1,000 food.
    assert _feed({"food": 1000}, {"food": 200}, {"food": 210}, every=2.0)[-1] == frozenset()


def test_a_jump_seen_twice_in_quick_succession_is_still_held() -> None:
    # Game 13: gold 436 read as 9 on two readings a second apart.
    readings = ({"gold": 436}, {"gold": 9}, {"gold": 9})
    assert _feed(*readings, every=0.5)[-1] == {"gold"}


def test_a_jump_the_next_reading_contradicts_stays_held() -> None:
    assert _feed({"food": 1000}, {"food": 200}, {"food": 9000})[-1] == {"food"}


def test_a_change_within_the_floor_is_never_a_jump() -> None:
    # A barracks takes 175 of 300 wood: most of the bank, but no misread.
    assert _feed({"wood": 300}, {"wood": 125})[-1] == frozenset()


def test_each_resource_is_judged_alone() -> None:
    assert _feed({"food": 4383, "gold": 900}, {"food": 35, "gold": 880})[-1] == {"food"}


def test_a_missing_resource_keeps_its_last_value() -> None:
    assert _feed({"food": 4383}, {}, {"food": 35})[-1] == {"food"}


@pytest.mark.parametrize("now", [509, 548])
def test_the_price_of_an_open_purchase_is_no_jump(now: int) -> None:
    """On 2026-12-31 a castle took 650 of 1,159 stone, and the reading was held back."""
    assert _feed({"stone": 1159}, {"stone": now}, owed={"stone": 650})[-1] == frozenset()


@pytest.mark.parametrize("now", [15, 1809])
def test_another_jump_is_held_while_a_purchase_is_open(now: int) -> None:
    assert _feed({"stone": 1159}, {"stone": now}, owed={"stone": 650})[-1] == {"stone"}


def test_a_purchase_explains_only_the_resource_it_costs() -> None:
    assert _feed({"food": 1159}, {"food": 509}, owed={"stone": 650})[-1] == {"food"}
