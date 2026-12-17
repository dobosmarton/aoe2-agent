"""Income seen before a purchase may account for part of its price, never most of it."""

from __future__ import annotations

from types import MappingProxyType

from gameplay_agent.spend_evidence import ResourceReading, ResourceTrace


def _trace(*steps: tuple[float, int]) -> ResourceTrace:
    trace = ResourceTrace()
    for snapshot, (at, food) in enumerate(steps):
        trace = trace.with_reading(ResourceReading(snapshot, at, MappingProxyType({"food": food})))
    return trace


# Food rising 10 a second for ten seconds, the last reading being the baseline.
_GATHERING = _trace(*((float(second), 1000 + 10 * second) for second in range(11)))
_BASELINE = 10


def test_income_is_the_rise_per_second() -> None:
    assert _GATHERING.income_rate("food", 10.0) == 10.0


def test_a_purchase_is_not_income() -> None:
    trace = _trace((0.0, 1000), (1.0, 200), (2.0, 210))
    assert trace.income_rate("food", 2.0) == 5.0


def test_income_could_hide_what_it_adds_between_the_readings() -> None:
    # 10 a second for 2 seconds, with a margin of half again for bursty deliveries.
    assert _GATHERING.allowance("food", owed=800, since_snapshot=_BASELINE, now=12.0) == 30


def test_income_never_accounts_for_more_than_a_quarter_of_the_price() -> None:
    assert _GATHERING.allowance("food", owed=100, since_snapshot=_BASELINE, now=30.0) == 25


def test_without_the_baseline_reading_nothing_is_allowed() -> None:
    assert _GATHERING.allowance("food", owed=800, since_snapshot=99, now=12.0) == 0


def test_without_income_nothing_is_allowed() -> None:
    idle = _trace((0.0, 500), (5.0, 500), (10.0, 500))
    assert idle.allowance("food", owed=800, since_snapshot=2, now=12.0) == 0


def test_readings_older_than_a_minute_are_dropped() -> None:
    trace = _trace((0.0, 0), (100.0, 0))
    assert [reading.at for reading in trace.readings] == [100.0]


def test_the_largest_fall_is_one_purchase_within_rising_income() -> None:
    # Horse Collar in game 17: food fell 55 between two readings, then rose past
    # where it had been.
    trace = _trace((0.0, 933), (1.0, 878), (2.0, 888), (3.0, 938), (4.0, 948))
    assert trace.largest_fall("food", 0) == 55


def test_a_rising_bank_has_fallen_by_nothing() -> None:
    assert _GATHERING.largest_fall("food", 0) == 0


def test_a_fall_needs_three_readings_after_the_baseline() -> None:
    trace = _trace((0.0, 900), (1.0, 100), (2.0, 110))
    assert trace.largest_fall("food", 0) is None


def test_a_fall_before_the_baseline_does_not_count() -> None:
    trace = _trace((0.0, 900), (1.0, 100), (2.0, 110), (3.0, 120), (4.0, 130), (5.0, 140))
    assert trace.largest_fall("food", 1) == 0


def test_without_the_baseline_reading_no_fall_is_known() -> None:
    assert _GATHERING.largest_fall("food", 99) is None
