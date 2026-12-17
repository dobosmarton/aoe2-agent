"""A purchase is settled by its own evidence, and never blocks rebuilding forever."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[float]]:
    now = [1000.0]
    monkeypatch.setattr(ex, "_now", lambda: now[0])
    ledger = ex.ActionLedger()
    token = ex.bind_ledger(ledger)
    try:
        yield now
    finally:
        ex.unbind_ledger(token)


def _house(placed_at: float) -> ex._PendingPlacement:
    return ex._PendingPlacement(
        building_class="house",
        resource="wood",
        price=25,
        amount_before=100,
        noted_at_snapshot=1,
        operation_id=6,
        cap_before=5,
        settle_deadline=placed_at + ex._HOUSE_SETTLE_SECONDS,
    )


def _statuses() -> list[tuple[str, str]]:
    return [(o.action, o.status) for o in ex.current_ledger().outcomes]


def test_a_drop_before_the_deadline_pays_for_the_house(clock: list[float]) -> None:
    ex.current_ledger().pending_placements = [_house(clock[0])]
    clock[0] += 5
    ex._settle_pending_placements({"wood": 70}, 5)
    assert ("build_house", "purchased") in _statuses()
    assert "house" in ex.current_ledger().building_purchases


def test_a_later_purchases_spend_does_not_pay_for_an_unpaid_house(clock: list[float]) -> None:
    # Live: a house placed at 100 wood never spent; minutes later a lumber camp
    # took wood from 170 to 70, and 100 - 70 >= 25 "confirmed" the house.
    ex.current_ledger().pending_placements = [_house(clock[0])]
    for _ in range(ex._PLACEMENT_READINGS):
        clock[0] += 0.5
        ex._settle_pending_placements({"wood": 100}, 5)  # Fresh readings, no payment.
    ex._settle_pending_placements({"wood": 70}, 5)
    assert ("build_house", "purchased") not in _statuses()
    assert "house" not in ex.current_ledger().building_purchases


def test_a_first_reading_after_a_slow_refresh_still_pays(clock: list[float]) -> None:
    ex.current_ledger().pending_placements = [_house(clock[0])]
    clock[0] += ex._HOUSE_SETTLE_SECONDS + 5  # Perception stalled, then caught up.
    ex._settle_pending_placements({"wood": 70}, 5)
    assert ("build_house", "purchased") in _statuses()


def test_an_unseen_placement_is_abandoned_so_it_can_be_retried(clock: list[float]) -> None:
    ex.current_ledger().pending_placements = [_house(clock[0])]
    clock[0] += ex._HOUSE_SETTLE_SECONDS + ex._PLACEMENT_ABANDON_SECONDS + 1
    ex._settle_pending_placements({"wood": 100}, 5)
    assert ex.current_ledger().pending_placements == []
    assert ("build_house", "failed") in _statuses()


def test_a_house_completed_late_is_still_confirmed(clock: list[float]) -> None:
    ex.current_ledger().pending_placements = [_house(clock[0])]
    clock[0] += ex._HOUSE_SETTLE_SECONDS + 10
    ex._settle_pending_placements({"wood": 100}, 10)  # The cap rose by a whole house.
    assert ("build_house", "confirmed") in _statuses()


def test_a_purchase_never_completed_stops_blocking_a_rebuild(clock: list[float]) -> None:
    ledger = ex.current_ledger()
    ledger.building_purchases["house"] = ex._PurchasedBuilding(6, frozenset(), 5, clock[0])
    clock[0] += ex._HOUSE_COMPLETION_SECONDS - 1
    ex._expire_unfinished_purchases()
    assert "house" in ledger.building_purchases
    clock[0] += 2
    ex._expire_unfinished_purchases()
    assert "house" not in ledger.building_purchases
    assert ("build_house", "failed") in _statuses()


def test_other_buildings_get_longer_to_complete(clock: list[float]) -> None:
    ledger = ex.current_ledger()
    ledger.building_purchases["mill"] = ex._PurchasedBuilding(7, frozenset(), 0, clock[0])
    clock[0] += ex._HOUSE_COMPLETION_SECONDS + 1
    ex._expire_unfinished_purchases()
    assert "mill" in ledger.building_purchases


def _gather_food(clock: list[float], per_second: int) -> None:
    """Ten seconds of HUD readings, one a second, with food rising at `per_second`."""
    start = clock[0]
    for second in range(11):
        clock[0] = start + second
        ex.observe_hud(5, 10, {"food": 900 + per_second * second, "gold": 900}, villagers=5)


def test_a_purchase_short_by_what_income_could_hide_is_paid(clock: list[float]) -> None:
    # Game 13: Castle Age left food 787 short of its 800, with farms delivering.
    _gather_food(clock, per_second=10)
    clock[0] += 2.0
    verdict = ex._cost_verdict(
        cost=(("food", 800), ("gold", 200)),
        before={"food": 1000, "gold": 900},
        resources={"food": 213, "gold": 700},
        snapshot_count=ex.current_ledger().snapshot_count,
    )
    assert verdict == "confirmed"


def test_a_drop_of_half_the_price_is_not_paid_whatever_the_income(clock: list[float]) -> None:
    _gather_food(clock, per_second=100)
    clock[0] += 10.0
    verdict = ex._cost_verdict(
        cost=(("food", 800),),
        before={"food": 1900},
        resources={"food": 1500},
        snapshot_count=ex.current_ledger().snapshot_count,
    )
    assert verdict == "undecided"


def _knights(bought: dict[str, int], count: int) -> list[ex.Verdict]:
    """Settle `count` knights noted on the last reading, against the drop to `bought`."""
    snapshot = ex.current_ledger().snapshot_count
    claimed: dict[tuple[str, int, int], int] = {}
    return [
        ex._cost_verdict(
            cost=(("food", 60), ("gold", 75)),
            before={"food": 1000, "gold": 900},
            resources=bought,
            snapshot_count=snapshot,
            claimed_spend=claimed,
        )
        for _ in range(count)
    ]


def test_a_batch_short_by_what_income_could_hide_is_paid_in_full(clock: list[float]) -> None:
    # Game 14: four knights on one reading took gold down by exactly 300, and food
    # by 214 of 240, which left the fourth knight "uncertain".
    _gather_food(clock, per_second=10)
    clock[0] += 2.0
    assert _knights({"food": 786, "gold": 600}, 4) == ["confirmed"] * 4


def test_a_batch_unit_that_was_never_bought_stays_unpaid(clock: list[float]) -> None:
    _gather_food(clock, per_second=10)
    clock[0] += 2.0
    assert _knights({"food": 830, "gold": 675}, 4) == ["confirmed"] * 3 + ["undecided"]


def _press(tech: str, before: dict[str, int]) -> ex._PendingResearch:
    """Press `tech` against a HUD showing `before`."""
    ex.observe_hud(200, 200, before, villagers=99)
    pending = ex._note_pending_research(tech, ex._TECHS[tech])
    assert pending is not None
    return pending


def _read_each_second(clock: list[float], *amounts: dict[str, int]) -> None:
    for reading in amounts:
        clock[0] += 1.0
        ex.observe_hud(200, 200, reading, villagers=99)


def _gathering(food: int, gold: int, seconds: int) -> list[dict[str, int]]:
    """The bank rising with income and nothing spent, as after game 17's Paladin."""
    return [{"food": food + 13 * second, "gold": gold + 4 * second} for second in range(seconds)]


def _research_statuses(tech: str) -> list[str]:
    action = ex._research_action_id(tech)
    return [o.status for o in ex.current_ledger().outcomes if o.action == action]


def test_a_research_whose_cost_never_fell_is_missing_at_its_deadline(clock: list[float]) -> None:
    _press("paladin", {"food": 9000, "gold": 763})
    _read_each_second(clock, *_gathering(9013, 767, 31))
    assert _research_statuses("paladin") == ["pending", "failed"]


def test_a_missing_research_releases_what_it_reserved(clock: list[float]) -> None:
    _press("paladin", {"food": 9000, "gold": 763})
    _read_each_second(clock, *_gathering(9013, 767, 31))
    assert ex.current_ledger().reservations() == {}


def test_a_research_bought_under_income_is_bought_at_its_deadline(clock: list[float]) -> None:
    # Horse Collar in game 17: food fell 55 of its 75 and wood 55, both hidden by
    # income within seconds.
    _press("horse_collar", {"food": 933, "wood": 300})
    falls = {"food": 878, "wood": 245}
    _read_each_second(clock, falls, *({"food": 940 + s, "wood": 310 + s} for s in range(31)))
    assert _research_statuses("horse_collar") == ["pending", "purchased"]


def test_a_later_spend_does_not_buy_a_missing_research(clock: list[float]) -> None:
    # Loom in game 16 was "confirmed" eight minutes after a press that bought nothing.
    _press("paladin", {"food": 9000, "gold": 763})
    _read_each_second(clock, *_gathering(9013, 767, 31), {"food": 7000, "gold": 0})
    assert "purchased" not in _research_statuses("paladin")


def test_a_research_with_no_readings_to_judge_is_dropped(clock: list[float]) -> None:
    _press("paladin", {"food": 9000, "gold": 763})
    clock[0] += ex._RESEARCH_SETTLE_SECONDS + ex._RESEARCH_ABANDON_SECONDS
    ex.observe_hud(200, 200, {"food": 9500, "gold": 900}, villagers=99)
    assert ex.current_ledger().pending_research == []


def _train(unit: str, cost: tuple[tuple[str, int], ...]) -> None:
    ex.current_ledger().pending_training.append(
        ex._PendingTraining(
            unit=unit,
            cost=cost,
            before={"food": 1000, "gold": 900},
            settle_deadline=ex._now() + 10.0,
            operation_id=9,
        )
    )


def test_a_settled_soldier_is_counted_as_bought(clock: list[float]) -> None:
    _train("knight", (("food", 60), ("gold", 75)))
    ex._settle_pending_training({"food": 940, "gold": 825})
    assert ex.current_ledger().units_bought == {"knight": 1}


def test_a_soldier_never_paid_for_is_not_counted(clock: list[float]) -> None:
    _train("knight", (("food", 60), ("gold", 75)))
    clock[0] += 60.0
    ex._settle_pending_training({"food": 1000, "gold": 900})
    assert ex.current_ledger().units_bought == {}


def test_a_villager_is_not_counted_as_a_soldier(clock: list[float]) -> None:
    _train("villager", (("food", 50),))
    ex._settle_pending_training({"food": 950, "gold": 900})
    assert ex.current_ledger().units_bought == {}
