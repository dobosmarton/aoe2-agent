"""Which idle villagers can't get away from where they stand."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from gameplay_agent.policy.shut_in import IdleVillager, ShutInWatch, Work

if TYPE_CHECKING:
    from gameplay_agent.placement_rules import TownPlace

_GAP: TownPlace = (2.0, 1.0)
_BESIDE_THE_GAP: TownPlace = (2.7, 0.7)
_ELSEWHERE: TownPlace = (6.0, 1.0)


def _watch(
    *orders: Work,
    named_before: Work | None = None,
    seen_at: TownPlace = _GAP,
    seen_after: float = 4.0,
) -> ShutInWatch:
    """One villager that is idle again `seen_after` seconds after each of these orders."""
    watch = ShutInWatch()
    watch.note_selected(IdleVillager(_GAP, named_before), 0.0)
    for turn, work in enumerate(orders):
        watch.note_order(work, turn * seen_after)
        watch.note_selected(IdleVillager(seen_at, work), (turn + 1) * seen_after)
    return watch


def test_a_villager_idle_in_its_place_after_two_orders_is_shut_in() -> None:
    assert _watch("wood", "gold").is_shut_in(_GAP, 10.0)


def test_one_vain_order_can_be_chance() -> None:
    assert _watch("wood").count(10.0) == 0


def test_a_villager_moves_a_little_between_the_buildings() -> None:
    assert _watch("wood", "gold", seen_at=_BESIDE_THE_GAP).count(10.0) == 1


def test_a_villager_idle_at_another_place_got_away() -> None:
    assert _watch("wood", "gold", seen_at=_ELSEWHERE).count(10.0) == 0


def test_a_name_from_before_the_order_proves_nothing() -> None:
    """Of two idle lumberjacks at one place, the first can be at the trees by now."""
    assert _watch("wood", "wood", named_before="wood").count(10.0) == 0


def test_a_villager_seen_right_after_the_order_had_no_time_to_leave() -> None:
    assert _watch("wood", "gold", seen_after=0.9).count(10.0) == 0


def test_quick_orders_do_not_hide_a_villager_that_stays() -> None:
    orders: tuple[Work, ...] = ("wood", "gold")
    assert _watch(*orders * 3, seen_after=1.4).count(9.0) == 1


def test_another_villager_with_the_same_name_was_not_sent_away() -> None:
    """New villagers leave for food, and shepherds without work stand beside them."""
    watch = ShutInWatch()
    for turn in range(4):
        watch.note_selected(IdleVillager(_GAP, None), turn * 10.0)
        watch.note_order("food", turn * 10.0)
        watch.note_selected(IdleVillager(_BESIDE_THE_GAP, "food"), turn * 10.0 + 5.0)
    assert watch.count(40.0) == 0


def test_shepherds_that_leave_one_after_the_other_are_not_shut_in() -> None:
    """Each is still selected a moment after its order, where the next one waits."""
    watch = ShutInWatch()
    orders: tuple[Work, ...] = ("food", "wood")
    for turn, work in enumerate(orders * 3):
        watch.note_selected(IdleVillager(_GAP, "food"), turn * 5.0)
        watch.note_order(work, turn * 5.0)
        watch.note_selected(IdleVillager(_GAP, work), turn * 5.0 + 0.9)
    assert watch.count(30.0) == 0


def test_a_villager_with_another_name_did_not_get_the_order() -> None:
    watch = ShutInWatch()
    for turn in range(4):
        watch.note_selected(IdleVillager(_GAP, None), turn * 5.0)
        watch.note_order("wood", turn * 5.0)
    assert watch.count(20.0) == 0


def test_an_order_of_long_ago_proves_nothing() -> None:
    watch = _watch("wood")
    watch.note_order("gold", 5.0)
    watch.note_selected(IdleVillager(_GAP, "gold"), 300.0)
    assert watch.count(300.0) == 0


def test_somebody_tries_again_after_a_while() -> None:
    assert _watch("wood", "gold").count(400.0) == 0


def test_one_more_vain_order_is_enough_after_that() -> None:
    watch = _watch("wood", "gold")
    watch.note_order("wood", 400.0)
    watch.note_selected(IdleVillager(_GAP, "wood"), 404.0)
    assert watch.count(405.0) == 1


def test_nobody_is_shut_in_while_nobody_is_idle() -> None:
    watch = _watch("wood", "gold")
    watch.note_nobody_idle()
    assert watch.count(10.0) == 0


@pytest.mark.parametrize("work", ["wood", "building"])
def test_an_order_for_somebody_unknown_is_not_kept(work: Work) -> None:
    watch = _watch("gold")
    watch.note_selected(None, 5.0)
    watch.note_order(work, 5.0)
    watch.note_selected(IdleVillager(_GAP, work), 9.0)
    assert watch.count(10.0) == 0
