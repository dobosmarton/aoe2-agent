"""Which building is looked at and repaired next."""

from __future__ import annotations

import pytest
from gameplay_agent.policy.upkeep import RepairJob, UpkeepBook

_STANDING = {"barracks": 1, "castle": 1, "stable": 1}


def _book(**lives: float) -> UpkeepBook:
    book = UpkeepBook()
    for building, life in lives.items():
        book.note_life(building, life, at=10.0)
    return book


def _looks(book: UpkeepBook, at: float) -> list[str]:
    """The buildings looked at one after another from `at` on, all of them undamaged."""
    looks: list[str] = []
    while (job := book.next_job(_STANDING, at)) is not None:
        looks.append(job.building)
        book.note_life(job.building, 1.0, at)
    return looks


@pytest.mark.parametrize(
    ("lives", "building"),
    [
        ({"barracks": 0.4, "stable": 0.2}, "stable"),
        ({"barracks": 0.2, "castle": 0.7}, "castle"),
    ],
    ids=["least life", "defends the base"],
)
def test_the_building_most_in_need_is_repaired_first(
    lives: dict[str, float], building: str
) -> None:
    assert _book(**lives).next_job(_STANDING, 20.0) == RepairJob(building, lives[building])


def test_a_building_that_is_gone_is_not_repaired() -> None:
    assert _book(market=0.2).next_job(_STANDING, 20.0) is None


def test_undamaged_buildings_in_peace_need_nothing() -> None:
    assert _book(barracks=1.0, castle=0.95, stable=1.0).next_job(_STANDING, 20.0) is None


def test_after_danger_each_building_gets_a_look() -> None:
    book = _book(barracks=1.0, castle=1.0, stable=1.0)
    book.note_danger(300.0)
    assert _looks(book, 310.0) == ["castle", "barracks", "stable"]


def test_a_danger_that_lasts_does_not_repeat_the_looks_at_once() -> None:
    book = UpkeepBook()
    book.note_danger(300.0)
    _looks(book, 310.0)
    book.note_danger(400.0)
    assert book.next_job(_STANDING, 401.0) is None


def test_several_of_a_kind_are_looked_at_more_often() -> None:
    book = UpkeepBook()
    book.note_danger(300.0)
    book.note_life("castle", 1.0, 310.0)
    book.note_danger(400.0)
    assert book.next_job({"castle": 3}, 401.0) == RepairJob("castle")


def test_several_of_a_kind_take_turns() -> None:
    book = UpkeepBook()
    turns: list[int] = []
    for _ in range(4):
        turns.append(book.buildings_to_pass("castle", 3))
        book.note_in_order("castle")
    assert turns == [0, 1, 2, 0]


def test_a_building_no_villager_reaches_leaves_the_turn_to_another() -> None:
    book = _book(castle=0.5, stable=0.5)
    book.note_try("castle", 20.0)
    assert book.next_job(_STANDING, 21.0) == RepairJob("stable", 0.5)


@pytest.mark.parametrize(
    ("tries", "later", "due"),
    [(1, 20.0, False), (1, 60.0, True), (3, 60.0, False), (3, 400.0, True)],
    ids=["at work", "one more villager", "nothing helps", "after a rest"],
)
def test_a_repair_gets_time_to_work(tries: int, later: float, due: bool) -> None:
    book = _book(castle=0.5)
    for _ in range(tries):
        book.note_try("castle", 20.0)
    assert (book.next_job(_STANDING, 20.0 + later) is not None) is due


def test_a_repair_that_works_is_not_in_vain() -> None:
    book = _book(castle=0.5)
    book.note_try("castle", 20.0)
    book.note_life("castle", 0.6, 60.0)
    assert book.tries_in_vain("castle") == 0
