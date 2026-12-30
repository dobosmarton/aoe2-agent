"""When the agent looks at a paid building nobody has seen finished, and who works there."""

from __future__ import annotations

import pytest
from gameplay_agent.worksites import Worksite, Worksites, crew_for, pace_of

_BARRACKS = Worksite(1, "barracks", (300, 100), look_at=60.0)
_HOUSE = Worksite(2, "house", (-300, 100), look_at=40.0)


def _sites(*sites: Worksite) -> Worksites:
    worksites = Worksites()
    for site in sites:
        worksites.add(site)
    return worksites


def test_nobody_looks_before_a_building_should_stand() -> None:
    assert _sites(_BARRACKS).next_due(59.0) is None


def test_the_oldest_building_that_is_due_comes_first() -> None:
    assert _sites(_BARRACKS, _HOUSE).next_due(70.0) == _BARRACKS


def test_a_building_that_stands_is_forgotten() -> None:
    worksites = _sites(_BARRACKS)
    worksites.finish(_BARRACKS.operation_id)
    assert worksites.next_due(1000.0) is None


def test_after_a_look_the_next_building_gets_its_turn() -> None:
    worksites = _sites(_BARRACKS, _HOUSE)
    worksites.note_look(_BARRACKS, next_look=115.0)
    assert worksites.next_due(70.0) == _HOUSE


def test_a_site_is_given_up_after_3_looks() -> None:
    worksites = _sites(_BARRACKS)
    looks = 0
    while (site := worksites.next_due(1000.0)) is not None:
        worksites.note_look(site, next_look=100.0)
        looks += 1
    assert looks == 3


def test_a_crew_at_the_site_puts_off_the_next_look() -> None:
    worksites = _sites(_BARRACKS)
    worksites.note_crew(_BARRACKS, life=0.0, now=100.0, next_look=200.0)
    assert worksites.next_due(150.0) is None


def test_the_looks_count_anew_once_a_crew_was_sent() -> None:
    worksites = _sites(_BARRACKS)
    worksites.note_look(_BARRACKS, next_look=100.0)
    worksites.note_crew(_BARRACKS, life=0.0, now=100.0, next_look=200.0)
    due = worksites.next_due(200.0)
    assert due is not None and due.looks == 0


def _crews_sent(life_after: list[float]) -> int:
    """How many crews go to a site that has these shares of its life, look after look."""
    worksites = _sites(_BARRACKS)
    sent = 0
    for life in life_after:
        site = worksites.next_due(1000.0)
        if site is None:
            break
        worksites.note_crew(site, life, now=0.0, next_look=100.0)
        sent += 1
    return sent


def test_a_site_no_crew_reaches_is_given_up() -> None:
    assert _crews_sent([0.0] * 20) == 6


def test_a_site_that_grows_is_not_given_up() -> None:
    assert _crews_sent([look / 20 for look in range(20)]) == 20


def test_a_site_nobody_is_sure_of_gets_one_look() -> None:
    worksites = Worksites()
    worksites.add_last_look(_BARRACKS)
    site = worksites.next_due(60.0)
    assert site is not None
    worksites.note_look(site, next_look=100.0)
    assert worksites.next_due(1000.0) is None


@pytest.mark.parametrize(
    ("seconds", "villagers", "crew"),
    [(25, 60, 1), (60, 60, 1), (150, 60, 3), (200, 60, 5), (200, 12, 2), (200, 3, 1)],
    ids=["a house", "a market", "a Town Center", "a castle", "in a small town", "with 3 left"],
)
def test_a_crew_fits_the_work_and_the_town(seconds: float, villagers: int, crew: int) -> None:
    assert crew_for(seconds, villagers) == crew


def test_each_builder_adds_less_than_the_first() -> None:
    assert (pace_of(1), pace_of(4)) == (1.0, 2.0)
