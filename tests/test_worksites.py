"""When the agent looks at a paid building nobody has seen finished."""

from __future__ import annotations

from gameplay_agent.worksites import Worksite, Worksites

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


def test_a_builder_at_the_site_puts_off_the_next_look() -> None:
    worksites = _sites(_BARRACKS)
    worksites.postpone(_BARRACKS.operation_id, 200.0)
    assert worksites.next_due(150.0) is None
