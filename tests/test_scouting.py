"""Which unseen parts of the map a scout goes to."""

from __future__ import annotations

from gameplay_agent.players import DarkPlace, PlayerGroup
from gameplay_agent.policy.scouting import ScoutBook

_BASE = (0.85, 0.35)
_NEAR = DarkPlace((2700, 1700), (0.7, 0.35))
_NEXT = DarkPlace((2650, 1720), (0.6, 0.35))
_FAR = DarkPlace((2500, 1750), (0.2, 0.35))


def _places(
    book: ScoutBook, now: float, enemies: tuple[PlayerGroup, ...] = ()
) -> tuple[DarkPlace, ...]:
    return book.worth_a_look((_FAR, _NEXT, _NEAR), _BASE, enemies, now)


def test_the_nearest_unseen_place_within_reach_comes_first() -> None:
    assert _places(ScoutBook(), 0.0) == (_NEAR, _NEXT)


def test_a_place_beside_an_enemy_is_left_out() -> None:
    enemy = PlayerGroup("red", (0, 0), 6, (0.72, 0.35))
    assert _places(ScoutBook(), 0.0, (enemy,)) == (_NEXT,)


def test_nobody_goes_while_a_scout_is_on_its_way() -> None:
    book = ScoutBook()
    book.note_sent(_NEAR.place, 0.0)
    assert _places(book, 30.0) == ()


def test_a_place_that_stays_dark_after_a_visit_is_left_alone() -> None:
    book = ScoutBook()
    book.note_sent(_NEAR.place, 0.0)
    assert _places(book, 90.0) == (_NEXT,)
