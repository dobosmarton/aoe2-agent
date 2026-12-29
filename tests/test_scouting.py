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


# ---------------------------------------------------------------------------
# The search for a hidden enemy
# ---------------------------------------------------------------------------

_CORNER = tuple(DarkPlace((2450, 1750 + step), (0.1, 0.8 + step / 100)) for step in range(0, 15, 5))


def _search(book: ScoutBook, now: float) -> tuple[DarkPlace, ...]:
    return book.worth_a_search((_NEAR, _FAR, *_CORNER), _BASE, now)


def test_the_search_starts_in_the_largest_dark_part() -> None:
    assert _search(ScoutBook(), 0.0)[0] in _CORNER


def test_the_search_reaches_beyond_the_ground_for_mines() -> None:
    assert _FAR in _search(ScoutBook(), 0.0)


def test_another_scout_goes_to_another_part() -> None:
    book = ScoutBook()
    book.note_sent(_CORNER[0].place, 0.0)
    assert _search(book, 5.0) == (_NEAR, _FAR)


def test_no_more_than_three_search_at_a_time() -> None:
    book = ScoutBook()
    for step in range(3):
        book.note_sent((0.9, 0.1 * step), 0.0)
    assert _search(book, 5.0) == ()
