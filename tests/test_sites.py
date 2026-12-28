"""Which mines the agent remembers from the minimap, and what it says of each."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from gameplay_agent.minimap import read_surroundings
from gameplay_agent.players import MineSquare, PlayerGroup
from gameplay_agent.policy.sites import SiteBook

from tests.minimap_games import frame, readings

_BASE = (0.85, 0.35)
_GOLD = MineSquare("gold", (2700, 1750), (0.65, 0.35))


def _seen(mine: MineSquare, times: int, every: float = 10.0) -> SiteBook:
    book = SiteBook()
    for index in range(times):
        book.observe([mine], index * every)
    return book


def test_a_mine_seen_for_a_while_is_remembered() -> None:
    book = _seen(_GOLD, 5)
    assert [site.place for site in book.nearest_first("gold", _BASE)] == [_GOLD.place]
    assert book.nearest_first("stone", _BASE) == []


def test_one_glimpse_is_no_mine() -> None:
    assert _seen(_GOLD, 2).nearest_first("gold", _BASE) == []


def test_a_pixel_that_shows_now_and_then_is_no_mine() -> None:
    book = SiteBook()
    for index in range(100):
        book.observe([_GOLD] if index % 20 == 0 else [], index * 10.0)
    assert book.nearest_first("gold", _BASE) == []


def test_a_mine_covered_by_units_is_kept() -> None:
    book = _seen(_GOLD, 5)
    book.observe([], 60.0)
    (site,) = book.nearest_first("gold", _BASE)
    assert site.state((), 60.0) == "free"
    assert site.state((), 400.0) == "unseen"


def test_a_mine_beside_an_enemy_is_dangerous() -> None:
    (site,) = _seen(_GOLD, 5).nearest_first("gold", _BASE)
    enemy = PlayerGroup("red", (0, 0), 6, (0.6, 0.35))
    assert site.state((enemy,), 50.0) == "dangerous"


def test_the_nearest_mine_comes_first() -> None:
    far = MineSquare("gold", (2600, 1700), (0.4, 0.35))
    book = SiteBook()
    for index in range(5):
        book.observe([far, _GOLD], index * 10.0)
    assert [site.place for site in book.nearest_first("gold", _BASE)] == [_GOLD.place, far.place]


def test_the_lost_game_showed_free_gold_when_its_mine_was_empty() -> None:
    """The near gold ended at minute 48; the income then fell by nine tenths."""
    book = SiteBook()
    for reading in readings("standard_ai_loss"):
        if reading.seconds > 48 * 60:
            break
        book.observe(reading.surroundings.mines, reading.seconds)
        last = reading
    free = [
        math.dist(site.place, last.base)
        for site in book.nearest_first("gold", last.base)
        if site.state(last.surroundings.enemies, last.seconds) == "free"
    ]
    assert free and free[0] < 0.35


def test_a_real_minimap_shows_mines_and_small_enemy_groups() -> None:
    attacked = read_surroundings(frame("base_under_attack"))
    assert {mine.kind for mine in attacked.mines} == {"gold", "stone"}
    assert any(group.color == "cyan" and group.area < 20 for group in attacked.enemies)
    assert all(group.is_enemy for group in attacked.enemies)


# ---------------------------------------------------------------------------
# Mines that end
# ---------------------------------------------------------------------------

_CAMP = (_GOLD.place,)


def _known(book: SiteBook, now: float) -> list[tuple[float, float]]:
    return [mine.place for mine in book.known(_BASE, _CAMP, (), now)]


def _shrinking(areas: list[int]) -> SiteBook:
    """The gold mine read each 10 s, with these areas."""
    book = SiteBook()
    for index, area in enumerate(areas):
        book.observe([replace(_GOLD, area=area)], index * 10.0)
    return book


@pytest.mark.parametrize(
    ("areas", "low"),
    [
        ([29] * 5 + [10] * 8, True),
        ([29] * 5 + [10] * 3, False),
        ([29] * 5 + [10] * 4 + [28] + [10] * 4, False),
        ([12] * 5 + [8] * 10, False),
    ],
    ids=["small for a minute", "small for a moment", "covered for a while", "slightly smaller"],
)
def test_a_mine_that_stays_much_smaller_runs_low(areas: list[int], low: bool) -> None:
    (mine,) = _shrinking(areas).known(_BASE, _CAMP, (), len(areas) * 10.0)
    assert mine.running_low is low


def test_the_lost_game_s_near_gold_ran_low_before_it_was_gone() -> None:
    book = SiteBook()
    low_at = None
    for reading in readings("standard_ai_loss"):
        book.observe(reading.surroundings.mines, reading.seconds)
        near = book.known(reading.base, (), (), reading.seconds)
        if low_at is None and any(m.kind == "gold" and m.running_low for m in near[:3]):
            low_at = reading.seconds / 60
    assert low_at is not None and low_at < 14


def test_a_mine_where_two_looks_found_nothing_is_empty() -> None:
    book = _seen(_GOLD, 5)
    book.note_fruitless_look(_GOLD.place, 41.0)
    book.note_fruitless_look(_GOLD.place, 65.0)
    assert _known(book, 66.0) == []


@pytest.mark.parametrize("second", [None, 45.0], ids=["one look", "two looks at once"])
def test_one_look_that_found_nothing_proves_nothing(second: float | None) -> None:
    book = _seen(_GOLD, 5)
    book.note_fruitless_look(_GOLD.place, 41.0)
    if second is not None:
        book.note_fruitless_look(_GOLD.place, second)
    assert _known(book, 66.0) == [_GOLD.place]


def test_a_look_that_finds_the_mine_starts_the_count_anew() -> None:
    book = _seen(_GOLD, 5)
    book.note_fruitless_look(_GOLD.place, 41.0)
    book.note_find(_GOLD.place)
    book.note_fruitless_look(_GOLD.place, 65.0)
    assert _known(book, 66.0) == [_GOLD.place]
