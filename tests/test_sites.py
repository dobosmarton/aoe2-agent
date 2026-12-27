"""Which mines the agent remembers from the minimap, and what it says of each."""

from __future__ import annotations

import math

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
