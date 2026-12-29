"""Which side of the base the next building that shoots goes to."""

from __future__ import annotations

import pytest
from gameplay_agent.players import PlayerGroup
from gameplay_agent.policy.frontline import Frontline

_BASE = PlayerGroup("blue", (2700, 1700), 900, (0.5, 0.5))
_EAST = PlayerGroup("red", (2780, 1740), 100, (0.7, 0.5))
_NORTH = PlayerGroup("cyan", (2780, 1660), 60, (0.5, 0.3))
_INSIDE = PlayerGroup("red", (2710, 1702), 100, (0.52, 0.5))


def _raided(*raiders: PlayerGroup, readings: int = 10) -> Frontline:
    frontline = Frontline()
    for _ in range(readings):
        frontline.note_raiders(_BASE, raiders)
    return frontline


def test_the_most_attacked_side_comes_first() -> None:
    post = _raided(_NORTH, _EAST).open_post(_BASE)
    assert post is not None and post.place == pytest.approx((0.6, 0.5))


def test_its_minimap_point_lies_on_the_way_to_the_attackers() -> None:
    post = _raided(_EAST).open_post(_BASE)
    assert post is not None and post.point == (2740, 1720)


@pytest.mark.parametrize(
    ("raider", "readings"),
    [(_EAST, 3), (_INSIDE, 10)],
    ids=["a short visit", "between the houses"],
)
def test_such_enemies_name_no_side(raider: PlayerGroup, readings: int) -> None:
    assert _raided(raider, readings=readings).open_post(_BASE) is None


def test_a_guarded_side_leaves_the_next_one() -> None:
    frontline = _raided(_NORTH, _EAST)
    frontline.note_guard("castle", (0.6, 0.5))
    post = frontline.open_post(_BASE)
    assert post is not None and post.place == pytest.approx((0.5, 0.4))


def test_a_side_whose_guard_was_lost_is_open_again() -> None:
    frontline = _raided(_EAST)
    frontline.note_guard("castle", (0.6, 0.5))
    frontline.forget_guards("castle")
    assert frontline.open_post(_BASE) is not None


def test_a_guard_on_the_way_to_an_enemy_is_enough() -> None:
    frontline = Frontline()
    frontline.note_guard("castle", (0.6, 0.5))
    assert frontline.post_towards(_BASE, _EAST) is None
