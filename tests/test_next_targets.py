"""Which enemy the army goes to, and when it looks for one that hides."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent.players import AttackOrder, DarkPlace, PlayerGroup
from gameplay_agent.policy.candidates import Block, blocked_by, search_due
from gameplay_agent.policy.catalog import BY_ID
from gameplay_agent.policy.targets import next_targets

from tests.needs_town import BASE, town

if TYPE_CHECKING:
    from gameplay_agent.policy.state import PolicyState

_NEAR = PlayerGroup("yellow", (2700, 1800), 400, (0.5, 0.4))
_AS_NEAR = PlayerGroup("cyan", (2700, 1600), 400, (0.45, 0.4))
_FAR = PlayerGroup("green", (2500, 1750), 500, (0.2, 0.4))


def _with(*enemies: PlayerGroup, **changes: object) -> PolicyState:
    """A town with 100 soldiers and these enemies on the minimap."""
    peaks = {enemy.color: enemy.area for enemy in enemies}
    known: dict[str, object] = {
        "population": 180,
        "population_cap": 200,
        "minimap_groups": (BASE, *enemies),
        "enemy_peaks": peaks,
        "search_places": (DarkPlace((2450, 1750), (0.1, 0.6)),),
        "new_soldiers": 3,
    }
    return town(**{**known, **changes})


def test_the_neighbours_go_before_the_far_enemy() -> None:
    """On 2026-12-30 the army went to the furthest one, and the nearest won the game."""
    assert next_targets(_with(_NEAR, _AS_NEAR, _FAR)) == {"yellow", "cyan"}


def test_the_enemy_the_army_fought_last_is_finished_first() -> None:
    fought = AttackOrder("green", 0.0, 500)
    assert next_targets(_with(_NEAR, _FAR, last_attack=fought)) == {"green"}


def test_an_enemy_that_attacks_do_not_change_is_left_out() -> None:
    fruitless = frozenset({"yellow"})
    assert next_targets(_with(_NEAR, _FAR, fruitless_targets=fruitless)) == {"green"}


def test_a_town_that_shows_goes_before_a_few_soldiers_on_their_way() -> None:
    few = replace(_NEAR, area=30)
    assert next_targets(_with(few, _FAR)) == {"green"}


def test_an_enemy_of_which_little_shows_is_a_target_when_no_town_does() -> None:
    assert next_targets(_with(replace(_FAR, area=30))) == {"green"}


def test_an_attack_on_the_far_enemy_waits_for_the_near_one() -> None:
    blocked = blocked_by(BY_ID["attack_green"], _with(_NEAR, _FAR))
    assert blocked == Block("target", "a nearer enemy goes first")


def test_no_enemy_is_attacked_before_the_castle_age() -> None:
    feudal = _with(_NEAR, age="Feudal Age")
    assert blocked_by(BY_ID["attack_yellow"], feudal) == Block("strength")


@pytest.mark.parametrize(
    ("changes", "due"),
    [({}, True), ({"population": 100}, False), ({"age": "Feudal Age"}, False)],
    ids=["a strong army", "a small one", "too early"],
)
def test_a_hidden_enemy_is_looked_for_by_a_strong_army(
    changes: dict[str, object], due: bool
) -> None:
    assert search_due(_with(**changes)) is due


def test_no_hidden_enemy_is_looked_for_while_one_can_be_attacked() -> None:
    """On 2026-12-30 8 scouts left in the Feudal Age, with an enemy in view."""
    hidden = {"yellow": 400, "green": 500}
    assert not search_due(_with(_NEAR, enemy_peaks=hidden))
