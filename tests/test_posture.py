"""When the enemy squares near the base mean a threat or an attack."""

from __future__ import annotations

import math

import pytest
from gameplay_agent.players import PlayerGroup
from gameplay_agent.policy.posture import PostureTracker, meets_at_edge

from tests.minimap_games import readings

_BASE = (0.85, 0.35)
_OWN_TOWN = PlayerGroup("blue", (0, 0), 900, _BASE)
_SHIP = PlayerGroup("cyan", (0, 0), 60, (0.95, 0.35), afloat=True)
_LANDED = PlayerGroup("red", (0, 0), 20, (0.85, 0.45))


def _enemy(distance: float, area: int = 20) -> PlayerGroup:
    return PlayerGroup("cyan", (0, 0), area, (_BASE[0] - distance, _BASE[1]))


def _watch(tracker: PostureTracker, distance: float | None, start: int, seconds: int) -> None:
    """Readings each second with one enemy group that walks about `distance` away."""
    for at in range(start, start + seconds):
        step = 0.02 * (at % 2)
        enemies = [] if distance is None else [_enemy(distance + step)]
        tracker.observe(_BASE, enemies, float(at))


def _attacks(game: str) -> list[float]:
    """The minutes at which the recorded game's posture turned to attack."""
    tracker = PostureTracker()
    changes = [
        (
            reading.seconds / 60,
            tracker.observe(reading.base, reading.surroundings.enemies, reading.seconds),
        )
        for reading in readings(game)
    ]
    return [
        minute for minute, change in changes if change is not None and change.posture == "attack"
    ]


def test_soldiers_in_the_base_are_an_attack() -> None:
    tracker = PostureTracker()
    _watch(tracker, 0.1, 0, 15)
    assert tracker.posture == "attack"


def test_soldiers_near_the_base_are_a_threat() -> None:
    tracker = PostureTracker()
    _watch(tracker, 0.25, 0, 15)
    assert tracker.posture == "threat"


def test_a_scout_that_passes_changes_nothing() -> None:
    tracker = PostureTracker()
    _watch(tracker, 0.1, 0, 5)
    _watch(tracker, None, 5, 30)
    assert tracker.posture == "peace"


def test_far_enemies_change_nothing() -> None:
    tracker = PostureTracker()
    _watch(tracker, 0.5, 0, 60)
    assert tracker.posture == "peace"


def test_a_quiet_moment_does_not_end_an_attack() -> None:
    tracker = PostureTracker()
    _watch(tracker, 0.1, 0, 15)
    _watch(tracker, None, 15, 30)
    assert tracker.posture == "attack"
    _watch(tracker, None, 45, 40)
    assert tracker.posture == "peace"


def test_a_square_that_never_moves_is_a_building() -> None:
    tracker = PostureTracker()
    for at in range(300):
        tracker.observe(_BASE, [_enemy(0.25)], float(at))
    assert tracker.posture == "peace"


def test_the_lost_game_s_attacks_are_seen_before_their_damage() -> None:
    """The stable stopped at minute 37 and the last defence broke at minute 86."""
    attacks = _attacks("standard_ai_loss")
    assert attacks[0] < 32
    assert any(75 < minute < 82 for minute in attacks)


def test_the_won_game_has_no_false_attack() -> None:
    assert _attacks("easy_ai_win") == []


def test_one_attack_reading_after_a_threat_is_not_an_attack() -> None:
    tracker = PostureTracker()
    _watch(tracker, 0.25, 0, 9)
    _watch(tracker, 0.1, 9, 3)
    assert tracker.posture == "threat"


def test_one_quiet_reading_after_a_threat_does_not_bring_peace() -> None:
    tracker = PostureTracker()
    _watch(tracker, 0.1, 0, 15)
    _watch(tracker, 0.25, 15, 59)
    _watch(tracker, None, 74, 3)
    assert tracker.posture == "threat"


def test_the_enemies_near_the_base_count_for_a_while() -> None:
    """Units that fight cover each other: on 2026-12-29 every second reading of an attack
    showed no enemy, and those turns went to upgrades and farms."""
    tracker = PostureTracker()
    tracker.observe(_BASE, [_enemy(0.1, area=60)], 0.0)
    tracker.observe(_BASE, [], 5.0)
    assert (tracker.near_area, tracker.intruder) == (60, _enemy(0.1, area=60))


def test_the_largest_group_of_the_last_seconds_counts() -> None:
    tracker = PostureTracker()
    tracker.observe(_BASE, [_enemy(0.1, area=60)], 0.0)
    tracker.observe(_BASE, [_enemy(0.12, area=5)], 5.0)
    assert tracker.near_area == 60


def test_enemies_that_left_long_ago_do_not_count() -> None:
    tracker = PostureTracker()
    tracker.observe(_BASE, [_enemy(0.1, area=60)], 0.0)
    tracker.observe(_BASE, [], 30.0)
    assert (tracker.near_area, tracker.intruder) == (0, None)


def _watch_harmed(tracker: PostureTracker, distance: float | None, seconds: int) -> None:
    for at in range(seconds):
        tracker.note_harm(float(at))
        _watch(tracker, distance, at, 1)


@pytest.mark.parametrize(
    ("area", "distance", "seen_at"),
    [(80, 0.1, 5.0), (79, 0.1, -math.inf), (200, 0.5, -math.inf)],
    ids=["large", "small", "far away"],
)
def test_the_last_large_raid_near_the_base_is_remembered(
    area: int, distance: float, seen_at: float
) -> None:
    tracker = PostureTracker()
    tracker.observe(_BASE, [_enemy(distance, area)], 5.0)
    tracker.observe(_BASE, [_enemy(distance, 20)], 50.0)
    assert tracker.large_raid_at == seen_at


@pytest.mark.parametrize(
    ("raiders", "waits"),
    [(_enemy(0.27), True), (_enemy(0.1), False), (_SHIP, True)],
    ids=["outside", "in the base", "ships"],
)
def test_soldiers_wait_at_the_edge_for_whom_they_should_not_walk_up_to(
    raiders: PlayerGroup, waits: bool
) -> None:
    assert meets_at_edge(_OWN_TOWN, raiders) is waits


def test_harm_with_an_enemy_near_the_base_is_an_attack() -> None:
    tracker = PostureTracker()
    _watch_harmed(tracker, 0.25, 15)
    assert tracker.posture == "attack"


def test_harm_with_no_enemy_in_sight_is_a_threat() -> None:
    tracker = PostureTracker()
    _watch_harmed(tracker, None, 15)
    assert tracker.posture == "threat"


def test_harm_long_ago_does_not_count() -> None:
    tracker = PostureTracker()
    tracker.note_harm(0.0)
    _watch(tracker, None, 30, 30)
    assert tracker.posture == "peace"


@pytest.mark.parametrize(
    ("near", "met"),
    [((_SHIP, _LANDED), _LANDED), ((_SHIP,), _SHIP)],
    ids=["somebody ashore", "only ships"],
)
def test_a_ship_is_met_only_where_nobody_came_by_land(
    near: tuple[PlayerGroup, ...], met: PlayerGroup
) -> None:
    tracker = PostureTracker()
    tracker.observe(_BASE, near, 0.0)
    assert tracker.intruder == met


def test_enemies_in_the_base_are_met_before_a_larger_group_outside() -> None:
    tracker = PostureTracker()
    tracker.observe(_BASE, (_enemy(0.28, area=100), _enemy(0.1)), 0.0)
    assert tracker.intruder == _enemy(0.1)
