"""An army at an enemy's town doesn't guard the base, comes home for a large raid, and
doesn't stay where its fight is over. An enemy nobody sees is looked for."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent.players import AttackOrder, DarkPlace, PlayerGroup
from gameplay_agent.policy.army import ArmyReading, ArmyTravel
from gameplay_agent.policy.candidates import blocked_by, candidate_by_id
from gameplay_agent.policy.catalog import BY_ID
from gameplay_agent.policy.frontline import GuardPost
from gameplay_agent.policy.needs import plan_for
from gameplay_agent.policy.reading import army_reading_due

from tests.needs_town import BASE, GUARDED, JOBS, RAIDERS, RED, choose, goal_of, town

if TYPE_CHECKING:
    from gameplay_agent.policy.state import PolicyState

_BUSY = ArmyReading(idle=False, at=1000.0)
_LARGE_RAID = 130
# What 3 raiders showed on 2026-12-29, when the army was called home for them.
_SMALL_RAID = 60


def _raid(area: int, **changes: object) -> PolicyState:
    """A raid while 90 soldiers are at red's town and none is left at home."""
    raiders = replace(RAIDERS, area=area)
    known: dict[str, object] = {
        "population": 170,
        "population_cap": 200,
        "posture": "attack",
        "intruder": raiders,
        "intruders_area": area,
        "raiders": (raiders,),
        "minimap_groups": (BASE, RED, raiders),
        "enemy_peaks": {"red": 300, "cyan": 200},
        "soldiers_since_departure": 0,
        "army": _BUSY,
        "seconds_since_defence": 1000.0,
    }
    return town(**{**known, **changes})


def _actions(state: PolicyState) -> set[str]:
    return {option.action for option in plan_for(state, ()).options}


# ---------------------------------------------------------------------------
# Who is at home
# ---------------------------------------------------------------------------


def test_an_army_that_never_left_is_at_home() -> None:
    assert ArmyTravel().bought_since_departure(40, 0.0) is None


@pytest.mark.parametrize(("left_behind", "at_home"), [(0, 6), (58, 64), (90, 90)])
def test_soldiers_that_did_not_go_with_it_are_at_home(left_behind: int, at_home: int) -> None:
    state = town(population=170, soldiers_since_departure=6, soldiers_left_behind=left_behind)
    assert state.soldiers_at_home == at_home


def test_soldiers_bought_after_it_left_are_at_home() -> None:
    travel = ArmyTravel()
    travel.note_departure(40)
    assert travel.bought_since_departure(46, 100.0) == 6


@pytest.mark.parametrize(("seconds", "bought"), [(30.0, 0), (60.0, None)])
def test_an_army_called_home_is_there_after_its_way(seconds: float, bought: int | None) -> None:
    travel = ArmyTravel()
    travel.note_departure(40)
    travel.note_call_home(0.0)
    assert travel.bought_since_departure(40, seconds) == bought


def test_a_second_call_does_not_restart_the_way() -> None:
    travel = ArmyTravel()
    travel.note_departure(40)
    travel.note_call_home(0.0)
    travel.note_call_home(50.0)
    assert travel.bought_since_departure(40, 60.0) is None


# ---------------------------------------------------------------------------
# A raid while the army is away
# ---------------------------------------------------------------------------


def test_an_army_away_does_not_make_the_base_safe() -> None:
    assert _raid(_LARGE_RAID).base_in_danger


def test_the_same_army_at_home_does() -> None:
    assert not _raid(_LARGE_RAID, soldiers_since_departure=None).base_in_danger


def test_a_large_raid_calls_a_busy_army_home() -> None:
    assert blocked_by(BY_ID["defend_base"], _raid(_LARGE_RAID)) is None


def test_the_call_is_not_repeated_at_once() -> None:
    state = _raid(_LARGE_RAID, seconds_since_full_defence=10.0)
    assert blocked_by(BY_ID["defend_base"], state) is not None


def _raid_at_home(**changes: object) -> PolicyState:
    """A large raid on a base with 10 soldiers, all of them busy."""
    known: dict[str, object] = {"population": 90, "soldiers_since_departure": None}
    return _raid(_LARGE_RAID, **{**known, **changes})


def test_a_base_in_danger_calls_soldiers_who_are_not_idle() -> None:
    assert blocked_by(BY_ID["defend_base"], _raid_at_home()) is None


@pytest.mark.parametrize(
    "changes",
    [{"seconds_since_full_defence": 10.0}, {"population": 130}],
    ids=["they were called a moment ago", "enough soldiers are at home"],
)
def test_busy_soldiers_at_home_are_left_alone_when(changes: dict[str, object]) -> None:
    assert blocked_by(BY_ID["defend_base"], _raid_at_home(**changes)) is not None


def test_the_army_is_not_read_before_an_order_for_all_of_it() -> None:
    assert not army_reading_due(_raid_at_home(army=ArmyReading(idle=False, at=0.0)))


def test_a_small_raid_does_not() -> None:
    assert blocked_by(BY_ID["defend_base"], _raid(_SMALL_RAID)) is not None


def test_a_small_raid_that_kills_villagers_nobody_defends_does() -> None:
    assert blocked_by(BY_ID["defend_base"], _raid(_SMALL_RAID, villagers_dying=True)) is None


def test_a_small_raid_does_not_while_enough_soldiers_are_left_behind() -> None:
    guarded = _raid(_SMALL_RAID, villagers_dying=True, soldiers_left_behind=30)
    assert not guarded.recall_due


@pytest.mark.parametrize("area", [_SMALL_RAID, _LARGE_RAID])
def test_soldiers_are_trained_at_once_against_any_raid(area: int) -> None:
    assert "train_knight" in _actions(_raid(area))


def test_nobody_leaves_for_an_attack_during_a_large_raid() -> None:
    idle = ArmyReading(idle=True, at=1000.0, soldiers=60)
    assert "attack_red" not in _actions(_raid(_LARGE_RAID, army=idle))


def test_an_attack_goes_on_during_a_small_one() -> None:
    idle = ArmyReading(idle=True, at=1000.0, soldiers=60)
    assert "attack_red" in _actions(_raid(_SMALL_RAID, army=idle))


def test_raiders_are_not_taken_for_their_town() -> None:
    assert _raid(_LARGE_RAID).town_of("cyan") is None


def test_the_buildings_of_an_enemy_without_a_large_group_are() -> None:
    hut = PlayerGroup("cyan", (2500, 1800), 6, (0.1, 0.7))
    assert _raid(_LARGE_RAID, enemy_buildings=(hut,)).town_of("cyan") == hut


# ---------------------------------------------------------------------------
# How many soldiers a raid calls for
# ---------------------------------------------------------------------------


def _at_home(area: int, soldiers: int, **changes: object) -> PolicyState:
    """A raid while the whole army of this many `soldiers` is at home."""
    return _raid(area, population=80 + soldiers, soldiers_since_departure=None, **changes)


@pytest.mark.parametrize(
    ("area", "soldiers"), [(20, 4), (80, 18), (120, 32)], ids=["1 scout", "10 units", "20 units"]
)
def test_the_guard_grows_with_the_enemies(area: int, soldiers: int) -> None:
    dangers = [_at_home(area, count).base_in_danger for count in (soldiers - 1, soldiers)]
    assert dangers == [True, False]


def test_a_scout_that_kills_villagers_is_a_danger_whatever_the_guard() -> None:
    assert _at_home(20, 40, villagers_dying=True).base_in_danger


def test_villagers_that_die_leave_nobody_calm() -> None:
    assert not _at_home(20, 40, posture="threat", villagers_dying=True).calm


@pytest.mark.parametrize(
    ("area", "soldiers", "holds"),
    [(20, 10, False), (20, 18, True), (120, 18, False)],
    ids=["enough for a scout only", "enough for a large raid", "a larger raid"],
)
def test_a_base_holds_with_soldiers_for_a_large_raid(area: int, soldiers: int, holds: bool) -> None:
    assert _at_home(area, soldiers).base_holds is holds


# ---------------------------------------------------------------------------
# After the fight
# ---------------------------------------------------------------------------


def _resting(soldiers: int) -> PolicyState:
    """90 soldiers away, `soldiers` of them idle, and no enemy left to attack."""
    return town(
        population=170,
        minimap_groups=(BASE, RAIDERS),
        soldiers_since_departure=0,
        army=ArmyReading(idle=True, at=1000.0, soldiers=soldiers),
    )


def test_an_army_with_nothing_left_to_fight_comes_home() -> None:
    assert blocked_by(BY_ID["gather_army"], _resting(50)) is None


def test_an_army_that_still_fights_stays() -> None:
    assert blocked_by(BY_ID["gather_army"], _resting(5)) is not None


def test_an_army_away_is_looked_at_again() -> None:
    late = ArmyReading(idle=False, at=900.0)
    assert army_reading_due(town(population=170, soldiers_since_departure=0, army=late))


# ---------------------------------------------------------------------------
# An enemy nobody sees
# ---------------------------------------------------------------------------

_UNSEEN = DarkPlace((2450, 1750), (0.1, 0.6))


def _hidden(**changes: object) -> PolicyState:
    known: dict[str, object] = {
        "population": 180,
        "population_cap": 200,
        "minimap_groups": (BASE,),
        "search_places": (_UNSEEN,),
        "new_soldiers": 3,
    }
    return town(**{**known, **changes})


def test_a_hidden_enemy_is_looked_for() -> None:
    assert "search_enemy" in _actions(_hidden())


@pytest.mark.parametrize(
    "changes",
    [
        {"minimap_groups": (BASE, RED), "enemy_peaks": {"red": 200}},
        {"population": 120},
        {"army": _BUSY, "new_soldiers": 0},
        {"search_places": ()},
    ],
    ids=["its town shows", "too few soldiers", "all of them fight", "nothing is dark"],
)
def test_nobody_is_sent_when(changes: dict[str, object]) -> None:
    assert "search_enemy" not in _actions(_hidden(**changes))


def test_with_every_known_enemy_out_another_one_must_hide() -> None:
    state = _hidden(
        minimap_groups=(BASE, RED), enemy_peaks={"red": 200}, players_out=frozenset({"red"})
    )
    assert state.hidden_enemy


# ---------------------------------------------------------------------------
# Siege units, guards and idle villagers
# ---------------------------------------------------------------------------


def test_siege_units_are_not_trained_without_a_town_to_break() -> None:
    workshop = town().buildings_seen | {"siege_workshop"}
    rich = _hidden(buildings_seen=workshop, wood=9000, gold=9000)
    assert not {"train_battering_ram", "train_mangonel", "train_scorpion"} & _actions(rich)


@pytest.mark.parametrize(
    ("changes", "trained"),
    [
        ({"population": 120}, True),
        ({"population": 90}, False),
        ({"population": 90, "intruder": RAIDERS, "posture": "attack"}, False),
    ],
    ids=["soldiers go with them", "too few soldiers", "a raid is on"],
)
def test_petards_are_trained_for_an_army_only_when(
    changes: dict[str, object], trained: bool
) -> None:
    """On 2026-12-31 the first soldiers against a raid were 5 petards."""
    castle = town().buildings_seen | {"castle"}
    known: dict[str, object] = {"buildings_seen": castle, "minimap_groups": (BASE, RED)}
    plan = plan_for(town(**{**known, **changes}), (goal_of("military", "60"),))
    assert ("train_petard" in {option.action for option in plan.options}) is trained


@pytest.mark.parametrize(
    ("groups", "waits"),
    [((BASE, RED), False), ((BASE,), True)],
    ids=["the town shows", "it does not"],
)
def test_a_siege_unit_gets_its_order_where_a_town_shows(
    groups: tuple[PlayerGroup, ...], waits: bool
) -> None:
    order = AttackOrder("red", 900.0, 200)
    state = town(minimap_groups=groups, last_attack=order, siege_to_aim=True)
    assert (blocked_by(BY_ID["aim_siege"], state) is not None) is waits


@pytest.mark.parametrize("dying", [False, True])
def test_a_guard_that_does_not_keep_the_villagers_alive_is_not_enough(dying: bool) -> None:
    guarded = _raid(_SMALL_RAID, soldiers_since_departure=None, villagers_dying=dying)
    assert guarded.base_in_danger is dying


_POST = GuardPost((2740, 1720), (0.7, 0.4))


def test_an_attacked_side_gets_a_building_that_shoots() -> None:
    assert {"build_castle", "build_tower"} <= _actions(town(guard_post=_POST, **GUARDED))


@pytest.mark.parametrize("age", ["Feudal Age", "Castle Age"])
def test_no_tower_takes_the_stone_of_the_first_castle(age: str) -> None:
    """On 2026-12-30 two towers did, and the castle was paid in the middle of the last raid."""
    assert "build_tower" not in _actions(town(age=age, guard_post=_POST))


@pytest.mark.parametrize(
    ("stone", "tower"), [(580, False), (150, True)], ids=["castle near", "castle far"]
)
def test_in_danger_a_tower_is_built_only_while_the_castle_is_far(stone: int, tower: bool) -> None:
    jobs = {**JOBS, "stone": 5}
    state = _raid(
        _LARGE_RAID, population=90, stone=stone, villager_jobs=jobs, soldiers_since_departure=None
    )
    assert ("build_tower" in _actions(replace(state, guard_post=_POST))) is tower


def test_without_an_attacked_side_no_tower_is_built() -> None:
    assert blocked_by(BY_ID["build_tower"], town()) is not None


def test_no_villager_is_trained_while_many_are_idle() -> None:
    state = town(villagers=30, population=40, idle_present=True, idle_count=12)
    assert "queue_villager" not in _actions(state)


def test_a_crowd_gets_work_with_one_order() -> None:
    state = town(idle_present=True, idle_count=40)
    candidate = candidate_by_id("assign_wood", state)
    assert candidate is not None and candidate.render()[0]["villagers"] == "all"


def test_a_crowd_goes_where_there_is_room_for_it() -> None:
    hungry = {"food": 0, "wood": 30, "gold": 20, "stone": 10}
    state = town(idle_present=True, idle_count=40, villager_jobs=hungry)
    assert choose(state).action == "assign_wood"


def test_a_few_go_to_what_is_short() -> None:
    hungry = {"food": 0, "wood": 30, "gold": 20, "stone": 10}
    state = town(idle_present=True, idle_count=2, villager_jobs=hungry, free_farms=3)
    assert choose(state).action == "assign_food"
