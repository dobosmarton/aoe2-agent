"""Needs of a long game: far mines, trade, repair, danger next to a large army, upgrades."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent.players import AttackOrder, MineSquare, PlayerGroup
from gameplay_agent.policy.candidates import blocked_by, mine_for_camp, wanted_count
from gameplay_agent.policy.catalog import BY_ID, POPULATION_LIMIT
from gameplay_agent.policy.needs import plan_for
from gameplay_agent.policy.plan import Rank
from gameplay_agent.policy.sites import KnownMine, SiteBook
from gameplay_agent.policy.upkeep import RepairJob

from tests.needs_town import BASE, DARK, JOBS, RAIDERS, RED, choose, goal_of, town

if TYPE_CHECKING:
    from gameplay_agent.players import EnemyColor
    from gameplay_agent.policy.state import PolicyState

_NEAR = KnownMine("gold", (2700, 1700), (0.7, 0.4), 0.1, safe=True, has_camp=True)
_FAR = KnownMine("gold", (2500, 1700), (0.3, 0.4), 0.5, safe=True, has_camp=False)
_NO_GOLD_IN_VIEW = frozenset({"villager", "tree", "farm"})


def _actions(state: PolicyState, *goals: object) -> set[str]:
    return {option.action for option in plan_for(state, goals).options}


# ---------------------------------------------------------------------------
# Mines further away, and the market after them
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mines", "camp"),
    [((_NEAR, _FAR), None), ((replace(_NEAR, running_low=True), _FAR), _FAR), ((_FAR,), _FAR)],
    ids=["a near one lasts", "the near one ends", "no near one"],
)
def test_a_far_mine_is_opened_once_the_near_ones_end(
    mines: tuple[KnownMine, ...], camp: KnownMine | None
) -> None:
    assert mine_for_camp(town(mines=mines, villager_jobs={**JOBS, "gold": 40})) == camp


@pytest.mark.parametrize(
    ("enemy", "safe"), [((0.3, 0.52), False), ((0.3, 0.7), True)], ids=["close", "far off"]
)
def test_a_far_mine_needs_more_room_from_enemies(enemy: tuple[float, float], safe: bool) -> None:
    book = SiteBook()
    for second in range(30):
        book.observe((MineSquare("gold", (0, 0), (0.3, 0.4), 20),), float(second))
    around = (PlayerGroup("cyan", (0, 0), 20, enemy),)
    assert [mine.safe for mine in book.known((0.8, 0.4), (), around, 30.0)] == [safe]


def _gold_ends(**changes: object) -> PolicyState:
    return town(
        **{
            "food": 3000,
            "wood": 3000,
            "gold": 0,
            "villager_jobs": {**JOBS, "gold": 3},
            "visible_classes": _NO_GOLD_IN_VIEW,
            **changes,
        }
    )


def test_mining_or_trade_nothing_is_sold_while_a_villager_can_be_sent_to_a_mine() -> None:
    plan = plan_for(_gold_ends(mines=(_FAR,)), [goal_of("gold", "800")])
    goal_ways = [option.action for option in plan.options if option.rank <= Rank.GOALS]
    assert "build_mining_camp" in goal_ways
    assert not [name for name in goal_ways if name.startswith("sell_")]


def test_mining_or_trade_a_few_miners_left_do_not_stop_the_trade() -> None:
    assert choose(_gold_ends(), goal_of("gold", "800")).action.startswith("sell_")


def test_mining_or_trade_a_mine_nobody_reaches_does_not_stop_the_trade() -> None:
    failing = frozenset({"build_mining_camp"})
    state = _gold_ends(mines=(_FAR,), resting_actions=failing, suppressed_actions=failing)
    assert choose(state, goal_of("gold", "800")).action.startswith("sell_")


@pytest.mark.parametrize(
    ("gold", "trade"), [(900, "buy_stone"), (100, "sell_")], ids=["gold to pay", "no gold"]
)
def test_stone_is_bought_with_gold_that_food_and_wood_bring(gold: int, trade: str) -> None:
    state = _gold_ends(gold=gold, stone=0, villager_jobs={**JOBS, "stone": 0})
    state = replace(state, mines=(replace(_NEAR, running_low=False),))
    assert choose(state, goal_of("stone", "650")).action.startswith(trade)


def test_the_market_goes_up_while_the_last_mine_still_gives() -> None:
    without = town().buildings_seen - {"market"}
    ending = (replace(_NEAR, running_low=True),)
    state = _gold_ends(mines=ending, buildings_seen=without, dark_places=(DARK,))
    assert "build_market" in _actions(state)


# ---------------------------------------------------------------------------
# Danger next to a large army
# ---------------------------------------------------------------------------


def _attacked(soldiers: int, **changes: object) -> PolicyState:
    state = town(
        posture="attack",
        intruder=RAIDERS,
        intruders_area=RAIDERS.area,
        minimap_groups=(BASE, RED, RAIDERS),
        raiders=(RAIDERS,),
        population=80 + soldiers,
        population_cap=POPULATION_LIMIT,
    )
    return replace(state, **changes)


@pytest.mark.parametrize(
    ("soldiers", "attacks"),
    [(15, False), (55, False), (70, True)],
    ids=["few", "too few for both", "many"],
)
def test_a_large_army_attacks_while_a_few_enemies_are_at_the_base(
    soldiers: int, attacks: bool
) -> None:
    assert ("attack_red" in _actions(_attacked(soldiers))) is attacks


def test_the_last_enemy_is_attacked_when_the_goal_names_one_that_is_out() -> None:
    cyan = PlayerGroup("cyan", (2600, 1800), 230, (0.4, 0.8))
    state = town(minimap_groups=(BASE, cyan), population=150, population_cap=200)
    assert "attack_cyan" in _actions(state, goal_of("enemy", "red"))


def test_a_large_army_sent_to_the_base_a_moment_ago_goes_elsewhere_next() -> None:
    state = _attacked(60, seconds_since_defence=30.0)
    assert "defend_base" not in _actions(state)


def test_a_small_army_defends_again_at_once() -> None:
    assert "defend_base" in _actions(_attacked(15, seconds_since_defence=5.0))


def _defence(state: PolicyState) -> list[str]:
    plan = plan_for(state, [])
    return [option.action for option in plan.options if option.rank is Rank.SURVIVE]


def test_no_siege_unit_is_trained_to_defend() -> None:
    built = town().buildings_seen | {"siege_workshop"}
    trained = _defence(_attacked(15, buildings_seen=built, age="Imperial Age"))
    assert not {"train_battering_ram", "train_mangonel"} & set(trained)


def test_units_with_a_range_come_first_against_ships() -> None:
    built = town().buildings_seen | {"archery_range"}
    ships = replace(RAIDERS, afloat=True)
    ways = _defence(_attacked(15, buildings_seen=built, intruder=ships))
    trained = [way for way in ways if way.startswith("train_")]
    assert trained[0] in ("train_archer", "train_skirmisher")


# ---------------------------------------------------------------------------
# Repair, farms and siege units
# ---------------------------------------------------------------------------


def test_a_damaged_building_is_repaired_before_the_goals() -> None:
    state = town(repair=RepairJob("castle", 0.4))
    assert choose(state, goal_of("unit", "40 knights", 10)).action == "repair_building"


def test_a_look_at_a_building_waits_behind_the_goals() -> None:
    state = town(repair=RepairJob("castle"))
    assert choose(state, goal_of("unit", "40 knights", 10)).action != "repair_building"


def test_repair_or_fight_nobody_repairs_while_the_base_is_in_danger() -> None:
    assert "repair_building" not in _actions(_attacked(15, repair=RepairJob("castle", 0.4)))


@pytest.mark.parametrize(
    ("farmers", "mills"), [(8, 1), (16, 2), (40, 5)], ids=["at home", "one more", "many"]
)
def test_mills_grow_with_the_farmers(farmers: int, mills: int) -> None:
    jobs = {**JOBS, "food": farmers}
    assert wanted_count(BY_ID["build_mill"], town(villager_jobs=jobs)) == mills


@pytest.mark.parametrize(
    ("farmers", "standing", "wanted"),
    [(4, 1, 1), (6, 1, 2), (4, 5, 1), (18, 5, 6)],
    ids=["few farmers", "places in use", "many empty places", "many places in use"],
)
def test_another_mill_helps_where_no_farm_finds_room_beside_those_in_use(
    farmers: int, standing: int, wanted: int
) -> None:
    state = town(
        villager_jobs={**JOBS, "food": farmers},
        building_counts={"mill": standing},
        resting_actions=frozenset({"build_farm"}),
    )
    assert wanted_count(BY_ID["build_mill"], state) == wanted


def test_a_free_farm_is_worked_before_a_new_one_is_built() -> None:
    idle = {"idle_present": True, "idle_count": 1, "villager_jobs": {**JOBS, "food": 2}}
    assert choose(town(free_farms=2, **idle)).action == "assign_food"


@pytest.mark.parametrize(
    ("resting", "built"), [((), False), (("assign_food",), True)], ids=["works", "keeps failing"]
)
def test_no_farm_is_built_while_one_is_free(resting: tuple[str, ...], built: bool) -> None:
    state = town(free_farms=1, resting_actions=frozenset(resting))
    assert (blocked_by(BY_ID["build_farm"], state) is None) is built


@pytest.mark.parametrize(("wood", "built"), [(999, False), (1000, True)])
def test_with_wood_to_spare_a_farm_is_built_beside_a_free_one(wood: int, built: bool) -> None:
    """On 2026-12-31 farms that only looked free kept new ones back beside 4,000 wood."""
    assert (blocked_by(BY_ID["build_farm"], town(free_farms=1, wood=wood)) is None) is built


# ---------------------------------------------------------------------------
# One enemy at a time
# ---------------------------------------------------------------------------

_CYAN = PlayerGroup("cyan", (2600, 1800), 230, (0.4, 0.8))


@pytest.mark.parametrize(
    ("last", "seconds_ago", "groups", "attacked"),
    [
        ("red", 60.0, (BASE, RED, _CYAN), {"attack_red"}),
        ("red", 600.0, (BASE, RED, _CYAN), {"attack_red"}),
        ("red", 60.0, (BASE, _CYAN), {"attack_cyan"}),
    ],
    ids=["the attack is new", "long ago", "nothing is left of it"],
)
def test_the_army_stays_with_the_enemy_it_fights(
    last: EnemyColor,
    seconds_ago: float,
    groups: tuple[PlayerGroup, ...],
    attacked: set[str],
) -> None:
    state = town(population=150, population_cap=200, minimap_groups=groups)
    order = AttackOrder(last, state.captured_at - seconds_ago, 200)
    offered = _actions(replace(state, last_attack=order))
    assert {action for action in offered if action.startswith("attack_")} == attacked


@pytest.mark.parametrize(
    ("bought", "aimed", "offered"),
    [(1, False, True), (2, False, False), (2, True, True)],
    ids=["first ones", "none proven", "proven"],
)
def test_units_that_need_a_target_stay_few_until_one_gets_it(
    bought: int, aimed: bool, offered: bool
) -> None:
    state = town(
        age="Imperial Age",
        buildings_seen=town().buildings_seen | {"castle"},
        units_bought={"trebuchet": bought},
        siege_aimed=aimed,
    )
    assert (blocked_by(BY_ID["train_trebuchet"], state) is None) is offered


# ---------------------------------------------------------------------------
# Upgrades
# ---------------------------------------------------------------------------


def _veterans(**changes: object) -> PolicyState:
    """An Imperial army after many losses, with the units the second game trained."""
    state = town(
        age="Imperial Age",
        population=150,
        population_cap=200,
        buildings_seen=town().buildings_seen | {"siege_workshop", "archery_range"},
        units_bought={
            "scout_cavalry": 440,
            "spearman": 420,
            "militia": 78,
            "skirmisher": 61,
            "battering_ram": 47,
        },
        research_purchases=frozenset({"man_at_arms", "capped_ram"}),
        research_time_elapsed=frozenset({"man_at_arms", "capped_ram"}),
    )
    return replace(state, **changes)


@pytest.mark.parametrize("upgrade", ["long_swordsman", "elite_skirmisher", "siege_ram"])
def test_every_unit_the_army_uses_gets_its_upgrade_in_time(upgrade: str) -> None:
    bought = {spec.subject for spec in BY_ID.values() if spec.kind == "research"} - {upgrade}
    state = _veterans(food=5000, gold=5000, wood=5000)
    state = replace(
        state,
        research_purchases=frozenset(bought),
        research_time_elapsed=frozenset(bought),
        researched=frozenset(bought),
    )
    assert f"research_{upgrade}" in _actions(state)


def test_without_gold_the_upgrades_that_need_none_are_offered() -> None:
    offered = {
        name: BY_ID[name].price("gold")
        for name in _actions(_veterans(food=5000, gold=0, wood=5000))
        if name.startswith("research_")
    }
    assert offered and not any(offered.values())
