"""From a need to the action that serves it: the general rules, with no building or unit
that is special to them."""

from __future__ import annotations

import ast
import inspect
import re
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent.players import AttackOrder
from gameplay_agent.policy import aims as aims_module
from gameplay_agent.policy import arbiter as arbiter_module
from gameplay_agent.policy import forces as forces_module
from gameplay_agent.policy import income as income_module
from gameplay_agent.policy import needs as needs_module
from gameplay_agent.policy import plan as plan_module
from gameplay_agent.policy.advice import PolicyGoal
from gameplay_agent.policy.aims import worker_target
from gameplay_agent.policy.allocation import Allocation
from gameplay_agent.policy.arbiter import Arbiter
from gameplay_agent.policy.army import ArmyReading
from gameplay_agent.policy.catalog import AGE_UPS, SPECS
from gameplay_agent.policy.needs import plan_for
from gameplay_agent.policy.plan import Plan, Rank
from gameplay_agent.policy.sites import KnownMine
from gameplay_agent.policy.state import PolicyState

from tests.needs_town import BASE, DARK, GUARDED, JOBS, RAIDERS, RED, choose, goal_of, town

if TYPE_CHECKING:
    from types import ModuleType

    from gameplay_agent.players import MineKind

_WORD = re.compile(r"[a-z_]+")
# 10 soldiers beside the 80 villagers: too few for the next age to go before the army.
_POPULATION_WITH_FEW_SOLDIERS = 90


def _ways(plan: Plan, need: str) -> list[str]:
    return [option.action for option in plan.options if option.need == need]


# ---------------------------------------------------------------------------
# What a way lacks is the next need
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("goal", "building", "lost"),
    [
        (goal_of("unit", "40 knights"), "stable", True),
        (goal_of("unit", "30 archers"), "archery_range", True),
        (goal_of("research", "forging"), "blacksmith", True),
        (goal_of("research", "horse_collar"), "mill", True),
        (goal_of("unit", "10 mangonels"), "siege_workshop", False),
        (goal_of("research", "ballistics"), "university", False),
    ],
    ids=lambda value: value.target if isinstance(value, PolicyGoal) else str(value),
)
def test_a_building_a_goal_needs_is_built_whether_it_was_lost_or_never_stood(
    goal: PolicyGoal, building: str, lost: bool
) -> None:
    state = town(
        buildings_seen=town().buildings_seen - {building},
        lost_buildings=frozenset({building} if lost else ()),
        population=_POPULATION_WITH_FEW_SOLDIERS,
        **GUARDED,
    )
    assert _ways(plan_for(state, [goal]), goal.name) == [f"build_{building}"]


@pytest.mark.parametrize("building", ["stable", "mill", "market"])
def test_a_lost_building_no_goal_needs_is_not_replaced_first(building: str) -> None:
    state = town(
        buildings_seen=town().buildings_seen - {building}, lost_buildings=frozenset({building})
    )
    chosen = choose(state, goal_of("unit", "40 militia"))
    assert chosen.action != f"build_{building}"


def test_a_lost_building_a_goal_needs_goes_before_the_goals() -> None:
    state = town(
        buildings_seen=town().buildings_seen - {"stable"}, lost_buildings=frozenset({"stable"})
    )
    chosen = choose(state, goal_of("unit", "40 militia", 10), goal_of("unit", "40 knights", 5))
    assert chosen.option is not None
    assert (chosen.action, chosen.option.rank) == ("build_stable", Rank.UNBLOCK)


def test_an_earlier_upgrade_is_bought_first() -> None:
    plan = plan_for(town(age="Castle Age"), [goal_of("research", "long_swordsman")])
    assert _ways(plan, "research long_swordsman") == ["research_man_at_arms"]


def test_a_unit_of_a_later_age_leads_to_that_age() -> None:
    built = town().buildings_seen | {"castle"}
    state = town(
        food=2000, gold=2000, population=_POPULATION_WITH_FEW_SOLDIERS, buildings_seen=built
    )
    ways = _ways(plan_for(state, [goal_of("unit", "5 trebuchets")]), "unit 5 trebuchets")
    assert ways == ["advance_to_imperial"]


@pytest.mark.parametrize(
    ("standing", "missing"),
    [((), 2), (("monastery",), 1), (("monastery", "university"), 0), (("castle",), 0)],
    ids=["nothing", "one of two", "two", "a castle alone"],
)
def test_the_imperial_age_asks_for_two_buildings_or_a_castle(
    standing: tuple[str, ...], missing: int
) -> None:
    assert AGE_UPS["Castle Age"].missing(frozenset(standing)) == missing


def test_the_next_age_leads_to_its_missing_buildings_the_cheapest_first() -> None:
    state = town(food=2000, gold=2000, wood=2000)
    assert _ways(plan_for(state, []), "the next age")[0] == "build_monastery"


def test_a_chain_that_leads_back_to_itself_ends() -> None:
    nothing = PolicyState(population=4, population_cap=5)
    assert (
        plan_for(nothing, [goal_of("unit", "5 trebuchets"), goal_of("gold", "500")]).options == ()
    )


def test_a_need_without_a_way_says_why() -> None:
    state = town(
        gold=0,
        food=0,
        wood=0,
        stone=0,
        villager_jobs={**JOBS, "gold": 0},
        visible_classes=frozenset({"villager"}),
    )
    stuck = plan_for(state, [goal_of("gold", "500")]).stuck
    assert any(text.startswith("gold 500: ") for text in stuck)


def test_a_need_that_only_waits_for_a_moment_is_not_reported() -> None:
    assert plan_for(town(assignment_pending=True), [goal_of("gold", "5000")]).stuck == ()


# ---------------------------------------------------------------------------
# Saving, and the income a purchase waits for
# ---------------------------------------------------------------------------


def test_a_purchase_the_income_soon_pays_keeps_its_price() -> None:
    state = town(stone=500)
    choice = choose(state, goal_of("building", "castle", 10))
    assert choice.saving is not None and choice.saving.action == "build_castle"


def test_a_purchase_the_income_can_not_pay_reserves_nothing() -> None:
    state = town(stone=0, villager_jobs={**JOBS, "stone": 1})
    choice = choose(state, goal_of("building", "castle", 10))
    assert choice.saving is None or choice.saving.action != "build_castle"


def test_a_price_is_kept_while_the_building_it_waits_for_goes_up() -> None:
    state = town(food=900, gold=700, buildings_seen=town().buildings_seen | {"monastery"})
    choice = choose(state, goal_of("age", "Imperial Age", 10))
    assert {"food": 1000, "gold": 800}.items() <= choice.saved.items()


@pytest.mark.parametrize(("posture", "blocked"), [("peace", True), ("threat", False)])
def test_only_in_peace_does_the_next_age_keep_its_price_from_the_army(
    posture: str, blocked: bool
) -> None:
    built = town().buildings_seen | {"monastery", "castle"}
    state = town(
        food=900,
        gold=700,
        population=85,
        buildings_seen=built,
        posture=posture,
        intruder=RAIDERS,
    )
    action = choose(state, goal_of("age", "Imperial Age", 10)).action
    assert action.startswith("train_") is not blocked


_LONG_ALARM = (goal_of("military", "85", 10), goal_of("age", "Imperial Age", 5))


def _saves_for_the_age(soldiers: int, **changes: object) -> PolicyState:
    """A town with a castle that lacks 200 gold for the next age, while enemies are near."""
    built = town().buildings_seen | {"monastery", "castle"}
    known: dict[str, object] = {
        "food": 1000,
        "gold": 600,
        "population": 80 + soldiers,
        "population_cap": 200,
        "buildings_seen": built,
        "posture": "attack",
        "intruder": RAIDERS,
        "intruders_area": 20,
        "army": ArmyReading(idle=False, at=1000.0),
    }
    return town(**{**GUARDED, **known, **changes})


def _trains_soldiers(state: PolicyState) -> bool:
    """Whether soldiers are among what may be bought once the most important price is kept."""
    arbiter, plan = Arbiter(), plan_for(state, _LONG_ALARM)
    saving = arbiter.choose(plan, state, state.captured_at).saving
    ranked = arbiter.ranked(plan, saving, state, state.captured_at)
    return any(option.action.startswith("train_") for option, _ in ranked)


@pytest.mark.parametrize(
    ("soldiers", "area", "trains"),
    [(16, 20, True), (30, 20, False), (30, 130, True)],
    ids=["fewer than for a large raid", "enough", "fewer than for this raid"],
)
def test_once_the_base_holds_new_soldiers_leave_the_price_of_the_next_age(
    soldiers: int, area: int, trains: bool
) -> None:
    state = _saves_for_the_age(soldiers, intruders_area=area)
    assert _trains_soldiers(state) is trains


def test_villagers_that_die_beside_enough_soldiers_bring_no_new_ones() -> None:
    assert not _trains_soldiers(_saves_for_the_age(30, villagers_dying=True))


@pytest.mark.parametrize(
    "changes",
    [{"age": "Imperial Age"}, {"age_up_paid": frozenset({"imperial_age"})}],
    ids=["the last age", "a paid age"],
)
def test_without_a_next_age_to_pay_for_the_army_grows(changes: dict[str, object]) -> None:
    assert _trains_soldiers(_saves_for_the_age(30, **changes))


@pytest.mark.parametrize("kind", ["gold", "stone"])
def test_a_resource_without_income_a_goal_needs_is_unblocked(kind: MineKind) -> None:
    goal = goal_of("unit", "40 knights") if kind == "gold" else goal_of("building", "castle")
    mine = KnownMine(kind, (2700, 1700), (0.7, 0.4), 0.1, safe=True, has_camp=False)
    state = town(
        **{kind: 0},
        villager_jobs={**JOBS, kind: 0},
        allocation=Allocation({"food": 30, "wood": 20}),
        visible_classes=frozenset({"villager"}),
        mines=(mine,),
    )
    options = [o for o in plan_for(state, [goal]).options if o.need == goal.name]
    assert [(o.action, o.rank) for o in options] == [("build_mining_camp", Rank.UNBLOCK)]


# ---------------------------------------------------------------------------
# Which rule wins: one test for each row of the plan's conflict table
# ---------------------------------------------------------------------------


def _under_attack(**changes: object) -> PolicyState:
    return town(posture="attack", intruder=RAIDERS, minimap_groups=(BASE, RED, RAIDERS), **changes)


def test_defend_or_attack_the_army_defends() -> None:
    state = _under_attack(population=105, population_cap=180)
    plan = plan_for(state, [goal_of("enemy", "red")])
    assert choose(state, goal_of("enemy", "red")).action == "defend_base"
    assert not [option for option in plan.options if option.action.startswith("attack_")]


def test_castle_or_soldiers_the_first_castle_goes_before_more_soldiers() -> None:
    ways = _ways(plan_for(_under_attack(population=85), []), "a safe base")
    assert ways[:2] == ["defend_base", "build_castle"]


def test_castle_or_soldiers_a_castle_that_is_paid_for_is_finished_first() -> None:
    state = _under_attack(
        population=85, unfinished="castle", pending_buildings=frozenset({"castle"})
    )
    ways = _ways(plan_for(state, []), "a safe base")
    assert ways[:2] == ["defend_base", "finish_building"]


def test_look_or_buy_a_building_that_may_stand_is_looked_at_first() -> None:
    """On 2026-12-30 a second monastery was bought while the first one stood unseen."""
    monastery = goal_of("building", "monastery")
    assert choose(town(**GUARDED, unfinished="monastery"), monastery).action == "finish_building"


def test_castle_or_soldiers_no_other_building_is_finished_in_an_attack() -> None:
    plan = plan_for(_under_attack(population=85, unfinished="house"), [])
    assert "finish_building" not in [option.action for option in plan.options]


def test_castle_or_soldiers_a_second_castle_waits_for_them() -> None:
    standing = town().buildings_seen | {"castle"}
    state = _under_attack(population=85, buildings_seen=standing)
    ways = _ways(plan_for(state, []), "a safe base")
    assert ways[-1] == "build_castle"


@pytest.mark.parametrize(
    ("posture", "area", "first"),
    [
        ("peace", 0, "advance_to_castle"),
        ("threat", 20, "advance_to_castle"),
        ("threat", 100, "train_spearman"),
    ],
    ids=["peace", "a scout", "a large group"],
)
def test_next_age_or_army_depends_on_the_danger(posture: str, area: int, first: str) -> None:
    state = town(
        age="Feudal Age",
        buildings_seen=frozenset({"barracks", "stable", "blacksmith", "mining_camp"}),
        villagers=40,
        population=50,
        posture=posture,
        intruder=RAIDERS,
        intruders_area=area,
    )
    goals = (goal_of("age", "Castle Age", 9), goal_of("unit", "40 spearmen", 8))
    assert choose(state, *goals).action == first


def test_villagers_or_army_above_the_villager_target_places_go_to_the_army() -> None:
    state = town(villagers=110, population=140, population_cap=200, pending_villagers=0)
    actions = {option.action for option in plan_for(state, []).options}
    assert "queue_villager" not in actions
    assert any(action.startswith("train_") for action in actions)


def test_replace_or_expand_the_lost_building_goes_first() -> None:
    state = town(
        food=9000,
        wood=9000,
        gold=9000,
        buildings_seen=town().buildings_seen - {"stable"},
        lost_buildings=frozenset({"stable"}),
    )
    assert choose(state, goal_of("unit", "40 knights")).action == "build_stable"


def test_rebuild_waits_while_the_enemies_stand_there() -> None:
    state = _under_attack(
        buildings_seen=town().buildings_seen - {"stable"}, lost_buildings=frozenset({"stable"})
    )
    plan = plan_for(state, [goal_of("unit", "40 knights")])
    assert "build_stable" not in {option.action for option in plan.options}


def test_new_mine_or_market_the_mine_goes_first() -> None:
    mine = KnownMine("gold", (2700, 1700), (0.7, 0.4), 0.1, safe=True, has_camp=False)
    state = town(gold=0, villager_jobs={**JOBS, "gold": 0}, mines=(mine,))
    state = replace(state, visible_classes=frozenset({"villager"}))
    assert choose(state, goal_of("gold", "800")).action == "build_mining_camp"


def test_new_mine_or_market_the_market_serves_when_every_mine_is_dangerous() -> None:
    mine = KnownMine("gold", (2700, 1700), (0.7, 0.4), 0.1, safe=False, has_camp=False)
    state = town(gold=0, villager_jobs={**JOBS, "gold": 0}, mines=(mine,), **GUARDED)
    state = replace(state, visible_classes=frozenset({"villager"}))
    assert choose(state, goal_of("gold", "800")).action.startswith("sell_")


@pytest.mark.parametrize(
    ("gold", "bought"), [(1200, True), (400, False)], ids=["unused gold", "little gold"]
)
def test_new_mine_or_market_unused_gold_buys_half_of_a_large_price(gold: int, bought: bool) -> None:
    state = town(stone=400, gold=gold, villager_jobs={**JOBS, "stone": 1})
    plan = plan_for(state, [goal_of("building", "castle")])
    assert ("buy_stone" in _ways(plan, "building castle")) == bought


@pytest.mark.parametrize("stone", [300, 100])
def test_new_mine_or_market_more_than_half_of_a_price_is_gathered(stone: int) -> None:
    state = town(stone=stone, gold=2000, villager_jobs={**JOBS, "stone": 1})
    plan = plan_for(state, [goal_of("building", "castle")])
    assert "buy_stone" not in _ways(plan, "building castle")


def test_new_mine_or_market_gold_for_a_large_price_is_mined() -> None:
    state = town(gold=500, food=3000, wood=3000, villager_jobs={**JOBS, "gold": 1})
    plan = plan_for(state, [goal_of("age", "Imperial Age")])
    assert not [option.action for option in plan.options if option.action.startswith("sell_")]


def _without_gold(**changes: object) -> PolicyState:
    """A town that needs gold and knows no place to gather it."""
    state = town(gold=0, villager_jobs={**JOBS, "gold": 0}, visible_classes=frozenset())
    return replace(state, **{"dark_places": (DARK,), **changes})


def test_new_mine_or_market_a_search_goes_before_the_market() -> None:
    assert choose(_without_gold(), goal_of("gold", "800")).action == "scout_dark_area"


def test_new_mine_or_market_the_market_serves_while_there_is_nowhere_to_search() -> None:
    choice = choose(_without_gold(dark_places=()), goal_of("gold", "800"))
    assert choice.action.startswith("sell_")


@pytest.mark.parametrize(
    "changes",
    [
        {"posture": "attack", "intruder": RAIDERS},
        {"population": 81},
    ],
    ids=["under attack", "the last soldier"],
)
def test_search_or_fight_the_scout_stays_home(changes: dict[str, object]) -> None:
    plan = plan_for(_without_gold(**changes), [goal_of("gold", "800")])
    assert "scout_dark_area" not in {option.action for option in plan.options}


def test_new_mine_or_market_the_last_part_of_a_large_price_is_bought() -> None:
    state = town(
        gold=720,
        food=2000,
        villager_jobs={**JOBS, "gold": 0},
        buildings_seen=town().buildings_seen | {"monastery", "castle"},
    )
    assert choose(state, goal_of("age", "Imperial Age")).action.startswith("sell_")


def test_a_house_goes_before_another_purchase_when_production_would_stop() -> None:
    state = town(population=135, population_cap=140)
    assert choose(state, goal_of("unit", "40 knights", 10)).action == "build_house"


def test_castle_or_other_stone_use_the_saved_stone_is_not_sold() -> None:
    state = town(stone=560, gold=0, food=0, wood=0)
    choice = choose(state, goal_of("building", "castle", 10))
    assert choice.saving is not None and choice.saving.action == "build_castle"
    assert choice.action != "sell_stone"


def test_upgrade_or_more_units_below_a_small_army_the_upgrade_counts_less() -> None:
    bought = {"knight": 60}
    small = town(units_bought=bought, villagers=85, population=100)
    large = town(units_bought=bought, villagers=85, population=135, population_cap=190)
    weights = [
        {o.action: o.weight for o in plan_for(state, []).options}.get("research_forging", 0.0)
        for state in (small, large)
    ]
    assert weights[0] < weights[1]


def test_strategist_or_fixed_rule_a_goal_can_not_turn_off_the_room() -> None:
    state = town(population=140, population_cap=140)
    assert choose(state, goal_of("research", "forging", 10)).action == "build_house"


def test_search_or_fight_nothing_but_safety_runs_first_in_an_attack() -> None:
    choice = choose(_under_attack(idle_present=True), goal_of("gold", "5000", 10))
    assert choice.option is not None and choice.option.rank is Rank.SURVIVE


# ---------------------------------------------------------------------------
# The economy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("short", ["food", "wood", "gold", "stone"])
def test_an_idle_villager_goes_to_the_most_scarce_resource(short: str) -> None:
    state = town(
        idle_present=True,
        idle_count=3,
        villager_jobs={**JOBS, short: 0},
        visible_classes=frozenset({"villager", "tree", "gold_mine", "stone_mine", "sheep"}),
    )
    assert choose(state).action == f"assign_{short}"


def _hungry_with_an_idle_villager(**changes: object) -> PolicyState:
    """Food and wood are short, and nobody wants gold or stone."""
    return town(
        food=20,
        wood=40,
        idle_present=True,
        allocation=Allocation({"food": 2, "wood": 1, "gold": 0, "stone": 0}),
        **changes,
    )


def test_no_villager_takes_an_unwanted_job_while_the_wanted_one_is_held() -> None:
    held = frozenset({"assign_wood", "assign_food"})
    plan = plan_for(_hungry_with_an_idle_villager(suppressed_actions=held), ())
    assert not {"assign_gold", "assign_stone"} & {option.action for option in plan.options}


def test_an_unwanted_job_is_better_than_none_without_a_wanted_source() -> None:
    only_stone = frozenset({"villager", "stone_mine"})
    plan = plan_for(_hungry_with_an_idle_villager(visible_classes=only_stone), ())
    assert "assign_stone" in _ways(plan, "work for idle villagers")


def test_villagers_grow_to_the_target_a_goal_can_raise() -> None:
    assert worker_target([]) == 110
    assert worker_target([goal_of("villagers", "130")]) == 130
    assert worker_target([goal_of("villagers", "20")]) == 110


def test_an_enemy_attacks_took_nothing_from_is_left_alone() -> None:
    state = town(
        population=140,
        population_cap=180,
        minimap_groups=(BASE, RED),
        last_attack=AttackOrder("red", 900.0, 200),
        enemy_peaks={"red": 400},
    )
    resting = replace(state, fruitless_targets=frozenset({"red"}))
    assert "attack_red" in {option.action for option in plan_for(state, []).options}
    assert "attack_red" not in {option.action for option in plan_for(resting, []).options}


def test_an_army_too_small_for_its_target_grows_first() -> None:
    state = town(population=90, minimap_groups=(BASE, RED), enemy_peaks={"red": 200})
    ways = _ways(plan_for(state, [goal_of("enemy", "red")]), "enemy red")
    assert ways and all(way.startswith("train_") for way in ways)


def test_several_castles_can_be_built() -> None:
    state = town(buildings_seen=town().buildings_seen | {"castle"}, building_counts={"castle": 2})
    assert "build_castle" in {option.action for option in plan_for(state, []).options}


# ---------------------------------------------------------------------------
# The rules themselves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    [aims_module, arbiter_module, forces_module, income_module, needs_module, plan_module],
    ids=lambda module: module.__name__.rpartition(".")[2],
)
def test_no_rule_names_a_building_or_a_unit(module: ModuleType) -> None:
    """A rule for one building helps in one game: rules use traits and the catalog."""
    names = {
        name
        for spec in SPECS
        if spec.kind in ("build", "train", "research")
        for name in (spec.subject, spec.id)
    }
    tree = ast.parse(inspect.getsource(module))
    documentation = {
        ast.get_docstring(node, clean=False)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
    }
    texts = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value not in documentation
    ]
    named = {word for text in texts for word in _WORD.findall(text)} & names
    assert named == set()


# ---------------------------------------------------------------------------
# Sources that end, and an army in one place
# ---------------------------------------------------------------------------


def _worked(kind: MineKind, *, running_low: bool) -> KnownMine:
    return KnownMine(kind, (2750, 1700), (0.75, 0.4), 0.05, True, True, running_low)


def test_the_next_camp_goes_up_before_the_mine_ends() -> None:
    free = KnownMine("gold", (2700, 1700), (0.7, 0.4), 0.1, safe=True, has_camp=False)
    state = town(villager_jobs={**JOBS, "gold": 8})
    actions = [
        {option.action for option in plan_for(replace(state, mines=(mine, free)), []).options}
        for mine in (_worked("gold", running_low=False), _worked("gold", running_low=True))
    ]
    assert ["build_mining_camp" in found for found in actions] == [False, True]


@pytest.mark.parametrize("ending", ["gold", "stone"])
def test_the_search_starts_before_the_resource_is_short(ending: MineKind) -> None:
    kinds: tuple[MineKind, ...] = ("gold", "stone")
    mines = tuple(_worked(kind, running_low=kind == ending) for kind in kinds)
    plan = plan_for(town(mines=mines, dark_places=(DARK,)), [])
    assert _ways(plan, "sources that last") == ["scout_dark_area"]


def test_nobody_searches_while_the_mines_last() -> None:
    kinds: tuple[MineKind, ...] = ("gold", "stone")
    mines = tuple(_worked(kind, running_low=False) for kind in kinds)
    plan = plan_for(town(mines=mines, dark_places=(DARK,)), [])
    assert "scout_dark_area" not in {option.action for option in plan.options}


@pytest.mark.parametrize(
    ("changes", "gathers"),
    [
        ({"new_soldiers": 5}, True),
        ({"new_soldiers": 4}, False),
        ({"new_soldiers": 5, "posture": "attack", "intruder": RAIDERS}, False),
        ({"new_soldiers": 5, "minimap_groups": (BASE,)}, False),
    ],
    ids=["enough new ones", "too few", "under attack", "no enemy known"],
)
def test_new_soldiers_join_the_army_at_its_meeting_point(
    changes: dict[str, object], gathers: bool
) -> None:
    plan = plan_for(town(**{"minimap_groups": (BASE, RED), **changes}), [])
    assert ("gather_army" in {option.action for option in plan.options}) is gathers


def test_attack_or_gather_an_army_strong_enough_attacks() -> None:
    state = town(minimap_groups=(BASE, RED), new_soldiers=5, population=140, population_cap=180)
    assert choose(state, goal_of("enemy", "red")).action == "attack_red"
