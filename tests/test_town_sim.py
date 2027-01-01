"""The simulated town plays by its rules, and its scenarios notice when a rule of the
agent is gone."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import replace
from functools import partial
from operator import attrgetter
from random import Random
from typing import TYPE_CHECKING

import pytest
import structlog
from gameplay_agent import executor as ex
from gameplay_agent.decision_log import DecisionLog, read_decisions
from gameplay_agent.decision_replay import replay
from gameplay_agent.memory import GameState
from gameplay_agent.players import ENEMY_COLORS
from gameplay_agent.policy import allocation, army_start, candidates, needs, posture, reading
from gameplay_agent.policy.candidates import Block
from gameplay_agent.policy.shut_in import ShutInWatch
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.town_sim.deciders import ByLadder, ByNeed
from gameplay_agent.town_sim.eyes import minimap_groups, surroundings
from gameplay_agent.town_sim.hands import Hands
from gameplay_agent.town_sim.measures import Judged, judge, measure
from gameplay_agent.town_sim.play import play
from gameplay_agent.town_sim.run import SCENARIOS, Outcome, Verdict, main, silence_logs
from gameplay_agent.town_sim.scenario import Check, Raid, Scenario, load_scenario
from gameplay_agent.town_sim.strategist import goals_for
from gameplay_agent.town_sim.timeline import timeline
from gameplay_agent.town_sim.town import MineState, OwnTown
from gameplay_agent.town_sim.war import Squad, enemy_upgrades, split_guard, strength
from gameplay_agent.town_sim.world import Happening, World, world_of
from gameplay_agent.window import use_backend

from tests.window_fakes import FakeWindowBackend

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path


_FILES = sorted(SCENARIOS.glob("*.yaml"))
_SEEDS = (1, 2, 3)
# A run without a rule can still end well by chance, so a rule is judged by more of them.
_SEEDS_OF_A_RULE = range(1, 7)
_GOOD_RUNS_WITH_A_RULE = 5
# As many as `just town-sim` plays, for a rule that only makes a good end more likely.
_SEEDS_OF_A_LIKELIHOOD = range(1, 21)
_BASE = (0.35, 0.5)


@pytest.fixture(autouse=True, scope="module")
def _quiet() -> Iterator[None]:
    silence_logs()
    yield
    structlog.reset_defaults()  # Other tests read structlog's plain default output.


def _scenario(name: str, **changes: object) -> Scenario:
    return load_scenario(SCENARIOS / f"{name}.yaml").model_copy(update=changes)


def _town(**changes: object) -> OwnTown:
    bank = dict.fromkeys(("food", "wood", "gold", "stone"), 500.0)
    values: dict[str, object] = {
        "place": _BASE,
        "age": "Castle Age",
        "bank": bank,
        "mines": [MineState("gold", (0.45, 0.5), 5000, camp=True)],
        "wild_food": 0.0,
        "idle": 10,
    }
    town = OwnTown(**{**values, **changes})
    town.add("town_center")
    return town


def _world(**changes: object) -> World:
    return World(town=_town(**changes), neighbours=[], rng=Random(1))


def _hands(world: World, *, clumsiness: float = 0.0, lost_builders: float = 0.0) -> Hands:
    return Hands(
        world,
        ex.ActionLedger(),
        clumsiness=clumsiness,
        lost_builders=lost_builders,
        now=time.monotonic,
    )


def _good_runs(scenario: Scenario, seeds: Sequence[int] = _SEEDS_OF_A_RULE) -> int:
    runs = (judge(play(scenario, seed, ByNeed())) for seed in seeds)
    return sum(all(each.holds for each in judged) for judged in runs)


# ── The scenarios ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", _FILES, ids=lambda path: path.stem)
def test_a_scenario_is_named_after_its_file(path: Path) -> None:
    assert load_scenario(path).name == path.stem


@pytest.mark.parametrize("path", _FILES, ids=lambda path: path.stem)
def test_a_scenario_says_what_it_guards_against_and_checks_it(path: Path) -> None:
    scenario = load_scenario(path)
    assert scenario.about and scenario.checks


# ── A run ─────────────────────────────────────────────────────────────────


def test_the_same_seed_gives_the_same_run() -> None:
    scenario = _scenario("opening", minutes=10)
    first, second = (play(scenario, 4, ByNeed()) for _ in range(2))
    assert first.orders == second.orders


def test_a_run_never_looks_at_a_real_window() -> None:
    """A game left open once made the simulator 6 times slower, and changed its ground."""
    window = FakeWindowBackend()
    with use_backend(window):
        play(_scenario("opening", minutes=10), 4, ByNeed())
    assert window.geometry_calls == 0


def test_another_seed_gives_another_run() -> None:
    scenario = _scenario("opening", minutes=10)
    first, second = (play(scenario, seed, ByNeed()) for seed in (4, 5))
    assert first.orders != second.orders


def test_a_recorded_run_replays_without_a_change(tmp_path: Path) -> None:
    log = DecisionLog(tmp_path / "states.jsonl")
    played = play(_scenario("raid_with_full_bank", minutes=6), 1, ByNeed(), log)
    log.close()
    again = list(replay(read_decisions(tmp_path / "states.jsonl")))
    assert len(again) >= len(played.orders)
    assert not [each for each in again if each.changed]


def test_a_run_gives_the_clock_back() -> None:
    play(_scenario("opening", minutes=1), 1, ByNeed())
    assert ex._now() == pytest.approx(time.monotonic(), abs=1.0)


def test_the_timeline_shows_what_the_enemies_did() -> None:
    played = play(_scenario("raid_with_full_bank", minutes=6), 1, ByNeed())
    assert any("* raid cyan" in line for line in timeline(played))


# ── The scenarios find a rule that is gone ────────────────────────────────


def _never_recall(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(PolicyState, "recall_due", property(lambda _state: False))


def _keep_a_large_guard(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(PolicyState, "guard_needed", property(lambda _state: 18.0))


def _walk_up_to_anyone(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(ex, "_defence_point", lambda intruder: intruder.point)


def _train_soldiers_first(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(PolicyState, "base_holds", property(lambda _state: False))


def _go_to_the_largest_group(patch: pytest.MonkeyPatch) -> None:
    largest = partial(max, key=attrgetter("area"))
    patch.setattr(posture, "_main_group", lambda _base, raiders: largest(raiders))
    _walk_up_to_anyone(patch)


def _attack_what_shows(patch: pytest.MonkeyPatch) -> None:
    """The rule until 2026-12-30, for a town that hardly shows."""
    patch.setattr(candidates, "ATTACK_SIZE", 20)
    patch.setattr(candidates, "soldiers_to_keep", lambda _state: 0)
    patch.setattr(army_start, "ARMY_AGE", "Feudal Age")
    patch.setattr(candidates, "ARMY_AGE", "Feudal Age")


def _start_the_army_early(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(army_start, "ARMY_AGE", "Dark Age")


def _go_where_the_goal_says(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(candidates, "next_targets", lambda _state: frozenset(ENEMY_COLORS))


def _take_a_tower_for_enough(patch: pytest.MonkeyPatch) -> None:
    for module in (needs, allocation):
        patch.setattr(module, "missing_strong_point", lambda _state: None)
    patch.setattr(needs, "has_strong_point", lambda _state: True)


def _never_gather(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(candidates, "_gather_block", lambda _state: Block("not_due"))


def _ignore_crowds(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(needs, "crowd_waits", lambda _state: False)
    patch.setattr(candidates, "crowd_waits", lambda _state: False)


def _wait_for_an_alarm(patch: pytest.MonkeyPatch) -> None:
    for module in (needs, allocation):
        patch.setattr(module, "missing_strong_point", lambda _state: None)
    patch.setattr(reading, "_READING_IN_DANGER_SECONDS", reading.ARMY_READING_SECONDS)


def _ignore_missing_room(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(ex, "_note_no_room", lambda: None)


def _ignore_lost_workers(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(needs, "_workers_come_first", lambda _state: False)


def _trust_every_idle_villager(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(ShutInWatch, "count", lambda *_: 0)
    patch.setattr(ShutInWatch, "is_shut_in", lambda *_: False)


def _wait_for_an_empty_base(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(PolicyState, "_only_a_few_near", property(lambda _state: False))


def _wait_beside_the_ships(patch: pytest.MonkeyPatch) -> None:
    """Either rule alone gets the army out of the water."""
    _walk_up_to_anyone(patch)
    _wait_for_an_empty_base(patch)


def _pay_for_the_age_at_once(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(candidates, "defends_itself", lambda _state: True)


def _call_everyone_only_from_afar(patch: pytest.MonkeyPatch) -> None:
    """The rule until 2026-12-31: at home only the idle soldiers got the order."""
    away = property(lambda state: state.recall_due and state.seconds_since_full_defence >= 30)
    patch.setattr(PolicyState, "full_defence_due", away)


def _wait_for_free_farms(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(candidates, "_WOOD_FOR_MORE_FARMS", math.inf)


def _build_alone(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(ex, "crew_for", lambda *_: 1)


def _give_up_what_no_click_selects(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(ex, "_stands_unseen", lambda _site: False)


@pytest.mark.parametrize(
    ("name", "break_rule"),
    [
        ("army_away", _never_recall),
        ("ships_at_the_shore", _wait_beside_the_ships),
        ("group_outside_the_base", _go_to_the_largest_group),
        ("army_in_the_fog", _walk_up_to_anyone),
        ("age_in_a_long_alarm", _train_soldiers_first),
        ("scouts_in_the_base", _keep_a_large_guard),
        ("army_in_a_won_town", _never_gather),
        ("many_idle", _ignore_crowds),
        ("mine_without_room", _ignore_missing_room),
        ("villagers_killed", _ignore_lost_workers),
        ("strong_neighbours", _wait_for_an_alarm),
        ("far_unknown_town", _attack_what_shows),
        ("tower_before_the_castle", _take_a_tower_for_enough),
        ("early_army_goals", _start_the_army_early),
        ("near_enemy_first", _go_where_the_goal_says),
        ("shut_in_villager", _trust_every_idle_villager),
        ("castle_with_a_crew", _build_alone),
        ("few_raiders_stay", _wait_for_an_empty_base),
        ("false_farms", _wait_for_free_farms),
        ("castle_out_of_sight", _give_up_what_no_click_selects),
    ],
)
def test_a_scenario_fails_without_the_rule_it_guards(
    monkeypatch: pytest.MonkeyPatch, name: str, break_rule: Callable[[pytest.MonkeyPatch], None]
) -> None:
    scenario = _scenario(name)
    with_rule = _good_runs(scenario)
    break_rule(monkeypatch)
    assert with_rule >= _GOOD_RUNS_WITH_A_RULE > _good_runs(scenario)


@pytest.mark.parametrize(
    ("name", "break_rule"),
    [
        ("raid_before_the_army", _pay_for_the_age_at_once),
        ("army_stands_outside", _call_everyone_only_from_afar),
    ],
)
def test_more_bases_survive_a_raid_with_the_rule(
    monkeypatch: pytest.MonkeyPatch, name: str, break_rule: Callable[[pytest.MonkeyPatch], None]
) -> None:
    """A third to a half of the bases survive without it, too many to tell by a few runs."""
    scenario = _scenario(name)
    enough = scenario.pass_share * len(_SEEDS_OF_A_LIKELIHOOD)
    with_rule = _good_runs(scenario, _SEEDS_OF_A_LIKELIHOOD)
    break_rule(monkeypatch)
    assert with_rule >= enough > _good_runs(scenario, _SEEDS_OF_A_LIKELIHOOD)


@pytest.mark.parametrize("name", ["army_away", "no_gold_left", "two_castles", "unseen_enemy"])
def test_the_older_decider_fails_where_it_lost_games(name: str) -> None:
    outcomes = [judge(play(_scenario(name), seed, ByLadder())) for seed in _SEEDS]
    assert not any(all(each.holds for each in judged) for judged in outcomes)


# ── The town ──────────────────────────────────────────────────────────────


def test_miners_stand_idle_once_their_mine_is_empty() -> None:
    town = _town(mines=[MineState("gold", (0.45, 0.5), 3, camp=True)], idle=5)
    while town.send_idle("gold"):
        pass
    town.gather(30)
    assert (town.workers["gold"], town.idle) == (0, 5)


def test_gold_comes_slowly_without_a_mining_camp() -> None:
    near, far = _town(), _town(mines=[MineState("gold", (0.45, 0.5), 5000)])
    for town in (near, far):
        town.send_idle("gold")
        town.gather(60)
    assert far.gathered["gold"] < near.gathered["gold"]


def _wood_gathered(woodcutters: int, camps: int) -> float:
    town = _town(woodcutters=woodcutters)
    for _ in range(camps):
        town.add("lumber_camp")
    before = town.bank["wood"]
    town.gather(60)
    return town.bank["wood"] - before


def test_woodcutters_beyond_the_places_at_a_camp_bring_in_little() -> None:
    assert _wood_gathered(24, camps=1) < 0.75 * _wood_gathered(24, camps=2)


def test_a_second_camp_adds_nothing_for_a_few_woodcutters() -> None:
    assert _wood_gathered(10, camps=2) == pytest.approx(_wood_gathered(10, camps=1))


def test_nothing_is_paid_from_a_bank_that_holds_too_little() -> None:
    town = _town()
    assert (town.pay({"wood": 100, "gold": 900}), town.bank["wood"]) == (False, 500)


def test_a_building_stands_when_its_work_is_done() -> None:
    town = _town()
    town.found("stable", 50)
    town.construct(10)
    before = town.count("stable")
    town.construct(60)
    assert (before, town.count("stable")) == (0, 1)


def test_two_buildings_of_a_kind_share_the_work() -> None:
    town = _town()
    first, second = town.add("stable"), town.add("stable")
    for _ in range(4):
        town.enqueue("knight", "stable", 30)
    assert (len(first.queue), len(second.queue)) == (2, 2)


# ── The world ─────────────────────────────────────────────────────────────


def test_raiders_kill_villagers_and_burn_buildings() -> None:
    world = _world()
    world.town.add("house")
    world.raiders.append(Squad("red", Counter({"soldier": 30}), _BASE))
    for _ in range(120):
        world.pass_time(1)
    assert {"villager_died", "lost"} <= {each.kind for each in world.happened}


def _deaths(unit: str) -> int:
    """How many villagers 10 raiders kill in 2 minutes."""
    world = _world(idle=40)
    world.raiders.append(Squad("red", Counter({unit: 10}), _BASE))
    for _ in range(120):
        world.pass_time(1)
    return sum(each.kind == "villager_died" for each in world.happened)


def test_riders_kill_more_villagers_than_a_mixed_group() -> None:
    assert _deaths("knight") > 2 * _deaths("soldier")


def _raiders_left(soldiers_at: tuple[float, float]) -> int:
    """How many of 10 raiders in the base are left after 10 s beside 60 soldiers there."""
    world = _world()
    raid = Squad("red", Counter({"soldier": 10}), _BASE)
    world.raiders.append(raid)
    world.army.append(Squad("blue", Counter({"militia": 60}), soldiers_at, ordered=True))
    for _ in range(10):
        world.pass_time(1)
    return raid.size


def test_soldiers_fight_only_the_raiders_close_to_them() -> None:
    far = (_BASE[0] + 0.1, _BASE[1])
    assert _raiders_left(_BASE) < _raiders_left(far) == 10


def test_raiders_nobody_fights_move_on_in_the_base() -> None:
    world = _world()
    raid = Squad("red", Counter({"soldier": 10}), _BASE)
    world.raiders.append(raid)
    for _ in range(120):
        world.pass_time(1)
    assert raid.place != _BASE and world.near_base(raid)


def test_soldiers_that_stand_somewhere_stuck_are_idle_only_after_the_next_order() -> None:
    world = _world()
    squad = Squad("blue", Counter({"militia": 10}), _BASE, stuck=True)
    world.army.append(squad)
    before = world.idle_squads()
    squad.march(_BASE)
    world.pass_time(1)
    assert (before, [each.size for each in world.idle_squads()]) == ([], [10])


@pytest.mark.parametrize(("riders", "better"), [(0.0, "militia"), (1.0, "spearman")])
def test_what_a_soldier_is_worth_depends_on_the_enemy(riders: float, better: str) -> None:
    worth = {
        unit: strength(Counter({unit: 10}), (), riders=riders) for unit in ("militia", "spearman")
    }
    assert max(worth, key=worth.__getitem__) == better


@pytest.mark.parametrize(("minute", "worth"), [(14, 1.0), (15, 1.35), (22, 2.05)])
def test_an_enemy_soldier_is_worth_more_in_each_age(minute: float, worth: float) -> None:
    """In the games of 2026-12-31 every raider had the upgrades of the earlier ages."""
    raiders = strength(Counter({"soldier": 1}), enemy_upgrades(minute))
    assert raiders == pytest.approx(worth)


@pytest.mark.parametrize(("changes", "minute"), [({}, 15.0), ({"game_minute": 23.0}, 23.0)])
def test_the_enemies_are_as_far_as_the_town_or_as_the_scenario_says(
    changes: dict[str, object], minute: float
) -> None:
    world = world_of(_scenario("raid_with_full_bank", **changes), 1)
    assert world.started_at_minute == minute


def test_a_goal_counts_from_its_minute() -> None:
    scenario = _scenario("riders_in_the_base")
    early, late = (len(goals_for(scenario, GameState(), frozenset(), at)) for at in (0, 5))
    assert (early, late) == (3, 5)


def test_a_lost_camp_leaves_its_miners_idle() -> None:
    world = _world()
    camp = world.town.add("mining_camp")
    camp.mine = world.town.mines[0]
    world.town.send_idle("gold")
    world.lose(camp)
    assert (world.town.workers["gold"], world.town.mines[0].camp) == (0, False)


def test_soldiers_find_what_was_hidden() -> None:
    scenario = _scenario("unseen_enemy")
    world = world_of(scenario, 1)
    green = world.neighbour("green")
    world.army.append(Squad("blue", Counter({"knight": 1}), green.place))
    world.pass_time(1)
    assert not green.hidden


def test_an_enemy_that_was_out_at_the_start_is_no_target() -> None:
    world = world_of(_scenario("army_in_a_won_town"), 1)
    assert "yellow" in world.beaten


def test_hands_refuse_an_order_they_do_not_know() -> None:
    hands = _hands(_world(), clumsiness=1.0)
    with pytest.raises(ValueError, match="no hands"):
        hands.carry_out({"type": "dance"}, PolicyState())


def test_a_villager_sent_to_a_false_farm_stands_idle() -> None:
    world = _world(idle=1, false_farms=1)
    hands = _hands(world)
    result = hands.carry_out({"type": "assign_idle", "resource": "food"}, PolicyState())
    assert (result.success, world.town.idle) == (True, 1)


@pytest.mark.parametrize(
    ("building", "place", "lost"),
    [("castle", (0.2, 0.5), True), ("castle", None, False), ("house", (0.2, 0.5), False)],
    ids=["at the edge", "inside the base", "no building that shoots"],
)
def test_only_a_building_that_guards_a_side_loses_its_builder(
    building: str, place: tuple[float, float] | None, lost: bool
) -> None:
    hands = _hands(_world(idle=1), lost_builders=1.0)
    hands.ledger.building_at = place
    founded = hands.world.town.found(building, seconds=100)
    assert founded is not None
    hands._lose_the_builder(founded)
    assert (founded.out_of_sight, founded.builders == 0) == (lost, lost)


# ── The verdict ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(("value", "holds"), [(1.9, False), (2.0, True), (4.0, True), (4.1, False)])
def test_a_check_has_a_lower_and_an_upper_limit(value: float, holds: bool) -> None:
    assert Check(measure="standing", of="castle", at_least=2, at_most=4).holds(value) is holds


def _verdict(*values: float) -> Verdict:
    check = Check(measure="villagers", at_least=50)
    scenario = Scenario(name="probe", about="-", minutes=1, checks=(check,), pass_share=0.75)
    outcomes = tuple(
        Outcome("probe", seed, (Judged(check, value),)) for seed, value in enumerate(values, 1)
    )
    return Verdict(scenario, outcomes)


def test_a_scenario_passes_with_enough_good_runs() -> None:
    assert _verdict(60, 60, 60, 40).passed


def test_a_failed_check_names_its_seeds() -> None:
    assert _verdict(60, 40, 60, 40).lines()[1].endswith("not in seeds 2, 4")


@pytest.mark.parametrize(
    ("bank", "minutes"),
    [({"gold": 10, "wood": 5000}, 2.0), ({"gold": 10, "wood": 900}, 0.0), ({"gold": 500}, 0.0)],
    ids=["short", "nothing to sell", "enough"],
)
def test_a_town_is_short_of_what_a_large_stock_could_buy(
    bank: dict[str, float], minutes: float
) -> None:
    played = play(_scenario("opening", minutes=1), 1, ByNeed())
    empty = {"food": 0, "wood": 0, "gold": 0, "stone": 0}
    first = replace(played.samples[0], second=0, bank={**empty, **bank})
    samples = (first, replace(first, second=120))
    assert measure(replace(played, samples=samples), "minutes_short", "gold") == minutes


def test_a_missing_building_counts_from_when_it_was_lost() -> None:
    played = play(_scenario("lost_building"), 1, ByNeed())
    assert 0 < measure(played, "minutes_missing", "stable") < 5


def _after(world: World, seconds: int) -> World:
    for _ in range(seconds):
        world.pass_time(1.0)
    return world


def _scouted() -> World:
    """A town in which 2 scouts look around for 2 minutes."""
    world = world_of(_scenario("scouts_in_the_base", events=()), 1)
    world.send_scouts("yellow", 2, minutes=2)
    return world


@pytest.mark.parametrize(("seconds", "scouts"), [(110, 2), (130, 0)], ids=["during", "after"])
def test_scouts_leave_when_their_time_is_over(seconds: int, scouts: int) -> None:
    assert len(_after(_scouted(), seconds).raiders) == scouts


def test_scouts_harm_nobody() -> None:
    world = _scouted()
    villagers = world.town.villagers
    assert _after(world, 110).town.villagers == villagers


def test_the_soldiers_that_fell_are_those_bought_and_not_there_any_more() -> None:
    played = play(_scenario("opening", minutes=1), 1, ByNeed())
    first = replace(played.samples[0], soldiers=10)
    last = replace(first, soldiers=6)
    bought = (Happening(5.0, "trained", "militia"), Happening(6.0, "trained", "villager"))
    played.world.happened[:] = bought
    fought = replace(played, samples=(first, last))
    assert measure(fought, "soldiers_lost") == 5


def _shown_of_green(world: World) -> int:
    return next(group.area for group in minimap_groups(world) if group.color == "green")


@pytest.mark.parametrize(
    ("seconds", "least", "most"),
    [(0, 20, 45), (60, 150, 250), (300, 450, 700)],
    ids=["nobody was there", "a minute there", "all seen"],
)
def test_a_far_town_shows_more_the_longer_soldiers_are_there(
    seconds: int, least: int, most: int
) -> None:
    world = world_of(_scenario("far_unknown_town"), 1)
    green = world.neighbour("green")
    green.glimpsed = 30.0
    green.be_seen(seconds)
    assert least <= _shown_of_green(world) <= most


@pytest.mark.parametrize(
    ("guard", "stay", "leave"),
    [
        (18, [{"knight": 18}], [{"knight": 22, "battering_ram": 3}]),
        (0, [], [{"knight": 40, "battering_ram": 3}]),
    ],
    ids=["a guard", "nobody"],
)
def test_a_guard_of_soldiers_stays_when_the_army_leaves(
    guard: int, stay: list[dict[str, int]], leave: list[dict[str, int]]
) -> None:
    army = Squad("blue", Counter({"battering_ram": 3, "knight": 40}), _BASE)
    parts = [[squad.units for squad in part] for part in split_guard([army], guard)]
    assert parts == [stay, leave]


def test_a_group_at_its_post_stays_outside_the_base() -> None:
    world = world_of(_scenario("group_outside_the_base", events=()), 1)
    world.send_raid(Raid(color="red", soldiers=(8, 8), unit="knight", keeps_to=(0.27, 0.27)))
    assert not any(world.near_base(raid) for raid in _after(world, 120).raiders)


@pytest.mark.parametrize(
    ("away", "shown"), [(0.27, 15), (0.15, 135)], ids=["in the fog", "in the base"]
)
def test_the_minimap_shows_a_part_of_a_group_until_it_is_in_the_base(
    away: float, shown: int
) -> None:
    world = world_of(_scenario("army_in_the_fog", events=()), 1)
    post = (away, away)
    world.send_raid(Raid(color="green", soldiers=(24, 24), keeps_to=post, glimpsed=(15, 15)))
    assert [each.area for each in surroundings(world).enemies] == [shown]


@pytest.mark.parametrize(("villagers", "code"), [(60, 0), (40, 1)])
def test_the_command_fails_with_a_scenario(
    monkeypatch: pytest.MonkeyPatch, villagers: float, code: int
) -> None:
    verdict = _verdict(villagers)
    monkeypatch.setattr("gameplay_agent.town_sim.run.run_all", lambda *_: [verdict])
    monkeypatch.setattr("sys.argv", ["town-sim", "opening"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == code


def test_the_command_refuses_a_scenario_it_does_not_have(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["town-sim", "nowhere"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2
