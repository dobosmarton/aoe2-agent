"""The army action: offered when soldiers and an enemy show, and carried out by
attack-moving the whole army, or its idle soldiers, to the enemy on the minimap."""

from __future__ import annotations

import asyncio
import functools
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.army_panel import SelectedArmy
from gameplay_agent.command_grid import icon_point
from gameplay_agent.minimap import read_minimap
from gameplay_agent.models import AttackArmyAction, validate_action
from gameplay_agent.players import OWN_COLOR, AttackOrder, PlayerGroup
from gameplay_agent.policy.army import ArmyReading
from gameplay_agent.policy.candidates import candidate_by_id, feasible_candidates
from gameplay_agent.policy.catalog import BY_ID
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.strategist_brief import strategist_brief

from tests.army_frames import FRAME_SIZE, ArmyGame, minimap, play

if TYPE_CHECKING:
    from gameplay_agent.players import EnemyColor

_ATTACKS = frozenset(spec.id for spec in BY_ID.values() if spec.kind == "attack")


@functools.cache
def _probe_groups() -> tuple[PlayerGroup, ...]:
    return read_minimap(minimap())


def _red() -> PlayerGroup:
    return next(group for group in _probe_groups() if group.color == "red")


def _only_red() -> tuple[PlayerGroup, ...]:
    """The probe's minimap without the other enemies."""
    return tuple(group for group in _probe_groups() if group.color in (OWN_COLOR, "red"))


def _army_state(**changes: object) -> PolicyState:
    """100 people, 40 of them villagers, with the probe's minimap."""
    state = PolicyState(
        age="Castle Age",
        population=100,
        population_cap=200,
        villagers=40,
        minimap_groups=_probe_groups(),
    )
    return replace(state, **changes)


# ---------------------------------------------------------------------------
# When the action is offered
# ---------------------------------------------------------------------------


def test_the_nearest_enemies_on_the_minimap_can_be_attacked() -> None:
    offered = {candidate.id for candidate in feasible_candidates(_army_state())}
    assert offered & _ATTACKS == {"attack_yellow", "attack_cyan"}


def test_nothing_is_attacked_without_soldiers() -> None:
    offered = {candidate.id for candidate in feasible_candidates(_army_state(villagers=100))}
    assert not offered & _ATTACKS


@pytest.mark.parametrize(("soldiers", "goes"), [(39, False), (40, True)])
def test_a_town_that_hardly_shows_needs_a_whole_army(soldiers: int, goes: bool) -> None:
    """On 2026-12-30 23 soldiers went to a town of which 21 pixels showed. It had over 500."""
    base = next(group for group in _probe_groups() if group.color == OWN_COLOR)
    state = _army_state(
        population=40 + soldiers,
        players_out=frozenset({"yellow"}),
        minimap_groups=(base, replace(_red(), area=21)),
    )
    assert (candidate_by_id("attack_red", state) is not None) is goes


@pytest.mark.parametrize(("soldiers", "goes"), [(57, False), (58, True)])
def test_the_guard_of_the_base_is_not_part_of_the_army(soldiers: int, goes: bool) -> None:
    state = _army_state(population=40 + soldiers)
    assert (candidate_by_id("attack_yellow", state) is not None) is goes


def test_nothing_is_attacked_while_the_army_is_unread() -> None:
    offered = {candidate.id for candidate in feasible_candidates(_army_state(villagers=None))}
    assert not offered & _ATTACKS


def test_a_player_missing_from_the_minimap_is_not_attacked() -> None:
    no_red = tuple(group for group in _probe_groups() if group.color != "red")
    assert candidate_by_id("attack_red", _army_state(minimap_groups=no_red)) is None


def test_a_held_attack_is_not_offered() -> None:
    held = _army_state(suppressed_actions=frozenset({"attack_red"}))
    assert candidate_by_id("attack_red", held) is None


def test_the_candidate_orders_the_army_against_its_colour() -> None:
    candidate = candidate_by_id("attack_cyan", _army_state())
    assert candidate is not None
    assert candidate.render() == [{"type": "attack_army", "color": "cyan", "intent": "attack_cyan"}]


def test_the_candidate_says_how_far_the_enemy_is() -> None:
    candidate = candidate_by_id("attack_yellow", _army_state())
    assert candidate is not None
    assert "0.44 map widths from your base" in candidate.description


def test_the_brief_names_each_enemy_and_its_distance() -> None:
    assert "yellow 0.44 map widths from your base" in strategist_brief(_army_state(), [])


def test_the_brief_says_when_no_enemy_shows() -> None:
    assert "Enemies on the minimap: none seen." in strategist_brief(PolicyState(), [])


def test_the_order_is_a_valid_action() -> None:
    action = validate_action({"type": "attack_army", "color": "red"})
    assert isinstance(action, AttackArmyAction)


def test_the_own_colour_cannot_be_attacked() -> None:
    assert validate_action({"type": "attack_army", "color": "blue"}) is None


def test_the_largest_group_does_not_depend_on_the_order_read() -> None:
    small = replace(_red(), area=1)
    state = _army_state(minimap_groups=(small, *_probe_groups()))
    assert state.largest_group("red") == _red()


def test_no_distance_is_given_without_the_own_base() -> None:
    enemies = tuple(group for group in _probe_groups() if group.is_enemy)
    candidate = candidate_by_id("attack_red", _army_state(minimap_groups=enemies))
    assert candidate is not None
    assert candidate.description == BY_ID["attack_red"].description


# ---------------------------------------------------------------------------
# Carrying it out
# ---------------------------------------------------------------------------


@pytest.fixture
def ledger(ledger: ex.ActionLedger) -> ex.ActionLedger:
    """100 people, 40 of them villagers, and a minimap with red just read."""
    ex.observe_age("Castle Age")
    ledger.population = (100, 200)
    ledger.population_known = True
    ledger.villagers = 40
    ledger.observe_minimap(_only_red(), ex._now())
    return ledger


@pytest.fixture
def army_away(ledger: ex.ActionLedger) -> None:
    ledger.travel.note_departure(0)
    ledger.last_attack = AttackOrder("red", ex._now(), _red().area)


def _see_raiders(ledger: ex.ActionLedger, area: int) -> None:
    """Raiders in the base, fewer than the soldiers there."""
    base = ex.ledger_policy_state(ledger).own_base
    assert base is not None
    raiders = PlayerGroup("cyan", base.point, area, base.place)
    ledger.base_watch.posture.observe(base.place, (raiders,), ex._now())


def _attack(monkeypatch: pytest.MonkeyPatch, game: ArmyGame, color: str = "red") -> ex.ActionResult:
    play(monkeypatch, game)
    return asyncio.run(ex._handle_attack_army({"color": color}, "attack_red"))


@pytest.mark.usefixtures("ledger")
def test_every_idle_group_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=2)
    _attack(monkeypatch, game)
    assert game.idle_groups == 0


@pytest.mark.usefixtures("ledger")
def test_the_whole_army_is_called_and_then_the_idle_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=2)
    _attack(monkeypatch, game)
    assert game.keys == ["shift+,", "r", "ctrl+,", "r", "ctrl+,"]


@pytest.mark.usefixtures("ledger")
def test_an_army_at_home_goes_whatever_it_does(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=0, others=True)
    assert (_attack(monkeypatch, game).success, game.clicks) == (True, [_red().point])


@pytest.mark.usefixtures("ledger")
def test_nobody_goes_without_the_army(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=1, others=True, arms_on_r=False)
    assert (_attack(monkeypatch, game).success, "ctrl+," in game.keys) == (False, False)


@pytest.mark.usefixtures("army_away")
def test_only_idle_soldiers_follow_an_army_that_is_away(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=2)
    _attack(monkeypatch, game)
    assert game.keys == ["ctrl+,", "r", "ctrl+,", "r", "ctrl+,"]


@pytest.mark.parametrize(
    ("area", "first_key"), [(20, "shift+,"), (80, "ctrl+,")], ids=["one raider", "a large raid"]
)
def test_only_a_large_raid_keeps_the_soldiers_with_an_order_at_home(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, area: int, first_key: str
) -> None:
    _see_raiders(ledger, area)
    game = ArmyGame(idle_groups=1)
    _attack(monkeypatch, game)
    assert game.keys[0] == first_key


def test_the_soldiers_an_attack_leaves_behind_are_at_home(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    ledger.unit_clicks_fail = True
    monkeypatch.setattr(ex, "read_selected_army", lambda _frame: SelectedArmy(((0, 0),) * 45))
    _attack(monkeypatch, ArmyGame(idle_groups=1))
    assert ex.ledger_policy_state(ledger).soldiers_at_home == 15


@pytest.mark.usefixtures("ledger")
def test_the_army_is_sent_to_the_enemy_s_largest_group(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=1)
    _attack(monkeypatch, game)
    assert game.clicks == [_red().point]


@pytest.mark.usefixtures("ledger")
def test_an_order_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _attack(monkeypatch, ArmyGame(idle_groups=1)).success


def test_an_order_is_confirmed(monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger) -> None:
    _attack(monkeypatch, ArmyGame(idle_groups=1))
    assert [(o.action, o.status) for o in ledger.outcomes] == [("attack_red", "confirmed")]


def test_an_order_leaves_no_soldier_idle(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _attack(monkeypatch, ArmyGame(idle_groups=1))
    assert ledger.army is not None and not ledger.army.idle


@pytest.mark.usefixtures("army_away")
def test_at_most_four_groups_are_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four selections of 60 hold the population limit; more would mean a loop."""
    game = ArmyGame(idle_groups=10)
    _attack(monkeypatch, game)
    assert len(game.clicks) == 4


@pytest.mark.usefixtures("ledger")
def test_no_idle_soldier_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not _attack(monkeypatch, ArmyGame(idle_groups=0)).success


@pytest.mark.usefixtures("ledger")
def test_no_soldier_presses_no_attack_key(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=0)
    _attack(monkeypatch, game)
    assert game.keys == ["shift+,"]


def test_finding_no_idle_soldier_is_a_reading(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _attack(monkeypatch, ArmyGame(idle_groups=0))
    assert ledger.army is not None and not ledger.army.idle


def test_no_attack_is_offered_while_an_army_away_has_no_idle_soldier() -> None:
    busy = _army_state(army=ArmyReading(idle=False, at=0.0), soldiers_since_departure=0)
    assert not {candidate.id for candidate in feasible_candidates(busy)} & _ATTACKS


@pytest.mark.parametrize(
    ("idle", "last_target", "goes"),
    [(45, "yellow", False), (46, "yellow", True), (10, "red", False), (11, "red", True)],
    ids=["too few", "enough", "too few to join the army", "enough to join it"],
)
def test_the_idle_soldiers_alone_must_be_enough(
    idle: int, last_target: EnemyColor, goes: bool
) -> None:
    """On 2026-12-29 19 of 77 soldiers went alone, as the whole army was counted. 6 of the
    idle ones stay as a guard."""
    away = _army_state(
        minimap_groups=_only_red(),
        soldiers_since_departure=0,
        army=ArmyReading(idle=True, at=0.0, soldiers=idle),
        last_attack=AttackOrder(last_target, 0.0, 100),
        captured_at=1000.0,
    )
    assert (candidate_by_id("attack_red", away) is not None) is goes


_RAIDER = PlayerGroup("cyan", (0, 0), 20, (0.5, 0.5))


@pytest.mark.parametrize(
    ("changes", "free"),
    [
        ({}, True),
        ({"seconds_since_large_raid": 30.0}, False),
        ({"villagers_dying": True}, False),
        ({"villagers": 97}, False),
        ({"soldiers_since_departure": 0}, False),
        ({"intruder": None, "seconds_since_large_raid": 30.0}, True),
    ],
    ids=[
        "a few enemies near",
        "between two waves",
        "villagers die",
        "more enemies than soldiers",
        "it is away",
        "nobody near",
    ],
)
def test_a_few_enemies_near_the_base_do_not_hold_the_army(
    changes: dict[str, object], free: bool
) -> None:
    """On 2026-12-30 they held 66 to 106 soldiers at home for 5 minutes."""
    near = {"posture": "attack", "intruder": _RAIDER, "intruders_area": 20}
    assert _army_state(**{**near, **changes}).whole_army_free is free


def test_the_whole_army_goes_from_home_whatever_the_last_look_found() -> None:
    few = _army_state(army=ArmyReading(idle=True, at=0.0, soldiers=2))
    assert candidate_by_id("attack_yellow", few) is not None


@pytest.mark.usefixtures("ledger")
def test_the_minimap_is_not_clicked_unless_attack_move_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A minimap click with soldiers selected would walk them there, and move the camera."""
    game = ArmyGame(idle_groups=1, arms_on_r=False)
    result = _attack(monkeypatch, game)
    assert (result.success, game.clicks) == (False, [])


@pytest.mark.usefixtures("ledger")
def test_a_refused_click_is_cancelled_with_the_x(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=1, takes_minimap_click=False)
    _attack(monkeypatch, game)
    assert game.clicks == [_red().point, icon_point("cancel", FRAME_SIZE[1])]


@pytest.mark.usefixtures("ledger")
def test_a_refused_click_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=1, takes_minimap_click=False)
    assert not _attack(monkeypatch, game).success


@pytest.mark.usefixtures("ledger")
def test_a_refused_click_never_presses_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=1, takes_minimap_click=False)
    _attack(monkeypatch, game)
    assert "escape" not in game.keys


@pytest.mark.usefixtures("ledger")
def test_the_handler_refuses_the_own_colour(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ArmyGame(idle_groups=1)
    assert (_attack(monkeypatch, game, OWN_COLOR).success, game.keys) == (False, [])


@pytest.mark.usefixtures("ledger")
def test_an_old_minimap_reading_is_not_acted_on(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    clock[0] += 60
    game = ArmyGame(idle_groups=1)
    result = _attack(monkeypatch, game)
    assert (result.success, game.keys) == (False, [])


def test_a_player_gone_from_the_minimap_is_not_attacked(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    no_red = tuple(group for group in _probe_groups() if group.color != "red")
    ledger.observe_minimap(no_red, ex._now())
    game = ArmyGame(idle_groups=1)
    assert (_attack(monkeypatch, game).success, game.keys) == (False, [])


def test_an_order_is_remembered_as_the_last_attack(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _attack(monkeypatch, ArmyGame(idle_groups=1))
    assert ledger.last_attack is not None and ledger.last_attack.color == "red"


def test_no_idle_soldier_is_not_an_attack(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _attack(monkeypatch, ArmyGame(idle_groups=0))
    assert ledger.last_attack is None
