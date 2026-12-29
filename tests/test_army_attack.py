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
from gameplay_agent.players import ENEMY_COLORS, OWN_COLOR, AttackOrder, PlayerGroup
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


def _army_state(**changes: object) -> PolicyState:
    """100 people, 40 of them villagers, with the probe's minimap."""
    state = PolicyState(
        population=100, population_cap=200, villagers=40, minimap_groups=_probe_groups()
    )
    return replace(state, **changes)


# ---------------------------------------------------------------------------
# When the action is offered
# ---------------------------------------------------------------------------


def test_every_enemy_on_the_minimap_can_be_attacked() -> None:
    offered = {candidate.id for candidate in feasible_candidates(_army_state())}
    assert offered & _ATTACKS == {f"attack_{color}" for color in ENEMY_COLORS}


def test_nothing_is_attacked_without_soldiers() -> None:
    offered = {candidate.id for candidate in feasible_candidates(_army_state(villagers=100))}
    assert not offered & _ATTACKS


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
    candidate = candidate_by_id("attack_red", _army_state())
    assert candidate is not None
    assert candidate.render() == [{"type": "attack_army", "color": "red", "intent": "attack_red"}]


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
    """100 people, 40 of them villagers, and the probe's minimap just read."""
    ledger.population = (100, 200)
    ledger.population_known = True
    ledger.villagers = 40
    ledger.observe_minimap(_probe_groups(), ex._now())
    return ledger


@pytest.fixture
def army_away(ledger: ex.ActionLedger) -> None:
    ledger.travel.note_departure(0)
    ledger.last_attack = AttackOrder("red", ex._now(), _red().area)


@pytest.fixture
def near_enemies(ledger: ex.ActionLedger) -> None:
    """A few raiders near the base, and more soldiers there than they can fight."""
    base = ex.ledger_policy_state(ledger).own_base
    assert base is not None
    raiders = PlayerGroup("cyan", base.point, 20, base.place)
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


@pytest.mark.usefixtures("near_enemies")
def test_only_idle_soldiers_go_while_enemies_are_near_the_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = ArmyGame(idle_groups=1)
    _attack(monkeypatch, game)
    assert "shift+," not in game.keys


def test_the_soldiers_an_attack_leaves_behind_are_at_home(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    monkeypatch.setattr(ex, "read_selected_army", lambda _frame: SelectedArmy(fighters=45))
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
    [(19, "yellow", False), (40, "yellow", True), (4, "red", False), (5, "red", True)],
    ids=["too few", "enough", "too few to join the army", "enough to join it"],
)
def test_the_idle_soldiers_alone_must_be_enough(
    idle: int, last_target: EnemyColor, goes: bool
) -> None:
    """On 2026-12-29 19 of 77 soldiers went alone, as the whole army was counted."""
    away = _army_state(
        soldiers_since_departure=0,
        army=ArmyReading(idle=True, at=0.0, soldiers=idle),
        last_attack=AttackOrder(last_target, 0.0, 100),
        captured_at=1000.0,
    )
    assert (candidate_by_id("attack_red", away) is not None) is goes


def test_the_whole_army_goes_from_home_whatever_the_last_look_found() -> None:
    few = _army_state(army=ArmyReading(idle=True, at=0.0, soldiers=2))
    assert candidate_by_id("attack_red", few) is not None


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
