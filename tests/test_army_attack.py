"""The army action: offered when soldiers and an enemy show, and carried out by
attack-moving every idle soldier to the enemy on the minimap."""

from __future__ import annotations

import asyncio
import functools
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.command_grid import icon_point
from gameplay_agent.minimap import read_minimap
from gameplay_agent.models import AttackArmyAction, validate_action
from gameplay_agent.players import ENEMY_COLORS, OWN_COLOR, PlayerGroup
from gameplay_agent.policy.candidates import candidate_by_id, feasible_candidates
from gameplay_agent.policy.catalog import BY_ID
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.strategist_brief import strategist_brief

from tests.army_frames import FRAME_SIZE, grid, minimap

if TYPE_CHECKING:
    import numpy as np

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


class _Game:
    """Idle soldiers in groups of up to 60, and the command grid the game shows them."""

    def __init__(
        self, idle_groups: int, *, arms_on_r: bool = True, takes_minimap_click: bool = True
    ) -> None:
        self.idle_groups = idle_groups
        self.arms_on_r = arms_on_r
        self.takes_minimap_click = takes_minimap_click
        self.selected = False
        self.armed = False
        self.ordered = False
        self.keys: list[str] = []
        self.clicks: list[tuple[int, int]] = []

    async def press(self, action: dict[str, object]) -> ex.ActionResult:
        key = str(action["key"])
        modifiers = action.get("modifiers", [])
        self.keys.append("+".join([*modifiers, key]) if isinstance(modifiers, list) else key)
        if key == "," and modifiers == ["ctrl"]:
            self.selected, self.armed, self.ordered = self.idle_groups > 0, False, False
        elif key == "r" and self.selected and self.arms_on_r:
            self.armed = True
        return ex.ActionResult(True, "ok")

    def click(self, x: int, y: int) -> None:
        self.clicks.append((x, y))
        if not self.armed:
            return
        if (x, y) == icon_point("cancel", FRAME_SIZE[1]):
            self.armed = False
        elif self.takes_minimap_click:
            self.armed, self.ordered = False, True
            self.idle_groups -= 1

    async def capture(self, _after: float) -> np.ndarray:
        if self.armed:
            return grid("attack_armed")
        if self.ordered:
            return grid("ordered")
        return grid("idle_group" if self.selected else "nothing_selected")


@pytest.fixture
def ledger(ledger: ex.ActionLedger) -> ex.ActionLedger:
    """100 people, 40 of them villagers, and the probe's minimap just read."""
    ledger.population = (100, 200)
    ledger.population_known = True
    ledger.villagers = 40
    ledger.observe_minimap(_probe_groups(), ex._now())
    return ledger


def _attack(monkeypatch: pytest.MonkeyPatch, game: _Game, color: str = "red") -> ex.ActionResult:
    monkeypatch.setattr(ex, "pyautogui", game)
    monkeypatch.setattr(ex, "execute_action", game.press)
    monkeypatch.setattr(ex, "_preview_capture_fn", game.capture)
    monkeypatch.setattr(ex, "_window_offset", (0, 0))
    monkeypatch.setattr(ex, "_input_scale", 1.0)
    monkeypatch.setattr(ex, "_GRID_SETTLE_SECONDS", 0.0)
    return asyncio.run(ex._handle_attack_army({"color": color}, "attack_red"))


@pytest.mark.usefixtures("ledger")
def test_every_idle_group_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _Game(idle_groups=2)
    _attack(monkeypatch, game)
    assert game.idle_groups == 0


@pytest.mark.usefixtures("ledger")
def test_the_army_is_selected_until_none_is_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _Game(idle_groups=2)
    _attack(monkeypatch, game)
    assert game.keys == ["ctrl+,", "r", "ctrl+,", "r", "ctrl+,"]


@pytest.mark.usefixtures("ledger")
def test_the_army_is_sent_to_the_enemy_s_largest_group(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _Game(idle_groups=1)
    _attack(monkeypatch, game)
    assert game.clicks == [_red().point]


@pytest.mark.usefixtures("ledger")
def test_an_order_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _attack(monkeypatch, _Game(idle_groups=1)).success


def test_an_order_is_confirmed(monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger) -> None:
    _attack(monkeypatch, _Game(idle_groups=1))
    assert [(o.action, o.status) for o in ledger.outcomes] == [("attack_red", "confirmed")]


def test_every_attack_waits_after_an_order(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _attack(monkeypatch, _Game(idle_groups=1))
    assert set(ledger.retry_after) >= _ATTACKS


@pytest.mark.usefixtures("ledger")
def test_at_most_four_groups_are_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four selections of 60 hold the population limit; more would mean a loop."""
    game = _Game(idle_groups=10)
    _attack(monkeypatch, game)
    assert len(game.clicks) == 4


@pytest.mark.usefixtures("ledger")
def test_no_idle_soldier_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not _attack(monkeypatch, _Game(idle_groups=0)).success


@pytest.mark.usefixtures("ledger")
def test_no_idle_soldier_presses_no_attack_key(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _Game(idle_groups=0)
    _attack(monkeypatch, game)
    assert game.keys == ["ctrl+,"]


def test_no_idle_soldier_holds_every_attack(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _attack(monkeypatch, _Game(idle_groups=0))
    assert set(ledger.retry_after) >= _ATTACKS


@pytest.mark.usefixtures("ledger")
def test_the_minimap_is_not_clicked_unless_attack_move_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A minimap click with soldiers selected would walk them there, and move the camera."""
    game = _Game(idle_groups=1, arms_on_r=False)
    result = _attack(monkeypatch, game)
    assert (result.success, game.clicks) == (False, [])


@pytest.mark.usefixtures("ledger")
def test_a_refused_click_is_cancelled_with_the_x(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _Game(idle_groups=1, takes_minimap_click=False)
    _attack(monkeypatch, game)
    assert game.clicks == [_red().point, icon_point("cancel", FRAME_SIZE[1])]


@pytest.mark.usefixtures("ledger")
def test_a_refused_click_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _Game(idle_groups=1, takes_minimap_click=False)
    assert not _attack(monkeypatch, game).success


@pytest.mark.usefixtures("ledger")
def test_a_refused_click_never_presses_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _Game(idle_groups=1, takes_minimap_click=False)
    _attack(monkeypatch, game)
    assert "escape" not in game.keys


@pytest.mark.usefixtures("ledger")
def test_the_handler_refuses_the_own_colour(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _Game(idle_groups=1)
    assert (_attack(monkeypatch, game, OWN_COLOR).success, game.keys) == (False, [])


@pytest.mark.usefixtures("ledger")
def test_an_old_minimap_reading_is_not_acted_on(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    clock[0] += 60
    game = _Game(idle_groups=1)
    result = _attack(monkeypatch, game)
    assert (result.success, game.keys) == (False, [])


def test_a_player_gone_from_the_minimap_is_not_attacked(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    no_red = tuple(group for group in _probe_groups() if group.color != "red")
    ledger.observe_minimap(no_red, ex._now())
    game = _Game(idle_groups=1)
    assert (_attack(monkeypatch, game).success, game.keys) == (False, [])


def test_an_order_is_remembered_as_the_last_attack(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _attack(monkeypatch, _Game(idle_groups=1))
    assert ledger.last_attack is not None and ledger.last_attack.color == "red"


def test_no_idle_soldier_is_not_an_attack(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _attack(monkeypatch, _Game(idle_groups=0))
    assert ledger.last_attack is None
