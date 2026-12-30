"""How many soldiers stay at home during an attack, and how they are kept there."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.army_panel import SelectedArmy
from gameplay_agent.players import PlayerGroup
from gameplay_agent.policy.home_guard import home_guard, soldiers_to_keep

from tests.army_frames import HeldKeysGame, play
from tests.needs_town import BASE, GUARDED, town

if TYPE_CHECKING:
    from gameplay_agent.game_profile import PlayerColor

_ENEMIES: tuple[PlayerColor, ...] = ("yellow", "green", "red", "cyan")
_RED_TOWN = PlayerGroup("red", (2600, 1700), 200, (0.3, 0.4))
_HOME = PlayerGroup("blue", (2800, 1700), 900, (0.8, 0.4))


# ---------------------------------------------------------------------------
# How many
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("out", "guard"), [(0, 18), (1, 12), (2, 6), (3, 0)])
def test_fewer_soldiers_stay_the_fewer_enemies_are_left(out: int, guard: int) -> None:
    peaks = dict.fromkeys(_ENEMIES, 300)
    state = town(enemy_peaks=peaks, minimap_groups=(BASE,), players_out=frozenset(_ENEMIES[:out]))
    assert home_guard(state) == guard


def test_an_enemy_nobody_saw_is_expected_until_one_is_out() -> None:
    assert home_guard(town(enemy_peaks={"red": 300}, minimap_groups=(BASE,))) == 6


@pytest.mark.parametrize(
    ("changes", "guard"),
    [
        ({**GUARDED, "food": 2000, "gold": 2000}, 0),
        ({"food": 2000, "gold": 2000}, 18),
        ({**GUARDED, "food": 100, "wood": 100, "gold": 100}, 18),
        ({**GUARDED, "food": 2000, "gold": 2000, "population_cap": 105}, 18),
    ],
    ids=["a castle and a full bank", "no castle", "an empty bank", "no room"],
)
def test_nobody_stays_where_a_castle_and_the_bank_answer_a_raid(
    changes: dict[str, object], guard: int
) -> None:
    peaks = dict.fromkeys(_ENEMIES, 300)
    assert home_guard(town(enemy_peaks=peaks, minimap_groups=(BASE,), **changes)) == guard


@pytest.mark.parametrize(
    ("posture", "area", "stay"),
    [("peace", 0, 18), ("attack", 20, 18), ("attack", 140, 41)],
    ids=["nobody near", "one raider", "more than the guard can meet"],
)
def test_enough_stay_for_the_enemies_near_the_base(posture: str, area: int, stay: int) -> None:
    peaks = dict.fromkeys(_ENEMIES, 300)
    state = town(enemy_peaks=peaks, minimap_groups=(BASE,), posture=posture, intruders_area=area)
    assert soldiers_to_keep(state) == stay


# ---------------------------------------------------------------------------
# How they are kept at home
# ---------------------------------------------------------------------------


def _pictures(count: int) -> SelectedArmy:
    return SelectedArmy(tuple((700 + 40 * place, 1700) for place in range(count)))


@pytest.fixture
def at_home(ledger: ex.ActionLedger) -> ex.ActionLedger:
    """60 soldiers at home, and red's town on the minimap: 6 of them have to stay."""
    ex.observe_age("Castle Age")
    ex.observe_hud(140, 200, {"wood": 100}, input_revision=0, villagers=80)
    ledger.observe_minimap((_HOME, _RED_TOWN), ex._now())
    return ledger


def _attack(monkeypatch: pytest.MonkeyPatch, *armies: SelectedArmy) -> HeldKeysGame:
    """Attack red while the panel shows `armies`, one look after another."""
    game = HeldKeysGame(idle_groups=2)
    play(monkeypatch, game)
    looks = iter(armies)
    monkeypatch.setattr(ex, "read_selected_army", lambda _frame: next(looks, armies[-1]))
    asyncio.run(ex._handle_attack_army({"color": "red"}, "attack_red"))
    return game


@pytest.mark.usefixtures("at_home")
def test_the_last_pictures_are_taken_out_one_by_one(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _attack(monkeypatch, _pictures(60), _pictures(54), _pictures(6))
    assert game.clicks == [*reversed(_pictures(60).fighting[-6:]), _RED_TOWN.point]


@pytest.mark.usefixtures("at_home")
def test_ctrl_alone_is_held_for_them(monkeypatch: pytest.MonkeyPatch) -> None:
    game = _attack(monkeypatch, _pictures(60), _pictures(54), _pictures(6))
    assert game.held_at_click == [("ctrl",)] * 6 + [()]


def test_the_guard_is_at_home_afterwards(
    monkeypatch: pytest.MonkeyPatch, at_home: ex.ActionLedger
) -> None:
    _attack(monkeypatch, _pictures(60), _pictures(54), _pictures(6))
    assert ex.ledger_policy_state(at_home).soldiers_at_home == 6


def test_the_guard_is_idle_afterwards(
    monkeypatch: pytest.MonkeyPatch, at_home: ex.ActionLedger
) -> None:
    _attack(monkeypatch, _pictures(60), _pictures(54), _pictures(6))
    assert at_home.army is not None and at_home.army.soldiers == 6


def test_all_go_when_the_clicks_do_not_work(
    monkeypatch: pytest.MonkeyPatch, at_home: ex.ActionLedger
) -> None:
    game = _attack(monkeypatch, _pictures(60))
    assert (at_home.unit_clicks_fail, game.keys[:3]) == (True, ["shift+,", "shift+,", "r"])
