"""How the executor calls the army home, keeps siege units out of a defence, and sends
scouts and crowds of idle villagers."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.army_panel import SelectedArmy
from gameplay_agent.players import DarkPlace, PlayerGroup, Surroundings
from gameplay_agent.policy.army import ArmyReading
from gameplay_agent.policy.posture import PostureTracker

from tests.army_frames import HeldKeysGame, play

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np

_HOME = PlayerGroup("blue", (2800, 1700), 900, (0.8, 0.4))
_FOE = PlayerGroup("red", (2600, 1700), 200, (0.3, 0.4))
_RAIDERS = PlayerGroup("cyan", (2790, 1710), 130, (0.75, 0.4))
_RAM = (700, 1700)
_FIVE = tuple((740 + 40 * place, 1700) for place in range(5))
_FIGHTERS = SelectedArmy(_FIVE)
_WITH_A_RAM = SelectedArmy(_FIVE, (_RAM,))


@pytest.fixture
def raided(ledger: ex.ActionLedger) -> ex.ActionLedger:
    """A large raid on the base while 60 soldiers are at red's town."""
    ex.observe_hud(140, 200, {"wood": 900}, input_revision=0, villagers=80)
    ledger.observe_minimap((_HOME, _FOE), ex._now())
    ledger.travel.note_departure(0)
    watch = ledger.base_watch
    watch.last_reading_at = ex._now()
    watch.posture.observe(_HOME.place, (_RAIDERS,), ex._now())
    watch.posture.posture = "attack"
    return ledger


def _shows(monkeypatch: pytest.MonkeyPatch, *armies: SelectedArmy) -> None:
    """The armies the selection panel shows, one look after another; the last one stays."""
    left: Iterator[SelectedArmy] = iter(armies)

    def read(_frame: np.ndarray) -> SelectedArmy:
        return next(left, armies[-1])

    monkeypatch.setattr(ex, "read_selected_army", read)


def _defend(monkeypatch: pytest.MonkeyPatch, *armies: SelectedArmy) -> tuple[bool, HeldKeysGame]:
    game = HeldKeysGame(idle_groups=1)
    play(monkeypatch, game)
    _shows(monkeypatch, *armies)
    return asyncio.run(ex._handle_defend_base({}, "defend")).success, game


# ---------------------------------------------------------------------------
# The defence
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("raided")
def test_an_army_away_is_called_whatever_it_does(monkeypatch: pytest.MonkeyPatch) -> None:
    _, game = _defend(monkeypatch, _FIGHTERS)
    assert game.keys == ["shift+,", "r", "ctrl+,"]


def test_an_army_called_home_is_at_home_a_minute_later(
    monkeypatch: pytest.MonkeyPatch, raided: ex.ActionLedger
) -> None:
    _defend(monkeypatch, _FIGHTERS)
    assert raided.travel.bought_since_departure(0, ex._now() + 60.0) is None


def test_an_army_at_home_gets_only_its_idle_soldiers_ordered(
    monkeypatch: pytest.MonkeyPatch, raided: ex.ActionLedger
) -> None:
    raided.travel = ex.ArmyTravel()
    _, game = _defend(monkeypatch, _FIGHTERS)
    assert game.keys == ["ctrl+,", "r", "ctrl+,"]


@pytest.fixture
def few_at_home(raided: ex.ActionLedger) -> ex.ActionLedger:
    """The same raid on a base with 10 soldiers, none of them away."""
    ex.observe_hud(90, 200, {"wood": 900}, input_revision=0, villagers=80)
    raided.travel = ex.ArmyTravel()
    return raided


@pytest.mark.usefixtures("few_at_home")
def test_a_base_in_danger_gets_its_busy_soldiers_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """On 2026-12-31 about 30 soldiers stood outside the town, not idle, while 33 villagers
    died."""
    _, game = _defend(monkeypatch, _FIGHTERS)
    assert game.keys == ["shift+,", "r", "ctrl+,"]


@pytest.mark.usefixtures("few_at_home")
def test_soldiers_on_their_way_to_the_raiders_are_not_called_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _defend(monkeypatch, _FIGHTERS)
    _, game = _defend(monkeypatch, _FIGHTERS)
    assert "shift+," not in game.keys


def _comes_near(ledger: ex.ActionLedger, group: PlayerGroup) -> None:
    """`group` is all that moves near the base."""
    ledger.base_watch.posture = PostureTracker()
    ledger.base_watch.posture.observe(_HOME.place, (group,), ex._now())


def test_soldiers_meet_a_ship_on_land(
    monkeypatch: pytest.MonkeyPatch, raided: ex.ActionLedger
) -> None:
    """On 2026-12-29 about 50 soldiers stood in a river for 10 minutes to reach one."""
    ship = replace(_RAIDERS, point=(2700, 1700), place=(0.6, 0.4), afloat=True)
    _comes_near(raided, ship)
    _, game = _defend(monkeypatch, _FIGHTERS)
    assert game.clicks == [(2750, 1700)]


def test_few_soldiers_do_not_walk_out_to_a_stronger_group(
    monkeypatch: pytest.MonkeyPatch, raided: ex.ActionLedger
) -> None:
    """On 2026-12-30 12 of 16 soldiers fell across a ford, sent there a few at a time."""
    ex.observe_hud(90, 200, {"wood": 900}, input_revision=0, villagers=80)
    raided.travel = ex.ArmyTravel()
    _comes_near(raided, replace(_RAIDERS, point=(2700, 1700), place=(0.55, 0.4)))
    _, game = _defend(monkeypatch, _FIGHTERS)
    assert game.clicks == [(2760, 1700)]


@pytest.mark.usefixtures("raided")
def test_a_ram_is_taken_out_of_the_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    _, game = _defend(monkeypatch, _WITH_A_RAM, _FIGHTERS)
    assert (game.clicks, game.held_at_click) == (
        [_RAM, _RAIDERS.point],
        [("ctrl", "shift"), ()],
    )


@pytest.mark.usefixtures("raided")
def test_rams_alone_are_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    success, game = _defend(monkeypatch, SelectedArmy((), (_RAM,)))
    assert (success, game.clicks) == (False, [])


def test_a_click_that_does_not_work_is_not_tried_again(
    monkeypatch: pytest.MonkeyPatch, raided: ex.ActionLedger
) -> None:
    success, game = _defend(monkeypatch, _WITH_A_RAM)
    assert (success, raided.panel_clicks_fail, game.clicks.count(_RAM)) == (True, True, 1)


# ---------------------------------------------------------------------------
# After an attack
# ---------------------------------------------------------------------------


def _gather(monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, idle: int) -> int | None:
    """The soldiers bought since the army left, a minute after the idle ones gathered."""
    ledger.army = ArmyReading(idle=True, at=ex._now(), soldiers=idle)
    play(monkeypatch, HeldKeysGame(idle_groups=1))
    asyncio.run(ex._handle_gather_army({}, "gather"))
    return ledger.travel.bought_since_departure(0, ex._now() + 60.0)


def test_an_army_that_rests_away_comes_home(
    monkeypatch: pytest.MonkeyPatch, raided: ex.ActionLedger
) -> None:
    assert _gather(monkeypatch, raided, idle=50) is None


def test_a_few_new_soldiers_that_gather_do_not_bring_the_army_home(
    monkeypatch: pytest.MonkeyPatch, raided: ex.ActionLedger
) -> None:
    assert _gather(monkeypatch, raided, idle=5) == 0


# ---------------------------------------------------------------------------
# Scouts
# ---------------------------------------------------------------------------


def _search(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, *names: str
) -> tuple[bool, HeldKeysGame]:
    """Search for an enemy with idle units whose names the panel gives one after another."""
    game = HeldKeysGame(idle_groups=1)
    play(monkeypatch, game)
    named = iter(names)

    async def refresh() -> bool:
        ledger.selected_name = next(named)
        return True

    monkeypatch.setattr(ex, "_selection_refresh", refresh)
    dark = DarkPlace((2450, 1750), (0.1, 0.6))
    ledger.base_watch.observe(_HOME, Surroundings(dark=(dark,)), ex._now())
    return asyncio.run(ex._handle_search_enemy({}, "search")).success, game


def test_a_siege_unit_does_not_scout(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    success, game = _search(monkeypatch, ledger, "Capped Ram", "Champion")
    assert (success, game.keys) == (True, [",", ",", "r", "h"])


def test_nobody_scouts_where_only_siege_units_are_idle(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    success, game = _search(monkeypatch, ledger, *["Trebuchet (Packed)"] * 4)
    assert (success, game.clicks) == (False, [])
