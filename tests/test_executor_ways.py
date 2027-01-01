"""The executor's other ways: counts and lost buildings, a camp at a mine out of view,
another side of the base, trade and defence."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Literal
from unittest.mock import MagicMock

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.minimap import read_minimap
from gameplay_agent.models import (
    BuildAction,
    DefendBaseAction,
    GatherArmyAction,
    ScoutAction,
    TradeAction,
    validate_action,
)
from gameplay_agent.players import (
    AttackOrder,
    DarkPlace,
    MineSquare,
    PlayerGroup,
    Surroundings,
)
from gameplay_agent.policy.catalog import BUILDINGS
from gameplay_agent.policy.sites import KnownMine
from gameplay_agent.targeting import ClickTarget

from tests.army_frames import ArmyGame, minimap, play

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_MINE = KnownMine("gold", (2700, 1700), (0.7, 0.4), 0.1, safe=True, has_camp=False)
_RAIDERS = PlayerGroup("cyan", (2790, 1710), 30, (0.75, 0.4))


# ---------------------------------------------------------------------------
# Counting buildings
# ---------------------------------------------------------------------------


def test_a_second_building_is_counted(ledger: ex.ActionLedger) -> None:
    ex.record_confirmed_buildings(["castle"])
    ledger.count_building("castle")
    assert ex.confirmed_building_counts() == {"castle": 2}


@pytest.mark.usefixtures("ledger")
def test_the_same_building_seen_again_is_not_counted_twice() -> None:
    for _ in range(3):
        ex.record_confirmed_buildings(["castle"])
    assert ex.confirmed_building_counts() == {"castle": 1}


def _lose(ledger: ex.ActionLedger, clock: list[float], building: str) -> None:
    for _ in range(2):
        clock[0] += 60.0
        ledger.selected_unit = "town_center"
        ledger.selected_at_revision = ledger.input_revision
        ledger.weigh_selection(building)


def test_a_rebuilt_building_counts_from_one(ledger: ex.ActionLedger, clock: list[float]) -> None:
    ex.record_confirmed_buildings(["castle"])
    ledger.count_building("castle")
    _lose(ledger, clock, "castle")
    ledger.count_building("castle")
    assert ledger.building_counts == {"castle": 1}


def test_losing_the_mining_camps_frees_their_mines(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    ex.record_confirmed_buildings(["mining_camp"])
    ledger.camps.append(_MINE.place)
    _lose(ledger, clock, "mining_camp")
    assert ledger.camps == []


def _note_town_center(ledger: ex.ActionLedger) -> None:
    key = next(key for (menu, key), spec in BUILDINGS.items() if spec.subject == "town_center")
    ex.observe_hud(60, 80, {"wood": 900, "stone": 700}, input_revision=0)
    ex._note_pending_placement(key, menu="q")


def test_a_town_center_holds_back_both_its_prices(ledger: ex.ActionLedger) -> None:
    _note_town_center(ledger)
    assert ledger.reservations() == {"wood": 275, "stone": 100}


# ---------------------------------------------------------------------------
# Where a building goes
# ---------------------------------------------------------------------------


@pytest.fixture
def base(ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    """The own base on the probe's minimap, with a window as high as its frame."""
    monkeypatch.setattr(ex, "_window_size", lambda: (3024, 1898))
    groups = read_minimap(minimap())
    ledger.observe_minimap(groups, ex._now())
    own = ex.own_base(groups)
    assert own is not None
    return own.point


_TOWN_CENTER = {"id": "t", "class": "town_center", "center": (1500, 900)}


@pytest.mark.usefixtures("base")
def test_the_first_tries_stay_in_view() -> None:
    ex.set_detected_entities([_TOWN_CENTER])
    assert ex._place_to_build("c", "w", None, "build_castle") is None


def test_a_castle_goes_to_the_base_when_nobody_could_find_it_again(
    base: tuple[int, int],
) -> None:
    """On 2026-12-31 the third castle stayed a scaffold for 9 minutes: it was placed right
    after the Town Center fell, in a view whose place on the map was not known."""
    assert ex._place_to_build("c", "w", None, "build_castle") == base


@pytest.mark.usefixtures("base")
def test_a_castle_stays_in_a_view_that_the_minimap_showed(ledger: ex.ActionLedger) -> None:
    ledger.view_point = (2700, 1700)
    assert ex._place_to_build("c", "w", None, "build_castle") is None


def test_a_building_at_the_edge_of_an_unknown_view_goes_to_the_base(base: tuple[int, int]) -> None:
    """On 2026-12-31 nobody found the market again: it was out of sight from the Town Center."""
    ex.set_detected_entities([{**_TOWN_CENTER, "center": (2600, 900)}])
    assert ex._place_to_build("d", "q", None, "build_market") == base


@pytest.mark.usefixtures("base")
def test_a_house_stays_in_any_view() -> None:
    """The population limit tells that it stands, so nobody has to find it."""
    assert ex._place_to_build("q", "q", None, "build_house") is None


def test_failed_placements_try_each_side_of_the_base(
    ledger: ex.ActionLedger, base: tuple[int, int]
) -> None:
    places: set[tuple[int, int] | None] = set()
    for failures in range(2, 6):
        ledger.failures_in_a_row["build_castle"] = failures
        places.add(ex._place_to_build("c", "w", None, "build_castle"))
    assert len(places) == 4 and not places & {None, base}


@pytest.mark.usefixtures("ledger", "base")
def test_a_drop_off_stays_at_its_resource() -> None:
    assert ex._place_to_build("r", "q", None, "build_lumber_camp") is None


def test_a_drop_off_without_a_free_place_looks_at_another_side_of_the_base(
    ledger: ex.ActionLedger, base: tuple[int, int]
) -> None:
    ledger.failures_in_a_row["build_lumber_camp"] = 2
    assert ex._place_to_build("r", "q", None, "build_lumber_camp") not in (None, base)


@pytest.mark.usefixtures("base")
def test_a_camp_for_a_mine_out_of_view_looks_at_the_mine() -> None:
    assert ex._place_to_build("e", "q", _MINE, "build_mining_camp") == _MINE.point


@pytest.mark.parametrize(
    ("builder", "seen", "at_base"),
    [("idle_press", "mill", True), ("click", "house", True), ("click", "mill", False)],
    ids=["an idle villager", "no drop-off in view", "a drop-off in view"],
)
def test_a_farm_goes_to_the_base_unless_a_place_for_it_is_in_view(
    ledger: ex.ActionLedger,
    base: tuple[int, int],
    builder: Literal["idle_press", "click"],
    seen: str,
    at_base: bool,
) -> None:
    ledger.selected_by = builder
    ex.set_detected_entities([{"id": "b", "class": seen, "center": (1500, 900)}])
    place = ex._place_to_build("a", "q", None, "build_farm")
    assert place == (base if at_base else None)


def _look(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, shown: str
) -> tuple[str | None, list[tuple[int, int]]]:
    clicks: list[tuple[int, int]] = []

    async def click(x: int, y: int, _button: str) -> None:
        clicks.append((x, y))

    async def rescan() -> bool:
        ledger.selected_unit = shown
        ledger.selected_at_revision = ledger.input_revision
        return True

    monkeypatch.setattr(ex, "_mouse_click", click)
    monkeypatch.setattr(ex, "_rescan_fn", rescan)
    monkeypatch.setattr(ex, "_window_offset", (0, 0))
    monkeypatch.setattr(ex, "_input_scale", 1.0)
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    return asyncio.run(ex._look_at(_MINE.point)), clicks


def test_looking_at_a_place_clicks_the_minimap(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    assert _look(monkeypatch, ledger, "villager")[1] == [_MINE.point]


def test_the_cursor_leaves_the_minimap_after_the_look(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    """While it stays there, its tooltip covers a part of the view."""
    mouse = MagicMock()
    monkeypatch.setattr(ex, "pyautogui", mouse)
    _look(monkeypatch, ledger, "villager")
    mouse.moveTo.assert_called_once_with(*ex._layout().selection_panel_point)


def test_looking_at_a_place_succeeds_with_the_villager_still_selected(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    assert _look(monkeypatch, ledger, "villager")[0] is None


def test_looking_at_a_place_fails_when_the_villager_is_no_longer_selected(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    assert _look(monkeypatch, ledger, "town_center")[0] is not None


# ---------------------------------------------------------------------------
# Trade
# ---------------------------------------------------------------------------


def _trade(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, after: dict[str, int], lots: int = 2
) -> tuple[ex.ActionResult, list[str]]:
    keys: list[str] = []
    ex.observe_hud(100, 150, {"wood": 5000, "food": 900, "gold": 20}, input_revision=0)
    ex.observe_age("Castle Age")
    ledger.buildings_confirmed.add("market")

    async def press(action: dict[str, object]) -> ex.ActionResult:
        if action.get("economic_input"):
            keys.append(str(action["key"]))
        return ex.ActionResult(True, "pressed")

    async def refresh() -> bool:
        ledger.resources = after
        return True

    monkeypatch.setattr(ex, "execute_action", press)
    monkeypatch.setattr(ex, "_check_building_selected", lambda _building: None)
    monkeypatch.setattr(ex, "_selection_refresh", refresh)
    order: dict[str, object] = {"trade": "sell_wood", "lots": lots}
    return asyncio.run(ex._handle_trade(order, "gold")), keys


def test_a_trade_presses_its_key_once_per_lot(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    after = {"wood": 4800, "food": 900, "gold": 160}
    assert _trade(monkeypatch, ledger, after)[1] == ["s", "s"]


@pytest.mark.parametrize(
    ("wood", "traded"), [(4800, True), (5000, False)], ids=["paid", "nothing was paid"]
)
def test_a_trade_succeeds_only_when_it_was_paid(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, wood: int, traded: bool
) -> None:
    after = {"wood": wood, "food": 900, "gold": 160}
    assert _trade(monkeypatch, ledger, after)[0].success is traded


# ---------------------------------------------------------------------------
# Defence
# ---------------------------------------------------------------------------


def _defend(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, intruder: PlayerGroup | None
) -> tuple[ex.ActionResult, ArmyGame]:
    game = ArmyGame(idle_groups=1)
    play(monkeypatch, game)
    monkeypatch.setattr(type(ledger.base_watch.posture), "intruder", intruder)
    ledger.base_watch.last_reading_at = ex._now()
    return asyncio.run(ex._handle_defend_base({}, "defend")), game


def test_the_idle_army_goes_to_the_intruders(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    result, game = _defend(monkeypatch, ledger, _RAIDERS)
    assert (result.success, game.clicks) == (True, [_RAIDERS.point])


def test_nobody_is_sent_when_no_enemy_is_near(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    result, game = _defend(monkeypatch, ledger, None)
    assert (result.success, game.clicks) == (False, [])


# ---------------------------------------------------------------------------
# The meeting point, and a scout
# ---------------------------------------------------------------------------

_HOME = PlayerGroup("blue", (2800, 1700), 900, (0.8, 0.4))
_FOE = PlayerGroup("red", (2600, 1700), 200, (0.3, 0.4))
_DARK = DarkPlace((2690, 1690), (0.65, 0.4))


def _gather(monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger) -> ArmyGame:
    game = ArmyGame(idle_groups=1)
    play(monkeypatch, game)
    ledger.observe_minimap((_HOME, _FOE), ex._now())
    ledger.units_bought["knight"] = 7
    asyncio.run(ex._handle_gather_army({}, "gather"))
    return game


def test_the_idle_soldiers_gather_beside_the_base(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    assert _gather(monkeypatch, ledger).clicks == [(2752, 1700)]


def test_soldiers_that_gathered_are_not_new_any_more(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _gather(monkeypatch, ledger)
    assert ex.ledger_policy_state(ledger).new_soldiers == 0


def _scout(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, idle_groups: int
) -> tuple[ex.ActionResult, ArmyGame]:
    game = ArmyGame(idle_groups=idle_groups)
    play(monkeypatch, game)
    ledger.base_watch.observe(_HOME, Surroundings(dark=(_DARK,)), ex._now())
    return asyncio.run(ex._handle_scout({}, "scout")), game


def test_one_soldier_goes_to_the_unseen_place_and_the_camera_comes_back(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    result, game = _scout(monkeypatch, ledger, idle_groups=1)
    assert (result.success, game.clicks, game.keys) == (True, [_DARK.point], [",", "r", "h"])


def test_a_scout_that_was_sent_is_not_sent_again(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _scout(monkeypatch, ledger, idle_groups=1)
    assert ledger.base_watch.dark_places() == ()


def test_without_an_idle_soldier_the_place_stays_open(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    result, game = _scout(monkeypatch, ledger, idle_groups=0)
    assert (result.success, game.clicks) == (False, [])
    assert ledger.base_watch.dark_places() == (_DARK,)


# ---------------------------------------------------------------------------
# Evidence of an attack from outside the minimap
# ---------------------------------------------------------------------------


def _posture_after(ledger: ex.ActionLedger, clock: list[float]) -> str:
    """The posture once 15 s of readings with a small enemy group near passed."""
    raider = replace(_RAIDERS, area=5, place=(0.6, 0.4))
    for _ in range(15):
        clock[0] += 1.0
        place = (raider.place[0] + 0.02 * (clock[0] % 2), raider.place[1])
        near = Surroundings(enemies=(replace(raider, place=place),))
        ledger.base_watch.observe(_HOME, near, clock[0])
    return ledger.base_watch.posture.posture


def test_a_few_enemies_alone_are_no_attack(ledger: ex.ActionLedger, clock: list[float]) -> None:
    assert _posture_after(ledger, clock) == "peace"


def test_villagers_that_die_near_them_make_it_one(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    for villagers in (60, 60, 57, 57):
        ex.observe_hud(80, 100, {"food": 100}, villagers=villagers, input_revision=0)
    assert _posture_after(ledger, clock) == "attack"


def test_the_game_s_warning_makes_it_one(ledger: ex.ActionLedger, clock: list[float]) -> None:
    ledger.note_attack_message(clock[0])
    assert _posture_after(ledger, clock) == "attack"


def test_the_warning_says_nothing_while_the_army_attacks(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    ledger.last_attack = AttackOrder("red", clock[0] - 60, 200)
    ledger.note_attack_message(clock[0])
    assert _posture_after(ledger, clock) == "peace"


@pytest.mark.parametrize(("seconds_ago", "posture"), [(60, "peace"), (400, "attack")])
def test_the_warning_says_nothing_while_a_scout_is_out(
    ledger: ex.ActionLedger, clock: list[float], seconds_ago: int, posture: str
) -> None:
    """On 2026-12-30 soldiers left for a far town, as scouts were hit there."""
    ledger.base_watch.scouts.note_sent((0.1, 0.6), clock[0] - seconds_ago)
    ledger.note_attack_message(clock[0])
    assert _posture_after(ledger, clock) == posture


# ---------------------------------------------------------------------------
# A look at a mine
# ---------------------------------------------------------------------------


_GOLD = Surroundings(mines=(MineSquare("gold", _MINE.point, _MINE.place, 20),))


def _mine_known(ledger: ex.ActionLedger) -> bool:
    return bool(ledger.base_watch.mines([_MINE.place]))


def _known_after(
    ledger: ex.ActionLedger, clock: list[float], looks: Sequence[Callable[[], None]]
) -> bool:
    """Whether the mine on the minimap is still known after `looks` at it."""
    for look in [lambda: None] * 4 + list(looks):
        clock[0] += 25.0
        look()
        ledger.base_watch.observe(_HOME, _GOLD, clock[0])
    return _mine_known(ledger)


def _look_in_vain() -> None:
    ex._note_vain_look(_MINE)


@pytest.mark.parametrize(
    ("looks", "known"),
    [
        ([], True),
        ([_look_in_vain, _look_in_vain], False),
        ([ex._note_no_room, ex._note_no_room], False),
        ([ex._note_no_room, ex._note_room, ex._note_no_room], True),
    ],
    ids=["never looked at", "nothing to gather", "no room for a camp", "room in between"],
)
def test_a_mine_that_is_of_no_use_is_forgotten(
    ledger: ex.ActionLedger,
    clock: list[float],
    looks: Sequence[Callable[[], None]],
    known: bool,
) -> None:
    ledger.building_at = _MINE.place
    assert _known_after(ledger, clock, looks) is known


def test_a_building_for_no_mine_says_nothing_about_one(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    ledger.building_at = None
    assert _known_after(ledger, clock, [ex._note_no_room] * 2)


@pytest.mark.parametrize("look_failure", [None, "the villager is no longer selected"])
def test_the_camera_comes_back_from_a_look_that_found_nothing(
    monkeypatch: pytest.MonkeyPatch, look_failure: str | None
) -> None:
    pressed: list[object] = []

    async def press(action: dict[str, object]) -> ex.ActionResult:
        pressed.append(action.get("key"))
        return ex.ActionResult(True, "")

    async def look(_point: tuple[int, int]) -> str | None:
        ex.current_ledger().note_view_key()
        return look_failure

    monkeypatch.setattr(ex, "execute_action", press)
    monkeypatch.setattr(ex, "_look_at", look)
    monkeypatch.setattr(ex, "block_reason", lambda _spec, _state: None)
    monkeypatch.setattr(ex, "_selection_rejection", lambda _unit: None)
    monkeypatch.setattr(ex, "_target_in_view", lambda _kind: None)
    monkeypatch.setattr(ex, "_mine_worked", lambda _kind: _MINE)
    asyncio.run(ex._handle_assign_idle({"resource": "gold"}, "assign"))
    assert pressed == [".", "h"]


def test_a_crowd_goes_to_a_mine_that_is_not_in_view(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    """The panel shows several villagers as pictures, and the text reader makes `emmmm` of
    them. In 16 games each of the 9 orders to a crowd that had to look elsewhere was refused."""
    gold = ClickTarget("g", "gold_mine", (1500.0, 900.0), (1500, 900))
    in_each_view = iter([None, gold])
    ordered: list[ClickTarget] = []

    def shows(name: str) -> None:
        ledger.selected_unit = name
        ledger.selected_at_revision = ledger.input_revision

    async def press(action: dict[str, object]) -> ex.ActionResult:
        shows("emmmm" if "modifiers" in action else "villager")
        return ex.ActionResult(True, "")

    async def click(_x: int, _y: int, _button: str) -> None:
        ledger.note_input()

    async def rescan() -> bool:
        shows("emmmm")
        return True

    async def order(target: ClickTarget, *_: object) -> ex.ActionResult:
        ordered.append(target)
        return ex.ActionResult(True, "")

    monkeypatch.setattr(ex, "execute_action", press)
    monkeypatch.setattr(ex, "_mouse_click", click)
    monkeypatch.setattr(ex, "_rescan_fn", rescan)
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    monkeypatch.setattr(ex, "block_reason", lambda _spec, _state: None)
    monkeypatch.setattr(ex, "_target_in_view", lambda _kind: next(in_each_view))
    monkeypatch.setattr(ex, "_mine_worked", lambda _kind: _MINE)
    monkeypatch.setattr(ex, "_order_to_gather", order)
    asyncio.run(ex._handle_assign_idle({"resource": "gold", "villagers": "all"}, "assign"))
    assert ordered == [gold]


# ---------------------------------------------------------------------------
# The actions themselves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "model"),
    [
        ({"type": "trade", "trade": "sell_wood", "lots": 3}, TradeAction),
        ({"type": "defend_base"}, DefendBaseAction),
        ({"type": "gather_army"}, GatherArmyAction),
        ({"type": "scout"}, ScoutAction),
        (
            {"type": "build", "menu": "q", "building_key": "e", "mine_kind": "gold"},
            BuildAction,
        ),
    ],
    ids=["trade", "defend", "gather", "scout", "camp at a mine"],
)
def test_the_new_orders_are_valid_actions(action: dict[str, object], model: type) -> None:
    assert isinstance(validate_action(action), model)


@pytest.mark.parametrize("lots", [0, 6])
def test_a_trade_is_limited_to_one_order(lots: int) -> None:
    assert validate_action({"type": "trade", "trade": "sell_wood", "lots": lots}) is None


def test_a_dangerous_mine_gets_no_camp(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    dangerous = replace(_MINE, safe=False)
    monkeypatch.setattr(type(ledger.base_watch), "mines", lambda _self, _camps: (dangerous,))
    assert ex._mine_to_open("gold") is None
