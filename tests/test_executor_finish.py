"""A paid building nobody has seen finished: the look at it, and what follows."""

from __future__ import annotations

import asyncio

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.models import FinishBuildingAction, validate_action
from gameplay_agent.placement_rules import placement_rule
from gameplay_agent.worksites import Worksite

# A Town Center 400 px wide, so a tile is 100 px wide.
_TOWN_CENTER = {
    "id": "tc",
    "class": "town_center",
    "center": (1500, 900),
    "bbox": (1300, 800, 1700, 1000),
    "confidence": 0.9,
}
_VILLAGER = {
    "id": "villager_1",
    "class": "villager",
    "center": (1000, 900),
    "bbox": (985, 875, 1015, 925),
    "confidence": 0.9,
}
_BARRACKS_KEY = "q"
_MILL_KEY = "w"
_PLACE = (2300, 1000)


@pytest.fixture(autouse=True)
def _view(monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger) -> None:
    monkeypatch.setattr(ex, "_window_size", lambda: (3024, 1898))
    ledger.spatial_valid = True
    ex.set_detected_entities([_TOWN_CENTER, _VILLAGER])


def _buy(menu: str, key: str, price: int = 175) -> None:
    """Place a building at `_PLACE` and see its wood paid."""
    ex.observe_hud(50, 100, {"wood": 1000}, input_revision=0)
    assert ex._note_pending_placement(key, menu=menu, point=_PLACE) is not None
    ex.observe_hud(50, 100, {"wood": 1000 - price}, input_revision=1)


class _Base:
    """Answers each input as the game would, and keeps the orders it got."""

    def __init__(self, ledger: ex.ActionLedger, life: float | None, building: str) -> None:
        self.ledger = ledger
        self.life = life
        self.building = building
        self.orders: list[tuple[str, object]] = []

    async def execute(self, action: dict[str, object]) -> ex.ActionResult:
        where = action.get("target_id") or action.get("key") or (action.get("x"), action.get("y"))
        self.orders.append((str(action["type"]), where))
        self.ledger.input_revision += 1
        if action["type"] == "click":
            self._select("villager" if where == "villager_1" else self.building)
        if where == "h":
            self.ledger.note_view_key()
        return ex.ActionResult(True, "ok")

    async def see(self) -> bool:
        return True

    async def click_minimap(self, x: int, y: int, _button: str) -> None:
        self.orders.append(("minimap", (x, y)))

    async def look(self) -> bool:
        """The view after a click on the minimap; it keeps the selection."""
        self.ledger.selected_at_revision = self.ledger.input_revision
        return True

    def _select(self, name: str) -> None:
        self.ledger.selected_unit = name
        self.ledger.selected_at_revision = self.ledger.input_revision
        self.ledger.note_selected_life(self.life, ex._now())


def _finish(
    monkeypatch: pytest.MonkeyPatch,
    ledger: ex.ActionLedger,
    *,
    life: float,
    shown: str = "barracks",
) -> tuple[ex.ActionResult, _Base]:
    base = _Base(ledger, life, shown)
    monkeypatch.setattr(ex, "execute_action", base.execute)
    monkeypatch.setattr(ex, "_spatial_refresh", base.see)
    monkeypatch.setattr(ex, "_selection_refresh", base.see)
    monkeypatch.setattr(ex, "_mouse_click", base.click_minimap)
    monkeypatch.setattr(ex, "_translate", lambda x, y: (x, y))
    monkeypatch.setattr(ex, "_rest_cursor_on_panel", lambda: None)
    monkeypatch.setattr(ex, "_rescan_fn", base.look)
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    return asyncio.run(ex._handle_finish_building({}, "finish")), base


def _wait_for_the_building(clock: list[float]) -> None:
    clock[0] += ex._construction_seconds("barracks") + ex._LOOK_DELAY_SECONDS


def test_the_look_waits_until_the_building_should_stand(clock: list[float]) -> None:
    _buy(ex.MILITARY_MENU, _BARRACKS_KEY)
    before = ex.ledger_policy_state().unfinished
    _wait_for_the_building(clock)
    assert (before, ex.ledger_policy_state().unfinished) == ("", "barracks")


def test_a_villager_completes_an_unfinished_building(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, clock: list[float]
) -> None:
    _buy(ex.MILITARY_MENU, _BARRACKS_KEY)
    _wait_for_the_building(clock)
    _, base = _finish(monkeypatch, ledger, life=0.3)
    assert base.orders == [
        ("press", "h"),
        ("click", _PLACE),
        ("click", "villager_1"),
        ("right_click", _PLACE),
    ]


def test_an_unfinished_building_is_not_bought_again_while_it_is_completed(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, clock: list[float]
) -> None:
    _buy(ex.MILITARY_MENU, _BARRACKS_KEY)
    clock[0] += ex._BUILDING_COMPLETION_SECONDS - 5
    _finish(monkeypatch, ledger, life=0.3)
    clock[0] += 60
    ex.observe_hud(50, 100, {"wood": 900}, input_revision=9)
    assert "barracks" in ledger.building_purchases


@pytest.mark.parametrize("building", ["castle", "barracks", "mining_camp"])
def test_a_paid_building_is_kept_for_a_few_looks_after_it_should_stand(building: str) -> None:
    first_look = ex._construction_seconds(building) + ex._LOOK_DELAY_SECONDS
    assert ex._completion_seconds(building) >= first_look + 2 * ex._NEXT_LOOK_SECONDS


def test_a_building_that_stands_counts_after_the_look(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, clock: list[float]
) -> None:
    _buy(ex.MILITARY_MENU, _BARRACKS_KEY)
    _wait_for_the_building(clock)
    _finish(monkeypatch, ledger, life=1.0)
    state = ex.ledger_policy_state()
    assert (state.count_of("barracks"), state.unfinished) == (1, "")


def test_a_building_found_after_its_purchase_was_given_up_counts_too(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, clock: list[float]
) -> None:
    ex.record_confirmed_buildings(["barracks"])
    _buy(ex.MILITARY_MENU, _BARRACKS_KEY)
    clock[0] += ex._BUILDING_COMPLETION_SECONDS + 5
    ex.observe_hud(50, 100, {"wood": 900}, input_revision=2)
    _finish(monkeypatch, ledger, life=1.0)
    assert ex.ledger_policy_state().count_of("barracks") == 2


def test_another_building_at_the_place_proves_nothing(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, clock: list[float]
) -> None:
    _buy(ex.MILITARY_MENU, _BARRACKS_KEY)
    _wait_for_the_building(clock)
    result, base = _finish(monkeypatch, ledger, life=1.0, shown="house")
    assert (result.success, base.orders[-1]) == (False, ("click", _PLACE))


@pytest.mark.parametrize(
    ("town_centers", "looks"), [(1, 1), (3, 3)], ids=["one Town Center", "three"]
)
def test_a_building_out_of_place_is_looked_for_at_each_town_center(
    monkeypatch: pytest.MonkeyPatch,
    ledger: ex.ActionLedger,
    clock: list[float],
    town_centers: int,
    looks: int,
) -> None:
    ledger.building_counts["town_center"] = town_centers
    _buy(ex.MILITARY_MENU, _BARRACKS_KEY)
    _wait_for_the_building(clock)
    _, base = _finish(monkeypatch, ledger, life=1.0, shown="town_center")
    assert base.orders.count(("press", "h")) == looks


def test_a_foundation_nobody_worked_on_gets_a_villager(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, clock: list[float]
) -> None:
    _buy(ex.MILITARY_MENU, _BARRACKS_KEY)
    _wait_for_the_building(clock)
    result, base = _finish(monkeypatch, ledger, life=0.0)
    assert (result.success, base.orders[-1]) == (True, ("right_click", _PLACE))


# ---------------------------------------------------------------------------
# A site out of sight, a large building, and a payment nobody saw
# ---------------------------------------------------------------------------

_CASTLE_KEY = "c"
_ON_THE_MINIMAP = (2840, 1732)


def _buy_castle(ledger: ex.ActionLedger, *, villagers: int = 60) -> None:
    """Place a castle in a view the minimap gave, and see its stone paid."""
    ledger.view_point = _ON_THE_MINIMAP
    ex.observe_hud(50, 100, {"stone": 1000}, input_revision=0, villagers=villagers)
    assert ex._note_pending_placement(_CASTLE_KEY, menu=ex.MILITARY_MENU, point=_PLACE)
    ex.observe_hud(50, 100, {"stone": 350}, input_revision=1, villagers=villagers)


def test_the_minimap_brings_back_the_view_a_building_was_placed_in(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    """On 2026-12-30 a castle was given up: no view around the Town Center showed it."""
    _buy_castle(ledger)
    _, base = _finish(monkeypatch, ledger, life=0.5, shown="castle")
    assert base.orders[:2] == [("minimap", _ON_THE_MINIMAP), ("click", _PLACE)]


@pytest.mark.parametrize(("villagers", "helpers"), [(60, 4), (12, 1)], ids=["60", "12"])
def test_a_large_building_gets_more_builders_at_once(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, villagers: int, helpers: int
) -> None:
    _buy_castle(ledger, villagers=villagers)
    _, base = _finish(monkeypatch, ledger, life=0.0, shown="castle")
    assert base.orders.count(("right_click", _PLACE)) == helpers


def test_the_builders_that_are_there_go_when_the_crew_is_not_complete(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _buy_castle(ledger)
    monkeypatch.setattr(ex, "_select_villager", _found_twice(ledger))
    result, base = _finish(monkeypatch, ledger, life=0.0, shown="castle")
    assert (result.success, base.orders.count(("right_click", _PLACE))) == (True, 2)


def _found_twice(ledger: ex.ActionLedger) -> object:
    answers = iter(("villager", "villager"))

    async def select(_intent: str, _needed_at: tuple[int, int] | None = None) -> str | None:
        ledger.selected_unit = next(answers, None)
        return None if ledger.selected_unit else "no villager with verified bounds in view"

    return select


def test_a_castle_that_no_click_selects_gets_its_builders(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    """On 2026-12-31 the first castle was given up after 3 clicks that selected something else."""
    _buy_castle(ledger)
    _, base = _finish(monkeypatch, ledger, life=1.0, shown="town_center")
    assert base.orders.count(("right_click", _PLACE)) == 4


def test_nobody_goes_to_a_castle_that_was_seen_before_and_is_gone(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    """On 2026-12-31 two crews went to a tower that the enemy had destroyed."""
    _buy_castle(ledger)
    site = ledger.worksites.next_due(ex._now())
    assert site is not None
    ledger.worksites.note_crew(site, life=0.4, now=ex._now(), next_look=ex._now())
    result, base = _finish(monkeypatch, ledger, life=1.0, shown="town_center")
    assert (result.success, base.orders[-1]) == (False, ("click", _PLACE))


def test_somebody_looks_again_once_those_builders_are_there(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, clock: list[float]
) -> None:
    _buy_castle(ledger)
    _finish(monkeypatch, ledger, life=1.0, shown="town_center")
    before = ex.ledger_policy_state().unfinished
    clock[0] += ex._NEXT_LOOK_SECONDS
    assert (before, ex.ledger_policy_state().unfinished) == ("", "castle")


def test_nobody_goes_to_a_castle_that_nobody_saw_paid(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    ledger.worksites.add_last_look(Worksite(7, "castle", (800, 100), look_at=0.0))
    result, base = _finish(monkeypatch, ledger, life=1.0, shown="town_center")
    assert (result.success, base.orders[-1]) == (False, ("click", _PLACE))


def test_an_unseen_castle_without_a_free_villager_tells_both_reasons(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _buy_castle(ledger)
    ex.set_detected_entities([_TOWN_CENTER])
    result, _ = _finish(monkeypatch, ledger, life=1.0, shown="town_center")
    assert "castle selection unverified" in result.detail and "no villager" in result.detail


def _sees_a_castle(clock: list[float]) -> int:
    """How many castles count, once one is in view after the time it takes to build."""
    clock[0] += ex._construction_seconds("castle")
    ex.record_observed_buildings([("castle_1", "castle")])
    return ex.ledger_policy_state().count_of("castle")


def test_a_castle_in_view_does_not_count_before_the_look_at_its_place(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    """On 2026-12-31 another building was taken for the castle that nobody had built."""
    _buy_castle(ledger)
    assert _sees_a_castle(clock) == 0


def test_a_castle_in_view_counts_once_nobody_looks_at_its_place_any_more(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    _buy_castle(ledger)
    site = ledger.worksites.next_due(clock[0])
    assert site is not None
    ledger.worksites.finish(site.operation_id)
    assert _sees_a_castle(clock) == 1


def test_a_small_building_gets_no_help(ledger: ex.ActionLedger) -> None:
    ledger.villagers = 60
    _buy(ex.MILITARY_MENU, _BARRACKS_KEY)
    assert ex.ledger_policy_state().unfinished == ""


def test_a_villager_comes_from_the_base_to_a_site_without_one(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    ex.set_detected_entities([_VILLAGER])  # Far from the Town Center.
    _buy_castle(ledger, villagers=12)
    monkeypatch.setattr(ex, "_select_villager", _found_only_at_base(ledger))
    _, base = _finish(monkeypatch, ledger, life=0.0, shown="castle")
    assert base.orders[2:] == [
        ("press", "h"),
        ("minimap", _ON_THE_MINIMAP),
        ("right_click", _PLACE),
    ]


def _found_only_at_base(ledger: ex.ActionLedger) -> object:
    async def select(_intent: str, _needed_at: tuple[int, int] | None = None) -> str | None:
        if ledger.view_point is not None:
            return "no villager with verified bounds in view"
        ledger.selected_unit = "villager"
        return None

    return select


def test_a_building_nobody_saw_paid_is_looked_at_before_another_is_bought(
    clock: list[float],
) -> None:
    """On 2026-12-30 a second monastery was bought 15 s after the first was given up."""
    ex.observe_hud(50, 100, {}, input_revision=0, known_resources=frozenset({"wood"}))
    ex.observe_hud(50, 100, {"wood": 1000}, input_revision=0)
    assert ex._note_pending_placement(_BARRACKS_KEY, menu=ex.MILITARY_MENU, point=_PLACE)
    clock[0] += ex._PLACEMENT_SETTLE_SECONDS + ex._PLACEMENT_ABANDON_SECONDS + 1
    ex.observe_hud(50, 100, {}, input_revision=2)
    assert ex.ledger_policy_state().unfinished == "barracks"


def test_a_foundation_nobody_saw_paid_is_not_bought_again(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    ledger.worksites.add_last_look(Worksite(7, "barracks", (800, 100), look_at=0.0))
    _finish(monkeypatch, ledger, life=0.2)
    assert "barracks" in ex.ledger_policy_state().pending_buildings


def test_a_resumed_foundation_keeps_its_builder(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, clock: list[float]
) -> None:
    _buy(ex.MILITARY_MENU, _BARRACKS_KEY)
    _wait_for_the_building(clock)
    before = ex._builders_ground()
    _finish(monkeypatch, ledger, life=0.0)
    assert (len(before), len(ex._builders_ground())) == (0, 1)


def test_the_order_passes_the_check_of_actions() -> None:
    assert isinstance(validate_action({"type": "finish_building"}), FinishBuildingAction)


# ---------------------------------------------------------------------------
# Mills, counts and free farms
# ---------------------------------------------------------------------------


def test_the_next_mill_keeps_away_from_an_earlier_one_out_of_sight(
    ledger: ex.ActionLedger,
) -> None:
    _buy(ex.ECON_MENU, _MILL_KEY, price=100)
    ledger.buildings_confirmed.add("mill")
    rule = ex._rule_in_view("mill")
    seen = placement_rule("mill", [_TOWN_CENTER], 100.0)
    beside_it = (_PLACE[0] + 100, _PLACE[1])
    assert rule is not None and seen is not None
    assert (seen.allows(beside_it), rule.allows(beside_it)) == (True, False)


@pytest.mark.parametrize(
    ("building", "resting"), [("mill", False), ("house", True)], ids=["a mill", "a house"]
)
def test_farms_that_found_no_ground_are_tried_again_at_a_new_mill(
    ledger: ex.ActionLedger, building: str, resting: bool
) -> None:
    for _ in range(3):
        ledger.hold_after_failure("build_farm")
    ledger.count_building(building)
    assert ("build_farm" in ex.ledger_policy_state().resting_actions) is resting


def test_the_view_does_not_change_how_many_of_a_building_count(ledger: ex.ActionLedger) -> None:
    """On 2026-12-29 the detector took other buildings for markets, and 1 counted as 4."""
    ledger.buildings_confirmed.add("market")
    for _ in range(3):
        ex.record_observed_buildings(
            [("tc", "town_center"), *((f"market_{number}", "market") for number in range(4))]
        )
    assert ex.ledger_policy_state().count_of("market") == 1


def test_an_idle_villager_can_be_sent_to_a_free_farm(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    farm = {
        "id": "farm_1",
        "class": "farm",
        "center": (1900, 1000),
        "bbox": (1760, 930, 2040, 1070),
        "confidence": 0.8,
    }
    farmer = {**_VILLAGER, "id": "farmer", "center": (1900, 980), "bbox": (1885, 955, 1915, 1005)}
    for view in (
        *[[_TOWN_CENTER, _VILLAGER, farmer, farm]] * 5,
        *[[_TOWN_CENTER, _VILLAGER, farm]] * 8,
    ):
        clock[0] += 6.0
        ex.set_detected_entities(view)
    target = ex._target_in_view("food")
    assert target is not None and target.entity_id == "farm_1"
