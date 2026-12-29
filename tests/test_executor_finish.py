"""A paid building nobody has seen finished: the look at it, and what follows."""

from __future__ import annotations

import asyncio

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.models import FinishBuildingAction, validate_action
from gameplay_agent.placement_rules import placement_rule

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

    def __init__(self, ledger: ex.ActionLedger, life: float, building: str) -> None:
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
        return ex.ActionResult(True, "ok")

    async def see(self) -> bool:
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
    for _ in range(5):
        clock[0] += 6.0
        ex.set_detected_entities([_TOWN_CENTER, _VILLAGER, farm])
    target = ex._target_in_view("food")
    assert target is not None and target.entity_id == "farm_1"
