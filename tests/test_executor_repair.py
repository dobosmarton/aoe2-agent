"""The executor's orders to repair a building, and to aim a siege unit at one."""

from __future__ import annotations

import asyncio

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.models import AimSiegeAction, RepairAction, validate_action
from gameplay_agent.players import AttackOrder, PlayerGroup

_HOME = PlayerGroup("blue", (2800, 1700), 900, (0.8, 0.4))
_FOE = PlayerGroup("cyan", (2600, 1700), 200, (0.3, 0.4))


def _entity(name: str, center: tuple[int, int]) -> dict[str, object]:
    x, y = center
    return {
        "id": f"{name}_1",
        "class": name,
        "center": center,
        "bbox": (x - 40, y - 40, x + 40, y + 40),
        "confidence": 0.9,
    }


class _Town:
    """Answers each input as the game would, and keeps the orders it got."""

    def __init__(self, ledger: ex.ActionLedger, *seen: dict[str, object], life: float) -> None:
        self.ledger = ledger
        self.seen = seen
        self.life = life
        self.orders: list[tuple[str, str]] = []

    async def execute(self, action: dict[str, object]) -> ex.ActionResult:
        kind, what = str(action["type"]), str(action.get("target_id") or action.get("key"))
        self.orders.append((kind, what))
        self.ledger.input_revision += 1
        if what == "v":
            self._select("castle")
        elif kind == "click":
            self._select(str(action["expected_class"]))
        return ex.ActionResult(True, "ok")

    async def see(self) -> bool:
        ex.set_detected_entities(self.seen)
        return True

    async def read(self) -> bool:
        return True

    async def move_view(self, _point: tuple[int, int]) -> None:
        self.orders.append(("look", "enemy"))
        await self.see()

    def _select(self, name: str) -> None:
        self.ledger.selected_unit = name
        self.ledger.selected_at_revision = self.ledger.input_revision
        self.ledger.note_selected_life(self.life, ex._now())


def _play(monkeypatch: pytest.MonkeyPatch, town: _Town) -> None:
    monkeypatch.setattr(ex, "_window_size", lambda: (3024, 1898))
    monkeypatch.setattr(ex, "execute_action", town.execute)
    monkeypatch.setattr(ex, "_spatial_refresh", town.see)
    monkeypatch.setattr(ex, "_selection_refresh", town.read)
    monkeypatch.setattr(ex, "_move_view", town.move_view)
    seen = ("villager_1", (900, 900)) if town.seen else None
    monkeypatch.setattr(ex, "_verified_villager_target", lambda **_: seen)


def _repair(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, life: float, *seen: dict[str, object]
) -> tuple[ex.ActionResult, _Town]:
    ex.record_confirmed_buildings(["castle"])
    ledger.upkeep.note_danger(ex._now())
    town = _Town(ledger, *seen, life=life)
    _play(monkeypatch, town)
    ledger.upkeep.note_life("town_center", 1.0, ex._now() + 60)
    return asyncio.run(ex._handle_repair({}, "repair")), town


_CASTLE = _entity("castle", (1500, 900))
_VILLAGER = _entity("villager", (900, 900))


def test_a_villager_is_sent_to_a_damaged_building(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    result, town = _repair(monkeypatch, ledger, 0.4, _CASTLE, _VILLAGER)
    assert result.success
    assert town.orders[:3] == [
        ("press", "v"),
        ("click", "villager_1"),
        ("right_click", "castle_1"),
    ]


def test_an_undamaged_building_gets_only_a_look(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    result, town = _repair(monkeypatch, ledger, 1.0, _CASTLE, _VILLAGER)
    assert (result.success, town.orders) == (True, [("press", "v"), ("press", "h")])


def test_without_a_villager_near_the_repair_fails(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    result, _ = _repair(monkeypatch, ledger, 0.4)
    assert not result.success


def test_the_repair_key_is_tried_when_a_right_click_changed_nothing(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    ledger.upkeep.note_life("castle", 0.4, ex._now())
    ledger.upkeep.note_try("castle", ex._now() - 60)
    _, town = _repair(monkeypatch, ledger, 0.4, _CASTLE, _VILLAGER)
    assert town.orders[2:4] == [("press", "e"), ("click", "castle_1")]


def _aim(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, *seen: dict[str, object]
) -> tuple[ex.ActionResult, _Town]:
    ledger.observe_minimap((_HOME, _FOE), ex._now())
    ledger.last_attack = AttackOrder("cyan", ex._now() - 120, 200)
    town = _Town(ledger, *seen, life=1.0)
    _play(monkeypatch, town)
    return asyncio.run(ex._handle_aim_siege({}, "aim")), town


def test_a_siege_unit_at_the_enemy_attacks_a_building(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _, town = _aim(
        monkeypatch, ledger, _entity("trebuchet", (1200, 900)), _entity("barracks", (1700, 900))
    )
    assert town.orders == [
        ("look", "enemy"),
        ("click", "trebuchet_1"),
        ("right_click", "barracks_1"),
        ("press", "h"),
    ]


def test_an_order_that_worked_proves_the_unit(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _aim(monkeypatch, ledger, _entity("trebuchet", (1200, 900)), _entity("barracks", (1700, 900)))
    assert ledger.siege.worked


def test_without_a_siege_unit_in_view_nothing_is_proven(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    result, _ = _aim(monkeypatch, ledger, _entity("barracks", (1700, 900)))
    assert (result.success, ledger.siege.worked) == (False, False)


@pytest.mark.parametrize(
    ("after", "due"), [(30, False), (120, True), (600, False)], ids=["marching", "there", "gone"]
)
def test_the_order_is_due_once_the_army_can_be_there(
    ledger: ex.ActionLedger, after: int, due: bool
) -> None:
    attack = AttackOrder("cyan", 0.0, 200)
    assert ledger.siege.order_due({"trebuchet": 1}, attack, float(after)) is due


@pytest.mark.parametrize(
    ("action", "model"), [("repair", RepairAction), ("aim_siege", AimSiegeAction)]
)
def test_the_orders_are_valid_actions(action: str, model: type) -> None:
    assert isinstance(validate_action({"type": action}), model)
