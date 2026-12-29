"""Who builds: an idle villager, or one in view that a click selects.

On 2026-12-29 33 building orders failed because one click selected something else, or
because the view was too old to click, and the buildings came minutes later.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex

if TYPE_CHECKING:
    from collections.abc import Mapping

_TOO_OLD = ex.MAX_SPATIAL_AGE_SECONDS + 1.0
_TREE = {"id": "tree", "class": "tree", "center": (900, 900), "bbox": (880, 880, 920, 920)}


class _Field:
    """Villagers in view, what a click on each selects, and whether one stands idle."""

    def __init__(
        self,
        ledger: ex.ActionLedger,
        under_click: Mapping[str, str],
        *,
        idle: bool = False,
        old_views: int = 0,
        refused_clicks: int = 0,
        only_at_base: bool = False,
    ) -> None:
        self.ledger = ledger
        self.under_click = under_click
        self.idle = idle
        self.old_views = old_views
        self.refused_clicks = refused_clicks
        self.in_view = not only_at_base
        self.orders: list[str] = []
        self.views = 0
        self._select("town_center")

    async def execute(self, action: dict[str, object]) -> ex.ActionResult:
        target = str(action.get("target_id") or action.get("key"))
        if action["type"] == "click" and self.refused_clicks:
            self.refused_clicks -= 1
            return ex.ActionResult(False, "spatial observation is too old")
        self.orders.append(target)
        self.ledger.input_revision += 1
        if target == "h":
            self.in_view = True
        if target in self.under_click:
            self._select(self.under_click[target])
        if target == "." and self.idle:
            self._select("villager")
        return ex.ActionResult(True, "ok")

    async def see(self) -> bool:
        """A new view, which is too old for a click while `old_views` are left."""
        self.views += 1
        age = _TOO_OLD if self.views <= self.old_views else 0.0
        names = self.under_click if self.in_view else ()
        villagers = [self._villager(name, 300 * place, age) for place, name in enumerate(names, 2)]
        ex.set_detected_entities([_TREE, *villagers])
        return True

    async def read(self) -> bool:
        self.ledger.selected_at_revision = self.ledger.input_revision
        return True

    def _villager(self, name: str, x: int, age: float) -> dict[str, object]:
        return {
            "id": name,
            "class": "villager",
            "center": (x, 900),
            "bbox": (x - 15, 875, x + 15, 925),
            "confidence": 0.9,
            "capture_id": self.views,
            "captured_at": time.monotonic() - age,
        }

    def _select(self, name: str) -> None:
        self.ledger.selected_unit = name
        self.ledger.selected_at_revision = self.ledger.input_revision


def _play(monkeypatch: pytest.MonkeyPatch, field: _Field) -> None:
    monkeypatch.setattr(ex, "_window_size", lambda: (3024, 1898))
    monkeypatch.setattr(ex, "execute_action", field.execute)
    monkeypatch.setattr(ex, "_spatial_refresh", field.see)
    monkeypatch.setattr(ex, "_selection_refresh", field.read)


def _select_builder(monkeypatch: pytest.MonkeyPatch, field: _Field) -> str | None:
    _play(monkeypatch, field)
    return asyncio.run(ex._select_builder("mill"))


def _select_villager(monkeypatch: pytest.MonkeyPatch, field: _Field) -> str | None:
    _play(monkeypatch, field)
    return asyncio.run(ex._select_villager("mill"))


@pytest.fixture
def nobody_idle(ledger: ex.ActionLedger) -> None:
    ledger.idle_present = False


# ---------------------------------------------------------------------------
# Where the builder comes from
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("idle", "orders", "selected_by"),
    [(True, ["."], "idle_press"), (False, [".", "v1"], "click")],
    ids=["an idle one", "one in view where the key finds nobody"],
)
def test_a_villager_is_selected_to_build(
    monkeypatch: pytest.MonkeyPatch,
    ledger: ex.ActionLedger,
    idle: bool,
    orders: list[str],
    selected_by: ex.SelectionMode,
) -> None:
    field = _Field(ledger, {"v1": "villager"}, idle=idle)
    failure = _select_builder(monkeypatch, field)
    assert (failure, field.orders, ledger.selected_by) == (None, orders, selected_by)


@pytest.mark.usefixtures("nobody_idle")
def test_the_key_is_not_pressed_while_nobody_is_idle(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    field = _Field(ledger, {"v1": "villager"})
    _select_builder(monkeypatch, field)
    assert field.orders == ["v1"]


@pytest.mark.usefixtures("nobody_idle")
def test_one_near_the_town_center_builds_where_none_is_in_view(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    field = _Field(ledger, {"v1": "villager"}, only_at_base=True)
    failure = _select_builder(monkeypatch, field)
    assert (failure, field.orders) == (None, ["h", "v1"])


# ---------------------------------------------------------------------------
# More than one try
# ---------------------------------------------------------------------------


def test_another_villager_is_tried_after_a_click_that_missed(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    field = _Field(ledger, {"v1": "town_center", "v2": "villager"})
    failure = _select_villager(monkeypatch, field)
    assert (failure, field.orders) == (None, ["v1", "v2"])


def test_a_villager_that_was_missed_is_not_clicked_again(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    field = _Field(ledger, {"v1": "town_center"})
    _select_villager(monkeypatch, field)
    assert field.orders == ["v1"]


def test_a_villager_is_tried_again_after_a_click_that_was_refused(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    field = _Field(ledger, {"v1": "villager"}, refused_clicks=1)
    failure = _select_villager(monkeypatch, field)
    assert (failure, field.orders) == (None, ["v1"])


def test_another_view_is_taken_where_one_is_too_old_to_click(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    field = _Field(ledger, {"v1": "villager"}, old_views=1)
    failure = _select_villager(monkeypatch, field)
    assert (failure, field.orders) == (None, ["v1"])


def test_nobody_is_clicked_in_views_that_are_all_too_old(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    field = _Field(ledger, {"v1": "villager"}, old_views=ex._VILLAGER_TRIES)
    failure = _select_villager(monkeypatch, field)
    assert (failure, field.orders) == ("every view of the villagers was too old to click", [])


def test_the_order_fails_after_a_few_clicks_that_missed(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    crowd = {f"v{number}": "farm" for number in range(2 * ex._VILLAGER_TRIES)}
    field = _Field(ledger, crowd)
    failure = _select_villager(monkeypatch, field)
    clicks = len(field.orders)
    assert (failure, clicks) == ("villager not selected, but 'farm'", ex._VILLAGER_TRIES)
