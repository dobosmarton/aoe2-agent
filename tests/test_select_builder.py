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
    from collections.abc import Mapping, Sequence

    from gameplay_agent.entity_utils import ResourceKind
    from gameplay_agent.policy.shut_in import Work

_TOO_OLD = ex.MAX_SPATIAL_AGE_SECONDS + 1.0
_TREE = {"id": "tree", "class": "tree", "center": (900, 900), "bbox": (880, 880, 920, 920)}


def _town_center(center: tuple[int, int]) -> dict[str, object]:
    x, y = center
    return {
        "id": "tc",
        "class": "town_center",
        "center": center,
        "bbox": (x - 200, y - 100, x + 200, y + 100),
        "confidence": 0.9,
    }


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
        roles: Mapping[str, str] | None = None,
        idle_names: Sequence[str] = (),
        gap: tuple[int, int] | None = None,
    ) -> None:
        self.ledger = ledger
        self.under_click = under_click
        self.idle = idle
        self.old_views = old_views
        self.refused_clicks = refused_clicks
        self.in_view = not only_at_base
        # What the panel calls each villager a click selects, and each one the key does.
        self.roles = roles or {}
        self.idle_names = list(idle_names)
        # Where the Town Center lies in the view of an idle villager.
        self.gap = gap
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
            self._select(self.under_click[target], self.roles.get(target))
        if target == "." and self.idle:
            self._select("villager", self.idle_names.pop(0) if self.idle_names else None)
            self._show_town_center()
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

    def _show_town_center(self) -> None:
        if self.gap is not None:
            ex.set_detected_entities([_town_center(self.gap)])

    def _select(self, name: str, role: str | None = None) -> None:
        self.ledger.selected_unit = name
        self.ledger.selected_name = role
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


# ---------------------------------------------------------------------------
# Who can't be spared, and who can't get away
# ---------------------------------------------------------------------------


def test_a_villager_on_the_way_to_another_building_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    """On 2026-12-30 the builder of a house was taken for a barracks after 3 s."""
    field = _Field(ledger, {"v1": "villager", "v2": "villager"}, roles={"v1": "builder"})
    failure = _select_villager(monkeypatch, field)
    assert (failure, field.orders) == (None, ["v1", "v2"])


def test_the_nearest_villager_to_the_site_is_taken(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    field = _Field(ledger, {"v1": "villager", "v2": "villager", "v3": "villager"})
    _play(monkeypatch, field)
    asyncio.run(ex._select_villager("mill", (1200, 900)))
    assert field.orders == ["v3"]


@pytest.mark.parametrize(("short", "taken"), [("food", "v2"), ("wood", "v1")])
def test_who_gathers_what_is_short_is_not_taken_to_build(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, short: ResourceKind, taken: str
) -> None:
    """On 2026-12-31 farmers built each new farm, and there were never more of them."""
    field = _Field(ledger, {"v1": "villager", "v2": "villager"})
    _play(monkeypatch, field)
    monkeypatch.setattr(ex, "infer_jobs", lambda _: {"v1": "food", "v2": "wood"})
    ledger.short_resources = frozenset({short})

    asyncio.run(ex._select_villager("farm", (600, 900)))
    assert field.orders == [taken]


_TOWN_CENTER_FROM_THE_GAP = (1400, 700)
_SECONDS_TO_LEAVE = 4.0
# What the panel calls the villager, the work that tells of, and the order it gets then.
_VAIN_ORDERS: tuple[tuple[str, ResourceKind | None, Work], ...] = (
    ("villager", None, "wood"),
    ("lumberjack", "wood", "building"),
    ("builder", None, "wood"),
)


def _shut_one_in(monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger) -> None:
    """An idle villager takes 3 orders, has time to leave after each, and stays where it is."""
    for name, job, order in _VAIN_ORDERS:
        ledger.selected_job = job
        field = _Field(ledger, {}, idle=True, idle_names=[name], gap=_TOWN_CENTER_FROM_THE_GAP)
        _select_builder(monkeypatch, field)
        ledger.shut_in.note_order(order, ex._now() - _SECONDS_TO_LEAVE)
    ledger.selected_job = None


def test_an_idle_villager_that_is_shut_in_is_passed(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    ledger.idle_present, ledger.idle_count = True, 2
    _shut_one_in(monkeypatch, ledger)
    field = _Field(ledger, {"v1": "villager"}, idle=True, gap=_TOWN_CENTER_FROM_THE_GAP)
    _select_builder(monkeypatch, field)
    assert field.orders == [".", ".", "v1"]


def test_a_villager_that_is_shut_in_waits_for_no_work(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    ledger.idle_present, ledger.idle_count = True, 1
    before = ex.ledger_policy_state().idle_present
    _shut_one_in(monkeypatch, ledger)
    state = ex.ledger_policy_state()
    assert (before, state.idle_present, state.idle_count) == (True, False, 0)


def test_the_key_is_not_pressed_for_a_villager_that_is_shut_in(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    ledger.idle_present, ledger.idle_count = True, 1
    _shut_one_in(monkeypatch, ledger)
    field = _Field(ledger, {"v1": "villager"}, idle=True)
    _select_builder(monkeypatch, field)
    assert field.orders == ["v1"]
