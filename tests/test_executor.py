"""Unit tests for gameplay_agent/executor.py.

Tests are organized in four layers:
  1. Pure helpers — coordinate resolution, target lookup, intent re-resolution.
  2. Module state — detected_entities cache + rescan callback registration.
  3. Per-action handlers — pyautogui patched out, asserts on the right calls.
  4. Dispatcher — execute_action's normalization (Action vs dict), unknown
     types, exception handling.

pyautogui is monkeypatched per-test to record calls without invoking real
mouse/keyboard. The window-rect / focus / action-delay side effects are
also stubbed so tests don't sleep or depend on a focused game window.
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import TYPE_CHECKING

import gameplay_agent
import numpy as np
import pytest
from gameplay_agent import executor as ex
from gameplay_agent import resource_ocr
from gameplay_agent.policy.catalog import RESEARCH

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from gameplay_agent.executor import ActionResult

_PROMPTS = Path(gameplay_agent.__file__).parent / "prompts"

# ---------------------------------------------------------------------------
# Test infra
# ---------------------------------------------------------------------------


def _run(coro: Awaitable[object]) -> object:
    """Drive a coroutine to completion in a fresh event loop."""
    return asyncio.run(coro)


def _publishing_refresh(
    callback: Callable[[], Awaitable[bool]],
) -> Callable[[], Awaitable[bool]]:
    """A successful fake rescan publishes boxes for the new camera revision."""

    async def refresh() -> bool:
        if not await callback():
            return False
        revision = ex.current_ledger().camera_revision
        ex.set_detected_entities(
            [{**entity, "camera_revision": revision} for entity in ex._detected_entities]
        )
        return True

    return refresh


class _FakePyautogui:
    """Records every call so tests can assert what would have happened."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.FAILSAFE = False  # the real module attribute the executor reads
        self.PAUSE = 0.0

    def _record(self, name: str) -> Callable[..., None]:
        def fn(*args: object, **kwargs: object) -> None:
            self.calls.append((name, args, kwargs))
            if name == "press" and args:
                ledger = ex.current_ledger()
                if args[0] == "h":
                    ledger.selected_unit = "town_center"
                    ledger.selected_at_revision = ledger.input_revision
                elif args[0] == ".":
                    ledger.selected_unit = "villager"
                    ledger.selected_at_revision = ledger.input_revision

        return fn

    def __getattr__(self, name: str) -> Callable[..., None]:
        # Default: any pyautogui.* call gets recorded as a no-op.
        return self._record(name)

    def names(self) -> list[str]:
        return [c[0] for c in self.calls]


class _Clock:
    """The monotonic clock the build gates read, driven by the test.

    Build-gate deadlines are wall clock, not a count of HUD snapshots, so a
    test that used to say "5 more snapshots" now says how much time passed.
    """

    def __init__(self) -> None:
        self.now = 1000.0

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """Freeze `executor._now`. Every test gets it; only some drive it."""
    frozen = _Clock()
    monkeypatch.setattr(ex, "_now", lambda: frozen.now)
    return frozen


@pytest.fixture
def fake_pyautogui(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> _FakePyautogui:
    """Replace `executor.pyautogui` with a recorder; stub side-effecty deps."""
    fake = _FakePyautogui()
    monkeypatch.setattr(ex, "pyautogui", fake)
    # Default window-rect → no offset; focus check always succeeds.
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: None)
    monkeypatch.setattr(ex, "ensure_game_focused", lambda: True)
    monkeypatch.setattr(ex.config, "action_delay", 0.0, raising=False)
    # Reset module-level state every test so they don't leak.
    ex._detected_entities = []
    ex._window_offset = (0, 0)
    ex._rescan_fn = None
    ex._rescan_full_fn = None
    ex._selection_refresh_fn = None
    ex._placement_refresh_fn = None
    ex._preview_capture_fn = None
    ex._background_pause_fn = contextlib.nullcontext
    ex.reset_build_gates()
    original_observe_hud = ex.observe_hud

    def observe_with_worker(
        population: int,
        population_cap: int,
        resources: dict[str, int],
        *,
        idle_present: bool | None = True,
        idle_count: int | None = None,
        input_revision: int | None = None,
        villagers: int | None = None,
        worker_counts: dict[str, int] | None = None,
        known_resources: frozenset[str] | None = None,
    ) -> None:
        original_observe_hud(
            population,
            population_cap,
            resources,
            idle_present=idle_present,
            idle_count=idle_count,
            input_revision=input_revision,
            villagers=villagers,
            known_resources=known_resources,
            worker_counts=worker_counts
            if worker_counts is not None
            else {"food": 0, "wood": 0, "gold": 0, "stone": 0},
        )

    monkeypatch.setattr(ex, "observe_hud", observe_with_worker)
    return fake


# ---------------------------------------------------------------------------
# Layer 1 — pure helpers
# ---------------------------------------------------------------------------


def test_resolve_target_id_found(fake_pyautogui: _FakePyautogui) -> None:
    ex._detected_entities = [
        {"id": "sheep_1", "class": "sheep", "center": (100, 200)},
        {"id": "tree_3", "class": "tree", "center": (50, 60)},
    ]
    assert ex._resolve_target_id("sheep_1") == (100, 200)
    assert ex._resolve_target_id("tree_3") == (50, 60)


def test_resolve_target_id_missing_returns_none(fake_pyautogui: _FakePyautogui) -> None:
    ex._detected_entities = [{"id": "sheep_1", "class": "sheep", "center": (1, 2)}]
    assert ex._resolve_target_id("missing") is None


def test_resolve_target_id_skips_entities_without_center(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex._detected_entities = [{"id": "sheep_1", "class": "sheep"}]  # no center
    assert ex._resolve_target_id("sheep_1") is None


def test_resolve_target_class_returns_first_match(fake_pyautogui: _FakePyautogui) -> None:
    ex._detected_entities = [
        {"id": "tree_1", "class": "tree", "center": (10, 20)},
        {"id": "tree_2", "class": "tree", "center": (30, 40)},  # ignored
    ]
    assert ex._resolve_target_class("tree") == (10, 20)


def test_resolve_target_class_missing_returns_none(fake_pyautogui: _FakePyautogui) -> None:
    ex._detected_entities = [{"id": "x", "class": "tree", "center": (1, 2)}]
    assert ex._resolve_target_class("gold") is None


def test_villager_selection_uses_verified_box_not_first_detection(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex._detected_entities = [
        {"id": "false", "class": "villager", "center": (10, 20), "confidence": 0.27},
        {
            "id": "real",
            "class": "villager",
            "center": (100, 200),
            "bbox": (90, 180, 110, 220),
            "confidence": 0.88,
        },
    ]
    assert ex._resolve_target_class("villager") == (100, 200)


def test_resolve_coords_prefers_target_id(fake_pyautogui: _FakePyautogui) -> None:
    ex._detected_entities = [
        {"id": "sheep_1", "class": "sheep", "center": (200, 300), "bbox": (180, 280, 220, 320)}
    ]
    err, coords = ex._resolve_coords({"target_id": "sheep_1", "x": 0, "y": 0})
    assert err == ""
    assert coords == (200, 300)


def test_resolve_coords_falls_back_to_class(fake_pyautogui: _FakePyautogui) -> None:
    ex._detected_entities = [{"id": "x", "class": "sheep", "center": (50, 60)}]
    err, coords = ex._resolve_coords({"target_class": "sheep"})
    assert err == ""
    assert coords == (50, 60)


def test_resolve_coords_uses_xy_when_no_targets(fake_pyautogui: _FakePyautogui) -> None:
    err, coords = ex._resolve_coords({"x": 123, "y": 456})
    assert err == ""
    assert coords == (123, 456)


def test_resolve_coords_rejects_placeholder_zero_zero(fake_pyautogui: _FakePyautogui) -> None:
    err, coords = ex._resolve_coords({"x": 0, "y": 0})
    assert "(0, 0) placeholder" in err
    assert coords is None


def test_resolve_coords_target_id_not_found_returns_error(
    fake_pyautogui: _FakePyautogui,
) -> None:
    err, coords = ex._resolve_coords({"target_id": "ghost"})
    assert "target_id 'ghost'" in err
    assert coords is None


def test_resolve_coords_no_input_returns_error(fake_pyautogui: _FakePyautogui) -> None:
    err, coords = ex._resolve_coords({})
    assert "no coordinates" in err
    assert coords is None


def test_translate_adds_window_offset(fake_pyautogui: _FakePyautogui) -> None:
    ex._window_offset = (100, 50)
    assert ex._translate(10, 20) == (110, 70)


def test_bound_target_rejects_changed_class(fake_pyautogui: _FakePyautogui) -> None:
    ex._detected_entities = [{"id": "resource", "class": "tree", "center": (300, 400)}]
    error, coords = ex._resolve_coords({"target_id": "resource", "expected_class": "sheep"})
    assert "class changed" in error and coords is None


def test_bound_target_rejects_changed_revision(fake_pyautogui: _FakePyautogui) -> None:
    ex._detected_entities = [{"id": "resource", "class": "tree", "center": (300, 400)}]
    error, coords = ex._resolve_coords({"target_id": "resource", "spatial_revision": 10})
    assert "crossed another input" in error and coords is None


# ---------------------------------------------------------------------------
# Layer 2 — module state setters / getters
# ---------------------------------------------------------------------------


def test_set_and_get_detected_entities_with_dict(fake_pyautogui: _FakePyautogui) -> None:
    raw = [{"id": "s1", "class": "sheep"}]
    ex.set_detected_entities(raw)
    assert ex.get_detected_entities() == raw


def test_set_detected_entities_calls_to_dict(fake_pyautogui: _FakePyautogui) -> None:
    """Entities with a `to_dict()` method are converted; raw dicts pass through."""

    class FakeEntity:
        def to_dict(self) -> dict[str, object]:
            return {"id": "from_obj", "class": "tree"}

    ex.set_detected_entities([FakeEntity(), {"id": "raw", "class": "sheep"}])
    got = ex.get_detected_entities()
    assert got[0] == {"id": "from_obj", "class": "tree"}
    assert got[1] == {"id": "raw", "class": "sheep"}


def test_clear_detected_entities(fake_pyautogui: _FakePyautogui) -> None:
    ex.set_detected_entities([{"id": "x"}])
    ex.clear_detected_entities()
    assert ex.get_detected_entities() == []


def test_set_rescan_fn_registers_callback(fake_pyautogui: _FakePyautogui) -> None:
    async def cb() -> None: ...

    ex.set_rescan_fn(cb)
    assert ex._rescan_fn is cb


# ---------------------------------------------------------------------------
# Layer 3 — per-action handlers (pyautogui patched out)
# ---------------------------------------------------------------------------


def test_handle_click_translates_and_clicks(fake_pyautogui: _FakePyautogui) -> None:
    ex._window_offset = (100, 50)
    result = _run(ex._handle_click({"x": 10, "y": 20}, "ordinary click"))
    assert result.success is True
    assert ("click", (110, 70), {}) in fake_pyautogui.calls


def test_handle_click_returns_failure_when_coords_unresolvable(
    fake_pyautogui: _FakePyautogui,
) -> None:
    result = _run(ex._handle_click({"target_id": "missing"}, "click thing"))
    assert result.success is False
    assert "missing" in result.detail
    # And no actual click was attempted.
    assert "click" not in fake_pyautogui.names()


def test_handle_click_build_binding_issues_only_one_placement_click(
    fake_pyautogui: _FakePyautogui,
) -> None:
    """An unverified first click must never spray additional purchases."""
    ex.observe_hud(4, 5, {"wood": 200})
    _run(ex._handle_click({"x": 200, "y": 300, "building_key": "q"}, "Place a house"))
    click_count = sum(1 for c in fake_pyautogui.names() if c == "click")
    right_clicks = sum(1 for c in fake_pyautogui.names() if c == "rightClick")
    assert click_count == 1
    assert right_clicks == 0


def test_handle_right_click_translates_and_calls(fake_pyautogui: _FakePyautogui) -> None:
    # Coords must sit on the map (not the HUD margins) or the play-area guard drops them.
    ex._detected_entities = [
        {"id": "s1", "class": "sheep", "center": (500, 600), "bbox": (480, 580, 520, 620)}
    ]
    result = _run(ex._handle_right_click({"target_id": "s1"}, "gather wood"))
    assert result.success is True
    assert ("rightClick", (500, 600), {}) in fake_pyautogui.calls


def test_handle_right_click_never_retargets_from_intent(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex._detected_entities = [{"id": "tree_1", "class": "tree", "center": (700, 800)}]
    _run(ex._handle_right_click({"x": 800, "y": 700}, "send villager to tree"))
    assert ("rightClick", (800, 700), {}) in fake_pyautogui.calls


def test_idle_food_assignment_avoids_sheep_box_overlapping_a_villager(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A visually closer sheep must not authorize a click on a villager."""
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True)
    ex._detected_entities = [
        {
            "id": "far",
            "class": "sheep",
            "center": (200, 400),
            "bbox": (180, 380, 220, 420),
            "confidence": 0.9,
        },
        {
            "id": "near",
            "class": "sheep",
            "center": (1500, 800),
            "bbox": (1470, 770, 1530, 830),
            "confidence": 0.9,
        },
        {
            "id": "worker",
            "class": "villager",
            "center": (1510, 810),
            "bbox": (1490, 790, 1530, 830),
            "confidence": 0.9,
        },
    ]

    async def fresh_view() -> bool:
        return True

    ex.set_rescan_fn(_publishing_refresh(fresh_view))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    result = _run(ex.execute_action({"type": "assign_idle", "resource": "food"}))

    assert result.success
    assert ("rightClick", (200, 400), {}) in fake_pyautogui.calls


def test_idle_assignment_without_target_bounds_issues_no_right_click(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True)
    ex._detected_entities = [{"id": "sheep", "class": "sheep", "center": (1500, 800)}]

    async def fresh_view() -> bool:
        return True

    ex.set_rescan_fn(_publishing_refresh(fresh_view))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    result = _run(ex.execute_action({"type": "assign_idle", "resource": "food"}))
    assert not result.success
    assert "verified bounds" in result.detail
    assert "rightClick" not in fake_pyautogui.names()


_WOOD_WORKER = {
    "id": "chopper",
    "class": "villager",
    "center": (1210, 690),
    "bbox": (1195, 660, 1225, 720),
    "confidence": 0.9,
}
_TREE_BY_HIM = {
    "id": "tree",
    "class": "tree",
    "center": (1250, 650),
    "bbox": (1220, 580, 1280, 700),
    "confidence": 0.9,
}
_GOLD = {
    "id": "mine",
    "class": "gold_mine",
    "center": (1700, 900),
    "bbox": (1640, 860, 1760, 940),
    "confidence": 0.9,
}
# A surer box than the wood worker's, at a job no move takes from.
_SHEPHERD = {
    **_WOOD_WORKER,
    "id": "herder",
    "center": (410, 690),
    "bbox": (395, 660, 425, 720),
    "confidence": 0.99,
}
_SHEEP = {
    **_TREE_BY_HIM,
    "id": "sheep",
    "class": "sheep",
    "center": (450, 650),
    "bbox": (430, 630, 470, 670),
}


def _move_a_wood_worker_to_gold(
    monkeypatch: pytest.MonkeyPatch, role: str, *, wood_workers: int = 5, read_after: int = 0
) -> ex.ActionResult:
    """Run the move with the selection panel naming the clicked villager `role`.

    `read_after`: how many inputs before the last one the selection was read.
    """
    workers = {"food": 3, "wood": wood_workers, "gold": 0, "stone": 0}
    ex.observe_hud(10, 15, {"food": 200}, idle_present=False, worker_counts=workers)
    ex._detected_entities = [_SHEPHERD, _SHEEP, _WOOD_WORKER, _TREE_BY_HIM, _GOLD]

    async def read_selection() -> bool:
        ledger = ex.current_ledger()
        ledger.selected_unit = "villager"
        ledger.selected_job = resource_ocr.villager_job(role)
        ledger.selected_at_revision = ledger.input_revision - read_after
        return True

    async def fresh_view() -> bool:
        return True

    ex.set_placement_refresh_fn(_publishing_refresh(fresh_view))
    ex.set_selection_refresh_fn(read_selection)
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    return _run(ex.execute_action({"type": "reassign", "source": "wood", "resource": "gold"}))


def test_a_wood_worker_is_clicked_where_it_stands_and_sent_to_gold(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    _move_a_wood_worker_to_gold(monkeypatch, "lumberjack")
    assert [call[:2] for call in fake_pyautogui.calls if call[0] in {"click", "rightClick"}] == [
        ("click", (1210, 681)),  # On its body, above the box centre (targeting.click_point).
        ("rightClick", (1700, 900)),
    ]


def test_a_moved_worker_is_settled_against_its_old_resource(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    _move_a_wood_worker_to_gold(monkeypatch, "lumberjack")
    pending = ex.current_ledger().pending_assignment
    assert pending is not None
    assert (pending.action, pending.source, pending.source_workers_before) == (
        "reassign_to_gold",
        "wood",
        5,
    )


@pytest.mark.parametrize(
    ("role", "read_after"), [("farmer", 0), ("lumberjack", 1)], ids=["other_job", "stale_read"]
)
def test_a_villager_not_proven_a_wood_worker_gets_no_order(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch, role: str, read_after: int
) -> None:
    result = _move_a_wood_worker_to_gold(monkeypatch, role, read_after=read_after)
    assert (result.success, "rightClick" in fake_pyautogui.names()) == (False, False)


def test_no_worker_is_clicked_when_the_hud_shows_none_on_its_resource(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    _move_a_wood_worker_to_gold(monkeypatch, "lumberjack", wood_workers=0)
    assert "click" not in fake_pyautogui.names()


class _Camps:
    """The base, with nobody on wood, and the views that the key of the lumber camp shows."""

    def __init__(self, *camps: list[dict[str, object]]) -> None:
        self.camps = iter(camps)

    async def select(self) -> bool:
        ledger = ex.current_ledger()
        if not any(entity["id"] == _WOOD_WORKER["id"] for entity in ex._detected_entities):
            ex.set_detected_entities(next(self.camps))
        ledger.selected_unit, ledger.selected_job = "villager", "wood"
        ledger.selected_at_revision = ledger.input_revision
        return True

    async def look(self) -> bool:
        ledger = ex.current_ledger()
        ledger.selected_unit, ledger.spatial_valid = None, True
        return True


def _move_a_worker_from_a_camp(
    monkeypatch: pytest.MonkeyPatch, *camps: list[dict[str, object]]
) -> ex.ActionResult:
    ex.observe_hud(
        10,
        15,
        {"food": 200},
        idle_present=False,
        worker_counts={"food": 3, "wood": 5, "gold": 0, "stone": 0},
    )
    ex.record_confirmed_buildings(["lumber_camp"])
    ex.current_ledger().building_counts["lumber_camp"] = len(camps)
    ex._detected_entities = [_SHEPHERD, _SHEEP, _TREE_BY_HIM]
    views = _Camps(*camps)
    ex.set_placement_refresh_fn(_publishing_refresh(views.look))
    ex.set_selection_refresh_fn(views.select)
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    return _run(ex.execute_action({"type": "reassign", "source": "wood", "resource": "gold"}))


def test_a_worker_is_looked_for_at_each_camp(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On 2026-12-31 food ran out beside 29 wood workers, because none stood in this view."""
    _move_a_worker_from_a_camp(monkeypatch, [_TREE_BY_HIM], [_WOOD_WORKER, _TREE_BY_HIM, _GOLD])
    assert ("rightClick", (1700, 900)) in [call[:2] for call in fake_pyautogui.calls]


def test_only_a_few_camps_are_looked_at(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each look takes the view away from the base for about a second."""
    _move_a_worker_from_a_camp(monkeypatch, *[[_TREE_BY_HIM]] * (ex._CAMPS_LOOKED_AT + 1))
    looks = [call for call in fake_pyautogui.calls if call[:2] == ("hotkey", ("ctrl", "z"))]
    assert len(looks) == ex._CAMPS_LOOKED_AT


def test_the_base_is_in_view_again_after_a_look_at_the_camps(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _move_a_worker_from_a_camp(monkeypatch, [_TREE_BY_HIM])
    keys = [call[1] for call in fake_pyautogui.calls if call[0] == "press"]
    assert (result.success, keys[-1:]) == (False, [("h",)])


def test_idle_assignment_fails_when_the_worker_remains_idle(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True)
    ex._detected_entities = [
        {
            "id": "sheep",
            "class": "sheep",
            "center": (1500, 800),
            "bbox": (1480, 780, 1520, 820),
            "confidence": 0.9,
        },
    ]

    async def fresh_view() -> bool:
        return True

    ex.set_rescan_fn(_publishing_refresh(fresh_view))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    result = _run(ex.execute_action({"type": "assign_idle", "resource": "food"}))

    assert result.success
    assert ex.ledger_policy_state().assignment_pending
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True)
    assert ex.ledger_policy_state().assignment_pending
    clock.advance(15)
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True)
    assert ex._build_gates.outcomes[-1].status == "uncertain"
    assert not ex.ledger_policy_state().assignment_pending
    assert "assign_food" in ex.ledger_policy_state().suppressed_actions
    clock.advance(20)
    assert "assign_food" not in ex.ledger_policy_state().suppressed_actions


def test_idle_assignment_confirms_only_after_idle_badge_clears(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True, worker_counts={"food": 0})
    ex._detected_entities = [
        {
            "id": "sheep",
            "class": "sheep",
            "center": (1500, 800),
            "bbox": (1480, 780, 1520, 820),
            "confidence": 0.9,
        },
    ]

    async def fresh_view() -> bool:
        return True

    ex.set_rescan_fn(_publishing_refresh(fresh_view))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    _run(ex.execute_action({"type": "assign_idle", "resource": "food"}))

    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=False, worker_counts={"food": 0})
    assert ex.ledger_policy_state().assignment_pending
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=False, worker_counts={"food": 1})
    assert not ex.ledger_policy_state().assignment_pending
    assert ex._build_gates.outcomes[-1].status == "confirmed"


def test_idle_assignment_confirms_when_count_falls_but_badge_remains_lit(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(
        4, 5, {"food": 200, "wood": 200}, idle_present=True, idle_count=2, worker_counts={"food": 0}
    )
    ex._detected_entities = [
        {
            "id": "sheep",
            "class": "sheep",
            "center": (1500, 800),
            "bbox": (1480, 780, 1520, 820),
            "confidence": 0.9,
        },
    ]

    async def fresh_view() -> bool:
        return True

    ex.set_rescan_fn(_publishing_refresh(fresh_view))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    _run(ex.execute_action({"type": "assign_idle", "resource": "food"}))

    ex.observe_hud(
        4, 5, {"food": 200, "wood": 200}, idle_present=True, idle_count=1, worker_counts={"food": 1}
    )

    assert ex._build_gates.outcomes[-1].status == "confirmed"


def test_every_idle_villager_is_sent_to_a_target_found_after_the_selection(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live on 2026-12-29 the key that selects them all made the view old, and each of
    the 6 orders for a crowd was refused."""
    ex.observe_hud(9, 15, {"food": 200, "wood": 200}, idle_present=True, idle_count=5)
    ex._detected_entities = [
        {
            "id": "sheep",
            "class": "sheep",
            "center": (1500, 800),
            "bbox": (1480, 780, 1520, 820),
            "confidence": 0.9,
        },
    ]

    async def fresh_view() -> bool:
        return True

    ex.set_rescan_fn(_publishing_refresh(fresh_view))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    result = _run(
        ex.execute_action({"type": "assign_idle", "resource": "food", "villagers": "all"})
    )

    assert (result.success, "rightClick" in fake_pyautogui.names()) == (True, True)


def test_food_assignment_does_not_silently_target_wood_after_refresh(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True)
    ex._detected_entities = [
        {
            "id": "sheep",
            "class": "sheep",
            "center": (1500, 800),
            "bbox": (1480, 780, 1520, 820),
            "confidence": 0.9,
        },
        {"id": "tree", "class": "tree", "center": (1400, 800)},
    ]

    async def refreshed_without_food() -> bool:
        ex._detected_entities = [{"id": "tree", "class": "tree", "center": (1400, 800)}]
        return True

    ex.set_rescan_fn(_publishing_refresh(refreshed_without_food))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    result = _run(ex.execute_action({"type": "assign_idle", "resource": "food"}))

    assert not result.success
    assert "no food target" in result.detail
    assert "rightClick" not in fake_pyautogui.names()


def test_missing_post_jump_food_target_defers_repeating_that_assignment(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True)
    ex._detected_entities = [
        {
            "id": "sheep",
            "class": "sheep",
            "center": (1500, 800),
            "bbox": (1480, 780, 1520, 820),
            "confidence": 0.9,
        },
    ]

    async def camera_jumped_to_trees() -> bool:
        ex._detected_entities = [
            {
                "id": "tree",
                "class": "tree",
                "center": (1400, 800),
                "bbox": (1380, 780, 1420, 820),
                "confidence": 0.9,
            },
        ]
        return True

    ex.set_rescan_fn(_publishing_refresh(camera_jumped_to_trees))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    result = _run(ex.execute_action({"type": "assign_idle", "resource": "food"}))

    assert not result.success
    assert "rightClick" not in fake_pyautogui.names()
    assert "assign_food" in ex.ledger_policy_state().suppressed_actions
    assert "assign_wood" not in ex.ledger_policy_state().suppressed_actions
    from gameplay_agent.policy.candidates import feasible_candidates
    from gameplay_agent.policy.fallback import select_fallback

    state = ex.ledger_policy_state()
    assert select_fallback(feasible_candidates(state), state, None).id == "assign_wood"


def test_assignment_clicks_only_a_sheep_from_the_post_jump_view(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True)
    ex._detected_entities = [
        {
            "id": "old_sheep",
            "class": "sheep",
            "center": (1500, 800),
            "bbox": (1480, 780, 1520, 820),
            "confidence": 0.9,
        },
    ]

    async def camera_jump() -> bool:
        ex._detected_entities = [
            {
                "id": "new_sheep",
                "class": "sheep",
                "center": (900, 700),
                "bbox": (880, 680, 920, 720),
                "confidence": 0.9,
            },
        ]
        return True

    ex.set_rescan_fn(_publishing_refresh(camera_jump))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    result = _run(ex.execute_action({"type": "assign_idle", "resource": "food"}))

    assert result.success
    assert ("rightClick", (900, 700), {}) in fake_pyautogui.calls
    assert ("rightClick", (1500, 800), {}) not in fake_pyautogui.calls


def test_intervening_input_preserves_pending_assignment_evidence(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True, worker_counts={"food": 0})
    ex._detected_entities = [
        {
            "id": "sheep",
            "class": "sheep",
            "center": (1500, 800),
            "bbox": (1480, 780, 1520, 820),
            "confidence": 0.9,
        },
    ]

    async def fresh_view() -> bool:
        return True

    ex.set_rescan_fn(_publishing_refresh(fresh_view))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    _run(ex.execute_action({"type": "assign_idle", "resource": "food"}))
    ex.current_ledger().note_input()

    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=False, worker_counts={"food": 0})
    assert ex.ledger_policy_state().assignment_pending
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=False, worker_counts={"food": 1})
    assert ex._build_gates.outcomes[-1].status == "confirmed"


def test_pre_click_observation_cannot_settle_idle_assignment(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, idle_present=True, worker_counts={"food": 0})
    ex._detected_entities = [
        {
            "id": "sheep",
            "class": "sheep",
            "center": (1500, 800),
            "bbox": (1480, 780, 1520, 820),
            "confidence": 0.9,
        },
    ]

    async def fresh_view() -> bool:
        return True

    ex.set_rescan_fn(_publishing_refresh(fresh_view))
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    _run(ex.execute_action({"type": "assign_idle", "resource": "food"}))
    click_revision = ex.current_ledger().input_revision

    ex.observe_hud(
        4,
        5,
        {"food": 200, "wood": 200},
        idle_present=False,
        input_revision=click_revision - 1,
        worker_counts={"food": 1},
    )
    assert ex.ledger_policy_state().assignment_pending
    ex.observe_hud(
        4,
        5,
        {"food": 200, "wood": 200},
        idle_present=False,
        input_revision=click_revision,
        worker_counts={"food": 1},
    )
    assert ex._build_gates.outcomes[-1].status == "confirmed"


def test_food_stall_uses_observed_income_not_stock(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    ex.observe_hud(4, 5, {"food": 200, "wood": 200})
    clock.advance(31)
    assert ex.ledger_policy_state().food_stalled
    ex.observe_hud(4, 5, {"food": 210, "wood": 200})
    assert not ex.ledger_policy_state().food_stalled


def test_handle_press_simple_key(fake_pyautogui: _FakePyautogui) -> None:
    result = _run(ex._handle_press({"key": "h"}, "go to TC"))
    assert result.success is True
    assert ("press", ("h",), {}) in fake_pyautogui.calls


def test_handle_press_with_modifiers_uses_hotkey(fake_pyautogui: _FakePyautogui) -> None:
    _run(ex._handle_press({"key": "1", "modifiers": ["ctrl"]}, "select group"))
    assert ("hotkey", ("ctrl", "1"), {}) in fake_pyautogui.calls
    # Plain `press` should NOT have been called.
    assert "press" not in fake_pyautogui.names()


def test_handle_press_with_rescan_invokes_rescan_fn(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    rescan_called = False

    async def fake_rescan() -> None:
        nonlocal rescan_called
        rescan_called = True

    ex._rescan_fn = fake_rescan
    # Eliminate the post-key settle delay so the test is fast.
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    _run(ex._handle_press({"key": ".", "rescan": True}, "select idle"))
    assert rescan_called is True


def test_selection_refresh_does_not_authorize_spatial_click(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = 0

    async def quick_selection() -> bool:
        nonlocal selected
        selected += 1
        return True

    async def detect() -> bool:
        pytest.fail("a Town Center selection should not wait for object detection")

    ex.set_selection_refresh_fn(quick_selection)
    ex.set_rescan_fn(detect)
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    result = _run(
        ex.execute_action({"type": "press", "key": "h", "rescan": True, "selection_only": True})
    )
    assert result.success
    assert selected == 1
    assert not ex.current_ledger().spatial_valid


def test_a_build_detects_again_just_before_placing(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def selection_only() -> bool:
        calls.append("selection refresh")
        return True

    async def detect() -> bool:
        calls.append("detect")
        return True

    async def execute(step: dict[str, object]) -> ex.ActionResult:
        calls.append(f"step {step.get('key') or step['type']}")
        return ex.ActionResult(True, "ok")

    async def full_refresh() -> bool:
        pytest.fail("placement needs positions, not another HUD read")

    ex.set_selection_refresh_fn(selection_only)
    ex.set_rescan_fn(full_refresh)
    ex.set_placement_refresh_fn(detect)
    monkeypatch.setattr(ex, "build_rejection", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ex, "execute_action", execute)
    monkeypatch.setattr(ex, "_selection_rejection", lambda _expected: None)
    result = _run(ex._handle_build({"building_key": "q", "menu": "q"}, "house"))
    assert result.success
    # The placement is resolved from detections at click time: they must be fresh.
    assert calls == ["step .", "step q", "step q", "detect", "step click", "step h"]


def test_the_building_on_the_cursor_is_off_the_map_when_the_place_is_detected(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the middle of the view its picture covers the mine that a camp is for."""
    cursor_at_detection: list[tuple[object, ...]] = []

    async def detect() -> bool:
        moves = [args for name, args, _ in fake_pyautogui.calls if name == "moveTo"]
        cursor_at_detection.append(moves[-1])
        return True

    monkeypatch.setattr(ex, "_spatial_refresh", detect)
    assert _run(ex._refresh_without_preview())
    assert cursor_at_detection == [ex._translate(*ex._layout().selection_panel_point)]


# ---------------------------------------------------------------------------
# House feasibility — housing timing belongs to strategy, not preflight
# ---------------------------------------------------------------------------


def test_build_rejection_fails_closed_without_snapshot(fake_pyautogui: _FakePyautogui) -> None:
    assert ex.build_rejection("q") is not None


def test_build_rejection_blocks_premature_house(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex.observe_hud(10, 30, {"wood": 200})
    assert ex.build_rejection("q") is not None


def test_build_rejection_allows_house_near_cap(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_hud(28, 30, {"wood": 200})
    assert ex.build_rejection("q") is None


def test_build_rejection_blocks_house_at_game_cap(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_hud(199, 200, {"wood": 200})
    reason = ex.build_rejection("q")
    assert reason is not None and "maximum" in reason


def test_build_rejection_uses_the_same_wood_reading_for_house_and_farm(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex.observe_hud(28, 30, {"wood": 500})
    assert ex.build_rejection("q") is None
    assert ex.build_rejection("w") is None  # mill
    ex.record_confirmed_buildings(["mill"])
    assert ex.build_rejection("a") is None  # farm (prereq satisfied)


def test_handle_build_aborts_without_post_navigation_refresh(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex.observe_hud(4, 5, {"wood": 200})
    result = _run(ex._handle_build({"building_key": "q"}, "Build house to increase pop cap"))
    assert result.success is False and "fresh perception" in result.detail
    assert "click" not in fake_pyautogui.names()


def test_composite_build_aborts_after_refresh_timeout(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(4, 5, {"wood": 200})
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)

    async def timed_out() -> bool:
        return False

    ex.set_rescan_fn(timed_out)
    result = _run(ex.execute_action({"type": "build", "building_key": "q", "intent": "house"}))
    assert not result.success and "fresh perception" in result.detail
    assert "click" not in fake_pyautogui.names()
    assert ex._build_gates.pending_placements == []
    assert "build_house" in ex.ledger_policy_state().suppressed_actions


# ---------------------------------------------------------------------------
# Build gates — prerequisite (farm needs a seen mill) + wood cost
# ---------------------------------------------------------------------------


def test_farm_rejected_without_mill(fake_pyautogui: _FakePyautogui) -> None:
    # No mill ever detected: the farm menu entry doesn't exist — silent no-op.
    reason = ex.build_rejection("a")
    assert reason is not None and "mill" in reason


def test_detection_sightings_never_unlock_farms(fake_pyautogui: _FakePyautogui) -> None:
    """Run 9 (F-36): a PERSISTENT phantom mill beat the old 3-frame threshold
    and 14 outposts got built through the unlocked farm slot. No sighting
    count is proof — only a purchase (ledger / verified placement) gates."""
    mill_frame = [{"id": "mill_0", "class": "mill", "center": (100, 100)}]
    for _ in range(10):  # persists far past any plausible threshold
        ex.set_detected_entities(mill_frame)
    ex.observe_hud(10, 15, {"wood": 500})
    assert ex.build_rejection("a") is not None  # farm still gated
    assert ex.build_rejection("w") is None  # and the REAL mill is still buildable
    assert ex.sighted_buildings() == frozenset({"mill"})  # reported, not trusted


def test_purchase_confirmed_mill_unlocks_farms(fake_pyautogui: _FakePyautogui) -> None:
    ex.record_confirmed_buildings(["mill"])
    ex.observe_hud(10, 15, {"wood": 500})
    assert ex.build_rejection("a") is None


def test_farm_rejected_when_wood_short_even_with_mill(fake_pyautogui: _FakePyautogui) -> None:
    ex.record_confirmed_buildings(["mill"])
    ex.observe_hud(10, 15, {"wood": 30})
    reason = ex.build_rejection("a")
    assert reason is not None and "60 wood" in reason and "30" in reason


def test_cost_gate_blocks_unaffordable_mill(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_hud(10, 15, {"wood": 50})
    reason = ex.build_rejection("w")
    assert reason is not None and "100 wood" in reason


def test_cost_gate_rejects_when_resources_unknown(fake_pyautogui: _FakePyautogui) -> None:
    ex.record_confirmed_buildings(["mill"])
    assert ex.build_rejection("a") is not None


def test_record_confirmed_buildings_ignores_non_gate_classes(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex.record_confirmed_buildings(["sheep", "villager", "wonder"])
    assert ex._build_gates.buildings_confirmed == set()


def test_unique_buildings_not_rebuilt(fake_pyautogui: _FakePyautogui) -> None:
    """One mill / lumber camp is enough — the Feudal prep re-emits its build
    every turn and relies on this gate to stop once one stands."""
    ex.record_confirmed_buildings(["mill"])
    ex.observe_hud(10, 15, {"wood": 500})
    assert ex.build_rejection("w") is not None
    # Farms are NOT counted — many are the whole point.
    assert ex.build_rejection("a") is None


def test_unique_building_pending_blocks_double_build(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_hud(10, 15, {"wood": 300})
    ex._note_pending_placement("r")  # lumber camp placed, settlement pending
    reason = ex.build_rejection("r")
    assert reason is not None and "pending" in reason


def test_pending_house_blocks_double_build_until_cap_settles(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex.observe_hud(4, 5, {"wood": 200})
    ex._note_pending_placement("q")

    blocked = ex.build_rejection("q")
    ex.observe_hud(4, 10, {"wood": 200})
    ex.observe_hud(9, 10, {"wood": 200})

    assert (blocked is not None and "pending" in blocked, ex.build_rejection("q")) == (True, None)


def test_confirmed_buildings_accessor(fake_pyautogui: _FakePyautogui) -> None:
    ex.record_confirmed_buildings(["mill", "sheep"])  # non-buildings filtered
    assert ex.confirmed_buildings() == frozenset({"mill"})


def test_pending_placement_counts_accessor(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_hud(10, 15, {"wood": 200})
    ex._note_pending_placement("a")
    ex._note_pending_placement("a")
    assert ex.pending_placement_counts() == {"farm": 2}
    ex.observe_hud(10, 15, {"wood": 70})  # both spends visible → both settle
    assert ex.pending_placement_counts() == {}


def test_reset_build_gates_clears_evidence(fake_pyautogui: _FakePyautogui) -> None:
    ex.record_confirmed_buildings(["mill"])
    ex.observe_hud(10, 15, {"wood": 500})
    ex.reset_build_gates()
    assert ex.build_rejection("a") is not None  # mill evidence gone


# ---------------------------------------------------------------------------
# Effect-level placement verification (_handle_click with building_key)
# ---------------------------------------------------------------------------


def _zero_build_delays(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)


def test_place_click_unconfirmed_stays_success_and_goes_pending(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Foundations aren't detectable — an unseen building is NOT a failure (the
    false 'failed' caused run 2's duplicate mill); it queues for wood-delta
    settlement instead."""
    _zero_build_delays(monkeypatch)
    ex.observe_hud(12, 14, {"wood": 200})  # baseline for the pending entry

    async def rescan_sees_nothing() -> None:
        ex._detected_entities = []

    ex._rescan_fn = rescan_sees_nothing
    result = _run(
        ex._handle_click({"x": 500, "y": 600, "building_key": "q"}, "Place building (house)")
    )
    assert result.success is True and "awaiting evidence" in result.detail
    assert [p.building_class for p in ex._build_gates.pending_placements] == ["house"]


def test_place_click_preexisting_building_does_not_vouch(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An old farm inside the radius must not verify a new one — the count has
    to INCREASE."""
    _zero_build_delays(monkeypatch)
    ex.observe_hud(10, 15, {"wood": 200})
    ex.record_confirmed_buildings(["mill"])
    old_farm = {"id": "farm_0", "class": "farm", "center": (505, 610)}
    ex._detected_entities = [old_farm]

    async def rescan_same_farm() -> None:
        ex._detected_entities = [old_farm]

    ex._rescan_fn = rescan_same_farm
    _run(ex._handle_click({"x": 500, "y": 600, "building_key": "a"}, "Place building (farm)"))
    assert [p.building_class for p in ex._build_gates.pending_placements] == ["farm"]  # unconfirmed


def test_pending_placement_purchase_needs_visual_completion(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    ex.observe_hud(10, 15, {"wood": 200})
    ex._note_pending_placement("w")  # mill, 100 wood
    # Next snapshot: wood dropped by ~the cost → the purchase happened.
    ex.observe_hud(10, 15, {"wood": 95})
    assert ex._build_gates.pending_placements == []
    assert "mill" in ex._build_gates.building_purchases
    assert ex.build_rejection("a") is not None  # purchase is not construction
    ex.record_observed_buildings([("mill_new", "mill")])
    assert ex.build_rejection("a") is not None  # a fresh sighting is the foundation
    clock.advance(ex._construction_seconds("mill"))
    ex.record_observed_buildings([("mill_new", "mill")])
    assert ex.build_rejection("a") is None


def test_pending_placement_remains_when_wood_increase_masks_spending(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex.observe_hud(10, 15, {"wood": 200})
    ex._note_pending_placement("w")
    # Wood went up; gathering could have masked spending.
    ex.observe_hud(10, 15, {"wood": 230})
    assert len(ex._build_gates.pending_placements) == 1
    assert "mill" not in ex._build_gates.buildings_confirmed


def test_pending_placement_waits_out_stale_readings(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_hud(10, 15, {"wood": 200})
    ex._note_pending_placement("w")
    # An identical reading is stale OCR, not evidence — the entry survives.
    ex.observe_hud(10, 15, {"wood": 200})
    assert len(ex._build_gates.pending_placements) == 1
    ex.observe_hud(10, 15, {"wood": 90})  # fresh reading settles it
    assert ex._build_gates.pending_placements == []
    assert "mill" in ex._build_gates.building_purchases


def test_one_wood_drop_confirms_at_most_one_pending(fake_pyautogui: _FakePyautogui) -> None:
    """Run 3 (F-17): one 160→8 drop settled BOTH pending entries. Confirmed
    spend is deducted per shared baseline, so the second pending is judged
    against what the drop has left."""
    ex.observe_hud(10, 15, {"wood": 160})
    ex._note_pending_placement("w")  # mill, 100 wood
    ex._note_pending_placement("r")  # lumber camp, 100 wood — same baseline
    ex.observe_hud(10, 15, {"wood": 8})  # a single purchase's drop
    assert set(ex._build_gates.building_purchases) == {"mill"}  # FIFO winner only
    assert len(ex._build_gates.pending_placements) == 1


def test_budget_covers_two_genuine_purchases(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_hud(10, 15, {"wood": 200})
    ex._note_pending_placement("w")  # mill, 100 wood
    ex._note_pending_placement("a")  # farm, 60 wood — same baseline
    ex.observe_hud(10, 15, {"wood": 30})  # both spends landed (+income slack)
    assert "mill" in ex._build_gates.building_purchases
    assert sum(outcome.status == "purchased" for outcome in ex._build_gates.outcomes) == 2
    assert ex._build_gates.pending_placements == []


def test_pendings_with_different_baselines_settle_independently(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex.observe_hud(10, 15, {"wood": 200})
    ex._note_pending_placement("w")
    ex.observe_hud(10, 15, {"wood": 95})  # settles the mill
    ex._note_pending_placement("r")  # fresh baseline 95 — no deduction carryover
    ex.observe_hud(10, 15, {"wood": 0})
    assert "mill" in ex._build_gates.building_purchases
    assert len(ex._build_gates.pending_placements) == 1  # 95 cannot prove a 100-wood purchase


def _observe_wood(wood: int) -> None:
    ex.observe_hud(10, 15, {"wood": wood})


def _run_missing_settlements(building_key: str, count: int, wood: int) -> int:
    """Record independently verified failed placements for the circuit breaker."""
    for _ in range(count):
        building = ex.building_class(ex.ECON_MENU, building_key)
        assert building is not None
        ex._note_missing_settlement(building)
    return wood


def test_missing_streak_suppresses_the_build(fake_pyautogui: _FakePyautogui) -> None:
    """T-530 (run 9, F-37): a vanishing farm was retried 32 times, each attempt
    buying an unintended outpost — a streak of missing settlements now blocks
    the class with a teaching reason instead."""
    ex.record_confirmed_buildings(["mill"])
    _observe_wood(200)
    _run_missing_settlements("a", count=3, wood=200)
    reason = ex.build_rejection("a")
    assert reason is not None and "suppressed" in reason


def test_suppression_expires_after_window(fake_pyautogui: _FakePyautogui, clock: _Clock) -> None:
    ex.record_confirmed_buildings(["mill"])
    _observe_wood(200)
    _run_missing_settlements("a", count=3, wood=200)
    clock.advance(ex._MISSING_SUPPRESS_SECONDS + 1)
    assert ex.build_rejection("a") is None  # one retry allowed again


def test_confirmed_purchase_clears_missing_streak(fake_pyautogui: _FakePyautogui) -> None:
    ex.record_confirmed_buildings(["mill"])
    _observe_wood(200)
    wood = _run_missing_settlements("a", count=2, wood=200)
    ex._note_pending_placement("a")
    wood -= 60
    _observe_wood(wood)  # a real purchase settles → streak resets
    _run_missing_settlements("a", count=2, wood=wood)
    assert ex.build_rejection("a") is None  # 2 misses after a success ≠ streak of 3


def test_income_masked_purchase_remains_pending_without_visual_evidence(
    fake_pyautogui: _FakePyautogui,
) -> None:
    """Run 13 (F-45/T-537): a 30-villager economy gathered +140 wood across one
    settlement, so the raw delta judged every real purchase MISSING and the
    breaker locked out five building classes. Estimated income is deducted from
    the observed delta before judging. A farm, not a house — houses settle on
    the population cap now."""
    _observe_wood(0)
    _observe_wood(140)
    ex._note_pending_placement("a")  # farm, 60 wood, baseline 140
    ex.observe_hud(28, 30, {"wood": 220})  # +80 observed = +140 income, -60 spend
    assert "farm" not in ex._build_gates.building_purchases
    assert len(ex._build_gates.pending_placements) == 1


def test_income_alone_does_not_confirm_a_vanished_placement(
    fake_pyautogui: _FakePyautogui,
) -> None:
    _observe_wood(0)
    _observe_wood(140)
    ex._note_pending_placement("a")
    ex.observe_hud(28, 30, {"wood": 285})  # income only — nothing was spent
    assert "farm" not in ex._build_gates.buildings_confirmed


def test_gathering_across_stale_snapshots_does_not_prove_a_purchase(
    fake_pyautogui: _FakePyautogui,
) -> None:
    """A larger wood reading cannot prove a purchase, even after stale OCR."""
    _observe_wood(0)
    _observe_wood(50)
    ex._note_pending_placement("w")  # mill, 100 wood, baseline 50
    _observe_wood(50)  # stale reading — entry survives
    _observe_wood(50)  # stale again
    _observe_wood(100)  # gathering might have masked a purchase
    assert "mill" not in ex._build_gates.building_purchases
    assert len(ex._build_gates.pending_placements) == 1


def test_verified_placement_lifts_suppression(fake_pyautogui: _FakePyautogui) -> None:
    """T-537 amnesty (run 13, F-45): visual verification proves the build
    path works, so it must clear the T-530 streak exactly like a wood-delta
    confirmation — a class stayed suppressed after it was seen standing."""
    ex.record_confirmed_buildings(["mill"])
    _observe_wood(200)
    _run_missing_settlements("a", count=3, wood=200)
    assert ex.build_rejection("a") is not None  # suppressed
    ex.record_confirmed_buildings(["farm"])  # the verified-placement path
    assert ex.build_rejection("a") is None


def test_place_click_does_not_treat_a_new_detection_as_completed_mill(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    _zero_build_delays(monkeypatch)
    ex.observe_hud(10, 15, {"wood": 200})

    async def rescan_sees_mill() -> None:
        ex._detected_entities = [{"id": "mill_0", "class": "mill", "center": (505, 610)}]

    ex._rescan_fn = rescan_sees_mill
    result = _run(
        ex._handle_click({"x": 500, "y": 600, "building_key": "w"}, "Place building (mill)")
    )
    assert result.success is True
    # A detector ID may be a foundation; it cannot unlock a completed-mill prerequisite.
    assert ex.build_rejection("a") == "farm unavailable: requires completed mill"


def test_place_click_unverifiable_without_rescan_gets_benefit_of_doubt(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    _zero_build_delays(monkeypatch)
    ex.observe_hud(4, 5, {"wood": 200})
    result = _run(
        ex._handle_click({"x": 500, "y": 600, "building_key": "q"}, "Place building (house)")
    )
    assert result.success is True  # no rescan callback → cannot verify → allow


def test_handle_build_rejects_farm_without_mill(fake_pyautogui: _FakePyautogui) -> None:
    result = _run(ex._handle_build({"building_key": "a"}, "Build farm for food"))
    assert result.success is False and "mill" in result.detail
    assert fake_pyautogui.calls == []


def test_handle_drag_emits_moveto_then_drag(fake_pyautogui: _FakePyautogui) -> None:
    _run(
        ex._handle_drag(
            {"start_x": 10, "start_y": 20, "end_x": 50, "end_y": 60},
            "select group",
        )
    )
    names = fake_pyautogui.names()
    assert "moveTo" in names and "drag" in names
    # drag deltas should be end - start
    drag_call = next(c for c in fake_pyautogui.calls if c[0] == "drag")
    assert drag_call[1] == (40, 40)


def test_handle_scroll_with_coords(fake_pyautogui: _FakePyautogui) -> None:
    _run(ex._handle_scroll({"clicks": 3, "x": 10, "y": 20}, "zoom in"))
    scroll_call = next(c for c in fake_pyautogui.calls if c[0] == "scroll")
    assert scroll_call[1] == (3,)
    assert scroll_call[2] == {"x": 10, "y": 20}


def test_handle_scroll_without_coords(fake_pyautogui: _FakePyautogui) -> None:
    _run(ex._handle_scroll({"clicks": -2}, "zoom out"))
    scroll_call = next(c for c in fake_pyautogui.calls if c[0] == "scroll")
    assert scroll_call[1] == (-2,)
    assert scroll_call[2] == {}


def test_handle_wait_sleeps_proportional_to_ms(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    _run(ex._handle_wait({"ms": 500}, "settle"))
    assert sleeps == [0.5]


def test_handle_detect_calls_rescan_full_when_set(
    fake_pyautogui: _FakePyautogui,
) -> None:
    called = False

    async def full() -> None:
        nonlocal called
        called = True

    ex._rescan_full_fn = full
    result = _run(ex._handle_detect({}, "force scan"))
    assert result.success is True
    assert called is True


def test_handle_detect_returns_failure_when_unavailable(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex._rescan_full_fn = None
    result = _run(ex._handle_detect({}, "force scan"))
    assert result.success is False


# ---------------------------------------------------------------------------
# Layer 4 — execute_action dispatcher
# ---------------------------------------------------------------------------


def test_execute_action_rejects_unknown_type(fake_pyautogui: _FakePyautogui) -> None:
    """Unknown action type is rejected early by validate_action (returns
    'invalid action format'). The dispatcher's own 'unknown action type'
    branch is only reachable via a Pydantic model whose type lacks a handler
    — see test_execute_action_dispatcher_handles_missing_handler below."""
    result = _run(ex.execute_action({"type": "fly_to_moon", "intent": "win the game"}))
    assert result.success is False
    assert "invalid action format" in result.detail


def test_execute_action_dispatcher_handles_missing_handler(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a valid Action type somehow lacks a handler, the dispatcher
    returns a structured failure rather than KeyErroring."""
    from gameplay_agent.models import PressAction

    # Remove 'press' from the dispatch table to simulate the inconsistency.
    monkeypatch.delitem(ex._ACTION_HANDLERS, "press")
    action = PressAction(type="press", key="h", intent="x")
    result = _run(ex.execute_action(action))
    assert result.success is False
    assert "unknown action type 'press'" in result.detail


def test_execute_action_normalizes_dict_input(fake_pyautogui: _FakePyautogui) -> None:
    """A raw dict is validated through the Action union and dispatched."""
    result = _run(ex.execute_action({"type": "press", "key": "h", "intent": "TC"}))
    assert result.success is True
    assert ("press", ("h",), {}) in fake_pyautogui.calls


def test_execute_action_rejects_invalid_dict(fake_pyautogui: _FakePyautogui) -> None:
    """Action dict that fails Pydantic validation returns a failure result."""
    result = _run(ex.execute_action({"type": "press"}))  # missing required `key`
    assert result.success is False


def test_execute_action_accepts_pydantic_model(fake_pyautogui: _FakePyautogui) -> None:
    from gameplay_agent.models import PressAction

    action = PressAction(type="press", key="h", intent="go to TC")
    result = _run(ex.execute_action(action))
    assert result.success is True
    assert ("press", ("h",), {}) in fake_pyautogui.calls


def test_execute_action_catches_handler_exceptions(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handler raising an unexpected error becomes a structured failure
    result rather than crashing the loop."""

    async def boom(_a: dict, _i: str) -> ActionResult:
        raise RuntimeError("kaboom")

    monkeypatch.setitem(ex._ACTION_HANDLERS, "press", boom)
    result = _run(ex.execute_action({"type": "press", "key": "h", "intent": "x"}))
    assert result.success is False
    assert "kaboom" in result.detail


def test_execute_action_refreshes_window_offset_from_rect(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each call refreshes _window_offset from get_game_window_rect()."""
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (200, 100, 1920, 1080))
    _run(ex.execute_action({"type": "click", "x": 10, "y": 20, "intent": "click"}))
    assert ex._window_offset == (200, 100)
    # And the click was performed in screen-absolute coords.
    assert ("click", (210, 120), {}) in fake_pyautogui.calls


def test_execute_actions_runs_each_in_order(fake_pyautogui: _FakePyautogui) -> None:
    actions = [
        {"type": "press", "key": "h", "intent": "TC"},
        {"type": "press", "key": "q", "intent": "queue"},
    ]
    results = _run(ex.execute_actions(actions))
    assert len(results) == 2
    assert all(r.success for r in results)
    press_keys = [c[1][0] for c in fake_pyautogui.calls if c[0] == "press"]
    assert press_keys == ["h", "q"]


# ---------------------------------------------------------------------------
# Villager-order ledger (T-531, F-38)
# ---------------------------------------------------------------------------


async def _refresh_known_hud() -> bool:
    ledger = ex.current_ledger()
    assert ledger.population is not None and ledger.resources is not None
    ex.observe_hud(
        *ledger.population,
        dict(ledger.resources),
        villagers=ledger.villagers,
        worker_counts=ledger.worker_counts,
    )
    return True


async def _refresh_while_the_hud_lags() -> bool:
    return True  # The view refreshed, but no HUD reading after the press came in.


def test_queue_villager_needs_no_hud_reading_after_selecting_the_tc(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex.observe_hud(10, 15, {"wood": 200, "food": 200}, villagers=3)

    ex.set_rescan_fn(_refresh_while_the_hud_lags)
    result = _run(ex.execute_action({"type": "queue_villager", "intent": "grow"}))
    assert result.success, result.detail


def test_queue_villager_reserves_then_confirms_order(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_hud(10, 15, {"wood": 200, "food": 200}, villagers=3)

    ex.set_rescan_fn(_refresh_known_hud)
    result = _run(ex.execute_action({"type": "queue_villager", "intent": "grow"}))
    assert result.success
    # Half of 200 food pays for 2.
    assert ex.villagers_ordered() == 5
    assert ex.ledger_policy_state().pending_villagers == 2
    assert ex._build_gates.reservations()["food"] == 100
    ex.observe_hud(10, 15, {"wood": 200, "food": 100}, villagers=3)
    assert ex.villagers_ordered() == 5
    press_keys = [c[1][0] for c in fake_pyautogui.calls if c[0] == "press"]
    assert press_keys == ["h", "q", "q"]


def test_villager_order_target_is_not_an_executor_cap(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_hud(10, 40, {"food": 200})

    ex.set_rescan_fn(_refresh_known_hud)
    ex._build_gates.villagers_ordered = 30
    result = _run(ex.execute_action({"type": "queue_villager", "intent": "grow"}))
    assert result.success
    assert [call[1][0] for call in fake_pyautogui.calls if call[0] == "press"] == ["h", "q", "q"]


def test_villager_order_is_allowed_past_feudal_preference(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_age("Feudal Age")
    ex.observe_hud(30, 45, {"wood": 200, "food": 200}, villagers=30)

    ex.set_rescan_fn(_refresh_known_hud)
    ex._build_gates.villagers_ordered = 30
    result = _run(ex.execute_action({"type": "queue_villager", "intent": "grow"}))
    assert result.success
    ex.observe_hud(32, 45, {"wood": 200, "food": 100}, villagers=32)
    ex._build_gates.villagers_ordered = 35
    result = _run(ex.execute_action({"type": "queue_villager", "intent": "grow"}))
    assert result.success


def test_villager_target_uncapped_past_the_age_map(fake_pyautogui: _FakePyautogui) -> None:
    # Castle+ has no order target — only the food gate applies.
    ex.observe_age("Castle Age")
    ex.observe_hud(40, 60, {"wood": 200, "food": 200})

    ex.set_rescan_fn(_refresh_known_hud)
    ex._build_gates.villagers_ordered = 50
    result = _run(ex.execute_action({"type": "queue_villager", "intent": "grow"}))
    assert result.success


def test_queue_villager_rejected_without_food(fake_pyautogui: _FakePyautogui) -> None:
    """A q press with < 50 food no-ops in-game — reject instead, so the ledger
    never counts an order the TC never received."""
    ex.observe_hud(10, 15, {"wood": 200, "food": 40})
    result = _run(ex.execute_action({"type": "queue_villager", "intent": "grow"}))
    assert not result.success and "food" in result.detail
    assert ex.villagers_ordered() == 0


def test_villagers_are_observed_separately_from_population(fake_pyautogui: _FakePyautogui) -> None:
    assert ex.villagers_ordered() == 0
    ex.observe_hud(4, 5, {"food": 200}, villagers=3)
    assert ex.villagers_ordered() == 3


# ---------------------------------------------------------------------------
# Stale-coordinate guard (T-525, F-33)
# ---------------------------------------------------------------------------


def test_raw_coords_click_after_camera_move_refused(fake_pyautogui: _FakePyautogui) -> None:
    """A literal-x/y click after a camera-moving press points at pre-jump
    terrain (run 8: villagers walked to random places) — refused, not clicked."""
    results = _run(
        ex.execute_actions(
            [
                {"type": "press", "key": ".", "intent": "select idle"},
                {"type": "right_click", "x": 500, "y": 500, "intent": "send"},
            ]
        )
    )
    assert results[0].success and not results[1].success
    assert "target_class" in results[1].detail  # teaches the fix
    assert all(c[0] != "rightClick" for c in fake_pyautogui.calls)


def test_targeted_click_after_camera_move_executes(fake_pyautogui: _FakePyautogui) -> None:
    ex._detected_entities = [{"id": "sheep_0", "class": "sheep", "center": (400, 300)}]

    async def fresh_frame() -> bool:
        return True

    ex.set_rescan_fn(fresh_frame)
    results = _run(
        ex.execute_actions(
            [
                {"type": "press", "key": ".", "rescan": True, "intent": "select idle"},
                {"type": "right_click", "target_class": "sheep", "intent": "send"},
            ]
        )
    )
    assert all(r.success for r in results)  # resolved from the (fresh) cache


def test_raw_coords_click_without_camera_move_executes(fake_pyautogui: _FakePyautogui) -> None:
    results = _run(ex.execute_actions([{"type": "click", "x": 500, "y": 500, "intent": "ui"}]))
    assert results[0].success


def test_resolve_coords_auto_placement_resolves_at_click_time(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ex, "default_build_placement", lambda _key="", *, menu="q": (321, 654))
    detail, coords = ex._resolve_coords({"auto_placement": True})
    assert (detail, coords) == ("", (321, 654))


def test_build_menu_steps_sequence() -> None:
    """Econ menu -> building key -> auto-placed click -> select TC (leave the UI
    clean so later keys can't land in a leaked menu — runs 6-7 built phantom
    outposts that way; escape here opened the game menu when nothing needed
    canceling, run 8 F-32)."""
    steps = ex.build_menu_steps("w", "build mill")
    assert [s["type"] for s in steps] == ["press", "press", "click", "press"]
    assert steps[1]["key"] == "w"  # building_key selects the structure
    assert steps[2]["auto_placement"] is True  # placement resolved at click time (F-33)
    assert "x" not in steps[2]  # no pre-computed spot survives the camera jump
    assert steps[3]["key"] == "h"  # UI-state hygiene without the game menu


def test_no_idle_build_aborts_when_fresh_detection_fails(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex.observe_hud(8, 10, {"wood": 200}, idle_present=False)
    ex.set_detected_entities(
        [{"id": "stale", "class": "villager", "center": (100, 200), "confidence": 0.9}]
    )

    async def unavailable() -> bool:
        return False

    ex.set_placement_refresh_fn(unavailable)
    result = _run(ex.execute_action({"type": "build", "building_key": "q", "intent": "house"}))
    assert (result.success, "click" in fake_pyautogui.names()) == (False, False)


def test_no_idle_build_rejects_low_confidence_worker_without_clicking(
    fake_pyautogui: _FakePyautogui,
) -> None:
    ex.observe_hud(8, 10, {"wood": 200}, idle_present=False)
    ex.set_detected_entities([{"id": "old", "class": "villager", "center": (100, 200)}])

    async def refresh() -> bool:
        ex.set_detected_entities(
            [
                {
                    "id": "weak",
                    "class": "villager",
                    "center": (100, 200),
                    "bbox": (90, 180, 110, 220),
                    "confidence": 0.27,
                }
            ]
        )
        return True

    ex.set_rescan_full_fn(refresh)
    result = _run(ex.execute_action({"type": "build", "building_key": "q", "intent": "house"}))
    assert not result.success
    assert fake_pyautogui.calls == [("press", ("h",), {})]  # A look at the base, no click.


# ---------------------------------------------------------------------------
# House settlement — the population cap, not the wood delta
# ---------------------------------------------------------------------------
#
# A house costs 25 wood against a 20-wood slack, so the whole wood margin is 5
# wood of an ESTIMATED income. Run 2026_08_21_2 built 6 houses (cap 5→15→20→25
# →30→35) while the wood test reported 9 confirmed and 21 missing. The cap moves
# by exactly 5 per completed house and OCR reads it every turn.


def _place_house(cap: int, population: int = 10) -> None:
    """Note one house against a HUD showing `population`/`cap`."""
    ex.observe_hud(population, cap, {"wood": 200})
    ex._note_pending_placement("q")


def test_a_cap_rise_confirms_a_house_even_when_wood_rose(
    fake_pyautogui: _FakePyautogui,
) -> None:
    """The exact case the wood test gets wrong: income hides the 25-wood spend."""
    _place_house(cap=20)
    ex.observe_hud(10, 25, {"wood": 400})  # cap +5, wood UP
    assert "house" in ex._build_gates.buildings_confirmed


def test_a_cap_rise_confirms_a_house_when_wood_is_unreadable(
    fake_pyautogui: _FakePyautogui,
) -> None:
    _place_house(cap=20)
    ex.observe_hud(10, 25, {}, known_resources=frozenset())
    assert "house" in ex._build_gates.buildings_confirmed


def test_an_unmoved_cap_leaves_the_house_uncertain(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    """Asserts the streak, not the absence of a confirmation: only a JUDGED
    miss sets it, so an entry stuck pending forever cannot pass this."""
    _place_house(cap=20)
    clock.advance(ex._HOUSE_SETTLE_SECONDS + 1)
    ex.observe_hud(10, 20, {"wood": 400})
    assert ex._build_gates.outcomes[-1].status == "uncertain"
    assert ex._build_gates.pending_placements


def test_a_house_waits_out_its_construction_time(fake_pyautogui: _FakePyautogui) -> None:
    """A house raises no cap until it finishes, so an unmoved cap is not a miss."""
    _place_house(cap=20)
    ex.observe_hud(10, 20, {"wood": 400})
    assert ex._build_gates.pending_placements  # still waiting, not judged


def test_fast_snapshots_do_not_expire_a_placement(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    """The grace is time, not a count of readings.

    Phase 3 runs perception on its own clock, so a house that used to see 5 HUD
    readings in ~65 s now sees dozens in the same span. Counting them judged
    every real build MISSING and the circuit breaker locked the class out.
    """
    _place_house(cap=20)
    for _ in range(50):
        clock.advance(0.5)
        # Cap unmoved and a partial drop gathering could explain: undecided every time.
        ex.observe_hud(10, 20, {"wood": 190})
    assert ex._build_gates.pending_placements  # 25 s of readings, still waiting
    clock.advance(ex._HOUSE_SETTLE_SECONDS)
    ex.observe_hud(10, 20, {"wood": 190})
    assert ex._build_gates.pending_placements  # unknown spend keeps duplicate protection
    assert ex._build_gates.outcomes[-1].status == "uncertain"


def test_a_cap_jump_leaves_the_unpaid_house_pending(
    fake_pyautogui: _FakePyautogui,
) -> None:
    """A +10 jump is 2 houses, not 3 — the cap analogue of F-17's two mills."""
    ex.observe_hud(10, 20, {"wood": 200})
    for _ in range(3):
        ex._note_pending_placement("q")
    ex.observe_hud(10, 30, {"wood": 200})  # cap +10
    assert len(ex._build_gates.pending_placements) == 1


def test_a_non_house_still_settles_on_wood(fake_pyautogui: _FakePyautogui) -> None:
    """The cap path is house-only; every other class keeps the wood delta."""
    _observe_wood(200)
    ex._note_pending_placement("w")  # mill, 100 wood
    _observe_wood(100)
    assert "mill" in ex._build_gates.building_purchases


def test_houses_are_not_suppressed_while_pop_capped(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    """A house is the only way out of a pop cap, so the pause is a deadlock —
    run 2026_08_21_2 sat at 35/35 for the last 10 minutes with houses blocked."""
    for _ in range(ex._MISSING_STREAK_LIMIT + 1):
        _place_house(cap=20, population=20)  # housed: 20/20
        clock.advance(ex._HOUSE_SETTLE_SECONDS + 1)
        ex.observe_hud(20, 20, {"wood": 400})
    # The streak proves the guard returned early — the misses were judged.
    assert ex._build_gates.missing_streaks.get("house", 0) == 0
    assert "house" not in ex._build_gates.suppressed_until


# ---------------------------------------------------------------------------
# Research — the feedback a raw press never had
# ---------------------------------------------------------------------------
#
# Run 2026_08_21_2 pressed the age-up key 10 times over 4 minutes with 3x the
# resources banked. Every press "succeeded" because a keystroke always lands;
# nothing could tell a working button from a greyed-out one.


def _research(tech: str, before: dict[str, int]) -> None:
    """Note one pending research against a HUD showing `before`."""
    ex.observe_hud(10, 30, before)
    ex._note_pending_research(tech, ex._TECHS[tech])


def test_a_matching_resource_drop_starts_age_research(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    _research("castle_age", {"food": 900, "gold": 300})
    ex.observe_hud(10, 30, {"food": 100, "gold": 100})
    assert "castle_age" not in ex._build_gates.researched
    assert "castle_age" in ex._build_gates.age_up_paid
    assert ex._build_gates.reservations().get("food", 0) == 0
    assert ex.research_rejection("castle_age") is not None
    clock.advance(ex._MIN_AGE_UP_SECONDS)
    ex.observe_age("Castle Age")
    assert "castle_age" in ex._build_gates.researched
    assert "castle_age" not in ex._build_gates.age_up_paid


def test_the_next_age_read_right_after_the_press_is_its_label(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    _research("castle_age", {"food": 900, "gold": 300})
    ex.observe_hud(10, 30, {"food": 100, "gold": 100})
    clock.advance(5)  # The HUD already names the Castle Age over its progress bar.
    ex.observe_age("Castle Age")
    assert "castle_age" not in ex._build_gates.researched


def test_no_resource_drop_keeps_research_uncertain(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    """The greyed-out button: resources kept RISING while the key was pressed."""
    _research("castle_age", {"food": 900, "gold": 300})
    clock.advance(ex._RESEARCH_SETTLE_SECONDS + 1)
    ex.observe_hud(10, 30, {"food": 2600, "gold": 900})
    assert ex._build_gates.outcomes[-1].status == "uncertain"
    assert ex._build_gates.pending_research


def test_an_unmoved_reading_waits_rather_than_failing(fake_pyautogui: _FakePyautogui) -> None:
    """Identical readings are stale OCR, not a refusal."""
    _research("loom", {"food": 500, "gold": 300})
    ex.observe_hud(10, 30, {"food": 500, "gold": 300})
    assert ex._build_gates.pending_research


def test_paid_economy_technology_is_not_fabricated_as_completed(
    fake_pyautogui: _FakePyautogui,
) -> None:
    _research("loom", {"food": 500, "gold": 300})
    ex.observe_hud(10, 30, {"food": 500, "gold": 250})
    assert "loom" in ex._build_gates.research_purchases
    assert "loom" not in ex._build_gates.researched
    assert ex.research_rejection("loom") is not None


def test_an_uncertain_research_is_refused_next_time(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    """The whole point: one failure, then a reason — not 10 blind retries."""
    _research("castle_age", {"food": 900, "gold": 300})
    clock.advance(ex._RESEARCH_SETTLE_SECONDS + 1)
    ex.observe_hud(10, 30, {"food": 2600, "gold": 900})
    reason = ex.research_rejection("castle_age")
    assert reason is not None and "awaiting HUD settlement" in reason


def test_a_blocked_research_becomes_retryable(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    """The block must expire. castle_age fails for want of 2 Feudal buildings;
    once the agent builds them, a permanent refusal is the same deadlock one
    level up."""
    ex.observe_hud(10, 30, {"food": 2600, "gold": 900})
    ex._build_gates.research_blocked_until["castle_age"] = ex._now() + ex._MISSING_SUPPRESS_SECONDS
    clock.advance(ex._MISSING_SUPPRESS_SECONDS + 1)
    ex.observe_age("Feudal Age")
    ex.record_confirmed_buildings(["blacksmith", "market"])
    assert ex.research_rejection("castle_age") is None


def test_a_half_updated_reading_stays_undecided(fake_pyautogui: _FakePyautogui) -> None:
    """Food fell by the full 800, gold's reading has not caught up. The age-up
    was paid for — reporting it missing here blocked it for the whole game."""
    _research("castle_age", {"food": 900, "gold": 300})
    ex.observe_hud(10, 30, {"food": 100, "gold": 300})
    assert ex._build_gates.pending_research


def test_a_pending_research_is_not_re_pressed(fake_pyautogui: _FakePyautogui) -> None:
    _research("castle_age", {"food": 900, "gold": 300})
    reason = ex.research_rejection("castle_age")
    assert reason is not None and "awaiting HUD settlement" in reason


def test_an_unaffordable_research_is_refused(fake_pyautogui: _FakePyautogui) -> None:
    ex.observe_hud(10, 30, {"food": 100, "gold": 10})
    reason = ex.research_rejection("castle_age")
    assert reason is not None and "costs 800 food" in reason


def test_research_steps_go_to_the_building_then_press_its_key(
    fake_pyautogui: _FakePyautogui,
) -> None:
    """Ctrl-Z goes to the Lumber Camp; `q` is the upgrade slot in its panel."""
    steps = ex.research_steps("double_bit_axe", "faster wood")
    assert [(s["key"], s.get("modifiers", [])) for s in steps] == [("z", ["ctrl"]), ("q", [])]


# ---------------------------------------------------------------------------
# Build menus — the same placement machinery for economic and military
# ---------------------------------------------------------------------------


def test_the_military_menu_opens_before_its_building_key(
    fake_pyautogui: _FakePyautogui,
) -> None:
    """Barracks is w→q. Without the menu the same `q` would build a House."""
    steps = ex.build_menu_steps("q", "barracks", menu=ex.MILITARY_MENU)
    assert [s.get("key") for s in steps[:2]] == ["w", "q"]


def test_the_econ_menu_stays_the_default(fake_pyautogui: _FakePyautogui) -> None:
    steps = ex.build_menu_steps("w", "mill")
    assert [s.get("key") for s in steps[:2]] == ["q", "w"]


def test_the_same_key_means_different_buildings_per_menu() -> None:
    assert ex.building_class("q", "w") == "mill"
    assert ex.building_class("w", "w") == "archery_range"


@pytest.mark.parametrize("cls", ["market", "barracks", "archery_range", "stable"])
def test_every_placeable_building_can_become_gate_evidence(cls: str) -> None:
    """A class the agent can place but cannot PROVE can never count toward the
    Castle Age's two-building requirement. The gate set was econ-only before."""
    assert cls in ex.GATE_BUILDING_CLASSES


def test_a_building_the_agent_cannot_place_is_still_filtered() -> None:
    """The set is evidence the agent generated itself, not anything detected."""
    assert "wonder" not in ex.GATE_BUILDING_CLASSES


def test_the_first_town_center_is_no_unverified_sighting(
    fake_pyautogui: _FakePyautogui,
) -> None:
    for _ in range(5):
        ex.record_building_sightings(["town_center"])
    assert ex.sighted_buildings() == frozenset()


# ---------------------------------------------------------------------------
# Hotkey drift — the doc the LLM reads vs the keys the executor presses
# ---------------------------------------------------------------------------
# `hotkeys.md` was wrong about Wheelbarrow and nothing caught it; run
# 2026_08_22_1 paid 15 failed researches for the gap.


def _hotkeys_md() -> str:
    return (_PROMPTS / "hotkeys.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", sorted(ex._TECHS))
def test_hotkeys_doc_matches_the_tech_table(name: str) -> None:
    """Every _TECHS row must appear in the doc with the same keys."""
    tech = ex._TECHS[name]
    goto = f"Ctrl-{tech.goto_key.upper()}" if tech.goto_modifiers else tech.goto_key.upper()
    rows = [line for line in _hotkeys_md().splitlines() if line.startswith(f"| {name} |")]
    assert rows, f"hotkeys.md has no row for {name}"
    assert f"| {goto} |" in rows[0]
    assert f"| {tech.research_key.upper()} |" in rows[0]


@pytest.mark.parametrize("name", sorted(ex._TECHS))
def test_hotkeys_doc_gives_the_catalog_price(name: str) -> None:
    """A row's cost, and its age where the table has one, are the catalog's."""
    spec = RESEARCH[name]
    price = " + ".join(f"{amount} {kind}" for kind, amount in spec.cost)
    cells = [cell.strip() for cell in _hotkeys_row(name).strip("|").split("|")]
    expected = [price or "read from its help panel"]
    if len(cells) == 6:
        expected.append(spec.age)
    assert cells[4:] == expected


def _hotkeys_row(name: str) -> str:
    return next(line for line in _hotkeys_md().splitlines() if line.startswith(f"| {name} |"))


@pytest.mark.parametrize("name", sorted(ex._TECHS))
def test_every_tech_names_the_building_it_needs(name: str) -> None:
    """A goto with nothing to select sends the research key to whatever was
    selected before — the silent failure this table exists to prevent."""
    tech = ex._TECHS[name]
    assert tech.requires == "" or tech.requires in ex.GATE_BUILDING_CLASSES


# ---------------------------------------------------------------------------
# Wood already committed to a pending placement
# ---------------------------------------------------------------------------
# The HUD reading refreshes once per turn. Run 2026_08_22_2 had 125 wood, placed
# a lumber camp and then a mill against the same reading, and could pay for one.


def test_a_pending_placement_reserves_its_wood(fake_pyautogui: _FakePyautogui) -> None:
    """The exact sequence from 23:43:55 to 23:44:26: camp pending, mill asked."""
    ex.observe_hud(10, 20, {"wood": 125})
    ex._note_pending_placement("r")  # lumber camp, 100 wood
    reason = ex.build_rejection("w")  # mill, 100 wood
    assert reason is not None and "only 25 is uncommitted" in reason


def test_wood_is_free_again_once_the_placement_settles(
    fake_pyautogui: _FakePyautogui, clock: _Clock
) -> None:
    """The reservation cannot outlive the placement that made it."""
    ex.observe_hud(10, 20, {"wood": 125})
    ex._note_pending_placement("r")
    clock.advance(ex._PLACEMENT_SETTLE_SECONDS + 1)
    ex.observe_hud(10, 20, {"wood": 25})  # the camp was bought
    assert not ex._build_gates.pending_placements  # precondition: it settled
    ex.observe_hud(10, 20, {"wood": 125})
    assert ex.build_rejection("w") is None


def test_nothing_pending_leaves_the_old_message(fake_pyautogui: _FakePyautogui) -> None:
    """With no commitments the reason must not mention them."""
    ex.observe_hud(10, 20, {"wood": 30})
    reason = ex.build_rejection("w")
    assert reason == "mill unavailable: costs 100 wood, you have 30"


def test_a_spot_inside_a_large_forest_box_is_not_open_ground(
    fake_pyautogui: _FakePyautogui,
) -> None:
    # The detector boxes a whole forest as one "tree"; its centre is far from the
    # spot, but the spot is inside the box.
    forest = {
        "id": "tree_0",
        "class": "tree",
        "bbox": (0, 0, 1000, 600),
        "center": (500, 300),
        "confidence": 0.9,
    }
    ex.set_detected_entities([forest])
    assert ex._clutter_score((900, 550)) == ex._BLOCKED_CLUTTER  # Inside, far from the centre.
    assert ex._clutter_score((1100, 550)) == 1  # 100 px from the edge: crowded, not blocked.
    assert ex._clutter_score((1300, 550)) == 0  # Open ground.


def _ground_jpeg(dark: tuple[int, int, int, int] | None) -> bytes:
    """A fogged-ground frame (luma 100), with an optional black unexplored box."""
    import io

    from PIL import Image, ImageDraw

    width, height = ex._DEFAULT_SCREEN
    image = Image.new("RGB", (width, height), (100, 100, 100))
    if dark is not None:
        ImageDraw.Draw(image).rectangle(dark, fill=(30, 30, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def test_unexplored_ground_is_never_a_building_spot(fake_pyautogui: _FakePyautogui) -> None:
    # Live, a mill was placed in black unexplored ground and refused.
    anchor = (1500, 800)
    ex.set_detected_entities([])
    everywhere = ex._open_ground_candidates(anchor)
    ex.set_ground_frame(_ground_jpeg(dark=(1500, 0, 3024, 1672)))  # The east is black.
    try:
        explored = ex._open_ground_candidates(anchor)
    finally:
        ex.clear_detected_entities()
    assert explored
    assert all(x < 1500 - 50 for x, _ in explored)
    assert len(explored) < len(everywhere)


def test_without_a_frame_every_spot_counts_as_explored(fake_pyautogui: _FakePyautogui) -> None:
    ex.clear_detected_entities()
    assert ex._explored((2000, 800))


def test_fogged_ground_counts_as_explored(fake_pyautogui: _FakePyautogui) -> None:
    ex.set_ground_frame(_ground_jpeg(dark=None))
    try:
        assert ex._explored((2000, 800))
    finally:
        ex.clear_detected_entities()


def test_an_unreadable_frame_filters_nothing(fake_pyautogui: _FakePyautogui) -> None:
    ex.set_ground_frame(b"not a jpeg")
    try:
        assert ex._explored((2000, 800))
    finally:
        ex.clear_detected_entities()


def test_a_build_with_no_ground_to_place_on_closes_the_build_menu(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(4, 5, {"wood": 200})
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    monkeypatch.setattr(ex, "default_build_placement", lambda _key="", *, menu="q": None)

    async def refreshed() -> bool:
        ledger = ex.current_ledger()
        ex.observe_hud(4, 5, {"wood": 200})
        ledger.spatial_valid = True
        return True

    ex.set_rescan_fn(_publishing_refresh(refreshed))
    ex.set_rescan_full_fn(_publishing_refresh(refreshed))
    result = _run(ex.execute_action({"type": "build", "building_key": "q", "intent": "house"}))
    presses = [call[1][0] for call in fake_pyautogui.calls if call[0] == "press"]
    assert (result.success, presses) == (False, [".", "q", "q", "h"]), result.detail


def test_a_build_the_preview_refuses_everywhere_clicks_nothing_and_is_not_a_refusal(
    fake_pyautogui: _FakePyautogui, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.observe_hud(4, 5, {"wood": 200})
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    monkeypatch.setattr(ex, "placement_candidates", lambda _key, *, menu="q": [(900, 700)])

    async def refreshed() -> bool:
        ex.observe_hud(4, 5, {"wood": 200})
        ex.current_ledger().spatial_valid = True
        return True

    async def all_red(_after: float) -> np.ndarray:
        width, height = ex._window_size()
        pixels = np.zeros((height, width, 3), dtype=np.uint8)
        if fake_pyautogui.calls[-1][1] == (900, 700):  # Hovering the spot, not the panel.
            pixels[500:760, 750:1050] = (210, 40, 40)
        return pixels

    ex.set_rescan_fn(_publishing_refresh(refreshed))
    ex.set_rescan_full_fn(_publishing_refresh(refreshed))
    ex.set_preview_capture_fn(all_red)
    result = _run(ex.execute_action({"type": "build", "building_key": "q", "intent": "house"}))
    clicked_map = any(name in ("click", "mouseDown") for name, *_ in fake_pyautogui.calls)
    outcome = (result.success, clicked_map, ex._build_gates.missing_streaks.get("house", 0))
    assert outcome == (False, False, 0), result.detail
