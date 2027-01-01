"""Regressions for economic effects that input acceptance cannot establish."""

from __future__ import annotations

import asyncio

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.memory import AgentMemory
from gameplay_agent.policy.candidates import feasible_candidates
from gameplay_agent.policy.controller import AgentController


@pytest.fixture
def ledger() -> ex.ActionLedger:
    value = ex.ActionLedger()
    token = ex.bind_ledger(value)
    try:
        yield value
    finally:
        ex.unbind_ledger(token)


def test_purchase_and_villager_delivery_in_same_observation(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(4, 5, {"food": 200}, villagers=3)
    pending = ex._note_pending_training("villager")
    assert pending is not None
    ledger.note_input()

    # A 20-food net fall includes a 50-food purchase and 30 food gathered.
    ex.observe_hud(5, 5, {"food": 180}, villagers=4, input_revision=ledger.input_revision)

    assert ledger.pending_training == []
    assert ledger.queued_training == []
    assert ledger.food_gathered == 30
    assert ledger.villagers_ordered == 4
    assert [
        outcome.status
        for outcome in ledger.outcomes
        if outcome.operation_id == pending.operation_id
    ] == ["pending", "purchased", "confirmed"]


def test_partial_net_drop_without_delivery_is_pending_then_uncertain(
    ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [100.0]
    monkeypatch.setattr(ex, "_now", lambda: clock[0])
    ex.observe_hud(4, 5, {"food": 200}, villagers=3)
    pending = ex._note_pending_training("villager")
    assert pending is not None
    ledger.note_input()
    ex.observe_hud(4, 5, {"food": 180}, villagers=3, input_revision=ledger.input_revision)
    assert ledger.pending_training == [pending]
    assert ledger.reservations()["food"] == 50
    assert ledger.food_gathered == 0

    clock[0] += ex._RESEARCH_SETTLE_SECONDS + 1
    ex.observe_hud(4, 5, {"food": 180}, villagers=3, input_revision=ledger.input_revision)
    assert ledger.pending_training == [pending]
    assert pending.operation_id in ledger.uncertain_operations
    memory = AgentMemory()
    memory.action_ledger = ledger
    metrics = memory.get_metrics_snapshot()
    assert metrics["score_valid"] is False
    assert metrics["action_success_rate"] == 0.0


def test_run_end_marks_unsettled_purchase_unverifiable(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(4, 5, {"food": 200}, villagers=3)
    pending = ex._note_pending_training("villager")
    assert pending is not None
    ledger.note_input()

    ledger.finalize_unverified()

    assert ledger.pending_training == [pending]
    assert pending.operation_id in ledger.uncertain_operations
    memory = AgentMemory()
    memory.action_ledger = ledger
    assert memory.get_metrics_snapshot()["unverifiable_action_ids"] == [pending.operation_id]
    ledger.finalize_unverified()  # finalization is idempotent
    assert sum(outcome.status == "uncertain" for outcome in ledger.outcomes) == 1


def test_failed_named_action_counts_as_attempt_not_success(ledger: ex.ActionLedger) -> None:
    ledger.record_outcome(
        ex.ActionOutcome(ledger.new_operation_id(), "queue_villager", "failed", "TC not selected")
    )
    memory = AgentMemory()
    memory.action_ledger = ledger
    metrics = memory.get_metrics_snapshot()
    assert metrics["executed_actions"] == 1
    assert metrics["successful_actions"] == 0
    assert metrics["action_success_rate"] == 0.0


def test_navigation_requires_new_hud_baseline_before_spending(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, villagers=3)
    ledger.note_input()  # navigation happened; pre-navigation HUD is stale
    assert ex._note_pending_training("villager") is None
    assert ex._note_pending_placement("q") is None
    ex.observe_hud(4, 5, {"food": 200, "wood": 200}, villagers=3)
    assert ex._note_pending_training("villager") is not None


def test_a_view_key_keeps_the_hud_baseline(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(4, 5, {"food": 200}, villagers=3)
    ledger.note_view_key()  # `h` selects the Town Center and spends nothing.
    assert ex._note_pending_training("villager") is not None


def test_a_view_key_does_not_hide_an_earlier_spend(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(4, 5, {"food": 200}, villagers=3)
    ledger.note_input()
    ledger.note_view_key()
    assert ex._note_pending_training("villager") is None


def test_military_population_does_not_deliver_villager(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(4, 10, {"food": 200}, villagers=3)
    pending = ex._note_pending_training("villager")
    assert pending is not None
    ledger.note_input()
    ex.observe_hud(5, 10, {"food": 150}, villagers=3, input_revision=ledger.input_revision)
    assert len(ledger.queued_training) == 1
    assert pending.operation_id not in ledger.confirmed_economic_ids


def test_population_growth_reconciles_villager_when_count_is_unreadable(
    ledger: ex.ActionLedger,
) -> None:
    """A paid TC queue must not block production forever after HUD OCR drops out."""
    ex.observe_hud(5, 10, {"food": 150}, villagers=4)
    pending = ex._note_pending_training("villager")
    assert pending is not None
    ledger.note_input()
    ex.observe_hud(5, 10, {"food": 100}, villagers=4, input_revision=ledger.input_revision)

    ex.observe_hud(6, 10, {"food": 100}, villagers=None, input_revision=ledger.input_revision)

    assert ex.ledger_policy_state().pending_villagers == 0
    assert pending.operation_id in ledger.confirmed_economic_ids


def test_reconciled_delivery_restores_actor_tc_obligation(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(5, 10, {"food": 150}, villagers=4)
    pending = ex._note_pending_training("villager")
    assert pending is not None
    ledger.note_input()
    ex.observe_hud(5, 10, {"food": 100}, villagers=4, input_revision=ledger.input_revision)
    ex.observe_hud(6, 10, {"food": 100}, villagers=None, input_revision=ledger.input_revision)

    state = ex.ledger_policy_state()
    candidates = feasible_candidates(state)
    controller = AgentController()
    controller.overdue(state, candidates, None, now=state.captured_at)
    due = controller.overdue(state, candidates, None, now=state.captured_at + 5.1)

    assert due is not None
    assert due.id == "queue_villager"


def test_unreadable_villager_count_does_not_claim_competing_military_delivery(
    ledger: ex.ActionLedger,
) -> None:
    ex.observe_hud(10, 20, {"food": 200}, villagers=9)
    pending = ex._note_pending_training("villager")
    assert pending is not None
    ledger.note_input()
    ex.observe_hud(10, 20, {"food": 150}, villagers=9, input_revision=ledger.input_revision)
    ledger.queued_training.append(ex._QueuedTraining("militia", ledger.new_operation_id()))

    ex.observe_hud(11, 20, {"food": 150}, villagers=None, input_revision=ledger.input_revision)

    assert ex.ledger_policy_state().pending_villagers == 1
    assert pending.operation_id not in ledger.confirmed_economic_ids


def test_walking_worker_is_not_a_confirmed_assignment(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(
        4,
        5,
        {"food": 200},
        villagers=3,
        worker_counts={"food": 0},
        idle_present=True,
        idle_count=1,
    )
    ledger.note_input()
    pending = ex._PendingAssignment(
        operation_id=ledger.new_operation_id(),
        resource="food",
        target_id="sheep",
        idle_count_before=1,
        workers_before=0,
        noted_at_snapshot=ledger.snapshot_count,
        command_revision=ledger.input_revision,
        settle_deadline=ex._now() + 12,
    )
    ledger.pending_assignment = pending
    ledger.record_outcome(
        ex.ActionOutcome(pending.operation_id, "assign_food", "pending", "issued")
    )
    ex.observe_hud(
        4,
        5,
        {"food": 200},
        villagers=3,
        worker_counts={"food": 0},
        idle_present=False,
        idle_count=0,
        input_revision=ledger.input_revision,
    )
    assert ledger.pending_assignment is pending
    ledger.note_input()  # unrelated TC input cannot erase this assignment
    ex.observe_hud(
        4,
        5,
        {"food": 200},
        villagers=3,
        worker_counts={"food": 1},
        idle_present=False,
        idle_count=0,
        input_revision=ledger.input_revision,
    )
    assert ledger.pending_assignment is None
    assert pending.operation_id in ledger.confirmed_economic_ids


def test_interrupted_uncertain_assignment_releases_dispatch_slot_at_deadline(
    ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    instant = 1000.0
    monkeypatch.setattr(ex, "_now", lambda: instant)
    ex.observe_hud(4, 5, {"food": 200}, idle_present=True, worker_counts={"food": 0})
    ledger.note_input()
    pending = ex._PendingAssignment(
        operation_id=ledger.new_operation_id(),
        resource="food",
        target_id="sheep",
        idle_count_before=1,
        workers_before=0,
        noted_at_snapshot=ledger.snapshot_count,
        command_revision=ledger.input_revision,
        settle_deadline=instant + 12,
    )
    ledger.pending_assignment = pending
    ledger.record_outcome(
        ex.ActionOutcome(pending.operation_id, "assign_food", "uncertain", "click interrupted")
    )
    instant += 13
    ex.observe_hud(4, 5, {"food": 200}, idle_present=True, worker_counts={"food": 0})
    assert ledger.pending_assignment is None
    assert pending.operation_id in ledger.uncertain_operations
    assert "assign_food" in ex.ledger_policy_state().suppressed_actions


@pytest.mark.parametrize(
    ("food_workers", "idle", "held_back"),
    [(0, 2, True), (1, 2, False), (0, 1, False)],
    ids=["nothing changed", "a worker more, another one idle", "one idle less, no worker more"],
)
def test_half_of_the_evidence_holds_no_resource_back(
    ledger: ex.ActionLedger,
    monkeypatch: pytest.MonkeyPatch,
    food_workers: int,
    idle: int,
    held_back: bool,
) -> None:
    """71 of the 123 orders that were never confirmed looked like this in 5 games."""
    instant = 1000.0
    monkeypatch.setattr(ex, "_now", lambda: instant)
    ex.observe_hud(4, 5, {"food": 200}, idle_present=True, idle_count=2, worker_counts={"food": 0})
    ledger.note_input()
    ledger.pending_assignment = ex._PendingAssignment(
        operation_id=ledger.new_operation_id(),
        resource="food",
        target_id="sheep",
        idle_count_before=2,
        workers_before=0,
        noted_at_snapshot=ledger.snapshot_count,
        command_revision=ledger.input_revision,
        settle_deadline=instant + ex._ASSIGNMENT_SETTLE_SECONDS,
    )
    instant += ex._ASSIGNMENT_SETTLE_SECONDS + 1
    ex.observe_hud(
        4,
        5,
        {"food": 200},
        idle_present=True,
        idle_count=idle,
        worker_counts={"food": food_workers},
        input_revision=ledger.input_revision,
    )
    assert ("assign_food" in ex.ledger_policy_state().suppressed_actions) is held_back


@pytest.mark.parametrize(
    ("wood_after", "confirmed"), [(4, True), (5, False)], ids=["left_wood", "wood_unchanged"]
)
def test_a_moved_worker_is_confirmed_once_it_leaves_its_old_resource(
    ledger: ex.ActionLedger, wood_after: int, confirmed: bool
) -> None:
    # Unchanged wood means the gold worker came from somewhere else, such as the idle.
    before = {"food": 3, "wood": 5, "gold": 0, "stone": 0}
    ex.observe_hud(10, 15, {"food": 200}, worker_counts=before, idle_present=False)
    ledger.note_input()
    pending = ex._PendingAssignment(
        operation_id=ledger.new_operation_id(),
        resource="gold",
        target_id="mine",
        idle_count_before=0,
        workers_before=0,
        noted_at_snapshot=ledger.snapshot_count,
        command_revision=ledger.input_revision,
        settle_deadline=ex._now() + 12,
        source="wood",
        source_workers_before=5,
    )
    ledger.pending_assignment = pending
    after = {**before, "wood": wood_after, "gold": 1}
    ex.observe_hud(
        10,
        15,
        {"food": 200},
        worker_counts=after,
        idle_present=False,
        input_revision=ledger.input_revision,
    )
    assert (pending.operation_id in ledger.confirmed_economic_ids) is confirmed


def test_unverified_tc_selection_never_presses_purchase_key(
    ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    pressed: list[str] = []

    class Input:
        def press(self, key: str) -> None:
            pressed.append(key)

        def moveTo(self, *_args: object) -> None:
            pass

    async def refresh() -> bool:
        return True  # refresh arrived but could not read the selected panel

    monkeypatch.setattr(ex, "pyautogui", Input())
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: None)
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    monkeypatch.setattr(ex.config, "action_delay", 0.0)
    ex.set_rescan_fn(refresh)
    ex.observe_hud(4, 5, {"food": 200}, villagers=3)
    result = asyncio.run(ex.execute_action({"type": "queue_villager", "intent": "grow"}))
    assert not result.success
    assert "selection unverified" in result.detail
    assert pressed == ["h"]
    assert not ledger.pending_training


def test_intent_text_cannot_retarget_coordinates(
    ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    clicked: list[tuple[int, int]] = []

    class Input:
        def rightClick(self, x: int, y: int) -> None:
            clicked.append((x, y))

    monkeypatch.setattr(ex, "pyautogui", Input())
    monkeypatch.setattr(ex, "get_game_window_rect", lambda: (0, 0, 1920, 1080))
    ex.set_detected_entities([{"id": "sheep", "class": "sheep", "center": (900, 600)}])
    result = asyncio.run(ex._handle_right_click({"x": 700, "y": 600}, "move to sheep"))
    assert result.success
    assert clicked == [(700, 600)]


def test_bound_target_movement_aborts_click(ledger: ex.ActionLedger) -> None:
    ex.set_detected_entities(
        [{"id": "sheep", "class": "sheep", "center": (905, 600), "bbox": (885, 580, 925, 620)}]
    )
    error, point = ex._resolve_coords(
        {
            "target_id": "sheep",
            "expected_class": "sheep",
            "expected_coords": (900, 600),
            "spatial_revision": ledger.input_revision,
        }
    )
    assert "moved" in error
    assert point is None


def test_population_growth_proves_an_order_the_food_reading_cannot(
    ledger: ex.ActionLedger,
) -> None:
    """Game 2: gathering hid the 50-food spend and the villager digit misread, so
    the order stayed pending and no villager was queued for two minutes."""
    ex.observe_hud(10, 15, {"food": 113}, villagers=9)
    pending = ex._note_pending_training("villager")
    assert pending is not None
    ledger.note_input()
    ex.observe_hud(10, 15, {"food": 133}, villagers=9, input_revision=ledger.input_revision)
    assert ledger.pending_training == [pending]

    ex.observe_hud(11, 15, {"food": 189}, villagers=None, input_revision=ledger.input_revision)

    assert ledger.pending_training == []
    assert ex.ledger_policy_state().pending_villagers == 0
    assert pending.operation_id in ledger.confirmed_economic_ids


def test_an_unproven_training_order_is_dropped_after_its_grace(
    ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [100.0]
    monkeypatch.setattr(ex, "_now", lambda: clock[0])
    ex.observe_hud(4, 10, {"food": 200}, villagers=3)
    pending = ex._note_pending_training("villager")
    assert pending is not None
    ledger.note_input()

    clock[0] += ex._RESEARCH_SETTLE_SECONDS + 1
    ex.observe_hud(4, 10, {"food": 230}, villagers=None, input_revision=ledger.input_revision)
    assert ledger.pending_training == [pending]
    assert pending.operation_id in ledger.uncertain_operations

    clock[0] += ex._TRAINING_ABANDON_SECONDS
    ex.observe_hud(4, 10, {"food": 260}, villagers=None, input_revision=ledger.input_revision)
    assert ledger.pending_training == []
    assert ex.ledger_policy_state().pending_villagers == 0
    assert ledger.reservations().get("food", 0) == 0
    assert sum(outcome.operation_id == pending.operation_id for outcome in ledger.outcomes) == 2


def test_rising_food_is_progress_while_a_spend_is_unsettled(
    ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [100.0]
    monkeypatch.setattr(ex, "_now", lambda: clock[0])
    ex.observe_hud(4, 10, {"food": 200}, villagers=3)
    pending = ex._note_pending_training("villager")
    assert pending is not None
    ledger.note_input()

    clock[0] += ex._STALL_SECONDS
    ex.observe_hud(4, 10, {"food": 210}, villagers=3, input_revision=ledger.input_revision)
    assert ledger.food_progress_at == clock[0]
    assert ex.ledger_policy_state().food_stalled is False

    clock[0] += ex._STALL_SECONDS
    ex.observe_hud(4, 10, {"food": 205}, villagers=3, input_revision=ledger.input_revision)
    assert ex.ledger_policy_state().food_stalled is True


def _placed_house(ledger: ex.ActionLedger) -> ex._PendingPlacement:
    ex.observe_hud(5, 5, {"wood": 120}, villagers=4)
    pending = ex._note_pending_placement("q", point=(900, 600))
    assert pending is not None
    ledger.note_input()
    return pending


def test_a_placement_whose_wood_never_falls_is_refused_within_seconds(
    ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Game 2: two placements the game refused blocked a house for 90 s at 5/5."""
    clock = [100.0]
    monkeypatch.setattr(ex, "_now", lambda: clock[0])
    pending = _placed_house(ledger)
    for wood in (120, 124, 128):
        clock[0] += 2.5
        ex.observe_hud(5, 5, {"wood": wood}, villagers=4, input_revision=ledger.input_revision)
    assert ledger.pending_placements == []
    assert [o.status for o in ledger.outcomes if o.operation_id == pending.operation_id] == [
        "pending",
        "failed",
    ]
    assert "build_house" not in ex.ledger_policy_state().pending_actions


def test_a_partial_wood_drop_is_not_judged_refused(
    ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [100.0]
    monkeypatch.setattr(ex, "_now", lambda: clock[0])
    pending = _placed_house(ledger)
    for wood in (110, 115, 118):  # Gathering hid part of the 25-wood payment.
        clock[0] += 2.5
        ex.observe_hud(5, 5, {"wood": wood}, villagers=4, input_revision=ledger.input_revision)
    assert [p.operation_id for p in ledger.pending_placements] == [pending.operation_id]


def test_wood_rising_faster_than_the_cost_is_not_judged_refused(
    ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Game 10: 14 lumberjacks hid two 25-wood house payments; both houses stood."""
    clock = [100.0]
    monkeypatch.setattr(ex, "_now", lambda: clock[0])
    pending = _placed_house(ledger)
    for wood in (121, 140, 160):  # Never below the 120 before the click.
        clock[0] += 2.5
        ex.observe_hud(5, 5, {"wood": wood}, villagers=4, input_revision=ledger.input_revision)
    assert [p.operation_id for p in ledger.pending_placements] == [pending.operation_id]


def test_refused_ground_is_tried_last(
    ledger: ex.ActionLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex.set_detected_entities(
        [{"id": "tc", "class": "town_center", "bbox": (500, 400, 700, 600), "center": (600, 500)}]
    )
    monkeypatch.setattr(ex, "_explored", lambda _point: True)
    first = ex._open_ground_candidates((600, 500))[0]
    ledger.refused_ground.append(ex.RefusedGround((first[0] - 600, first[1] - 500), ex._now()))
    candidates = ex._open_ground_candidates((600, 500))
    assert candidates[0] != first
    assert candidates[-1] == first
    ex.clear_detected_entities()


def test_a_reading_without_the_age_keeps_the_last_age(ledger: ex.ActionLedger) -> None:
    ex.observe_age("Dark Age")
    ex.observe_age(None)  # The age is read on one HUD pass in five.
    assert ledger.age_known
