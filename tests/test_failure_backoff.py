"""An action that keeps failing is held back for longer each time."""

from __future__ import annotations

from gameplay_agent import executor as ex


def _fail(ledger: ex.ActionLedger, action: str = "assign_gold") -> None:
    ledger.hold_after_failure(action)


def _held_for(ledger: ex.ActionLedger, action: str = "assign_gold") -> float:
    now = ex._now()
    return ledger.retry_after.get(action, now) - now


def test_a_failed_action_is_held_back(ledger: ex.ActionLedger) -> None:
    _fail(ledger)
    assert _held_for(ledger) == 5.0


def test_the_second_failure_in_a_row_doubles_the_hold(ledger: ex.ActionLedger) -> None:
    for _ in range(2):
        _fail(ledger)
    assert _held_for(ledger) == 10.0


def test_the_third_failure_in_a_row_makes_the_action_rest(ledger: ex.ActionLedger) -> None:
    for _ in range(3):
        _fail(ledger)
    assert _held_for(ledger) == 60.0
    assert ex.ledger_policy_state(ledger).resting_actions == {"assign_gold"}


def test_an_action_gets_another_try_after_its_rest(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    """On 2026-12-29 the camp for a new mine rested for 31 minutes, until the end."""
    for _ in range(3):
        _fail(ledger)
    clock[0] += 60.0
    assert not ex.ledger_policy_state(ledger).resting_actions


def test_an_action_that_fails_after_its_rest_rests_for_longer(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    for _ in range(3):
        _fail(ledger)
    clock[0] += 60.0
    _fail(ledger)
    clock[0] += 119.0
    assert ex.ledger_policy_state(ledger).resting_actions == {"assign_gold"}


def test_a_success_ends_the_rest(ledger: ex.ActionLedger) -> None:
    for _ in range(3):
        _fail(ledger)
    ledger.forget_failures("assign_gold")
    assert not ex.ledger_policy_state(ledger).resting_actions


def test_the_rest_doubles_up_to_4_minutes(ledger: ex.ActionLedger) -> None:
    for _ in range(4):
        _fail(ledger)
    assert _held_for(ledger) == 120.0
    for _ in range(6):
        _fail(ledger)
    assert _held_for(ledger) == 240.0


def test_a_hold_is_never_longer_than_the_limit_given(ledger: ex.ActionLedger) -> None:
    for _ in range(5):
        ledger.hold_after_failure("build_house", 15.0)
    assert _held_for(ledger, "build_house") == 15.0


def test_a_success_starts_the_count_again(ledger: ex.ActionLedger, clock: list[float]) -> None:
    _fail(ledger)
    _fail(ledger)
    clock[0] += 60.0
    ledger.forget_failures("assign_gold")
    _fail(ledger)
    assert _held_for(ledger) == 5.0


def test_a_longer_hold_the_handler_set_is_kept(ledger: ex.ActionLedger) -> None:
    ledger.defer_action("assign_gold", 30.0, "no target in view")
    _fail(ledger)
    assert _held_for(ledger) == 30.0


def test_other_actions_are_not_held(ledger: ex.ActionLedger) -> None:
    _fail(ledger)
    assert "assign_wood" not in ledger.retry_after


def test_the_units_of_one_failed_order_do_not_hold_their_action(ledger: ex.ActionLedger) -> None:
    for _ in range(5):
        ledger.record_outcome(
            ex.ActionOutcome(ledger.new_operation_id(), "train_knight", "failed", "unpaid")
        )
    assert "train_knight" not in ledger.retry_after
