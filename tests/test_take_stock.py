"""An agent that joins a running game learns which buildings stand from their keys."""

from __future__ import annotations

import asyncio

import pytest
from gameplay_agent import executor as ex

_STANDING = {"b": "barracks", "l": "stable"}


@pytest.fixture
def pressed(monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger) -> list[str]:
    """The keys pressed in a game where only `_STANDING` answers its key."""
    keys: list[str] = []

    async def press(action: dict[str, object]) -> ex.ActionResult:
        key = str(action["key"])
        keys.append(key)
        ledger.note_input()
        ledger.selected_unit = _STANDING.get(key, ledger.selected_unit)
        ledger.selected_at_revision = ledger.input_revision
        return ex.ActionResult(True, "ok")

    monkeypatch.setattr(ex, "execute_action", press)
    return keys


def _people(ledger: ex.ActionLedger, people: int) -> None:
    ex.observe_hud(people, 200, {"wood": 900}, input_revision=ledger.input_revision)


def test_the_buildings_that_answer_their_key_stand(
    ledger: ex.ActionLedger, pressed: list[str]
) -> None:
    _people(ledger, 85)
    asyncio.run(ex.take_stock())
    assert ledger.buildings_confirmed == {"barracks", "stable"}


def test_a_new_game_has_nothing_to_look_for(ledger: ex.ActionLedger, pressed: list[str]) -> None:
    _people(ledger, 4)
    asyncio.run(ex.take_stock())
    assert pressed == []


def test_stock_waits_for_the_population(ledger: ex.ActionLedger) -> None:
    assert not ex.stock_is_due()


def test_stock_is_due_once_the_population_is_read(ledger: ex.ActionLedger) -> None:
    _people(ledger, 85)
    assert ex.stock_is_due()


def test_stock_is_taken_once(ledger: ex.ActionLedger, pressed: list[str]) -> None:
    _people(ledger, 85)
    asyncio.run(ex.take_stock())
    assert not ex.stock_is_due()
