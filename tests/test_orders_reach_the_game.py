"""Each kind of purchase goes through in a town with several of each building.

The orders run through the executor's own handlers against a game window that makes every
reading old with each key.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.policy.catalog import RESEARCH, SPECS, ActionSpec, buildings_with_a_key
from gameplay_agent.policy.civilization import UniqueUnit

from tests.game_window import STANDING_OF_EACH, GameWindow, open_window

if TYPE_CHECKING:
    from collections.abc import Mapping

_AGE_BEFORE = {
    "feudal_age": "Dark Age",
    "castle_age": "Feudal Age",
    "imperial_age": "Castle Age",
}
_HUSZAR = UniqueUnit(
    name="Huszar",
    description="Unique Cavalry. Strong vs. Siege Weapons. Weak vs. Spearman-line",
    cost=(("food", 80), ("gold", 10)),
    elite_cost=(("food", 800), ("gold", 600)),
)
_BOUGHT_AT_A_BUILDING = [spec for spec in SPECS if spec.producer and spec.key]
_TRAINED = [spec for spec in _BOUGHT_AT_A_BUILDING if spec.kind == "train"]


def _order(spec: ActionSpec) -> dict[str, object]:
    match spec.kind:
        case "research":
            return {"type": "research", "tech": spec.subject}
        case "trade":
            return {"type": "trade", "trade": spec.id, "lots": 1}
        case _ if spec.subject == "villager":
            return {"type": "queue_villager"}
        case _:
            return {"type": "train_unit", "unit": spec.subject}


def _earlier_upgrades(spec: ActionSpec) -> Mapping[str, float]:
    """The upgrades of its line that come before `spec`, bought long ago."""
    bought: dict[str, float] = {}
    earlier = spec.after
    while earlier:
        bought[earlier] = 0.0
        earlier = RESEARCH[earlier].after
    return bought


def _town_that_wants(
    spec: ActionSpec, monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> GameWindow:
    game = open_window(monkeypatch, ledger, spec)
    ledger.civilization = ledger.civilization.with_unique_unit(_HUSZAR)
    ex.observe_age(_AGE_BEFORE.get(spec.subject, "Imperial Age"))
    standing = (*buildings_with_a_key(), "monastery")
    ex.record_confirmed_buildings(standing)
    ledger.building_counts.update(dict.fromkeys((*standing, "town_center"), STANDING_OF_EACH))
    ledger.research_purchases.update(_earlier_upgrades(spec))
    asyncio.run(game.read_screen())
    return game


@pytest.mark.parametrize("spec", _BOUGHT_AT_A_BUILDING, ids=lambda spec: spec.id)
def test_the_game_takes_the_order(
    spec: ActionSpec, monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    game = _town_that_wants(spec, monkeypatch, ledger)
    result = asyncio.run(ex.execute_action({**_order(spec), "intent": "test"}))
    assert (result.success, game.bought > 0, game.lost_keys) == (True, True, []), result.detail


@pytest.mark.parametrize("spec", _TRAINED, ids=lambda spec: spec.id)
def test_a_unit_is_ordered_at_every_building_of_its_kind(
    spec: ActionSpec, monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    game = _town_that_wants(spec, monkeypatch, ledger)
    asyncio.run(ex.execute_action({**_order(spec), "intent": "test"}))
    assert game.all_selected


@pytest.mark.parametrize("counted", [2, STANDING_OF_EACH + 3])
def test_an_order_for_every_building_corrects_their_count(
    counted: int, monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    """On 2026-12-29 the agent counted 4 markets after it had bought one."""
    knight = next(spec for spec in _TRAINED if spec.subject == "knight")
    _town_that_wants(knight, monkeypatch, ledger)
    ledger.building_counts["stable"] = counted
    asyncio.run(ex.execute_action({**_order(knight), "intent": "test"}))
    assert ledger.building_counts["stable"] == STANDING_OF_EACH
