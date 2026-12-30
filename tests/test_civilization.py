"""The catalog is the base game; a civilization removes actions and changes prices.
Its unique unit is read from the game."""

from __future__ import annotations

import asyncio
import importlib.util
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.policy.candidates import candidate_by_id, feasible_candidates
from gameplay_agent.policy.catalog import (
    BY_ID,
    PURCHASE_KINDS,
    SPECS,
    UNIQUE_UNIT,
    UNIQUE_UNIT_ACTIONS,
)
from gameplay_agent.policy.civilization import (
    BASE_GAME,
    CIVILIZATION_NAMES,
    Civilization,
    UniqueUnit,
    civilization_named,
)
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.strategist_brief import strategist_brief

if TYPE_CHECKING:
    from types import ModuleType

    from gameplay_agent.policy.catalog import Cost

_ROOT = Path(__file__).parents[1]
_GENERATOR = _ROOT / "scripts" / "build_civilizations.py"
_RICH = {"food": 5000, "wood": 5000, "gold": 5000, "stone": 5000}


def _ids(state: PolicyState) -> set[str]:
    return {candidate.id for candidate in feasible_candidates(state)}


def _generator() -> ModuleType:
    """The generator script as a module."""
    spec = importlib.util.spec_from_file_location("build_civilizations", _GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# The catalog names no civilization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CIVILIZATION_NAMES))
def test_no_catalog_action_names_a_civilization(name: str) -> None:
    pattern = re.compile(rf"\b{re.escape(name.removesuffix('s'))}s?\b")
    assert not [spec.id for spec in SPECS if pattern.search(spec.description)]


def test_the_catalog_holds_the_base_game_price() -> None:
    assert BY_ID["train_scout_cavalry"].cost == (("food", 80),)


def test_a_game_of_unknown_civilization_pays_base_prices() -> None:
    assert BASE_GAME.cost_of(BY_ID["train_scout_cavalry"]) == (("food", 80),)


def test_a_civilization_bonus_changes_the_price() -> None:
    magyars = civilization_named("Magyars")
    assert magyars.cost_of(BY_ID["train_scout_cavalry"]) == (("food", 68),)


def test_an_unread_unique_unit_has_no_price() -> None:
    """The catalog's empty cost would read as free."""
    with pytest.raises(ValueError, match="castle"):
        civilization_named("Magyars").cost_of(UNIQUE_UNIT)


# ---------------------------------------------------------------------------
# The data behind each civilization
# ---------------------------------------------------------------------------


_CHANGED_PRICES = [
    pytest.param(action, cost, id=f"{name} {action}")
    for name in sorted(CIVILIZATION_NAMES)
    for action, cost in civilization_named(name).prices.items()
]


def test_every_action_a_civilization_lacks_is_in_the_catalog() -> None:
    lacking = {
        action for name in CIVILIZATION_NAMES for action in civilization_named(name).unavailable
    }
    assert lacking <= set(BY_ID)


def test_every_free_research_is_a_catalog_research() -> None:
    free = set().union(*(civilization_named(name).free for name in CIVILIZATION_NAMES))
    assert {BY_ID[action].kind for action in free} == {"research"}


@pytest.mark.parametrize(("action", "cost"), _CHANGED_PRICES)
def test_a_price_change_keeps_a_catalog_actions_resources(action: str, cost: Cost) -> None:
    """A placement is settled against one resource, so a bonus may change amounts only.
    An action the catalog lacks fails the lookup."""
    assert [kind for kind, _ in cost] == [kind for kind, _ in BY_ID[action].cost]


def test_every_catalog_action_in_the_game_has_a_game_id() -> None:
    """Without one, the generator could not tell which civilizations lack a new action."""
    assert _generator().unmapped_actions() == []


def test_a_civilization_whose_tree_has_nothing_lacks_every_purchase() -> None:
    """All but the unique unit's: every civilization's castle trains one."""
    empty = {"Building": [], "Unit": [], "Tech": []}
    assert _generator().unavailable_actions(empty) == sorted(
        spec.id
        for spec in SPECS
        if spec.kind in PURCHASE_KINDS and spec.id not in UNIQUE_UNIT_ACTIONS
    )


def test_an_unknown_civilization_is_refused() -> None:
    with pytest.raises(KeyError):
        civilization_named("Atlanteans")


# ---------------------------------------------------------------------------
# What a civilization lacks is never offered or pressed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "offered"), [("Aztecs", False), ("Magyars", True)])
def test_a_stable_is_offered_to_a_civilization_that_has_one(name: str, offered: bool) -> None:
    state = PolicyState(
        age="Castle Age",
        age_known=True,
        population=20,
        population_cap=30,
        idle_present=True,
        buildings_seen=frozenset({"barracks"}),
        civilization=civilization_named(name),
        **_RICH,
    )
    assert ("build_stable" in _ids(state)) is offered


@pytest.mark.parametrize(
    ("free", "offered"), [(frozenset(), False), (frozenset({"research_man_at_arms"}), True)]
)
def test_a_free_upgrade_opens_the_next_of_its_line(free: frozenset[str], offered: bool) -> None:
    """Man-at-arms given for nothing is never bought, yet long swordsman takes its slot."""
    state = PolicyState(
        age="Castle Age",
        age_known=True,
        population=20,
        population_cap=30,
        buildings_seen=frozenset({"barracks"}),
        civilization=Civilization("free militia line", free=free),
        **_RICH,
    )
    assert ("research_long_swordsman" in _ids(state)) is offered


def test_a_civilization_without_houses_is_not_offered_one() -> None:
    capped = PolicyState(
        population=5,
        population_cap=5,
        idle_present=True,
        civilization=civilization_named("Huns"),
        **_RICH,
    )
    assert "build_house" not in _ids(capped)


def test_a_house_is_refused_to_a_civilization_without_houses(ledger: ex.ActionLedger) -> None:
    ledger.civilization = civilization_named("Huns")
    assert ex.build_rejection("q") == "house is not available to the Huns"


def test_a_research_is_refused_to_a_civilization_without_it(ledger: ex.ActionLedger) -> None:
    ledger.civilization = civilization_named("Spanish")
    assert ex.research_rejection("crossbowman") == "crossbowman is not available to the Spanish"


def test_a_unit_is_refused_to_a_civilization_without_it(ledger: ex.ActionLedger) -> None:
    ledger.civilization = civilization_named("Aztecs")
    result = asyncio.run(ex._handle_train_unit({"unit": "knight"}, "train knights"))
    assert result.detail == "knight is not available to the Aztecs"


def test_the_brief_leaves_out_what_the_civilization_lacks() -> None:
    aztecs = PolicyState(age="Castle Age", civilization=civilization_named("Aztecs"))
    assert "train_knight" not in strategist_brief(aztecs, ())


def test_the_brief_shows_the_civilization_price() -> None:
    magyars = PolicyState(age="Feudal Age", civilization=civilization_named("Magyars"))
    assert "- train_scout_cavalry: 68 food; needs stable." in strategist_brief(magyars, ())


# ---------------------------------------------------------------------------
# Purchases are settled against the price the civilization pays
# ---------------------------------------------------------------------------


def test_a_unit_is_settled_against_the_civilization_price(ledger: ex.ActionLedger) -> None:
    ledger.civilization = civilization_named("Magyars")
    ex.observe_hud(10, 20, {"food": 500}, input_revision=0)
    pending = ex._note_pending_training("scout_cavalry")
    assert pending is not None
    assert pending.cost == (("food", 68),)


def test_a_unit_of_an_unknown_civilization_is_settled_against_the_base_price(
    ledger: ex.ActionLedger,
) -> None:
    ex.observe_hud(10, 20, {"food": 500}, input_revision=0)
    pending = ex._note_pending_training("scout_cavalry")
    assert pending is not None
    assert pending.cost == (("food", 80),)


def test_the_ledger_hands_its_civilization_to_the_policy(ledger: ex.ActionLedger) -> None:
    ledger.civilization = civilization_named("Magyars")
    assert ex.ledger_policy_state().civilization.name == "Magyars"


# ---------------------------------------------------------------------------
# The unique unit: offered once read from the game, at the price read
# ---------------------------------------------------------------------------


_HUSZAR = UniqueUnit(
    "Magyar Huszar",
    "Magyar unique Cavalry. Strong vs. Siege Weapons. Weak vs. Spearman-line and Camel Riders.",
    (("food", 35), ("gold", 45)),
)
_ELITE_HUSZAR = replace(_HUSZAR, elite_cost=(("food", 800), ("gold", 600)))


def _castle(unit: UniqueUnit | None, age: str = "Castle Age") -> PolicyState:
    magyars = civilization_named("Magyars")
    return PolicyState(
        age=age,
        population=60,
        population_cap=80,
        buildings_seen=frozenset({"castle"}),
        civilization=magyars if unit is None else magyars.with_unique_unit(unit),
        **_RICH,
    )


@pytest.mark.parametrize("name", sorted(CIVILIZATION_NAMES))
def test_no_civilization_lists_its_unique_unit(name: str) -> None:
    assert civilization_named(name).unique_unit is None


def test_an_unread_unique_unit_is_not_offered() -> None:
    """Nothing says what it costs yet: the catalog gives it no price."""
    assert "train_unique_unit" not in _ids(_castle(None))


def test_a_read_unique_unit_is_offered_once_a_castle_stands() -> None:
    assert "train_unique_unit" in _ids(_castle(_HUSZAR))


def test_the_offer_carries_the_price_read() -> None:
    candidate = candidate_by_id("train_unique_unit", _castle(_HUSZAR))
    assert candidate is not None and dict(candidate.cost) == {"food": 35, "gold": 45}


def test_the_offer_names_the_unit_read() -> None:
    candidate = candidate_by_id("train_unique_unit", _castle(_HUSZAR))
    assert (
        candidate is not None and "Magyar Huszar: Magyar unique Cavalry." in candidate.description
    )


def test_an_elite_upgrade_whose_price_is_unread_is_not_offered() -> None:
    assert "research_elite_unique_unit" not in _ids(_castle(_HUSZAR, "Imperial Age"))


def test_the_elite_upgrade_is_offered_at_the_price_read() -> None:
    candidate = candidate_by_id(
        "research_elite_unique_unit", _castle(_ELITE_HUSZAR, "Imperial Age")
    )
    assert candidate is not None and dict(candidate.cost) == {"food": 800, "gold": 600}


def test_the_brief_names_the_unit_read() -> None:
    brief = strategist_brief(_castle(_HUSZAR), ())
    assert "trains its unique unit (train_unique_unit), the Magyar Huszar: Magyar unique" in brief


def test_a_unique_unit_is_settled_against_the_price_read(ledger: ex.ActionLedger) -> None:
    ledger.civilization = civilization_named("Magyars").with_unique_unit(_HUSZAR)
    ex.observe_hud(10, 20, {"food": 500, "gold": 500}, input_revision=0)
    pending = ex._note_pending_training("unique_unit")
    assert pending is not None
    assert pending.cost == (("food", 35), ("gold", 45))
