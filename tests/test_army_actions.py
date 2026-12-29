"""Castles, unit upgrades and orders of several units, and the facts the planner gets about them."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import get_args

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.goals import Goal, GoalManager
from gameplay_agent.memory import GameState
from gameplay_agent.models import TrainUnitAction
from gameplay_agent.policy.candidates import feasible_candidates, training_batch
from gameplay_agent.policy.catalog import (
    AGE_UPS,
    BUILDINGS,
    BY_ID,
    LARGE_TRAINING_BATCH,
    SPECS,
    TRAINING_BATCH_LIMIT,
    UNITS,
    ActionSpec,
)
from gameplay_agent.policy.civilization import UniqueUnit, civilization_named
from gameplay_agent.policy.state import PolicyState
from gameplay_agent.strategist_brief import strategist_brief

_RICH = {"food": 5000, "wood": 5000, "gold": 5000, "stone": 5000}
_IMPERIAL = PolicyState(
    age="Imperial Age",
    population=120,
    population_cap=150,
    villagers=100,
    buildings_seen=frozenset({"barracks", "archery_range", "stable"}),
    **_RICH,
)


def _ids(state: PolicyState) -> set[str]:
    return {candidate.id for candidate in feasible_candidates(state)}


def _statuses(ledger: ex.ActionLedger, action: str) -> list[str]:
    return [outcome.status for outcome in ledger.outcomes if outcome.action == action]


# ---------------------------------------------------------------------------
# Unit upgrades
# ---------------------------------------------------------------------------


def test_the_first_upgrade_of_a_line_is_offered() -> None:
    assert "research_cavalier" in _ids(_IMPERIAL)


def test_a_later_upgrade_waits_for_the_one_before_it() -> None:
    """Paladin takes over the cavalier's slot, so the key means cavalier until then."""
    assert "research_paladin" not in _ids(_IMPERIAL)


def test_a_later_upgrade_is_offered_once_the_one_before_it_has_had_its_research_time() -> None:
    upgraded = PolicyState(
        age="Imperial Age",
        population=120,
        population_cap=150,
        buildings_seen=frozenset({"stable"}),
        research_purchases=frozenset({"cavalier"}),
        research_time_elapsed=frozenset({"cavalier"}),
        **_RICH,
    )
    assert "research_paladin" in _ids(upgraded)


def test_a_paid_upgrade_is_not_finished_before_its_research_time(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    """Cavalier takes 80 s: the paladin slot is still empty one second after payment."""
    ledger.research_purchases["cavalier"] = clock[0] - 1
    assert "cavalier" not in ex.ledger_policy_state().research_time_elapsed


def test_a_paid_upgrade_has_had_its_research_time_once_it_passes(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    ledger.research_purchases["cavalier"] = clock[0]
    clock[0] += BY_ID["research_cavalier"].seconds
    assert "cavalier" in ex.ledger_policy_state().research_time_elapsed


@pytest.mark.parametrize(
    "spec",
    [
        spec
        for spec in SPECS
        if spec.kind == "research" and spec.id not in {age.action_id for age in AGE_UPS.values()}
    ],
    ids=lambda spec: spec.id,
)
def test_every_research_has_a_research_time(spec: ActionSpec) -> None:
    assert spec.seconds > 0


def test_an_upgrade_needs_its_building() -> None:
    no_stable = PolicyState(age="Imperial Age", population=120, population_cap=150, **_RICH)
    assert "research_cavalier" not in _ids(no_stable)


@pytest.mark.parametrize(
    "spec",
    [spec for spec in BY_ID.values() if spec.after],
    ids=lambda spec: spec.id,
)
def test_an_upgrade_shares_the_slot_of_the_one_before_it(spec: ActionSpec) -> None:
    earlier = BY_ID[f"research_{spec.after}"]
    assert (earlier.goto_key, earlier.key) == (spec.goto_key, spec.key)


def _research_slots() -> dict[tuple[str, str], list[ActionSpec]]:
    slots: dict[tuple[str, str], list[ActionSpec]] = {}
    for spec in SPECS:
        if spec.kind == "research" and spec.goto_modifiers:
            slots.setdefault((spec.goto_key, spec.key), []).append(spec)
    return slots


@pytest.mark.parametrize("line", list(_research_slots().values()), ids=lambda line: line[0].subject)
def test_only_the_first_upgrade_in_a_slot_waits_for_nothing(line: list[ActionSpec]) -> None:
    """Without `after`, a later upgrade would be offered while its slot shows an earlier one."""
    assert [spec.id for spec in line if not spec.after] == [line[0].id]


# ---------------------------------------------------------------------------
# The castle
# ---------------------------------------------------------------------------


_CASTLE_BUILDER = {
    "age": "Castle Age",
    "population": 60,
    "population_cap": 80,
    "idle_present": True,
}


def test_a_castle_is_offered_with_its_stone() -> None:
    assert "build_castle" in _ids(PolicyState(stone=650, **_CASTLE_BUILDER))


def test_a_castle_is_not_offered_short_of_its_stone() -> None:
    assert "build_castle" not in _ids(PolicyState(stone=649, **_CASTLE_BUILDER))


@pytest.mark.parametrize("spec", BUILDINGS.values(), ids=lambda spec: spec.id)
def test_a_building_is_judged_on_its_first_and_highest_price(spec: ActionSpec) -> None:
    """A placement is settled on the drop of one resource: the one that shows best."""
    assert spec.cost[0][1] == max(amount for _, amount in spec.cost)


def test_a_castle_is_paid_for_in_stone(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(60, 80, {"wood": 900, "stone": 700}, input_revision=0)
    pending = ex._note_pending_placement("c", menu="w")
    assert pending is not None
    assert (pending.resource, pending.price, pending.amount_before) == ("stone", 650, 700)


def test_a_wood_drop_does_not_pay_for_a_castle(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(60, 80, {"wood": 900, "stone": 700}, input_revision=0)
    ex._note_pending_placement("c", menu="w")
    ledger.note_input()
    ex.observe_hud(60, 80, {"wood": 200, "stone": 700}, input_revision=1)
    assert _statuses(ledger, "build_castle") == ["pending"]


def test_a_stone_drop_pays_for_a_castle(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(60, 80, {"wood": 900, "stone": 700}, input_revision=0)
    ex._note_pending_placement("c", menu="w")
    ledger.note_input()
    ex.observe_hud(60, 80, {"wood": 900, "stone": 50}, input_revision=1)
    assert _statuses(ledger, "build_castle") == ["pending", "purchased"]


def test_a_placed_castle_holds_its_stone_back_from_other_purchases(
    ledger: ex.ActionLedger,
) -> None:
    ex.observe_hud(60, 80, {"wood": 900, "stone": 700}, input_revision=0)
    ex._note_pending_placement("c", menu="w")
    assert ledger.reservations() == {"stone": 650}


# ---------------------------------------------------------------------------
# Orders of several units
# ---------------------------------------------------------------------------


def _stable_at(ledger: ex.ActionLedger, population: int, cap: int, bank: dict[str, int]) -> None:
    ex.observe_hud(population, cap, bank, input_revision=0)
    ex.observe_age("Castle Age")
    ledger.buildings_confirmed.add("stable")


@pytest.mark.parametrize(
    ("population", "bank", "knights"),
    [
        (100, {"food": 46000, "gold": 7000}, LARGE_TRAINING_BATCH),
        (100, {"food": 46000, "gold": 1500}, TRAINING_BATCH_LIMIT),
        # A knight is 60 food and 75 gold: half of 400 gold buys two.
        (100, {"food": 46000, "gold": 400}, 2),
        (100, {"food": 60, "gold": 75}, 1),
        (147, {"food": 46000, "gold": 7000}, 3),
    ],
    ids=[
        "rich bank: the most one order allows",
        "a normal order",
        "half the bank",
        "thin bank: still one",
        "population room",
    ],
)
def test_the_knights_one_order_queues(
    ledger: ex.ActionLedger, population: int, bank: dict[str, int], knights: int
) -> None:
    _stable_at(ledger, population, 150, bank)
    assert training_batch(BY_ID["train_knight"], ex.ledger_policy_state()) == knights


def test_each_unit_of_an_order_is_settled_on_the_shared_drop(ledger: ex.ActionLedger) -> None:
    """Three knights noted against one reading; the HUD then shows two paid for."""
    _stable_at(ledger, 100, 150, {"food": 1000, "gold": 1000})
    orders = ex._note_training_orders("knight", 3)
    for _ in orders:
        ledger.note_economic_input()
    ex.observe_hud(100, 150, {"food": 880, "gold": 850}, input_revision=3)
    assert (len(ledger.queued_training), len(ledger.pending_training)) == (2, 1)


def test_no_unit_of_an_order_is_judged_before_its_own_key_press(
    ledger: ex.ActionLedger,
) -> None:
    _stable_at(ledger, 100, 150, {"food": 1000, "gold": 1000})
    ex._note_training_orders("knight", 3)
    ledger.note_economic_input()
    ex.observe_hud(100, 150, {"food": 820, "gold": 775}, input_revision=1)
    assert len(ledger.queued_training) == 1


# A key press: its modifiers, then its key.
_Press = tuple[tuple[str, ...], str]


@dataclass
class _Keyboard:
    """Stands in for the keyboard: any building asked for is selected, and each
    press is recorded. A press makes the HUD reading old, unless it reads the HUD again."""

    ledger: ex.ActionLedger
    # The economic press, counted from 0, that the game doesn't take.
    failing_press: int | None = None
    sent: list[_Press] = field(default_factory=list)
    # The keys of the presses that buy something.
    economic: list[str] = field(default_factory=list)

    async def press(self, action: dict[str, object]) -> ex.ActionResult:
        modifiers = action.get("modifiers", [])
        key = str(action["key"])
        economic = action.get("economic_input") is True
        if economic and self.failing_press == len(self.economic):
            return ex.ActionResult(False, "input unavailable")
        self.sent.append((tuple(modifiers) if isinstance(modifiers, list) else (), key))
        if economic:
            self.economic.append(key)
            self.ledger.note_economic_input()
        else:
            self.ledger.note_input()
        if action.get("rescan") is True:
            self.ledger.hud_revision = self.ledger.input_revision
        return ex.ActionResult(True, "pressed")


def _keyboard(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, failing_press: int | None = None
) -> _Keyboard:
    keyboard = _Keyboard(ledger, failing_press)

    async def refreshed(action: str, operation_id: int) -> ex.ActionResult:
        return ex.ActionResult(True, "post-input HUD captured")

    monkeypatch.setattr(ex, "execute_action", keyboard.press)
    monkeypatch.setattr(ex, "_selection_rejection", lambda expected: None)
    monkeypatch.setattr(ex, "_refresh_after_input", refreshed)
    return keyboard


def _train_knights(ledger: ex.ActionLedger) -> ex.ActionResult:
    _stable_at(ledger, 100, 150, {"food": 46000, "gold": 7000})
    return asyncio.run(ex._handle_train_unit({"unit": "knight"}, "army"))


def test_an_order_for_every_stable_still_presses_the_unit_key(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    """Live on 2026-12-29 the key that selects every stable made the HUD reading old,
    and each order for knights was refused."""
    pressed = _keyboard(monkeypatch, ledger).economic
    ledger.building_counts["stable"] = 2
    assert (_train_knights(ledger).success, set(pressed)) == (True, {"w"})


def test_one_order_presses_the_unit_key_once_per_unit(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    pressed = _keyboard(monkeypatch, ledger).economic
    _train_knights(ledger)
    assert pressed == ["w"] * LARGE_TRAINING_BATCH


def test_an_interrupted_order_keeps_only_the_units_it_pressed(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _keyboard(monkeypatch, ledger, failing_press=2)
    _train_knights(ledger)
    assert len(ledger.pending_training) == 2


def test_an_order_whose_first_press_fails_is_a_failure(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _keyboard(monkeypatch, ledger, failing_press=0)
    assert not _train_knights(ledger).success


# ---------------------------------------------------------------------------
# The siege workshop, blacksmith, castle and university
# ---------------------------------------------------------------------------


_CASTLE_ARMY = {"age": "Castle Age", "population": 60, "population_cap": 80, **_RICH}


def test_siege_is_offered_once_a_siege_workshop_stands() -> None:
    state = PolicyState(buildings_seen=frozenset({"siege_workshop"}), **_CASTLE_ARMY)
    assert {"train_battering_ram", "train_mangonel", "train_scorpion"} <= _ids(state)


def test_the_train_action_accepts_every_catalog_unit_but_the_villager() -> None:
    accepted = get_args(TrainUnitAction.model_fields["unit"].annotation)
    assert set(accepted) == set(UNITS) - {"villager"}


def test_siege_is_not_offered_without_a_siege_workshop() -> None:
    assert "train_battering_ram" not in _ids(PolicyState(**_CASTLE_ARMY))


# The go-to keys selected these buildings in the probes of 2026-12-12.
@pytest.mark.parametrize(
    ("unit", "building", "age", "presses"),
    [
        ("battering_ram", "siege_workshop", "Castle Age", [(("ctrl",), "k"), ((), "q")]),
        ("trebuchet", "castle", "Imperial Age", [(("ctrl",), "v"), ((), "w")]),
        ("petard", "castle", "Castle Age", [(("ctrl",), "v"), ((), "e")]),
    ],
)
def test_an_order_selects_its_building_then_presses_the_unit_slot(
    monkeypatch: pytest.MonkeyPatch,
    ledger: ex.ActionLedger,
    unit: str,
    building: str,
    age: str,
    presses: list[_Press],
) -> None:
    sent = _keyboard(monkeypatch, ledger).sent
    ex.observe_hud(60, 80, _RICH, input_revision=0)
    ex.observe_age(age)
    ledger.buildings_confirmed.add(building)
    asyncio.run(ex._handle_train_unit({"unit": unit}, "army"))
    assert sent[:2] == presses


def test_a_unique_unit_order_selects_the_castle_then_presses_q(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    sent = _keyboard(monkeypatch, ledger).sent
    huszar = UniqueUnit("Magyar Huszar", "Magyar unique Cavalry.", (("food", 35), ("gold", 45)))
    ledger.civilization = civilization_named("Magyars").with_unique_unit(huszar)
    ex.observe_hud(60, 80, _RICH, input_revision=0)
    ex.observe_age("Castle Age")
    ledger.buildings_confirmed.add("castle")
    asyncio.run(ex._handle_train_unit({"unit": "unique_unit"}, "army"))
    assert sent[:2] == [(("ctrl",), "v"), ((), "q")]


def test_castle_units_are_offered_once_a_castle_stands() -> None:
    state = PolicyState(
        age="Imperial Age",
        population=60,
        population_cap=80,
        buildings_seen=frozenset({"castle"}),
        **_RICH,
    )
    assert {"train_trebuchet", "train_petard"} <= _ids(state)


def test_castle_units_are_not_offered_without_a_castle() -> None:
    state = PolicyState(age="Imperial Age", population=60, population_cap=80, **_RICH)
    assert not {"train_trebuchet", "train_petard"} & _ids(state)


def test_the_castle_age_university_research_is_offered() -> None:
    state = PolicyState(buildings_seen=frozenset({"university"}), **_CASTLE_ARMY)
    castle_age = {
        "research_masonry",
        "research_treadmill_crane",
        "research_ballistics",
        "research_murder_holes",
        "research_heated_shot",
    }
    assert castle_age <= _ids(state)


def _imperial_university(civilization: str) -> PolicyState:
    return PolicyState(
        age="Imperial Age",
        population=60,
        population_cap=80,
        buildings_seen=frozenset({"university"}),
        researched=frozenset({"masonry"}),
        research_time_elapsed=frozenset({"masonry"}),
        civilization=civilization_named(civilization),
        **_RICH,
    )


def test_architecture_follows_masonry() -> None:
    assert "research_architecture" in _ids(_imperial_university("Britons"))


def test_a_civilization_without_architecture_is_not_offered_it() -> None:
    """The Magyars' university has no Architecture."""
    assert "research_architecture" not in _ids(_imperial_university("Magyars"))


def test_the_first_blacksmith_upgrade_of_each_line_is_offered() -> None:
    state = PolicyState(
        age="Feudal Age",
        population=30,
        population_cap=40,
        buildings_seen=frozenset({"blacksmith"}),
        **_RICH,
    )
    first_tier = {
        "research_forging",
        "research_scale_mail_armor",
        "research_scale_barding_armor",
        "research_fletching",
        "research_padded_archer_armor",
    }
    assert first_tier <= _ids(state)


def test_free_research_is_never_offered() -> None:
    """The Magyars' blacksmith panel had an empty q slot: Forging comes free."""
    state = PolicyState(
        age="Feudal Age",
        population=30,
        population_cap=40,
        buildings_seen=frozenset({"blacksmith"}),
        civilization=civilization_named("Magyars"),
        **_RICH,
    )
    assert "research_forging" not in _ids(state)


def test_free_research_is_refused_with_its_reason(ledger: ex.ActionLedger) -> None:
    ledger.civilization = civilization_named("Magyars")
    assert ex.research_rejection("forging") == "forging is free for the Magyars: it is never bought"


# ---------------------------------------------------------------------------
# What the planner can aim for and is told
# ---------------------------------------------------------------------------


def _progress(goal: Goal, state: GameState, observed: frozenset[str] | None = None) -> float:
    manager = GoalManager()
    manager.active_goals = [goal]
    manager.evaluate_progress(state, turn=1, observed_keys=observed)
    return goal.progress


def _goal(metric: str, target: object) -> Goal:
    return Goal(name="g", type="global", metric=metric, target=target, priority=5, created_turn=0)


def test_the_army_is_the_population_that_is_not_villagers() -> None:
    state = GameState(population=120, villagers=100)
    assert _progress(_goal("military", 40), state) == 0.5


def test_an_unread_villager_count_leaves_the_army_goal_where_it_was() -> None:
    state = GameState(population=120, villagers=None)
    assert _progress(_goal("military", 40), state) == 0.0


def test_a_building_goal_is_met_when_the_building_stands() -> None:
    state = GameState(buildings_seen=frozenset({"castle"}))
    assert _progress(_goal("building", "castle"), state) == 1.0


def test_a_building_goal_is_open_until_the_building_stands() -> None:
    assert _progress(_goal("building", "castle"), GameState()) == 0.0


def test_a_research_goal_is_met_when_the_upgrade_is_bought() -> None:
    state = GameState(research_paid=frozenset({"cavalier"}))
    assert _progress(_goal("research", "cavalier"), state) == 1.0


def test_a_bought_upgrade_reaches_the_goal_state(ledger: ex.ActionLedger) -> None:
    """Paid upgrades live in the purchases, not in the observed research."""
    ledger.research_purchases["cavalier"] = 1000.0
    assert "cavalier" in ex.paid_research()


def test_the_brief_counts_the_army() -> None:
    assert "Military units: 20 (population minus villagers)." in strategist_brief(_IMPERIAL, ())


def test_the_brief_states_the_population_limit() -> None:
    assert "80 population slots are left before the limit." in strategist_brief(_IMPERIAL, ())


def test_the_brief_lists_what_is_researched() -> None:
    upgraded = PolicyState(researched=frozenset({"cavalier", "bloodlines"}))
    assert "Researched: bloodlines, cavalier." in strategist_brief(upgraded, ())


def test_the_brief_does_not_guess_an_unread_army() -> None:
    assert "Military units: not read." in strategist_brief(PolicyState(villagers=None), ())
