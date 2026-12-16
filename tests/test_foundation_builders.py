"""A builder stays on the agent's foundation until its building can be finished."""

from __future__ import annotations

import pytest
from gameplay_agent import executor as ex


@pytest.fixture(autouse=True)
def _verified_view(ledger: ex.ActionLedger) -> None:
    """Each test starts from a view verified against the game."""
    ledger.spatial_valid = True


# A Town Center 400 px wide, so a tile is 100 px wide and 50 px tall.
_TC = {"id": "tc", "class": "town_center", "bbox": (400, 300, 800, 600), "center": (600, 450)}
# The mining camp's click, 600 px right of and 250 px below the Town Center.
_CAMP = (1200, 700)


def _villager(identifier: str, feet: tuple[int, int], confidence: float) -> dict[str, object]:
    x, y = feet
    return {
        "id": identifier,
        "class": "villager",
        "bbox": (x - 10, y - 30, x + 10, y),
        "center": (x, y - 15),
        "confidence": confidence,
    }


def _place_mining_camp() -> None:
    """Click a mining camp at `_CAMP` and see its 100 wood paid."""
    ex.set_detected_entities([_TC])
    ex.observe_hud(10, 15, {"wood": 500})
    assert ex._note_pending_placement("e", point=_CAMP) is not None
    ex.observe_hud(10, 15, {"wood": 400})


def _builder_choice() -> str | None:
    """Pick a builder between the camp's builder, one tile off its ground, and a farmer."""
    builder = _villager("camp_builder", (1350, 690), 0.95)
    ex.set_detected_entities([_TC, builder, _villager("farmer", (300, 900), 0.8)])
    target = ex._verified_villager_target()
    return None if target is None else target[0]


def test_a_builder_at_an_unfinished_foundation_is_left_building(clock: list[float]) -> None:
    # Game 14: the mining camp's builder was picked for a farm 10 s after the click.
    _place_mining_camp()
    clock[0] += 10
    assert _builder_choice() == "farmer"


def test_a_builder_is_free_once_its_building_could_be_finished(clock: list[float]) -> None:
    _place_mining_camp()
    clock[0] += ex._construction_seconds("mining_camp")
    ex.observe_hud(10, 15, {"wood": 400})
    assert _builder_choice() == "camp_builder"


def test_a_placement_awaiting_payment_keeps_its_builder(clock: list[float]) -> None:
    ex.set_detected_entities([_TC])
    ex.observe_hud(10, 15, {"wood": 500})
    assert ex._note_pending_placement("e", point=_CAMP) is not None
    assert _builder_choice() == "farmer"


def test_a_building_seen_before_its_construction_time_is_its_foundation(
    clock: list[float],
) -> None:
    # Game 14: a mining camp seen 27 s after its click counted as built; it takes 35 s.
    _place_mining_camp()
    clock[0] += 27
    ex.record_observed_buildings([("camp", "mining_camp")])
    assert "mining_camp" not in ex.current_ledger().buildings_confirmed


def test_a_building_seen_after_its_construction_time_is_finished(clock: list[float]) -> None:
    _place_mining_camp()
    clock[0] += ex._construction_seconds("mining_camp")
    ex.record_observed_buildings([("camp", "mining_camp")])
    assert "mining_camp" in ex.current_ledger().buildings_confirmed


def test_a_foundation_is_forgotten_once_its_building_could_be_finished(
    clock: list[float],
) -> None:
    _place_mining_camp()
    clock[0] += ex._construction_seconds("mining_camp")
    ex.observe_hud(10, 15, {"wood": 400})
    assert ex.current_ledger().foundations == []
