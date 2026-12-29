"""The town bell: the very last way to save the villagers, and how they get back to work."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.policy.needs import plan_for
from gameplay_agent.policy.plan import Rank
from gameplay_agent.policy.shelter import Shelter

from tests.needs_town import RAIDERS, choose, town

if TYPE_CHECKING:
    from gameplay_agent.policy.state import PolicyState

_BROKE = {"food": 0, "wood": 0, "gold": 0, "stone": 0}


def _overrun(**changes: object) -> PolicyState:
    """12 villagers and no soldier left, an empty bank, and raiders that kill them."""
    known: dict[str, object] = {
        **_BROKE,
        "population": 12,
        "villagers": 12,
        "pending_villagers": 0,
        "villager_jobs": {"food": 12, "wood": 0, "gold": 0, "stone": 0},
        "posture": "attack",
        "intruder": RAIDERS,
        "intruders_area": 60,
        "raiders": (RAIDERS,),
        "villagers_dying": True,
    }
    return town(**{**known, **changes})


def _actions(state: PolicyState) -> set[str]:
    return {option.action for option in plan_for(state, ()).options}


# ---------------------------------------------------------------------------
# When the bell rings
# ---------------------------------------------------------------------------


def test_the_bell_rings_when_nothing_else_is_left() -> None:
    assert choose(_overrun()).action == "shelter_villagers"


@pytest.mark.parametrize(
    "changes",
    [
        {"population": 17},
        {"food": 900, "wood": 900, "gold": 900},
        {"population": 16, "villagers": 16},
        {"villagers_dying": False},
        {"posture": "threat"},
        {"seconds_since_bell": 300.0},
        {"villagers_inside": True, "seconds_since_bell": 10.0},
    ],
    ids=[
        "5 soldiers are left",
        "the bank pays for soldiers",
        "one villager finds no place inside",
        "no villager dies",
        "the enemies are not in the base",
        "it rang 5 minutes ago",
        "they are inside",
    ],
)
def test_the_bell_stays_silent_when(changes: dict[str, object]) -> None:
    assert "shelter_villagers" not in _actions(_overrun(**changes))


def test_a_castle_has_room_for_more_villagers() -> None:
    state = _overrun(population=35, villagers=35)
    with_castle = _overrun(
        population=35, villagers=35, buildings_seen=state.buildings_seen | {"castle"}
    )
    rings = ["shelter_villagers" in _actions(one) for one in (state, with_castle)]
    assert rings == [False, True]


# ---------------------------------------------------------------------------
# Back to work
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "called"),
    [
        ({"posture": "peace", "seconds_since_bell": 20.0}, True),
        ({"posture": "attack", "seconds_since_bell": 20.0}, False),
        ({"posture": "attack", "seconds_since_bell": 90.0}, True),
        ({"villagers_inside": False, "posture": "peace"}, False),
    ],
    ids=["the attack is over", "it goes on", "it goes on for too long", "nobody is inside"],
)
def test_the_villagers_come_out_when(changes: dict[str, object], called: bool) -> None:
    state = _overrun(**{"villagers_inside": True, **changes})
    assert ("call_villagers_back" in _actions(state)) is called


def test_the_call_back_goes_before_everything_else() -> None:
    options = plan_for(_overrun(villagers_inside=True, posture="peace"), ()).options
    (call,) = (option for option in options if option.action == "call_villagers_back")
    assert (call.rank, call.weight) == (Rank.SURVIVE, 1.0)


def test_the_call_back_is_given_twice() -> None:
    shelter = Shelter()
    shelter.note_bell(0.0)
    inside = [shelter.villagers_inside]
    for _ in range(2):
        shelter.note_call_back()
        inside.append(shelter.villagers_inside)
    assert inside == [True, True, False]


# ---------------------------------------------------------------------------
# The orders
# ---------------------------------------------------------------------------


@pytest.fixture
def pressed(monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger) -> list[str]:
    """The keys the executor presses, where `h` selects a Town Center."""
    keys: list[str] = []

    async def press(action: dict[str, object]) -> ex.ActionResult:
        keys.append(str(action["key"]))
        ledger.input_revision += 1
        ledger.selected_unit = "town_center"
        ledger.selected_at_revision = ledger.input_revision
        return ex.ActionResult(True, "ok")

    monkeypatch.setattr(ex, "execute_action", press)
    return keys


def test_the_bell_is_rung_at_the_town_center(ledger: ex.ActionLedger, pressed: list[str]) -> None:
    asyncio.run(ex._handle_shelter_villagers({}, "bell"))
    assert (pressed, ledger.shelter.villagers_inside) == (["h", "b"], True)


def test_the_call_back_goes_out_from_each_town_center(
    ledger: ex.ActionLedger, pressed: list[str]
) -> None:
    ledger.building_counts["town_center"] = 2
    asyncio.run(ex._handle_call_villagers_back({}, "work"))
    assert pressed == ["h", "v", "h", "v"]


def test_without_a_town_center_no_bell_rings(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, pressed: list[str]
) -> None:
    monkeypatch.setattr(ex, "_check_building_selected", lambda _name: "not the Town Center")
    result = asyncio.run(ex._handle_shelter_villagers({}, "bell"))
    assert (result.success, pressed, ledger.shelter.villagers_inside) == (False, ["h"], False)
