"""A farm is free once villagers were seldom on it for a while."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.policy.farm_watch import FarmLook, FarmWatch

if TYPE_CHECKING:
    from gameplay_agent.placement_rules import TownPlace

_PLACE = (3.0, 1.0)
_FREE, _WORKED = False, True


def _look(
    watch: FarmWatch,
    looks: list[bool],
    *,
    place: TownPlace = _PLACE,
    start: float = 0.0,
    every: float = 6.0,
) -> float:
    """Take `looks` at the farm at `place`; the time of the last one."""
    times = [start + number * every for number in range(len(looks))]
    for at, worked in zip(times, looks, strict=True):
        watch.observe([FarmLook(place, worked)], at)
    return times[-1]


def _worked_before() -> FarmWatch:
    """A watch that saw a farmer on the farm, and then not the farm for two minutes."""
    watch = FarmWatch()
    _look(watch, [_WORKED] * 5, start=-150.0)
    return watch


def _watch(looks: list[bool], every: float = 6.0) -> tuple[FarmWatch, float]:
    """A watch after `looks` at a farm that was worked before, and the time of the last one."""
    watch = _worked_before()
    return watch, _look(watch, looks, every=every)


@pytest.mark.parametrize(
    ("looks", "free"),
    [
        ([_FREE] * 5, True),
        ([_WORKED, _FREE, _FREE, _FREE], True),
        ([_WORKED, _FREE, _WORKED, _FREE], False),
        ([_FREE] * 3, False),
    ],
    ids=["nobody came", "somebody walked past", "a farmer comes and goes", "too few looks"],
)
def test_one_look_does_not_make_a_farm_free(looks: list[bool], free: bool) -> None:
    watch, now = _watch(looks)
    assert watch.is_free(_PLACE, now) is free


@pytest.mark.parametrize(
    ("place", "free"),
    [(_PLACE, True), ((_PLACE[0] + 2.0, _PLACE[1]), True), ((_PLACE[0] + 8.0, _PLACE[1]), False)],
    ids=["a farm", "beside a farm", "trees far from the farms"],
)
def test_only_where_farmers_worked_is_a_farm_free(place: TownPlace, free: bool) -> None:
    watch = _worked_before()
    now = _look(watch, [_FREE] * 5, place=place)
    assert watch.is_free(place, now) is free


def test_a_villager_that_walks_past_makes_no_farm() -> None:
    watch = FarmWatch()
    now = _look(watch, [_WORKED, _FREE, _FREE, _FREE, _FREE])
    assert watch.free_count(now) == 0


def test_many_looks_in_a_few_seconds_say_little() -> None:
    watch, now = _watch([_FREE] * 10, every=1.0)
    assert not watch.is_free(_PLACE, now)


def test_a_farm_not_seen_for_a_while_is_not_known_to_be_free() -> None:
    watch, now = _watch([_FREE] * 5)
    assert watch.free_count(now + 60.0) == 0


def test_the_same_farm_is_found_a_little_beside_its_place() -> None:
    watch, now = _watch([_FREE] * 5)
    assert watch.is_free((_PLACE[0] + 0.5, _PLACE[1]), now)


def test_the_farm_beside_it_is_another_one() -> None:
    watch, now = _watch([_FREE] * 5)
    assert not watch.is_free((_PLACE[0] + 3.0, _PLACE[1]), now)


@pytest.mark.parametrize(("later", "free"), [(12.0, False), (36.0, True)])
def test_a_farm_waits_for_the_villager_sent_to_it(later: float, free: bool) -> None:
    """If nobody came after a while, somebody else can go."""
    watch, now = _watch([_FREE] * 5)
    watch.note_farmer_sent(_PLACE, now)
    for after in range(6, int(later) + 1, 6):
        watch.observe([FarmLook(_PLACE, _FREE)], now + after)
    assert watch.is_free(_PLACE, now + later) is free


# ---------------------------------------------------------------------------
# The farms in view
# ---------------------------------------------------------------------------


def _entity(name: str, center: tuple[int, int], width: int, height: int) -> dict[str, object]:
    x, y = center
    return {
        "id": f"{name}_{x}",
        "class": name,
        "center": center,
        "bbox": (x - width // 2, y - height // 2, x + width // 2, y + height // 2),
        "confidence": 0.9,
    }


_HOME = _entity("town_center", (1500, 900), 400, 300)
_FARM = _entity("farm", (1900, 1000), 280, 140)
_FARMER = _entity("villager", (1900, 980), 30, 50)


def _show(clock: list[float], *views: list[dict[str, object]]) -> None:
    for view in views:
        clock[0] += 6.0
        ex.set_detected_entities(view)


def test_a_farm_whose_farmer_left_a_while_ago_is_free(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    _show(clock, *[[_HOME, _FARM, _FARMER]] * 5, *[[_HOME, _FARM]] * 8)
    assert (ex.ledger_policy_state(ledger).free_farms, ex._free_farms()) == (1, {"farm_1900"})


def test_what_only_looks_like_a_farm_is_not_free(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    """On 2026-12-31 bare trees in the snow kept every farm from being built for 5 minutes."""
    _show(clock, *[[_HOME, _FARM]] * 8)
    assert (ex.ledger_policy_state(ledger).free_farms, ex._free_farms()) == (0, frozenset())


def test_a_farmer_on_the_way_to_the_mill_keeps_the_farm(
    ledger: ex.ActionLedger, clock: list[float]
) -> None:
    """On 2026-12-29 the number of free farms jumped between 0 and 4 within a second."""
    _show(clock, *[[_HOME, _FARM, _FARMER], [_HOME, _FARM]] * 3)
    assert (ex.ledger_policy_state(ledger).free_farms, ex._free_farms()) == (0, frozenset())


@pytest.mark.usefixtures("ledger")
def test_away_from_the_town_center_one_view_decides(clock: list[float]) -> None:
    _show(clock, [_FARM])
    assert ex._free_farms() == {"farm_1900"}
