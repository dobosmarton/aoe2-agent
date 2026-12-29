"""Several buildings of a kind share the work, a mine gets one camp only, and buildings
that shoot go to the side of the base the attacks come from."""

from __future__ import annotations

import asyncio

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.players import PlayerGroup
from gameplay_agent.policy.sites import KnownMine

_HOME = PlayerGroup("blue", (2700, 1700), 900, (0.5, 0.5))
_EAST = PlayerGroup("red", (2780, 1740), 100, (0.7, 0.5))
_MINE = KnownMine("gold", (2650, 1690), (0.4, 0.5), 0.1, safe=True, has_camp=False)
_TOWN_CENTER = {"id": "tc", "class": "town_center", "center": (1500, 900)}


@pytest.fixture
def pressed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The keys the executor presses, with their modifiers."""
    keys: list[str] = []

    async def press(action: dict[str, object]) -> ex.ActionResult:
        modifiers = action.get("modifiers")
        held = modifiers if isinstance(modifiers, list) else []
        keys.append("+".join([*held, str(action["key"])]))
        return ex.ActionResult(True, "ok")

    monkeypatch.setattr(ex, "execute_action", press)
    return keys


# ---------------------------------------------------------------------------
# Several buildings of a kind
# ---------------------------------------------------------------------------


def _stand(ledger: ex.ActionLedger, building: str, count: int) -> None:
    ex.record_confirmed_buildings([building])
    ledger.building_counts[building] = count


@pytest.mark.parametrize(
    ("unit", "count", "keys"),
    [("knight", 1, []), ("knight", 3, ["ctrl+shift+l"]), ("militia", 2, ["ctrl+shift+b"])],
    ids=["one stable", "three stables", "two barracks"],
)
def test_an_order_goes_to_every_building_of_the_kind(
    ledger: ex.ActionLedger, pressed: list[str], unit: str, count: int, keys: list[str]
) -> None:
    _stand(ledger, ex.UNITS[unit].producer, count)
    asyncio.run(ex._select_all_producers(ex.UNITS[unit]))
    assert pressed == keys


@pytest.mark.parametrize(
    ("paid", "presses"),
    [([], 1), (["forging"], 2), (["forging", "fletching"], 1)],
    ids=["the first", "the second", "the first again"],
)
def test_two_blacksmiths_take_turns(ledger: ex.ActionLedger, paid: list[str], presses: int) -> None:
    _stand(ledger, "blacksmith", 2)
    ledger.research_purchases = dict.fromkeys(paid, 0.0)
    steps = ex.research_steps("scale_mail_armor", "armor")
    assert [step["key"] for step in steps[:-1]] == ["s"] * presses


def test_a_large_order_grows_with_the_buildings(ledger: ex.ActionLedger) -> None:
    ex.observe_hud(60, 200, {"food": 9000, "gold": 9000}, input_revision=0)
    _stand(ledger, "stable", 3)
    assert ex.training_batch(ex.UNITS["knight"], ex.ledger_policy_state()) == 30


# ---------------------------------------------------------------------------
# One camp for each mine
# ---------------------------------------------------------------------------


def _placed(ledger: ex.ActionLedger, key: str, menu: str) -> ex._PendingPlacement:
    ex.observe_hud(60, 80, {"wood": 9000, "stone": 9000}, input_revision=0)
    ex._note_pending_placement(key, menu=menu, point=(1600, 900))
    (pending,) = ledger.pending_placements
    return pending


def test_a_camp_seen_before_its_payment_has_its_mine(ledger: ex.ActionLedger) -> None:
    ledger.building_at = _MINE.place
    ex._confirm_placement(_placed(ledger, "e", "q"))
    assert ledger.camps == [_MINE.place]


def _see_mine_and_camp(tiles_apart: float) -> None:
    gold = {"id": "g", "class": "gold_mine", "center": (1500, 900)}
    x = 1500 + int(tiles_apart * ex._tile_width())
    ex.set_detected_entities([gold, {"id": "c", "class": "mining_camp", "center": (x, 900)}])


def test_no_camp_is_built_beside_one_that_serves_the_mine(
    ledger: ex.ActionLedger, pressed: list[str]
) -> None:
    _see_mine_and_camp(tiles_apart=3)
    refusal = asyncio.run(ex._show_place_to_build(None, _MINE))
    assert (refusal is not None, ledger.camps, pressed) == (True, [_MINE.place], ["h"])


@pytest.mark.usefixtures("ledger")
def test_a_camp_far_from_the_mine_does_not_serve_it() -> None:
    _see_mine_and_camp(tiles_apart=10)
    assert asyncio.run(ex._show_place_to_build(None, _MINE)) is None


@pytest.mark.parametrize(
    ("trees", "anchor"),
    [([(1800, 900)], None), ([(1800, 900), (2700, 900)], (2700, 900))],
    ids=["only trees with a camp", "other trees too"],
)
def test_the_next_lumber_camp_goes_to_trees_without_one(
    ledger: ex.ActionLedger, trees: list[tuple[int, int]], anchor: tuple[int, int] | None
) -> None:
    _stand(ledger, "lumber_camp", 1)
    camp = {"id": "c", "class": "lumber_camp", "center": (1750, 900)}
    forest = [{"id": f"t{x}", "class": "tree", "center": (x, y)} for x, y in trees]
    ex.set_detected_entities([_TOWN_CENTER, camp, *forest])
    assert ex._resource_anchor("r") == anchor


# ---------------------------------------------------------------------------
# The side to guard
# ---------------------------------------------------------------------------


@pytest.fixture
def raided_from_the_east(ledger: ex.ActionLedger) -> ex.ActionLedger:
    ledger.base_watch.base = _HOME
    for _ in range(10):
        ledger.base_watch.frontline.note_raiders(_HOME, (_EAST,))
    return ledger


@pytest.mark.usefixtures("raided_from_the_east")
@pytest.mark.parametrize("building", ["castle", "tower"])
def test_a_building_that_shoots_goes_to_the_attacked_side(building: str) -> None:
    post = ex._side_to_guard(building, f"build_{building}")
    assert post is not None and post.point == (2740, 1720)


@pytest.mark.usefixtures("raided_from_the_east")
def test_any_other_building_does_not() -> None:
    assert ex._side_to_guard("stable", "build_stable") is None


def test_without_ground_there_it_takes_another_place(
    raided_from_the_east: ex.ActionLedger,
) -> None:
    raided_from_the_east.failures_in_a_row["build_castle"] = 2
    assert ex._side_to_guard("castle", "build_castle") is None


def test_a_castle_that_went_up_guards_its_side(raided_from_the_east: ex.ActionLedger) -> None:
    post = raided_from_the_east.base_watch.guard_post()
    assert post is not None
    raided_from_the_east.building_at = post.place
    ex._note_paid_placement(_placed(raided_from_the_east, "c", "w"))
    assert raided_from_the_east.base_watch.guard_post() is None


def test_without_raids_it_goes_towards_the_nearest_enemy(ledger: ex.ActionLedger) -> None:
    ledger.base_watch.base = _HOME
    ledger.base_watch.posture.buildings = (_EAST,)
    post = ex._side_to_guard("castle", "build_castle")
    assert post is not None and post.point == (2740, 1720)


def test_it_goes_up_in_the_middle_of_that_view(ledger: ex.ActionLedger) -> None:
    ex.set_detected_entities([_TOWN_CENTER])
    ledger.building_at = (0.6, 0.5)
    assert ex._anchor_of("castle") == ex._middle_of_view()
