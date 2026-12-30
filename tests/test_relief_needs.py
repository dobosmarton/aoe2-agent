"""A resource that is almost gone beside a full bank, and an army that rests far away:
both wait for no goal, and both once waited for minutes."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent.policy.army import ArmyReading
from gameplay_agent.policy.needs import plan_for
from gameplay_agent.policy.plan import Option, Rank
from gameplay_agent.policy.sites import KnownMine

from tests.needs_town import BASE, DARK, GUARDED, JOBS, RED, choose, goal_of, town

if TYPE_CHECKING:
    from gameplay_agent.policy.state import PolicyState

_RELIEF = "a resource almost gone"
_ARMY = "work for the army away"
_NOTHING_IN_VIEW = frozenset({"villager"})
_MINE = KnownMine("gold", (2700, 1700), (0.7, 0.4), 0.1, safe=True, has_camp=False)


def _dry(kind: str = "gold", **changes: object) -> PolicyState:
    """Almost nothing of `kind` and nobody who gathers it, beside a stock nobody uses."""
    bank = {**dict.fromkeys(("food", "wood", "gold", "stone"), 3000), kind: 20}
    return town(**{**bank, "villager_jobs": {**JOBS, kind: 0}, **GUARDED, **changes})


def _options(state: PolicyState, need: str) -> list[Option]:
    return [option for option in plan_for(state, []).options if option.need == need]


def _ways(state: PolicyState, need: str = _RELIEF) -> list[str]:
    return [option.action for option in _options(state, need)]


# ---------------------------------------------------------------------------
# A resource that is almost gone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["wood", "gold", "stone"])
def test_villagers_go_to_a_resource_that_is_almost_gone(kind: str) -> None:
    assert f"reassign_to_{kind}" in _ways(_dry(kind))


@pytest.mark.parametrize(("kind", "trade"), [("gold", "sell_food"), ("stone", "buy_stone")])
def test_the_market_brings_what_no_known_source_gives(kind: str, trade: str) -> None:
    assert trade in _ways(_dry(kind, visible_classes=_NOTHING_IN_VIEW))


def test_farm_or_market_food_comes_from_a_farm_while_there_is_wood_for_one() -> None:
    assert _ways(_dry("food", visible_classes=_NOTHING_IN_VIEW)) == ["build_farm"]


def test_farm_or_market_the_market_serves_while_farms_find_no_ground() -> None:
    no_ground = _dry(
        "food", visible_classes=_NOTHING_IN_VIEW, resting_actions=frozenset({"build_farm"})
    )
    assert _ways(no_ground)[0] == "buy_food"


def test_it_goes_before_a_goal_that_does_not_ask_for_it() -> None:
    state = _dry(visible_classes=_NOTHING_IN_VIEW)
    assert choose(state, goal_of("unit", "40 spearman", 10)).action.startswith("sell_")


def test_new_mine_or_market_nothing_is_sold_while_a_mine_can_be_opened() -> None:
    ways = _ways(_dry(visible_classes=_NOTHING_IN_VIEW, mines=(_MINE,)))
    assert ways == ["build_mining_camp"]


def test_new_mine_or_market_a_soldier_looks_for_a_mine_before_the_first_sale() -> None:
    state = _dry(visible_classes=_NOTHING_IN_VIEW, dark_places=(DARK,))
    assert choose(state).action == "scout_dark_area"


@pytest.mark.parametrize("failing", ["assign_gold", "reassign_to_gold"])
def test_an_order_to_a_mine_nobody_reaches_does_not_stop_the_trade(failing: str) -> None:
    assert "sell_food" in _ways(_dry(resting_actions=frozenset({failing})))


@pytest.mark.parametrize(
    "changes",
    [
        {"gold": 400},
        {"villager_jobs": {**JOBS, "gold": 6}},
        {"food": 900, "wood": 900, "stone": 900},
        {"saved_resources": {"food": 2500, "wood": 2500, "stone": 2500}},
    ],
    ids=["enough in the bank", "enough miners", "no large stock", "a stock that is saved"],
)
def test_nothing_is_sold_without_the_need_or_the_stock(changes: dict[str, object]) -> None:
    assert not _ways(_dry(visible_classes=_NOTHING_IN_VIEW, **changes))


# ---------------------------------------------------------------------------
# An army that rests away
# ---------------------------------------------------------------------------


def _resting(soldiers: int) -> PolicyState:
    """An army that won its fight and stands idle in the enemy's town. A strong enemy is
    left."""
    return town(
        population=80 + soldiers,
        population_cap=200,
        minimap_groups=(BASE, replace(RED, area=3000)),
        soldiers_since_departure=0,
        army=ArmyReading(idle=True, at=1000.0, soldiers=soldiers),
    )


def test_an_army_that_rests_away_does_not_wait_for_the_growth() -> None:
    ranks = {option.action: option.rank for option in _options(_resting(25), _ARMY)}
    assert ranks == {"gather_army": Rank.GOALS}


def test_attack_or_come_home_the_next_enemy_goes_first() -> None:
    assert choose(_resting(60)).action == "attack_red"


def test_new_soldiers_at_home_gather_as_a_part_of_the_growth() -> None:
    state = town(minimap_groups=(BASE, RED), new_soldiers=5)
    ranks = {
        option.rank for option in plan_for(state, []).options if option.action == "gather_army"
    }
    assert ranks == {Rank.GROW}
