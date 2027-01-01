"""The army: which soldiers to train, whom to attack, and what upgrades are worth."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ..players import ENEMY_COLORS
from .army_start import army_buildings_may_rise
from .candidates import blocked_by, strong_enough
from .catalog import BY_ID, POPULATION_LIMIT, UNITS, ActionSpec, age_reached, attack_action
from .state import LARGE_RAID_GUARD
from .traits import (
    ARMY_UPGRADES,
    ECONOMY_UPGRADES,
    RANGED_UNITS,
    SIEGE_UNITS,
    SOLDIERS,
    resources_improved,
    units_improved,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .aims import Aims
    from .state import PolicyState

# Soldiers and villagers grow together: before this many villagers the army waits.
_WORKERS_BEFORE_ARMY = 26
# Siege units stay a small part of the army: they need soldiers around them.
_SIEGE_SHARE = 0.15
# Below this many soldiers more of them are worth more than better ones, by this factor.
_SMALL_ARMY = 20
_UPGRADE_SHARE_IN_SMALL_ARMY = 0.5
# What faster gathering brings per villager, and what an upgrade adds to one unit, in
# resources: an upgrade is worth its price once it brings that much.
_GATHERED_PER_WORKER = 40.0
# A better unit is worth this much more of its own price.
_ADDED_SHARE_OF_PRICE = 0.2
# The units still to come, as a share of those bought so far: lost ones are replaced, and
# an upgrade is worth as much to each of them.
_UNITS_TO_COME = 0.5
# The part of the units a goal asks for that counts before they are trained.
_WANTED_UNITS = 0.5
# How many upgrades of the economy, and of the army, are weighed at a time.
_UPGRADES_OFFERED = 3


def soldiers(state: PolicyState, aims: Aims) -> tuple[str, ...]:
    """The soldiers to train, the best the bank and the buildings allow first.

    A unit a goal asks for, then one whose building stands and that can be paid, then
    the more expensive of two: a price is the game's own measure of a unit's strength.
    """
    offered = [
        UNITS[unit]
        for unit in SOLDIERS
        if state.civilization.offers(UNITS[unit])
        and age_reached(state.age, UNITS[unit].age)
        and (unit not in SIEGE_UNITS or _siege_has_work(state))
    ]
    siege_full = _siege_share(state) >= _SIEGE_SHARE

    def order(spec: ActionSpec) -> tuple[bool, bool, bool, bool, int]:
        return (
            spec.subject in SIEGE_UNITS and siege_full,
            spec.producer not in state.buildings_seen,
            not _payable(spec, state),
            spec.subject not in aims.units,
            -sum(price for _, price in state.civilization.cost_of(spec)),
        )

    return tuple(spec.id for spec in sorted(offered, key=order))


def _siege_has_work(state: PolicyState) -> bool:
    """Whether siege units can go to an enemy's town: one shows, no raid is on, and enough
    soldiers are there to go with them.

    On 2026-12-31 the first soldiers against a raid were 5 petards. They break buildings, and
    riders killed 33 villagers beside them.
    """
    if state.base_in_danger or (state.military or 0) < LARGE_RAID_GUARD:
        return False
    return any(state.town_of(enemy.color) is not None for enemy in state.enemies)


def defenders(state: PolicyState, aims: Aims) -> tuple[str, ...]:
    """The soldiers to train against enemies in the base: those that fight units, not
    buildings, and first those that reach a ship when the enemies are afloat."""
    fighters = [way for way in soldiers(state, aims) if BY_ID[way].subject not in SIEGE_UNITS]
    if state.intruder is None or not state.intruder.afloat:
        return tuple(fighters)
    return tuple(sorted(fighters, key=lambda way: BY_ID[way].subject not in RANGED_UNITS))


def _siege_share(state: PolicyState) -> float:
    """The part of the units bought that are siege units; full while there are few others."""
    bought = sum(state.units_bought.values())
    siege = sum(state.units_bought.get(unit, 0) for unit in SIEGE_UNITS)
    return siege / bought if bought >= _SMALL_ARMY else 1.0


def army_short_of(state: PolicyState, aims: Aims) -> bool:
    """Whether the army is smaller than its share: it grows as the villagers do."""
    if state.military is None or state.villagers is None or not army_buildings_may_rise(state):
        return False
    if state.villagers < _WORKERS_BEFORE_ARMY:
        return False
    grown = min(state.villagers / aims.workers, 1.0)
    return state.military < (POPULATION_LIMIT - aims.workers) * grown


def attacks_possible(state: PolicyState) -> tuple[str, ...]:
    """The enemies to attack once the army is strong enough: the near and weak ones first."""
    if not strong_enough(state):
        return ()
    sightings = [enemy for enemy in state.enemies if enemy.color in ENEMY_COLORS]
    ranked = sorted(sightings, key=lambda enemy: (enemy.distance or 1.0) + enemy.share_left)
    return tuple(attack_action(enemy.color) for enemy in ranked)


def upgrade_values(state: PolicyState, aims: Aims) -> dict[str, float]:
    """The upgrades of the economy and of the army that are worth their price, and what
    each brings for one resource it costs."""
    army = _army_with_goals(state, aims)
    small = (state.military or 0) < _SMALL_ARMY
    army_factor = _UPGRADE_SHARE_IN_SMALL_ARMY if small else 1.0
    economy = {name: _economy_value(name, state) for name in ECONOMY_UPGRADES}
    military = {name: _army_value(name, army, state) * army_factor for name in ARMY_UPGRADES}
    return {
        name: values[name] for values in (economy, military) for name in _best_of(values, state)
    }


def _best_of(values: Mapping[str, float], state: PolicyState) -> list[str]:
    """The upgrades worth their price: the best of all, to save for, and the best of those
    the bank pays for now. Without gold, only the expensive ones were offered."""
    worth_it = sorted(
        (
            name
            for name, value in values.items()
            if value >= 1.0 and _open_upgrade(BY_ID[name], state)
        ),
        key=values.__getitem__,
        reverse=True,
    )
    payable = [name for name in worth_it if _payable(BY_ID[name], state)]
    return list(dict.fromkeys((*worth_it[:1], *payable[:_UPGRADES_OFFERED])))


def _payable(spec: ActionSpec, state: PolicyState) -> bool:
    cost = state.civilization.cost_of(spec)
    return all(state.uncommitted(kind) >= price for kind, price in cost)


def _open_upgrade(spec: ActionSpec, state: PolicyState) -> bool:
    """Whether an upgrade can be bought in this age and wasn't yet."""
    block = blocked_by(spec, state)
    return block is None or block.kind in ("stock", "building")


def _economy_value(action: str, state: PolicyState) -> float:
    """What an economic upgrade brings over the game, for each resource it costs."""
    spec = BY_ID[action]
    workers = sum(state.villager_jobs.get(kind, 0) for kind in resources_improved(spec.subject))
    return workers * _GATHERED_PER_WORKER / _price(spec, state)


def _army_value(action: str, army: Mapping[str, float], state: PolicyState) -> float:
    """What an upgrade adds to the army's units, for each resource it costs."""
    spec = BY_ID[action]
    added = sum(
        army.get(unit, 0) * _price(UNITS[unit], state) * _ADDED_SHARE_OF_PRICE
        for unit in units_improved(spec.subject, state.civilization)
        if army.get(unit, 0)
    )
    return added / _price(spec, state)


def _price(spec: ActionSpec, state: PolicyState) -> float:
    """What a purchase costs in all; endless for one the player can't buy."""
    if not state.civilization.offers(spec):
        return math.inf
    return state.civilization.total_cost_of(spec) or 1.0


def _army_with_goals(state: PolicyState, aims: Aims) -> Mapping[str, float]:
    """The soldiers alive, split as they were bought, those that will replace them, and
    part of those the goals want."""
    bought = sum(state.units_bought.values())
    alive = min((state.military or 0) / bought, 1.0) if bought else 0.0
    counts = {unit: count * (alive + _UNITS_TO_COME) for unit, count in state.units_bought.items()}
    wanted = {unit: count * _WANTED_UNITS for unit, count in aims.units.items()}
    return {unit: counts.get(unit, 0.0) + wanted.get(unit, 0.0) for unit in {*counts, *wanted}}


__all__ = ["army_short_of", "attacks_possible", "defenders", "soldiers", "upgrade_values"]
