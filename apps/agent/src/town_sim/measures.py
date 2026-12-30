"""The numbers a scenario's checks are about, from the true state of the played town."""

from __future__ import annotations

import math
from itertools import groupby, pairwise
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

from .world import RESEARCH_AGES

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .play import Ordered, Played, Sample
    from .scenario import Check, Measure
    from .world import Happening, HappeningKind

_LATELY_SECONDS = 300.0
# Less than this of a resource pays for hardly anything, and more than this is a large stock.
_ALMOST_NONE = 75
_LARGE_STOCK = 2000
# Fewer soldiers than this are scouts, not an army.
_AN_ARMY = 10


class Judged(NamedTuple):
    check: Check
    value: float

    @property
    def holds(self) -> bool:
        return self.check.holds(self.value)


def judge(played: Played) -> tuple[Judged, ...]:
    return tuple(
        Judged(check, measure(played, check.measure, check.of)) for check in played.scenario.checks
    )


def measure(played: Played, name: Measure, of: str = "") -> float:
    return _MEASURES[name](played, of)


def _minutes_missing(played: Played, building: str) -> float:
    """From the first moment it stood."""
    stood = False
    missing = 0.0
    for before, after in pairwise(played.samples):
        stood = stood or before.standing[building] > 0
        if stood and not before.standing[building]:
            missing += after.second - before.second
    return missing / 60


def _minutes_to_stand(played: Played, building: str) -> float:
    """From the start until the first one stands."""
    stands = (each.second / 60 for each in played.samples if each.standing[building])
    return next(stands, math.inf)


def _standing(played: Played, building: str) -> float:
    return played.samples[-1].standing[building]


def _ordered(played: Played, action: str) -> list[Ordered]:
    return [order for order in played.orders if order.action.startswith(action)]


def _orders(played: Played, action: str) -> float:
    return len(_ordered(played, action))


def _orders_after_event(played: Played, action: str) -> float:
    began = _first_event(played)
    return sum(order.second >= began for order in _ordered(played, action))


def _minutes_to_order(played: Played, action: str) -> float:
    began = _first_event(played)
    later = (order.second for order in _ordered(played, action) if order.second >= began)
    return (next(later, math.inf) - began) / 60


def _first_event(played: Played) -> float:
    """The second the first planned event came; the start without one."""
    return next((each.second for each in played.happened if each.kind == "event"), 0.0)


def _age_minute(played: Played, age: str) -> float:
    reached = (
        each.second / 60
        for each in _happened(played, "researched")
        if RESEARCH_AGES.get(each.subject) == age
    )
    return next(reached, math.inf)


def _happened(played: Played, kind: HappeningKind) -> list[Happening]:
    return [each for each in played.happened if each.kind == kind]


def _idle_villager_minutes(played: Played, _of: str) -> float:
    return sum(
        before.idle * (after.second - before.second) / 60
        for before, after in pairwise(played.samples)
    )


def _minutes_without_room(played: Played, _of: str) -> float:
    return sum(
        (after.second - before.second) / 60
        for before, after in pairwise(played.samples)
        if before.lacks_room
    )


def _trained(played: Played, unit: str) -> float:
    return sum(unit in ("", each.subject) for each in _happened(played, "trained"))


def _soldiers_lost(played: Played, _of: str) -> float:
    trained = sum(each.subject != "villager" for each in _happened(played, "trained"))
    return played.samples[0].soldiers + trained - played.samples[-1].soldiers


def _gathered(played: Played, resource: str) -> float:
    return _income(played, resource, since=0.0)


def _gathered_lately(played: Played, resource: str) -> float:
    return _income(played, resource, since=played.samples[-1].second - _LATELY_SECONDS)


def _income(played: Played, resource: str, *, since: float) -> float:
    first = next(sample for sample in played.samples if sample.second >= since)
    now = {str(kind): amount for kind, amount in played.samples[-1].gathered.items()}
    then = {str(kind): amount for kind, amount in first.gathered.items()}
    return now[resource] - then[resource]


def _minutes_short(played: Played, resource: str) -> float:
    return sum(
        (after.second - before.second) / 60
        for before, after in pairwise(played.samples)
        if max(before.bank.values()) >= _LARGE_STOCK and _held(before, resource) < _ALMOST_NONE
    )


def _held(sample: Sample, resource: str) -> int:
    return {str(kind): amount for kind, amount in sample.bank.items()}[resource]


def _upgrades(played: Played, _of: str) -> float:
    return sum(each.subject not in RESEARCH_AGES for each in _happened(played, "researched"))


def _failures_in_a_row(played: Played, action: str) -> float:
    """The longest run of failed orders of one action, without another way in between."""
    runs = groupby(_ordered(played, action), key=lambda order: (order.action, order.worked))
    return max((len(list(run)) for (_, worked), run in runs if not worked), default=0)


def _minutes_army_rests_away(played: Played, _of: str) -> float:
    return sum(
        (after.second - before.second) / 60
        for before, after in pairwise(played.samples)
        if before.resting_away >= _AN_ARMY
    )


def _attacks_on_the_dead(played: Played, _of: str) -> float:
    at_start = {each.color: 0.0 for each in played.scenario.enemies if each.beaten}
    beaten = at_start | {each.subject: each.second for each in _happened(played, "beaten")}
    return sum(
        each.second > beaten.get(each.subject, math.inf) for each in _happened(played, "attack")
    )


def _smallest_attack(played: Played, _of: str) -> float:
    return min((each.soldiers for each in _happened(played, "attack")), default=math.inf)


def _first_attack(played: Played, _of: str) -> float:
    return next((each.soldiers for each in _happened(played, "attack")), 0)


def _enemies_left(played: Played, _of: str) -> float:
    return sum(not each.is_out for each in played.world.neighbours)


_MEASURES: Mapping[Measure, Callable[[Played, str], float]] = MappingProxyType(
    {
        "minutes_missing": _minutes_missing,
        "minutes_to_stand": _minutes_to_stand,
        "standing": _standing,
        "orders": _orders,
        "orders_after_event": _orders_after_event,
        "minutes_to_order": _minutes_to_order,
        "age_minute": _age_minute,
        "villagers": lambda played, _: played.samples[-1].villagers,
        "most_villagers": lambda played, _: max(each.villagers for each in played.samples),
        "idle_villager_minutes": _idle_villager_minutes,
        "idle_villagers": lambda played, _: played.samples[-1].idle,
        "soldiers": lambda played, _: played.samples[-1].soldiers,
        "most_soldiers": lambda played, _: max(each.soldiers for each in played.samples),
        "soldiers_lost": _soldiers_lost,
        "trained": _trained,
        "minutes_without_room": _minutes_without_room,
        "gathered": _gathered,
        "gathered_lately": _gathered_lately,
        "minutes_short": _minutes_short,
        "upgrades": _upgrades,
        "failures_in_a_row": _failures_in_a_row,
        "enemies_left": _enemies_left,
        "minutes_army_rests_away": _minutes_army_rests_away,
        "attacks_on_the_dead": _attacks_on_the_dead,
        "smallest_attack": _smallest_attack,
        "first_attack": _first_attack,
        "alive": lambda played, _: float(played.world.alive),
    }
)

__all__ = ["Judged", "judge", "measure"]
