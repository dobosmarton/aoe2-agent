"""Idle villagers that buildings shut in.

Such a villager takes every order and goes nowhere. A moment later it is idle again, and the
key for idle villagers selects it first: on 2026-12-30 one stood between a mill, a monastery
and two houses. Orders came back to it for half an hour, and nobody started the buildings
among them.

The panel names a villager by its last order. A lumberjack that was sent to gold, and stands
idle as a gold miner where it was, did not get away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, TypeAlias

from ..entity_utils import ResourceKind
from ..placement_rules import TownPlace, tiles_between

if TYPE_CHECKING:
    from collections.abc import Sequence

# What an order gives a villager to do, and what the panel names it by afterwards.
Work: TypeAlias = ResourceKind | Literal["building"]

# The gap that villager was in let it walk about 1.4 tiles.
_SAME_PLACE_TILES = 2.0
# One vain order can be chance: a source that was used up at once, or the town bell.
_ORDERS_IN_VAIN = 2
# Later than this, a villager can have done the work and come back.
_ORDER_SECONDS = 90.0
# Trees get cut and buildings fall, so somebody tries again after this long.
_SHUT_IN_SECONDS = 180.0


@dataclass(frozen=True, slots=True)
class IdleVillager:
    """An idle villager the agent selected, and what its name says it did last."""

    place: TownPlace
    work: Work | None


@dataclass(frozen=True, slots=True)
class _Order:
    villager: IdleVillager
    work: Work
    at: float

    def was_in_vain(self, seen: IdleVillager, now: float) -> bool:
        """Whether `seen` is the villager that got this order, still in its place."""
        renamed = seen.work == self.work != self.villager.work
        recent = now - self.at <= _ORDER_SECONDS
        return renamed and recent and _same_place(seen.place, self.villager.place)


@dataclass(frozen=True, slots=True)
class _Gap:
    """A place villagers did not get away from."""

    place: TownPlace
    in_vain: int = 0
    shut_until: float = -math.inf


@dataclass(slots=True)
class ShutInWatch:
    """Tells the idle villagers that can't go anywhere from those that can."""

    _selected: IdleVillager | None = None
    _orders: list[_Order] = field(default_factory=list)
    _gaps: list[_Gap] = field(default_factory=list)

    def note_selected(self, villager: IdleVillager | None, now: float) -> None:
        """Take in who the key for idle villagers selected; None when that isn't known."""
        self._selected = villager
        if villager is None:
            return
        vain = [order for order in self._orders if order.was_in_vain(villager, now)]
        self._orders = [order for order in self._orders if order not in vain]
        if vain:
            self._raise_doubt(villager.place, now)

    def note_order(self, work: Work, now: float) -> None:
        """The villager selected last was sent away to `work`."""
        if self._selected is None:
            return
        elsewhere = [
            order
            for order in self._orders
            if not _same_place(order.villager.place, self._selected.place)
        ]
        self._orders = [*elsewhere, _Order(self._selected, work, now)]
        self._selected = None

    def note_nobody_idle(self) -> None:
        """Nobody stands idle, so nobody is shut in; one more vain order proves otherwise."""
        self._gaps = [
            replace(gap, in_vain=min(gap.in_vain, _ORDERS_IN_VAIN - 1), shut_until=-math.inf)
            for gap in self._gaps
        ]

    def is_shut_in(self, place: TownPlace, now: float) -> bool:
        return any(_same_place(gap.place, place) for gap in self._shut(now))

    def count(self, now: float) -> int:
        """How many of the idle villagers are shut in."""
        return len(self._shut(now))

    def _shut(self, now: float) -> Sequence[_Gap]:
        return [gap for gap in self._gaps if now < gap.shut_until]

    def _raise_doubt(self, place: TownPlace, now: float) -> None:
        known = next((gap for gap in self._gaps if _same_place(gap.place, place)), _Gap(place))
        others = [gap for gap in self._gaps if gap is not known]
        in_vain = known.in_vain + 1
        shut_until = now + _SHUT_IN_SECONDS if in_vain >= _ORDERS_IN_VAIN else known.shut_until
        self._gaps = [*others, _Gap(place, in_vain, shut_until)]


def _same_place(one: TownPlace, other: TownPlace) -> bool:
    return tiles_between(one, other, 1.0) <= _SAME_PLACE_TILES


__all__ = ["IdleVillager", "ShutInWatch", "Work"]
