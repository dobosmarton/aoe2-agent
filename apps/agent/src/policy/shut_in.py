"""Idle villagers that buildings shut in.

Such a villager takes every order and goes nowhere. A moment later it is idle again, and the
key for idle villagers selects it first: on 2026-12-30 one stood between a mill, a monastery
and two houses. Orders came back to it for half an hour, and nobody started the buildings
among them.

The panel names a villager by its last order. A lumberjack that was sent to gold, and stands
idle as a gold miner where it was, did not get away.

Where many villagers wait, one can be taken for another: on 2026-12-30 shepherds stood without
work beside the Town Center, where the new villagers come out. So both vain orders have to go
to one villager, and the second finds it under the name that the first one gave it.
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
# Sooner than this, a villager that walks away is still in its place, and still selected.
_LEAVE_SECONDS = 3.0
# Later than this, a villager can have done the work and come back.
_ORDER_SECONDS = 30.0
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
    # When the villager got the first of the orders that it stands there with.
    since: float

    def fits(self, seen: IdleVillager) -> bool:
        """Whether `seen` stands in the place of this order, under the name that it gives."""
        return seen.work == self.work and _same_place(seen.place, self.villager.place)

    def was_in_vain(self, seen: IdleVillager, now: float) -> bool:
        """Whether `seen` got this order, and stayed. A name from before it proves nothing."""
        renamed = self.work != self.villager.work
        in_time = now - self.since >= _LEAVE_SECONDS and now - self.at <= _ORDER_SECONDS
        return renamed and in_time and self.fits(seen)


@dataclass(frozen=True, slots=True)
class _Gap:
    """A place villagers did not get away from."""

    place: TownPlace
    # What the last vain order made of the villager there.
    named: Work | None = None
    in_vain: int = 0
    shut_until: float = -math.inf

    def after(self, order: _Order, now: float) -> _Gap:
        """This place after one more vain order; one for another villager starts anew."""
        in_vain = self.in_vain + 1 if order.villager.work == self.named else 1
        shut_until = now + _SHUT_IN_SECONDS if in_vain >= _ORDERS_IN_VAIN else self.shut_until
        return _Gap(self.place, order.work, in_vain, shut_until)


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
            self._raise_doubt(vain[-1], now)

    def note_order(self, work: Work, now: float) -> None:
        """The villager selected last was sent away to `work`."""
        villager = self._selected
        if villager is None:
            return
        since = min((order.since for order in self._orders if order.fits(villager)), default=now)
        elsewhere = [
            order for order in self._orders if not _same_place(order.villager.place, villager.place)
        ]
        self._orders = [*elsewhere, _Order(villager, work, now, since)]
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

    def _raise_doubt(self, order: _Order, now: float) -> None:
        place = order.villager.place
        known = next((gap for gap in self._gaps if _same_place(gap.place, place)), _Gap(place))
        others = [gap for gap in self._gaps if gap is not known]
        self._gaps = [*others, known.after(order, now)]


def _same_place(one: TownPlace, other: TownPlace) -> bool:
    return tiles_between(one, other, 1.0) <= _SAME_PLACE_TILES


__all__ = ["IdleVillager", "ShutInWatch", "Work"]
