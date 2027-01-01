"""Hold back a resource reading that jumps until it has held steady for a moment.

A misread digit makes a resource jump: in game 13, 4,383 food read as 35 and
3,021 as 300. Such a reading reached the planner, which thought the bank empty,
and the purchase settlement, which saw a payment that never happened. Of 96 such
episodes, 56 lasted one or two readings, half under 0.65 s. A large jump is held
back as unknown until readings agreeing with it have lasted `_STEADY_SECONDS`, so
a real one arrives that much late, and a passing misread never arrives.

A fall by the price of a purchase that is still open is that purchase, and enters at
once. In 9 games of 2026-12-30 and 31, 80 of the 90 falls held back were such payments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple, Protocol

from .entity_utils import RESOURCE_KINDS

if TYPE_CHECKING:
    from collections.abc import Mapping

# A change larger than this share of the last value, and than the floor, is a jump.
_JUMP_SHARE = 0.5
_JUMP_FLOOR = 200
# How close a later reading must come to a held one to agree with it: income and
# spending go on in between.
_AGREEMENT_SHARE = 0.1
_AGREEMENT_FLOOR = 50
_STEADY_SECONDS = 1.5


class ReadingGate(Protocol):
    """Decides which resource readings enter the game state."""

    def admit(
        self, readings: Mapping[str, object], at: float, owed: Mapping[str, int]
    ) -> tuple[ReadingGate, frozenset[str]]:
        """This gate after `readings` taken at `at`, and the resources held back.

        `owed` is what the open purchases cost of each resource.
        """
        ...


@dataclass(frozen=True, slots=True)
class ExactReadings:
    """Admits every reading: for a scripted world, whose readings are exact."""

    def admit(
        self, readings: Mapping[str, object], at: float, owed: Mapping[str, int]
    ) -> tuple[ExactReadings, frozenset[str]]:
        return self, frozenset()


class Jump(NamedTuple):
    """A jumped reading held back, and when it was first seen."""

    value: int
    since: float


def _empty() -> Mapping[str, int]:
    return MappingProxyType({})


def _no_jumps() -> Mapping[str, Jump]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ReadingFilter:
    """The last accepted value of each resource, and the jumps held back."""

    accepted: Mapping[str, int] = field(default_factory=_empty)
    held: Mapping[str, Jump] = field(default_factory=_no_jumps)

    def admit(
        self, readings: Mapping[str, object], at: float, owed: Mapping[str, int]
    ) -> tuple[ReadingFilter, frozenset[str]]:
        """This filter after `readings` taken at `at`, and the resources held back."""
        accepted = dict(self.accepted)
        held = dict(self.held)
        held_back: set[str] = set()
        for kind in RESOURCE_KINDS:
            value = readings.get(kind)
            if not isinstance(value, int) or isinstance(value, bool):
                continue
            last = accepted.get(kind)
            jump = held.pop(kind, None)
            continued = (
                jump
                if jump is not None and _near(value, jump.value, _AGREEMENT_SHARE, _AGREEMENT_FLOOR)
                else Jump(value, at)
            )
            steady = last is None or _near(value, last, _JUMP_SHARE, _JUMP_FLOOR)
            settled = at - continued.since >= _STEADY_SECONDS
            if steady or settled or _pays(value, last, owed.get(kind, 0)):
                accepted[kind] = value
            else:
                held[kind] = continued
                held_back.add(kind)
        return (
            ReadingFilter(MappingProxyType(accepted), MappingProxyType(held)),
            frozenset(held_back),
        )


def _pays(value: int, last: int | None, owed: int) -> bool:
    """Whether a fall from `last` to `value` is about what is `owed`."""
    if last is None or not owed:
        return False
    return _near(last - value, owed, _AGREEMENT_SHARE, _AGREEMENT_FLOOR)


def _near(value: int, reference: int, share: float, floor: int) -> bool:
    return abs(value - reference) <= max(reference * share, floor)
