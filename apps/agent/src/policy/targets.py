"""Which enemies attacks took nothing from, so the army stops going there.

A player that is out of the game leaves squares on the minimap that no attack removes:
on 2026-12-27 the army went 17 times to a player that was already out. An enemy whose
squares didn't change over several attacks is left alone for a while, longer each time.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..players import EnemyColor

# Orders this close together are one attack: soldiers trained since join the first.
_SAME_ATTACK_SECONDS = 90.0
# How long an attack gets to march and to change something.
_RESULT_SECONDS = 120.0
_ATTACKS_BEFORE_REST = 2
_FIRST_REST_SECONDS = 300.0
_LONGEST_REST_SECONDS = 1200.0
# Units cover and uncover a few pixels: a smaller change than this is none.
_SAME_AREA_SHARE = 0.1
_SAME_AREA_PIXELS = 2


@dataclass(frozen=True, slots=True)
class _Attacks:
    """The attacks in a row that left an enemy as it was."""

    area: int
    count: int
    last_at: float

    def left_unchanged(self, area: int) -> bool:
        tolerance = max(self.area * _SAME_AREA_SHARE, _SAME_AREA_PIXELS)
        return abs(area - self.area) <= tolerance

    def resting(self, now: float) -> bool:
        """Whether enough attacks changed nothing, and the wait since isn't over."""
        rounds = self.count - _ATTACKS_BEFORE_REST
        if rounds < 0:
            return False
        rest = min(_FIRST_REST_SECONDS * 2.0**rounds, _LONGEST_REST_SECONDS)
        return _RESULT_SECONDS <= now - self.last_at < rest


@dataclass(slots=True)
class TargetBook:
    _attacks: dict[EnemyColor, _Attacks] = field(default_factory=dict)

    def note_attack(self, color: EnemyColor, area: int, at: float) -> None:
        """Count an attack on `color`, whose squares cover `area` pixels now."""
        earlier = self._attacks.get(color)
        if earlier is None or not earlier.left_unchanged(area):
            self._attacks[color] = _Attacks(area, 1, at)
        elif at - earlier.last_at >= _SAME_ATTACK_SECONDS:
            self._attacks[color] = replace(earlier, count=earlier.count + 1, last_at=at)

    def fruitless(self, areas: Mapping[EnemyColor, int], now: float) -> frozenset[EnemyColor]:
        """The enemies to leave alone now, given the pixels each one covers."""
        return frozenset(
            color
            for color, attacks in self._attacks.items()
            if attacks.resting(now) and attacks.left_unchanged(areas.get(color, 0))
        )


__all__ = ["TargetBook"]
