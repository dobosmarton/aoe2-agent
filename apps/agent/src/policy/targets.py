"""Which enemy the army goes to next, and which ones attacks took nothing from.

A player that is out of the game leaves squares on the minimap that no attack removes:
on 2026-12-27 the army went 17 times to a player that was already out. An enemy whose
squares didn't change over several attacks is left alone for a while, longer each time.

Of the others the neighbours go first: on 2026-12-30 the army went to the furthest of four
enemies, and the nearest one won the game.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, TypeAlias

from ..players import ENEMY_COLORS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..players import EnemyColor, PlayerGroup
    from .state import PolicyState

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
# An enemy at most this much further away than the nearest one, in map widths, is about as
# near.
_ABOUT_AS_NEAR = 0.1
# Less than this many minimap pixels can be soldiers on their way: 10 of them cover as much.
_TOWN_AREA = 80

_Towns: TypeAlias = "dict[EnemyColor, PlayerGroup]"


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


def next_targets(state: PolicyState) -> frozenset[EnemyColor]:
    """The enemies the army can turn to: the one it fought last while that one still stands,
    and else the nearest whose town shows, with those about as near."""
    towns = _towns_to_attack(state)
    fought = state.last_attack.color if state.last_attack is not None else None
    if fought in towns:
        return frozenset({fought})
    shown: _Towns = {color: town for color, town in towns.items() if town.area >= _TOWN_AREA}
    return _nearest(shown or towns, state.own_base)


def _nearest(towns: _Towns, base: PlayerGroup | None) -> frozenset[EnemyColor]:
    """The enemies whose towns are nearest to `base`, or all of them without one."""
    if base is None or not towns:
        return frozenset(towns)
    limit = min(map(base.distance_to, towns.values())) + _ABOUT_AS_NEAR
    return frozenset(color for color, town in towns.items() if base.distance_to(town) <= limit)


def _towns_to_attack(state: PolicyState) -> _Towns:
    """The enemies on the minimap that an attack can change, and where each one is."""
    towns: _Towns = {}
    for color in ENEMY_COLORS:
        town = state.town_of(color)
        if town is not None and color not in state.fruitless_targets:
            towns[color] = town
    return towns


__all__ = ["TargetBook", "next_targets"]
