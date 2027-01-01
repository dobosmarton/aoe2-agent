"""Soldiers: where they march, who fights whom, and what raiders do to a town.

A fight is a matter of strength: each side loses soldiers as fast as the other is strong.
The numbers fit the raids of the recorded games. On 2026-12-28 about 30 raiders killed 40
villagers and took a castle and 6 other buildings in 5 minutes.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..policy.catalog import RESEARCH, UNITS, age_reached
from ..policy.traits import ARMY_UPGRADES, SIEGE_UNITS

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping
    from random import Random

    from ..game_profile import PlayerColor
    from ..players import EnemyColor, MapPlace
    from .scenario import AgeName, RaiderKind

# Map widths a soldier walks in a second, and a siege unit.
_STEP = 0.0055
_SIEGE_STEP = 0.0035
# Soldiers this close to a place are there.
AT_PLACE = 0.03
# One unit of strength takes one from the other side in this many seconds.
SECONDS_TO_KILL = 25.0
# What a unit is worth in a fight: its price, against one of this price.
_PRICE_OF_ONE = 100.0
_SIEGE_IN_A_FIGHT = 0.2
_UPGRADE_ADDS = 0.05
# The minute of the game by which the enemies were in each age. On 2026-12-31 the score list
# showed all 4 in the Castle Age at minute 15 and in the Imperial Age at minute 22.
_ENEMY_AGE_MINUTES: Mapping[AgeName, float] = MappingProxyType(
    {"Dark Age": 0.0, "Feudal Age": 8.0, "Castle Age": 15.0, "Imperial Age": 22.0}
)
# The minimap pixels of a town one unit of strength takes in a second, and siege units.
_RAZED_PER_SECOND = 0.012
_SIEGE_RAZES: Mapping[str, float] = MappingProxyType(
    {"battering_ram": 6.0, "petard": 4.0, "mangonel": 2.0, "scorpion": 1.0, "trebuchet": 0.0}
)
_AIMED_TREBUCHET_RAZES = 8.0
# The strength of a building that shoots.
SHOOTS: Mapping[str, float] = MappingProxyType({"castle": 7.0, "tower": 2.0, "town_center": 2.0})
# What a unit is worth against riders, for its price. Two spearmen cost less than a knight
# and beat it; archers and skirmishers do it hardly any harm.
_AGAINST_RIDERS: Mapping[str, float] = MappingProxyType(
    {"spearman": 1.2, "militia": 0.65, "archer": 0.4, "skirmisher": 0.2}
)
_RIDERS = frozenset({"knight", "scout_cavalry"})
# What raiders need for a villager, and for a building, in seconds of one's strength.
# Riders catch those that run: on 2026-12-29 about 12 of them killed 35 in 3 minutes.
_SECONDS_PER_VILLAGER = 260.0
_RIDERS_KILL_FASTER = 3.0
_TOUGH: Mapping[str, float] = MappingProxyType(
    {"house": 350.0, "castle": 4500.0, "town_center": 2600.0, "tower": 1200.0}
)
_TOUGH_OTHERS = 900.0
# The minimap pixels of a town that soldiers beside it uncover in a second: on 2026-12-30
# three groups of them took about 3 minutes to see one of 500.
_SEEN_PER_SECOND = 2.5
# A town smaller than this share of what it was is beaten.
_BEATEN_SHARE = 0.05


@dataclass(slots=True)
class Squad:
    """Soldiers that move together."""

    color: PlayerColor
    units: Counter[str]
    place: MapPlace
    # Where they march to; None once there.
    goal: MapPlace | None = None
    # Whether they were told to fight what is near, or only shoot back.
    ordered: bool = False
    # Whether they stand where they can't carry out their order to the end: until the next one
    # the game doesn't call them idle.
    stuck: bool = False
    # Whether they are ships: no soldier reaches those.
    afloat: bool = False
    # The second until which they only look around: they harm nobody, and nobody catches
    # them. None for those that came to fight.
    scouts_until: float | None = None
    # The place outside the base they keep to; None for those that come into it.
    post: MapPlace | None = None
    # The minimap pixels that show of them outside the base; None for all of them.
    glimpsed: float | None = None
    wounds: float = 0.0

    @property
    def size(self) -> int:
        return self.units.total()

    def is_done_scouting(self, second: float) -> bool:
        return self.scouts_until is not None and self.scouts_until <= second

    def march(self, goal: MapPlace) -> None:
        """Go to `goal`, and fight what is near on the way."""
        self.goal, self.ordered, self.stuck = goal, True, False

    def is_at(self, place: MapPlace, reach: float = AT_PLACE) -> bool:
        return math.dist(self.place, place) <= reach

    def move(self, seconds: float) -> None:
        if self.goal is None:
            return
        left = math.dist(self.place, self.goal)
        step = (_SIEGE_STEP if self.units.keys() & SIEGE_UNITS else _STEP) * seconds
        if left <= step:
            self.place, self.goal = self.goal, None
            return
        self.place = (
            self.place[0] + (self.goal[0] - self.place[0]) * step / left,
            self.place[1] + (self.goal[1] - self.place[1]) * step / left,
        )


@dataclass(slots=True)
class Neighbour:
    """An enemy: its town, the soldiers in it, and when it attacks next."""

    color: EnemyColor
    place: MapPlace
    size: float
    soldiers: float
    soldiers_per_minute: float
    hidden: bool = False
    # The minimap pixels that show of its town while nobody was near it; None once seen.
    glimpsed: float | None = None
    untouchable: bool = False
    # Seconds; infinite for one that never attacks.
    next_raid: float = math.inf
    raid_every: tuple[float, float] = (math.inf, math.inf)
    raid_share: tuple[float, float] = (0.0, 0.0)
    raiders: RaiderKind = "soldier"
    full_size: float = field(init=False)

    def __post_init__(self) -> None:
        self.full_size = self.size

    @property
    def is_out(self) -> bool:
        return self.size <= self.full_size * _BEATEN_SHARE

    def be_seen(self, seconds: float) -> None:
        """Soldiers are near: more of the town comes on the minimap, until all of it is."""
        self.hidden = False
        if self.glimpsed is None:
            return
        self.glimpsed += _SEEN_PER_SECOND * seconds
        if self.glimpsed >= self.size:
            self.glimpsed = None


def strength(units: Counter[str], researched: Collection[str], *, riders: float = 0.0) -> float:
    """What soldiers are worth in a fight with units, of which `riders` is the share that
    rides."""
    return upgrade_factor(researched) * sum(
        count * _worth(unit) * (1 - riders + riders * _AGAINST_RIDERS.get(unit, 1.0))
        for unit, count in units.items()
    )


def upgrade_factor(researched: Collection[str]) -> float:
    """What a soldier is worth with these upgrades, against one without any."""
    upgrades = sum(f"research_{name}" in _ARMY_UPGRADES for name in researched)
    return 1 + _UPGRADE_ADDS * upgrades


def minute_of_age(age: AgeName) -> float:
    """The minute of the game by which the enemies are in `age`."""
    return _ENEMY_AGE_MINUTES[age]


def enemy_upgrades(minute: float) -> frozenset[str]:
    """What the enemies researched for their soldiers by that minute of the game."""
    return _upgrades_before(_enemy_age(minute))


def _enemy_age(minute: float) -> AgeName:
    reached: list[AgeName] = [age for age, since in _ENEMY_AGE_MINUTES.items() if since <= minute]
    return max(reached, key=minute_of_age)


@cache
def _upgrades_before(age: AgeName) -> frozenset[str]:
    """Every army upgrade that the ages before `age` offer.

    Without them a raid like that of 2026-12-31 killed 18 of 86 villagers in 3 minutes. With
    them it kills 46, and in the game it killed 31 of 89.
    """
    return frozenset(
        name
        for name, spec in RESEARCH.items()
        if spec.id in _ARMY_UPGRADES and spec.age != age and age_reached(age, spec.age)
    )


def share_of_riders(squads: Iterable[Squad]) -> float:
    """The part of the soldiers in `squads` that rides."""
    units = sum((squad.units for squad in squads), Counter[str]())
    return sum(units[unit] for unit in _RIDERS) / units.total() if units else 0.0


def seconds_per_villager(riders: float) -> float:
    """What raiders need for a villager, when `riders` is the share of them that rides."""
    return _SECONDS_PER_VILLAGER / (1 + riders * (_RIDERS_KILL_FASTER - 1))


def razing(units: Counter[str], aimed_trebuchets: int) -> float:
    """How fast soldiers take a town down, in minimap pixels a second."""
    siege = sum(count * _SIEGE_RAZES.get(unit, 0.0) for unit, count in units.items())
    trebuchets = aimed_trebuchets * _AIMED_TREBUCHET_RAZES
    return (strength(units, ()) + siege + trebuchets) * _RAZED_PER_SECOND


@dataclass(frozen=True, slots=True)
class Fight:
    """Raiders, and the soldiers that fight them."""

    raid: Squad
    defenders: tuple[Squad, ...]
    # What the defenders are worth against these raiders, and what the raiders are.
    power: float
    raid_power: float

    @property
    def power_left(self) -> float:
        """The strength the raiders have for the town: less while they have to fight."""
        if not self.raid_power:
            return 0.0
        return self.raid_power * self.raid_power / (self.raid_power + self.power)


def hurt(squads: Iterable[Squad], power: float, seconds: float, rng: Random) -> int:
    """Take soldiers from `squads` for an enemy of `power`; how many fell."""
    alive = [squad for squad in squads if squad.size]
    if not alive:
        return 0
    fell = 0
    squad = max(alive, key=lambda each: each.size)
    squad.wounds += power * seconds / SECONDS_TO_KILL
    while squad.size:
        unit = rng.choices(list(squad.units), list(squad.units.values()))[0]
        if squad.wounds < _worth(unit):
            break
        squad.wounds -= _worth(unit)
        squad.units[unit] -= 1
        squad.units += Counter()
        fell += 1
    return fell


def without_siege(squad: Squad) -> tuple[Squad, Squad]:
    """The soldiers of `squad` that fight units, and its siege units, which stay."""
    siege = Counter({unit: count for unit, count in squad.units.items() if unit in SIEGE_UNITS})
    fighters = replace(squad, units=squad.units - siege)
    return fighters, replace(squad, units=siege, wounds=0.0)


def split_guard(squads: Iterable[Squad], guard: int) -> tuple[list[Squad], list[Squad]]:
    """Up to `guard` soldiers of `squads` that fight units, who stay, and all the others."""
    staying: list[Squad] = []
    leaving: list[Squad] = []
    for squad in squads:
        fighters = [unit for unit in squad.units.elements() if unit not in SIEGE_UNITS]
        still_needed = guard - sum(each.size for each in staying)
        stays = Counter(fighters[:still_needed])
        staying.append(replace(squad, units=stays, wounds=0.0))
        leaving.append(replace(squad, units=squad.units - stays))
    return [each for each in staying if each.size], [each for each in leaving if each.size]


def toughness(building: str) -> float:
    return _TOUGH.get(building, _TOUGH_OTHERS)


def joined(squads: Iterable[Squad]) -> list[Squad]:
    """`squads` without empty ones; those that stand at one place are one squad."""
    kept: list[Squad] = []
    for squad in squads:
        if not squad.size:
            continue
        beside = next((each for each in kept if _together(each, squad)), None)
        if beside is None:
            kept.append(replace(squad, units=Counter(squad.units)))
        else:
            beside.units += squad.units
    return kept


def _together(one: Squad, other: Squad) -> bool:
    return (
        one.goal is None
        and other.goal is None
        and one.ordered == other.ordered
        and one.stuck == other.stuck
        and one.is_at(other.place)
    )


def _worth(unit: str) -> float:
    """Raiders of no one kind are named `soldier` and worth 1."""
    spec = UNITS.get(unit)
    if spec is None or not spec.cost:
        return 1.0
    price = sum(amount for _, amount in spec.cost) / _PRICE_OF_ONE
    return price * _SIEGE_IN_A_FIGHT if unit in SIEGE_UNITS else price


_ARMY_UPGRADES = frozenset(ARMY_UPGRADES)

__all__ = [
    "AT_PLACE",
    "SECONDS_TO_KILL",
    "SHOOTS",
    "Neighbour",
    "Squad",
    "enemy_upgrades",
    "hurt",
    "joined",
    "minute_of_age",
    "razing",
    "seconds_per_villager",
    "share_of_riders",
    "split_guard",
    "strength",
    "toughness",
    "upgrade_factor",
    "without_siege",
]
