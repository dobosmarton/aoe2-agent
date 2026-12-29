"""The whole world of a scenario, and what a second changes in it."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from random import Random
from typing import TYPE_CHECKING, Literal, NamedTuple, TypeAlias

from ..entity_utils import RESOURCE_KINDS
from ..players import OWN_COLOR
from ..policy.catalog import RESEARCH
from ..policy.traits import WORKER_HOME
from .town import Building, MineState, OwnTown
from .war import (
    SECONDS_PER_VILLAGER,
    SECONDS_TO_KILL,
    SHOOTS,
    Neighbour,
    Squad,
    hurt,
    joined,
    razing,
    strength,
    toughness,
)

if TYPE_CHECKING:
    from ..players import EnemyColor, MapPlace
    from .scenario import Drawn, Enemy, Event, Mine, Scenario

# The base lies off the middle, as in a game, so that there is room for far places.
_BASE: MapPlace = (0.35, 0.5)
# How far raiders and defenders reach from the middle of the base.
NEAR_BASE = 0.2
# Soldiers see this far.
_SIGHT = 0.15
RESEARCH_AGES = {
    "feudal_age": "Feudal Age",
    "castle_age": "Castle Age",
    "imperial_age": "Imperial Age",
}
# The share of soldiers that join a fight at the base nobody sent them to.
_JOIN_UNASKED = 0.35
# Most soldiers an enemy keeps in its town.
_MOST_SOLDIERS = 60.0
_RAIDER = "soldier"
# How far raiders wander between the houses in a second.
_WANDER = 0.012

HappeningKind: TypeAlias = Literal[
    "built",
    "lost",
    "trained",
    "researched",
    "raid",
    "attack",
    "beaten",
    "villager_died",
    "event",
]


class Happening(NamedTuple):
    """Something that truly happened, whether the agent knows it or not."""

    second: float
    kind: HappeningKind
    subject: str = ""
    # How many soldiers a raid or an attack has.
    soldiers: int = 0


@dataclass(slots=True)
class World:
    town: OwnTown
    neighbours: list[Neighbour]
    rng: Random
    dark: list[MapPlace] = field(default_factory=list)
    army: list[Squad] = field(default_factory=list)
    raiders: list[Squad] = field(default_factory=list)
    # Events still to come, each with its second.
    schedule: list[tuple[float, Event]] = field(default_factory=list)
    second: float = 0.0
    # Whether a siege unit that stands packed was told what to attack.
    siege_aimed: bool = False
    happened: list[Happening] = field(default_factory=list)
    # The last second raiders did harm in the base.
    harmed_at: float = -math.inf
    _harm: float = 0.0
    # Buildings that stand since the last time somebody asked.
    _finished: list[Building] = field(default_factory=list)

    # ── What there is ─────────────────────────────────────────────────────

    @property
    def soldiers(self) -> int:
        return sum(squad.size for squad in self.army)

    @property
    def population(self) -> int:
        return self.town.villagers + self.soldiers

    @property
    def alive(self) -> bool:
        return bool(self.town.villagers) and self.town.count(WORKER_HOME) > 0

    @property
    def won(self) -> bool:
        """Whether every enemy is beaten; a scenario without one can't be won."""
        return bool(self.neighbours) and all(each.is_out for each in self.neighbours)

    @property
    def beaten(self) -> frozenset[EnemyColor]:
        return frozenset(each.color for each in self.neighbours if each.is_out)

    def neighbour(self, color: EnemyColor) -> Neighbour:
        return next(each for each in self.neighbours if each.color == color)

    def idle_squads(self) -> list[Squad]:
        """The squads that neither march nor fight."""
        return [squad for squad in self.army if squad.goal is None and not self._fights(squad)]

    @property
    def resting_away(self) -> int:
        """How many soldiers stand idle away from the base."""
        return sum(squad.size for squad in self.idle_squads() if not self.near_base(squad))

    def near_base(self, squad: Squad) -> bool:
        return squad.is_at(self.town.place, NEAR_BASE)

    def _fights(self, squad: Squad) -> bool:
        if self.near_base(squad):
            return squad.ordered and any(self.near_base(raid) for raid in self.raiders)
        return any(self._attacks(squad, each) for each in self.neighbours)

    def _attacks(self, squad: Squad, enemy: Neighbour) -> bool:
        return not enemy.is_out and not enemy.untouchable and squad.is_at(enemy.place)

    # ── What a second changes ─────────────────────────────────────────────

    def pass_time(self, seconds: float) -> None:
        self.second += seconds
        self._happen_as_planned()
        self._work(seconds)
        self._neighbours_grow(seconds)
        for squad in (*self.army, *self.raiders):
            squad.move(seconds)
        self._look_around()
        self._fight_at_base(seconds)
        self._fight_at_towns(seconds)
        self.army = joined(self.army)
        self.raiders = [raid for raid in self.raiders if raid.size]

    def take_finished(self) -> list[Building]:
        """The buildings that stand since the last call."""
        finished, self._finished = self._finished, []
        return finished

    def note_attack(self, color: EnemyColor, soldiers: int) -> None:
        self._note("attack", color, soldiers)

    def _note(self, kind: HappeningKind, subject: str = "", soldiers: int = 0) -> None:
        self.happened.append(Happening(self.second, kind, subject, soldiers))

    def _work(self, seconds: float) -> None:
        self.town.gather(seconds)
        for building in self.town.construct(seconds):
            self._note("built", building.kind)
            self._finished.append(building)
        for name in self.town.produce(seconds, self.population):
            self._deliver(name)

    def _deliver(self, name: str) -> None:
        if name in RESEARCH:
            self.town.researched.add(name)
            self.town.age = RESEARCH_AGES.get(name, self.town.age)
            self._note("researched", name)
            return
        self._note("trained", name)
        if name == "villager":
            self.town.idle += 1
        else:
            self.army.append(Squad(OWN_COLOR, Counter({name: 1}), self.town.place))

    def _neighbours_grow(self, seconds: float) -> None:
        for each in self.neighbours:
            if each.is_out:
                continue
            grown = each.soldiers + each.soldiers_per_minute * seconds / 60
            each.soldiers = min(grown, _MOST_SOLDIERS)
            if self.second >= each.next_raid:
                share = self.rng.uniform(*each.raid_share)
                each.next_raid = self.second + 60 * self.rng.uniform(*each.raid_every)
                self.start_raid(each.color, round(each.soldiers * share))
                each.soldiers *= 1 - share

    def start_raid(self, color: EnemyColor, soldiers: int) -> None:
        if soldiers <= 0:
            return
        self._note("raid", color, soldiers)
        raid = Squad(color, Counter({_RAIDER: soldiers}), self.neighbour(color).place)
        raid.march(self.town.place)
        self.raiders.append(raid)

    def _look_around(self) -> None:
        """What soldiers see is on the minimap from then on."""
        for squad in self.army:
            self.dark = [place for place in self.dark if not squad.is_at(place, _SIGHT)]
            for each in (*self.neighbours, *self.town.mines):
                if squad.is_at(each.place, _SIGHT):
                    each.hidden = False

    # ── Fights ────────────────────────────────────────────────────────────

    def _fight_at_base(self, seconds: float) -> None:
        raids = [raid for raid in self.raiders if self.near_base(raid)]
        if not raids:
            self._stand_down()
            return
        raid_power = sum(strength(raid.units, ()) for raid in raids)
        defenders = [squad for squad in self.army if self.near_base(squad)]
        sent = sum(self._strength(squad) for squad in defenders if squad.ordered)
        unasked = sum(self._strength(squad) for squad in defenders if not squad.ordered)
        fighting = sent + unasked * _JOIN_UNASKED
        shooting = sum(self.town.count(kind) * power for kind, power in SHOOTS.items())
        hurt(raids, fighting + shooting, seconds, self.rng)
        hurt(defenders, raid_power if fighting else 0.0, seconds, self.rng)
        # Raiders that have to fight do less harm.
        free = raid_power * raid_power / (raid_power + fighting)
        self._ravage(free, seconds)
        for raid in raids:
            if raid.goal is None:
                raid.place = self._wander(raid.place)

    def _stand_down(self) -> None:
        for squad in self.army:
            if squad.goal is None and self.near_base(squad):
                squad.ordered = False

    def _strength(self, squad: Squad) -> float:
        return strength(squad.units, self.town.researched)

    def _ravage(self, power: float, seconds: float) -> None:
        """What raiders of `power` do to villagers and buildings."""
        self.harmed_at = self.second
        self._harm += power * seconds
        while self._harm >= SECONDS_PER_VILLAGER:
            self._harm -= SECONDS_PER_VILLAGER
            if self.town.lose_villager(self.rng):
                self._note("villager_died")
        target = self._building_under_attack()
        if target is None:
            return
        target.life -= power * seconds / toughness(target.kind)
        if target.life <= 0:
            self.lose(target)

    def _building_under_attack(self) -> Building | None:
        """The one hit already, or any other."""
        if not self.town.buildings:
            return None
        weakest = min(self.town.buildings, key=lambda each: each.life)
        return weakest if weakest.life < 1.0 else self.rng.choice(self.town.buildings)

    def lose(self, building: Building) -> None:
        self.town.buildings.remove(building)
        self.town.idle += building.has_builder + building.has_repairer
        self._note("lost", building.kind)
        if building.mine is None:
            return
        building.mine.camp = False
        self.town.idle += building.mine.workers
        building.mine.workers = 0

    def _wander(self, place: MapPlace) -> MapPlace:
        x, y = (axis + self.rng.uniform(-_WANDER, _WANDER) for axis in place)
        if math.dist((x, y), self.town.place) > NEAR_BASE / 2:
            return place
        return (x, y)

    def _fight_at_towns(self, seconds: float) -> None:
        for enemy in self.neighbours:
            attackers = [squad for squad in self.army if self._attacks(squad, enemy)]
            if not attackers:
                continue
            power = sum(self._strength(squad) for squad in attackers)
            before = enemy.soldiers
            enemy.soldiers = max(before - power * seconds / SECONDS_TO_KILL, 0.0)
            hurt(attackers, before + SHOOTS[WORKER_HOME], seconds, self.rng)
            if enemy.soldiers <= 0:
                razed = sum(
                    razing(squad.units, self._aimed_trebuchets(squad)) for squad in attackers
                )
                enemy.size = max(enemy.size - razed * seconds, 0.0)
            if enemy.is_out:
                self._note("beaten", enemy.color)

    def _aimed_trebuchets(self, squad: Squad) -> int:
        return squad.units["trebuchet"] if self.siege_aimed else 0

    # ── Planned events ────────────────────────────────────────────────────

    def _happen_as_planned(self) -> None:
        due = [event for second, event in self.schedule if second <= self.second]
        self.schedule = [each for each in self.schedule if each[0] > self.second]
        for event in due:
            self._note("event")
            self._apply(event)

    def _apply(self, event: Event) -> None:
        if event.lose is not None:
            for building in [each for each in self.town.buildings if each.kind == event.lose]:
                self.lose(building)
        if event.raid is not None:
            self.start_raid(event.raid.color, round(self.rng.uniform(*event.raid.soldiers)))
        if event.villagers_die is not None:
            for _ in range(round(self.rng.uniform(*event.villagers_die))):
                self.town.lose_villager(self.rng)
        for mine in self.town.mines:
            if mine.kind == event.mines_end and mine.camp:
                mine.amount = min(mine.amount, 1.0)


def world_of(scenario: Scenario, seed: int) -> World:
    """The start of one run: every range gets its number from `seed`."""
    rng = Random(seed)
    town = _town_of(scenario, rng)
    world = World(
        town=town,
        neighbours=[_neighbour(enemy, rng) for enemy in scenario.enemies],
        rng=rng,
        schedule=[(60 * rng.uniform(*event.minute), event) for event in scenario.events],
    )
    hidden = [each.place for each in (*world.neighbours, *town.mines) if each.hidden]
    world.dark = [*hidden, *(_anywhere(rng) for _ in range(scenario.dark_places))]
    start = scenario.town
    if start.soldiers:
        away = start.soldiers_at
        place = town.place if away is None else world.neighbour(away).place
        world.army.append(Squad(OWN_COLOR, Counter(start.soldiers), place))
    return world


def _town_of(scenario: Scenario, rng: Random) -> OwnTown:
    """The agent's own town at the start, with its buildings up and its villagers at work."""
    start = scenario.town
    town = OwnTown(
        place=_BASE,
        age=start.age,
        bank={kind: rng.uniform(*start.bank.get(kind, (0, 0))) for kind in RESOURCE_KINDS},
        mines=[_mine(mine, rng) for mine in scenario.mines],
        wild_food=rng.uniform(*start.wild_food),
        farms=start.farms,
        researched=set(start.researched),
    )
    for kind, count in start.buildings.items():
        for _ in range(count):
            town.add(kind)
    camps = [building for building in town.buildings if building.kind == "mining_camp"]
    for camp, mine in zip(camps, (mine for mine in town.mines if mine.camp), strict=False):
        camp.mine = mine
    for kind, count in start.workers.items():
        town.idle += count
        for _ in range(count):
            town.send_idle(kind)
    town.idle += start.idle
    return town


def _mine(mine: Mine, rng: Random) -> MineState:
    return MineState(
        kind=mine.kind,
        place=_around(_BASE, mine.distance, rng),
        amount=rng.uniform(*mine.amount),
        camp=mine.camp,
        hidden=mine.hidden,
        room=mine.room,
    )


def _neighbour(enemy: Enemy, rng: Random) -> Neighbour:
    neighbour = Neighbour(
        color=enemy.color,
        place=_around(_BASE, enemy.distance, rng),
        size=rng.uniform(*enemy.size),
        soldiers=rng.uniform(*enemy.soldiers),
        soldiers_per_minute=rng.uniform(*enemy.soldiers_per_minute),
        hidden=enemy.hidden,
        untouchable=enemy.untouchable,
    )
    if enemy.beaten:
        neighbour.size = neighbour.soldiers = 0.0
    if enemy.raids is not None:
        neighbour.next_raid = 60 * rng.uniform(*enemy.raids.first)
        neighbour.raid_every = enemy.raids.every
        neighbour.raid_share = enemy.raids.share
    return neighbour


def _around(middle: MapPlace, distance: Drawn, rng: Random) -> MapPlace:
    """A place that far from `middle`, on the map, in any direction."""
    while True:
        angle, away = rng.uniform(0, math.tau), rng.uniform(*distance)
        place = (middle[0] + away * math.cos(angle), middle[1] + away * math.sin(angle))
        if all(0.02 <= axis <= 0.98 for axis in place):
            return place


def _anywhere(rng: Random) -> MapPlace:
    return (rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95))


__all__ = ["NEAR_BASE", "RESEARCH_AGES", "Happening", "World", "world_of"]
