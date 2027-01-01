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
    SECONDS_TO_KILL,
    SHOOTS,
    Fight,
    Neighbour,
    Squad,
    enemy_upgrades,
    hurt,
    joined,
    minute_of_age,
    razing,
    seconds_per_villager,
    share_of_riders,
    strength,
    toughness,
    upgrade_factor,
)

if TYPE_CHECKING:
    from ..players import EnemyColor, MapPlace
    from .scenario import Drawn, Enemy, Event, Mine, Raid, RaiderKind, Scenario, Town

# The base lies off the middle, as in a game, so that there is room for far places.
_BASE: MapPlace = (0.35, 0.5)
# How far raiders and defenders reach from the middle of the base.
NEAR_BASE = 0.2
# Ships sail around the base this far from its middle, by this angle in a second. Soldiers
# further out than the shore stand in the water.
_SEA_LANE = 0.16
_SAILING_SPEED = 0.012
_SHORE = 0.13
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
_SHIP = "ship"
_SCOUT = "scout_cavalry"
# Soldiers in the base fight the raiders this close to them, and see no others.
_FIGHT_REACH = 0.05
# Raiders nobody fights stay in one part of the base for this long.
_RAID_STAYS_SECONDS = 20.0
# A group that keeps to a place outside the base moves about this far around it.
_POST_REACH = 0.03
# How far from the middle of the base the army gathers.
_GATHERED = (0.12, 0.12)
# How far from the middle of the base scouts look around.
_SCOUTED = (0.0, NEAR_BASE / 2)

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
    # The minute of the game at second 0: the enemies are as far as they were by then.
    started_at_minute: float = 0.0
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
        """The squads that the game calls idle: they neither march nor fight."""
        waiting = (squad for squad in self.army if squad.goal is None and not squad.stuck)
        return [squad for squad in waiting if not self._fights(squad)]

    @property
    def resting_away(self) -> int:
        """How many soldiers stand idle away from the base."""
        return sum(squad.size for squad in self.idle_squads() if not self.near_base(squad))

    def near_base(self, squad: Squad) -> bool:
        return squad.is_at(self.town.place, NEAR_BASE)

    def _fights(self, squad: Squad) -> bool:
        """Whether `squad` has an enemy at hand, or tries to reach one."""
        at_hand = self._raid_beside(squad) is not None
        if squad.ordered and (at_hand or self._runs_after_somebody(squad)):
            return True
        return any(self._attacks(squad, each) for each in self.neighbours)

    def _runs_after_somebody(self, squad: Squad) -> bool:
        """Whether `squad` tries to reach enemies that it never gets to."""
        return self._wades(squad) or self._chases(squad)

    def _chases(self, squad: Squad) -> bool:
        """Whether `squad` runs after scouts in the base. On 2026-12-30 a few enemies there
        kept about 90 soldiers busy for 5 minutes."""
        scouts_near = any(
            raid.scouts_until is not None and self.near_base(raid) for raid in self.raiders
        )
        return scouts_near and self.near_base(squad)

    def _wades(self, squad: Squad) -> bool:
        """Whether `squad` stands in the water beside the base, where it reaches no ship. On
        2026-12-29 about 50 soldiers did for 10 minutes."""
        ships_near = any(raid.afloat and self.near_base(raid) for raid in self.raiders)
        in_the_water = self.near_base(squad) and not squad.is_at(self.town.place, _SHORE)
        return ships_near and in_the_water

    def _raids_to_fight(self) -> list[Squad]:
        """The raiders in the base, and the groups that keep to a place outside it."""
        fighters = (raid for raid in self.raiders if not raid.afloat and raid.scouts_until is None)
        return [raid for raid in fighters if self.near_base(raid) or _at_post(raid)]

    def _raid_beside(self, squad: Squad) -> Squad | None:
        """The nearest raiders that `squad` can fight from where it is."""
        in_reach = [
            raid for raid in self._raids_to_fight() if squad.is_at(raid.place, _FIGHT_REACH)
        ]
        return min(in_reach, key=lambda raid: math.dist(raid.place, squad.place), default=None)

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
        self._sail(seconds)
        self._scouts_ride()
        self._posts_shift(seconds)
        self._look_around(seconds)
        self._fight_raids(seconds)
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
                self.start_raid(each.color, round(each.soldiers * share), each.raiders)
                each.soldiers *= 1 - share

    def send_raid(self, raid: Raid) -> None:
        """Soldiers come into the base, or to the place outside it that they keep to."""
        soldiers = round(self.rng.uniform(*raid.soldiers))
        if raid.keeps_to is None:
            self.start_raid(raid.color, soldiers, raid.unit)
        else:
            self._post_group(raid, soldiers, raid.keeps_to)

    def start_raid(self, color: EnemyColor, soldiers: int, unit: RaiderKind) -> None:
        if soldiers <= 0:
            return
        self._note("raid", color, soldiers)
        raid = Squad(color, Counter({unit: soldiers}), self.neighbour(color).place)
        raid.march(self.town.place)
        self.raiders.append(raid)

    def _post_group(self, group: Raid, soldiers: int, away: Drawn) -> None:
        """Soldiers take a place that far from the base, on the way from their town, and stay."""
        self._note("raid", group.color, soldiers)
        home = self.neighbour(group.color).place
        post = _between(self.town.place, home, self.rng.uniform(*away))
        glimpsed = _drawn_if_set(group.glimpsed, self.rng)
        units = Counter({group.unit: soldiers})
        self.raiders.append(Squad(group.color, units, post, post=post, glimpsed=glimpsed))

    def send_scouts(self, color: EnemyColor, count: int, minutes: float) -> None:
        """Single units come into the base, look around and leave."""
        for _ in range(count):
            scout = Squad(color, Counter({_SCOUT: 1}), self._place_to_scout())
            scout.scouts_until = self.second + 60 * minutes
            self.raiders.append(scout)

    def send_ships(self, color: EnemyColor, ships: int) -> None:
        """Ships come to the water beside the base, and stay."""
        self._note("raid", color, ships)
        x, y = self.town.place
        self.raiders.append(Squad(color, Counter({_SHIP: ships}), (x + _SEA_LANE, y), afloat=True))

    def _sail(self, seconds: float) -> None:
        for raid in self.raiders:
            if raid.afloat:
                raid.place = _turned(raid.place, self.town.place, _SAILING_SPEED * seconds)

    def _scouts_ride(self) -> None:
        """From one part of the base to the next, until it is time to leave."""
        self.raiders = [raid for raid in self.raiders if not raid.is_done_scouting(self.second)]
        for raid in self.raiders:
            if raid.scouts_until is not None and raid.goal is None:
                raid.march(self._place_to_scout())

    def _place_to_scout(self) -> MapPlace:
        return _around(self.town.place, _SCOUTED, self.rng)

    def _posts_shift(self, seconds: float) -> None:
        """A group at a post moves around it from time to time."""
        for raid in self.raiders:
            if raid.post is None or raid.goal is not None:
                continue
            if self.rng.random() < seconds / _RAID_STAYS_SECONDS:
                raid.march(_around(raid.post, (0.0, _POST_REACH), self.rng))

    def _look_around(self, seconds: float) -> None:
        """What soldiers see is on the minimap from then on."""
        for squad in self.army:
            self.dark = [place for place in self.dark if not squad.is_at(place, _SIGHT)]
            for mine in self.town.mines:
                if squad.is_at(mine.place, _SIGHT):
                    mine.hidden = False
            for each in self.neighbours:
                if squad.is_at(each.place, _SIGHT):
                    each.be_seen(seconds)

    # ── Fights ────────────────────────────────────────────────────────────

    def _fight_raids(self, seconds: float) -> None:
        raids = self._raids_to_fight()
        if not any(self.near_base(raid) for raid in raids):
            self._stand_down()
        fights = [self._fight_with(raid) for raid in raids]
        in_base = [fight for fight in fights if self.near_base(fight.raid)]
        outside = [fight for fight in fights if not self.near_base(fight.raid)]
        for fight in in_base:
            self._raid_the_town(fight, seconds)
            self._trade_blows(fight, self._shooting() / len(in_base), seconds)
        for fight in outside:
            self._trade_blows(fight, 0.0, seconds)

    def _fight_with(self, raid: Squad) -> Fight:
        """Who fights `raid`: soldiers that nobody sent there are worth less."""
        riders = share_of_riders([raid])
        defenders = tuple(squad for squad in self.army if self._raid_beside(squad) is raid)
        power = sum(
            self._strength(squad, riders) * (1.0 if squad.ordered else _JOIN_UNASKED)
            for squad in defenders
        )
        return Fight(raid, defenders, power, strength(raid.units, self._enemy_upgrades))

    def _shooting(self) -> float:
        """The strength of the buildings that shoot."""
        return sum(self.town.count(kind) * power for kind, power in SHOOTS.items())

    def _trade_blows(self, fight: Fight, shooting: float, seconds: float) -> None:
        """What the two sides, and the buildings that shoot, do to each other."""
        hurt([fight.raid], fight.power + shooting, seconds, self.rng)
        hurt(fight.defenders, fight.raid_power if fight.power else 0.0, seconds, self.rng)

    def _raid_the_town(self, fight: Fight, seconds: float) -> None:
        """What raiders do to villagers and buildings with the strength they have left."""
        riders = share_of_riders([fight.raid])
        self._kill_villagers(fight.power_left * seconds / seconds_per_villager(riders))
        self._burn(fight.power_left, seconds)
        if fight.raid.goal is None and not fight.power:
            self._move_on(fight.raid, seconds)

    def _stand_down(self) -> None:
        for squad in self.army:
            if squad.goal is not None or not self.near_base(squad):
                continue
            if not self._runs_after_somebody(squad):
                squad.ordered = False

    def _strength(self, squad: Squad, riders: float = 0.0) -> float:
        return strength(squad.units, self.town.researched, riders=riders)

    @property
    def _enemy_upgrades(self) -> frozenset[str]:
        return enemy_upgrades(self.started_at_minute + self.second / 60)

    def _kill_villagers(self, deaths: float) -> None:
        """Take `deaths` villagers; a part of one counts towards the next."""
        self.harmed_at = self.second
        self._harm += deaths
        while self._harm >= 1.0:
            self._harm -= 1.0
            if self.town.lose_villager(self.rng):
                self._note("villager_died")

    def _burn(self, power: float, seconds: float) -> None:
        """What raiders of `power` do to a building."""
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
        self.town.idle += building.builders + building.has_repairer
        self._note("lost", building.kind)
        if building.mine is None:
            return
        building.mine.camp = False
        self.town.idle += building.mine.workers
        building.mine.workers = 0

    def _move_on(self, raid: Squad, seconds: float) -> None:
        """Send raiders to another part of the base, once they were in this one for a while."""
        if self.rng.random() < seconds / _RAID_STAYS_SECONDS:
            raid.march(_around(self.town.place, (0.0, NEAR_BASE / 2), self.rng))

    def _fight_at_towns(self, seconds: float) -> None:
        for enemy in self.neighbours:
            attackers = [squad for squad in self.army if self._attacks(squad, enemy)]
            if not attackers:
                continue
            power = sum(self._strength(squad) for squad in attackers)
            defence = enemy.soldiers * upgrade_factor(self._enemy_upgrades) + SHOOTS[WORKER_HOME]
            enemy.soldiers = max(enemy.soldiers - power * seconds / SECONDS_TO_KILL, 0.0)
            hurt(attackers, defence, seconds, self.rng)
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
            self.send_raid(event.raid)
        if event.scouts is not None:
            count = round(self.rng.uniform(*event.scouts.count))
            self.send_scouts(event.scouts.color, count, self.rng.uniform(*event.scouts.minutes))
        if event.ships is not None:
            self.send_ships(event.ships.color, round(self.rng.uniform(*event.ships.count)))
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
        started_at_minute=_game_minute(scenario),
        schedule=[(60 * rng.uniform(*event.minute), event) for event in scenario.events],
    )
    hidden = [each.place for each in (*world.neighbours, *town.mines) if each.hidden]
    world.dark = [*hidden, *(_anywhere(rng) for _ in range(scenario.dark_places))]
    if scenario.town.soldiers:
        world.army.append(_soldiers_of(scenario.town, world))
    return world


def _game_minute(scenario: Scenario) -> float:
    if scenario.game_minute is not None:
        return scenario.game_minute
    return minute_of_age(scenario.town.age)


def _soldiers_of(start: Town, world: World) -> Squad:
    """The soldiers at the start: in the base, beside it, or in an enemy's town."""
    units = Counter(start.soldiers)
    if start.soldiers_stuck:
        beside = _around(world.town.place, _GATHERED, world.rng)
        return Squad(OWN_COLOR, units, beside, stuck=True)
    away = start.soldiers_at
    place = world.town.place if away is None else world.neighbour(away).place
    return Squad(OWN_COLOR, units, place)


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
        false_farms=start.false_farms,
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
    town.idle += start.idle + start.shut_in
    town.shut_in = start.shut_in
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
        glimpsed=_drawn_if_set(enemy.glimpsed, rng),
        untouchable=enemy.untouchable,
    )
    if enemy.beaten:
        neighbour.size = neighbour.soldiers = 0.0
    if enemy.raids is not None:
        neighbour.next_raid = 60 * rng.uniform(*enemy.raids.first)
        neighbour.raid_every = enemy.raids.every
        neighbour.raid_share = enemy.raids.share
        neighbour.raiders = enemy.raids.unit
    return neighbour


def _drawn_if_set(bounds: Drawn | None, rng: Random) -> float | None:
    return None if bounds is None else rng.uniform(*bounds)


def _around(middle: MapPlace, distance: Drawn, rng: Random) -> MapPlace:
    """A place that far from `middle`, on the map, in any direction."""
    while True:
        angle, away = rng.uniform(0, math.tau), rng.uniform(*distance)
        place = (middle[0] + away * math.cos(angle), middle[1] + away * math.sin(angle))
        if all(0.02 <= axis <= 0.98 for axis in place):
            return place


def _between(start: MapPlace, end: MapPlace, away: float) -> MapPlace:
    """The place that far from `start` on the way to `end`."""
    share = away / math.dist(start, end)
    return (start[0] + (end[0] - start[0]) * share, start[1] + (end[1] - start[1]) * share)


def _at_post(raid: Squad) -> bool:
    return raid.post is not None and raid.is_at(raid.post, 2 * _POST_REACH)


def _turned(place: MapPlace, middle: MapPlace, angle: float) -> MapPlace:
    """`place` after it went around `middle` by `angle`."""
    x, y = place[0] - middle[0], place[1] - middle[1]
    cosine, sine = math.cos(angle), math.sin(angle)
    return (middle[0] + x * cosine - y * sine, middle[1] + x * sine + y * cosine)


def _anywhere(rng: Random) -> MapPlace:
    return (rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95))


__all__ = ["NEAR_BASE", "RESEARCH_AGES", "Happening", "World", "world_of"]
