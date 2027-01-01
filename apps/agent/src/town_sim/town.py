"""The own town: its villagers, its buildings and what they make.

Coarse on purpose. Villagers are counted by what they do, not walked around; what counts
for the decisions is how fast a resource comes in, when a mine ends, how long a building
takes and who stands idle.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..entity_utils import RESOURCE_KINDS
from ..policy.catalog import POPULATION_LIMIT, RESEARCH
from ..policy.traits import WORKER_HOME, resources_improved
from ..worksites import pace_of

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from random import Random

    from ..entity_utils import ResourceKind
    from ..players import MapPlace, MineKind

# What one villager brings in a second, with its walks: of the rates tried, the one that
# gave the villagers and the ages of the game of 2026-12-29 at full speed best.
_GATHER_RATE = 0.38
# The game runs this much faster than the clock: in the recorded games the Feudal Age took
# 86 s for 130 game seconds and the Imperial Age 122 s for 190, with the delay to read it.
_GAME_SPEED = 1.7
# What each economic upgrade adds to it.
_UPGRADE_ADDS = 0.12
# A farm gives this much food, and is then sown again for this much wood.
_FARM_FOOD = 175.0
_FARM_WOOD = 60.0
# A mine has room for this many villagers, and wild food near the base for this many.
_PLACES_AT_MINE = 25
_PLACES_AT_WILD_FOOD = 14
# Without a camp beside them they carry every load to the Town Center.
_PACE_WITHOUT_CAMP = 0.3
# A lumber camp has trees near it for this many. On 2026-12-29 up to 25 woodcutters shared
# one camp, and each brought in less than half of what those of other games did.
_WOODCUTTERS_PER_CAMP = 12
# Farms that fit around each building food is brought to.
_FARMS_PER_DROP_OFF = 8
_ROOM: Mapping[str, int] = {WORKER_HOME: 5, "house": 5, "castle": 20}
# A repair brings back this share of a building's life in a second.
_REPAIRED_PER_SECOND = 0.01
_FARM = "farm"
_FOOD_DROP_OFFS = (WORKER_HOME, "mill")


@dataclass(slots=True)
class MineState:
    kind: MineKind
    place: MapPlace
    amount: float
    camp: bool = False
    # Whether nobody has seen it yet.
    hidden: bool = False
    # Whether a camp finds free ground beside it.
    room: bool = True
    workers: int = 0

    @property
    def has_room(self) -> bool:
        return not self.hidden and self.amount > 0 and self.workers < _PLACES_AT_MINE

    @property
    def pace(self) -> float:
        """How fast villagers work here, against those that have a camp beside them."""
        return 1.0 if self.camp else _PACE_WITHOUT_CAMP


@dataclass(slots=True)
class Order:
    """A unit or a research under way at a building."""

    subject: str
    left: float


@dataclass(slots=True)
class Building:
    kind: str
    number: int
    # The seconds of work for one builder left before it stands, of how many in all, and how
    # many do that work.
    left: float = 0.0
    work: float = 0.0
    builders: int = 0
    life: float = 1.0
    has_repairer: bool = False
    # Whether nobody of the own side is near its place: a click there selects nothing.
    out_of_sight: bool = False
    # The ledger's number of the order that placed it.
    operation: int = 0
    # The mine a mining camp serves.
    mine: MineState | None = None
    queue: list[Order] = field(default_factory=list)

    @property
    def stands(self) -> bool:
        return self.left <= 0

    @property
    def built(self) -> float:
        """The share of the work that is done."""
        return 1.0 if self.stands else 1.0 - self.left / self.work


@dataclass(slots=True)
class OwnTown:
    place: MapPlace
    age: str
    bank: dict[ResourceKind, float]
    mines: list[MineState]
    wild_food: float
    idle: int = 0
    # The idle villagers among them that buildings shut in: no order gets them away.
    shut_in: int = 0
    farmers: int = 0
    hunters: int = 0
    woodcutters: int = 0
    # Villagers that hide inside buildings.
    inside: int = 0
    farms: int = 0
    # What looks like one more farm, and is none.
    false_farms: int = 0
    buildings: list[Building] = field(default_factory=list)
    researched: set[str] = field(default_factory=set)
    gathered: dict[ResourceKind, float] = field(
        default_factory=lambda: dict.fromkeys(RESOURCE_KINDS, 0.0)
    )
    _numbers: int = 0

    # ── What the game shows ───────────────────────────────────────────────

    @property
    def workers(self) -> dict[ResourceKind, int]:
        miners: Counter[ResourceKind] = Counter()
        for mine in self.mines:
            miners[mine.kind] += mine.workers
        return {
            "food": self.farmers + self.hunters,
            "wood": self.woodcutters,
            "gold": miners["gold"],
            "stone": miners["stone"],
        }

    @property
    def villagers(self) -> int:
        busy = sum(each.builders + each.has_repairer for each in self.buildings)
        return self.idle + self.inside + busy + sum(self.workers.values())

    @property
    def free(self) -> int:
        """The idle villagers an order gets away."""
        return self.idle - self.shut_in

    @property
    def room(self) -> int:
        places = sum(self.count(kind) * each for kind, each in _ROOM.items())
        return min(places, POPULATION_LIMIT)

    @property
    def free_farms(self) -> int:
        return max(self.farms - self.farmers, 0)

    @property
    def farms_fit(self) -> bool:
        """Whether there is ground for one more farm near a building food is brought to."""
        places = _FARMS_PER_DROP_OFF * sum(self.count(kind) for kind in _FOOD_DROP_OFFS)
        return self.farms + self._under_way(_FARM) < places

    @property
    def _woodcutters_at_full_pace(self) -> float:
        """How many woodcutters beside a camp bring in what all of them do."""
        places = _WOODCUTTERS_PER_CAMP * self.count("lumber_camp")
        near = min(self.woodcutters, places)
        return near + (self.woodcutters - near) * _PACE_WITHOUT_CAMP

    def count(self, kind: str) -> int:
        return sum(each.kind == kind and each.stands for each in self.buildings)

    def _under_way(self, kind: str) -> int:
        return sum(each.kind == kind and not each.stands for each in self.buildings)

    # ── What orders do ────────────────────────────────────────────────────

    def pay(self, cost: Mapping[ResourceKind, int]) -> bool:
        """Take a price from the bank; False, and nothing taken, when it holds too little."""
        if any(self.bank[kind] < price for kind, price in cost.items()):
            return False
        for kind, price in cost.items():
            self.bank[kind] -= price
        return True

    def add(self, kind: str) -> Building:
        """A building that stands."""
        self._numbers += 1
        building = Building(kind, self._numbers)
        self.buildings.append(building)
        return building

    def found(self, kind: str, seconds: float) -> Building | None:
        """Start a building with one villager on it; None when no villager is left."""
        if not self.call_villager():
            return None
        building = self.found_unmanned(kind, seconds)
        building.builders = 1
        return building

    def found_unmanned(self, kind: str, seconds: float) -> Building:
        """Start a building nobody works on."""
        building = self.add(kind)
        building.left = building.work = seconds / _GAME_SPEED
        return building

    def enqueue(self, subject: str, producer: str, seconds: float) -> bool:
        """Order something at the building of its kind with the least to do."""
        standing = [each for each in self.buildings if each.kind == producer and each.stands]
        if not standing:
            return False
        min(standing, key=lambda each: len(each.queue)).queue.append(
            Order(subject, seconds / _GAME_SPEED)
        )
        return True

    def send_idle(self, kind: ResourceKind) -> bool:
        """Give one idle villager work at `kind`; False when nobody is idle or no source
        has room."""
        if self.free <= 0 or not self._take_place(kind):
            return False
        self.idle -= 1
        return True

    def release(self, kind: ResourceKind) -> bool:
        """Take one worker off `kind`: it stands idle then."""
        leave = next((leave for of, _, leave in self._crowds() if of == kind), None)
        if leave is None:
            return False
        leave()
        self.idle += 1
        return True

    def call_villager(self) -> bool:
        """Take one villager for other work: an idle one, or one of the largest crowd."""
        if self.free > 0:
            self.idle -= 1
            return True
        crowds = self._crowds()
        if not crowds:
            return False
        _, _, leave = max(crowds, key=lambda crowd: crowd[1])
        leave()
        return True

    def call_villagers(self, most: int) -> int:
        """Take up to `most` villagers for other work; how many there were."""
        called = 0
        while called < most and self.call_villager():
            called += 1
        return called

    def lose_villager(self, rng: Random) -> bool:
        """One villager that isn't inside dies, whatever it does."""
        fates: list[tuple[int, Callable[[], None]]] = [
            (count, leave) for _, count, leave in self._crowds()
        ]
        fates.append((self.idle, self._lose_idle))
        fates.extend((each.builders + each.has_repairer, _dropper(each)) for each in self.buildings)
        weights = [weight for weight, _ in fates]
        if not any(weights):
            return False
        (_, fate) = rng.choices(fates, weights)[0]
        fate()
        return True

    def hide(self, places: int) -> None:
        """The villagers go inside; those without a place stand beside the building."""
        for kind in self.workers:
            while self.release(kind):
                pass
        self.inside = min(self.free, places)
        self.idle -= self.inside

    def come_out(self) -> None:
        """Those inside go back to work; the game doesn't know what the others did."""
        while self.inside > 0:
            self.inside -= 1
            self.idle += 1
            if not (self.send_idle("food") or self.send_idle("wood")):
                return

    # ── What time does ────────────────────────────────────────────────────

    def gather(self, seconds: float) -> None:
        food = self._gather("food", self.farmers, seconds)
        self.bank["wood"] = max(self.bank["wood"] - food / _FARM_FOOD * _FARM_WOOD, 0.0)
        self._gather("wood", self._woodcutters_at_full_pace, seconds)
        self.wild_food -= self._gather("food", self.hunters, seconds)
        if self.wild_food <= 0:
            self.idle += self.hunters
            self.hunters = 0
        for mine in self.mines:
            mine.amount -= self._gather(mine.kind, mine.workers * mine.pace, seconds)
            if mine.amount <= 0:
                self.idle += mine.workers
                mine.workers = 0

    def construct(self, seconds: float) -> list[Building]:
        """Work on what is under way. The buildings that stand since now."""
        finished: list[Building] = []
        for each in self.buildings:
            if each.has_repairer:
                self._repair(each, seconds)
            if each.stands or not each.builders:
                continue
            each.left -= seconds * pace_of(each.builders)
            if each.stands:
                self._open(each)
                finished.append(each)
        self.buildings = [each for each in self.buildings if each.kind != _FARM or not each.stands]
        return finished

    def produce(self, seconds: float, population: int) -> list[str]:
        """Work through the queues. What is ready since now; a unit waits for room."""
        ready: list[str] = []
        room = self.room - population
        for each in self.buildings:
            if not each.stands or not each.queue:
                continue
            order = each.queue[0]
            order.left -= seconds
            is_unit = order.subject not in RESEARCH
            if order.left > 0 or (is_unit and room <= 0):
                continue
            room -= is_unit
            each.queue.pop(0)
            ready.append(order.subject)
        return ready

    def _gather(self, kind: ResourceKind, workers: float, seconds: float) -> float:
        upgrades = sum(kind in resources_improved(name) for name in self.researched)
        amount = workers * _GATHER_RATE * (1 + _UPGRADE_ADDS * upgrades) * seconds
        self.bank[kind] += amount
        self.gathered[kind] += amount
        return amount

    def _repair(self, building: Building, seconds: float) -> None:
        building.life = min(building.life + _REPAIRED_PER_SECOND * seconds, 1.0)
        if building.life >= 1.0:
            building.has_repairer = False
            self.idle += 1

    def _open(self, building: Building) -> None:
        """What a finished building changes, and what its builders do next."""
        self.idle += building.builders
        building.builders = 0
        match building.kind:
            case "farm":
                self.farms += 1
                self.send_idle("food")
            case "mill":
                self.send_idle("food")
            case "lumber_camp":
                self.send_idle("wood")
            case "mining_camp" if building.mine is not None:
                building.mine.camp = True
                self.send_idle(building.mine.kind)
            case _:
                pass

    def _take_place(self, kind: ResourceKind) -> bool:
        match kind:
            case "wood":
                self.woodcutters += 1
            case "food" if self.wild_food > 0 and self.hunters < _PLACES_AT_WILD_FOOD:
                self.hunters += 1
            case "food" if self.free_farms:
                self.farmers += 1
            case "food":
                return False
            case "gold" | "stone":
                mine = self._mine_with_room(kind)
                if mine is None:
                    return False
                mine.workers += 1
        return True

    def _mine_with_room(self, kind: MineKind) -> MineState | None:
        """The nearest mine of `kind` a villager can work at, one with a camp first."""
        open_mines = [mine for mine in self.mines if mine.kind == kind and mine.has_room]
        return min(
            open_mines,
            key=lambda mine: (not mine.camp, math.dist(mine.place, self.place)),
            default=None,
        )

    def _crowds(self) -> list[tuple[ResourceKind, int, Callable[[], None]]]:
        """Each group of workers: what it gathers, how many, and how one leaves it."""
        crowds: list[tuple[ResourceKind, int, Callable[[], None]]] = [
            ("wood", self.woodcutters, self._lose_woodcutter),
            ("food", self.farmers, self._lose_farmer),
            ("food", self.hunters, self._lose_hunter),
            *((mine.kind, mine.workers, _leaver(mine)) for mine in self.mines),
        ]
        return [crowd for crowd in crowds if crowd[1] > 0]

    def _lose_idle(self) -> None:
        self.idle -= 1
        self.shut_in = min(self.shut_in, self.idle)

    def _lose_woodcutter(self) -> None:
        self.woodcutters -= 1

    def _lose_farmer(self) -> None:
        self.farmers -= 1

    def _lose_hunter(self) -> None:
        self.hunters -= 1


def _leaver(mine: MineState) -> Callable[[], None]:
    def leave() -> None:
        mine.workers -= 1

    return leave


def _dropper(building: Building) -> Callable[[], None]:
    """A villager at `building` dies: a building under way can wait for another one."""

    def drop() -> None:
        if building.builders:
            building.builders -= 1
        else:
            building.has_repairer = False

    return drop


__all__ = ["Building", "MineState", "Order", "OwnTown"]
