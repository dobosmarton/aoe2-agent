"""What stands in the village, and the rounds its villagers make.

A villager works for a while, carries its load to a building that takes it, and walks
back. That is what makes a click miss: a box is where the villager was.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeAlias

from .ground import FACINGS, Place, facing, overlap

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from random import Random

Job: TypeAlias = Literal["food", "wood", "gold", "stone", "build", "none"]
Task: TypeAlias = Literal["farm", "chop", "mine", "build"]
Body: TypeAlias = Literal["m", "f"]

# The recorded games ran this much faster than their own clock.
_GAME_SPEED = 1.7
# Tiles in a second.
_WALKS = 0.8 * _GAME_SPEED
# Seconds until a villager carries a full load, and seconds to put it down.
_FILLS_LOAD = 27 / _GAME_SPEED
_PUTS_DOWN = 0.3
# A farmer works at a few spots of its field one after another.
_SPOTS_ON_A_FARM = 5
_PANEL_NAMES: dict[Job, str] = {
    "food": "Farmer",
    "wood": "Lumberjack",
    "gold": "Gold Miner",
    "stone": "Stone Miner",
    "build": "Builder",
    "none": "Villager",
}
# As the resource bar's picture shows them.
_WORKERS: dict[Job, int] = {"food": 9, "wood": 19, "gold": 4, "stone": 1}
_TASKS: dict[Job, Task] = {"food": "farm", "wood": "chop", "gold": "mine", "stone": "mine"}
_SOURCES: dict[Job, str] = {"food": "farm", "wood": "oak", "gold": "gold", "stone": "stone"}
_DROPS_AT: dict[Job, tuple[str, ...]] = {
    "food": ("town_center", "mill"),
    "wood": ("lumber_camp",),
    "gold": ("mining_camp",),
    "stone": ("mining_camp",),
}
_BODIES: tuple[Body, ...] = ("m", "m", "f")
_WORK_FACINGS = (2, 6, 10, 14)
# Tiles between a villager and the edge of what it works at.
_ARM = 0.35
_FIELDS: tuple[Place, ...] = (
    (-3.5, -1.5),
    (-3.5, 1.5),
    (3.5, -1.5),
    (3.5, 1.5),
    (-1.5, 4.5),
    (1.5, 4.5),
    (6.5, -3.0),
    (9.5, -0.5),
    (9.5, -5.5),
)
_TREE_SPRITES = ("oak_3", "oak_5", "oak_7", "oak_9")
_HOUSES = 7
_TREES = 46
_TUFTS = 40


@dataclass(frozen=True, slots=True)
class Thing:
    """Something that stays where it is: a building, a field, a tree or a mine."""

    sprite: str
    name: str  # What the selection panel calls it.
    place: Place  # The middle of its plot.
    tiles: float  # The edge of its plot; 0 where a building can stand on it.

    @property
    def flat(self) -> bool:
        """Whether it lies on the ground, below everything that stands."""
        return self.sprite == "farm"


@dataclass(frozen=True, slots=True)
class Stop:
    """A place on a villager's round, and what it does there."""

    place: Place
    seconds: float
    task: Task | None = None  # None: it puts its load down, or waits.
    facing: int = 0


@dataclass(slots=True)
class Villager:
    """A villager on its round."""

    job: Job
    body: Body
    stops: tuple[Stop, ...]
    place: Place
    heading: int = 0  # The stop it is at or walks to.
    stays: float = 0.0  # Seconds until it leaves that stop.
    facing: int = 0

    @property
    def name(self) -> str:
        return _PANEL_NAMES[self.job]

    @property
    def idle(self) -> bool:
        return self.job == "none"

    @property
    def sprite(self) -> str:
        stop = self.stops[self.heading]
        if self.stays > 0 and stop.task is not None:
            return f"vil{self.body}_{stop.task}_d{stop.facing}"
        has_a_load = stop.task is None and self.job in _WORKERS
        if has_a_load:
            return f"vil{self.body}_carry_{self.job}_d{round(self.facing / 2) * 2 % FACINGS}"
        return f"vil{self.body}_walk_d{self.facing}"

    @property
    def moves(self) -> bool:
        """Whether its picture changes: it walks or works."""
        return self.stays <= 0 or self.stops[self.heading].task is not None

    def advance(self, seconds: float) -> None:
        """Go on with the round for `seconds`."""
        while seconds > 0:
            if self.stays > 0:
                spent = min(self.stays, seconds)
                self.stays -= spent
                seconds -= spent
                if self.stays <= 0:
                    self.heading = (self.heading + 1) % len(self.stops)
                continue
            seconds -= self._walk(seconds)

    def send_to(self, stop: Stop, job: Job) -> None:
        """Drop the round, and stay at `stop` from now on."""
        self.job, self.stops, self.heading, self.stays = job, (stop,), 0, 0.0

    def _walk(self, seconds: float) -> float:
        """Walk towards the next stop for at most `seconds`; the seconds it took."""
        stop = self.stops[self.heading]
        left = math.dist(self.place, stop.place)
        needed = left / _WALKS
        if needed <= seconds:
            self.place, self.stays = stop.place, stop.seconds
            return needed
        self.facing = facing(self.place, stop.place)
        share = seconds / needed
        self.place = (
            self.place[0] + (stop.place[0] - self.place[0]) * share,
            self.place[1] + (stop.place[1] - self.place[1]) * share,
        )
        return seconds


@dataclass(slots=True)
class Village:
    things: list[Thing]
    villagers: list[Villager]

    def is_free(self, place: Place, tiles: float) -> bool:
        """Whether a building of `tiles` can stand at `place`."""
        return not any(overlap(place, tiles, thing.place, thing.tiles) for thing in self.things)

    @property
    def town_center(self) -> Thing:
        return next(thing for thing in self.things if thing.sprite == "town_center")


def make_village(rng: Random) -> Village:
    """A village of the Feudal Age, laid out a little differently each time."""
    village = Village(
        [
            Thing("town_center", "Town Center", (0.0, 0.0), 4),
            Thing("mill", "Mill", (9.0, -3.0), 2),
            Thing("lumber_camp", "Lumber Camp", (-10.0, 5.0), 2),
            Thing("mining_camp", "Mining Camp", (3.0, -11.0), 2),
            *(Thing("farm", "Farm", place, 3) for place in _FIELDS),
            *(Thing(f"gold_{k}", "Gold Mine", (5.0 + k, -13.0 - k % 2), 1) for k in range(4)),
            Thing("stone_0", "Stone Mine", (0.5, -12.0), 1),
            Thing("stone_3", "Stone Mine", (0.5, -13.0), 1),
        ],
        [],
    )
    village.things += _wood(village, rng)
    for _ in range(_HOUSES):
        village.things.append(_house(village, rng))
    village.things += _tufts(rng)
    village.villagers = [
        villager for job in _WORKERS for villager in _workers(village, rng, job, _WORKERS[job])
    ]
    return village


def add_idle_villager(village: Village, rng: Random) -> None:
    """Somebody with nothing to do, in front of the Town Center."""
    place = (rng.uniform(5.5, 7.5), rng.uniform(5.5, 7.5))
    waits = Stop(place, math.inf)
    village.villagers.append(Villager("none", rng.choice(_BODIES), (waits,), place, stays=math.inf))


def _wood(village: Village, rng: Random) -> list[Thing]:
    """Trees in a wood behind the lumber camp. They can stand close to each other."""
    places = [
        _free_place(village, 1, lambda: (rng.uniform(-18, -13), rng.uniform(-3, 13)))
        for _ in range(_TREES)
    ]
    return [Thing(rng.choice(_TREE_SPRITES), "Oak Tree", place, 1) for place in places]


def _house(village: Village, rng: Random) -> Thing:
    def around_the_town_center() -> Place:
        turn, away = rng.uniform(0, math.tau), rng.uniform(6, 11)
        return (round(math.cos(turn) * away), round(math.sin(turn) * away))

    return Thing("house_0", "House", _free_place(village, 2, around_the_town_center), 2)


def _tufts(rng: Random) -> list[Thing]:
    """Grass that nothing minds."""
    return [
        Thing(f"tuft_{rng.randrange(8)}", "", (rng.uniform(-22, 22), rng.uniform(-22, 22)), 0)
        for _ in range(_TUFTS)
    ]


def _free_place(village: Village, tiles: float, pick: Callable[[], Place]) -> Place:
    """The first place that `pick` gives with room for `tiles`."""
    place = pick()
    while not village.is_free(place, tiles):
        place = pick()
    return place


def _workers(village: Village, rng: Random, job: Job, count: int) -> list[Villager]:
    """`count` villagers, each somewhere on a round of its own between source and building."""
    sources = [thing for thing in village.things if _is_source(thing, job)]
    drops = [thing for thing in village.things if thing.sprite in _DROPS_AT[job]]
    if job != "food":  # A tree near the camp first; a field has one farmer.
        sources.sort(key=lambda source: _to_nearest(source, drops))
    workers: list[Villager] = []
    for index in range(count):
        source = sources[index % len(sources)]
        drop = min(drops, key=lambda each: math.dist(each.place, source.place))
        stops = _round(source, drop, job, rng)
        worker = Villager(job, rng.choice(_BODIES), stops, stops[0].place, stays=stops[0].seconds)
        worker.advance(rng.uniform(0, 2 * _FILLS_LOAD))
        workers.append(worker)
    return workers


def _is_source(thing: Thing, job: Job) -> bool:
    return thing.sprite.startswith(_SOURCES[job])


def _to_nearest(source: Thing, drops: Sequence[Thing]) -> float:
    return min(math.dist(source.place, drop.place) for drop in drops)


def _round(source: Thing, drop: Thing, job: Job, rng: Random) -> tuple[Stop, ...]:
    """Fill a load at `source`, and put it down at `drop`."""
    if job == "food":
        spots = [_spot_on(source, rng) for _ in range(_SPOTS_ON_A_FARM)]
    else:
        spots = [_beside(source, drop.place, rng.uniform(-0.6, 0.6))]
    seconds = _FILLS_LOAD / len(spots)
    works = [Stop(spot, seconds, _TASKS[job], _work_facing(spot, source.place)) for spot in spots]
    return (*works, Stop(_beside(drop, source.place, 0.0), _PUTS_DOWN))


def _spot_on(farm: Thing, rng: Random) -> Place:
    reach = farm.tiles / 2 - 0.4
    return (
        farm.place[0] + rng.uniform(-reach, reach),
        farm.place[1] + rng.uniform(-reach, reach),
    )


def _beside(thing: Thing, towards: Place, turn: float) -> Place:
    """Where a villager stands at `thing`, on the side of `towards`."""
    angle = math.atan2(towards[1] - thing.place[1], towards[0] - thing.place[0]) + turn
    across, along = math.cos(angle), math.sin(angle)
    away = (thing.tiles / 2 + _ARM) / max(abs(across), abs(along))
    return (thing.place[0] + across * away, thing.place[1] + along * away)


def _work_facing(place: Place, source: Place) -> int:
    """The nearest of the 4 directions that work is drawn in."""
    looks = facing(place, source)
    return min(
        _WORK_FACINGS, key=lambda each: min((looks - each) % FACINGS, (each - looks) % FACINGS)
    )


__all__ = ["Job", "Stop", "Thing", "Village", "Villager", "add_idle_villager", "make_village"]
