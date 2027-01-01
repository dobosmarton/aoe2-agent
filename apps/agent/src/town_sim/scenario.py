"""A situation to test the agent in, as a file describes it.

A number can be a range, `[low, high]`: each run draws its own from it, so that a rule
which only fits one exact start doesn't pass.
"""

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Self, TypeAlias

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from ..entity_utils import ResourceKind
from ..players import EnemyColor, MineKind

AgeName: TypeAlias = Literal["Dark Age", "Feudal Age", "Castle Age", "Imperial Age"]
# What raiders are: a group of many kinds, or riders.
RaiderKind: TypeAlias = Literal["soldier", "knight"]


def _as_range(value: object) -> object:
    return (value, value) if isinstance(value, int | float) else value


# A number, or the lowest and highest one a run can draw.
Drawn: TypeAlias = Annotated[tuple[float, float], BeforeValidator(_as_range)]

Measure: TypeAlias = Literal[
    # Of a building, by its true state: minutes it was missing, minutes until the first one
    # stood, and how many stand at the end.
    "minutes_missing",
    "minutes_to_stand",
    "standing",
    # Of an action, such as `build_mining_camp` or `train_`: how often it was ordered, how
    # often after an event, and the minutes from the first event to its first order.
    "orders",
    "orders_after_event",
    "minutes_to_order",
    # Of an age: the minute it began.
    "age_minute",
    "villagers",
    "most_villagers",
    "idle_villager_minutes",
    "idle_villagers",
    "soldiers",
    "most_soldiers",
    "soldiers_lost",
    # Of a unit: how many were trained.
    "trained",
    "minutes_without_room",
    # Of a resource: the whole income, and what came in over the last 5 minutes.
    "gathered",
    "gathered_lately",
    # Minutes the bank held almost none of it beside a large stock of another resource.
    "minutes_short",
    "upgrades",
    "failures_in_a_row",
    "enemies_left",
    # How long 10 soldiers or more stood idle away from the base.
    "minutes_army_rests_away",
    # Attack orders on a player that was out already.
    "attacks_on_the_dead",
    # The smallest army an attack was ordered with.
    "smallest_attack",
    # The army the first attack was ordered with; 0 without one.
    "first_attack",
    # 1 while the town stands, 0 once it is lost.
    "alive",
]


class _Part(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Mine(_Part):
    kind: MineKind
    # Map widths from the base.
    distance: Drawn = (0.08, 0.12)
    amount: Drawn = (5000, 5600)
    camp: bool = False
    # Whether it lies in a part of the map nobody has seen.
    hidden: bool = False
    # Whether a camp finds free ground beside it.
    room: bool = True


class Raids(_Part):
    """When a neighbour attacks, and with how much of its army."""

    first: Drawn
    every: Drawn = (6, 10)
    share: Drawn = (0.4, 0.7)
    unit: RaiderKind = "soldier"


class Enemy(_Part):
    color: EnemyColor
    distance: Drawn = (0.45, 0.65)
    # The minimap pixels its town covers.
    size: Drawn = (250, 400)
    soldiers: Drawn = (10, 20)
    soldiers_per_minute: Drawn = (0.8, 1.5)
    # Whether its town lies in a part of the map nobody has seen.
    hidden: bool = False
    # The minimap pixels that show of its town until soldiers come near; None for all of it.
    glimpsed: Drawn | None = None
    # Whether its squares stay on the minimap whatever the army does there.
    untouchable: bool = False
    # Whether it is out already, and only ruins are left.
    beaten: bool = False
    raids: Raids | None = None


class Town(_Part):
    """What stands when the scenario begins. Without anything: the start of a game."""

    age: AgeName = "Dark Age"
    bank: Mapping[ResourceKind, Drawn] = Field(
        default={"food": (200, 200), "wood": (200, 200), "gold": (100, 100), "stone": (200, 200)}
    )
    workers: Mapping[ResourceKind, int] = Field(default={})
    idle: int = 3
    # More idle villagers, which buildings shut in: no order gets them away.
    shut_in: int = 0
    soldiers: Mapping[str, int] = Field(default={"scout_cavalry": 1})
    # The enemy in whose town these soldiers stand, when they are away.
    soldiers_at: EnemyColor | None = None
    # Whether they stand beside the base, and the game never calls them idle there.
    soldiers_stuck: bool = False
    buildings: Mapping[str, int] = Field(default={"town_center": 1})
    farms: int = 0
    # What looks like a farm nobody works on, and is none: no villager finds work there.
    false_farms: int = 0
    # Food from sheep and berries near the base. The agent hunts neither boar nor deer.
    wild_food: Drawn = (900, 2600)
    researched: tuple[str, ...] = ()


class Raid(_Part):
    color: EnemyColor
    soldiers: Drawn
    unit: RaiderKind = "soldier"
    # Map widths from the base where the group stays. Without it, it comes into the base.
    keeps_to: Drawn | None = None
    # The minimap pixels that show of the group while it is outside; None for all of it.
    glimpsed: Drawn | None = None


class Scouts(_Part):
    """Single units that ride around in the base, harm nobody and are never caught."""

    color: EnemyColor
    count: Drawn = (1, 1)
    minutes: Drawn = (6, 8)


class Ships(_Part):
    """Ships that stay on the water beside the base."""

    color: EnemyColor
    count: Drawn


class Event(_Part):
    """Something that happens to the town at a minute, whatever the agent does."""

    minute: Drawn
    lose: str | None = None
    raid: Raid | None = None
    ships: Ships | None = None
    scouts: Scouts | None = None
    villagers_die: Drawn | None = None
    # A mine kind near the base that is used up.
    mines_end: MineKind | None = None

    @model_validator(mode="after")
    def _one_thing(self) -> Self:
        told = (self.lose, self.raid, self.ships, self.scouts, self.villagers_die, self.mines_end)
        if sum(each is not None for each in told) != 1:
            raise ValueError(
                "an event is one of lose, raid, ships, scouts, villagers_die and mines_end"
            )
        return self


class GoalLine(_Part):
    metric: str
    target: str
    priority: int = 8
    # The minute the strategist sets it.
    since: float = 0.0


class Check(_Part):
    """What must hold when the scenario ends."""

    measure: Measure
    # The building, action, unit, age or resource it is about.
    of: str = ""
    at_least: float = -math.inf
    at_most: float = math.inf

    @property
    def text(self) -> str:
        name = " ".join((self.measure, self.of)).strip()
        limits = [
            f">= {self.at_least:g}" if math.isfinite(self.at_least) else "",
            f"<= {self.at_most:g}" if math.isfinite(self.at_most) else "",
        ]
        return " ".join((name, *filter(None, limits)))

    def holds(self, value: float) -> bool:
        return self.at_least <= value <= self.at_most


class Scenario(_Part):
    name: str
    # The fault it guards against, and the game it was seen in.
    about: str
    minutes: float
    # The minute of the game it begins at, where the enemies are in a later age than the town.
    # Without it, they are as far as the town.
    game_minute: float | None = Field(default=None, ge=0)
    town: Town = Town()
    mines: tuple[Mine, ...] = (
        Mine(kind="gold"),
        Mine(kind="stone"),
        Mine(kind="gold", distance=(0.2, 0.3)),
    )
    # How many parts of the map nobody has seen.
    dark_places: int = 0
    enemies: tuple[Enemy, ...] = ()
    # Without goals the scripted strategist sets them by age, as it does in a game.
    goals: tuple[GoalLine, ...] = ()
    events: tuple[Event, ...] = ()
    checks: tuple[Check, ...] = ()
    # The share of the runs that must meet every check.
    pass_share: float = Field(default=0.9, gt=0, le=1)
    # How often orders fail, against how often they did in the recorded games.
    clumsiness: float = Field(default=1.0, ge=0)
    # How often the villager sent to build at the edge of the base never gets there. In the 6
    # games against the Moderate AI up to 2026-12-31, nobody saw 8 of 25 castles and towers stand.
    lost_builders: float = Field(default=0.32, ge=0, le=1)


def load_scenario(path: Path) -> Scenario:
    return Scenario.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


__all__ = [
    "AgeName",
    "Check",
    "Drawn",
    "Enemy",
    "Event",
    "GoalLine",
    "Measure",
    "Mine",
    "RaiderKind",
    "Raids",
    "Scenario",
    "Scouts",
    "Ships",
    "Town",
    "load_scenario",
]
