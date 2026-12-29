"""What the agent knows of its own army: the units it bought and whether they are idle.

Neither is seen on screen. The units are counted as their purchases settle, so the
counts are of units bought this game, not of units alive. Whether soldiers are idle
is read by selecting the idle ones, the way the attack order does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .catalog import BUILDINGS, UNIQUE_UNIT, UNITS, age_reached

if TYPE_CHECKING:
    from .state import PolicyState


@dataclass(frozen=True, slots=True)
class ArmyReading:
    """Whether the last look found idle soldiers, when it was (monotonic seconds), and how
    many of them the game selected at once."""

    idle: bool
    at: float
    soldiers: int = 0

    def seconds_ago(self, now: float) -> int:
        return round(now - self.at)


@dataclass(slots=True)
class ArmyTravel:
    """Whether the army is away from the base, by the orders it got.

    At home are the soldiers that did not go with the last attack, and those bought since.
    """

    left_behind: int = 0
    _bought_at_departure: int | None = None
    _called_at: float | None = None

    def note_departure(self, bought: int, *, left_behind: int = 0) -> None:
        """Note an attack order, with `bought` soldiers bought so far this game, and
        `left_behind` of the soldiers at home not sent."""
        self.left_behind = left_behind
        self._bought_at_departure = bought
        self._called_at = None

    def note_call_home(self, at: float) -> None:
        """Note an order that brings the army back; a later one doesn't restart its way."""
        if self._called_at is None:
            self._called_at = at

    def bought_since_departure(self, bought: int, now: float) -> int | None:
        """The soldiers bought since the army left, or None while it is at home."""
        if self._bought_at_departure is None:
            return None
        if self._called_at is not None and now - self._called_at >= _WAY_HOME_SECONDS:
            return None
        return bought - self._bought_at_departure


@dataclass(frozen=True, slots=True)
class UnitGoal:
    """A strategist goal for a number of one unit, bought over the game."""

    unit: str
    count: int

    @property
    def train_action(self) -> str:
        return UNITS[self.unit].id


@dataclass(frozen=True, slots=True)
class BuildingGoal:
    """A strategist goal for a number of one building, standing at the same time."""

    building: str
    count: int


# How long the army needs to come home from an enemy's town.
_WAY_HOME_SECONDS = 60.0
# Every unit the army is made of; villagers are counted by their own goal and HUD digit.
_SOLDIERS = tuple(spec for subject, spec in UNITS.items() if subject != "villager")


def unit_goal(target: str) -> UnitGoal | None:
    """The unit and count a goal target names ("unique_unit 20", "40 spearmen"), if both."""
    text = re.sub(r"[^a-z0-9]+", "_", target.lower())
    count = re.search(r"\d+", text)
    unit = next((spec.subject for spec in _SOLDIERS if _mentions(text, spec.subject)), None)
    if unit is None or count is None:
        return None
    return UnitGoal(unit, int(count.group()))


def building_goal(target: str) -> BuildingGoal | None:
    """The building a goal target names, and how many ("castle", "2 castles"): one if it
    gives no number."""
    text = re.sub(r"[^a-z0-9]+", "_", target.lower())
    count = re.search(r"\d+", text)
    names = (spec.subject for spec in BUILDINGS.values() if _mentions(text, spec.subject))
    building = next(names, None)
    if building is None:
        return None
    return BuildingGoal(building, max(int(count.group()), 1) if count else 1)


def _mentions(text: str, subject: str) -> bool:
    """Whether `text`, words joined by underscores, names `subject` or its plural."""
    word = f"{subject.removesuffix('man')}m[ae]n" if subject.endswith("man") else subject
    return re.search(rf"(?:^|_){word}(?:e?s)?(?:_|$)", text) is not None


def units_on_record(state: PolicyState) -> dict[str, int]:
    """Units bought this game, for every soldier the player can train in its age.

    Zeros are kept: "0 bought" is the fact that a unit was never trained.
    """
    return {
        spec.subject: state.units_bought.get(spec.subject, 0)
        for spec in _SOLDIERS
        if state.civilization.offers(spec) and age_reached(state.age, spec.age)
    }


def unit_name(subject: str, state: PolicyState) -> str:
    """The unit as the action list names it, with the unique unit's own name once read."""
    unique = state.civilization.unique_unit
    if subject == UNIQUE_UNIT.subject and unique is not None:
        return f"{subject} ({unique.name})"
    return subject
