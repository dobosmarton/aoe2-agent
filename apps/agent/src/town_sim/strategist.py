"""Goals from a script instead of a language model: the same for every run, and free.

They follow what the strategist asked for in the game of 2026-12-28, age by age. A
scenario with goals of its own keeps those from its start to its end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..goals import Goal
from ..policy.allocation import Allocation

if TYPE_CHECKING:
    from ..entity_utils import ResourceKind
    from ..memory import GameState
    from ..players import EnemyColor
    from .scenario import AgeName, GoalLine, Scenario

_Aim = tuple[str, int | str, int]


@dataclass(frozen=True, slots=True)
class _Phase:
    """What the strategist asks for from this many villagers on, in one age."""

    age: AgeName
    villagers: int
    # The metric, the target and the priority of each goal.
    aims: tuple[_Aim, ...]
    food: int
    wood: int
    gold: int = 0
    stone: int = 0

    @property
    def allocation(self) -> Allocation:
        targets: dict[ResourceKind, int] = {
            "food": self.food,
            "wood": self.wood,
            "gold": self.gold,
            "stone": self.stone,
        }
        return Allocation(targets)


_PHASES = (
    _Phase(
        "Dark Age",
        0,
        (
            ("villagers", 10, 9),
            ("building", "mill", 8),
            ("food_workers", 6, 8),
            ("age", "Feudal Age", 4),
        ),
        food=7,
        wood=3,
    ),
    _Phase(
        "Dark Age",
        10,
        (
            ("age", "Feudal Age", 8),
            ("villagers", 26, 7),
            ("food_workers", 14, 5),
            ("wood_workers", 8, 4),
        ),
        food=16,
        wood=10,
    ),
    _Phase(
        "Feudal Age",
        0,
        (
            ("food_workers", 16, 10),
            ("age", "Castle Age", 7),
            ("building", "market", 6),
            ("military", 6, 5),
        ),
        food=22,
        wood=14,
        gold=4,
    ),
    _Phase(
        "Castle Age",
        0,
        (
            ("food_workers", 24, 9),
            ("building", "siege_workshop", 8),
            ("building", "university", 8),
            ("age", "Imperial Age", 7),
            ("military", 30, 6),
        ),
        food=24,
        wood=20,
        gold=11,
    ),
    _Phase(
        "Imperial Age",
        0,
        (
            ("military", 70, 9),
            ("building", "castle", 7),
            ("unit", "5 trebuchet", 7),
            ("research", "paladin", 6),
        ),
        food=30,
        wood=22,
        gold=18,
        stone=5,
    ),
)
_ENEMY_PRIORITY = 7
_ARMY_AGES = frozenset({"Castle Age", "Imperial Age"})


def goals_for(
    scenario: Scenario, game: GameState, out: frozenset[EnemyColor], minute: float
) -> list[Goal]:
    """The goals in force: the scenario's own at that `minute`, or those of the age."""
    if scenario.goals:
        return [_goal_of(line) for line in scenario.goals if line.since <= minute]
    aims = list(_phase_of(game).aims)
    nearest = _nearest_enemy(game, out)
    if nearest is not None and game.current_age in _ARMY_AGES:
        aims.append(("enemy", nearest, _ENEMY_PRIORITY))
    return [_goal(*aim) for aim in aims]


def allocation_for(game: GameState) -> Allocation:
    return _phase_of(game).allocation


def _phase_of(game: GameState) -> _Phase:
    fitting = [
        phase
        for phase in _PHASES
        if phase.age == game.current_age and (game.villagers or 0) >= phase.villagers
    ]
    return fitting[-1] if fitting else _PHASES[0]


def _nearest_enemy(game: GameState, out: frozenset[EnemyColor]) -> EnemyColor | None:
    shown = [each for each in game.enemies if each.distance is not None and each.color not in out]
    nearest = min(shown, key=lambda each: each.distance or 0.0, default=None)
    return None if nearest is None else nearest.color


def _goal_of(line: GoalLine) -> Goal:
    target = int(line.target) if line.target.isdigit() else line.target
    return _goal(line.metric, target, line.priority)


def _goal(metric: str, target: int | str, priority: int) -> Goal:
    return Goal(
        name=f"{metric} {target}",
        type="local",
        metric=metric,
        target=target,
        priority=priority,
        created_turn=0,
    )


__all__ = ["allocation_for", "goals_for"]
