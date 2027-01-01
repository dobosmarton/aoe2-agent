"""Plays one scenario once: the world, the agent's own state upkeep and its decisions, on
a clock that only moves when the simulation moves it."""

from __future__ import annotations

import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

from .. import executor
from ..executor import ActionLedger, ActionResult
from ..goals import GoalManager
from ..loops.act import longest_hold, settle_attempt
from ..loops.perceive import sync_world_state
from ..memory import AgentMemory
from ..players import AttackOrder
from ..policy.aims import building_targets
from ..policy.allocation import for_state
from ..policy.candidates import eligible
from ..policy.catalog import BY_ID, POPULATION_LIMIT
from ..policy.request import policy_goals
from ..reading_filter import ExactReadings
from ..window import NullBackend, use_backend
from . import eyes
from .hands import Hands, notice_finished
from .strategist import allocation_for, goals_for
from .world import RESEARCH_AGES, Happening, World, world_of

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

    from ..decision_log import DecisionLog
    from ..entity_utils import ResourceKind
    from ..players import EnemyColor
    from ..policy.advice import PolicyGoal
    from ..policy.decide import Decided
    from ..policy.state import PolicyState
    from .deciders import Decider
    from .scenario import Scenario
    from .town import Building

# The clock starts late enough that "never" and "long ago" are not mixed up.
_CLOCK_START = 10_000.0
_LOOK_SECONDS = 2.0
_SAMPLE_SECONDS = 10.0
_GOALS_SECONDS = 30.0
# From the end of one action to the start of the next, in the game of 2026-12-29 at full
# speed: before it macOS slowed the agent, and each order took about 4 times as long.
_THINK_SECONDS = 0.2
# The resource bar is read this soon after the last input of an order.
_READ_AFTER = 0.2
# How long after it stands a building is in view.
_NOTICED_AFTER = (2.0, 25.0)
# How long each order took, from its first input to the reading after it.
_ORDER_SECONDS: Mapping[str, float] = MappingProxyType(
    {
        "build": 3.0,
        "research": 1.1,
        "queue_villager": 1.2,
        "train_unit": 1.2,
        "assign_idle": 1.2,
        "reassign": 0.7,
        "read_army": 0.7,
        "attack_army": 3.0,
        "defend_base": 4.3,
        "gather_army": 2.3,
        "aim_siege": 0.5,
        "read_unique_unit": 1.5,
    }
)
_OTHER_ORDER_SECONDS = 1.6
# The scout every game starts with is not one the agent bought.
_GIVEN_SOLDIERS = Counter({"scout_cavalry": 1})


class Ordered(NamedTuple):
    """An action the agent ran, and whether its order worked."""

    second: float
    action: str
    worked: bool
    need: str


@dataclass(frozen=True, slots=True)
class Sample:
    """The true state of the town at one moment."""

    second: float
    age: str
    villagers: int
    idle: int
    soldiers: int
    # The soldiers among them that stand idle away from the base.
    resting_away: int
    room: int
    bank: Mapping[ResourceKind, int]
    gathered: Mapping[ResourceKind, float]
    standing: Counter[str]

    @property
    def lacks_room(self) -> bool:
        return self.villagers + self.soldiers >= self.room < POPULATION_LIMIT


@dataclass(frozen=True, slots=True)
class Played:
    """All that a check can be about."""

    scenario: Scenario
    seed: int
    world: World
    samples: tuple[Sample, ...]
    orders: tuple[Ordered, ...]

    @property
    def happened(self) -> tuple[Happening, ...]:
        return tuple(self.world.happened)


@dataclass(slots=True)
class _Game:
    scenario: Scenario
    world: World
    decider: Decider
    ledger: ActionLedger
    log: DecisionLog | None = None
    goals: GoalManager = field(default_factory=GoalManager)
    memory: AgentMemory = field(
        default_factory=lambda: AgentMemory(resource_filter=ExactReadings())
    )
    samples: list[Sample] = field(default_factory=list)
    orders: list[Ordered] = field(default_factory=list)
    _hands: Hands = field(init=False)
    _seen_events: int = 0
    _to_notice: list[tuple[float, Building]] = field(default_factory=list)
    _goals_at: float = 0.0
    _sampled_at: float = -_SAMPLE_SECONDS

    def __post_init__(self) -> None:
        self._hands = Hands(
            self.world,
            self.ledger,
            clumsiness=self.scenario.clumsiness,
            lost_builders=self.scenario.lost_builders,
            now=self.now,
        )

    def now(self) -> float:
        return _CLOCK_START + self.world.second

    @property
    def over(self) -> bool:
        lasted = self.world.second >= self.scenario.minutes * 60
        return lasted or self.world.won or not self.world.alive

    def play(self) -> None:
        self._look()
        while not self.over:
            self._set_goals()
            self._act()
        self._sample()

    # ── Time ──────────────────────────────────────────────────────────────

    def _pass(self, seconds: float) -> None:
        """Let the world go on, with a look at it every few seconds."""
        while seconds > 0 and not self.over:
            step = min(seconds, _LOOK_SECONDS)
            self.world.pass_time(step)
            self._look()
            seconds -= step

    def _sample(self) -> None:
        town = self.world.town
        self._sampled_at = self.world.second
        self.samples.append(
            Sample(
                second=self.world.second,
                age=town.age,
                villagers=town.villagers,
                idle=town.idle,
                soldiers=self.world.soldiers,
                resting_away=self.world.resting_away,
                room=town.room,
                bank={kind: int(amount) for kind, amount in town.bank.items()},
                gathered=dict(town.gathered),
                standing=Counter(each.kind for each in town.buildings if each.stands),
            )
        )

    # ── What the agent sees ───────────────────────────────────────────────

    def _look(self) -> None:
        if self.world.second - self._sampled_at >= _SAMPLE_SECONDS:
            self._sample()
        now, ledger = self.now(), self.ledger
        executor.set_detected_entities(eyes.entities_in_view(self.world))
        readings = eyes.resource_bar(self.world)
        sync_world_state(
            self.memory,
            self.goals,
            readings,
            captured_at=now,
            input_revision=ledger.input_revision,
        )
        self.goals.evaluate_progress(self.memory.game_state, len(self.orders), frozenset(readings))
        self._notice_buildings()
        ledger.observe_players_out(self.world.beaten)
        ledger.observe_minimap(eyes.minimap_groups(self.world), now)
        ledger.observe_surroundings(eyes.surroundings(self.world), now)
        if self.world.harmed_at == self.world.second:
            ledger.note_attack_message(now)

    def _notice_buildings(self) -> None:
        rng, second = self.world.rng, self.world.second
        self._to_notice.extend(
            (second + rng.uniform(*_NOTICED_AFTER), building)
            for building in self.world.take_finished()
        )
        due = [building for at, building in self._to_notice if at <= second]
        self._to_notice = [each for each in self._to_notice if each[0] > second]
        for building in due:
            notice_finished(self.ledger, building, self.now())

    # ── What the agent does ───────────────────────────────────────────────

    def _set_goals(self) -> None:
        if self.world.second < self._goals_at:
            return
        self._goals_at = self.world.second + _GOALS_SECONDS
        game = self.memory.game_state
        minute = self.world.second / 60
        self.goals.set_goals(goals_for(self.scenario, game, self.ledger.players_out, minute))
        self.goals.set_allocation(allocation_for(game))

    def _act(self) -> None:
        """Make one decision and carry it out."""
        decided = self._decide(self._state(), policy_goals(self.goals.active_goals))
        commands = decided.candidate.render()
        if not commands:
            self._pass(_LOOK_SECONDS)
            return
        before = self.ledger.next_operation_id
        results = [self._carry_out(decided.candidate.id, command) for command in commands]
        action = decided.candidate.id
        self.decider.record_attempt(decided, self.now())
        settle_attempt(self.ledger, action, results, before, longest_hold(decided.option))
        worked = all(result.success for result in results)
        self.orders.append(Ordered(self.world.second, action, worked, decided.need))
        self._pass(_THINK_SECONDS)

    def _carry_out(self, action: str, command: Mapping[str, object]) -> ActionResult:
        """Run one order: the town goes on while the mouse moves, so what the order was
        given for can be gone at its end."""
        self._pass(_seconds(command) - _READ_AFTER)
        state = self._state()
        # A reading of the panel has no entry in the catalog: it is always possible.
        spec = BY_ID.get(action)
        if spec is not None and not eligible(spec, state):
            return ActionResult(False, f"{action} is no longer possible")
        result = self._hands.carry_out(command, state)
        self._pass(_READ_AFTER)
        return result

    def _state(self) -> PolicyState:
        """The state as the act loop builds it, with the view of the simulated base."""
        state = replace(
            executor.ledger_policy_state(self.ledger),
            idle_streak=self.memory.game_state.idle_streak,
            visible_classes=eyes.classes_in_view(self.world),
            free_farms=eyes.free_farms(self.world),
        )
        return replace(state, allocation=for_state(state, self.goals.allocation))

    def _decide(self, state: PolicyState, goals: tuple[PolicyGoal, ...]) -> Decided:
        remembered = None if self.log is None else self.log.snapshot(self.decider.arbiter)
        decided = self.decider.decide(state, goals, self.now())
        if self.log is not None:
            self.log.write(
                now=self.now(),
                state=state,
                goals=goals,
                probabilities={},
                remembered=remembered,
                decided=decided,
            )
        if decided.choice is not None:
            self.ledger.saved_resources = decided.choice.saved
            self.ledger.building_targets = building_targets(goals)
        return decided


def play(scenario: Scenario, seed: int, decider: Decider, log: DecisionLog | None = None) -> Played:
    """One run of `scenario`; the same seed gives the same run."""
    world = world_of(scenario, seed)
    game = _Game(scenario, world, decider, _ledger_of(world, scenario.town.soldiers_at), log)
    with _bound(game):
        game.play()
    return Played(scenario, seed, world, tuple(game.samples), tuple(game.orders))


@contextmanager
def _bound(game: _Game) -> Generator[None]:
    """Give the executor's bookkeeping the simulated ledger and clock, and take them back.

    It gets no window either: an open game would change the ground it measures.
    """
    token = executor.bind_ledger(game.ledger)
    executor.set_clock(game.now)
    try:
        with use_backend(NullBackend()):
            yield
    finally:
        executor.set_clock(time.monotonic)
        executor.set_detected_entities([])
        executor.unbind_ledger(token)


def _ledger_of(world: World, attacked: EnemyColor | None) -> ActionLedger:
    """What the agent knows at the start: all that it would have built and bought, and the
    enemy it would have sent the army against."""
    town = world.town
    standing = Counter(building.kind for building in town.buildings)
    ages = {name for name in town.researched if name in RESEARCH_AGES}
    ledger = ActionLedger(
        buildings_confirmed=set(standing),
        building_counts=dict(standing),
        camps=[mine.place for mine in town.mines if mine.camp],
        researched=ages,
        research_purchases=dict.fromkeys(town.researched, 0.0),
        units_bought=sum((squad.units for squad in world.army), Counter()) - _GIVEN_SOLDIERS,
    )
    ledger.soldiers_ordered = ledger.units_bought.total()
    if attacked is not None:
        ledger.last_attack = AttackOrder(
            attacked, _CLOCK_START, round(world.neighbour(attacked).size)
        )
        ledger.travel.note_departure(ledger.units_bought.total())
    return ledger


def _seconds(command: Mapping[str, object]) -> float:
    return _ORDER_SECONDS.get(str(command["type"]), _OTHER_ORDER_SECONDS)


__all__ = ["Ordered", "Played", "Sample", "play"]
