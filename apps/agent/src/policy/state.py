"""Immutable observed state used by the action catalog and policy."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, assert_never

from ..players import enemy_sightings, largest_group, own_base
from ..turn_timing import elapsed_ms
from .civilization import BASE_GAME, Civilization
from .traits import WORKER_HOME

if TYPE_CHECKING:
    from collections.abc import Mapping

    from core import WorldState

    from ..game_profile import PlayerColor
    from ..memory import GameState
    from ..players import AttackOrder, DarkPlace, EnemyColor, EnemySighting, PlayerGroup
    from .allocation import Allocation
    from .army import ArmyReading
    from .catalog import Resource
    from .posture import Posture
    from .sites import KnownMine
    from .upkeep import RepairJob

_NO_COUNTS: Mapping[str, int] = MappingProxyType({})


def _no_counts() -> Mapping[str, int]:
    """Shared empty view. A factory because `mappingproxy` is an illegal
    dataclass default on Python 3.11, where it is still unhashable."""
    return _NO_COUNTS


_NO_PEAKS: Mapping[EnemyColor, int] = MappingProxyType({})


# Soldiers that make the base safe from the enemies near it: some against anyone, and two
# for each enemy unit, which covers about 4 minimap pixels.
_SMALLEST_GUARD = 15
_GUARDS_PER_PIXEL = 0.5


def _no_peaks() -> Mapping[EnemyColor, int]:
    """Shared empty view, for the reason `_no_counts` gives."""
    return _NO_PEAKS


@dataclass(frozen=True, slots=True)
class PolicyState:
    """Everything a decision may read, from either the real game or simulator.

    Genuinely immutable: the actor shares one snapshot across policy paths, so
    `villager_jobs` is a read-only view, not a dict a caller could mutate.
    """

    age: str = "Dark Age"
    age_known: bool = True
    food: int = 0
    wood: int = 0
    gold: int = 0
    stone: int = 0
    population: int = 0
    population_cap: int = 0
    population_known: bool = True
    villagers: int | None = None
    # The most villagers there were at one time.
    most_villagers: int = 0
    villagers_ordered: int = 0
    buildings_seen: frozenset[str] = frozenset()
    pending_buildings: frozenset[str] = frozenset()
    building_purchases: frozenset[str] = frozenset()
    pending_research: frozenset[str] = frozenset()
    age_up_paid: frozenset[str] = frozenset()
    research_purchases: frozenset[str] = frozenset()
    researched: frozenset[str] = frozenset()
    # Paid research whose research time has passed. Completion itself is never
    # observed; this only says the next upgrade of its line may be in the panel.
    research_time_elapsed: frozenset[str] = frozenset()
    # What the player's civilization lacks or pays differently from the base game.
    civilization: Civilization = BASE_GAME
    pending_actions: frozenset[str] = frozenset()
    suppressed_actions: frozenset[str] = frozenset()
    reserved_resources: Mapping[str, int] = field(default_factory=_no_counts)
    pending_population: int = 0
    pending_villagers: int = 0
    assignment_pending: bool = False
    food_stalled: bool = False
    tc_stalled: bool = False
    # Actions that failed several times in a row: other ways to the same end go first.
    resting_actions: frozenset[str] = frozenset()
    # What the last choice left in the bank for a purchase that matters more.
    saved_resources: Mapping[str, int] = field(default_factory=_no_counts)
    # How many of each counted building stand; one that isn't listed stands once if at all.
    building_counts: Mapping[str, int] = field(default_factory=_no_counts)
    # How many of a building the strategist's goals ask for, where that is more than one.
    building_targets: Mapping[str, int] = field(default_factory=_no_counts)
    # Buildings that stood and are gone, as far as the evidence says.
    lost_buildings: frozenset[str] = frozenset()
    # The mines the minimap shows, nearest the base first.
    mines: tuple[KnownMine, ...] = ()
    posture: Posture = "peace"
    # The largest group of enemies moving near the base.
    intruder: PlayerGroup | None = None
    # The minimap pixels all the enemies moving near the base cover.
    intruders_area: int = 0
    # How long ago the idle soldiers were last sent to defend the base.
    seconds_since_defence: float = math.inf
    # The building to repair next, or to look at for damage.
    repair: RepairJob | None = None
    # Whether siege units that need a target of their own can be near the enemy now, and
    # whether such an order ever worked.
    siege_to_aim: bool = False
    siege_aimed: bool = False
    # A building that was paid for and never seen finished, once it is time to look at it.
    unfinished: str = ""
    # Farms in view that nobody works on.
    free_farms: int = 0
    # The unseen parts of the map a scout can look at now, nearest the base first.
    dark_places: tuple[DarkPlace, ...] = ()
    # Soldiers bought since the idle ones last got an order.
    new_soldiers: int = 0
    # The enemies the score list crosses out: they are no targets any more.
    players_out: frozenset[EnemyColor] = frozenset()
    # Enemies the last attacks took nothing from: they may be out of the game.
    fruitless_targets: frozenset[EnemyColor] = frozenset()
    visible_classes: frozenset[str] = frozenset()
    own_army_present: bool = False
    spatial_valid: bool = True
    known_resources: frozenset[str] = frozenset({"food", "wood", "gold", "stone"})
    idle_present: bool | None = None
    idle_count: int | None = None
    idle_streak: int = 0
    # Every player's groups on the minimap; empty until it is read.
    minimap_groups: tuple[PlayerGroup, ...] = ()
    # The most minimap pixels each enemy colour covered in one reading this game.
    enemy_peaks: Mapping[EnemyColor, int] = field(default_factory=_no_peaks)
    last_attack: AttackOrder | None = None
    # Whether the last look found idle soldiers; None before the first look.
    army: ArmyReading | None = None
    # Soldiers whose purchase settled this game, by unit; losses are not seen.
    units_bought: Mapping[str, int] = field(default_factory=_no_counts)
    villager_jobs: Mapping[str, int] = field(default_factory=_no_counts)
    # The villagers wanted on each resource, with the famine and bank overrides
    # applied; None where no allocation is known, as in the executor's own checks.
    allocation: Allocation | None = None
    turn: int = 0
    captured_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        object.__setattr__(self, "villager_jobs", MappingProxyType(dict(self.villager_jobs)))
        object.__setattr__(
            self, "reserved_resources", MappingProxyType(dict(self.reserved_resources))
        )
        object.__setattr__(self, "saved_resources", MappingProxyType(dict(self.saved_resources)))
        object.__setattr__(self, "building_counts", MappingProxyType(dict(self.building_counts)))
        object.__setattr__(self, "building_targets", MappingProxyType(dict(self.building_targets)))
        object.__setattr__(self, "enemy_peaks", MappingProxyType(dict(self.enemy_peaks)))
        object.__setattr__(self, "units_bought", MappingProxyType(dict(self.units_bought)))

    @property
    def age_ms(self) -> float:
        """Milliseconds since this snapshot was taken."""
        return elapsed_ms(self.captured_at)

    @property
    def military(self) -> int | None:
        """Army units in the population, or None while either count is unread."""
        if not self.population_known or self.villagers is None:
            return None
        return military_count(self.population, self.villagers)

    @property
    def base_in_danger(self) -> bool:
        """Whether enemies attack the base and the army isn't clearly larger than they are.

        A large army keeps the base safe while other work goes on: on 2026-12-27 the
        whole economy waited for a safe base for 126 of 184 minutes.
        """
        return self.posture == "attack" and not self.outnumbers_intruders

    @property
    def outnumbers_intruders(self) -> bool:
        """Whether the army is clearly larger than what moves near the base."""
        return self.military is not None and self.military >= self.guard_needed

    @property
    def guard_needed(self) -> float:
        """How many soldiers make the base safe from what moves near it."""
        largest = 0 if self.intruder is None else self.intruder.area
        return _SMALLEST_GUARD + max(self.intruders_area, largest) * _GUARDS_PER_PIXEL

    @property
    def calm(self) -> bool:
        """Whether nothing near the base calls for more soldiers."""
        return self.posture == "peace" or self.outnumbers_intruders

    @property
    def own_base(self) -> PlayerGroup | None:
        """The largest group of the player's own colour on the minimap."""
        return own_base(self.minimap_groups)

    @property
    def enemies(self) -> tuple[EnemySighting, ...]:
        """Each enemy the minimap has shown this game, as it shows now."""
        return enemy_sightings(self.minimap_groups, self.enemy_peaks)

    def count_of(self, building: str) -> int:
        """How many of `building` stand. The game starts with the workers' home."""
        if building in self.lost_buildings:
            return 0
        assumed = building in self.buildings_seen or building == WORKER_HOME
        return self.building_counts.get(building, int(assumed))

    def largest_group(self, color: PlayerColor) -> PlayerGroup | None:
        """The largest group of one player's colour on the minimap, if it shows."""
        return largest_group(self.minimap_groups, color)

    def banked(self, kind: Resource) -> int:
        """The HUD amount of one resource."""
        match kind:
            case "food":
                return self.food
            case "wood":
                return self.wood
            case "gold":
                return self.gold
            case "stone":
                return self.stone
            case _:
                assert_never(kind)

    def uncommitted(self, kind: Resource) -> int:
        """What is banked of one resource and not yet owed to an unsettled purchase."""
        return self.banked(kind) - self.reserved_resources.get(kind, 0)

    def spare(self, kind: Resource) -> int:
        """What is uncommitted and not saved for a purchase that matters more."""
        return max(self.uncommitted(kind) - self.saved_resources.get(kind, 0), 0)


def military_count(population: int, villagers: int) -> int:
    """Army units: everything in the population that is not a villager."""
    return max(population - villagers, 0)


def _as_int(value: object) -> int:
    """Coerce a resource reading; OCR and LLM values cross an untyped boundary."""
    if isinstance(value, (int, float, str)):
        try:
            return int(value)
        except ValueError:
            return 0
    return 0


def from_game_state(
    state: GameState,
    *,
    captured_at: float,
    villager_jobs: Mapping[str, int] | None = None,
    pending_buildings: frozenset[str] = frozenset(),
    known_resources: frozenset[str] | None = None,
) -> PolicyState:
    """Build from the real game's `memory.GameState`.

    `captured_at` is when the frame was grabbed, not when this call runs.
    Required: letting it default made every `max_state_age_ms` a tautology.
    """
    resources = state.resources
    jobs = _NO_COUNTS if villager_jobs is None else MappingProxyType(dict(villager_jobs))
    return PolicyState(
        age=state.current_age,
        food=_as_int(resources.get("food", 0)),
        wood=_as_int(resources.get("wood", 0)),
        gold=_as_int(resources.get("gold", 0)),
        stone=_as_int(resources.get("stone", 0)),
        population=state.population,
        population_cap=state.population_cap,
        villagers=state.villagers,
        villagers_ordered=state.villagers_ordered,
        units_bought=state.units_bought,
        buildings_seen=state.buildings_seen,
        pending_buildings=pending_buildings,
        known_resources=(
            known_resources
            if known_resources is not None
            else frozenset({"food", "wood", "gold", "stone"})
        ),
        idle_present=state.idle_present,
        idle_count=state.idle_count,
        idle_streak=state.idle_streak,
        villager_jobs=jobs if villager_jobs is not None else state.worker_counts,
        captured_at=captured_at,
    )


def from_world_state(state: WorldState) -> PolicyState:
    """Build from the simulator's `core.WorldState`.

    The simulator has no idle badge, so idle dispatch stays dormant there until
    Phase 5.2 renders resources.
    """
    return PolicyState(
        age=state.age,
        food=int(state.food),
        wood=int(state.wood),
        gold=int(state.gold),
        stone=int(state.stone),
        population=state.population,
        population_cap=state.pop_cap,
        villagers_ordered=state.population + len(state.villager_queue),
        buildings_seen=frozenset(state.buildings),
        turn=state.turn,
    )
