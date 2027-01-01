"""Immutable observed state used by the action catalog and policy."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, assert_never

from ..entity_utils import RESOURCE_KINDS, ResourceKind
from ..players import enemy_sightings, largest_group, own_base
from ..turn_timing import elapsed_ms
from .catalog import next_age
from .civilization import BASE_GAME, Civilization
from .posture import LARGE_RAID_PIXELS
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
    from .frontline import GuardPost
    from .posture import Posture
    from .sites import KnownMine
    from .upkeep import RepairJob

_NO_COUNTS: Mapping[str, int] = MappingProxyType({})


def _no_counts() -> Mapping[str, int]:
    """Shared empty view. A factory because `mappingproxy` is an illegal
    dataclass default on Python 3.11, where it is still unhashable."""
    return _NO_COUNTS


_NO_PEAKS: Mapping[EnemyColor, int] = MappingProxyType({})


# What one unit alone covers on the minimap: a square of about 5 by 5 pixels, less where
# another square lies on it.
UNIT_PIXELS = 20
# Units that stand together cover each other: their squares grow with this power of their
# number. 10 of them show about 80 pixels, and 20 about 120.
CROWDING = 0.6
# Soldiers that make the base safe from the enemies near it: a few against anyone, and
# more than one for each enemy. On 2026-12-30 the least was 15 against a single scout, and
# two scouts held the next age back for 6 minutes.
_SMALLEST_GUARD = 2
_GUARDS_PER_UNIT = 1.5
# A large raid comes in waves. In the games of 2026-12-30 the next one followed within 33 to
# 87 seconds, and after a longer pause only a few enemies stayed.
_WAVES_OVER_SECONDS = 90.0
# All soldiers get their order to defend again after this long, as the enemies move on.
_FULL_DEFENCE_SECONDS = 30.0
# The game selects at most this many units at once.
SELECTION_LIMIT = 60
# This share of the soldiers away stands idle when their fight is over.
_MOST_OF_THE_ARMY = 0.5
# Two readings of one group on the minimap lie this close together, in map widths.
_SAME_GROUP = 0.03


def _units_shown_by(area: float) -> float:
    """About how many units cover this many minimap pixels."""
    return math.pow(area / UNIT_PIXELS, 1 / CROWDING)


def _guard_against(area: float) -> float:
    """How many soldiers are clearly more than the enemies that cover this many pixels."""
    return _SMALLEST_GUARD + _units_shown_by(area) * _GUARDS_PER_UNIT


# The soldiers that make the base safe from a large raid.
LARGE_RAID_GUARD = math.ceil(_guard_against(LARGE_RAID_PIXELS))


def _base_game() -> Civilization:
    # A factory: the reader of old decisions copies a plain default, and this one can't be.
    return BASE_GAME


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
    civilization: Civilization = field(default_factory=_base_game)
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
    # The minimap pixels all the enemies moving near the base cover, and each group of them.
    intruders_area: int = 0
    raiders: tuple[PlayerGroup, ...] = ()
    # How long ago a large raid was last seen near the base.
    seconds_since_large_raid: float = math.inf
    # The enemy squares of every size that stay in one place, wherever they are.
    enemy_buildings: tuple[PlayerGroup, ...] = ()
    # Where the next building that shoots belongs, if a side of the base needs one.
    guard_post: GuardPost | None = None
    # How long ago soldiers were last sent to defend the base, and how long ago all of them.
    seconds_since_defence: float = math.inf
    seconds_since_full_defence: float = math.inf
    # Whether several villagers died within the last minute.
    villagers_dying: bool = False
    # Whether villagers hide inside buildings, and how long ago the bell last rang.
    villagers_inside: bool = False
    seconds_since_bell: float = math.inf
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
    # The unseen parts of the whole map to look for a hidden enemy at, the best first.
    search_places: tuple[DarkPlace, ...] = ()
    # Soldiers bought since the idle ones last got an order.
    new_soldiers: int = 0
    # Soldiers bought since the army left for an attack; None while it is at home. And
    # those that did not go with it.
    soldiers_since_departure: int | None = None
    soldiers_left_behind: int = 0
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
    def age_ahead(self) -> str:
        """The age the base is in once what is paid for is researched."""
        return next_age(self.age) if self.age_up_paid else self.age

    @property
    def room_left(self) -> int:
        """How many more units the houses have room for, those on order counted."""
        return self.population_cap - self.population - self.pending_population

    @property
    def military(self) -> int | None:
        """Army units in the population, or None while either count is unread."""
        if not self.population_known or self.villagers is None:
            return None
        return military_count(self.population, self.villagers)

    @property
    def soldiers_at_home(self) -> int | None:
        """The soldiers that can defend the base now, or None while they are not known.

        Once an army left, those are the ones it left behind and those bought since. On
        2026-12-28 the 90 soldiers at another enemy's town counted too, and nobody was
        trained for 5 minutes while half of the villagers died.
        """
        if self.military is None or self.soldiers_since_departure is None:
            return self.military
        return min(self.military, self.soldiers_left_behind + self.soldiers_since_departure)

    @property
    def base_in_danger(self) -> bool:
        """Whether enemies attack the base and the soldiers there aren't clearly more, or
        don't keep the villagers alive.

        A large army keeps the base safe while other work goes on: on 2026-12-27 the
        whole economy waited for a safe base for 126 of 184 minutes.
        """
        return self.posture == "attack" and not self._guarded

    @property
    def _guarded(self) -> bool:
        """Whether the soldiers at home are enough, and keep the villagers alive."""
        return self.outnumbers_intruders and not self.villagers_dying

    @property
    def outnumbers_intruders(self) -> bool:
        """Whether the soldiers at home are clearly more than what moves near the base."""
        return self._has_at_home(self.guard_needed)

    @property
    def army_away(self) -> bool:
        """Whether the army left for an attack and isn't home again."""
        return self.soldiers_since_departure is not None

    @property
    def whole_army_free(self) -> bool:
        """Whether every soldier can leave for an attack, whatever it does now: all are at
        home, and no enemy is near but a few, which the guard can meet."""
        return not self.army_away and (self.intruder is None or self._only_a_few_near)

    @property
    def _only_a_few_near(self) -> bool:
        """Whether the enemies near the base are no part of a large raid, and do no harm. On
        2026-12-30 a few of them held 66 to 106 soldiers at home for 5 minutes."""
        return self._guarded and self.seconds_since_large_raid >= _WAVES_OVER_SECONDS

    @property
    def recall_due(self) -> bool:
        """Whether the army away has to come home: a raid worth its way, and too few
        soldiers there."""
        return self.army_away and self.army_needed_at_home

    @property
    def full_defence_due(self) -> bool:
        """Whether every soldier goes to the enemies near the base, whatever it does now.

        The game doesn't call all those idle that only stand around: on 2026-12-31 about 25
        stood behind a forest for 3 minutes, no order reached them, and 33 villagers died.
        """
        needed = self.recall_due if self.army_away else self.base_in_danger
        return needed and self.seconds_since_full_defence >= _FULL_DEFENCE_SECONDS

    @property
    def army_needed_at_home(self) -> bool:
        """Whether no soldier can leave for an enemy's town. An army that is away goes on
        while only a few enemies are near the base: new soldiers meet those."""
        return self.base_in_danger and (self._raid_worth_the_way or not self.army_away)

    @property
    def _raid_worth_the_way(self) -> bool:
        """Whether a raid is large, or kills villagers that too few soldiers defend."""
        unopposed = self.villagers_dying and not self.outnumbers_intruders
        return self.large_raid_near or unopposed

    @property
    def large_raid_near(self) -> bool:
        """Whether what is near the base is too large for new soldiers and the buildings, and
        so worth the army's way home. On 2026-12-29 one unit was taken for 5, and 3 raiders
        brought an army back that had just left."""
        return self.intruders_area >= LARGE_RAID_PIXELS

    @property
    def army_rests_away(self) -> bool:
        """Whether most of the army stands idle where it was sent: its enemy is out, or out
        of sight. On 2026-12-28 about 40 soldiers stood in a town they had won until the
        game ended."""
        if not self.army_away or self.army is None or not self.army.idle:
            return False
        away = (self.military or 0) - (self.soldiers_at_home or 0)
        resting = self.army.soldiers - self.new_soldiers - self.soldiers_left_behind
        return resting > 0 and resting >= min(away, SELECTION_LIMIT) * _MOST_OF_THE_ARMY

    @property
    def guard_needed(self) -> float:
        """How many soldiers make the base safe from what moves near it."""
        largest = 0 if self.intruder is None else self.intruder.area
        return _guard_against(max(self.intruders_area, largest))

    @property
    def base_holds(self) -> bool:
        """Whether the soldiers at home are enough for a large raid, and for what is near now.
        On 2026-12-30 new ones took the price of the next age for 15 minutes, while 35 to 70
        stood there."""
        return self._has_at_home(max(self.guard_needed, LARGE_RAID_GUARD))

    def _has_at_home(self, soldiers: float) -> bool:
        """Whether that many soldiers are known to be at home."""
        return self.soldiers_at_home is not None and self.soldiers_at_home >= soldiers

    @property
    def calm(self) -> bool:
        """Whether nothing near the base calls for more soldiers."""
        return self.posture == "peace" or self._guarded

    @property
    def own_base(self) -> PlayerGroup | None:
        """The largest group of the player's own colour on the minimap."""
        return own_base(self.minimap_groups)

    @property
    def enemies(self) -> tuple[EnemySighting, ...]:
        """Each enemy the minimap has shown this game, as it shows now. One that shows no
        large group counts with the buildings of it that do show."""
        large = {group.color for group in self.minimap_groups}
        small = tuple(group for group in self.enemy_buildings if group.color not in large)
        return enemy_sightings((*self.minimap_groups, *small), self.enemy_peaks)

    def count_of(self, building: str) -> int:
        """How many of `building` stand. The game starts with the workers' home."""
        if building in self.lost_buildings:
            return 0
        assumed = building in self.buildings_seen or building == WORKER_HOME
        return self.building_counts.get(building, int(assumed))

    def largest_group(self, color: PlayerColor) -> PlayerGroup | None:
        """The largest group of one player's colour on the minimap, if it shows."""
        return largest_group(self.minimap_groups, color)

    def town_of(self, color: PlayerColor) -> PlayerGroup | None:
        """Where one enemy can be attacked: its largest group that isn't a raid on the
        base, or else its largest building that shows."""
        return self._large_town(color) or largest_group(self.enemy_buildings, color)

    @property
    def hidden_enemy(self) -> bool:
        """Whether an enemy is in the game whose town the minimap doesn't show.

        With every known enemy out and the game still on, one was never seen.
        """
        known = self.enemies_in_the_game
        return not known or any(self._large_town(color) is None for color in known)

    @property
    def enemies_in_the_game(self) -> frozenset[PlayerColor]:
        """The enemies seen so far that aren't out."""
        groups = (*self.raiders, *self.enemy_buildings)
        seen: set[PlayerColor] = {enemy.color for enemy in self.enemies}
        seen |= {group.color for group in groups}
        return frozenset(seen - self.players_out)

    def _large_town(self, color: PlayerColor) -> PlayerGroup | None:
        towns = tuple(group for group in self.minimap_groups if not self._is_raid(group))
        return largest_group(towns, color)

    def _is_raid(self, group: PlayerGroup) -> bool:
        return any(
            raider.color == group.color and raider.distance_to(group) <= _SAME_GROUP
            for raider in self.raiders
        )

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

    @property
    def lacking(self) -> frozenset[ResourceKind]:
        """The resources the bank holds too little of for the purchase that is saved for."""
        return frozenset(
            kind
            for kind in RESOURCE_KINDS
            if self.uncommitted(kind) < self.saved_resources.get(kind, 0)
        )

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
