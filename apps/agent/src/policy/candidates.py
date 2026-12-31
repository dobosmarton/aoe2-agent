"""Pure eligibility and executable descriptions for the bounded action catalog."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeAlias, cast

from ..entity_utils import CLASSES_BY_KIND, GATHER_CLASSES_BY_KIND, RESOURCE_KINDS, ResourceKind
from ..players import ENEMY_COLORS, MINE_KINDS, meeting_point, sighting_of
from .allocation import gatherable_kinds, move_source
from .army_start import ARMY_AGE, waits_for_the_army_age
from .catalog import (
    AGE_UPS,
    BY_ID,
    ELITE_UNIQUE_UNIT,
    LARGE_TRAINING_BATCH,
    POPULATION_LIMIT,
    RESEARCH,
    SPECS,
    TRAINING_BANK_SHARE,
    TRAINING_BATCH_LIMIT,
    UNIQUE_UNIT,
    UNITS,
    ActionSpec,
    age_reached,
    next_age,
)
from .home_guard import soldiers_to_keep
from .prices import is_soon_affordable
from .shelter import LONGEST_SHELTER_SECONDS, SECONDS_BETWEEN_BELLS
from .sites import MINE_REACH
from .strong_point import defends_itself, has_strong_point, missing_strong_point
from .targets import next_targets
from .traits import (
    DEFENSIVE_BUILDINGS,
    NEEDS_TARGET,
    ONLY_DEFENSIVE,
    PLACES_INSIDE,
    ROOM_FOR_ALL,
    SOLDIER_BUILDINGS,
    TRAIN_WORKER,
    WORKER_HOME,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from ..players import DarkPlace, EnemyColor, EnemySighting, MineKind
    from .catalog import ActionKind
    from .sites import KnownMine
    from .state import PolicyState

CandidateId: TypeAlias = str
# Population the workers' home, and each building that trains soldiers, can add while
# a house goes up, and the most room worth keeping free.
_ROOM_PER_WORKER_HOME = 2
_ROOM_PER_BARRACKS = 3
_MOST_ROOM = 15
# Villagers ordered but not yet delivered, for each Town Center. With one, the Town
# Center idled between a villager's arrival and the next order: 2-3 s of every 16 s
# cycle live.
_VILLAGER_QUEUE_DEPTH = 2
# As many as this where no research has to wait behind them: an age-up queues at the Town
# Center too.
_DEEP_VILLAGER_QUEUE = 5
# Below this share of the most villagers there were, the lost ones are replaced first.
_WORKERS_LOST_SHARE = 0.75
# Villagers one drop-off serves before the walk to it gets long.
_WORKERS_PER_CAMP = 12
# Farms that fit around one place that takes in food, and how many each place has before
# the ground there can count as full.
_FARMS_PER_DROP_OFF = 8
_FEWEST_FARMS_PER_DROP_OFF = 3
# A bank is large when the share an order can spend pays for this many of that order: a
# larger order then still leaves half of the share.
_ORDERS_A_LARGE_BANK_PAYS = 2
# Another building of a kind that trains units pays once the bank could keep it busy for
# this many units, and this many of one kind are enough.
_UNITS_TO_EXPAND = 3 * TRAINING_BATCH_LIMIT
_MOST_OF_A_KIND = 5
# Soldiers an attack needs, whatever shows of the enemy: most of a town stays unseen until
# soldiers get there. On 2026-12-30 one that showed 21 minimap pixels had more than 500, and
# the 23 soldiers that looked like enough for it were lost.
ATTACK_SIZE = 40
# Fewer than this many don't follow an army that already fights: they walk on their own.
_SMALLEST_REINFORCEMENT = 5
# Soldiers trained since the army was last ordered, before they are sent to join it.
_SOLDIERS_TO_GATHER = 5
# With this many soldiers left, wherever they are, villagers aren't on their own.
_SOLDIERS_THAT_DEFEND = 5
_MINING_CAMP = "mining_camp"
_LUMBER_CAMP = "lumber_camp"
_MILL = "mill"
_FARM = "build_farm"
_FARM_WORK = "assign_food"
# Beside this much wood that nobody uses, a farm too many is no loss.
_WOOD_FOR_MORE_FARMS = 1000
# Units that need a target of their own, bought before one is known to get it.
_UNPROVEN_SIEGE = 2
# How long the soldiers get at the enemies near the base before they are sent there
# again. In no danger, the army has other work meanwhile.
_DEFENCE_SECONDS = 90.0
# An army on its way home gets its order again after this long, as the enemies move on.
_RECALL_SECONDS = 30.0
# With this many villagers without work no new one is trained: on 2026-12-28 the agent
# trained villagers while up to 46 stood idle.
_IDLE_BEFORE_TRAINING = 5
# This many get work with one order, where the source has room for them.
_CROWD = 6

BlockKind: TypeAlias = Literal[
    "unavailable",  # the civilization lacks it, or it was bought
    "pending",  # already under way
    "held",  # held back after a failure
    "unread",  # a fact it depends on is not known
    "age",
    "building",  # `subject` doesn't stand
    "age_buildings",  # the age-up's buildings don't stand
    "research",  # `subject` comes first
    "stock",  # not enough of `subject`
    "room",
    "worker",
    "source",  # nothing to gather, or to build a drop-off at
    "enough",  # no more are needed
    "not_due",
    "target",  # no army to send, or nobody to send it to
    "strength",  # too few soldiers for this target, or for a base that defends itself
]


@dataclass(frozen=True, slots=True)
class Block:
    """Why an action isn't possible now, and what it lacks."""

    kind: BlockKind
    subject: str = ""


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    """One eligible action; templates are copied at the validation boundary."""

    id: CandidateId
    description: str
    cost: Mapping[str, int]
    actions: tuple[Mapping[str, object], ...]

    def render(self) -> list[dict[str, object]]:
        return [dict(action) for action in self.actions]


def housing_needed(state: PolicyState) -> bool:
    """Whether what the buildings can train would fill the room left before a house
    started now stands."""
    return (
        state.population_known
        and 0 < state.population_cap < POPULATION_LIMIT
        and state.room_left <= _room_wanted(state)
    )


def _room_wanted(state: PolicyState) -> int:
    trained = sum(state.count_of(building) for building in SOLDIER_BUILDINGS)
    wanted = _ROOM_PER_WORKER_HOME * state.count_of(WORKER_HOME) + _ROOM_PER_BARRACKS * trained
    return min(max(wanted, _ROOM_PER_WORKER_HOME), _MOST_ROOM)


def eligible(spec: ActionSpec, state: PolicyState) -> bool:
    """Game feasibility only. Goals and preferred timing belong to the selector."""
    return blocked_by(spec, state) is None


def blocked_by(spec: ActionSpec, state: PolicyState) -> Block | None:
    """The first thing that keeps `spec` from being done now, or None if nothing does.

    The price comes after everything that says it isn't wanted or possible yet, so
    nobody saves for it too early, and before what changes with each view.
    """
    if spec.id == "wait":
        return None
    return (
        _common_block(spec, state)
        or _kind_block(spec, state)
        or _stock_block(spec, state)
        or (_builder_block(state) if spec.kind == "build" else None)
    )


def _common_block(spec: ActionSpec, state: PolicyState) -> Block | None:
    """What can keep any action back: its state, its age and its building."""
    if spec.id in state.pending_actions:
        return Block("pending")
    if spec.id in state.suppressed_actions:
        return Block("held")
    if not state.civilization.offers(spec):
        return Block("unavailable")
    if not state.age_known and (spec.kind == "research" or spec.age != "Dark Age"):
        return Block("unread", "age")
    if not age_reached(state.age, spec.age):
        return Block("age", spec.age)
    if waits_for_the_army_age(spec, state):
        return Block("age", ARMY_AGE)
    if spec.producer in state.lost_buildings:
        return Block("building", spec.producer)
    if missing := spec.requires - state.buildings_seen:
        return Block("building", min(missing))
    return None


def _stock_block(spec: ActionSpec, state: PolicyState) -> Block | None:
    for kind, price in state.civilization.cost_of(spec):
        if kind not in state.known_resources:
            return Block("unread", kind)
        if state.uncommitted(kind) < price:
            return Block("stock", kind)
    return None


def _kind_block(spec: ActionSpec, state: PolicyState) -> Block | None:
    """What can keep back only an action of this kind."""
    match spec.kind:
        case "build":
            return _build_block(spec, state)
        case "research":
            return _research_block(spec, state)
        case "train":
            return _training_block(spec, state)
        case "assign":
            return _assignment_block(cast("ResourceKind", spec.subject), state)
        case "reassign":
            return _move_block(cast("ResourceKind", spec.subject), state)
        case "attack":
            return _attack_block(spec.subject, state)
        case "defend":
            return _defence_block(state)
        case "gather":
            return _gather_block(state)
        case "scout":
            return _scout_block(state.dark_places, state)
        case "search":
            due = search_due(state)
            return _scout_block(state.search_places, state) if due else Block("not_due")
        case "repair":
            return Block("not_due") if state.base_in_danger or state.repair is None else None
        case "finish":
            return _finish_block(state)
        case "siege":
            return _siege_block(state)
        case "shelter":
            return _shelter_block(state)
        case "call_back":
            return _call_back_block(state)
        case "handoff":
            return None if state.own_army_present else Block("target")
        case "wait" | "trade":
            return None


def _build_block(spec: ActionSpec, state: PolicyState) -> Block | None:
    if spec.subject in state.pending_buildings:
        return Block("pending")
    if spec.subject == "house" and not housing_needed(state):
        return Block("enough")
    if spec.subject == _MINING_CAMP:
        return _mining_camp_block(state)
    if spec.id == _FARM and _farm_waits_for_farmer(state):
        return Block("enough")
    if spec.counted and state.count_of(spec.subject) >= wanted_count(spec, state):
        return Block("enough")
    if spec.subject == _LUMBER_CAMP and "tree" not in state.visible_classes:
        return Block("source", "wood")
    return None


def _farm_waits_for_farmer(state: PolicyState) -> bool:
    """Whether a farm that stands is to be worked before another one is built. With wood to
    spare it isn't: whoever builds a farm works on it. On 2026-12-31 farms that only looked
    free kept new ones back beside 4,000 wood."""
    can_be_worked = state.free_farms > 0 and _FARM_WORK not in state.resting_actions
    return can_be_worked and state.uncommitted("wood") < _WOOD_FOR_MORE_FARMS


def _finish_block(state: PolicyState) -> Block | None:
    """Nobody goes out to build while enemies are in the base, except what defends it."""
    kept_inside = state.base_in_danger and state.unfinished not in DEFENSIVE_BUILDINGS
    return Block("not_due") if kept_inside or not state.unfinished else None


def _builder_block(state: PolicyState) -> Block | None:
    """Whether a villager can be picked to build: an idle one, or one in view."""
    if not state.spatial_valid:
        return Block("unread", "view")
    if state.idle_present is not True and "villager" not in state.visible_classes:
        return Block("worker")
    return None


def _mining_camp_block(state: PolicyState) -> Block | None:
    """A first camp takes any mine in view; each later one needs its own mine. None is
    needed before the age in which villagers are sent to a mine: on 2026-12-30 the first
    100 wood went into a camp nobody used for 10 minutes."""
    if set(MINE_KINDS).isdisjoint(gatherable_kinds(state.age)):
        return Block("age", next_age(state.age))
    if mine_for_camp(state) is not None:
        return None
    if state.count_of(_MINING_CAMP) > 0:
        return Block("enough")
    in_view = {"gold_mine", "stone_mine"} & state.visible_classes
    return None if in_view else Block("source", "gold")


def mine_for_camp(state: PolicyState) -> KnownMine | None:
    """The mine the next camp belongs at: the nearest safe one without a camp, of the
    kind the villagers are furthest short of, once the camps of that kind are full."""
    found = (new_mine(kind, state) for kind in _mine_kinds_by_need(state))
    return next((mine for mine in found if mine is not None), None)


def new_mine(kind: ResourceKind, state: PolicyState) -> KnownMine | None:
    """The nearest safe mine of `kind` without a camp, once the camps of `kind` are full.

    A camp at a mine that is nearly used up doesn't count: the next one goes up before
    the mine ends.
    """
    camps = sum(mine.has_camp and not mine.running_low for mine in state.mines if mine.kind == kind)
    if camps and state.villager_jobs.get(kind, 0) < _WORKERS_PER_CAMP * camps:
        return None
    return next((mine for mine in _workable(kind, state) if not mine.has_camp), None)


def mine_to_work(kind: ResourceKind, state: PolicyState) -> KnownMine | None:
    """The nearest safe mine of `kind` with a camp, one that lasts before one that ends:
    where a villager is sent when none is in view."""
    with_camp = [mine for mine in _workable(kind, state) if mine.has_camp]
    return min(with_camp, key=lambda mine: mine.running_low, default=None)


def lasting_mine_known(kind: ResourceKind, state: PolicyState) -> bool:
    """Whether a safe mine of `kind` is known that isn't nearly used up."""
    return any(not mine.running_low for mine in _workable(kind, state))


def _workable(kind: ResourceKind, state: PolicyState) -> Iterator[KnownMine]:
    """The safe mines of `kind`, nearest first: those near the base while one of them
    lasts, and then those further away too."""
    safe = [mine for mine in state.mines if mine.kind == kind and mine.safe]
    near = [mine for mine in safe if mine.distance <= MINE_REACH]
    return iter(near if any(not mine.running_low for mine in near) else safe)


def workers_without_camp(kind: ResourceKind, state: PolicyState) -> int:
    """How many villagers on `kind` find no place at a camp, and carry each load far. Food
    is left out: farms only go up beside a place that takes it in. A mining camp counts for
    each kind of mine, because the camera doesn't always show which one it stands at."""
    if kind == "food":
        return 0
    camps = state.count_of(_MINING_CAMP if kind in MINE_KINDS else _LUMBER_CAMP)
    return max(state.villager_jobs.get(kind, 0) - _WORKERS_PER_CAMP * camps, 0)


def _mine_kinds_by_need(state: PolicyState) -> list[MineKind]:
    """The mine kinds, the one furthest below its share of the villagers first."""
    if state.allocation is None:
        return list(MINE_KINDS)
    allocation = state.allocation
    staffed = sum(state.villager_jobs.get(kind, 0) for kind in RESOURCE_KINDS)
    return sorted(
        MINE_KINDS,
        key=lambda kind: state.villager_jobs.get(kind, 0) - allocation.share(kind) * staffed,
    )


def wanted_count(spec: ActionSpec, state: PolicyState) -> int:
    """How many of a counted building to have: one, and one more for each time what
    stands is too little for the workers or the bank."""
    standing = state.count_of(spec.subject)
    if spec.subject in ONLY_DEFENSIVE:
        return standing + (_side_needs_a_guard(state) and standing < _MOST_OF_A_KIND)
    if standing == 0:
        return 1
    if spec.subject == _LUMBER_CAMP:
        return 1 + state.villager_jobs.get("wood", 0) // _WORKERS_PER_CAMP
    if spec.subject == _MILL:
        return _mills_wanted(standing, state)
    if standing < state.building_targets.get(spec.subject, 0):
        return standing + 1
    if standing < _MOST_OF_A_KIND and (
        spec.subject in DEFENSIVE_BUILDINGS or _outgrown(spec, state)
    ):
        return standing + 1
    return standing


def _side_needs_a_guard(state: PolicyState) -> bool:
    """Whether a weaker building that shoots belongs on an attacked side now.

    The strong point keeps its stone from it, unless the base is in danger and the price is
    still far: on 2026-12-30 two towers took 250 of it in peace, and one more in the last
    raid, when only 70 were missing.
    """
    if state.guard_post is None or has_strong_point(state):
        return state.guard_post is not None
    missing = missing_strong_point(state)
    soon = missing is not None and is_soon_affordable(missing, state)
    return state.base_in_danger and not soon


def _mills_wanted(standing: int, state: PolicyState) -> int:
    """The first mill lets farms be built. Each later one is a new place for farms, once
    the farmers fill the places there are.

    Where no farm finds room any more, that comes sooner, but not before each place has
    some farmers: on 2026-12-28 the agent had 6 mills for 4 farmers.
    """
    farmers = state.villager_jobs.get("food", 0)
    homes = state.count_of(WORKER_HOME)
    wanted = 1 + max(farmers - _FARMS_PER_DROP_OFF * homes, 0) // _FARMS_PER_DROP_OFF
    no_room = _FARM in state.resting_actions
    places_used = farmers >= _FEWEST_FARMS_PER_DROP_OFF * (homes + standing)
    return max(wanted, standing + 1) if no_room and places_used else wanted


def _outgrown(spec: ActionSpec, state: PolicyState) -> bool:
    """Whether the bank, after paying for another `spec`, could keep it busy training."""
    price = dict(state.civilization.cost_of(spec))
    return any(
        all(
            state.uncommitted(kind) - price.get(kind, 0) >= amount * _UNITS_TO_EXPAND
            for kind, amount in state.civilization.cost_of(unit)
        )
        for unit in UNITS.values()
        if unit.producer == spec.subject
        and state.civilization.offers(unit)
        and age_reached(state.age, unit.age)
    )


def _research_block(spec: ActionSpec, state: PolicyState) -> Block | None:
    if spec.subject in state.researched | state.research_purchases:
        return Block("unavailable")
    if spec.subject in state.pending_research:
        return Block("pending")
    if spec.id in _AGE_UP_IDS:
        return _age_up_block(spec.id, state)
    if spec.after and not _line_reached(spec.after, state):
        return Block("research", spec.after)
    return None


def _age_up_block(action_id: str, state: PolicyState) -> Block | None:
    """What keeps an age-up back: another age, its buildings, or a base that can't defend
    itself, once there is an army."""
    age_up = AGE_UPS.get(state.age)
    if age_up is None or age_up.action_id != action_id:
        return Block("unavailable")
    if age_up.missing(state.buildings_seen):
        return Block("age_buildings")
    if age_reached(state.age, ARMY_AGE) and not defends_itself(state):
        return Block("strength")
    return None


def _training_block(spec: ActionSpec, state: PolicyState) -> Block | None:
    if not state.population_known or state.population_cap <= 0:
        return Block("unread", "population")
    if state.room_left <= 0:
        return Block("room")
    bought = state.units_bought.get(spec.subject, 0)
    if spec.subject in NEEDS_TARGET and not state.siege_aimed and bought >= _UNPROVEN_SIEGE:
        return Block("enough")
    return _worker_block(state) if spec.id == TRAIN_WORKER else None


def _worker_block(state: PolicyState) -> Block | None:
    """What keeps the next villager back: those without work, or enough on order."""
    if state.idle_present and (state.idle_count or 0) >= _IDLE_BEFORE_TRAINING:
        return Block("enough")
    return Block("pending") if state.pending_villagers >= _villager_queue(state) else None


def workers_lost(state: PolicyState) -> bool:
    """Whether many of the villagers there once were are gone."""
    villagers = state.villagers
    return villagers is not None and villagers < state.most_villagers * _WORKERS_LOST_SHARE


def _villager_queue(state: PolicyState) -> int:
    """How many villagers can be on order at one time."""
    waits_behind_them = state.age in AGE_UPS and not workers_lost(state)
    depth = _VILLAGER_QUEUE_DEPTH if waits_behind_them else _DEEP_VILLAGER_QUEUE
    return depth * max(state.count_of(WORKER_HOME), 1)


def training_batch(spec: ActionSpec, state: PolicyState) -> int:
    """How many units one order queues: what a share of the uncommitted bank buys, more
    of them from a large bank, and never more than there is room for.

    Game 12 queued one unit per order and trained 41 military units in 89 minutes,
    ending with 46,000 food banked.
    """
    affordable = min(
        int(state.spare(kind) * TRAINING_BANK_SHARE) // price
        for kind, price in state.civilization.cost_of(spec)
    )
    return max(1, min(_largest_batch(spec, state, affordable), affordable, state.room_left))


def _largest_batch(spec: ActionSpec, state: PolicyState, affordable: int) -> int:
    """How many units one order can queue: villagers up to the depth of their queue, and
    soldiers more than usual from a large bank."""
    if spec.id == TRAIN_WORKER:
        return min(_villager_queue(state) - state.pending_villagers, TRAINING_BATCH_LIMIT)
    from_the_bank = affordable // _ORDERS_A_LARGE_BANK_PAYS
    # The game spreads an order over all the buildings of the kind.
    producers = max(state.count_of(spec.producer), 1)
    return min(max(from_the_bank, TRAINING_BATCH_LIMIT), LARGE_TRAINING_BATCH * producers)


def _assignment_block(kind: ResourceKind, state: PolicyState) -> Block | None:
    if state.assignment_pending:
        return Block("pending")
    if not state.spatial_valid:
        return Block("unread", "view")
    if kind not in gatherable_kinds(state.age) or not source_known(kind, state):
        return Block("source", kind)
    return None if state.idle_present else Block("worker")


def crowd_waits(state: PolicyState) -> bool:
    """Whether so many villagers are idle that one order has to give work to all of them:
    one after another, 40 of them waited for 10 minutes on 2026-12-28."""
    return bool(state.idle_present) and (state.idle_count or 0) >= _CROWD


def takes_crowd(kind: ResourceKind, state: PolicyState) -> bool:
    """Whether the sources of `kind` have room for most of the idle villagers at once."""
    if kind in ROOM_FOR_ALL:
        return source_known(kind, state)
    if kind not in MINE_KINDS:
        return False
    camps = sum(mine.has_camp and mine.safe for mine in state.mines if mine.kind == kind)
    room = camps * _WORKERS_PER_CAMP - state.villager_jobs.get(kind, 0)
    return room * 2 >= (state.idle_count or 0)


def source_known(kind: ResourceKind, state: PolicyState) -> bool:
    """Whether `kind` can be gathered: in view, on a free farm, or at a mine with a camp."""
    if kind == "food" and state.free_farms:
        return True
    in_view = GATHER_CLASSES_BY_KIND[kind] & state.visible_classes
    return bool(in_view) or mine_to_work(kind, state) is not None


def _move_block(target: ResourceKind, state: PolicyState) -> Block | None:
    if state.assignment_pending:
        return Block("pending")
    if not state.spatial_valid:
        return Block("unread", "view")
    return None if _reassignment_source(target, state) is not None else Block("not_due")


def _line_reached(earlier: str, state: PolicyState) -> bool:
    """Whether research `earlier` is done, or the civilization got it free: either
    way the next upgrade of its line takes its slot."""
    return earlier in state.research_time_elapsed or RESEARCH[earlier].id in state.civilization.free


def _attack_block(color: str, state: PolicyState) -> Block | None:
    """What keeps the army from a `color` attack: nobody to send it to, no soldier known
    to be free, another enemy it fights now or that is nearer, too few soldiers, or too few
    of them free."""
    if (
        color not in ENEMY_COLORS
        or not state.military
        or color in state.fruitless_targets
        or state.town_of(color) is None
        or _has_other_work(color, state)
    ):
        return Block("target")
    if color not in next_targets(state):
        return Block("target", "a nearer enemy goes first")
    if not strong_enough(state):
        return Block("strength")
    return None if _enough_would_go(color, state) else Block("not_due")


def _has_other_work(color: EnemyColor, state: PolicyState) -> bool:
    """Whether the army has an order that it doesn't leave for `color`.

    One that is all free leaves any, once it is strong enough. Until then it doesn't ask
    for more soldiers: in the simulated games those made the next age 3 minutes late.
    """
    busy = state.army is not None and not state.army.idle
    return busy and not (state.whole_army_free and strong_enough(state))


def strong_enough(state: PolicyState) -> bool:
    """Whether the army can take on an enemy's town, and keep the base safe besides.

    A full population can't make it any stronger, so it goes then as it is.
    """
    if state.military is None or not age_reached(state.age, ARMY_AGE):
        return False
    if state.population >= POPULATION_LIMIT - TRAINING_BATCH_LIMIT:
        return True
    return state.military >= ATTACK_SIZE + soldiers_to_keep(state)


def _enough_would_go(color: EnemyColor, state: PolicyState) -> bool:
    """Whether the soldiers an attack order reaches now are enough for `color`.

    Those that do something else stay where they are, unless the whole army is free, and so
    does the guard. On 2026-12-29 an army of 77 was strong enough, but only 19 of them stood
    idle, and those went alone.
    """
    if state.whole_army_free or state.army is None:
        return True
    needed = _SMALLEST_REINFORCEMENT if _joins_an_attack(color, state) else ATTACK_SIZE
    return state.army.soldiers - soldiers_to_keep(state) >= min(needed, state.military or 0)


def _joins_an_attack(color: EnemyColor, state: PolicyState) -> bool:
    """Whether soldiers sent to `color` meet the army there."""
    order = state.last_attack
    return state.army_away and order is not None and order.color == color


def _defence_block(state: PolicyState) -> Block | None:
    """What keeps the army from the enemies near the base: none move there, no soldier may
    be free, or a large army was sent there a moment ago. An army that has to come home
    is called whatever it does."""
    if not state.military or state.intruder is None:
        return Block("target")
    if state.recall_due:
        called_lately = state.seconds_since_defence < _RECALL_SECONDS
        return Block("not_due") if called_lately else None
    if state.army is not None and not state.army.idle:
        return Block("target")
    sent_lately = state.seconds_since_defence < _DEFENCE_SECONDS
    return Block("not_due") if sent_lately and not state.base_in_danger else None


def _gather_block(state: PolicyState) -> Block | None:
    """What keeps the soldiers from gathering: an attack on the base, too few new ones and
    no army that rests far away, or no place to gather at."""
    enough_to_gather = state.new_soldiers >= _SOLDIERS_TO_GATHER or state.army_rests_away
    if state.base_in_danger or not enough_to_gather:
        return Block("not_due")
    return Block("target") if meeting_point(state.minimap_groups) is None else None


def _siege_block(state: PolicyState) -> Block | None:
    """What keeps a siege unit from its order: an attack on the base, none that waits for
    one, or an enemy whose buildings don't show where the army was sent."""
    order = state.last_attack
    if state.base_in_danger or not state.siege_to_aim or order is None:
        return Block("not_due")
    return Block("target") if state.town_of(order.color) is None else None


def _shelter_block(state: PolicyState) -> Block | None:
    """What speaks against the town bell: villagers that don't die, soldiers that can
    defend them, a bell not long ago, or more villagers than find a place inside."""
    if not state.base_in_danger or not state.villagers_dying:
        return Block("not_due")
    if state.villagers_inside or state.seconds_since_bell < SECONDS_BETWEEN_BELLS:
        return Block("not_due")
    if state.military is None or state.villagers is None:
        return Block("unread", "population")
    if state.military >= _SOLDIERS_THAT_DEFEND:
        return Block("enough")
    places = sum(state.count_of(name) * each for name, each in PLACES_INSIDE.items())
    return Block("room") if state.villagers > places else None


def _call_back_block(state: PolicyState) -> Block | None:
    """What keeps the villagers inside: the attack, but not for long."""
    hides = state.posture == "attack" and state.seconds_since_bell < LONGEST_SHELTER_SECONDS
    return Block("not_due") if hides or not state.villagers_inside else None


def _scout_block(places: Sequence[DarkPlace], state: PolicyState) -> Block | None:
    """What keeps a scout at home: an age without an army, an attack on the base, none of
    the `places` to look at, no soldier but the last one, or none that is known to be free."""
    if not age_reached(state.age, ARMY_AGE) or state.base_in_danger or not places:
        return Block("not_due")
    all_busy = state.army is not None and not state.army.idle and state.new_soldiers <= 0
    return Block("target") if all_busy or (state.military or 0) <= 1 else None


def search_due(state: PolicyState) -> bool:
    """Whether to look for an enemy's town: one is hidden, none shows that the army could
    go to, and it is strong enough to use what a scout finds.

    On 2026-12-30 8 scouts left in the Feudal Age. What they found drew the army away.
    """
    return state.hidden_enemy and not next_targets(state) and strong_enough(state)


def _attack_texts(color: EnemyColor, state: PolicyState) -> tuple[str, ...]:
    """Where the enemy is, how much of it is left, and when the army last went there."""
    sighting = sighting_of(color, state.enemies)
    order = state.last_attack
    texts = () if sighting is None else (_sighting_text(sighting),)
    if order is None or order.color != color:
        return texts
    return (
        *texts,
        f"The army was last sent against it {order.seconds_ago(state.captured_at)} s ago, "
        f"when it covered {order.target_area} minimap pixels.",
    )


def _sighting_text(sighting: EnemySighting) -> str:
    """Where an enemy is and how much of it is left, as the minimap shows it."""
    size = (
        f"It covers {sighting.area} minimap pixels, of the {sighting.peak_area} it covered at most."
    )
    if sighting.distance is None:
        return size
    return f"It is {sighting.distance:.2f} map widths from your base. {size}"


def _reassignment_source(target: ResourceKind, state: PolicyState) -> ResourceKind | None:
    """The resource a working villager moved to `target` comes from, or None.

    The allocation in force decides whether a move is due (`move_source`). Both ends
    must be in view: a villager by its source's resource to click, and a `target`
    to send it to. Every worker count must be read, or a share could not be judged.
    """
    kinds = gatherable_kinds(state.age)
    if (
        state.allocation is None
        or target not in kinds
        or any(kind not in state.villager_jobs for kind in kinds)
        or "villager" not in state.visible_classes
        or not source_known(target, state)
    ):
        return None
    # Of all kinds, also those nobody is sent to in this age: the builder of a mining camp
    # stayed at the gold through the whole Dark Age.
    in_view: list[ResourceKind] = [
        kind for kind in RESOURCE_KINDS if CLASSES_BY_KIND[kind] & state.visible_classes
    ]
    return move_source(state.allocation, state.villager_jobs, target, in_view)


_AGE_UP_IDS = frozenset(age_up.action_id for age_up in AGE_UPS.values())


# The executor's order for each kind of action that needs no more said.
_PLAIN_ORDERS: Mapping[ActionKind, str] = MappingProxyType(
    {
        "defend": "defend_base",
        "gather": "gather_army",
        "scout": "scout",
        "search": "search_enemy",
        "repair": "repair",
        "finish": "finish_building",
        "siege": "aim_siege",
        "shelter": "shelter_villagers",
        "call_back": "call_villagers_back",
    }
)


def feasible_candidates(state: PolicyState) -> tuple[ActionCandidate, ...]:
    return tuple(candidate_for(spec, state) for spec in SPECS if eligible(spec, state))


def find_candidate(
    candidates: tuple[ActionCandidate, ...], candidate_id: str
) -> ActionCandidate | None:
    return next((candidate for candidate in candidates if candidate.id == candidate_id), None)


def candidate_for(spec: ActionSpec, state: PolicyState) -> ActionCandidate:
    order = _order_for(spec, state)
    description = (state.civilization.description_of(spec), *_facts_for(spec, state))
    return ActionCandidate(
        id=spec.id,
        description=" ".join(description),
        cost=MappingProxyType(dict(state.civilization.cost_of(spec))),
        actions=() if order is None else (MappingProxyType(order),),
    )


def _order_for(spec: ActionSpec, state: PolicyState) -> dict[str, object] | None:
    """What the executor is told to do, or None for an action that gives no order."""
    match spec.kind:
        case "build":
            return _build_order(spec, state)
        case "research":
            return {"type": "research", "tech": spec.subject, "intent": spec.id}
        case "train" if spec.id == TRAIN_WORKER:
            return {"type": "queue_villager", "intent": spec.id}
        case "train":
            return {"type": "train_unit", "unit": spec.subject, "intent": spec.id}
        case "assign":
            kind = cast("ResourceKind", spec.subject)
            crowd = crowd_waits(state) and takes_crowd(kind, state)
            return {
                "type": "assign_idle",
                "resource": kind,
                "villagers": "all" if crowd else "one",
                "intent": spec.id,
            }
        case "reassign":
            source = _due_source(spec, state)
            return {
                "type": "reassign",
                "source": source,
                "resource": spec.subject,
                "intent": spec.id,
            }
        case "attack" if spec.subject in ENEMY_COLORS:
            return {"type": "attack_army", "color": spec.subject, "intent": spec.id}
        case "trade":
            lots = _lots(spec, state)
            return {"type": "trade", "trade": spec.id, "lots": lots, "intent": spec.id}
        case _:
            order = _PLAIN_ORDERS.get(spec.kind)
            return None if order is None else {"type": order, "intent": spec.id}


def _build_order(spec: ActionSpec, state: PolicyState) -> dict[str, object]:
    mine = mine_for_camp(state) if spec.subject == _MINING_CAMP else None
    return {
        "type": "build",
        "menu": spec.menu,
        "building_key": spec.key,
        "mine_kind": None if mine is None else mine.kind,
        "intent": f"Build {spec.subject.replace('_', ' ')} (TypeSafe)",
    }


def _facts_for(spec: ActionSpec, state: PolicyState) -> tuple[str, ...]:
    """What this game adds to the description in the catalog."""
    match spec.kind:
        case "research" if spec.id == ELITE_UNIQUE_UNIT.id:
            bought = state.units_bought.get(UNIQUE_UNIT.subject, 0)
            return (f"Unique units bought so far this game: {bought}.",)
        case "train" if spec.id != TRAIN_WORKER:
            bought = state.units_bought.get(spec.subject, 0)
            return (f"Bought so far this game: {bought}.",)
        case "reassign":
            return (f"Now that is {_due_source(spec, state)}.",)
        case "attack" if spec.subject in ENEMY_COLORS:
            return _attack_texts(spec.subject, state)
        case _:
            return ()


def _due_source(spec: ActionSpec, state: PolicyState) -> ResourceKind:
    """The resource the villager of an eligible move comes from."""
    source = _reassignment_source(cast("ResourceKind", spec.subject), state)
    if source is None:
        raise ValueError(f"{spec.id} offered with no villager due to move")
    return source


def _lots(spec: ActionSpec, state: PolicyState) -> int:
    """How many lots one visit to the market trades: at most half of what is spare."""
    affordable = min(
        int(state.spare(kind) * TRAINING_BANK_SHARE) // price for kind, price in spec.cost
    )
    return max(1, min(affordable, TRAINING_BATCH_LIMIT))


def candidate_by_id(candidate_id: str, state: PolicyState) -> ActionCandidate | None:
    spec = BY_ID.get(candidate_id)
    if spec is None or not eligible(spec, state):
        return None
    return candidate_for(spec, state)


__all__ = [
    "ATTACK_SIZE",
    "ActionCandidate",
    "Block",
    "BlockKind",
    "CandidateId",
    "blocked_by",
    "candidate_by_id",
    "crowd_waits",
    "eligible",
    "feasible_candidates",
    "find_candidate",
    "housing_needed",
    "lasting_mine_known",
    "mine_for_camp",
    "mine_to_work",
    "new_mine",
    "search_due",
    "source_known",
    "strong_enough",
    "takes_crowd",
    "training_batch",
    "wanted_count",
    "workers_lost",
    "workers_without_camp",
]
