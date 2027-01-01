"""Action executor module for AoE2 LLM Agent.

Dispatches validated actions to per-type handler functions.
"""

import asyncio
import contextlib
import io
import math
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, NamedTuple, Self, TypeAlias, cast

import numpy as np
import pyautogui
import structlog
from PIL import Image
from pydantic import BaseModel

from .army_panel import SelectedArmy, count_pictures, read_selected_army
from .background import in_background
from .base_watch import BaseWatch
from .camera_motion import MOBILE_CLASSES
from .command_grid import CommandIcon, icon_point, shows
from .config import config
from .detector_scale import REFERENCE_TC_WIDTH
from .entity_snapshot import (
    MAX_SPATIAL_AGE_SECONDS,
    STATIC_SPATIAL_AGE_SECONDS,
    Box,
    snapshot_entities,
    snapshot_entity,
)
from .entity_utils import (
    CLASSES_BY_KIND,
    DROP_OFF_CLASSES_BY_KIND,
    GATHER_CLASSES_BY_KIND,
    RESOURCE_KINDS,
    ResourceKind,
    iter_attrs,
    nearest_center_of_classes,
)
from .farms import FarmInView, farms_in_view
from .ground_look import Plot, smooth_ground_first
from .ground_search import Ground, Meets, boxes_meet, diamonds_meet, free_spots, spread
from .help_panel import NO_PANEL, ButtonHelp, Unread, button_point, read_help_panel
from .hud_layout import REFERENCE_HEIGHT, HudLayout, Rect, hud_layout_for
from .models import Action, validate_action
from .placement_preview import PreviewKind, PreviewRegion, read_preview
from .placement_rules import (
    CAMP_GROUND_TILES,
    PlacementRule,
    TownPlace,
    builds_beside,
    farm_ground_last,
    keeps_apart,
    most_protected_first,
    needs_neighbour,
    placement_rule,
    tiles_between,
)
from .players import (
    ENEMY_COLORS,
    MINE_KINDS,
    AttackOrder,
    DarkPlace,
    EnemyColor,
    EnemySighting,
    MapPlace,
    MineKind,
    MinimapReading,
    PlayerGroup,
    Surroundings,
    enemy_sightings,
    meeting_point,
    own_base,
    raised_peaks,
    sighting_of,
    without_players,
)
from .policy.army import ArmyReading, ArmyTravel
from .policy.beliefs import Belief, Beliefs
from .policy.block_reasons import block_reason
from .policy.candidates import eligible, mine_for_camp, mine_to_work, new_mine, training_batch
from .policy.catalog import (
    BUILDINGS,
    BY_ID,
    DEFEND_BASE,
    ELITE_UNIQUE_UNIT,
    FEUDAL_BUILDINGS,
    RESEARCH,
    TOWN_CENTER_KEY,
    UNIQUE_UNIT,
    UNITS,
    ActionSpec,
    Cost,
    Resource,
    attack_action,
    buildings_with_a_key,
    goto_keys,
)
from .policy.civilization import BASE_GAME, Civilization, UniqueUnit
from .policy.farm_watch import FarmLook, FarmWatch
from .policy.frontline import GuardPost, edge_towards
from .policy.home_guard import soldiers_to_keep
from .policy.losses import VillagerWatch
from .policy.posture import meets_at_edge
from .policy.reading import READ_ARMY, READ_UNIQUE_UNIT, elite_upgrade_unread
from .policy.shelter import Shelter
from .policy.shut_in import IdleVillager, ShutInWatch, Work
from .policy.siege import SiegeWatch
from .policy.sites import KnownMine
from .policy.state import SELECTION_LIMIT, PolicyState
from .policy.targets import TargetBook
from .policy.traits import DEFENSIVE_BUILDINGS, NEEDS_TARGET, WORKER_HOME, is_siege_name
from .policy.upkeep import WORTH_REPAIR, RepairJob, UpkeepBook
from .spend_evidence import ResourceReading, ResourceTrace
from .targeting import ClickTarget, click_point, gather_target, nearest_of, nearest_target
from .turn_timing import elapsed_ms
from .villager_roles import infer_jobs, workers_of
from .window import (
    Platform,
    ensure_game_focused,
    game_in_front,
    game_platform,
    get_game_window_rect,
    get_input_scale,
    to_input_point,
)
from .worksites import SiteView, Worksite, Worksites, crew_for, pace_of

log = structlog.stdlib.get_logger()


_clock: Callable[[], float] = time.monotonic


def set_clock(clock: Callable[[], float]) -> None:
    """Take the time from `clock`: the town simulator plays an hour in a second."""
    global _clock
    _clock = clock


def _now() -> float:
    """Monotonic seconds; one seam, so a test can advance the clock. Build-gate
    deadlines are wall clock because perception has its own cadence (Phase 3)."""
    return _clock()


# Configure pyautogui for better game compatibility
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.02

# Module-level state (updated per-action batch)
_window_offset: tuple[int, int] = (0, 0)
# Frame pixels per input unit: 2 on a Retina Mac, where the mouse moves in points.
_input_scale: float = 1.0
_platform: Platform = "none"
# The catalog's modifiers mapped to the keys the Mac game binds (see GameProfile).
_modifier_map: dict[str, str] = {}
# The mouse button that gives units orders, from the game profile.
_command_button: Literal["left", "right"] = "right"
_detected_entities: list[dict] = []
# The detections from the capture before, to tell a walking villager from a working one.
_earlier_entities: list[dict[str, object]] = []
# The encoded frame those entities came from: placement reads unexplored ground from it.
_ground_frame: bytes = b""
_ground_luma: "tuple[bytes, _Luma] | None" = None  # The frame, decoded for `_explored`.
_rescan_fn: Callable[[], Awaitable[bool]] | None = None
_rescan_full_fn: Callable[[], Awaitable[bool]] | None = None
_selection_refresh_fn: Callable[[], Awaitable[bool]] | None = None
_placement_refresh_fn: Callable[[], Awaitable[bool]] | None = None
# A frame drawn after the given monotonic instant, as RGB pixels.
PreviewCapture = Callable[[float], Awaitable[np.ndarray]]
_preview_capture_fn: PreviewCapture | None = None
# Holds back background perception while a reading has the screen to itself.
BackgroundPause = Callable[[], AbstractContextManager[None]]
_background_pause_fn: BackgroundPause = contextlib.nullcontext


@dataclass(frozen=True, slots=True)
class ActionResult:
    """Result of executing a single action."""

    success: bool
    detail: str


# ---------------------------------------------------------------------------
# Entity cache management
# ---------------------------------------------------------------------------


def set_rescan_fn(fn: Callable[[], Awaitable[bool]]) -> None:
    """Set the rescan callback for mid-turn screenshot+detection."""
    global _rescan_fn
    _rescan_fn = fn


def set_rescan_full_fn(fn: Callable[[], Awaitable[bool]]) -> None:
    """Set the full detection callback for thorough SAHI scan."""
    global _rescan_full_fn
    _rescan_full_fn = fn


def set_selection_refresh_fn(fn: Callable[[], Awaitable[bool]]) -> None:
    """Set the quick post-input HUD and command-panel refresh callback."""
    global _selection_refresh_fn
    _selection_refresh_fn = fn


def set_placement_refresh_fn(fn: Callable[[], Awaitable[bool]]) -> None:
    """Set the pre-placement refresh: detection and the HUD, without the selection read."""
    global _placement_refresh_fn
    _placement_refresh_fn = fn


def set_preview_capture_fn(fn: PreviewCapture) -> None:
    """Set the capture that reads the game's placement preview after a cursor move."""
    global _preview_capture_fn
    _preview_capture_fn = fn


def set_background_pause_fn(fn: BackgroundPause) -> None:
    """Set the pause on background perception that the help-panel reading holds."""
    global _background_pause_fn
    _background_pause_fn = fn


def clear_refresh_callbacks() -> None:
    """Release per-game capture callbacks after all loops have stopped."""
    global _rescan_fn, _rescan_full_fn, _selection_refresh_fn, _placement_refresh_fn
    global _preview_capture_fn, _background_pause_fn
    _rescan_fn = None
    _rescan_full_fn = None
    _selection_refresh_fn = None
    _placement_refresh_fn = None
    _preview_capture_fn = None
    _background_pause_fn = contextlib.nullcontext


async def _selection_refresh() -> bool:
    callback = _selection_refresh_fn or _rescan_fn
    return callback is not None and await callback()


async def _spatial_refresh() -> bool:
    """A fresh view with detection, for a click placed from detected positions.

    Without the selected-unit read when that refresh is wired: it adds nothing here
    and, being the slowest read, would age the positions.
    """
    callback = _placement_refresh_fn or _rescan_fn
    return callback is not None and await callback()


def get_rescan_fn() -> Callable[[], Awaitable[bool]] | None:
    """Return the registered fast-rescan callback, or None if unset."""
    return _rescan_fn


def set_detected_entities(entities: Sequence[object]) -> None:
    """Cache detected entities for target_id/target_class resolution.

    Accepts either DetectedEntity instances (with `.to_dict()`) or already-
    serialized dict shapes — normalizes both into the dict cache.
    """
    global _detected_entities, _earlier_entities
    normalized: list[dict] = []
    for e in entities:
        to_dict = getattr(e, "to_dict", None)
        if callable(to_dict):
            converted = to_dict()
            if isinstance(converted, dict):
                normalized.append(converted)
        elif isinstance(e, dict):
            normalized.append(e)
        else:
            log.warning("detected_entity_unrecognized_type", entity_type=type(e).__name__)
    if _newest_capture(normalized) != _newest_capture(_detected_entities):
        _earlier_entities = _detected_entities
    _detected_entities = normalized
    # Every detection frame (turn scans and mid-turn rescans alike) feeds the
    # build-prerequisite evidence — thresholded, so a one-frame phantom can't
    # poison the gates (run 7: a misdetected mill unlocked impossible farms
    # AND blocked the real mill).
    record_building_sightings(str(e.get("class", "")) for e in normalized)
    _watch_farms()
    log.debug("detected_entities_set", count=len(_detected_entities))


def _newest_capture(entities: Sequence[Mapping[str, object]]) -> int | None:
    """The latest capture behind a set of detections, so a republished view isn't new."""
    captures = [
        capture
        for entity in entities
        if isinstance(capture := entity.get("capture_id"), int) and capture >= 0
    ]
    return max(captures, default=None)


def set_ground_frame(screenshot: bytes) -> None:
    """The encoded frame the detected entities came from (see `_explored`)."""
    global _ground_frame
    _ground_frame = screenshot


def get_detected_entities() -> list[dict]:
    """Return the current detected entity list."""
    return _detected_entities


def clear_detected_entities() -> None:
    """Clear the cached detected entities."""
    global _detected_entities, _earlier_entities, _ground_frame
    _detected_entities = []
    _earlier_entities = []
    _ground_frame = b""


# ---------------------------------------------------------------------------
# Build gates: per-game state feeding build_rejection + placement settlement
# ---------------------------------------------------------------------------

# The game's population-cap maximum: houses past it add nothing.
_GAME_POP_CAP_LIMIT = 200
# After this deadline, an inconclusive placement is reported uncertain but
# retains its reservation and duplicate guard until evidence arrives.
_PLACEMENT_SETTLE_SECONDS = 30.0
# A completed house is visible in the population cap even if gathering masked
# its 25-wood purchase in the resource HUD.
_HOUSE_CLASS = "house"
_MINING_CAMP = "mining_camp"
_HOUSE_CAP_STEP = 5  # cap gained per completed house
# Houses need more grace than the wood path: a house takes ~25 s to CONSTRUCT
# before the cap moves, and OCR lag sits on top of that.
_HOUSE_SETTLE_SECONDS = 50.0
# A placement still undecided this long after its deadline never happened (its
# wood never left): drop it so the building can be tried again. Live, an
# undecided house blocked every later house.
_PLACEMENT_ABANDON_SECONDS = 40.0
# A placement's payment shows within a reading or two. After this many fresh
# readings without it, a wood drop belongs to some later purchase: live, a lumber
# camp's 100 wood "confirmed" a house that had sat unpaid for two minutes.
_PLACEMENT_READINGS = 20
# A paid placement shows its wood leave within 3 s (all 6 paid placements in a Mac
# game: 1.3-2.8 s). One whose wood never fell at all after this long, over several
# readings, was refused by the game. Live, two such placements blocked a house for
# 90 s while the population was capped.
_PLACEMENT_PAYMENT_SECONDS = 6.0
_PLACEMENT_PAYMENT_READINGS = 3
# Ground the game refused, by a red preview or a refused click, kept as offsets
# from the Town Center so the next placement tries other ground. A point this close
# to one is avoided until it is forgotten: trees get cut and buildings finish, and
# a red preview can be a unit the detector missed.
_REFUSED_PLACEMENT_RADIUS = 100
# Room for the red spots of four full rounds of hovers (`_PREVIEW_HOVER_LIMIT` each).
_REFUSED_PLACEMENTS_KEPT = 32
# Not measured: about how long a cut tree stand or a passing unit keeps ground red.
_REFUSED_PLACEMENT_SECONDS = 300.0
# A placement noted without the point it was clicked at.
_NO_POINT = (0, 0)
# A paid building not seen complete in this time is dropped from the purchases
# that block a rebuild. A house takes about 25 s with one builder. Live, a paid
# house never got built and held the population at 5/5 for the full 120 s the
# limit used to be, so a stalled house is replaced after 60 s.
_HOUSE_COMPLETION_SECONDS = 60.0
_BUILDING_COMPLETION_SECONDS = 240.0
# A slow building gets this many times its construction time, for a few looks at it.
_COMPLETION_TIMES = 2.0
# A building's foundation is detected as the finished class, so a sighting proves
# completion only once the building could have been built: its construction time
# with one builder (the catalog's `seconds`) after the click, plus the builder's
# walk to the site. In game 14 a mining camp seen 27 s after its click counted as
# built; it takes 35 s, and its builder had been taken for a farm at 10 s.
_BUILDER_WALK_SECONDS = 10.0
# How much longer than that nobody goes to look whether it stands, as a view may show it.
# The game runs faster than the clock here, so the time above is long enough in itself: on
# 2026-12-30 nobody had started any of the 10 unfinished buildings the first look found.
_LOOK_DELAY_SECONDS = 5.0
# How long after a look that told nothing the next one follows.
_NEXT_LOOK_SECONDS = 45.0
# A building with this share of its life is finished: its life grows while it is built.
_FINISHED_LIFE = 0.97
# The HUD names the next age the moment an age-up starts, and the progress bar
# that marks it takes a second or two to show. No age-up finishes this fast: the
# quickest in the game (Malay, to Feudal) takes 78 s.
_MIN_AGE_UP_SECONDS = 60.0
# Distinct detection frames before a building class is REPORTED as sighted
# (context line only — sightings never gate builds: run 9, F-36, a persistent
# phantom mill beat any count threshold and 14 outposts got built through the
# unlocked farm slot).
_SIGHTING_MIN_FRAMES = 3
# Build-menu key → detected building class, used to verify a placement actually
# landed (the class appears in the entity cache after a rescan). One map per
# menu, because the same key means different things: econ `w` is the Mill,
# military `w` is the Archery Range.
#
# The game has no third menu: a probe pressed `v` with a villager selected and
# nothing opened. Walls are deliberately not in the catalog.
ECON_MENU = "q"
MILITARY_MENU = "w"

_MENU_BUILDINGS: dict[str, dict[str, str]] = {
    menu: {key: spec.subject for (group, key), spec in BUILDINGS.items() if group == menu}
    for menu in (ECON_MENU, MILITARY_MENU)
}

_MENU_NAMES: dict[str, str] = {
    ECON_MENU: "Open economic build menu",
    MILITARY_MENU: "Open military build menu",
}


def building_class(menu: str, key: str) -> str | None:
    """The class one menu key places, or None if the menu has no such entry."""
    return _MENU_BUILDINGS.get(menu, {}).get(key)


# The Castle Age needs two buildings FROM the Feudal Age standing; houses, mills
# and camps are Dark Age and do not count. Run 2026_08_21_2 built none of these
# and the age-up stayed greyed out for 13 minutes.
FEUDAL_PREREQ_CLASSES: frozenset[str] = FEUDAL_BUILDINGS
CASTLE_PREREQ_COUNT = 2


# ---------------------------------------------------------------------------
# Technologies — the research counterpart of the build menus
# ---------------------------------------------------------------------------

# How long a pending research waits for the HUD to move before it is judged.
_RESEARCH_SETTLE_SECONDS = 30.0
# How long the next order to a villager waits for the worker counts to show the last one. In
# 5 games up to 2026-12-31, 95 of 100 orders that worked showed within 3 s. One in 6 never did,
# and with 12 s here each of those kept up to 5 idle villagers waiting.
_ASSIGNMENT_SETTLE_SECONDS = 3.0
_ASSIGNMENT_RETRY_DELAY = 20.0
# How long an attack that was ordered lasts, as far as the attack message goes.
_ATTACK_SECONDS = 180.0
_ASSIGNMENT_REFRESH_RETRY_DELAY = 5.0
_BUILD_REFRESH_RETRY_DELAY = 5.0
# How many villagers in one view are clicked before an order that needs one fails.
_VILLAGER_TRIES = 3
# How many idle villagers the key selects before one that can go anywhere is found.
_IDLE_KEY_TRIES = 3
# The building villagers gather each resource around, apart from the Town Center, and how
# many of them are looked at to find a worker.
_CAMP_OF: Mapping[ResourceKind, str] = MappingProxyType(
    {kind: min(places - {WORKER_HOME}) for kind, places in DROP_OFF_CLASSES_BY_KIND.items()}
)
_CAMPS_LOOKED_AT = 3
_ALL_SHUT_IN = ActionResult(False, "every idle villager is shut in between buildings")
# What the panel calls a villager on the way to a building or at work on it.
_BUILDER_ROLE = "builder"
_STALL_SECONDS = 30.0
# A larger rise of food between two readings is a misread, not income.
_MOST_FOOD_INCOME = 300
# A training order still unproven this long after its settle deadline is dropped,
# so it stops blocking the next one. Live, one order the HUD couldn't confirm kept
# the Town Center idle for the last two minutes of a game.
_TRAINING_ABANDON_SECONDS = 15.0
# A research still unjudged this long after its settle deadline (no readings of a
# cost resource) is dropped with its reservation, as an unproven training is.
_RESEARCH_ABANDON_SECONDS = 30.0
# At its deadline a research counts as bought once each cost resource fell, from
# one reading to the next, by this share of its price. In games 13 to 17 a bought
# research fell by 73-100% of its price within 30 s and a refused one by 0-20%.
_DEADLINE_FALL_SHARE = 0.5


@dataclass(frozen=True, slots=True)
class Tech:
    """One researchable item: where to go and which key buys it.

    `research_key` is the panel SLOT under the grid layout, because AoE2:DE
    assigns no default hotkey to an upgrade. A wrong slot is no longer silent —
    the settlement reports it once instead of letting it be retried blind.
    """

    goto_key: str
    research_key: str
    goto_modifiers: tuple[str, ...] = ()
    # Building the goto key selects; empty means the Town Center, which always
    # stands. With none standing the goto selects nothing and the research key
    # hits the previous selection — that lost all 5 gold_mining attempts.
    requires: str = ""


# Every key verified against the game's own hotkey screen, 2026-08-22. The goto
# keys are its Cycle Commands; the research keys its per-building groups.
_TECHS: dict[str, Tech] = {
    name: Tech(
        goto_key=spec.goto_key,
        research_key=spec.key,
        goto_modifiers=spec.goto_modifiers,
        requires=next(iter(spec.requires), ""),
    )
    for name, spec in RESEARCH.items()
}


@dataclass(frozen=True, slots=True)
class _PendingResearch:
    """A research awaiting confirmation from the HUD resource drop."""

    name: str
    tech: Tech
    before: Mapping[str, int]
    # The price the player's civilization pays.
    cost: Cost
    # Monotonic instant after which an undecided reading is judged anyway.
    settle_deadline: float = 0.0
    operation_id: int = 0
    noted_at_snapshot: int = 0
    spend_revision: int = 0


@dataclass(frozen=True, slots=True)
class _PendingTraining:
    unit: str
    cost: Cost
    before: Mapping[str, int]
    settle_deadline: float
    operation_id: int
    noted_at_snapshot: int = 0
    spend_revision: int = 0


@dataclass(frozen=True, slots=True)
class _QueuedTraining:
    unit: str
    operation_id: int


@dataclass(frozen=True, slots=True)
class _PendingAssignment:
    """A villager ordered to gather `resource`: an idle one, or one working `source`."""

    operation_id: int
    resource: ResourceKind
    target_id: str
    idle_count_before: int | None
    workers_before: int | None
    noted_at_snapshot: int
    command_revision: int
    settle_deadline: float
    source: ResourceKind | None = None
    source_workers_before: int | None = None

    @property
    def action(self) -> str:
        """The catalog action this order carries out."""
        return f"assign_{self.resource}" if self.source is None else f"reassign_to_{self.resource}"


OutcomeStatus: TypeAlias = Literal[
    "pending", "purchased", "confirmed", "failed", "uncertain", "cancelled"
]


@dataclass(frozen=True, slots=True)
class ActionOutcome:
    operation_id: int
    action: str
    status: OutcomeStatus
    detail: str


# Circuit breaker (T-530): consecutive missing settlements for one building
# class before its builds are suppressed, and how long the suppression lasts.
# Run 9: 32 identical farm attempts each burned resources.
_MISSING_STREAK_LIMIT = 3
_MISSING_SUPPRESS_SECONDS = 50.0
# Villager-order ledger (T-531). Orders lead the HUD population by the TC
# queue depth. Starting villagers are unknown until the villager HUD is read;
# the initial population can include a scout and is not a villager count.
_STARTING_VILLAGERS = 0
_VILLAGER_FOOD_COST = 50
# How `_select_builder` picked the villager that builds.
SelectionMode = Literal["click", "idle_press", "unknown"]

# What one HUD snapshot says about a pending placement. "undecided" is not a
# miss: the reading cannot answer yet, so the placement waits for its deadline.
Verdict = Literal["confirmed", "missing", "undecided"]


# A placement whose foundation wasn't visually confirmed, awaiting settlement
# against the HUD spend (2026-07-11 run 2, F-11: YOLO can't see foundations,
# so a fresh rescan reports almost every REAL placement as failed — that false
# negative caused a duplicate mill).
@dataclass(frozen=True, slots=True)
class _PendingPlacement:
    building_class: str
    # The resource the payment is judged on: wood for all but the stone castle.
    resource: Resource
    price: int
    amount_before: int  # `resource` per the HUD snapshot when the placement was made
    noted_at_snapshot: int  # snapshot_count the amount_before reading belongs to
    operation_id: int = 0
    preexisting_entity_ids: frozenset[str] = frozenset()
    spend_revision: int = 0
    cap_before: int = 0  # population cap at the same snapshot — the house signal
    # How the villager was selected and where the click landed, so a missing
    # settlement names its own cause.
    selected_by: SelectionMode = "unknown"
    point: tuple[int, int] = (0, 0)
    # Monotonic instant after which an undecided reading is judged anyway.
    settle_deadline: float = 0.0
    # Fresh readings of `resource` this placement has been judged against so far.
    readings: int = 0
    # Monotonic instant of the placement click, None when unknown.
    noted_at: float | None = None
    # The lowest and highest of those readings since the click, None before the first.
    lowest: int | None = None
    highest: int | None = None
    # The click's offset from the Town Center, when the Town Center was in view.
    home_offset: tuple[int, int] | None = None
    # The minimap point that shows the view it was placed in, if a click there gave the view.
    minimap_point: tuple[int, int] | None = None
    # What it costs besides `resource`: owed until it settles, but not judged on.
    other_costs: Cost = ()
    # The mine a drop-off was placed at, on the map.
    map_place: MapPlace | None = None

    @property
    def is_house(self) -> bool:
        return self.building_class == _HOUSE_CLASS

    def outcome(self, status: OutcomeStatus, detail: str) -> ActionOutcome:
        return ActionOutcome(self.operation_id, f"build_{self.building_class}", status, detail)


@dataclass(frozen=True, slots=True)
class _PurchasedBuilding:
    operation_id: int
    preexisting_entity_ids: frozenset[str]
    cap_before: int = 0
    purchased_at: float = 0.0  # Monotonic; 0 means unknown and never expires.


class RefusedGround(NamedTuple):
    """Ground the game refused a building on, from the Town Center, and when."""

    offset: tuple[int, int]
    at: float


# How long a failed action is held back, doubling with each failure in a row. Not
# measured: the first hold spans a few act turns, and the cap keeps an action whose
# evidence changed from being lost for long.
_FAILURE_BACKOFF_SECONDS = 5.0
_FAILURE_BACKOFF_LIMIT_SECONDS = 60.0
# After this many failures in a row an action rests: other ways to the same end go
# first, and it waits longer before each new try.
_FAILURES_BEFORE_REST = 3
# Readings in a row that cross a player out before it counts as out of the game.
_READINGS_TO_BE_OUT = 3
REST_LIMIT_SECONDS = 240.0
# A hold the handler set that ends this close to the backoff's counts as the same.
_HOLD_TOLERANCE_SECONDS = 1.0


@dataclass
class ActionLedger:
    """Per-game observations, commitments, and settled action outcomes.

    Confirmed buildings require purchase or visual-placement evidence. Detector
    sightings alone never unlock a prerequisite. Unknown HUD fields remain
    unknown, so a purchase without a known baseline is not attempted.
    """

    population: tuple[int, int] | None = None
    # Whether the agent looked which buildings stood when it joined the game.
    stock_taken: bool = False
    last_known_population: int | None = None
    villagers: int | None = None
    last_known_villagers: int | None = None
    worker_counts: dict[str, int] = field(default_factory=dict)
    resources: dict[str, int] | None = None
    # This iteration's idle-villager reading, and how the last build acted on
    # it — see _select_builder, which owns both.
    idle_present: bool | None = None
    idle_count: int | None = None
    # The players' groups on the minimap, from the newest frame that read it.
    minimap: MinimapReading | None = None
    # Whether the last look found idle soldiers; None before the first look.
    army: ArmyReading | None = None
    # The mines the minimap has shown, and how safe the base is.
    base_watch: BaseWatch = field(default_factory=BaseWatch)
    # What the agent believes stands. A building given up leaves `buildings_confirmed`.
    beliefs: Beliefs = field(default_factory=Beliefs)
    # How many of each building stand, for those ever counted past the first.
    building_counts: dict[str, int] = field(default_factory=dict)
    # How many of a building the strategist's goals ask for.
    building_targets: dict[str, int] = field(default_factory=dict)
    # Where each mining camp stands, as the place of its mine.
    camps: list[MapPlace] = field(default_factory=list)
    # The place on the map the build under way is for: the mine of a camp, or the side of
    # the base that a building that shoots guards.
    building_at: MapPlace | None = None
    # The enemies the score list crosses out, once enough readings in a row agree.
    players_out: frozenset[EnemyColor] = frozenset()
    _out_readings: Counter[EnemyColor] = field(default_factory=Counter)
    # The life of each building as last seen.
    upkeep: UpkeepBook = field(default_factory=UpkeepBook)
    # When soldiers were last sent to the enemies near the base, and when all of them.
    defended_at: float = -math.inf
    all_defended_at: float = -math.inf
    # Whether the army is at an enemy's town, or at home.
    travel: ArmyTravel = field(default_factory=ArmyTravel)
    # Whether a click on the selection panel failed to take a kind of unit out of it.
    panel_clicks_fail: bool = False
    # The same for the click that takes a single unit out of the selection.
    unit_clicks_fail: bool = False
    siege: SiegeWatch = field(default_factory=SiegeWatch)
    # When the villagers hid from an attack, and whether they were called back.
    shelter: Shelter = field(default_factory=Shelter)
    # The enemies attacks took nothing from.
    targets: TargetBook = field(default_factory=TargetBook)
    # What the last choice left in the bank for a purchase that matters more.
    saved_resources: dict[str, int] = field(default_factory=dict)
    # The resources too few villagers gathered at the last choice.
    short_resources: frozenset[ResourceKind] = frozenset()
    # The most minimap pixels each enemy colour covered in one reading this game.
    enemy_peaks: dict[EnemyColor, int] = field(default_factory=dict)
    last_attack: AttackOrder | None = None
    pending_assignment: _PendingAssignment | None = None
    food_progress_at: float | None = None
    selected_by: SelectionMode = "unknown"
    selected_unit: str | None = None
    # The resource the selected villager's role names, from the same reading.
    selected_job: ResourceKind | None = None
    # What the panel calls the selection, a villager by its role, and its life.
    selected_name: str | None = None
    selected_life: float | None = None
    selected_at_revision: int = -1
    buildings_confirmed: set[str] = field(default_factory=set)
    # A wood drop proves placement was purchased, not that construction is
    # complete. These classes still block duplicates until a new matching
    # building entity is observed after the purchase.
    building_purchases: dict[str, _PurchasedBuilding] = field(default_factory=dict)
    # Frames each gate-relevant building class has been detected in —
    # informational only (the context line reports classes past
    # _SIGHTING_MIN_FRAMES as unverified sightings).
    building_sightings: dict[str, int] = field(default_factory=dict)
    pending_placements: list[_PendingPlacement] = field(default_factory=list)
    # Paid placements whose buildings can't be finished yet: their builders stay on.
    foundations: list[_PendingPlacement] = field(default_factory=list)
    # Paid buildings that can be checked once they should stand.
    worksites: Worksites = field(default_factory=Worksites)
    # The idle villagers that can't get away from where they stand.
    shut_in: ShutInWatch = field(default_factory=ShutInWatch)
    # The minimap point the view was moved to, until the camera moves again.
    view_point: tuple[int, int] | None = None
    # The buildings that keep apart from their kind, and where they stand from the Town Center.
    apart_places: list[tuple[str, tuple[int, int]]] = field(default_factory=list)
    # The farms around the Town Center, and which of them nobody works on.
    farm_watch: FarmWatch = field(default_factory=FarmWatch)
    # Ground the game refused a building on, by a refused click or a red preview:
    # offsets from the Town Center and when, newest last.
    refused_ground: list[RefusedGround] = field(default_factory=list)
    # Share of a building's construction time before a sighting of it counts as
    # finished; a scripted world builds at once.
    construction_time_scale: float = 1.0
    min_age_up_seconds: float = _MIN_AGE_UP_SECONDS
    # Circuit breaker (T-530): consecutive missing settlements per class, and
    # the monotonic instant until which a repeatedly-missing class stays blocked.
    missing_streaks: dict[str, int] = field(default_factory=dict)
    suppressed_until: dict[str, float] = field(default_factory=dict)
    # The research counterparts: awaiting settlement, proven paid for, and the
    # instant until which a proven miss stays blocked.
    pending_research: list[_PendingResearch] = field(default_factory=list)
    # A paid age-up is underway, not a completed age. Keep its action ID until
    # the age reading changes, without continuing to reserve already-spent food.
    age_up_paid: dict[str, int] = field(default_factory=dict)
    # When each age-up research was last pressed, to tell its label from its arrival.
    age_up_pressed_at: dict[str, float] = field(default_factory=dict)
    # Non-age technology has no completion telemetry. Payment suppresses a
    # duplicate press, but never fabricates a completed-research observation.
    # Monotonic payment instant by technology.
    research_purchases: dict[str, float] = field(default_factory=dict)
    pending_training: list[_PendingTraining] = field(default_factory=list)
    queued_training: list[_QueuedTraining] = field(default_factory=list)
    researched: set[str] = field(default_factory=set)
    # What the player's civilization lacks or pays differently, from the game profile.
    civilization: Civilization = BASE_GAME
    research_blocked_until: dict[str, float] = field(default_factory=dict)
    snapshot_count: int = 0
    # Villagers ordered so far — a strategy signal, not the capacity guard.
    villagers_ordered: int = _STARTING_VILLAGERS
    # Soldiers whose purchase settled this game, by unit; losses are not seen.
    units_bought: Counter[str] = field(default_factory=Counter)
    # How many of those had been bought when the idle ones last got an order.
    soldiers_ordered: int = 0
    villager_watch: VillagerWatch = field(default_factory=VillagerWatch)
    # Validated age from GameState (strategist OCR), synced once per turn —
    # selects the villager order target and the rejection message (T-538).
    current_age: str = "Dark Age"
    age_known: bool = False
    input_revision: int = 0
    camera_revision: int = 0
    camera_command_revision: int = 0
    selection_revision: int = 0
    economic_revision: int = 0
    # The last input that may have spent resources; a HUD read after it is a baseline.
    spending_input_revision: int = 0
    hud_revision: int = -1
    failure_streak: int = 0
    failure_count: int = 0
    recent_failures: list[str] = field(default_factory=list)
    retry_after: dict[str, float] = field(default_factory=dict)
    # Failures in a row of each action since it last succeeded.
    failures_in_a_row: Counter[str] = field(default_factory=Counter)
    # Until when each action that keeps failing rests.
    rests_until: dict[str, float] = field(default_factory=dict)
    outcomes: list[ActionOutcome] = field(default_factory=list)
    next_operation_id: int = 1
    known_resources: frozenset[str] = frozenset()
    population_known: bool = False
    spatial_valid: bool = True
    claimed_spend: dict[tuple[str, int, int], int] = field(default_factory=dict)
    resource_trace: ResourceTrace = field(default_factory=ResourceTrace)
    uncertain_operations: set[int] = field(default_factory=set)
    outcome_screenshots: dict[int, str] = field(default_factory=dict)
    attempted_economic_ids: set[int] = field(default_factory=set)
    confirmed_economic_ids: set[int] = field(default_factory=set)
    food_gathered: int = 0
    tc_progress_at: float | None = None

    def new_operation_id(self) -> int:
        operation_id = self.next_operation_id
        self.next_operation_id += 1
        return operation_id

    def has_pending_since(self, first_operation_id: int) -> bool:
        """Whether this action left a new operation awaiting observation."""
        return (
            self.pending_assignment is not None
            and self.pending_assignment.operation_id >= first_operation_id
        ) or any(
            item.operation_id >= first_operation_id
            for items in (self.pending_placements, self.pending_research, self.pending_training)
            for item in items
        )

    def reservations(self) -> Counter[str]:
        """Commitments not yet reconciled against a fresh HUD reading."""
        reserved: Counter[str] = Counter()
        for placement in self.pending_placements:
            reserved[placement.resource] += placement.price
            for resource, amount in placement.other_costs:
                reserved[resource] += amount
        for purchase in (*self.pending_research, *self.pending_training):
            for resource, amount in purchase.cost:
                reserved[resource] += amount
        return reserved

    def record_outcome(self, outcome: ActionOutcome) -> None:
        self.outcomes.append(outcome)
        del self.outcomes[:-20]
        if outcome.status in {"pending", "failed", "uncertain", "cancelled"}:
            self.attempted_economic_ids.add(outcome.operation_id)
        if outcome.status == "confirmed":
            self.confirmed_economic_ids.add(outcome.operation_id)
            self.uncertain_operations.discard(outcome.operation_id)
        elif outcome.status == "uncertain":
            self.uncertain_operations.add(outcome.operation_id)
            self.recent_failures.append(f"{outcome.action}: {outcome.detail}")
            del self.recent_failures[:-5]
        elif outcome.status in {"failed", "cancelled"}:
            self.uncertain_operations.discard(outcome.operation_id)
        if outcome.status == "failed":
            self.record_failure(f"{outcome.action}: {outcome.detail}")
        elif outcome.status in {"purchased", "confirmed"}:
            self.record_success()
        log.info(
            "action_outcome",
            action_id=outcome.operation_id,
            action=outcome.action,
            status=outcome.status,
            detail=outcome.detail,
            reservations=self.reservations(),
        )

    def finalize_unverified(self) -> None:
        """Retain unresolved commitments and mark the recorded score invalid."""
        unresolved: list[tuple[int, str]] = [
            (pending.operation_id, f"build_{pending.building_class}")
            for pending in self.pending_placements
        ]
        unresolved.extend(
            (pending.operation_id, _research_action_id(pending.name))
            for pending in self.pending_research
        )
        unresolved.extend(
            (
                pending.operation_id,
                _training_action_id(pending.unit),
            )
            for pending in self.pending_training
        )
        unresolved.extend(
            (
                queued.operation_id,
                _training_action_id(queued.unit),
            )
            for queued in self.queued_training
        )
        unresolved.extend(
            (purchase.operation_id, f"build_{name}")
            for name, purchase in self.building_purchases.items()
        )
        unresolved.extend(
            (operation_id, _research_action_id(name))
            for name, operation_id in self.age_up_paid.items()
        )
        if self.pending_assignment is not None:
            unresolved.append(
                (self.pending_assignment.operation_id, self.pending_assignment.action)
            )
        for operation_id, action in unresolved:
            if operation_id not in self.uncertain_operations:
                self.record_outcome(
                    ActionOutcome(
                        operation_id,
                        action,
                        "uncertain",
                        "run ended before the intended effect could be verified",
                    )
                )

    def record_failure(self, reason: str) -> None:
        self.failure_streak += 1
        self.failure_count += 1
        self.recent_failures.append(reason)
        del self.recent_failures[:-5]

    def record_success(self) -> None:
        self.failure_streak = 0

    def held_actions(self, now: float) -> frozenset[str]:
        """The actions held back at `now`, whatever set the hold."""
        return frozenset(
            [f"build_{name}" for name, until in self.suppressed_until.items() if until > now]
            + [
                _research_action_id(name)
                for name, until in self.research_blocked_until.items()
                if until > now
            ]
            + [action for action, until in self.retry_after.items() if until > now]
        )

    def hold_after_failure(self, action: str, longest: float = REST_LIMIT_SECONDS) -> None:
        """Hold an action whose attempt failed back for longer each time it fails again.

        One attempt counts once, however many units its order queued. A handler that
        knows when its evidence can change defers the action itself; this keeps a
        longer hold of its own. Without it, an action whose target the executor
        refused was chosen again every few seconds: 208 times in game 13.
        No hold set here is longer than `longest`.

        The rest ends without a success too, or nobody would find out that the action
        works again: on 2026-12-29 the camp for a new mine rested for 31 minutes, and
        every idle villager went to wood.
        """
        self.failures_in_a_row[action] += 1
        failures = self.failures_in_a_row[action]
        if failures >= _FAILURES_BEFORE_REST:
            self.rests_until[action] = _now() + _hold_seconds(failures)
        seconds = min(_hold_seconds(failures), longest)
        held_for = self.retry_after.get(action, 0.0) - _now()
        if held_for < seconds - _HOLD_TOLERANCE_SECONDS:
            self.defer_action(action, seconds, "failed again")

    def observe_minimap(self, groups: tuple[PlayerGroup, ...], captured_at: float) -> None:
        """Keep the players' groups from the newest minimap reading."""
        if self.minimap is not None and captured_at < self.minimap.captured_at:
            return
        playing = without_players(groups, self.players_out)
        self.minimap = MinimapReading(playing, captured_at)
        self.enemy_peaks = raised_peaks(self.enemy_peaks, playing)

    def observe_players_out(self, crossed_out: frozenset[EnemyColor]) -> None:
        """Take in the rows one frame's score list crosses out.

        A player that is out stays out. What is left of it on the minimap is neither a
        target nor a danger, so its squares are dropped from then on.
        """
        self._out_readings = Counter(
            {color: self._out_readings[color] + 1 for color in crossed_out}
        )
        agreed: set[EnemyColor] = {
            color for color, count in self._out_readings.items() if count >= _READINGS_TO_BE_OUT
        }
        if agreed <= self.players_out:
            return
        self.players_out |= agreed
        for color in agreed:
            self.enemy_peaks.pop(color, None)
        log.info("players_out", players=sorted(self.players_out))

    def note_selected_life(self, life: float | None, at: float) -> None:
        """Take in the life of the selection, which tells whether a building needs repair."""
        self.selected_life = life
        building = self.selected_unit
        if life is not None and building is not None and building in self._standing_with_key():
            self.upkeep.note_life(building, life, at)

    def _standing_with_key(self) -> frozenset[str]:
        """The buildings that stand and that a key selects."""
        standing = (self.buildings_confirmed | {WORKER_HOME}) - self.beliefs.named("lost")
        return frozenset(name for name in standing if goto_keys(name) is not None)

    def next_repair(self, now: float) -> RepairJob | None:
        """The building to repair next, or to look at for damage."""
        counts = {name: self.building_counts.get(name, 1) for name in self._standing_with_key()}
        return self.upkeep.next_job(counts, now)

    def observe_surroundings(self, surroundings: Surroundings, captured_at: float) -> None:
        """Pass on what lies around the base; without the own base in the last
        minimap reading, nothing is near or far."""
        base = own_base(self.minimap.groups) if self.minimap is not None else None
        if base is not None:
            self.base_watch.observe(base, surroundings.without(self.players_out), captured_at)
        if self.base_watch.posture.posture == "attack":
            self.upkeep.note_danger(captured_at)

    def note_attack_message(self, at: float) -> None:
        """Take in the game's "You are being attacked" message.

        The game also shows it when the army or a scout is hit far away, so it says nothing
        about the base while one of them is on its way.
        """
        attacked_at = -math.inf if self.last_attack is None else self.last_attack.at
        left_at = max(attacked_at, self.base_watch.scouts.last_sent_at)
        if at - left_at >= _ATTACK_SECONDS:
            self.base_watch.posture.note_harm(at)

    def watch_villagers(self, villagers: int, at: float) -> None:
        """Take in the number of villagers: when they die, the base is under attack."""
        if self.villager_watch.observe(villagers, at):
            log.info("villagers_dying", villagers=villagers)
            self.base_watch.posture.note_harm(at)

    def weigh_selection(self, building: str) -> None:
        """Weigh what a building's "go to" key selected against the belief it stands.

        An unread selection says nothing either way.
        """
        if self.selected_unit is None or self.selected_at_revision != self.input_revision:
            return
        stands = self.selected_unit == building
        weigh = self.beliefs.support if stands else self.beliefs.contradict
        change = weigh(building, _now(), f"its key selected {self.selected_unit}")
        _log_belief(building, change)
        if change is not None and change.state == "lost":
            self._give_up(building)

    def _give_up(self, building: str) -> None:
        """Forget a lost building: nothing can be bought there, and it can be rebuilt.

        Its "go to" key reaches any of its kind, so the last one is gone too.
        """
        self.buildings_confirmed.discard(building)
        self.building_counts.pop(building, None)
        self.base_watch.frontline.forget_guards(building)
        if building == _MINING_CAMP:
            self.camps.clear()

    def see_again(self, building: str) -> None:
        """Take a building given up as lost back once it was in view often enough."""
        back = self.beliefs.sight(building, _now())
        if back is None:
            return
        _log_belief(building, back)
        self.buildings_confirmed.add(building)

    def count_building(self, building: str) -> None:
        """Count one more finished `building`."""
        assumed = building in self.buildings_confirmed or building == WORKER_HOME
        lost = building in self.beliefs.named("lost")
        standing = 0 if lost else self.building_counts.get(building, int(assumed))
        self.building_counts[building] = standing + 1
        for beside in builds_beside(building):
            self._retry(f"build_{beside}")

    def _retry(self, action: str) -> None:
        """Give an action that failed for want of ground another try: there is new ground.

        On 2026-12-28 farms rested after 3 failures when a new mill stood. Nobody tried
        one there, so 2 more mills went up for the same farms.
        """
        self.forget_failures(action)
        self.retry_after.pop(action, None)

    def correct_count(self, building: str, standing: int) -> None:
        """Take over how many of `building` stand, as the game itself showed it."""
        counted = self.building_counts.get(building, 1)
        if counted != standing:
            log.info("building_count_corrected", building=building, was=counted, now=standing)
        self.building_counts[building] = standing

    def forget_failures(self, action: str) -> None:
        """Start the count of failures in a row again after an attempt that worked."""
        self.failures_in_a_row.pop(action, None)
        self.rests_until.pop(action, None)

    def defer_action(self, action: str, seconds: float, reason: str) -> None:
        """Avoid repeating an action before its missing evidence can change."""
        self.retry_after[action] = _now() + seconds
        log.info("action_retry_deferred", action=action, seconds=seconds, reason=reason)

    def note_input(self) -> None:
        """Note an input that may spend resources, such as a hotkey or a click."""
        self.input_revision += 1
        self.spending_input_revision = self.input_revision

    def note_camera_input(self) -> None:
        self.note_input()
        self._advance_camera()

    def note_view_key(self) -> None:
        """Note a key that only selects and moves the camera, so it spends nothing.

        Live, treating `h` as a possible spend refused 31 of 56 villager orders:
        the HUD lagged 1.7 s and no reading after the press came in time.
        """
        self.input_revision += 1
        self._advance_camera()

    def _advance_camera(self) -> None:
        self.camera_revision += 1
        self.camera_command_revision += 1
        self.view_point = None

    def resources_current(self) -> bool:
        """Whether the HUD was read after the last input that may have spent resources."""
        return self.hud_revision >= self.spending_input_revision

    def note_selection_input(self) -> None:
        self.note_input()
        self.selection_revision += 1

    def note_economic_input(self) -> None:
        self.note_input()
        self.economic_revision += 1

    def record_interrupted_purchase(
        self,
        operation_id: int,
        action: str,
        before_revision: int,
        detail: str,
        *,
        before_spend_status: Literal["cancelled", "failed"] = "cancelled",
    ) -> None:
        """Release an unspent commitment; retain a possibly spent one."""
        pending = any(
            item.operation_id == operation_id
            for items in (self.pending_placements, self.pending_research, self.pending_training)
            for item in items
        )
        if not pending:
            return  # a concurrent observation already settled it
        if self.input_revision == before_revision:
            self.pending_placements = [
                item for item in self.pending_placements if item.operation_id != operation_id
            ]
            self.pending_research = [
                item for item in self.pending_research if item.operation_id != operation_id
            ]
            self.pending_training = [
                item for item in self.pending_training if item.operation_id != operation_id
            ]
            status: Literal["cancelled", "failed", "uncertain"] = before_spend_status
        else:
            status = "uncertain"
        self.record_outcome(ActionOutcome(operation_id, action, status, detail))


_build_gates = ActionLedger()
_active_ledger: ContextVar[ActionLedger | None] = ContextVar("active_action_ledger", default=None)


def _hold_seconds(failures: int) -> float:
    """How long an action waits after `failures` in a row."""
    seconds = min(_FAILURE_BACKOFF_SECONDS * 2.0 ** (failures - 1), _FAILURE_BACKOFF_LIMIT_SECONDS)
    rests = failures - _FAILURES_BEFORE_REST
    if rests < 0:
        return seconds
    return min(_FAILURE_BACKOFF_LIMIT_SECONDS * 2.0**rests, REST_LIMIT_SECONDS)


def _log_belief(name: str, change: Belief | None) -> None:
    if change is not None:
        log.info("belief_changed", name=name, state=change.state, evidence=change.evidence)


def current_ledger() -> ActionLedger:
    """Return the ledger bound to this game and inherited by its async tasks."""
    return _active_ledger.get() or _build_gates


def bind_ledger(ledger: ActionLedger) -> Token[ActionLedger | None]:
    return _active_ledger.set(ledger)


def unbind_ledger(token: Token[ActionLedger | None]) -> None:
    _active_ledger.reset(token)


def _research_time_elapsed(ledger: ActionLedger, now: float) -> frozenset[str]:
    """Paid research whose research time has passed since its payment.

    The next upgrade of a line appears in the panel only once the one before it
    is finished. A building busy with a queue finishes later; a press before the
    slot appears settles as a missing purchase and is retried after suppression.
    """
    return frozenset(
        name
        for name, paid_at in ledger.research_purchases.items()
        if now - paid_at >= RESEARCH[name].seconds
    )


def _pending_action_ids(ledger: ActionLedger) -> frozenset[str]:
    """The actions paid for or ordered whose result hasn't been seen yet."""
    buildings = (*(p.building_class for p in ledger.pending_placements), *ledger.building_purchases)
    researches = (
        *(p.name for p in ledger.pending_research),
        *ledger.age_up_paid,
        *ledger.research_purchases,
    )
    return frozenset(
        (
            *(f"build_{name}" for name in buildings),
            *(_research_action_id(name) for name in researches),
            *(_training_action_id(p.unit) for p in ledger.pending_training),
        )
    )


def _training_action_id(unit: str) -> str:
    return "queue_villager" if unit == "villager" else f"train_{unit}"


def _villagers_on_order(ledger: ActionLedger) -> int:
    orders = (*ledger.pending_training, *ledger.queued_training)
    return sum(order.unit == "villager" for order in orders)


def _stalled(progress_at: float | None, now: float) -> bool:
    return progress_at is not None and now - progress_at >= _STALL_SECONDS


def _resting_actions(ledger: ActionLedger, now: float) -> frozenset[str]:
    """The actions that failed so often in a row that another way comes first for a while."""
    return frozenset(action for action, until in ledger.rests_until.items() if until > now)


def ledger_policy_state(
    ledger: ActionLedger | None = None, *, captured_at: float | None = None
) -> PolicyState:
    """The latest observed facts plus unsettled commitments for input preflight."""
    ledger = ledger or current_ledger()
    population, cap = ledger.population or (0, 0)
    now = _now()
    idle_present, idle_count = _villagers_waiting(ledger, now)
    return PolicyState(
        age=ledger.current_age,
        age_known=ledger.age_known,
        food=(ledger.resources or {}).get("food", 0),
        wood=(ledger.resources or {}).get("wood", 0),
        gold=(ledger.resources or {}).get("gold", 0),
        stone=(ledger.resources or {}).get("stone", 0),
        population=population,
        population_cap=cap,
        population_known=ledger.population_known,
        villagers=ledger.villagers,
        most_villagers=ledger.villager_watch.most,
        villagers_ordered=ledger.villagers_ordered,
        units_bought=ledger.units_bought,
        villager_jobs=ledger.worker_counts,
        buildings_seen=frozenset(ledger.buildings_confirmed),
        pending_buildings=frozenset(p.building_class for p in ledger.pending_placements)
        | frozenset(ledger.building_purchases),
        building_purchases=frozenset(ledger.building_purchases),
        pending_research=frozenset(p.name for p in ledger.pending_research)
        | frozenset(ledger.age_up_paid),
        age_up_paid=frozenset(ledger.age_up_paid),
        research_purchases=frozenset(ledger.research_purchases),
        researched=frozenset(ledger.researched),
        research_time_elapsed=_research_time_elapsed(ledger, now),
        civilization=ledger.civilization,
        pending_actions=_pending_action_ids(ledger),
        suppressed_actions=ledger.held_actions(now),
        reserved_resources=ledger.reservations(),
        pending_population=len(ledger.pending_training) + len(ledger.queued_training),
        pending_villagers=_villagers_on_order(ledger),
        assignment_pending=ledger.pending_assignment is not None,
        food_stalled="food" in ledger.known_resources and _stalled(ledger.food_progress_at, now),
        tc_stalled=ledger.villagers is not None and _stalled(ledger.tc_progress_at, now),
        resting_actions=_resting_actions(ledger, now),
        saved_resources=ledger.saved_resources,
        building_counts=ledger.building_counts,
        building_targets=ledger.building_targets,
        lost_buildings=ledger.beliefs.named("lost"),
        mines=ledger.base_watch.mines(ledger.camps),
        posture=ledger.base_watch.posture.posture,
        intruder=ledger.base_watch.posture.intruder,
        intruders_area=ledger.base_watch.posture.near_area,
        seconds_since_large_raid=now - ledger.base_watch.posture.large_raid_at,
        raiders=ledger.base_watch.posture.raiders,
        enemy_buildings=ledger.base_watch.posture.buildings,
        guard_post=ledger.base_watch.guard_post(),
        seconds_since_defence=now - ledger.defended_at,
        seconds_since_full_defence=now - ledger.all_defended_at,
        villagers_dying=ledger.villager_watch.dying(now),
        villagers_inside=ledger.shelter.villagers_inside,
        seconds_since_bell=now - ledger.shelter.rang_at,
        repair=ledger.next_repair(now),
        siege_to_aim=ledger.siege.order_due(ledger.units_bought, ledger.last_attack, now),
        siege_aimed=ledger.siege.worked,
        unfinished=ledger.worksites.due_building(now),
        free_farms=ledger.farm_watch.free_count(now),
        dark_places=ledger.base_watch.dark_places(),
        search_places=ledger.base_watch.search_places(),
        new_soldiers=ledger.units_bought.total() - ledger.soldiers_ordered,
        soldiers_since_departure=ledger.travel.bought_since_departure(
            ledger.units_bought.total(), now
        ),
        soldiers_left_behind=ledger.travel.left_behind,
        players_out=ledger.players_out,
        fruitless_targets=ledger.targets.fruitless(
            {enemy.color: enemy.area for enemy in _sightings(ledger)}, now
        ),
        known_resources=ledger.known_resources,
        idle_present=idle_present,
        idle_count=idle_count,
        minimap_groups=ledger.minimap.groups if ledger.minimap is not None else (),
        enemy_peaks=ledger.enemy_peaks,
        last_attack=ledger.last_attack,
        army=ledger.army,
        visible_classes=frozenset(str(entity.get("class", "")) for entity in _detected_entities),
        spatial_valid=ledger.spatial_valid,
        captured_at=now if captured_at is None else captured_at,
    )


def _villagers_waiting(ledger: ActionLedger, now: float) -> tuple[bool | None, int | None]:
    """Whether villagers wait for work, and how many: one that is shut in can't take any."""
    shut_in = ledger.shut_in.count(now)
    if ledger.idle_count is None or not shut_in:
        return ledger.idle_present, ledger.idle_count
    free = max(ledger.idle_count - shut_in, 0)
    return free > 0, free


def observe_hud(
    population: int,
    population_cap: int,
    resources: Mapping[str, int],
    *,
    idle_present: bool | None = None,
    idle_count: int | None = None,
    known_resources: frozenset[str] | None = None,
    population_known: bool = True,
    input_revision: int | None = None,
    villagers: int | None = None,
    worker_counts: Mapping[str, int] | None = None,
) -> None:
    """Feed this turn's HUD reading into the build gates.

    Settle pending operations against the previous HUD baseline before replacing
    that baseline. Unknown fields remain unknown; a small net drop is not proof
    that a purchase failed or succeeded.
    """
    ledger = current_ledger()
    ledger.snapshot_count += 1
    fresh_resources = _known_only(resources, known_resources)
    ledger.resource_trace = ledger.resource_trace.with_reading(
        ResourceReading(ledger.snapshot_count, _now(), MappingProxyType(dict(fresh_resources)))
    )
    _start_progress_clocks(ledger, fresh_resources, villagers)

    # Settlement runs BEFORE the snapshot is replaced, which is the ordering the deltas
    # need, so both readings are passed in.
    food_before = (ledger.resources or {}).get("food")
    food_claimed_before = _claimed_food(ledger)
    _settle_purchases(
        ledger,
        fresh_resources,
        population_now=population if population_known else None,
        cap_now=population_cap if population_known else None,
        villagers_now=villagers,
        input_revision=input_revision,
    )
    _settle_pending_assignment(
        idle_present,
        idle_count,
        worker_counts,
        input_revision=input_revision,
    )
    _note_food_income(
        ledger,
        food_before,
        fresh_resources.get("food"),
        _claimed_food(ledger) - food_claimed_before,
    )
    _forget_settled_claims(ledger)

    ledger.population = (population, population_cap)
    ledger.population_known = population_known
    if population_known:
        ledger.last_known_population = population
    ledger.resources = dict(resources)
    ledger.known_resources = frozenset(resources) if known_resources is None else known_resources
    ledger.idle_present = idle_present
    ledger.idle_count = idle_count
    if idle_present is False:
        ledger.shut_in.note_nobody_idle()
    _note_villagers(ledger, villagers)
    ledger.worker_counts = dict(worker_counts or {})
    ledger.hud_revision = ledger.input_revision if input_revision is None else input_revision


def _known_only(resources: Mapping[str, int], known: frozenset[str] | None) -> Mapping[str, int]:
    """The resources this reading showed; the others still hold an earlier amount."""
    if known is None:
        return resources
    return {name: value for name, value in resources.items() if name in known}


def _start_progress_clocks(
    ledger: ActionLedger, resources: Mapping[str, int], villagers: int | None
) -> None:
    """Count a stall from the first reading of what can stall."""
    if "food" in resources and "food" not in (ledger.resources or {}):
        ledger.food_progress_at = _now()
    if villagers is not None and ledger.last_known_villagers is None:
        ledger.tc_progress_at = _now()


def _claimed_food(ledger: ActionLedger) -> int:
    """The food that settled purchases took from the readings still in use."""
    return sum(amount for (kind, _, _), amount in ledger.claimed_spend.items() if kind == "food")


def _settle_purchases(
    ledger: ActionLedger,
    resources: Mapping[str, int],
    *,
    population_now: int | None,
    cap_now: int | None,
    villagers_now: int | None,
    input_revision: int | None,
) -> None:
    """Judge everything bought against this reading: each drop pays one purchase only."""
    _settle_pending_placements(
        resources, cap_now, ledger.claimed_spend, input_revision=input_revision
    )
    if _shows_paid_house(ledger, cap_now):
        record_confirmed_buildings([_HOUSE_CLASS])
    _expire_unfinished_purchases()
    _forget_finished_foundations()
    _settle_pending_research(resources, ledger.claimed_spend, input_revision=input_revision)
    _settle_pending_training(
        resources,
        ledger.claimed_spend,
        input_revision=input_revision,
        villagers_now=villagers_now,
        population_now=population_now,
    )
    _reconcile_queued_training(population_now, villagers_now)


def _shows_paid_house(ledger: ActionLedger, cap_now: int | None) -> bool:
    """Whether the population cap rose by the house that was paid for."""
    house = ledger.building_purchases.get(_HOUSE_CLASS)
    return (
        house is not None and cap_now is not None and cap_now >= house.cap_before + _HOUSE_CAP_STEP
    )


def _note_food_income(
    ledger: ActionLedger, food_before: int | None, food_now: int | None, claimed: int
) -> None:
    """Take in how food changed. `claimed` is what purchases took of it in between."""
    if food_now is None or food_before is None:
        return
    if _food_spend_unsettled(ledger):
        # A spend can hide income but never fake it: food that rose was gathered.
        # Live, an unsettled villager order froze this clock until the run stopped.
        if food_now > food_before:
            ledger.food_progress_at = _now()
        return
    income = food_now - food_before + claimed
    if 0 < income <= _MOST_FOOD_INCOME:
        ledger.food_gathered += income
        ledger.food_progress_at = _now()


def _food_spend_unsettled(ledger: ActionLedger) -> bool:
    purchases = (*ledger.pending_training, *ledger.pending_research)
    return any(kind == "food" for purchase in purchases for kind, _ in purchase.cost)


def _forget_settled_claims(ledger: ActionLedger) -> None:
    """Keep the claims on readings that a pending purchase is still judged against."""
    pending = (*ledger.pending_placements, *ledger.pending_research, *ledger.pending_training)
    oldest = min((p.noted_at_snapshot for p in pending), default=ledger.snapshot_count + 1)
    ledger.claimed_spend = {
        key: amount for key, amount in ledger.claimed_spend.items() if key[2] >= oldest
    }


def _note_villagers(ledger: ActionLedger, villagers: int | None) -> None:
    ledger.villagers = villagers
    if villagers is None:
        return
    if ledger.last_known_villagers is not None and villagers > ledger.last_known_villagers:
        ledger.tc_progress_at = _now()
    ledger.last_known_villagers = villagers
    ledger.watch_villagers(villagers, _now())
    ledger.villagers_ordered = villagers + _villagers_on_order(ledger)


def hud_reading_superseded(input_revision: int | None) -> bool:
    """Whether a reading predates the input revision of the HUD baseline already applied.

    OCR can finish a capture taken before an input after the refresh that followed
    the input. Applying it moved the baseline back past a go-to press and refused
    49 training and 2 research orders in one game ("no resource baseline").
    """
    return input_revision is not None and input_revision < current_ledger().hud_revision


def _settle_pending_assignment(
    idle_present: bool | None,
    idle_count: int | None,
    worker_counts: Mapping[str, int] | None = None,
    *,
    input_revision: int | None,
) -> None:
    """Confirm the last gathering order once the villager left its place and counts as a worker
    of its new resource, or let the next order go ahead when that doesn't show in time."""
    ledger = current_ledger()
    pending = ledger.pending_assignment
    if pending is None or ledger.snapshot_count <= pending.noted_at_snapshot:
        return
    observed_revision = ledger.input_revision if input_revision is None else input_revision
    if observed_revision < pending.command_revision:
        return
    counts = worker_counts or {}
    joined = _joined_the_workers(pending, counts)
    left = _left_its_place(pending, idle_present, idle_count, counts)
    if joined and left:
        ledger.pending_assignment = None
        ledger.record_outcome(
            ActionOutcome(
                pending.operation_id,
                pending.action,
                "confirmed",
                "worker count increased and the villager left its place",
            )
        )
        return
    if _now() < pending.settle_deadline:
        return
    # An inconclusive assignment must not monopolize the single dispatch slot.
    # Keep its outcome uncertain for scoring. With half of the evidence there, another villager
    # changed its work meanwhile, and nothing is wrong with the resource.
    ledger.pending_assignment = None
    if not (joined or left):
        ledger.defer_action(pending.action, _ASSIGNMENT_RETRY_DELAY, "assignment not confirmed")
    if pending.operation_id in ledger.uncertain_operations:
        return
    ledger.record_outcome(
        ActionOutcome(
            pending.operation_id,
            pending.action,
            "uncertain",
            f"worker assignment to {pending.target_id} not confirmed",
        )
    )


def _joined_the_workers(pending: _PendingAssignment, worker_counts: Mapping[str, int]) -> bool:
    """Whether the ordered resource has more workers than before the order."""
    workers_now = worker_counts.get(pending.resource)
    before = pending.workers_before
    return workers_now is not None and before is not None and workers_now > before


def _left_its_place(
    pending: _PendingAssignment,
    idle_present: bool | None,
    idle_count: int | None,
    worker_counts: Mapping[str, int],
) -> bool:
    """Whether the ordered villager is gone from where it was.

    A moved worker leaves its old resource's count. An idle one leaves the idle
    count, or nothing says otherwise when the idle badge is unreadable.
    """
    if pending.source is not None:
        source_now = worker_counts.get(pending.source)
        before = pending.source_workers_before
        return source_now is not None and before is not None and source_now < before
    if idle_present is None and idle_count is None:
        return True
    return idle_present is False or (
        idle_count is not None
        and pending.idle_count_before is not None
        and idle_count < pending.idle_count_before
    )


_AGE_REACHED_BY: dict[str, str] = {
    "feudal_age": "Feudal Age",
    "castle_age": "Castle Age",
    "imperial_age": "Imperial Age",
}


def observe_age(age: str | None, *, input_revision: int | None = None) -> None:
    """Sync the observed age; a completed advancement supersedes HUD settlement.

    A reading without the age keeps the last one: the age is read on one HUD
    pass in five. Clearing it there made the age-up and every research
    ineligible on 86% of frames, and refused the Feudal Age at 554 food.
    """
    ledger = current_ledger()
    if not age or _age_up_too_recent(ledger, age):
        return
    ledger.age_known = True
    ledger.current_age = age
    completed = [
        pending
        for pending in ledger.pending_research
        if _AGE_REACHED_BY.get(pending.name) == age
        and (input_revision is None or input_revision >= pending.spend_revision)
    ]
    ledger.pending_research = [
        pending for pending in ledger.pending_research if pending not in completed
    ]
    for pending in completed:
        _confirm_age_reached(ledger, pending.operation_id, pending.name)
    for name, target_age in _AGE_REACHED_BY.items():
        operation_id = ledger.age_up_paid.pop(name, None) if target_age == age else None
        if operation_id is not None:
            _confirm_age_reached(ledger, operation_id, name)


def _age_up_too_recent(ledger: ActionLedger, age: str) -> bool:
    """Whether `age` was read too soon after its age-up was pressed to have arrived."""
    now = _now()
    return any(
        _AGE_REACHED_BY[name] == age and now - pressed_at < ledger.min_age_up_seconds
        for name, pressed_at in ledger.age_up_pressed_at.items()
    )


def _confirm_age_reached(ledger: ActionLedger, operation_id: int, name: str) -> None:
    ledger.researched.add(name)
    ledger.record_outcome(
        ActionOutcome(
            operation_id, _research_action_id(name), "confirmed", "age advancement observed"
        )
    )


def _note_pending_placement(
    building_key: str,
    *,
    menu: str = ECON_MENU,
    point: tuple[int, int] = _NO_POINT,
    amount_before: int | None = None,
    cap_before: int | None = None,
    noted_at_snapshot: int | None = None,
) -> _PendingPlacement | None:
    """Queue an unconfirmed placement for HUD-delta settlement next snapshot."""
    spec = BUILDINGS.get((menu, building_key))
    if spec is None:
        log.debug("placement_pending_dropped", building_key=building_key, reason="unknown")
        return None
    ledger = current_ledger()
    cls = spec.subject
    # The payment is judged on the first resource; only the Town Center has a second.
    (resource, price), *other_costs = _cost_of(spec)
    if amount_before is None:
        amount_before = (ledger.resources or {}).get(resource)
    if (
        amount_before is None
        or not ledger.resources_current()
        or resource not in ledger.known_resources
    ):
        # No baseline to settle against: the placement stays unconfirmed for good,
        # despite the caller's "settled next turn" detail. Say so.
        log.debug("placement_pending_dropped", building_key=building_key, reason="no baseline")
        return None
    if cap_before is None:
        _, cap_before = ledger.population or (0, 0)
    settle_seconds = _HOUSE_SETTLE_SECONDS if cls == _HOUSE_CLASS else _PLACEMENT_SETTLE_SECONDS
    placement = _PendingPlacement(
        building_class=cls,
        price=price,
        amount_before=amount_before,
        resource=resource,
        noted_at_snapshot=ledger.snapshot_count if noted_at_snapshot is None else noted_at_snapshot,
        cap_before=cap_before,
        selected_by=ledger.selected_by,
        point=point,
        settle_deadline=_now() + settle_seconds,
        noted_at=_now(),
        home_offset=_home_offset(point),
        minimap_point=ledger.view_point,
        operation_id=ledger.new_operation_id(),
        preexisting_entity_ids=_ids_in_view(cls),
        spend_revision=ledger.input_revision + 1,
        other_costs=tuple(other_costs),
        map_place=ledger.building_at,
    )
    ledger.pending_placements.append(placement)
    ledger.record_outcome(placement.outcome("pending", "awaiting HUD settlement"))
    return placement


def _ids_in_view(building: str) -> frozenset[str]:
    """The buildings of that class that stand already, to tell a new one from."""
    return frozenset(
        identifier
        for entity in _detected_entities
        if entity.get("class") == building and isinstance(identifier := entity.get("id"), str)
    )


@dataclass(frozen=True, slots=True)
class _HudEvidence:
    """What one HUD reading can prove about placements, and what it has proved already."""

    resources: Mapping[str, int]
    population_cap: int | None
    # A drop pays one purchase only, and a rise of the cap shows one house only.
    claimed_spend: dict[tuple[str, int, int], int]
    claimed_cap: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _Settlement:
    """What a HUD reading made of a placement: still pending, an outcome, or both."""

    pending: _PendingPlacement | None = None
    outcome: ActionOutcome | None = None


def _settle_pending_placements(
    resources: Mapping[str, int],
    cap_now: int | None,
    claimed_spend: dict[tuple[str, int, int], int] | None = None,
    *,
    input_revision: int | None = None,
) -> None:
    """Settle purchases from full HUD cost or completed-house cap evidence.

    An inconclusive reading stays pending after its deadline and records an
    uncertain outcome. The reservation and duplicate guard remain until
    independent evidence resolves the operation.
    """
    ledger = current_ledger()
    hud = _HudEvidence(resources, cap_now, {} if claimed_spend is None else claimed_spend)
    settlements = [
        _Settlement(pending)
        if input_revision is not None and input_revision < pending.spend_revision
        else _settle_placement(pending, hud)
        for pending in ledger.pending_placements
    ]
    ledger.pending_placements = [each.pending for each in settlements if each.pending is not None]
    for settlement in settlements:
        if settlement.outcome is not None:
            ledger.record_outcome(settlement.outcome)


def _settle_placement(pending: _PendingPlacement, hud: _HudEvidence) -> _Settlement:
    """Judge a placement by one HUD reading taken after its click."""
    if (
        pending.is_house
        and _house_verdict(pending, hud.population_cap, hud.claimed_cap) == "confirmed"
    ):
        # Population capacity only rises after a house is complete.
        record_confirmed_buildings([pending.building_class])
        log.info("build_purchase_confirmed", **_settlement_evidence(pending, hud))
        return _Settlement(outcome=pending.outcome("confirmed", "house capacity observed"))

    # Only the first readings after the click can show its payment; a later
    # drop belongs to a later purchase. Completion evidence still counts.
    amount_now = hud.resources.get(pending.resource)
    if amount_now is None or pending.readings >= _PLACEMENT_READINGS:
        return _unpaid_settlement(pending)
    pending = _with_reading(pending, amount_now)
    if _payment_verdict(pending, amount_now, hud.claimed_spend) == "confirmed":
        _note_paid_placement(pending)
        log.info("build_purchase_confirmed", **_settlement_evidence(pending, hud))
        return _Settlement(outcome=pending.outcome("purchased", "HUD purchase confirmed"))
    return _unpaid_settlement(pending)


def _unpaid_settlement(pending: _PendingPlacement) -> _Settlement:
    """What becomes of a placement no reading has shown a payment for yet."""
    if _never_paid(pending):
        return _Settlement(outcome=_refuse_placement(pending))
    overdue = _now() - pending.settle_deadline
    if overdue >= _PLACEMENT_ABANDON_SECONDS:
        return _Settlement(outcome=_abandon_placement(pending))
    if overdue < 0 or pending.operation_id in current_ledger().uncertain_operations:
        return _Settlement(pending)
    return _Settlement(
        pending,
        pending.outcome("uncertain", "purchase not verifiable from HUD or building evidence"),
    )


def _abandon_placement(pending: _PendingPlacement) -> ActionOutcome:
    """Fail a placement that neither a payment nor a building ever confirmed.

    The payment can still have been missed: on 2026-12-30 a monastery went up that nobody
    had seen paid, and 15 s later the agent bought another one. So somebody looks there.
    """
    _note_missing_settlement(pending.building_class)
    if _worth_a_look(pending):
        current_ledger().worksites.add_last_look(_site_of(pending, _now()))
    log.warning(
        "build_placement_abandoned",
        building=pending.building_class,
        selected_by=pending.selected_by,
        x=pending.point[0],
        y=pending.point[1],
    )
    return pending.outcome(
        "failed", f"placement never seen: no {pending.resource} spent and no building completed"
    )


def _note_paid_placement(pending: _PendingPlacement) -> None:
    """Remember a building that is paid for and goes up now."""
    ledger = current_ledger()
    _note_foundation(pending)
    _note_place(pending)
    if _missed_when_unfinished(pending):
        # Unique prerequisites stay unavailable until construction is seen. Repeatable
        # farms only need purchase settlement; another farm can be started while the
        # first is building.
        ledger.building_purchases[pending.building_class] = _PurchasedBuilding(
            pending.operation_id, pending.preexisting_entity_ids, pending.cap_before, _now()
        )
    _clear_missing_streak(pending.building_class)


def _note_place(pending: _PendingPlacement) -> None:
    """Remember where a new building stands, for those that keep apart from it and for the
    mine or the side of the base it is for.

    Every building that goes up is noted, however it was seen: on 2026-12-28 eleven camps
    went up at one mine, because the bank was too large to show what each had cost.
    """
    ledger = current_ledger()
    building = pending.building_class
    if keeps_apart(building) and pending.home_offset is not None:
        ledger.apart_places.append((building, pending.home_offset))
    if pending.map_place is None:
        return
    if building == _MINING_CAMP:
        ledger.camps.append(pending.map_place)
    if building in DEFENSIVE_BUILDINGS:
        ledger.base_watch.frontline.note_guard(building, pending.map_place)


def _note_foundation(pending: _PendingPlacement) -> None:
    """Remember a paid placement: its builder stays, and somebody looks whether it stands."""
    ledger = current_ledger()
    ledger.foundations.append(pending)
    if not _worth_a_look(pending):
        return
    if _crew_for(pending.building_class) > 1:
        # Its builder is on the way, and the others are sent at once.
        ledger.worksites.add(replace(_site_of(pending, _now()), builders=1))
        return
    ledger.worksites.add(_site_of(pending, _next_look(pending.building_class)))


def _worth_a_look(pending: _PendingPlacement) -> bool:
    """Whether somebody goes to see if it stands: the agent has to know, and can find it."""
    has_a_place = pending.home_offset is not None or pending.minimap_point is not None
    return has_a_place and _missed_when_unfinished(pending)


def _site_of(pending: _PendingPlacement, look_at: float) -> Worksite:
    """The place of a building somebody looks at from `look_at` on."""
    shown_by = pending.minimap_point
    return Worksite(
        pending.operation_id,
        pending.building_class,
        pending.home_offset,
        look_at,
        view=None if shown_by is None else SiteView(shown_by, pending.point),
    )


def _crew_for(building: str, life: float = 0.0) -> int:
    """How many builders the rest of a `building` with this share of its life is worth."""
    return crew_for((1 - life) * _work_seconds(building), current_ledger().villagers or 0)


def _missed_when_unfinished(pending: _PendingPlacement) -> bool:
    """Whether the agent counts on the building; a farm just gets another one beside it."""
    return pending.is_house or BY_ID[f"build_{pending.building_class}"].counted


def _next_look(building: str, crew: int = 1) -> float:
    """When a `building` with a crew on it since now should stand."""
    return _now() + _construction_seconds(building, crew) + _LOOK_DELAY_SECONDS


def _forget_finished_foundations() -> None:
    """Drop foundations whose buildings could be finished by now."""
    ledger = current_ledger()
    ledger.foundations = [
        foundation
        for foundation in ledger.foundations
        if not _could_be_built(foundation.building_class, foundation.noted_at)
    ]


def _expire_unfinished_purchases() -> None:
    """Drop paid buildings never seen complete, so they stop blocking a rebuild."""
    ledger = current_ledger()
    for cls, purchased in list(ledger.building_purchases.items()):
        limit = _completion_seconds(cls)
        if not purchased.purchased_at or _now() - purchased.purchased_at < limit:
            continue
        del ledger.building_purchases[cls]
        ledger.record_outcome(
            ActionOutcome(
                purchased.operation_id,
                f"build_{cls}",
                "failed",
                f"completion never observed within {round(limit)} s; purchase dropped",
            )
        )
        log.warning("build_completion_never_observed", building=cls, seconds=round(limit))


def _completion_seconds(building: str) -> float:
    """How long a paid `building` may stay unseen before its purchase is dropped.

    A slow one needs time for a few looks after it could be finished: on 2026-12-29 a castle
    had 15 s of them, so it was dropped while it stood, and a second one was bought.
    """
    if building == _HOUSE_CLASS:
        return _HOUSE_COMPLETION_SECONDS
    return max(_BUILDING_COMPLETION_SECONDS, _COMPLETION_TIMES * _construction_seconds(building))


def _house_verdict(
    pending: _PendingPlacement, cap_now: int | None, claimed: dict[int, int]
) -> Verdict:
    """Confirmed once the population cap has risen by a whole house.

    Never "missing": an unmoved cap means the house may still be under
    construction. `claimed` stops one +10 jump from confirming three pending
    houses — the cap analogue of `spend_by_baseline` (run 3, F-17).
    """
    if cap_now is None:
        return "undecided"
    already = claimed.get(pending.cap_before, 0)
    if cap_now - pending.cap_before - already < _HOUSE_CAP_STEP:
        return "undecided"
    claimed[pending.cap_before] = already + _HOUSE_CAP_STEP
    return "confirmed"


def _with_reading(pending: _PendingPlacement, amount_now: int) -> _PendingPlacement:
    """The placement after one more reading of its resource it can be judged against."""
    lowest = amount_now if pending.lowest is None else min(pending.lowest, amount_now)
    highest = amount_now if pending.highest is None else max(pending.highest, amount_now)
    return replace(
        pending,
        readings=pending.readings + 1,
        lowest=lowest,
        highest=highest,
    )


def _never_paid(pending: _PendingPlacement) -> bool:
    """Whether a placement's payment has had time to leave, never did, and can't be hidden.

    A partial drop stays undecided. So does a resource that rose by the building's
    cost or more: gathering that fast can hide the whole payment. Live, with 14
    villagers on wood (about 8 wood a second), two 25-wood houses read as
    "never paid" and were recorded as refused; both stood 25 s later.
    """
    if pending.noted_at is None or pending.lowest is None or pending.highest is None:
        return False
    waited = _now() - pending.noted_at >= _PLACEMENT_PAYMENT_SECONDS
    enough_readings = pending.readings >= _PLACEMENT_PAYMENT_READINGS
    never_fell = pending.lowest >= pending.amount_before
    income_could_hide_it = pending.highest - pending.amount_before >= pending.price
    return waited and enough_readings and never_fell and not income_could_hide_it


def _refuse_placement(pending: _PendingPlacement) -> ActionOutcome:
    """Fail a placement the game refused, and steer the next one off its ground."""
    _note_missing_settlement(pending.building_class)
    _remember_refused(pending)
    log.warning(
        "build_placement_refused",
        building=pending.building_class,
        resource=pending.resource,
        before=pending.amount_before,
        lowest=pending.lowest,
        readings=pending.readings,
        x=pending.point[0],
        y=pending.point[1],
    )
    return pending.outcome(
        "failed", f"placement refused: no {pending.resource} left after the click"
    )


def _home_offset(point: tuple[int, int]) -> tuple[int, int] | None:
    """`point` relative to the detected Town Center, or None without one in view."""
    tc = _resolve_target_class("town_center")
    if tc is None or point == _NO_POINT:
        return None
    return (point[0] - tc[0], point[1] - tc[1])


def _place_at(home_offset: tuple[int, int]) -> tuple[int, int] | None:
    """The point that far from the detected Town Center, or None without one in view."""
    tc = _resolve_target_class("town_center")
    return None if tc is None else (tc[0] + home_offset[0], tc[1] + home_offset[1])


def _remember_refused(pending: _PendingPlacement) -> None:
    if pending.home_offset is not None:
        _remember_refused_offset(pending.home_offset)


def _remember_red_previews(points: Sequence[tuple[int, int]]) -> None:
    """Remember the spots where the game drew the preview red."""
    for point in points:
        if (offset := _home_offset(point)) is not None:
            _remember_refused_offset(offset)


def _remember_refused_offset(offset: tuple[int, int]) -> None:
    refused = current_ledger().refused_ground
    refused.append(RefusedGround(offset, _now()))
    del refused[:-_REFUSED_PLACEMENTS_KEPT]


def _near_refused(point: tuple[int, int], home: tuple[int, int] | None) -> bool:
    """Whether `point` is ground the game refused lately, judged from the Town Center."""
    if home is None:
        return False
    since = _now() - _REFUSED_PLACEMENT_SECONDS
    return any(
        math.dist(point, (home[0] + dx, home[1] + dy)) <= _REFUSED_PLACEMENT_RADIUS
        for (dx, dy), at in current_ledger().refused_ground
        if at >= since
    )


def _payment_verdict(
    pending: _PendingPlacement, amount_now: int, spend_by_baseline: dict[tuple[str, int, int], int]
) -> Verdict:
    """Whether the HUD delta of the placement's resource covers its cost.

    An unchanged reading is stale OCR, not a miss.

    A full net cost proves payment, and so does a drop short of it by no more than
    the income since could hide (`spend_evidence`). A smaller drop remains
    undecided. The drop must cover the spend already claimed on the same baseline
    as well, so one drop cannot confirm multiple operations.
    """
    baseline = (pending.resource, pending.amount_before, pending.noted_at_snapshot)
    owed = spend_by_baseline.get(baseline, 0) + pending.price
    drop = pending.amount_before - amount_now
    if not _paid(pending.resource, owed, drop, pending.noted_at_snapshot):
        return "undecided"
    spend_by_baseline[baseline] = owed
    return "confirmed"


def _paid(kind: Resource, owed: int, drop: int, since_snapshot: int) -> bool:
    """Whether a `drop` since the reading `since_snapshot` pays what is `owed` on it.

    `owed` is everything bought against that reading, this purchase included, so
    income is allowed for on the whole batch. In game 14 four knights bought on one
    reading took food down 214 of their 240; judged alone, the fourth was 26 short
    against an allowance capped at a quarter of its own 60.
    """
    if drop >= owed:
        return True
    allowance = current_ledger().resource_trace.allowance(kind, owed, since_snapshot, _now())
    if drop + allowance < owed:
        return False
    log.info("purchase_paid_under_income", resource=kind, owed=owed, drop=drop, allowance=allowance)
    return True


def _settlement_evidence(pending: _PendingPlacement, hud: _HudEvidence) -> dict[str, object]:
    """The numbers the settlement judged on, for the log."""
    if pending.is_house:
        return {
            "building": pending.building_class,
            "cap_before": pending.cap_before,
            "cap_now": hud.population_cap,
        }
    return {
        "building": pending.building_class,
        "resource": pending.resource,
        "before": pending.amount_before,
        "now": hud.resources.get(pending.resource),
        "price": pending.price,
    }


def _note_pending_research(name: str, tech: Tech) -> _PendingResearch | None:
    """Queue a research for HUD settlement next snapshot."""
    before = current_ledger().resources
    cost = _cost_of(RESEARCH[name])
    if (
        before is None
        or not current_ledger().resources_current()
        or any(kind not in current_ledger().known_resources for kind, _ in cost)
    ):
        log.debug("research_pending_dropped", tech=name)
        return None
    pending = _PendingResearch(
        name=name,
        tech=tech,
        before=MappingProxyType(dict(before)),
        cost=cost,
        settle_deadline=_now() + _RESEARCH_SETTLE_SECONDS,
        operation_id=current_ledger().new_operation_id(),
        noted_at_snapshot=current_ledger().snapshot_count,
        spend_revision=current_ledger().input_revision + 1,
    )
    current_ledger().pending_research.append(pending)
    if name in _AGE_REACHED_BY:
        current_ledger().age_up_pressed_at[name] = _now()
    current_ledger().record_outcome(
        ActionOutcome(
            pending.operation_id,
            _research_action_id(name),
            "pending",
            "awaiting HUD settlement",
        )
    )
    return pending


def _settle_pending_research(
    resources: Mapping[str, int],
    claimed_spend: dict[tuple[str, int, int], int] | None = None,
    *,
    input_revision: int | None = None,
) -> None:
    """Confirm or report each pending research against the HUD resource drop.

    This is the feedback a raw `press` never had: a keystroke always "succeeds",
    so a greyed-out button looked identical to a working one. Run 2026_08_21_2
    pressed the age-up key 10 times over 4 minutes on that blind spot.
    """
    if not current_ledger().pending_research:
        return
    still_pending: list[_PendingResearch] = []
    outcomes: list[ActionOutcome] = []
    claimed = claimed_spend if claimed_spend is not None else {}
    for pending in current_ledger().pending_research:
        if input_revision is not None and input_revision < pending.spend_revision:
            still_pending.append(pending)
            continue
        verdict = _research_verdict(pending, resources, claimed)
        if verdict == "undecided" and _now() >= pending.settle_deadline:
            verdict = _deadline_verdict(pending, current_ledger().resource_trace)
        if verdict == "undecided":
            overdue = _now() - pending.settle_deadline
            if overdue >= _RESEARCH_ABANDON_SECONDS:
                log.warning(
                    "research_pending_abandoned",
                    action_id=pending.operation_id,
                    tech=pending.name,
                    overdue_s=round(overdue),
                )
            else:
                still_pending.append(pending)
            if overdue >= 0 and pending.operation_id not in current_ledger().uncertain_operations:
                outcomes.append(
                    ActionOutcome(
                        pending.operation_id,
                        _research_action_id(pending.name),
                        "uncertain",
                        "research purchase not verifiable from HUD",
                    )
                )
            continue
        if verdict == "confirmed":
            age_up = pending.name in {"feudal_age", "castle_age", "imperial_age"}
            if age_up:
                current_ledger().age_up_paid[pending.name] = pending.operation_id
            else:
                current_ledger().research_purchases[pending.name] = _now()
            log.info("research_purchase_confirmed", tech=pending.name, age_up=age_up)
            outcomes.append(
                ActionOutcome(
                    pending.operation_id,
                    _research_action_id(pending.name),
                    "purchased",
                    "HUD purchase confirmed; awaiting observed age"
                    if age_up
                    else "HUD purchase confirmed; completion unobserved",
                )
            )
        else:
            current_ledger().research_blocked_until[pending.name] = (
                _now() + _MISSING_SUPPRESS_SECONDS
            )
            outcomes.append(
                ActionOutcome(
                    pending.operation_id,
                    _research_action_id(pending.name),
                    "failed",
                    "HUD purchase missing",
                )
            )
            log.warning(
                "research_missing",
                tech=pending.name,
                retry_in_s=round(_MISSING_SUPPRESS_SECONDS),
                **dict(pending.cost),
            )
    current_ledger().pending_research = still_pending
    for outcome in outcomes:
        current_ledger().record_outcome(outcome)


def _note_pending_training(unit: str, press_number: int = 1) -> _PendingTraining | None:
    """Queue one unit for HUD settlement, bought by key press `press_number` of its order."""
    before = current_ledger().resources
    cost = _cost_of(UNITS[unit])
    if (
        before is None
        or not current_ledger().resources_current()
        or any(kind not in current_ledger().known_resources for kind, _ in cost)
    ):
        return None
    pending = _PendingTraining(
        unit=unit,
        cost=cost,
        before=MappingProxyType(dict(before)),
        settle_deadline=_now() + _RESEARCH_SETTLE_SECONDS,
        operation_id=current_ledger().new_operation_id(),
        noted_at_snapshot=current_ledger().snapshot_count,
        spend_revision=current_ledger().input_revision + press_number,
    )
    current_ledger().pending_training.append(pending)
    current_ledger().record_outcome(
        ActionOutcome(pending.operation_id, f"train_{unit}", "pending", "awaiting HUD settlement")
    )
    return pending


def _note_training_orders(unit: str, count: int) -> list[_PendingTraining]:
    """Note `count` units against the one HUD baseline their key presses share.

    All are noted before the first press: a press makes the baseline stale, and
    each is judged only on readings taken after its own press.
    """
    orders = [_note_pending_training(unit, number) for number in range(1, count + 1)]
    return [order for order in orders if order is not None]


def _release_unpressed(orders: Sequence[_PendingTraining]) -> None:
    """Drop units of an interrupted order whose key was never pressed."""
    released = {order.operation_id for order in orders}
    ledger = current_ledger()
    ledger.pending_training = [
        item for item in ledger.pending_training if item.operation_id not in released
    ]
    for order in orders:
        ledger.record_outcome(
            ActionOutcome(
                order.operation_id,
                f"train_{order.unit}",
                "cancelled",
                "order interrupted before this unit's key press",
            )
        )


def _settle_pending_training(
    resources: Mapping[str, int],
    claimed_spend: dict[tuple[str, int, int], int] | None = None,
    *,
    input_revision: int | None = None,
    villagers_now: int | None = None,
    population_now: int | None = None,
) -> None:
    still_pending: list[_PendingTraining] = []
    outcomes: list[ActionOutcome] = []
    claimed = claimed_spend if claimed_spend is not None else {}
    ledger = current_ledger()
    villager_gain = (
        max(villagers_now - ledger.last_known_villagers, 0)
        if villagers_now is not None and ledger.last_known_villagers is not None
        else 0
    )
    population_gain = (
        max(population_now - ledger.last_known_population, 0)
        if population_now is not None and ledger.last_known_population is not None
        else 0
    )
    # As in `_reconcile_queued_training`: with the villager digit unreadable, a
    # population gain is a villager unless military production could explain it.
    if villagers_now is None and not _military_in_production(ledger):
        villager_gain = population_gain
    available_villagers = max(
        villager_gain - sum(queued.unit == "villager" for queued in ledger.queued_training), 0
    )
    available_military = max(
        population_gain
        - villager_gain
        - sum(queued.unit != "villager" for queued in ledger.queued_training),
        0,
    )
    for pending in current_ledger().pending_training:
        if input_revision is not None and input_revision < pending.spend_revision:
            still_pending.append(pending)
            continue
        verdict = _cost_verdict(
            pending.cost, pending.before, resources, pending.noted_at_snapshot, claimed
        )
        delivery_proves_purchase = (pending.unit == "villager" and available_villagers > 0) or (
            pending.unit != "villager" and available_military > 0
        )
        if delivery_proves_purchase:
            if pending.unit == "villager":
                available_villagers -= 1
            else:
                available_military -= 1
            if verdict != "confirmed":
                for kind, price in pending.cost:
                    key = (kind, pending.before[kind], pending.noted_at_snapshot)
                    claimed[key] = claimed.get(key, 0) + price
            verdict = "confirmed"
        if verdict == "undecided":
            overdue = _now() - pending.settle_deadline
            if overdue >= _TRAINING_ABANDON_SECONDS:
                log.warning(
                    "training_pending_abandoned",
                    action_id=pending.operation_id,
                    unit=pending.unit,
                    overdue_s=round(overdue),
                )
            else:
                still_pending.append(pending)
            if (
                _now() >= pending.settle_deadline
                and pending.operation_id not in current_ledger().uncertain_operations
            ):
                outcomes.append(
                    ActionOutcome(
                        pending.operation_id,
                        _training_action_id(pending.unit),
                        "uncertain",
                        "training purchase not verifiable from HUD",
                    )
                )
            continue
        status: Literal["confirmed", "failed"] = "confirmed" if verdict == "confirmed" else "failed"
        if status == "confirmed":
            _note_bought(ledger, pending.unit)
            ledger.queued_training.append(_QueuedTraining(pending.unit, pending.operation_id))
        outcomes.append(
            ActionOutcome(
                pending.operation_id,
                _training_action_id(pending.unit),
                "purchased" if status == "confirmed" else "failed",
                "HUD purchase settled",
            )
        )
    current_ledger().pending_training = still_pending
    for outcome in outcomes:
        current_ledger().record_outcome(outcome)


def _note_bought(ledger: ActionLedger, unit: str) -> None:
    """Count a unit whose purchase settled: villagers on their own, soldiers by unit."""
    if unit == "villager":
        ledger.villagers_ordered += 1
    else:
        ledger.units_bought[unit] += 1


def _military_in_production(ledger: ActionLedger) -> bool:
    """Whether any ordered unit that isn't a villager might still arrive."""
    return any(
        item.unit != "villager" for item in (*ledger.queued_training, *ledger.pending_training)
    )


def _reconcile_queued_training(
    population_now: int | None, villagers_now: int | None = None
) -> None:
    """Attribute villager deliveries to villagers, military to other population."""
    ledger = current_ledger()
    previous = ledger.last_known_population
    prior_villagers = ledger.last_known_villagers
    villager_gain = (
        max(villagers_now - prior_villagers, 0)
        if villagers_now is not None and prior_villagers is not None
        else 0
    )
    population_gain = (
        max(population_now - previous, 0)
        if population_now is not None and previous is not None
        else 0
    )
    military_gain = max(population_gain - villager_gain, 0)
    # The small-HUD villager digit can be unreadable while population remains
    # legible. A population gain then proves delivery of a paid villager if the
    # ledger has no competing military production to which to attribute it.
    if villagers_now is None and not _military_in_production(ledger):
        villager_gain = population_gain
        military_gain = 0
    delivered: list[_QueuedTraining] = []
    remaining: list[_QueuedTraining] = []
    for item in ledger.queued_training:
        if item.unit == "villager" and villager_gain:
            delivered.append(item)
            villager_gain -= 1
        elif item.unit != "villager" and military_gain:
            delivered.append(item)
            military_gain -= 1
        else:
            remaining.append(item)
    ledger.queued_training = remaining
    for item in delivered:
        ledger.record_outcome(
            ActionOutcome(
                item.operation_id,
                _training_action_id(item.unit),
                "confirmed",
                (
                    "villager HUD count increased"
                    if villagers_now is not None
                    else "population increased with no competing military commitment"
                )
                if item.unit == "villager"
                else "military population delivered",
            )
        )


def _cost_verdict(
    cost: Cost,
    before: Mapping[str, int],
    resources: Mapping[str, int],
    snapshot_count: int,
    claimed_spend: dict[tuple[str, int, int], int] | None = None,
) -> Verdict:
    shortfalls = []
    claimed = claimed_spend if claimed_spend is not None else {}
    for kind, price in cost:
        now = resources.get(kind)
        was = before.get(kind)
        if now is None or was is None:
            return "undecided"
        owed = claimed.get((kind, was, snapshot_count), 0) + price
        shortfalls.append(not _paid(kind, owed, was - now, snapshot_count))
    if any(shortfalls):
        return "undecided"
    for kind, price in cost:
        baseline = before[kind]
        key = (kind, baseline, snapshot_count)
        claimed[key] = claimed.get(key, 0) + price
    return "confirmed"


def _deadline_verdict(pending: _PendingResearch, trace: ResourceTrace) -> Verdict:
    """A research's verdict once its settle deadline has passed.

    By then a purchase has shown as a fall of about its price, even where income
    hid the net drop. Left undecided, an unbought research kept its reservation
    to the end of game 17 (Paladin: 1,675 food and 750 gold), and a later
    unrelated spend could confirm it minutes after the press (Loom in game 16).
    """
    falls = [
        (trace.largest_fall(kind, pending.noted_at_snapshot), price) for kind, price in pending.cost
    ]
    if any(fall is not None and fall < price * _DEADLINE_FALL_SHARE for fall, price in falls):
        return "missing"
    if any(fall is None for fall, _ in falls):
        return "undecided"
    return "confirmed"


def _research_verdict(
    pending: _PendingResearch,
    resources: Mapping[str, int],
    claimed_spend: dict[tuple[str, int, int], int] | None = None,
) -> Verdict:
    """Confirmed once every cost resource has fallen far enough to have paid.

    ANY unchanged cost reading is stale OCR, not a refusal: a frame where food
    updated but gold did not once reported a paid-for age-up as missing.
    """
    return _cost_verdict(
        pending.cost,
        pending.before,
        resources,
        pending.noted_at_snapshot,
        claimed_spend,
    )


def _cost_of(spec: ActionSpec) -> Cost:
    """What the player's civilization pays for an action."""
    return current_ledger().civilization.cost_of(spec)


def _research_action_id(name: str) -> str:
    return RESEARCH[name].id


def _is_pop_capped() -> bool:
    """Whether the HUD shows no population headroom. False with no reading yet."""
    population_reading = current_ledger().population
    if population_reading is None:
        return False
    population, cap = population_reading
    return cap > 0 and population >= cap


def is_pop_capped() -> bool:
    """Whether the HUD says no villager can be queued. False when unread."""
    return _is_pop_capped()


def _clear_missing_streak(building_class: str) -> None:
    """A real purchase proves the build path works — lift any suppression."""
    current_ledger().missing_streaks.pop(building_class, None)
    current_ledger().suppressed_until.pop(building_class, None)


def _note_missing_settlement(building_class: str) -> None:
    """Count a vanished placement; suppress the class after a streak (T-530).

    Run 9 (F-37): 32 consecutive missing farm settlements were retried blindly
    — each one buying an unintended outpost. A streak means something is
    systematically wrong (phantom prerequisite, blocked ground), so stop
    paying for retries and force a pause the LLM can reason about.

    Never suppresses a house while pop-capped: a house is the ONLY way out, so
    the pause becomes a deadlock. Run 2026_08_21_2 sat at 35/35 for the last 10
    minutes of a 25-minute game with houses suppressed 13 times.
    """
    if building_class == _HOUSE_CLASS and _is_pop_capped():
        return
    streak = current_ledger().missing_streaks.get(building_class, 0) + 1
    current_ledger().missing_streaks[building_class] = streak
    if streak >= _MISSING_STREAK_LIMIT:
        current_ledger().suppressed_until[building_class] = _now() + _MISSING_SUPPRESS_SECONDS
        log.warning(
            "build_suppressed",
            building=building_class,
            missing_streak=streak,
            retry_in_s=round(_MISSING_SUPPRESS_SECONDS),
        )


def record_building_sightings(classes: Iterable[str]) -> None:
    """Count one detection frame's building sightings — informational ONLY.

    Sightings never enter buildings_confirmed: a persistent misdetection beats
    any frame-count threshold (run 9, F-36 — a phantom mill unlocked 14
    outposts). Purchase-grade evidence goes through record_confirmed_buildings.
    """
    for cls in (set(classes) & GATE_BUILDING_CLASSES) - {WORKER_HOME}:
        current_ledger().building_sightings[cls] = (
            current_ledger().building_sightings.get(cls, 0) + 1
        )


def record_confirmed_buildings(classes: Iterable[str]) -> None:
    """Remember gate-relevant building classes observed as standing.

    A paid placement alone is not a completed prerequisite. The only other
    completion signal is a house's observed population-cap increase.
    Proof the build path works also lifts any T-530 suppression: run 13
    (F-45) kept a class suppressed after it was verified standing because
    only the wood-delta path cleared the streak."""
    proven = set(classes) & GATE_BUILDING_CLASSES
    for cls in proven:
        ledger = current_ledger()
        if cls in ledger.building_purchases or cls not in ledger.buildings_confirmed:
            ledger.count_building(cls)
        ledger.buildings_confirmed.add(cls)
        _log_belief(cls, current_ledger().beliefs.support(cls, _now(), "seen after its purchase"))
        purchased = current_ledger().building_purchases.pop(cls, None)
        if purchased is not None:
            current_ledger().worksites.finish(purchased.operation_id)
            current_ledger().record_outcome(
                ActionOutcome(
                    purchased.operation_id,
                    f"build_{cls}",
                    "confirmed",
                    "new building entity observed",
                )
            )
        _clear_missing_streak(cls)


def record_observed_buildings(entities: Iterable[tuple[str, str]]) -> None:
    """Promote a paid placement only when a matching building ID is new, and the
    building has had time to be built.

    Ownership classification rarely covers buildings. The caller excludes any
    entity identified as another player's.
    """
    ledger = current_ledger()
    observed = tuple(entities)
    _take_back_losses({cls for _, cls in observed})
    record_confirmed_buildings(
        [
            building
            for building, purchase in ledger.building_purchases.items()
            if not _look_settles(building, purchase)
            and _could_be_built(building, purchase.purchased_at or None)
            and _shows_new(building, purchase.preexisting_entity_ids, observed)
        ]
    )
    completed = [
        pending
        for pending in ledger.pending_placements
        if _could_be_built(pending.building_class, pending.noted_at)
        and _shows_new(pending.building_class, pending.preexisting_entity_ids, observed)
    ]
    ledger.pending_placements = [
        pending for pending in ledger.pending_placements if pending not in completed
    ]
    for pending in completed:
        _confirm_placement(pending)


def _look_settles(building: str, purchase: _PurchasedBuilding) -> bool:
    """Whether only a look at its place tells that a paid `building` stands.

    The base relies on those that defend it: on 2026-12-31 another building in view was taken
    for the castle that nobody had built.
    """
    return building in DEFENSIVE_BUILDINGS and current_ledger().worksites.is_open(
        purchase.operation_id
    )


def _take_back_losses(in_view: Collection[str]) -> None:
    """Take back each loss that this view disproves.

    The view says nothing about how many of a kind stand: on 2026-12-29 the detector named
    other buildings so often that 1 market counted as 4, and 1 Town Center too.
    """
    ledger = current_ledger()
    for building in ledger.beliefs.named("lost").intersection(in_view):
        ledger.see_again(building)


def _shows_new(
    building: str, known_ids: Collection[str], observed: Iterable[tuple[str, str]]
) -> bool:
    """Whether a `building` is in view that wasn't there before its placement. Houses look
    alike and are many, so the population cap confirms them instead."""
    return building != _HOUSE_CLASS and any(
        cls == building and entity_id not in known_ids for entity_id, cls in observed
    )


def _confirm_placement(pending: _PendingPlacement) -> None:
    """Count a building that was seen before its payment was."""
    ledger = current_ledger()
    if pending.building_class in ledger.buildings_confirmed:
        ledger.count_building(pending.building_class)
    record_confirmed_buildings([pending.building_class])
    _note_place(pending)
    ledger.record_outcome(pending.outcome("confirmed", "new building entity observed"))


def _could_be_built(building: str, started_at: float | None) -> bool:
    """Whether a `building` started at `started_at` could be finished by now.

    An unknown start can't rule completion out.
    """
    if started_at is None:
        return True
    return _now() - started_at >= _construction_seconds(building)


def _construction_seconds(building: str, crew: int = 1) -> float:
    """How long after its placement click a `building` can stand finished."""
    seconds = _work_seconds(building) / pace_of(crew) + _BUILDER_WALK_SECONDS
    return seconds * current_ledger().construction_time_scale


def _work_seconds(building: str) -> int:
    """How long one builder works on a `building`."""
    spec = BY_ID.get(f"build_{building}")
    return 0 if spec is None else spec.seconds


def confirmed_buildings() -> frozenset[str]:
    """Building classes the agent provably built this game (purchase-grade
    evidence) — copied into GameState each turn so the reactive tier can gate
    Feudal prep and the age-up press on the two-building requirement."""
    return frozenset(current_ledger().buildings_confirmed)


def confirmed_building_counts() -> dict[str, int]:
    """How many of each building stand."""
    ledger = current_ledger()
    return {name: ledger.building_counts.get(name, 1) for name in ledger.buildings_confirmed}


def minimap_enemies() -> tuple[EnemySighting, ...]:
    """Each enemy the minimap has shown this game, as the newest reading shows it."""
    return _sightings(current_ledger())


def _sightings(ledger: ActionLedger) -> tuple[EnemySighting, ...]:
    groups = ledger.minimap.groups if ledger.minimap is not None else ()
    return enemy_sightings(groups, ledger.enemy_peaks)


def paid_research() -> frozenset[str]:
    """Technologies, unit upgrades and age-ups the HUD showed paid for this game."""
    ledger = current_ledger()
    return frozenset(ledger.researched | ledger.research_purchases.keys())


def units_bought() -> dict[str, int]:
    """Soldiers whose purchase settled this game, by unit."""
    return dict(current_ledger().units_bought)


def villagers_ordered() -> int:
    """Observed villagers plus confirmed, undelivered orders."""
    return current_ledger().villagers_ordered


def villager_queue_rejection() -> str | None:
    """Explain the hard population and food gates, never a strategy target."""
    ledger = current_ledger()
    ordered = ledger.villagers_ordered
    population, cap = ledger.population or (0, 0)
    if not ledger.population_known:
        reason = "population capacity has not been observed"
    elif population + len(ledger.pending_training) + len(ledger.queued_training) >= cap:
        reason = f"population capacity reached ({population}/{cap}; {ordered} ordered)"
    elif "food" not in ledger.known_resources:
        reason = "food has not been observed"
    else:
        food = (ledger.resources or {}).get("food")
        if food is not None and food - ledger.reservations().get("food", 0) >= _VILLAGER_FOOD_COST:
            return None
        reason = f"villager costs {_VILLAGER_FOOD_COST} food, you have {food}"
    log.info("villager_queue_rejected", reason=reason, ordered=ordered)
    return reason


def sighted_buildings() -> frozenset[str]:
    """Building classes detection has seen persistently but nothing proved —
    context-line information only, never gate evidence (F-36)."""
    return frozenset(
        cls
        for cls, frames in current_ledger().building_sightings.items()
        if frames >= _SIGHTING_MIN_FRAMES
    )


def blocked_actions() -> list[str]:
    """Refusals the LLM cannot work out for itself: suppressed builds, blocked
    researches, then finished ones, alphabetical within each group.

    Read off the gate state rather than the rejection helpers, which log — a
    context line must stay side-effect free. Affordability is absent on purpose:
    the resources sit two lines above it.
    """
    now = _now()
    blocked = [
        f"{cls} (suppressed {round(until - now)}s)"
        for cls, until in sorted(current_ledger().suppressed_until.items())
        if now < until
    ]
    blocked += [
        f"{name} (retryable in {round(until - now)}s)"
        for name, until in sorted(current_ledger().research_blocked_until.items())
        if now < until
    ]
    blocked += [f"{name} (already researched)" for name in sorted(current_ledger().researched)]
    blocked += [f"{name} (paid, awaiting age observation)" for name in current_ledger().age_up_paid]
    blocked += [
        f"{name} (paid, completion unobserved)" for name in current_ledger().research_purchases
    ]
    blocked += [
        f"{name} (paid, awaiting owned-building observation)"
        for name in current_ledger().building_purchases
    ]
    return blocked


def pending_placement_counts() -> Counter[str]:
    """Building classes awaiting HUD settlement, by count."""
    return Counter(p.building_class for p in current_ledger().pending_placements)


def reset_build_gates() -> None:
    """Fresh build-gate state (new game / tests)."""
    global _build_gates
    _build_gates = ActionLedger()


def build_rejection(building_key: str, intent: str = "", *, menu: str = ECON_MENU) -> str | None:
    """Reason this build cannot work right now (logged), or None when allowed.

    The single log site for `build_rejected` — every caller (single-shot build
    handler, tool-loop build composite) shapes its own failure return but shares
    this check + log, so the event schema can't drift.
    """
    reason = _rejection_reason(building_key, menu)
    if reason is not None:
        log.info("build_rejected", building_key=building_key, reason=reason, intent=intent)
    return reason


def _committed(resource: Resource) -> int:
    """What purchases the HUD has not settled yet still owe of `resource`.

    The reading refreshes once per turn, so without this a second build sees
    money the first already spent — run 2026_08_22_2 had 125 wood and committed
    200. Self-limiting: a pending placement is judged by its settle deadline.
    """
    return current_ledger().reservations().get(resource, 0)


def _cost_shortfall(spec: ActionSpec) -> str | None:
    """Why `spec` can't be paid for from what the HUD shows uncommitted, if it can't."""
    resources = current_ledger().resources
    if resources is None:
        return None
    for resource, cost in _cost_of(spec):
        banked = resources.get(resource)
        committed = _committed(resource)
        if banked is None or banked - committed >= cost:
            continue
        if committed:
            return (
                f"{spec.subject} unavailable: costs {cost} {resource} and only "
                f"{banked - committed} is uncommitted ({banked} on the HUD, "
                f"{committed} owed by purchases not yet settled)"
            )
        return f"{spec.subject} unavailable: costs {cost} {resource}, you have {banked}"
    return None


def _unavailable_reason(spec: ActionSpec) -> str | None:
    """Why the player's civilization can't take an action at all, if it can't."""
    civilization = current_ledger().civilization
    if civilization.offers(spec):
        return None
    if spec.id in civilization.free:
        return f"{spec.subject} is free for the {civilization.name}: it is never bought"
    return f"{spec.subject} is not available to the {civilization.name}"


def _rejection_reason(building_key: str, menu: str) -> str | None:
    """Human-readable reasons for the catalog's hard build restrictions."""
    cls = building_class(menu, building_key)
    if cls is None:
        return f"unknown building binding {menu}+{building_key}"
    if unavailable := _unavailable_reason(BUILDINGS[(menu, building_key)]):
        return unavailable
    retry_at = current_ledger().retry_after.get(f"build_{cls}", 0.0)
    if retry_at > _now():
        return f"{cls} build deferred until a fresh verification can succeed"
    suppressed_until = current_ledger().suppressed_until.get(cls, 0.0)
    if _now() < suppressed_until:
        streak = current_ledger().missing_streaks.get(cls, 0)
        return (
            f"{cls} builds suppressed for "
            f"{round(suppressed_until - _now())} more seconds: "
            f"{streak} placements in a row vanished without their cost being spent: "
            "something is systematically wrong (blocked ground, or the "
            "prerequisite isn't really standing)"
        )
    if cls == _HOUSE_CLASS and any(
        pending.building_class == _HOUSE_CLASS for pending in current_ledger().pending_placements
    ):
        return "house placement already pending HUD settlement — don't double-build"
    if cls in current_ledger().building_purchases:
        return f"{cls} was purchased and is awaiting observed construction completion"
    if cls in _COUNTED_BUILDING_CLASSES and any(
        p.building_class == cls for p in current_ledger().pending_placements
    ):
        return f"{cls} placement already pending HUD settlement: don't double-build"
    population_reading = current_ledger().population
    if cls == "house" and population_reading is not None:
        _, cap = population_reading
        if cap >= _GAME_POP_CAP_LIMIT:
            return f"house skipped: population cap {cap} is already the game maximum"
    prereqs = _BUILD_PREREQ_CLASS.get((menu, building_key), frozenset())
    missing = prereqs - current_ledger().buildings_confirmed
    if missing:
        return f"{cls} unavailable: requires completed {', '.join(sorted(missing))}"
    if shortfall := _cost_shortfall(BUILDINGS[(menu, building_key)]):
        return shortfall
    if (
        menu == ECON_MENU
        and building_key in _RESOURCE_REQUIRED_KEYS
        and _resource_anchor(building_key) is None
        and not (cls == _MINING_CAMP and mine_for_camp(ledger_policy_state()))
    ):
        classes = ", ".join(sorted(_BUILD_ANCHOR_CLASSES[building_key]))
        return (
            f"{cls} skipped: no {classes} visible to build against — a drop-off camp "
            "away from its resource carries nothing; wait for the view to show one"
        )
    spec = BUILDINGS[(menu, building_key)]
    return block_reason(spec, ledger_policy_state())


# ---------------------------------------------------------------------------
# Coordinate resolution
# ---------------------------------------------------------------------------


def _resolve_target_id(target_id: str) -> tuple[int, int] | None:
    """Resolve target_id to (x, y) coordinates from cached entities."""
    for entity in _detected_entities:
        if entity.get("id") == target_id:
            center = entity.get("center")
            if center:
                return (int(center[0]), int(center[1]))
    return None


def _resolve_target_class(target_class: str) -> tuple[int, int] | None:
    """Resolve a class target; villager clicks require a credible boxed unit."""
    if target_class == "villager":
        return _verified_villager_center()
    for entity in _detected_entities:
        if entity.get("class") == target_class:
            center = entity.get("center")
            if center:
                return (int(center[0]), int(center[1]))
    return None


_MIN_BUILDER_CONFIDENCE = 0.65


def _fresh_spatial_cache(*, static_target: bool = False) -> bool:
    """Tracked boxes are click evidence only briefly after native capture.

    A click on something that doesn't move may use boxes up to
    STATIC_SPATIAL_AGE_SECONDS old, but only boxes seen at the current camera
    position; anything else keeps MAX_SPATIAL_AGE_SECONDS.
    """
    now = time.monotonic()
    camera = current_ledger().camera_revision
    for entity in _detected_entities:
        capture_id = entity.get("capture_id")
        if not isinstance(capture_id, int) or capture_id < 0:
            continue  # Scripted scenarios and legacy test values have no capture clock.
        captured_at = entity.get("captured_at")
        if not isinstance(captured_at, (int, float)) or captured_at > now + 0.1:
            return False
        age = now - captured_at
        if age <= MAX_SPATIAL_AGE_SECONDS:
            continue
        if not static_target or age > STATIC_SPATIAL_AGE_SECONDS:
            return False
        if entity.get("camera_revision", camera) != camera:
            return False
    return True


# Herdable animals stand where they are until someone moves them, so a click may
# use their box as long as a building's. Live, 18 sheep clicks in one game were
# refused at the 1 s limit, though the view had been taken after the villager
# was selected and the sheep hadn't moved.
_STILL_ANIMALS = frozenset({"sheep", "goat", "cow", "buffalo"})
_MOVING_TARGETS = MOBILE_CLASSES - _STILL_ANIMALS


def _static_click(action_dict: Mapping[str, object]) -> bool:
    """A building placement, or a click on a target that stays where it is."""
    if action_dict.get("auto_placement"):
        return True
    target = action_dict.get("expected_class") or action_dict.get("target_class")
    return isinstance(target, str) and bool(target) and target not in _MOVING_TARGETS


def _verified_villager_center() -> tuple[int, int] | None:
    target = _verified_villager_target()
    return None if target is None else target[1]


# A click on a villager lands about 0.8 s after the view it was aimed from. In game
# 12, 21 of the first 31 clicks aimed at a villager hit grass, the villager 60-120 px on.
_VILLAGER_CLICK_DELAY = 0.8


def _still_villagers() -> frozenset[str]:
    """Track IDs whose box would move less than half its width before a click lands.

    The speed comes from the capture before, at the same camera position. A
    villager seen only once is not known to be still.
    """
    earlier = {entity.get("id"): entity for entity in _earlier_entities}
    still: set[str] = set()
    for entity in _detected_entities:
        identifier = entity.get("id")
        before = earlier.get(identifier)
        box = _box_of(entity)
        if not isinstance(identifier, str) or before is None or box is None:
            continue
        speed = _speed_between(before, entity)
        if speed is not None and speed * _VILLAGER_CLICK_DELAY <= (box[2] - box[0]) / 2:
            still.add(identifier)
    return frozenset(still)


def _speed_between(before: Mapping[str, object], after: Mapping[str, object]) -> float | None:
    """Pixels per second between two sightings of one track, if the camera stayed put."""
    start, end = before.get("captured_at"), after.get("captured_at")
    first, second = _box_of(before), _box_of(after)
    if (
        before.get("camera_revision") != after.get("camera_revision")
        or not isinstance(start, (int, float))
        or not isinstance(end, (int, float))
        or end <= start
        or first is None
        or second is None
    ):
        return None
    moved = math.dist(
        ((first[0] + first[2]) / 2, (first[1] + first[3]) / 2),
        ((second[0] + second[2]) / 2, (second[1] + second[3]) / 2),
    )
    return moved / (end - start)


class _VillagerCandidate(NamedTuple):
    """A boxed villager a click can reach."""

    clear: bool  # No other object overlaps its click point.
    spare: bool  # It gathers nothing that is short.
    still: bool  # It was not walking in the capture before.
    way: float  # How far it is from where it is needed; 0 where that doesn't matter.
    confidence: float
    identifier: str
    center: tuple[int, int]

    def preference(self) -> tuple[bool, bool, bool, float, float]:
        return (self.clear, self.spare, self.still, -self.way, self.confidence)


@dataclass(frozen=True, slots=True)
class _VillagerBox:
    """A villager detection of this camera position with every field a click needs."""

    identifier: str
    confidence: float
    center: tuple[int, int]
    bbox: tuple[float, float, float, float]

    @property
    def feet(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2, self.bbox[3])

    @property
    def centred(self) -> bool:
        """Whether its center lies in its box, edges included."""
        x, y = self.center
        x0, y0, x1, y1 = self.bbox
        return x0 <= x <= x1 and y0 <= y <= y1


def _villager_box(entity: Mapping[str, object]) -> _VillagerBox | None:
    """`entity` as a sure villager box of the current camera position, or None."""
    identifier = entity.get("id")
    confidence = entity.get("confidence")
    center = entity.get("center")
    bbox = entity.get("bbox")
    if (
        entity.get("class") != "villager"
        or entity.get("raw_class_name", "villager") != "villager"
        or entity.get("camera_revision", current_ledger().camera_revision)
        != current_ledger().camera_revision
        or not isinstance(identifier, str)
        or not identifier
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or confidence < _MIN_BUILDER_CONFIDENCE
        or not isinstance(center, (tuple, list))
        or len(center) != 2
        or not isinstance(bbox, (tuple, list))
        or len(bbox) != 4
        or not all(isinstance(value, (int, float)) for value in (*center, *bbox))
    ):
        return None
    return _VillagerBox(
        identifier,
        float(confidence),
        (int(center[0]), int(center[1])),
        (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
    )


def _gatherers_of_what_is_short() -> frozenset[str]:
    """The villagers in view that gather a resource more of them should gather. On 2026-12-31
    each new farm was built by the farmer of another one, and the food workers stayed at 8."""
    short = current_ledger().short_resources
    jobs = infer_jobs(list(_detected_entities))
    return frozenset(villager for villager, job in jobs.items() if job in short)


def _verified_villager_target(
    job: ResourceKind | None = None,
    missed: Collection[str] = (),
    needed_at: tuple[int, int] | None = None,
) -> tuple[str, tuple[int, int]] | None:
    """Bind the strongest boxed villager a click can reach, never a class guess.

    With a `job`, only a villager standing by that resource (`villager_roles.workers_of`).
    None of those a click already `missed`.

    One with a click point clear of other objects is preferred (`targeting.click_point`):
    live, clicks meant for villagers selected the Town Center, a cow and, 28 times
    in game 13, a spearman. A covered one is still used when it is the only choice,
    and one under a HUD panel never. Among those, one that gathers nothing that is short
    is preferred, then one standing still to one walking out from under the click, and
    then the nearest one to the place it is `needed_at`.

    One standing at the agent's unfinished foundation is building it, and is left there.
    One that is shut in is no use anywhere.
    """
    if not _fresh_spatial_cache():
        return None
    still = _still_villagers()
    scene = snapshot_entities(_detected_entities)
    layout = _layout()
    builders_ground = _builders_ground()
    workers = None if job is None else workers_of(list(_detected_entities), job)
    kept_at_work = _gatherers_of_what_is_short()
    at_foundations = 0
    candidates: list[_VillagerCandidate] = []
    for entity, snapshot in zip(_detected_entities, scene, strict=True):
        box = _villager_box(entity)
        if box is None or box.identifier in missed:
            continue
        if workers is not None and box.identifier not in workers:
            continue
        if any(ground.contains(box.feet) for ground in builders_ground):
            at_foundations += 1
            continue
        if not box.centred or _is_shut_in(box.feet):
            continue
        found = click_point(snapshot, scene, layout)
        if found is not None:
            candidates.append(
                _VillagerCandidate(
                    clear=found.clear,
                    spare=box.identifier not in kept_at_work,
                    still=box.identifier in still,
                    way=0.0 if needed_at is None else math.dist(box.feet, needed_at),
                    confidence=box.confidence,
                    identifier=box.identifier,
                    center=box.center,
                )
            )
    if not candidates:
        return None
    chosen = max(candidates, key=_VillagerCandidate.preference)
    log.info(
        "villager_target_chosen",
        job=job,
        target_id=chosen.identifier,
        clear=chosen.clear,
        spare=chosen.spare,
        still=chosen.still,
        still_candidates=sum(candidate.still for candidate in candidates),
        candidates=len(candidates),
        at_foundations=at_foundations,
    )
    return chosen.identifier, chosen.center


def _builders_ground() -> list[Rect]:
    """Where builders stand at the agent's unfinished foundations, in this view.

    A foundation's ground and one tile around it. A builder clicked away leaves its
    foundation unbuilt: in game 14 the mining camp's builder was picked for a farm
    10 s after placing it, and research at the camp then failed 17 times. Foundations
    are found from the Town Center, so none are known without it in view.
    """
    home = _resolve_target_class("town_center")
    if home is None:
        return []
    tile = _tile_width()
    return [
        Rect(
            *_footprint(manned.building)
            .around(tile)
            .box_at((home[0] + manned.offset[0], home[1] + manned.offset[1]))
        )
        for manned in _manned_grounds(current_ledger())
        if not _could_be_built(manned.building, manned.since)
    ]


class _MannedGround(NamedTuple):
    """A foundation a builder was sent to, from the Town Center, and when."""

    building: str
    offset: tuple[int, int]
    since: float | None


def _manned_grounds(ledger: ActionLedger) -> list[_MannedGround]:
    """The foundations with a builder since their placement, or since a later look at them."""
    placed = [
        _MannedGround(placement.building_class, placement.home_offset, placement.noted_at)
        for placement in (*ledger.pending_placements, *ledger.foundations)
        if placement.home_offset is not None
    ]
    resumed = [
        _MannedGround(site.building, site.offset, site.crew_sent_at)
        for site in ledger.worksites.manned()
        if site.offset is not None
    ]
    return [*placed, *resumed]


def _to_int(value: object) -> int:
    """Narrow an action-dict value (typed `object`) to int.

    Action dicts come from LLM output via `dict[str, object]` — the runtime
    values are always int / float / str-of-digits at integer call sites,
    but pyright can't prove that without an explicit narrowing.
    """
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"Expected int-coercible value, got {type(value).__name__}")


def _spatial_rejection(action_dict: Mapping[str, object]) -> str | None:
    """Why the detections can't back this click, or None if they can."""
    if not current_ledger().spatial_valid:
        return "spatial observation invalid after camera movement; refresh required"
    if not _fresh_spatial_cache(static_target=_static_click(action_dict)):
        return "spatial observation is too old for a dependent click"
    return None


async def _previewed_placement(
    action_dict: Mapping[str, object], capture: PreviewCapture
) -> tuple[str, tuple[int, int] | None]:
    """The first candidate spot the game's placement preview accepts.

    Nothing is clicked here: the caller clicks the spot this returns.
    """
    if rejection := _spatial_rejection(action_dict):
        return (rejection, None)
    key = str(action_dict.get("building_key", ""))
    menu = str(action_dict.get("menu") or ECON_MENU)
    name = building_class(menu, key) or key
    ground = placement_ground(key, menu=menu)
    if not ground.points:
        _note_no_room()
        return (f"no visible resource or ground for the {name}", None)
    # The game draws no preview with the cursor over the selection panel.
    without = await _capture_hovering(_layout().selection_panel_point, capture)
    smooth = smooth_ground_first(without, ground.points, _plot(name))
    candidates = spread(smooth, ground.spacing, _PREVIEW_HOVER_LIMIT)
    if not candidates:
        return (f"only water in view for the {name}", None)
    hover = await _hover_candidates(candidates, _footprint(name), without, capture)
    _remember_red_previews(hover.red)
    if hover.accepted is not None:
        log.info(
            "placement_preview_accepted", building=name, point=hover.accepted, tried=hover.tried
        )
        _note_room()
        return ("", hover.accepted)
    if not hover.any_drawn:
        # Live, three markets were clicked with no market on the cursor and refused.
        log.warning("placement_preview_missing", building=name, tried=hover.tried)
        return (f"no {name} on the cursor: its build key didn't take", None)
    log.warning("placement_preview_refused_all", building=name, tried=hover.tried)
    _note_no_room()
    return (
        f"no valid ground in view for the {name}: the preview was red at {hover.tried} spots",
        None,
    )


def _note_room() -> None:
    """Note that the mine the building goes to has room for it, if it goes to one."""
    ledger = current_ledger()
    if ledger.building_at is not None:
        ledger.base_watch.sites.note_find(ledger.building_at)


def _note_no_room() -> None:
    """Note a look in vain at the mine the building was for, if it was for one: a mine
    without room for a camp is as good as empty, so the next one gets its turn."""
    ledger = current_ledger()
    if ledger.building_at is not None:
        ledger.base_watch.sites.note_fruitless_look(ledger.building_at, _now())


@dataclass(frozen=True, slots=True)
class _Hover:
    """What hovering the candidates showed."""

    accepted: tuple[int, int] | None
    tried: int
    any_drawn: bool
    red: tuple[tuple[int, int], ...]


async def _hover_candidates(
    candidates: Sequence[tuple[int, int]],
    footprint: "_Footprint",
    without: np.ndarray,
    capture: PreviewCapture,
) -> _Hover:
    """Hover each candidate in turn until the game draws an accepting preview.

    `without` is the frame to compare with, which shows no preview. A spot counts only
    where a preview appeared: with nothing on the cursor no spot is ever red, so "not
    red" alone proves nothing.
    """
    size = _window_size()
    any_drawn = False
    red: list[tuple[int, int]] = []
    for tried, point in enumerate(candidates, start=1):
        with_preview = await _capture_hovering(point, capture)
        reading = read_preview(without, with_preview, footprint.preview_region(point, size))
        log.debug(
            "placement_preview_hover",
            point=point,
            accepted=reading.accepted,
            red=round(reading.red, 4),
            changed=round(reading.changed, 3),
        )
        any_drawn = any_drawn or reading.drawn
        if reading.accepted:
            return _Hover(point, tried, any_drawn, tuple(red))
        if reading.drawn:
            red.append(point)
    return _Hover(None, len(candidates), any_drawn, tuple(red))


async def _capture_hovering(point: tuple[int, int], capture: PreviewCapture) -> np.ndarray:
    """A frame drawn after the cursor moved to `point` and the game redrew."""
    pyautogui.moveTo(*_translate(*point))
    return await capture(time.monotonic() + _PREVIEW_SETTLE_SECONDS)


def _resolve_coords(action_dict: dict[str, object]) -> tuple[str, tuple[int, int] | None]:
    """Resolve action coordinates from auto_placement, targets, or x/y fields.

    Returns (error_detail, coords). error_detail is non-empty on failure.
    auto_placement resolves NOW — against the entity cache as it is at click
    time, after any camera move earlier in the sequence (run 8, F-33).
    """
    if rejection := _spatial_rejection(action_dict):
        return (rejection, None)
    if action_dict.get("auto_placement"):
        key = str(action_dict.get("building_key", ""))
        menu = str(action_dict.get("menu") or ECON_MENU)
        placement = default_build_placement(key, menu=menu)
        if placement is None:
            # A camp's resource left the frame after the pre-flight gate, or no
            # ground in view fits the building. The trailing `h` press in
            # build_menu_steps still clears the open menu.
            name = building_class(menu, key) or key
            return (f"no visible resource or clear ground for the {name}", None)
        return ("", placement)

    target_id = action_dict.get("target_id")
    if target_id:
        bound_revision = action_dict.get("spatial_revision")
        if bound_revision is not None and bound_revision != current_ledger().input_revision:
            return ("target observation crossed another input", None)
        bound_camera = action_dict.get("target_camera_revision")
        if bound_camera is not None and bound_camera != current_ledger().camera_revision:
            return ("target observation crossed a camera change", None)
        bound_capture = action_dict.get("target_capture_id")
        expected_class = action_dict.get("expected_class")
        expected_coords = action_dict.get("expected_coords")
        for entity in _detected_entities:
            if entity.get("id") != target_id:
                continue
            if bound_capture is not None and entity.get("capture_id") != bound_capture:
                return ("target was replaced by a newer capture; prepare again", None)
            if bound_camera is not None and entity.get("camera_revision") != bound_camera:
                return ("target camera revision no longer matches", None)
            if expected_class is not None and entity.get("class") != expected_class:
                return ("target class changed after selection", None)
            if expected_class is not None and entity.get("raw_class_name") not in (
                None,
                expected_class,
            ):
                return ("target class is supported only by visual history", None)
            if entity.get("bbox") is None:
                return ("target has no fresh detected bounding box", None)
            center = entity.get("center")
            if not isinstance(center, (list, tuple)) or len(center) != 2:
                return ("target no longer has a valid center", None)
            coords = (int(center[0]), int(center[1]))
            if expected_coords is not None:
                if not isinstance(expected_coords, (list, tuple)) or len(expected_coords) != 2:
                    return ("invalid bound target coordinates", None)
                if (int(expected_coords[0]), int(expected_coords[1])) != coords:
                    return ("target moved after binding", None)
            scene = snapshot_entities(_detected_entities)
            found = click_point(snapshot_entity(entity), scene, _layout())
            if found is None:
                return ("the target is under the HUD, not on the map", None)
            return ("", found.point)
        log.warning("target_id_not_found", target_id=target_id)
        return (f"target_id '{target_id}' not found in detected entities", None)

    target_class = action_dict.get("target_class")
    if target_class:
        coords = _resolve_target_class(str(target_class))
        if coords is None:
            log.warning("target_class_not_found", target_class=target_class)
            return (f"target_class '{target_class}' not found in detected entities", None)
        return ("", coords)

    x, y = action_dict.get("x"), action_dict.get("y")
    if x is not None and y is not None:
        ix, iy = _to_int(x), _to_int(y)
        if ix == 0 and iy == 0:
            log.warning("placeholder_coords_rejected")
            return ("(0, 0) placeholder coordinates rejected", None)
        return ("", (ix, iy))

    return ("no coordinates, target_id, or target_class provided", None)


def _selection_rejection(expected: str) -> str | None:
    """A navigation key is not proof that the intended command panel opened."""
    ledger = current_ledger()
    if ledger.selected_unit == expected and ledger.selected_at_revision == ledger.input_revision:
        return None
    return (
        f"{expected} selection unverified "
        f"(observed={ledger.selected_unit!r}, revision={ledger.selected_at_revision}, "
        f"input_revision={ledger.input_revision})"
    )


def _check_building_selected(building: str) -> str | None:
    """Why `building` isn't selected after its "go to" key, or None. Either answer is
    also noted as evidence of whether it still stands."""
    current_ledger().weigh_selection(building)
    return _selection_rejection(building)


async def _refresh_after_input(action: str, operation_id: int) -> ActionResult:
    """Capture a post-input HUD reading while the caller still owns input."""
    if await _selection_refresh():
        return ActionResult(True, "post-input HUD captured")
    log.warning("post_input_refresh_failed", action=action, action_id=operation_id)
    return ActionResult(False, "post-input HUD refresh unavailable; operation remains pending")


def can_resolve(action_dict: dict[str, object]) -> bool:
    """Whether a targeted action still resolves against the current entity cache.

    Non-targeted actions (press / scroll / wait / detect) carry no target and
    always pass; targeted ones pass only while their entity is still detected.
    Used by the S6 pipeline to drop committed actions gone stale (RTC).
    """
    if not (action_dict.get("target_id") or action_dict.get("target_class")):
        return True
    error, _coords = _resolve_coords(action_dict)
    return not error


def _translate(x: int, y: int) -> tuple[int, int]:
    """Translate screenshot-relative coords to screen-absolute input units."""
    return to_input_point(x, y, _window_offset[0], _window_offset[1], _input_scale)


# ---------------------------------------------------------------------------
# macOS input
# ---------------------------------------------------------------------------

# The button is held this long, so the game sees a press and a release, not one instant.
MAC_CLICK_HOLD_S = 0.04
# Zoom goes as separate one-step scroll events, so each one counts as one zoom step.
MAC_SCROLL_GAP_S = 0.03
# Enough one-step zoom-outs to reach full zoom-out from any zoom.
MAC_FULL_ZOOM_OUT_STEPS = 30
# The scroll direction that zooms in. Flip it if the probe's zoom ladder runs backwards.
MAC_ZOOM_IN_DIRECTION = 1
GAME_NOT_IN_FRONT = "the game is not the front window, so no input was sent"
MAC_ZOOM_FIXED = "zoom is fixed on macOS so the detector always sees one scale; scroll is disabled"

_MAC_MODIFIER_NAMES: dict[str, str] = {
    "cmd": "command",
    "control": "ctrl",
    "alt": "option",
    "opt": "option",
}
# macOS shortcuts that quit, hide or leave the game. A chord containing one is refused.
_MAC_BLOCKED_CHORDS: tuple[frozenset[str], ...] = tuple(
    frozenset(chord)
    for chord in (
        {"command", "q"},
        {"command", "w"},
        {"command", "h"},
        {"command", "m"},
        {"command", "tab"},
        {"command", "space"},
        {"command", "option", "escape"},
        {"ctrl", "command", "f"},
        {"ctrl", "command", "q"},
        {"ctrl", "up"},
        {"ctrl", "down"},
        {"ctrl", "left"},
        {"ctrl", "right"},
        {"ctrl", "space"},
    )
)
_MAC_BLOCKED_KEYS: frozenset[str] = frozenset({"f11"})  # Show Desktop.


def set_command_button(button: Literal["left", "right"]) -> None:
    """The button that orders units: right by default, left in the Mac game's default."""
    global _command_button
    _command_button = button


def set_modifier_map(pairs: Iterable[tuple[str, str]]) -> None:
    """Map the catalog's modifiers to the Mac game's, e.g. ("ctrl", "command")."""
    global _modifier_map
    _modifier_map = dict(pairs)


def _mac_chord(modifiers: Sequence[str], key: str) -> tuple[list[str], str | None]:
    """The Mac modifiers for a press, and a refusal if the chord is a system shortcut."""
    names = [_MAC_MODIFIER_NAMES.get(name.lower(), name.lower()) for name in modifiers]
    mapped = [_modifier_map.get(name, name) for name in names]
    chord = frozenset([*mapped, key.lower()])
    if key.lower() in _MAC_BLOCKED_KEYS or any(blocked <= chord for blocked in _MAC_BLOCKED_CHORDS):
        return mapped, f"{'+'.join([*mapped, key])} is a macOS system shortcut, so it was not sent"
    return mapped, None


async def _mouse_click(x: int, y: int, button: Literal["left", "right"]) -> None:
    if _platform != "macos":
        if button == "left":
            pyautogui.click(x, y)
        else:
            pyautogui.rightClick(x, y)
        return
    pyautogui.mouseDown(x, y, button=button)
    try:
        await asyncio.sleep(MAC_CLICK_HOLD_S)
    finally:
        pyautogui.mouseUp(x, y, button=button)  # Never leave the button held.


def _refresh_input_geometry() -> tuple[int, int, int, int] | None:
    """Read the window's offset, scale and platform once before an input."""
    global _window_offset, _input_scale, _platform
    rect = get_game_window_rect()
    if rect:
        _window_offset = (rect[0], rect[1])
    _input_scale = get_input_scale()
    _platform = game_platform()
    return rect


def _withheld_input() -> ActionResult | None:
    """On macOS, input goes only to the game in front. Cmd+Tab away to stop the agent."""
    if _platform == "macos" and not game_in_front():
        log.warning("input_withheld", reason="game_not_in_front")
        return ActionResult(False, GAME_NOT_IN_FRONT)
    return None


async def set_absolute_zoom(zoom_steps: int) -> ActionResult:
    """macOS: zoom all the way out, then `zoom_steps` in, so every game starts at one zoom.

    The detector was trained at one scale. A relative zoom from wherever the last game
    ended would give it a different one.
    """
    rect = _refresh_input_geometry()
    if withheld := _withheld_input():
        return withheld
    if rect is None:
        return ActionResult(False, "game window not found")
    width, height = _size_of(rect)
    pyautogui.moveTo(*_translate(width // 2, height // 2))  # Scroll over the map, not the HUD.
    current_ledger().note_camera_input()
    current_ledger().spatial_valid = False
    for direction, steps in (
        (-MAC_ZOOM_IN_DIRECTION, MAC_FULL_ZOOM_OUT_STEPS),
        (MAC_ZOOM_IN_DIRECTION, zoom_steps),
    ):
        for _ in range(steps):
            if withheld := _withheld_input():
                return withheld
            pyautogui.scroll(direction)
            await asyncio.sleep(MAC_SCROLL_GAP_S)
    log.info("zoom_set", zoom_out_steps=MAC_FULL_ZOOM_OUT_STEPS, zoom_in_steps=zoom_steps)
    return ActionResult(True, "ok")


# ---------------------------------------------------------------------------
# Per-type action handlers
# ---------------------------------------------------------------------------

BUILD_PLACEMENT_KEYWORDS = ("place", "build")
# Hotkeys that select and re-center the camera. Coordinates computed before one
# of these no longer point at the same terrain (run 8, F-33). They spend nothing.
CAMERA_KEYS: frozenset[str] = frozenset({"h", ".", ","})
STALE_COORDS_DETAIL = (
    "raw x/y coordinates go stale once the camera moves (a '.'/'h'/',' press "
    "re-centers the view) — use target_class or target_id instead"
)
RESCAN_SETTLE_DELAY = 0.3
DEFAULT_WAIT_MS = 100

# Ring geometry for picking open build ground around the town centre. The base
# clusters on the TC, so the emptiest ring point is almost always valid ground.
BUILD_RING_RADII: tuple[int, ...] = (280, 400, 520, 640)
# Ring for a drop-off camp, measured from the RESOURCE. It has to land adjacent,
# so these hug far tighter than the TC ring above (a tile is ~130px at the
# deployment capture size).
RESOURCE_RING_RADII: tuple[int, ...] = (150, 210, 270)
BUILD_RING_DIRECTIONS: int = 8
BUILD_CLUTTER_RADIUS: int = 160  # entities within this of a candidate = clutter
# Footprint edges in tiles. A building's ground is scaled from the Town Center's
# detected width (4 tiles), so it follows the zoom. Live, 7 farms were refused in
# two minutes: their centres were clear, but a 3x3 farm overlapped the mill.
_FOOTPRINT_TILES: dict[str, int] = {
    "town_center": 4,
    "house": 2,
    "mill": 2,
    "lumber_camp": 2,
    "mining_camp": 2,
    "farm": 3,
    "barracks": 3,
    "archery_range": 3,
    "stable": 3,
    "blacksmith": 3,
    "monastery": 3,
    "market": 4,
    "university": 4,
    "siege_workshop": 4,
    "castle": 4,
    "tower": 1,
}
_DEFAULT_FOOTPRINT_TILES = 3
_FARM_CLASS = "farm"
# Buildings whose placement preview is only their footprint's outline.
_OUTLINE_PREVIEWS = frozenset({_FARM_CLASS})
_TOWN_CENTER_TILES = _FOOTPRINT_TILES["town_center"]
_MIN_GROUND_STEP = 24  # Frame pixels between points of the open-ground search.
_GROUND_STEP_SHARE = 0.5  # That distance as a share of the building's half height.
# In build mode the game draws the tiles, and the detector takes grass for a farm. The real
# ones of 2026-12-28 had 0.87 or more, and the others 0.76 or less.
_SURE_FARM = 0.8
# A map tile is half as tall as it is wide.
_TILE_ASPECT = 0.5
# Spots hovered before giving up on a placement, and how long after a cursor move
# the preview is read: a hover costs one capture, against 6 s for a refused click.
_PREVIEW_HOVER_LIMIT = 8
_PREVIEW_SETTLE_SECONDS = 0.15


@dataclass(frozen=True, slots=True)
class _Footprint:
    """A building's ground around its placement point, in frame pixels."""

    half_width: float
    half_height: float
    preview: PreviewKind = PreviewKind.SPRITE

    def preview_region(self, point: tuple[int, int], size: tuple[int, int]) -> PreviewRegion:
        """Where the game draws this building's preview when the cursor is at `point`."""
        return PreviewRegion.around(point, self.half_width, self.half_height, size, self.preview)

    def box_at(self, point: tuple[float, float]) -> Box:
        """The ground this building covers when placed at `point`."""
        x, y = point
        return (
            x - self.half_width,
            y - self.half_height,
            x + self.half_width,
            y + self.half_height,
        )

    @property
    def meets(self) -> Meets:
        """How this building meets an obstacle: a flat one fits beside another slanted
        ground whose box it overlaps."""
        return diamonds_meet if self.preview is PreviewKind.OUTLINE else boxes_meet

    def overlaps_any(self, point: tuple[int, int], boxes: list[Box]) -> bool:
        """Whether this building at `point` meets the ground of any of `boxes`."""
        ground = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        at = np.asarray([point], dtype=np.int64)
        met = self.meets(at, self.half_width, self.half_height, ground)
        return int(np.count_nonzero(met)) > 0

    def around(self, margin: float) -> Self:
        """This ground grown by `margin` pixels to the left and right, and by the
        tile-shaped share of it above and below."""
        return replace(
            self,
            half_width=self.half_width + margin,
            half_height=self.half_height + margin * _TILE_ASPECT,
        )


# After this many failed placements in a row another side of the base is tried. The sides
# are offsets from the base on the minimap, at the reference height: about half a view.
_FAILURES_BEFORE_ANOTHER_SIDE = 2
# The Town Center is this close to the middle of the view that its key shows. On 11 recorded
# pictures it was 0.9 to 2.0 tiles from it.
_MIDDLE_TILES = 3
_BASE_SIDES: tuple[tuple[int, int], ...] = ((30, 0), (-30, 0), (0, 15), (0, -15))

_BLOCKED_CLUTTER = 10  # A candidate inside an entity's box counts as this much clutter.

# Drop-off camps are worthless away from their resource, so they anchor on it
# instead of the town centre. A key absent here keeps the TC anchor.
_BUILD_ANCHOR_CLASSES: dict[str, frozenset[str]] = {
    "r": CLASSES_BY_KIND["wood"],  # lumber camp → tree
    "e": CLASSES_BY_KIND["gold"] | CLASSES_BY_KIND["stone"],  # mining camp → either mine
    "w": frozenset({"berry_bush"}),  # mill → berries
}
# The mill is the only anchored building that still places without its resource:
# it is also the farm unlock and a Feudal prerequisite, and run 12 (F-41) starved
# because only the LLM ever built one.
_ANCHOR_OPTIONAL_KEYS: frozenset[str] = frozenset({"w"})
# Derived, so a newly anchored building waits for its resource by default.
_RESOURCE_REQUIRED_KEYS: frozenset[str] = frozenset(_BUILD_ANCHOR_CLASSES) - _ANCHOR_OPTIONAL_KEYS

# Building classes that can serve as build-gate evidence (see
# record_confirmed_buildings) — every building the agent itself can place.
# Menu-wide, not econ-only: a barracks that cannot become evidence can never
# count toward the Castle Age's two-building requirement.
GATE_BUILDING_CLASSES: frozenset[str] = frozenset(
    cls for menu in _MENU_BUILDINGS.values() for cls in menu.values()
)

# The econ menu's costs by key — the shape the reactive rules' `cost` blocks and
# their drift test read.
_BUILD_WOOD_COST: dict[str, int] = {
    key: BUILDINGS[(ECON_MENU, key)].price("wood") for key in _MENU_BUILDINGS[ECON_MENU]
}

# Menu entries that only exist once a prerequisite building is COMPLETED.
# CRITICAL (user-observed, runs 6-7): without a mill the econ menu re-flows and
# the `A` slot is the OUTPOST — pressing it doesn't no-op, it BUILDS A TOWER.
# This gate is therefore a safety gate, not just an efficiency gate.
_BUILD_PREREQ_CLASS: dict[tuple[str, str], frozenset[str]] = {
    binding: spec.requires for binding, spec in BUILDINGS.items() if spec.requires
}

# Built one at a time: a second order of these waits until the first one stands or is
# given up, so the settlement lag can't slip a double through (run 3 bought two mills).
_COUNTED_BUILDING_CLASSES: frozenset[str] = frozenset(
    spec.subject for spec in BUILDINGS.values() if spec.counted
)

# Module-level cumulative retry telemetry (resets per process / per game).
# Surfaced via build_placement_retry log lines so the user can grep
# `total_count`/`total_seconds` to see how much turn budget got eaten by
# failed placements.

# Fallback screen size (retina capture) when the window rect is unavailable.
_DEFAULT_SCREEN: tuple[int, int] = (3024, 1672)
# Any real game window is far larger than this; values below it mean the rect is
# bogus (e.g. the MagicMock pyautogui/pygetwindow shim under headless CI, whose
# int() coerces to 1 rather than raising).
_MIN_WINDOW_DIM: int = 320


def _window_size() -> tuple[int, int]:
    """(width, height) of the game window, or ``_DEFAULT_SCREEN`` when unavailable."""
    return _size_of(get_game_window_rect())


def _size_of(rect: tuple[int, int, int, int] | None) -> tuple[int, int]:
    """(width, height) of a window rect, or ``_DEFAULT_SCREEN`` when unavailable.

    Defensive against ``get_game_window_rect`` returning ``None`` or a malformed
    rect whose dimensions are absent, non-numeric, or implausibly small.
    """
    if rect is not None:
        try:
            width, height = int(rect[2]), int(rect[3])
            if width >= _MIN_WINDOW_DIM and height >= _MIN_WINDOW_DIM:
                return width, height
        except (TypeError, ValueError, IndexError):
            pass
    return _DEFAULT_SCREEN


def _layout() -> HudLayout:
    """The HUD panels of the game window, and the map they leave uncovered."""
    return hud_layout_for(*_window_size())


def _footprint_on_map(
    point: tuple[int, int], footprint: _Footprint | None, layout: HudLayout
) -> bool:
    """Whether a building at `point` would lie on uncovered map, where its preview shows.

    Without a footprint only the point itself is judged. The caller gives the layout:
    it asks the system for the window, 14 ms each time, and a search has 800 points.
    """
    if footprint is None:
        return layout.on_map(point)
    return layout.clear_of_panels(Rect(*footprint.box_at(point)))


def _clutter_score(point: tuple[int, int]) -> int:
    """Number of detected entities within BUILD_CLUTTER_RADIUS of `point`.

    Lower = emptier ground = more likely a valid building spot. Counting the
    resource itself is deliberate: on a camp's tight ring it makes the emptiest
    candidate the open ground at the forest's edge.

    Distance is to an entity's box (zero inside it), not its centre: the detector
    draws a forest as one large "tree" box whose centre can be hundreds of pixels
    from its edge, and live a house was placed inside such a forest and refused.
    A point inside a box is blocked ground, so it outweighs any amount of nearby
    clutter (_BLOCKED_CLUTTER).
    """
    px, py = point
    r2 = BUILD_CLUTTER_RADIUS * BUILD_CLUTTER_RADIUS
    score = 0
    for entity in _detected_entities:
        bbox = entity.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x0, y0, x1, y1 = (float(value) for value in bbox)
            dx = max(x0 - px, 0.0, px - x1)
            dy = max(y0 - py, 0.0, py - y1)
        elif (center := entity.get("center")) and isinstance(center, (list, tuple)):
            dx, dy = px - float(center[0]), py - float(center[1])
        else:
            continue
        if dx == 0.0 and dy == 0.0:
            score += _BLOCKED_CLUTTER
        elif dx * dx + dy * dy <= r2:
            score += 1
    return score


_UNEXPLORED_BRIGHTNESS = 70.0  # Mean luma of the ground around a candidate, 0-255.
_GROUND_PATCH = (120, 80)  # Frame pixels measured around a candidate.
_LUMA_SHRINK = 4  # The frame is decoded at a quarter size: a patch mean needs no more.


@dataclass(frozen=True, slots=True)
class _Luma:
    pixels: np.ndarray  # Luma, 0-255, at reduced size.
    width: int
    height: int
    scale: float  # Frame pixels per luma pixel.


def _ground_luma_image() -> _Luma | None:
    """The ground frame's luma at reduced size, decoded once per frame."""
    global _ground_luma
    frame = _ground_frame
    if not frame:
        return None
    if _ground_luma is not None and _ground_luma[0] is frame:
        return _ground_luma[1]
    try:
        with Image.open(io.BytesIO(frame)) as image:
            full_width = image.width
            image.draft("L", (image.width // _LUMA_SHRINK, image.height // _LUMA_SHRINK))
            gray = image.convert("L")
            luma = _Luma(
                np.asarray(gray, dtype=np.float32), gray.width, gray.height, full_width / gray.width
            )
    except (OSError, ValueError) as error:
        log.warning("ground_frame_unreadable", error=str(error))
        return None
    _ground_luma = (frame, luma)
    return luma


def _explored(point: tuple[int, int]) -> bool:
    """Whether the ground around `point` is explored, judged by its brightness.

    Unexplored map is black, and the game refuses a building there; detections
    can't show it, since black ground holds no objects. Live, a mill was placed
    in black ground (patch mean 45) and refused. Measured patch means: unexplored
    21-49, explored but fogged 86-118, in sight 122-141. Without a frame every
    point counts as explored.
    """
    luma = _ground_luma_image()
    if luma is None:
        return True
    half_w, half_h = _GROUND_PATCH[0] / 2 / luma.scale, _GROUND_PATCH[1] / 2 / luma.scale
    x, y = point[0] / luma.scale, point[1] / luma.scale
    x0, x1 = max(0, int(x - half_w)), min(luma.width, int(x + half_w) + 1)
    y0, y1 = max(0, int(y - half_h)), min(luma.height, int(y + half_h) + 1)
    if x0 >= x1 or y0 >= y1:
        return True
    patch: np.ndarray = luma.pixels[y0:y1, x0:x1]
    return float(np.mean(patch)) >= _UNEXPLORED_BRIGHTNESS


def _open_ground_candidates(
    anchor: tuple[int, int],
    radii: tuple[int, ...] = BUILD_RING_RADII,
    footprint: _Footprint | None = None,
) -> list[tuple[int, int]]:
    """Explored ring points around `anchor` in the play area, emptiest-first.

    With a `footprint`, a point whose ground overlaps a building, tree or mine
    ranks below every clear one; units walk out of the way, so they never block.
    Without one, only the point itself is judged.
    """
    ax, ay = anchor
    layout = _layout()
    candidates: list[tuple[int, int]] = []
    for radius in radii:
        for i in range(BUILD_RING_DIRECTIONS):
            angle = 2.0 * math.pi * i / BUILD_RING_DIRECTIONS
            point = (int(ax + radius * math.cos(angle)), int(ay + radius * math.sin(angle)))
            # A footprint reaching under the HUD hides its preview there.
            if _footprint_on_map(point, footprint, layout) and _explored(point):
                candidates.append(point)
    home = _refusal_home()
    candidates.sort(
        key=lambda point: (
            _near_refused(point, home),
            _footprint_blocked(point, footprint),
            _clutter_score(point),
        )
    )
    return candidates


def _footprint(building: str | None) -> _Footprint:
    """`building`'s ground diamond, scaled from the Town Center's width."""
    tiles = _FOOTPRINT_TILES.get(building or "", _DEFAULT_FOOTPRINT_TILES)
    width = _town_center_width() * tiles / _TOWN_CENTER_TILES
    preview = PreviewKind.OUTLINE if building in _OUTLINE_PREVIEWS else PreviewKind.SPRITE
    return _Footprint(width / 2, width / 2 * _TILE_ASPECT, preview)


def _plot(building: str) -> Plot:
    """The ground `building` takes, in tiles."""
    return Plot(_FOOTPRINT_TILES.get(building, _DEFAULT_FOOTPRINT_TILES), _tile_width())


def _tile_width() -> float:
    """How wide a map tile is on the screen."""
    return _town_center_width() / _TOWN_CENTER_TILES


def _town_center_width() -> float:
    """The detected Town Center's width, or the reference share of the frame."""
    for entity in _detected_entities:
        box = _box_of(entity)
        if entity.get("class") == "town_center" and box is not None:
            return box[2] - box[0]
    width, _height = _window_size()
    return REFERENCE_TC_WIDTH * width


def _footprint_blocked(point: tuple[int, int], footprint: _Footprint | None) -> bool:
    """Whether a footprint centred on `point` overlaps a static object's box."""
    if footprint is None:
        return False
    return footprint.overlaps_any(point, _obstacle_boxes())


def _doubtful_farm(entity: Mapping[str, object]) -> bool:
    confidence = entity.get("confidence")
    return (
        entity.get("class") == _FARM_CLASS
        and isinstance(confidence, float)
        and confidence < _SURE_FARM
    )


def _obstacle_boxes() -> list[Box]:
    """The ground static objects in view cover, which a building can't overlap.

    An object seen without a box covers its own footprint around its centre.
    """
    boxes: list[Box] = []
    for entity in _detected_entities:
        cls = entity.get("class")
        if cls in MOBILE_CLASSES or not isinstance(cls, str) or _doubtful_farm(entity):
            continue
        box = _box_of(entity)
        center = entity.get("center")
        if box is None and isinstance(center, (list, tuple)) and len(center) == 2:
            box = _footprint(cls).box_at((float(center[0]), float(center[1])))
        if box is not None:
            boxes.append(box)
    return boxes


def _box_of(entity: Mapping[str, object]) -> tuple[float, float, float, float] | None:
    """An entity's (x0, y0, x1, y1) box, or None if it has no usable one."""
    bbox = entity.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if not all(isinstance(value, (int, float)) for value in bbox):
        return None
    x0, y0, x1, y1 = (float(value) for value in bbox)
    return (x0, y0, x1, y1)


def _home_anchor() -> tuple[int, int]:
    """The base's screen point: the detected town centre, else the view centre."""
    return _resolve_target_class("town_center") or _middle_of_view()


def _middle_of_view() -> tuple[int, int]:
    width, height = _window_size()
    return (width // 2, height // 2)


def _anchor_of(building: str | None) -> tuple[int, int]:
    """What a building goes up near: the base, or the middle of the view when that shows
    the side of the base it is to guard."""
    guards_a_side = building in DEFENSIVE_BUILDINGS and current_ledger().building_at is not None
    return _middle_of_view() if guards_a_side else _home_anchor()


def _resource_anchor(building_key: str) -> tuple[int, int] | None:
    """Center of the resource a drop-off camp should hug, or None if none is visible.

    Nearest to the town centre rather than to the camera, so a camp lands at the
    home forest instead of whichever tree the view happens to show. What another camp of
    the kind already serves is left out.
    """
    classes = _BUILD_ANCHOR_CLASSES.get(building_key)
    if classes is None:
        return None
    rule = _rule_in_view(building_class(ECON_MENU, building_key))
    entities: list[object] = [
        entity for entity in _detected_entities if rule is None or _allowed(entity, rule)
    ]
    center = nearest_center_of_classes(entities, classes, _home_anchor())
    return None if center is None else (int(center[0]), int(center[1]))


def _allowed(entity: Mapping[str, object], rule: PlacementRule) -> bool:
    """Whether `rule` lets a building stand at a detected thing."""
    center = entity.get("center")
    if not isinstance(center, (list, tuple)) or len(center) != 2:
        return False
    return rule.allows((int(center[0]), int(center[1])))


def default_build_placement(building_key: str, *, menu: str = ECON_MENU) -> tuple[int, int] | None:
    """Screenshot-relative point to start a placement, since the text-only model
    can't see open ground and the schema carries no coordinates.

    A drop-off camp takes the emptiest point on a tight ring around its resource;
    everything else takes the best clear spot of `placement_candidates`. None means
    the camp's resource is off screen, or no ground in view is clear, and the caller
    should skip the turn.
    """
    resource = _resource_anchor(building_key) if menu == ECON_MENU else None
    if resource is not None:
        candidates = _open_ground_candidates(resource, RESOURCE_RING_RADII)
        # The fallback puts the camp ON its mine, where nothing can be built —
        # a suspect for run 2026_08_22_1's 12 misses. Logged, not guessed at.
        point = candidates[0] if candidates else resource
        log.debug(
            "anchored_placement",
            building_key=building_key,
            anchor=resource,
            point=point,
            offset=round(math.dist(resource, point)),
            candidates=len(candidates),
        )
        return point
    footprint = _footprint(building_class(menu, building_key))
    home = _refusal_home()
    candidates = placement_candidates(building_key, menu=menu)
    return next((point for point in candidates if _clear_ground(point, footprint, home)), None)


@dataclass(frozen=True, slots=True)
class _PlacementGround:
    """The spots a building could go to, best first, and how far apart to try them."""

    points: list[tuple[int, int]]
    spacing: float = 0.0


def placement_candidates(building_key: str, *, menu: str = ECON_MENU) -> list[tuple[int, int]]:
    """The few spots to try first, as the detections alone rank them."""
    ground = placement_ground(building_key, menu=menu)
    if not ground.spacing:
        return ground.points
    return spread(ground.points, ground.spacing, _PREVIEW_HOVER_LIMIT)


def placement_ground(building_key: str, *, menu: str = ECON_MENU) -> _PlacementGround:
    """Spots worth hovering, best first, for the game's preview to judge.

    A drop-off camp hugs its resource. Anything else takes the free ground in view, to
    be tried in places apart from each other: the detections miss bushes, snow-covered
    trees and the edges of what they box, so the preview has the last word. Without free
    ground, the ring around the Town Center is tried.
    """
    resource = _resource_anchor(building_key) if menu == ECON_MENU else None
    if resource is not None:
        return _PlacementGround(_open_ground_candidates(resource, RESOURCE_RING_RADII))
    if menu == ECON_MENU and building_key in _RESOURCE_REQUIRED_KEYS:
        return _PlacementGround([])
    building = building_class(menu, building_key)
    anchor = _anchor_of(building)
    footprint = _footprint(building)
    rule = _rule_in_view(building)
    suited = _suited(building, _free_ground(anchor, footprint), rule)
    if suited or rule is not None:
        return _PlacementGround(suited, spacing=2 * footprint.half_width)
    return _PlacementGround(_open_ground_candidates(anchor, footprint=footprint))


def _suited(
    building: str | None, free: Sequence[tuple[int, int]], rule: PlacementRule | None
) -> list[tuple[int, int]]:
    """The free ground `building` may take, best first: where its rule allows it. Without
    a rule it may stand anywhere, but on the ground for farms last. One that shoots goes
    where it protects the most villagers at work."""
    if rule is not None:
        return [point for point in free if rule.allows(point)]
    entities: list[object] = list(_detected_entities)
    shoots = building in DEFENSIVE_BUILDINGS
    ranked = most_protected_first(free, entities, _tile_width()) if shoots else free
    return farm_ground_last(ranked, entities, _tile_width())


def _rule_in_view(building: str | None) -> PlacementRule | None:
    """What `building` must stand beside, or apart from. The first of a kind that keeps
    apart goes anywhere: other buildings wait for it."""
    if not needs_neighbour(building) and building not in current_ledger().buildings_confirmed:
        return None
    placed = ((name, _place_at(offset)) for name, offset in current_ledger().apart_places)
    remembered = [(name, place) for name, place in placed if place is not None]
    return placement_rule(building, list(_detected_entities), _tile_width(), remembered)


def _free_ground(anchor: tuple[int, int], footprint: _Footprint) -> list[tuple[int, int]]:
    """Explored ground anywhere in view where the footprint misses every static object.

    Ground the game refused lately is left out. Best first: see `free_spots`.
    """
    layout = _layout()
    ground = Ground(
        footprint.half_width,
        footprint.half_height,
        layout.map_bounds,
        step=max(int(footprint.half_height * _GROUND_STEP_SHARE), _MIN_GROUND_STEP),
    )
    home = _refusal_home()

    def allowed(point: tuple[int, int]) -> bool:
        return _footprint_on_map(point, footprint, layout) and _open_to_try(point, home)

    return free_spots(ground, _obstacle_boxes(), allowed, anchor, footprint.meets)


def _clear_ground(
    point: tuple[int, int], footprint: _Footprint, home: tuple[int, int] | None
) -> bool:
    """Ground open to try whose footprint misses every detected object."""
    return not _footprint_blocked(point, footprint) and _open_to_try(point, home)


def _open_to_try(point: tuple[int, int], home: tuple[int, int] | None) -> bool:
    """Explored ground the game hasn't refused lately."""
    return not _near_refused(point, home) and _explored(point)


def _refusal_home() -> tuple[int, int] | None:
    """The Town Center refused ground is recorded against, if any was refused."""
    return _resolve_target_class("town_center") if current_ledger().refused_ground else None


def build_menu_steps(
    building_key: str,
    intent: str,
    *,
    menu: str = ECON_MENU,
) -> list[dict[str, object]]:
    """Menu → building → place → select-TC sequence, for an ALREADY-selected villager.

    The tail every build shares: open a build menu, pick the building, click the
    placement (with `building_key` and `menu` attached so `_handle_click` verifies
    the structure landed), then select the TC so no menu is left open to re-map
    later keystrokes. The placement is resolved AT CLICK TIME (`auto_placement`)
    so a camera move earlier in the sequence can't strand it on stale coordinates
    (run 8, F-33: the mill rose wherever the idle villager stood). `_select_builder`
    comes first.
    """
    return [
        {"type": "press", "key": menu, "intent": _MENU_NAMES[menu]},
        {"type": "press", "key": building_key, "intent": f"Select building ({intent})"},
        {
            "type": "click",
            "auto_placement": True,
            # Both, so _handle_click can verify the placement landed.
            "building_key": building_key,
            "menu": menu,
            "intent": f"Place building ({intent})",
        },
        # Always leave the UI in a clean state: a menu left open re-maps later
        # keystrokes (runs 6-7 built phantom outposts through leaked menus).
        # Selecting the TC clears menu/ghost by switching selection; `escape`
        # here OPENED the game menu whenever nothing was left to cancel and
        # paused the game (run 8, F-32).
        {"type": "press", "key": "h", "intent": f"Select TC to clear build UI ({intent})"},
    ]


def research_steps(name: str, intent: str) -> list[dict[str, object]]:
    """Go to the building that researches `name`, then press its panel key.

    One place — shared by the single-shot handler and the tool-loop composite, exactly
    as `build_menu_steps` is. Where several of the building stand, they take turns: each more
    press of the "go to" key selects the next one.
    """
    tech = _TECHS[name]
    go_to = {"type": "press", "key": tech.goto_key, "modifiers": list(tech.goto_modifiers)}
    skipped = [
        {**go_to, "intent": f"Pass a building that has had its turn ({intent})"}
        for _ in range(_buildings_to_pass(RESEARCH[name]))
    ]
    return [
        *skipped,
        {
            **go_to,
            "rescan": True,
            "selection_only": True,
            "intent": f"Go to the {name} building ({intent})",
        },
        {"type": "press", "key": tech.research_key, "intent": f"Research {name} ({intent})"},
    ]


def _buildings_to_pass(spec: ActionSpec) -> int:
    """How many buildings of the kind come before the one whose turn this research is."""
    if spec.producer == WORKER_HOME:
        return 0
    state = ledger_policy_state()
    paid = sum(RESEARCH[name].producer == spec.producer for name in state.research_purchases)
    return paid % max(state.count_of(spec.producer), 1)


def research_rejection(name: str) -> str | None:
    """Reason this research cannot work now (logged), or None when allowed.

    The counterpart of `build_rejection`: the reason reaches the LLM as the
    action's failure detail, so a technology that has already been paid for — or
    one the HUD proved did not take — is not retried blind.
    """
    reason = _research_rejection_reason(name)
    if reason is not None:
        log.info("research_rejected", tech=name, reason=reason)
    return reason


def _research_rejection_reason(name: str) -> str | None:
    """The gates, in order: unknown name, not available to the civilization,
    already paid for, blocked after a proven miss, already awaiting settlement,
    its building not standing, then affordability."""
    tech = _TECHS.get(name)
    if tech is None:
        return f"unknown technology {name!r}; known: {', '.join(sorted(_TECHS))}"
    if unavailable := _unavailable_reason(RESEARCH[name]):
        return unavailable
    if name in current_ledger().researched:
        return f"{name} is already researched — the HUD showed it paid for"
    if name in current_ledger().research_purchases:
        return f"{name} was paid for; completion is not directly observed"
    if name in current_ledger().age_up_paid:
        return f"{name} was paid for and is awaiting the observed age change"
    blocked_until = current_ledger().research_blocked_until.get(name, 0.0)
    if _now() < blocked_until:
        return (
            f"{name} did not take last time: the cost never left the HUD, so the "
            f"button was greyed out. Satisfy its requirement — retryable in "
            f"{round(blocked_until - _now())} seconds"
        )
    if any(p.name == name for p in current_ledger().pending_research):
        return f"{name} is already awaiting HUD settlement — don't re-press it"
    if tech.requires and tech.requires not in current_ledger().buildings_confirmed:
        return (
            f"{name} is researched at a {tech.requires} and none is confirmed "
            f"standing — build a {tech.requires} first"
        )
    resources = current_ledger().resources
    if resources is None:
        return f"{name} unavailable: no authoritative resource reading yet"
    if shortfall := _cost_shortfall(RESEARCH[name]):
        return shortfall
    return block_reason(RESEARCH[name], ledger_policy_state())


async def _handle_click(action_dict: dict[str, object], intent: str) -> ActionResult:
    if action_dict.get("auto_placement") and _preview_capture_fn is not None:
        fail_detail, coords = await _previewed_placement(action_dict, _preview_capture_fn)
    else:
        fail_detail, coords = _resolve_coords(action_dict)
    if coords is None:
        log.warning("click_no_coords", action=action_dict)
        return ActionResult(False, fail_detail)

    x, y = coords
    screen_x, screen_y = _translate(x, y)
    building_key = action_dict.get("building_key")
    menu = str(action_dict.get("menu") or ECON_MENU)
    if isinstance(building_key, str) and (
        rejection := build_rejection(building_key, intent, menu=menu)
    ):
        return ActionResult(False, rejection)
    pending = (
        _note_pending_placement(building_key, menu=menu, point=(x, y))
        if isinstance(building_key, str)
        else None
    )
    if isinstance(building_key, str) and pending is None:
        return ActionResult(False, "fresh HUD resource baseline unavailable before placement")
    before_revision = current_ledger().input_revision
    try:
        if pending is not None:
            current_ledger().note_economic_input()
        else:
            current_ledger().note_selection_input()
        await _mouse_click(screen_x, screen_y, "left")
        log.info(
            "click",
            x=x,
            y=y,
            screen_x=screen_x,
            screen_y=screen_y,
            target_id=action_dict.get("target_id", ""),
            intent=intent,
        )
        if pending is not None:
            return _finish_build_placement()
    except asyncio.CancelledError:
        if pending is not None:
            current_ledger().record_interrupted_purchase(
                pending.operation_id,
                f"build_{pending.building_class}",
                before_revision,
                "cancelled during placement",
            )
        raise
    except Exception as exc:
        if pending is not None:
            current_ledger().record_interrupted_purchase(
                pending.operation_id, f"build_{pending.building_class}", before_revision, repr(exc)
            )
        raise
    return ActionResult(True, "ok")


def _finish_build_placement() -> ActionResult:
    """Release input after one click; settlement reads later observations."""
    return ActionResult(True, "placement input issued; awaiting evidence")


async def _handle_right_click(action_dict: dict[str, object], intent: str) -> ActionResult:
    fail_detail, coords = _resolve_coords(action_dict)
    if coords is None:
        log.warning("right_click_no_coords", action=action_dict)
        return ActionResult(False, fail_detail)

    x, y = coords
    if not _layout().on_map((x, y)):
        log.warning("right_click_off_map", x=x, y=y, intent=intent)
        return ActionResult(False, f"({x}, {y}) is in the HUD margin, not on the map")

    screen_x, screen_y = _translate(x, y)
    current_ledger().note_input()
    await _mouse_click(screen_x, screen_y, _command_button)  # The order, on either button.
    log.info(
        "right_click",
        x=x,
        y=y,
        screen_x=screen_x,
        screen_y=screen_y,
        target_id=action_dict.get("target_id", ""),
        intent=intent,
    )
    return ActionResult(True, "ok")


async def _handle_press(action_dict: dict[str, object], intent: str) -> ActionResult:
    key = str(action_dict["key"])
    raw_modifiers = action_dict.get("modifiers", [])
    modifiers: list[str] = list(raw_modifiers) if isinstance(raw_modifiers, list) else []
    if _platform == "macos":
        modifiers, refusal = _mac_chord(modifiers, key)
        if refusal is not None:
            log.warning("system_chord_refused", key=key, modifiers=modifiers, intent=intent)
            return ActionResult(False, refusal)
        from . import keyboard_macos

        keyboard_macos.release_stuck_modifiers()  # A held flag would change the key sent.
    if key.lower() in CAMERA_KEYS and not modifiers:
        current_ledger().note_view_key()
        current_ledger().spatial_valid = False
    elif key.lower() in CAMERA_KEYS or action_dict.get("rescan"):
        current_ledger().note_camera_input()
        current_ledger().spatial_valid = False
    elif action_dict.get("economic_input") is True:
        current_ledger().note_economic_input()
    else:
        current_ledger().note_input()
    if modifiers:
        pyautogui.hotkey(*modifiers, key)
        log.info("press", key=key, modifiers=modifiers, intent=intent)
    else:
        pyautogui.press(key)
        log.info("press", key=key, intent=intent)

    # Rescan: take fresh screenshot + detection after camera-moving keys
    if action_dict.get("rescan"):
        selection_only = action_dict.get("selection_only") is True
        callback = (_selection_refresh_fn or _rescan_fn) if selection_only else _rescan_fn
        if callback is None:
            return ActionResult(False, "fresh perception is unavailable after camera movement")
        await asyncio.sleep(RESCAN_SETTLE_DELAY)
        if await callback() is False:
            return ActionResult(False, "camera moved but fresh perception did not arrive")
        if not selection_only:
            current_ledger().spatial_valid = True
        log.info("rescan_after_press", key=key, selection_only=selection_only)

    return ActionResult(True, "ok")


async def _handle_drag(action_dict: dict[str, object], intent: str) -> ActionResult:
    sx = _to_int(action_dict["start_x"])
    sy = _to_int(action_dict["start_y"])
    ex = _to_int(action_dict["end_x"])
    ey = _to_int(action_dict["end_y"])
    screen_sx, screen_sy = _translate(sx, sy)
    screen_ex, screen_ey = _translate(ex, ey)
    current_ledger().note_camera_input()
    current_ledger().spatial_valid = False
    pyautogui.moveTo(screen_sx, screen_sy)
    pyautogui.drag(screen_ex - screen_sx, screen_ey - screen_sy, duration=0.2)
    log.info("drag", start_x=sx, start_y=sy, end_x=ex, end_y=ey, intent=intent)
    return ActionResult(True, "ok")


async def _handle_scroll(action_dict: dict[str, object], intent: str) -> ActionResult:
    clicks = _to_int(action_dict["clicks"])
    if _platform == "macos":
        log.warning("scroll_refused", clicks=clicks, intent=intent)
        return ActionResult(False, MAC_ZOOM_FIXED)
    x, y = action_dict.get("x"), action_dict.get("y")
    current_ledger().note_camera_input()
    current_ledger().spatial_valid = False
    if x is not None and y is not None:
        screen_x, screen_y = _translate(_to_int(x), _to_int(y))
        pyautogui.scroll(clicks, x=screen_x, y=screen_y)
    else:
        pyautogui.scroll(clicks)
    log.info("scroll", clicks=clicks, intent=intent)
    return ActionResult(True, "ok")


async def _handle_detect(_action_dict: dict[str, object], intent: str) -> ActionResult:
    if _rescan_full_fn:
        if await _rescan_full_fn() is False:
            return ActionResult(False, "fresh detection did not arrive")
        log.info("full_detection", intent=intent)
        return ActionResult(True, "ok")
    log.warning("full_detection_unavailable")
    return ActionResult(False, "full detection not available")


async def _handle_wait(action_dict: dict[str, object], intent: str) -> ActionResult:
    ms = _to_int(action_dict.get("ms", DEFAULT_WAIT_MS))
    await asyncio.sleep(ms / 1000)
    log.info("wait", ms=ms, intent=intent)
    return ActionResult(True, "ok")


async def _handle_build(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Issue a guarded placement near the Town Center (coordinate-free).

    A click only starts settlement; the ledger must observe the purchase and
    completion before claiming that a building exists.
    """
    key = action_dict.get("building_key")
    if not isinstance(key, str) or not key:
        return ActionResult(False, "build: missing building_key")
    menu = str(action_dict.get("menu") or ECON_MENU)
    building_name = building_class(menu, key)
    action_id = f"build_{building_name}" if building_name is not None else ""
    rejection = build_rejection(key, intent, menu=menu)
    if rejection is not None:
        return ActionResult(False, rejection)
    mine = _mine_to_open(action_dict.get("mine_kind"))
    site = mine or _side_to_guard(building_name, action_id)
    current_ledger().building_at = None if site is None else site.place
    if failure := await _select_builder(intent):
        _defer_build(action_id, "no villager selected to build")
        return ActionResult(False, f"no builder: {failure}")
    place = _place_to_build(key, menu, site, action_id)
    if failure := await _show_place_to_build(place, mine):
        return ActionResult(False, failure)
    placed = await _place_building(build_menu_steps(key, intent, menu=menu), action_id, intent)
    if placed.success and current_ledger().selected_by == "idle_press":
        current_ledger().shut_in.note_order("building", _now())
    return placed


async def _select_builder(intent: str) -> str | None:
    """Select the villager that builds: an idle one with its key, or one with a click. Why
    none is selected, or None.

    The key does nothing while nobody is idle, and the Town Center stays selected from the
    order before: run 2026_08_21_1 lost 19 of 25 placements that way.
    """
    ledger = current_ledger()
    # One that is shut in doesn't count. None: not read yet.
    idle_present, _ = _villagers_waiting(ledger, _now())
    if idle_present is not False:
        ledger.selected_by = "idle_press"
        pressed = await _select_next_free_villager(f"Select idle villager ({intent})")
        if not pressed.success and pressed is not _ALL_SHUT_IN:
            return pressed.detail
        if pressed.success and _selection_rejection("villager") is None:
            return None
    ledger.selected_by = "click"
    return await _select_villager_here_or_at_base(intent)


async def _select_villager_here_or_at_base(
    intent: str, needed_at: tuple[int, int] | None = None
) -> str | None:
    """Select a villager in view, else one near the Town Center; why none is, or None."""
    if await _select_villager(intent, needed_at) is None:
        return None
    await _look_at_base()
    return await _select_villager(intent)


async def _select_villager(intent: str, needed_at: tuple[int, int] | None = None) -> str | None:
    """Click villagers in view, one after another, until one is selected that can be spared;
    why none is, or None. Those near the place one is `needed_at` come first.

    A villager can walk out from under the click, and a view can be too old for one by the
    time it is read. On 2026-12-29 33 building orders failed at their only try, and the
    buildings came minutes later.
    """
    ledger = current_ledger()
    missed: set[str] = set()
    failure = "every view of the villagers was too old to click"
    for _ in range(_VILLAGER_TRIES):
        if not await _spatial_refresh():
            return "no fresh view to find a villager in"
        if not _fresh_spatial_cache():
            continue
        target = _verified_villager_target(missed=missed, needed_at=needed_at)
        if target is None:
            return "no villager with verified bounds in view"

        villager_id = target[0]
        inputs_before = ledger.input_revision
        rejection = await _select_unit(villager_id, "villager", f"Select villager ({intent})")
        rejection = rejection or _busy_builder()
        if rejection is None:
            return None

        failure = rejection
        # A click refused because the view got too old meanwhile says nothing about the villager.
        was_clicked = ledger.input_revision != inputs_before
        if was_clicked:
            missed.add(villager_id)
            log.info("villager_click_missed", target_id=villager_id, reason=rejection)
    return failure


def _busy_builder() -> str | None:
    """Why the villager a click selected stays at its work, or None if it can be spared.

    On 2026-12-30 one was sent to complete a house, and 3 s later taken for a barracks. The
    house waited another minute. An idle builder is found by the key for idle villagers.
    """
    is_builder = current_ledger().selected_name == _BUILDER_ROLE
    return "the villager has another building to complete" if is_builder else None


async def _place_building(
    steps: Sequence[dict[str, object]], action_id: str, intent: str
) -> ActionResult:
    """Pick a building from the selected villager's menu, and place it in the view."""
    for step in steps:
        # The placement is resolved from detected positions at click time. The menu keys
        # don't move the camera, but by now the builder's view is too old for a click.
        if step.get("auto_placement") and not await _refresh_without_preview():
            await _abandon_open_build(steps, action_id, "pre-placement refresh failed")
            return ActionResult(False, "pre-placement refresh unavailable")
        result = await execute_action(step)
        if not result.success:
            await _abandon_open_build(steps, action_id, "placement step failed")
            return ActionResult(
                False, f"build failed at: {step.get('intent', '')}: {result.detail}"
            )
    return ActionResult(True, f"placement input issued ({intent}); awaiting evidence")


async def _refresh_without_preview() -> bool:
    """Detect the view while a building waits on the cursor, without its picture in it.

    Each action leaves the cursor in the middle of the window, where the view shows the
    mine a camp is for. On 2026-12-29 the camp on the cursor covered the mine, so 6 camps
    found nothing to stand at.
    """
    _rest_cursor_on_panel()
    return await _spatial_refresh()


def _rest_cursor_on_panel() -> None:
    """Move the cursor to where the game draws neither a building to place nor a tooltip."""
    pyautogui.moveTo(*_translate(*_layout().selection_panel_point))


def _defer_build(action_id: str, reason: str) -> None:
    """Hold a catalogued building back for a moment: its builder wasn't ready."""
    if action_id:
        current_ledger().defer_action(action_id, _BUILD_REFRESH_RETRY_DELAY, reason)


async def _show_place_to_build(place: tuple[int, int] | None, mine: KnownMine | None) -> str | None:
    """Move the view to where the building belongs, if that is elsewhere; why it can't be
    placed there, or None."""
    if place is not None and (failure := await _look_at(place)):
        return f"building place not shown: {failure}"
    if mine is None:
        return None
    if not _in_view(mine.kind):
        _note_vain_look(mine)
        await _look_at_base()
        return f"no {mine.kind} in view at the mine to open"
    if _camp_serves(mine.kind):
        current_ledger().camps.append(mine.place)
        log.info("camp_found_at_mine", kind=mine.kind, point=mine.point)
        await _look_at_base()
        return f"a camp already stands at the {mine.kind} to open"
    return None


def _camp_serves(kind: ResourceKind) -> bool:
    """Whether a mining camp in view stands close enough to a mine of `kind` to work it."""
    seen = list(iter_attrs(list(_detected_entities)))
    camps = [entity.center for entity in seen if entity.class_name == _MINING_CAMP]
    mines = [entity.center for entity in seen if entity.class_name in GATHER_CLASSES_BY_KIND[kind]]
    tile = _tile_width()
    return any(
        tiles_between(mine, camp, tile) <= CAMP_GROUND_TILES for mine in mines for camp in camps
    )


def _mine_to_open(kind: object) -> KnownMine | None:
    """The mine of `kind` a new camp goes to, if `kind` names one and the minimap shows it."""
    wanted: MineKind | None = next((known for known in MINE_KINDS if known == kind), None)
    return None if wanted is None else new_mine(wanted, ledger_policy_state())


def _side_to_guard(building: str | None, action_id: str) -> GuardPost | None:
    """The side of the base a building that shoots goes to, for any other building None.

    Where no free ground was found there twice in a row, it takes any other place.
    """
    ledger = current_ledger()
    failures = ledger.failures_in_a_row[action_id]
    if building not in DEFENSIVE_BUILDINGS or failures >= _FAILURES_BEFORE_ANOTHER_SIDE:
        return None
    return ledger.base_watch.place_for_defence()


def _place_to_build(
    key: str, menu: str, site: KnownMine | GuardPost | None, action_id: str
) -> tuple[int, int] | None:
    """Where on the minimap to look before placing a building, or None to stay.

    A camp needs its own mine in view: another one there has its camp already. A building
    whose place nobody could find again goes to the base. One that found no free ground twice
    in a row tries another side of the base, one side after another. A camp for wood does so
    too: the trees in view have their camp.
    """
    if site is not None:
        return site.point
    ledger = current_ledger()
    base = own_base(ledger.minimap.groups) if ledger.minimap is not None else None
    if base is None:
        return None
    anchored = menu == ECON_MENU and key in _BUILD_ANCHOR_CLASSES
    failures = ledger.failures_in_a_row[action_id]
    if failures < _FAILURES_BEFORE_ANOTHER_SIDE:
        building = building_class(menu, key)
        at_home = not anchored and (_belongs_elsewhere(building) or _would_be_lost(building))
        return base.point if at_home else None
    side_x, side_y = _BASE_SIDES[failures % len(_BASE_SIDES)]
    _, height = _window_size()
    scale = height / REFERENCE_HEIGHT
    return (round(base.point[0] + side_x * scale), round(base.point[1] + side_y * scale))


def _belongs_elsewhere(building: str | None) -> bool:
    """Whether `building` has its place around others, and this view is no place for it.

    An idle villager can stand anywhere, so the view it is in may be far from the base.
    """
    rule = _rule_in_view(building)
    if rule is None:
        return False
    return current_ledger().selected_by == "idle_press" or not rule.places


def _would_be_lost(building: str | None) -> bool:
    """Whether nobody could find `building` again if it was placed in this view, and the agent
    has to know that it stands.

    A click on the minimap brings back a view that another one showed, and the key of the
    Town Center brings back the one with it in the middle. On 2026-12-31 a market was placed
    at the edge of another view: nobody found it, and the Castle Age came 3 minutes later.
    """
    if building not in _COUNTED_BUILDING_CLASSES or current_ledger().view_point is not None:
        return False
    home = _resolve_target_class(WORKER_HOME)
    return home is None or not _in_the_middle(home)


def _in_the_middle(place: tuple[int, int]) -> bool:
    """Whether `place` is where the game shows what a key goes to."""
    width, height = _window_size()
    away = tiles_between(place, (width / 2, height / 2), _tile_width())
    return away <= _MIDDLE_TILES


def _in_view(kind: ResourceKind) -> bool:
    """Whether the detected view shows something to gather `kind` from."""
    classes = {str(entity.get("class", "")) for entity in _detected_entities}
    return bool(GATHER_CLASSES_BY_KIND[kind] & classes)


async def _look_at(point: tuple[int, int]) -> str | None:
    """Move the camera to a minimap point, with a villager selected; why it failed, or
    None. A click on the minimap keeps the selection, which the new reading checks."""
    return await _move_view(point) or _selection_rejection("villager")


async def _move_view(point: tuple[int, int]) -> str | None:
    """Move the camera to a minimap point and detect what is there; why it failed, or None.

    The cursor leaves the minimap after the click: its tooltip covers a part of the view.
    """
    ledger = current_ledger()
    if _rescan_fn is None:
        return "fresh perception is unavailable after camera movement"
    ledger.note_view_key()
    ledger.spatial_valid = False
    await _mouse_click(*_translate(*point), "left")
    _rest_cursor_on_panel()
    log.info("minimap_view_click", x=point[0], y=point[1])
    await asyncio.sleep(RESCAN_SETTLE_DELAY)
    if not await _rescan_fn():
        return "camera moved but fresh perception did not arrive"
    ledger.spatial_valid = True
    ledger.view_point = point
    return None


async def _abandon_open_build(
    steps: Sequence[dict[str, object]], action_id: str, reason: str
) -> None:
    """Close the build menu a failed placement left open, and wait before retrying.

    The sequence's last step selects the Town Center, which drops the menu and
    the building held on the cursor. Without it the next click on the map would
    place that building wherever it landed.
    """
    await execute_action(dict(steps[-1]))
    if action_id:
        current_ledger().defer_action(action_id, _BUILD_REFRESH_RETRY_DELAY, reason)


async def _handle_research(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Research a technology, then leave it pending HUD settlement.

    Reports success optimistically for the same reason a placement does: the
    press has landed and only the next HUD reading can say whether it paid. A
    refusal the gates already know about comes back as a failure detail, so the
    LLM plans around it instead of re-pressing (run 2026_08_21_2, 10 blind
    age-up presses).
    """
    name = action_dict.get("tech")
    if not isinstance(name, str) or not name:
        return ActionResult(False, "research: missing tech")
    rejection = research_rejection(name)
    if rejection is not None:
        return ActionResult(False, rejection)
    steps = research_steps(name, intent)
    for step in steps[:-1]:
        result = await execute_action(step)
        if not result.success:
            return ActionResult(
                False, f"research failed at: {step.get('intent', '')}: {result.detail}"
            )
    if selection_error := _check_building_selected(_TECHS[name].requires or "town_center"):
        return ActionResult(False, selection_error)
    if rejection := research_rejection(name):
        return ActionResult(False, rejection)
    pending = _note_pending_research(name, _TECHS[name])
    if pending is None:
        return ActionResult(False, "research unavailable: no resource baseline")
    before_revision = current_ledger().input_revision
    try:
        result = await execute_action({**steps[-1], "economic_input": True})
    except asyncio.CancelledError:
        current_ledger().record_interrupted_purchase(
            pending.operation_id,
            _research_action_id(name),
            before_revision,
            "cancelled during research input",
        )
        raise
    if not result.success:
        current_ledger().record_interrupted_purchase(
            pending.operation_id,
            _research_action_id(name),
            before_revision,
            result.detail,
            before_spend_status="failed",
        )
        return ActionResult(False, result.detail)
    refresh = await _refresh_after_input(_research_action_id(name), pending.operation_id)
    if not refresh.success:
        return refresh
    return ActionResult(
        True,
        f"{name} pressed; the HUD spend settles it next turn — do not re-press it",
    )


def _villager_rejection() -> str | None:
    """Why no villager can be ordered now: a hard gate, or what the catalog asks for."""
    return villager_queue_rejection() or block_reason(UNITS["villager"], ledger_policy_state())


async def _handle_queue_villager(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Queue villagers at the TC, through the order ledger (T-531).

    Every queue path funnels here so food, housing, and prior unobserved
    production commitments cannot be bypassed by raw h+q presses.
    """
    if rejection := _villager_rejection():
        return ActionResult(False, rejection)
    result = await execute_action(
        {
            "type": "press",
            "key": "h",
            "rescan": True,
            "selection_only": True,
            "intent": f"Select TC ({intent})",
        }
    )
    if not result.success:
        return ActionResult(False, f"queue_villager selection failed: {result.detail}")
    if selection_error := _check_building_selected("town_center"):
        return ActionResult(False, selection_error)
    if rejection := _villager_rejection():
        return ActionResult(False, rejection)
    spec = UNITS["villager"]
    await _select_all_producers(spec)
    orders = _note_training_orders("villager", training_batch(spec, ledger_policy_state()))
    if not orders:
        return ActionResult(False, "villager unavailable: no resource baseline")
    results = await _press_unit_keys(spec, orders, intent)
    pressed = sum(result.success for result in results)
    if not pressed:
        return results[-1]
    log.info("villager_order_pending", action_id=orders[0].operation_id, villagers=pressed)
    refresh = await _refresh_after_input("queue_villager", orders[0].operation_id)
    if not refresh.success:
        return refresh
    return ActionResult(True, f"{pressed} villagers queued; awaiting HUD settlement")


async def _handle_train_unit(action_dict: dict[str, object], intent: str) -> ActionResult:
    unit = action_dict.get("unit")
    if not isinstance(unit, str) or unit not in UNITS:
        return ActionResult(False, "unknown unit")
    spec = UNITS[unit]
    if unavailable := _unavailable_reason(spec):
        return ActionResult(False, unavailable)
    if unit == "villager":
        return ActionResult(False, "villagers are ordered with queue_villager")
    if rejection := block_reason(spec, ledger_policy_state()):
        return ActionResult(False, rejection)
    if rejection := await _select_building(spec, f"Select production building for {unit}"):
        return ActionResult(False, rejection)
    state = ledger_policy_state()
    if rejection := block_reason(spec, state):
        return ActionResult(False, rejection)
    await _select_all_producers(spec)
    orders = _note_training_orders(unit, training_batch(spec, state))
    if not orders:
        return ActionResult(False, "unit unavailable: no resource baseline")
    results = await _press_unit_keys(spec, orders, intent)
    pressed = sum(result.success for result in results)
    if not pressed:
        return results[-1]
    log.info("training_order_pressed", unit=unit, units=pressed, asked=len(orders))
    refresh = await _refresh_after_input(spec.id, orders[0].operation_id)
    if not refresh.success:
        return refresh
    return ActionResult(True, f"{spec.id} pressed {pressed} times; awaiting HUD settlement")


async def _select_all_producers(spec: ActionSpec) -> None:
    """Select every building of the kind that trains `spec`, where more than one stands:
    the game then spreads the order over their queues.

    The "go to" key alone selects the same one each time, so on 2026-12-28 one barracks
    trained the army and the others stood still. If the press does nothing, that one
    stays selected and trains as before. The screen is read again after it, because an
    order is only noted against a reading taken after the last key.
    """
    if ledger_policy_state().count_of(spec.producer) >= 2:
        await _select_every(spec.producer)


async def _select_every(building: str) -> None:
    """Select every `building` that stands, and count them."""
    keys = goto_keys(building)
    if keys is None:
        return
    if await _press_goto(keys[0], ("ctrl", "shift"), f"Select every {building}") is None:
        await _count_selected(building)


async def _count_selected(building: str) -> None:
    """Count the selected buildings by their pictures; one alone shows none."""
    capture = _preview_capture_fn
    if capture is None:
        return
    frame = await capture(time.monotonic() + _GRID_SETTLE_SECONDS)
    current_ledger().correct_count(building, max(count_pictures(frame), 1))


async def _press_unit_keys(
    spec: ActionSpec, orders: Sequence[_PendingTraining], intent: str
) -> list[ActionResult]:
    """Press the unit key once per noted unit, stopping at the first press that fails.

    The units after a failed or cancelled press are released unpaid.
    """
    results: list[ActionResult] = []
    for index, pending in enumerate(orders):
        try:
            result = await _press_unit_key(spec, pending, intent)
        except asyncio.CancelledError:
            _release_unpressed(orders[index + 1 :])
            raise
        results.append(result)
        if not result.success:
            _release_unpressed(orders[index + 1 :])
            break
    return results


async def _press_unit_key(spec: ActionSpec, pending: _PendingTraining, intent: str) -> ActionResult:
    """Press the unit key for one noted unit; a press that failed releases it."""
    before_revision = current_ledger().input_revision
    try:
        result = await execute_action(
            {
                "type": "press",
                "key": spec.key,
                "economic_input": True,
                "intent": f"Train {spec.subject} ({intent})",
            }
        )
    except asyncio.CancelledError:
        current_ledger().record_interrupted_purchase(
            pending.operation_id, spec.id, before_revision, "cancelled during training input"
        )
        raise
    if not result.success:
        current_ledger().record_interrupted_purchase(
            pending.operation_id,
            spec.id,
            before_revision,
            result.detail,
            before_spend_status="failed",
        )
    return result


# The castle's buttons for its unique unit and for the unit's elite upgrade.
# Looks at a button's help panel before giving up. The game drew it within 0.1 s.
_HELP_PANEL_LOOKS = 2
# A reading that failed waits this long: the castle may still have been going up.
_READING_RETRY_SECONDS = 60.0


async def _handle_read_unique_unit(_action_dict: dict[str, object], _intent: str) -> ActionResult:
    """Select the castle and read its unique unit, and the elite upgrade's price once
    its button shows, from the game's help panel. Nothing is clicked.

    Background perception waits while the panels are read: beside it, two panels
    took 22 s in game 14.
    """
    capture = _preview_capture_fn
    if capture is None:
        return ActionResult(False, "no frame capture to read the help panel from")
    if selection_error := await _select_building(
        UNIQUE_UNIT, "Select the castle to read its unique unit"
    ):
        return _reading_failed(selection_error)
    with _background_pause_fn():
        return await _read_castle_panels(capture)


async def _read_castle_panels(capture: PreviewCapture) -> ActionResult:
    """Read the unique unit's panel unless it is known, then the elite upgrade's.

    In its age the castle shows the elite upgrade's button until it is bought, so
    a castle that answers on the unit's button but shows no panel on the upgrade's
    has it already: game 16's save did, and the reading failed 29 times.
    """
    unit = current_ledger().civilization.unique_unit
    if unit is None:
        unit = await _read_unique_unit(capture)
        if isinstance(unit, Unread):
            return _reading_failed(f"the unique unit's panel: {unit.reason}")
        _remember_unique_unit(unit)
    if not elite_upgrade_unread(ledger_policy_state()):
        return ActionResult(True, f"read the {unit.name}")
    elite = await _read_button(ELITE_UNIQUE_UNIT.key, capture)
    if elite == NO_PANEL and await _unit_button_answers(capture):
        _record_elite_upgrade_bought()
        return ActionResult(True, f"read the {unit.name}; its elite upgrade is already bought")
    if isinstance(elite, Unread):
        return _reading_failed(f"the elite upgrade's panel: {elite.reason}")
    _remember_unique_unit(replace(unit, elite_cost=elite.cost))
    return ActionResult(True, f"read the {unit.name} and its elite upgrade")


async def _unit_button_answers(capture: PreviewCapture) -> bool:
    """Whether the castle's unique-unit button shows its help panel now.

    Without it, a missing elite-upgrade panel proves nothing: the castle may not be
    selected, or still going up.
    """
    return isinstance(await _read_button(UNIQUE_UNIT.key, capture), ButtonHelp)


def _record_elite_upgrade_bought() -> None:
    """Count the elite upgrade as researched, so it is neither read nor offered again."""
    current_ledger().researched.add(ELITE_UNIQUE_UNIT.subject)
    log.info("elite_upgrade_not_offered", upgrade=ELITE_UNIQUE_UNIT.subject)


async def _select_building(spec: ActionSpec, intent: str) -> str | None:
    """Show the command panel of the building `spec` is bought at, with its "go to"
    key; why it isn't shown, if it isn't."""
    failure = await _press_goto(spec.goto_key, spec.goto_modifiers, intent)
    if failure is not None:
        return failure
    return _check_building_selected(spec.producer) if spec.producer else None


async def _pass_building(key: str, modifiers: tuple[str, ...]) -> None:
    """Press a "go to" key once more: the next press selects the building after this one."""
    await execute_action(
        {"type": "press", "key": key, "modifiers": list(modifiers), "intent": "Pass this one"}
    )


async def _press_goto(key: str, modifiers: tuple[str, ...], intent: str) -> str | None:
    """Press a building's "go to" key and read what it selected; why it failed, or None."""
    selected = await execute_action(
        {
            "type": "press",
            "key": key,
            "modifiers": list(modifiers),
            "rescan": True,
            "selection_only": True,
            "intent": intent,
        }
    )
    return None if selected.success else selected.detail


# No game starts with more people than this: with more, the agent joins one that runs.
_MOST_PEOPLE_AT_A_START = 12


def stock_is_due() -> bool:
    """Whether the agent still has to look which buildings stood when it joined the game:
    once, as soon as the population is read."""
    ledger = current_ledger()
    return ledger.population is not None and not ledger.stock_taken


async def take_stock() -> None:
    """Learn which buildings stand, when the agent joins a game that already runs.

    Without it only a building the agent bought itself counts. After a restart on
    2026-12-29 it saw its barracks and its stable, so it built no others, but it did not
    know them, so it trained nobody for 5 minutes.
    """
    ledger = current_ledger()
    ledger.stock_taken = True
    people, _ = ledger.population or (0, 0)
    if people <= _MOST_PEOPLE_AT_A_START:
        return
    standing = [building for building in buildings_with_a_key() if await _stands(building)]
    record_confirmed_buildings(standing)
    for building in standing:
        await _select_every(building)
    log.info("stock_taken", standing=confirmed_building_counts())
    await _look_at_base()


async def _stands(building: str) -> bool:
    """Whether the "go to" key of `building` selects one."""
    keys = goto_keys(building)
    if keys is None:
        return False
    failure = await _press_goto(*keys, f"Look whether a {building} stands")
    return failure is None and _selection_rejection(building) is None


async def _read_unique_unit(capture: PreviewCapture) -> UniqueUnit | Unread:
    """The unique unit as its button's help panel describes it."""
    panel = await _read_button(UNIQUE_UNIT.key, capture)
    if isinstance(panel, Unread):
        return panel
    return UniqueUnit(panel.name, panel.description, panel.cost)


def _remember_unique_unit(unit: UniqueUnit) -> None:
    """Keep what the castle's panels said for the rest of the game."""
    ledger = current_ledger()
    ledger.civilization = ledger.civilization.with_unique_unit(unit)
    log.info(
        "unique_unit_read",
        name=unit.name,
        cost=unit.cost,
        elite_cost=unit.elite_cost,
        text=unit.description,
    )


async def _read_button(key: str, capture: PreviewCapture) -> ButtonHelp | Unread:
    """Rest the cursor on the command button with this hotkey and read its help panel."""
    _width, height = _window_size()
    point = button_point(key, height)
    if point is None:
        return Unread(f"no command button has the key {key!r}")
    reading: ButtonHelp | Unread = Unread("not looked at")
    for look in range(1, _HELP_PANEL_LOOKS + 1):
        capture_started = time.monotonic()
        frame = await _capture_hovering(point, capture)
        capture_ms = round(elapsed_ms(capture_started))
        read_started = time.monotonic()
        reading = _panel_of(key, await in_background(read_help_panel, frame))
        log.info(
            "help_panel_look",
            key=key,
            look=look,
            capture_ms=capture_ms,
            read_ms=round(elapsed_ms(read_started)),
            read=reading.name if isinstance(reading, ButtonHelp) else reading.reason,
        )
        if isinstance(reading, ButtonHelp):
            break
    return reading


def _panel_of(key: str, reading: ButtonHelp | Unread) -> ButtonHelp | Unread:
    """The reading, if the panel is that of the button with this key: each names its key."""
    if isinstance(reading, ButtonHelp) and reading.hotkey != key:
        return Unread(f"the panel is the {reading.hotkey!r} button's, not {key!r}")
    return reading


def _reading_failed(reason: str) -> ActionResult:
    current_ledger().defer_action(READ_UNIQUE_UNIT, _READING_RETRY_SECONDS, reason)
    return ActionResult(False, f"unique unit not read: {reason}")


# Selects the next idle villager and shows it; with shift, every idle villager.
_IDLE_VILLAGER_KEY = "."


async def _handle_assign_idle(action_dict: dict[str, object], intent: str) -> ActionResult:
    resource = action_dict.get("resource")
    if resource not in RESOURCE_KINDS:
        return ActionResult(False, "unknown gathering resource")
    if rejection := block_reason(BY_ID[f"assign_{resource}"], ledger_policy_state()):
        return ActionResult(False, rejection)
    kind = cast("ResourceKind", resource)
    if failure := await _select_idle_villager(kind):
        return ActionResult(False, failure)
    if action_dict.get("villagers") != "all":
        return await _order_selected_to(kind, intent, _look_at)
    if failure := await _select_idle_crowd(kind):
        return ActionResult(False, failure)
    return await _order_selected_to(kind, intent, _move_view)


# Moves the view to a point on the minimap; why it failed, or None.
_Look: TypeAlias = Callable[[tuple[int, int]], Awaitable[str | None]]


async def _order_selected_to(kind: ResourceKind, intent: str, look: _Look) -> ActionResult:
    """Send the selected idle villagers to `kind`: in view, or where a source is known.

    `look` moves the view there. The panel names one selected villager, but shows only
    pictures of several: until 2026-12-31 a check of the name refused all 9 orders to a crowd
    that had to look somewhere else first.
    """
    target = _target_in_view(kind)
    if target is not None:
        return await _order_to_gather(target, kind, None, intent)
    camera = current_ledger().camera_revision
    result = await _order_out_of_view(kind, None, intent, look)
    await _return_to_base(camera)
    return result


async def _order_out_of_view(
    kind: ResourceKind, origin: ResourceKind | None, intent: str, look: _Look
) -> ActionResult:
    """Send the selected villagers, who are idle or work `origin`, to where `kind` is known."""
    mine = _mine_worked(kind)
    source = _source_point(kind, mine)
    if source is None:
        return _nothing_to_gather(kind)
    found = await _look_for_source(kind, source, mine, look)
    if found is None:
        return _nothing_to_gather(kind)
    return await _order_to_gather(found, kind, origin, intent)


async def _select_idle_villager(kind: ResourceKind) -> str | None:
    """Select the next idle villager and show it; why none is selected, or None."""
    pressed = await _select_next_free_villager("Select idle villager")
    if not pressed.success:
        current_ledger().defer_action(
            f"assign_{kind}", _ASSIGNMENT_REFRESH_RETRY_DELAY, "no idle villager selected"
        )
        return pressed.detail
    return _selection_rejection("villager")


async def _select_next_free_villager(intent: str) -> ActionResult:
    """Select the next idle villager and move the view to it. One that is shut in is passed:
    the key selects another one each time."""
    ledger = current_ledger()
    idle = ledger.idle_count or _IDLE_KEY_TRIES  # None: not read yet.
    for _ in range(min(idle, _IDLE_KEY_TRIES)):
        pressed = await execute_action(
            {"type": "press", "key": _IDLE_VILLAGER_KEY, "rescan": True, "intent": intent}
        )
        if not pressed.success:
            return pressed
        villager = _idle_villager_shown()
        ledger.shut_in.note_selected(villager, _now())
        if villager is None or not ledger.shut_in.is_shut_in(villager.place, _now()):
            return pressed
        log.info("shut_in_villager_passed", place=villager.place, work=villager.work)
    return _ALL_SHUT_IN


def _idle_villager_shown() -> IdleVillager | None:
    """Who the key for idle villagers selected; None without a Town Center in view to tell
    the place by. The game shows them in the middle."""
    width, height = _window_size()
    place = _town_place((width / 2, height / 2))
    if place is None or _selection_rejection("villager") is not None:
        return None
    return IdleVillager(place, _work_named_by(current_ledger()))


def _work_named_by(ledger: ActionLedger) -> Work | None:
    """The work that the name of the selected villager tells of."""
    return "building" if ledger.selected_name == _BUILDER_ROLE else ledger.selected_job


def _town_place(point: tuple[float, float]) -> TownPlace | None:
    """Where `point` lies from the Town Center, or None without one in view."""
    home = _resolve_target_class(WORKER_HOME)
    return None if home is None else _place_from(home, point)


def _is_shut_in(feet: tuple[float, float]) -> bool:
    """Whether a villager at `feet` can't get away from there."""
    place = _town_place(feet)
    return place is not None and current_ledger().shut_in.is_shut_in(place, _now())


async def _select_idle_crowd(kind: ResourceKind) -> str | None:
    """Select every idle villager, for one order; they spread over what grows or lies
    around its target. Why the view is not known after it, or None.

    If the press selects nobody, the one villager selected before still gets the order.
    The view is read again after it: a target found before the press is refused.
    """
    selected = await execute_action(
        {
            "type": "press",
            "key": _IDLE_VILLAGER_KEY,
            "modifiers": ["shift"],
            "rescan": True,
            "intent": "Select every idle villager",
        }
    )
    if not selected.success:
        return selected.detail
    log.info("idle_crowd_selected", resource=kind, idle=current_ledger().idle_count)
    return None


async def _look_for_source(
    kind: ResourceKind, source: tuple[int, int], mine: KnownMine | None, look: _Look
) -> ClickTarget | None:
    """Move the camera to `source`, at `mine` if it is mined; what to gather there."""
    if await look(source) is not None:
        return None
    target = _target_in_view(kind)
    if mine is None:
        return target
    if target is None:
        _note_vain_look(mine)
    else:
        current_ledger().base_watch.sites.note_find(mine.place)
    return target


def _nothing_to_gather(kind: ResourceKind) -> ActionResult:
    """Hold the assignment back for a while: nothing of `kind` is in view."""
    current_ledger().defer_action(
        f"assign_{kind}", _ASSIGNMENT_RETRY_DELAY, f"no {kind} target in view"
    )
    log.warning(
        "assignment_target_unavailable",
        resource=kind,
        visible_classes=sorted({str(entity.get("class", "")) for entity in _detected_entities}),
        retry_seconds=_ASSIGNMENT_RETRY_DELAY,
    )
    return ActionResult(False, f"no {kind} target with verified bounds in refreshed view")


def _target_in_view(kind: ResourceKind) -> ClickTarget | None:
    """What to gather of `kind`: with the shortest way to a drop-off, then nearest the middle."""
    width, height = _window_size()
    return _to_gather(kind, (width / 2, height / 2))


def _to_gather(kind: ResourceKind, origin: tuple[float, float]) -> ClickTarget | None:
    """The best thing to gather `kind` from: food first where no farm is needed."""
    found = gather_target(_detected_entities, kind, origin, _layout(), _tile_width())
    if found is not None or kind != "food":
        return found
    return nearest_of(_detected_entities, _free_farms(), origin, _layout())


def _free_farms() -> frozenset[str]:
    """The ids of the farms in view that nobody works on.

    Only the Town Center tells which farm is which; without it this view alone counts.
    """
    farms = _farms_in_view()
    home = _resolve_target_class(WORKER_HOME)
    if home is None:
        return frozenset(farm.id for farm in farms if not farm.worked)
    watch, now = current_ledger().farm_watch, _now()
    return frozenset(
        farm.id for farm in farms if watch.is_free(_place_from(home, farm.center), now)
    )


def _farms_in_view() -> tuple[FarmInView, ...]:
    return farms_in_view(_detected_entities, _tile_width(), _builders_ground())


def _watch_farms() -> None:
    """Note which farms around the Town Center are worked in this view."""
    home = _resolve_target_class(WORKER_HOME)
    if home is None:
        return
    looks = [FarmLook(_place_from(home, farm.center), farm.worked) for farm in _farms_in_view()]
    current_ledger().farm_watch.observe(looks, _now())


def _note_farmer_sent(farm: ClickTarget) -> None:
    """Note that a villager is on the way to `farm`, so nobody else is sent there."""
    home = _resolve_target_class(WORKER_HOME)
    if home is not None:
        current_ledger().farm_watch.note_farmer_sent(_place_from(home, farm.center), _now())


def _place_from(home: tuple[int, int], point: tuple[float, float]) -> TownPlace:
    """Where `point` lies from the Town Center at `home`."""
    tile = _tile_width()
    return ((point[0] - home[0]) / tile, (point[1] - home[1]) / tile)


async def _look_at_base() -> None:
    await execute_action({"type": "press", "key": "h", "intent": "Look at the base again"})


async def _return_to_base(camera: int) -> None:
    """Look at the base again if the view moved since the camera revision `camera`."""
    if current_ledger().camera_revision != camera:
        await _look_at_base()


def _mine_worked(kind: ResourceKind) -> KnownMine | None:
    """The mine with a camp that villagers sent to `kind` go to, if it is mined."""
    return mine_to_work(kind, ledger_policy_state()) if kind in MINE_KINDS else None


def _source_point(kind: ResourceKind, mine: KnownMine | None) -> tuple[int, int] | None:
    """Where on the minimap to look for `kind` when the villager's own view has none:
    `mine`, or the base for what grows around it."""
    if kind in MINE_KINDS:
        return None if mine is None else mine.point
    base = ledger_policy_state().own_base
    return None if base is None else base.point


def _note_vain_look(mine: KnownMine) -> None:
    """Note a look at `mine` that found nothing to gather: after a few of them it is empty,
    whatever the minimap shows there."""
    current_ledger().base_watch.sites.note_fruitless_look(mine.place, _now())
    log.info("mine_look_fruitless", kind=mine.kind, point=mine.point)


async def _handle_reassign(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Move one villager working `source` to a `resource` target: the nearest in view, or
    where a source is known.

    The worker is clicked where it stands, in this view or at a camp of its resource. The
    selection panel names its job ("lumberjack"); a villager of any other job, or a
    selection that is no villager at all, gets no order.
    """
    source, resource = action_dict.get("source"), action_dict.get("resource")
    if source not in RESOURCE_KINDS or resource not in RESOURCE_KINDS or source == resource:
        return ActionResult(False, "unknown resources to move a villager between")
    origin, kind = cast("ResourceKind", source), cast("ResourceKind", resource)
    ledger = current_ledger()
    if ledger.pending_assignment is not None:
        return ActionResult(False, "the last gathering order is not settled yet")
    if ledger.worker_counts.get(origin, 0) < 1:
        return ActionResult(False, f"no {origin} worker to move against observed state")
    if not await _spatial_refresh():
        return ActionResult(False, "no fresh view to find a worker in")
    camera = ledger.camera_revision
    result = await _move_worker(origin, kind, intent)
    await _return_to_base(camera)
    return result


async def _move_worker(origin: ResourceKind, kind: ResourceKind, intent: str) -> ActionResult:
    """Send a villager who works `origin`, in this view or at one of its camps, to `kind`."""
    worker = _verified_villager_target(job=origin) or await _look_for_worker(origin, intent)
    if worker is None:
        return ActionResult(False, f"no {origin} worker a click can reach, here or at a camp")
    worker_id, worker_center = worker
    if failure := await _select_unit(worker_id, "villager", f"Select a {origin} worker ({intent})"):
        return ActionResult(False, failure)
    job = current_ledger().selected_job
    if job != origin:
        return ActionResult(False, f"selected villager works {job}, not {origin}")
    target = _to_gather(kind, worker_center)
    if target is not None:
        return await _order_to_gather(target, kind, origin, intent)
    return await _order_out_of_view(kind, origin, intent, _look_at)


async def _look_for_worker(kind: ResourceKind, intent: str) -> tuple[str, tuple[int, int]] | None:
    """Show the camps for `kind`, one after another, until one has a worker to click.

    On 2026-12-31 the food ran out beside 29 wood workers, and 22 orders to move one failed:
    trees were in view, and nobody worked there.
    """
    camp = _CAMP_OF[kind]
    keys = goto_keys(camp)
    if keys is None:
        return None
    for _ in range(min(ledger_policy_state().count_of(camp), _CAMPS_LOOKED_AT)):
        if await _press_goto(*keys, f"Look for a {kind} worker ({intent})") is not None:
            return None
        if not await _spatial_refresh():
            return None
        if worker := _verified_villager_target(job=kind):
            return worker
    return None


def _note_gather_order(
    target_id: str, kind: ResourceKind, source: ResourceKind | None
) -> _PendingAssignment:
    """Note an order to gather that the next HUD worker counts confirm."""
    ledger = current_ledger()
    pending = _PendingAssignment(
        operation_id=ledger.new_operation_id(),
        resource=kind,
        target_id=target_id,
        idle_count_before=ledger.idle_count,
        workers_before=ledger.worker_counts.get(kind),
        noted_at_snapshot=ledger.snapshot_count,
        command_revision=ledger.input_revision + 1,
        settle_deadline=_now() + _ASSIGNMENT_SETTLE_SECONDS,
        source=source,
        source_workers_before=None if source is None else ledger.worker_counts.get(source),
    )
    ledger.pending_assignment = pending
    ledger.record_outcome(
        ActionOutcome(pending.operation_id, pending.action, "pending", "awaiting worker count")
    )
    return pending


async def _order_to_gather(
    target: ClickTarget, kind: ResourceKind, source: ResourceKind | None, intent: str
) -> ActionResult:
    """Right-click `target` of `kind` for the selected villager, idle or working `source`.

    The order stays pending until the HUD worker counts show it took.
    """
    ledger = current_ledger()
    pending = _note_gather_order(target.entity_id, kind, source)
    action = pending.action
    log.info(
        "gather_order_target",
        action_id=pending.operation_id,
        action=action,
        target_id=target.entity_id,
        target_class=target.class_name,
        x=target.point[0],
        y=target.point[1],
    )
    try:
        result = await _handle_right_click(
            {
                "type": "right_click",
                "target_id": target.entity_id,
                "expected_class": target.class_name,
                "expected_coords": (int(target.center[0]), int(target.center[1])),
                "spatial_revision": ledger.input_revision,
                "target_camera_revision": ledger.camera_revision,
                "target_capture_id": next(
                    (
                        entry.get("capture_id")
                        for entry in _detected_entities
                        if entry.get("id") == target.entity_id
                    ),
                    None,
                ),
                "intent": f"Send the villager to {kind} ({intent})",
            },
            intent,
        )
    except asyncio.CancelledError:
        if ledger.input_revision < pending.command_revision:
            ledger.pending_assignment = None
            ledger.record_outcome(
                ActionOutcome(pending.operation_id, action, "cancelled", "before click")
            )
        else:
            ledger.record_outcome(
                ActionOutcome(pending.operation_id, action, "uncertain", "click interrupted")
            )
        raise
    if not result.success:
        ledger.pending_assignment = None
        ledger.record_outcome(ActionOutcome(pending.operation_id, action, "failed", result.detail))
        return result
    if source is None:
        ledger.shut_in.note_order(kind, _now())
    if target.class_name == _FARM_CLASS:
        _note_farmer_sent(target)
    refresh = await _refresh_after_input(action, pending.operation_id)
    if not refresh.success:
        return refresh
    return ActionResult(True, "assignment pending workforce confirmation")


# Keys of the default hotkeys: ctrl with this selects up to 60 idle soldiers without
# moving the camera, shift with it any 60 soldiers, also those that fight. The other one
# makes the selection wait for an attack-move target.
_IDLE_ARMY_KEY = ","
_ATTACK_MOVE_KEY = "r"
# The villager's repair command: the third button of its first row.
_REPAIR_KEY = "e"
# The game selects at most 60 units at once; four selections hold the population limit.
_ARMY_SELECTION_LIMIT = 4
# How often, and how long after an input, the command grid is looked at for its answer.
_GRID_LOOKS = 3
_GRID_SETTLE_SECONDS = 0.25
# A minimap reading older than this may no longer show where a player is.
_MINIMAP_MAX_AGE_SECONDS = 10.0


# Idle soldiers looked at to find a scout before giving up.
_SCOUTS_LOOKED_AT = 4
# With several soldiers selected, these held with a click on a picture in the panel take
# every unit of its kind out of the selection.
_UNSELECT_KIND = ("ctrl", "shift")
# This one takes out only the unit of the picture.
_UNSELECT_ONE = ("ctrl",)


@dataclass(frozen=True, slots=True)
class _ArmySelection:
    """Whether a selection holds soldiers and which, or why it couldn't be told."""

    soldiers: bool
    failure: str | None = None
    army: SelectedArmy = field(default_factory=SelectedArmy)

    @property
    def size(self) -> int:
        """How many soldiers it holds: the panel shows no pictures to count for a single one."""
        return max(self.army.soldiers, int(self.soldiers))


_SelectSoldiers: TypeAlias = Callable[[PreviewCapture], Awaitable[_ArmySelection]]

_NO_GRID_CAPTURE = "no frame capture to check the command grid with"


@dataclass(frozen=True, slots=True)
class _ArmyOrders:
    """How many selections of soldiers were ordered, how many soldiers those held, how many
    idle ones stay as a guard, and why ordering stopped early."""

    selections: int = 0
    soldiers: int = 0
    failure: str | None = None
    kept: int = 0

    def followed_by(self, later: "_ArmyOrders") -> "_ArmyOrders":
        """Both as one."""
        return _ArmyOrders(
            self.selections + later.selections,
            self.soldiers + later.soldiers,
            later.failure or self.failure,
            max(self.kept, later.kept),
        )


async def _handle_read_army(_action_dict: dict[str, object], _intent: str) -> ActionResult:
    """See whether any soldier is idle: select the idle ones and look at the grid.

    The selection moves no camera and is left as it is: the next action selects
    what it needs, as after an attack order.
    """
    capture = _preview_capture_fn
    if capture is None:
        return _army_reading_failed(_NO_GRID_CAPTURE)
    selection = await _select_idle_soldiers(capture)
    if selection.failure is not None:
        return _army_reading_failed(selection.failure)
    current_ledger().army = ArmyReading(selection.soldiers, _now(), selection.size)
    log.info("army_read", idle=selection.soldiers, soldiers=selection.size)
    return ActionResult(True, "soldiers are idle" if selection.soldiers else "no soldier is idle")


def _army_reading_failed(reason: str) -> ActionResult:
    current_ledger().defer_action(READ_ARMY, _READING_RETRY_SECONDS, reason)
    return ActionResult(False, f"army not read: {reason}")


async def _handle_attack_army(action_dict: dict[str, object], _intent: str) -> ActionResult:
    """Attack-move the army to an enemy's town on the minimap: all of it while nothing
    keeps it at home, and else every idle soldier. The guard of the base stays.

    Ctrl+comma selects up to 60 idle soldiers without moving the camera, and an
    empty grid after it means none is left. R waits for a target, shown by the
    grid's cancel X; a click on the minimap then gives the order without moving the
    camera, shown by the Stop button (army probe, 2026-12-17).
    """
    color = action_dict.get("color")
    if color not in ENEMY_COLORS:
        return ActionResult(False, f"no attack on {color!r}")
    capture = _preview_capture_fn
    if capture is None:
        return ActionResult(False, _NO_GRID_CAPTURE)
    target = _attack_target(color)
    if isinstance(target, ActionResult):
        return target
    orders = await _order_attackers(target.point, capture)
    return _settle_attack(color, target, orders)


async def _order_attackers(point: tuple[int, int], capture: PreviewCapture) -> _ArmyOrders:
    """Send the whole army to `point`, or the idle soldiers while the others are needed, but
    not the guard of the base.

    Where the whole army should go, none goes without it: on 2026-12-29 the soldiers that
    stood in a river weren't idle, and 19 of 77 went alone. Those that one selection doesn't
    hold are still at home, so they count for the guard.
    """
    state = ledger_policy_state()
    guard = soldiers_to_keep(state)
    if not state.whole_army_free:
        return await _order_army(point, capture, _select_idle_soldiers, keep=guard)
    not_selected = max((state.military or 0) - SELECTION_LIMIT, 0)
    keep = max(guard - not_selected, 0)
    army = await _order_selection(point, capture, _select_any_soldiers, keep=keep)
    if not army.selections:
        return army
    rest = await _order_army(point, capture, _select_idle_soldiers, keep=guard)
    return army.followed_by(rest)


def _attack_target(color: EnemyColor) -> PlayerGroup | ActionResult:
    """Where `color` can be attacked on a fresh minimap reading, or the refusal."""
    ledger = current_ledger()
    reading = ledger.minimap
    if reading is None or _now() - reading.captured_at > _MINIMAP_MAX_AGE_SECONDS:
        return ActionResult(False, "the minimap was not read recently")
    state = ledger_policy_state(ledger)
    target = state.town_of(color)
    if target is None or not eligible(BY_ID[attack_action(color)], state):
        return ActionResult(False, f"no army, or no {color} group on the minimap")
    return target


def _settle_attack(color: EnemyColor, target: PlayerGroup, orders: _ArmyOrders) -> ActionResult:
    """Confirm an attack that ordered soldiers, and note that no soldier is idle.

    Ordering stops once none is, so every attack waits for an army reading that
    finds some again: with no idle soldier which enemy was picked makes no
    difference (game 16 tried the next colour 32 times).
    """
    ledger = current_ledger()
    action = attack_action(color)
    at_home = ledger_policy_state(ledger).soldiers_at_home or 0
    _note_idle_soldiers_ordered(orders)
    if orders.selections == 0:
        return ActionResult(False, orders.failure or "no idle soldier to send")
    detail = (
        f"{orders.selections} selection(s) of soldiers sent to {target.color} at {target.point}"
    )
    if orders.failure is not None:
        detail = f"{detail}; then {orders.failure}"
    ledger.record_outcome(ActionOutcome(ledger.new_operation_id(), action, "confirmed", detail))
    sighting = sighting_of(color, minimap_enemies())
    target_area = target.area if sighting is None else sighting.area
    ledger.targets.note_attack(color, target_area, _now())
    ledger.last_attack = AttackOrder(color, _now(), target_area)
    ledger.travel.note_departure(
        ledger.units_bought.total(), left_behind=max(at_home - orders.soldiers, 0)
    )
    log.info(
        "army_attack_ordered",
        action=action,
        selections=orders.selections,
        soldiers=orders.soldiers,
        left_behind=ledger.travel.left_behind,
        point=target.point,
    )
    return ActionResult(True, detail)


async def _handle_defend_base(_action_dict: dict[str, object], _intent: str) -> ActionResult:
    """Attack-move the soldiers that fight units to the main group of enemies near the
    base: all of them while the base needs them, and else the idle ones.

    Siege units stay where they are. They are slow, and good against buildings only.
    Against ships, and against a group outside the base, the soldiers go to the edge of the
    base only: on 2026-12-29 about 50 walked into a river to reach a ship, and stood there
    for 10 minutes.
    """
    ledger = current_ledger()
    capture = _preview_capture_fn
    if capture is None:
        return ActionResult(False, _NO_GRID_CAPTURE)
    target = ledger.base_watch.posture.intruder
    seen_ago = _now() - ledger.base_watch.last_reading_at
    if target is None or seen_ago > _MINIMAP_MAX_AGE_SECONDS:
        return ActionResult(False, "no enemy moved near the base in the last readings")
    point = _defence_point(target)
    everyone = _ArmyOrders()
    if ledger_policy_state(ledger).full_defence_due:
        everyone = await _order_selection(point, capture, _select_any_fighters)
    rest = await _order_army(point, capture, _select_idle_fighters)
    return _settle_defence(point, everyone, rest)


def _defence_point(intruder: PlayerGroup) -> tuple[int, int]:
    """Where soldiers meet `intruder`: where it is, or at the edge of the base before it."""
    base = ledger_policy_state().own_base
    if base is None or not meets_at_edge(base, intruder):
        return intruder.point
    return edge_towards(base, intruder).point


def _settle_defence(
    point: tuple[int, int], everyone: _ArmyOrders, idle: _ArmyOrders
) -> ActionResult:
    """Confirm a defence that ordered soldiers: `everyone`, wherever they were, and the
    `idle` ones that one selection did not hold."""
    ledger = current_ledger()
    orders = everyone.followed_by(idle)
    _note_idle_soldiers_ordered(orders)
    if orders.selections == 0:
        return ActionResult(False, orders.failure or "no idle soldier to send")
    ledger.defended_at = _now()
    if everyone.selections:
        ledger.all_defended_at = _now()
        ledger.travel.note_call_home(_now())
    detail = f"{orders.selections} selection(s) of soldiers sent to defend at {point}"
    ledger.record_outcome(
        ActionOutcome(ledger.new_operation_id(), DEFEND_BASE, "confirmed", detail)
    )
    log.info(
        "base_defence_ordered",
        selections=orders.selections,
        everyone=bool(everyone.selections),
        point=point,
    )
    return ActionResult(True, detail)


async def _handle_trade(action_dict: dict[str, object], intent: str) -> ActionResult:
    """Trade a few lots at the market, and check on the HUD that they were paid.

    The price changes with every lot, so what the trade brought is only logged.
    """
    spec = BY_ID[str(action_dict["trade"])]
    if rejection := block_reason(spec, ledger_policy_state()):
        return ActionResult(False, rejection)
    if rejection := await _select_building(spec, f"Go to the market ({intent})"):
        return ActionResult(False, rejection)
    before = dict(current_ledger().resources or {})
    ((paid_with, _),) = spec.cost
    for _ in range(_to_int(action_dict.get("lots")) or 1):
        pressed = await execute_action(
            {"type": "press", "key": spec.key, "economic_input": True, "intent": spec.id}
        )
        if not pressed.success:
            return pressed
    if not await _selection_refresh():
        return ActionResult(False, "post-trade HUD refresh unavailable")
    after = dict(current_ledger().resources or {})
    paid = before.get(paid_with, 0) - after.get(paid_with, 0)
    gained = after.get(spec.subject, 0) - before.get(spec.subject, 0)
    log.info("market_trade", trade=spec.id, paid=paid, gained=gained)
    if paid <= 0:
        return ActionResult(False, f"{spec.id}: no {paid_with} was spent")
    return ActionResult(True, f"{spec.id}: {paid} {paid_with} for {gained} {spec.subject}")


async def _handle_gather_army(_action_dict: dict[str, object], _intent: str) -> ActionResult:
    """Attack-move every idle soldier to the meeting point beside the base."""
    ledger = current_ledger()
    capture = _preview_capture_fn
    if capture is None:
        return ActionResult(False, _NO_GRID_CAPTURE)
    point = meeting_point(ledger.minimap.groups) if ledger.minimap is not None else None
    if point is None:
        return ActionResult(False, "no base or no enemy on the minimap to choose a place by")
    comes_home = ledger_policy_state(ledger).army_rests_away
    orders = await _order_army(point, capture, _select_idle_soldiers)
    return _settle_gathering(point, orders, comes_home=comes_home)


def _settle_gathering(
    point: tuple[int, int], orders: _ArmyOrders, *, comes_home: bool
) -> ActionResult:
    """Note that the idle soldiers go to the meeting point, an army that rests away too."""
    _note_idle_soldiers_ordered(orders)
    if orders.failure is not None:
        return ActionResult(False, orders.failure)
    if comes_home:
        current_ledger().travel.note_call_home(_now())
    log.info("army_gathered", selections=orders.selections, comes_home=comes_home, point=point)
    return ActionResult(True, f"{orders.selections} selection(s) of soldiers sent to {point}")


async def _handle_scout(_action_dict: dict[str, object], _intent: str) -> ActionResult:
    """Send one idle soldier to the nearest unseen part of the map near the base."""
    return await _send_scout(current_ledger().base_watch.dark_places())


async def _handle_search_enemy(_action_dict: dict[str, object], _intent: str) -> ActionResult:
    """Send one idle soldier across an unseen part of the map, to find an enemy's town."""
    return await _send_scout(current_ledger().base_watch.search_places())


async def _send_scout(places: Sequence[DarkPlace]) -> ActionResult:
    """Send one idle soldier to the first of `places`."""
    ledger = current_ledger()
    capture = _preview_capture_fn
    if capture is None:
        return ActionResult(False, _NO_GRID_CAPTURE)
    target = next(iter(places), None)
    if target is None:
        return ActionResult(False, "no unseen place to look at")
    failure = await _order_one_soldier(target.point, capture)
    await _look_at_base()
    if failure is not None:
        return ActionResult(False, failure)
    ledger.base_watch.scouts.note_sent(target.place, _now())
    log.info("scout_sent", point=target.point)
    return ActionResult(True, f"one soldier sent to look at {target.point}")


async def _order_one_soldier(point: tuple[int, int], capture: PreviewCapture) -> str | None:
    """Attack-move one idle soldier to a minimap point; why it failed, or None."""
    if not await _select_scout(capture):
        return "no idle soldier to send"
    return await _attack_move(point, capture)


async def _select_scout(capture: PreviewCapture) -> bool:
    """Select one idle soldier that isn't a siege unit: those are slow, and lost alone.

    Comma alone selects a soldier and moves the camera to it; pressed again, the next one.
    """
    ledger = current_ledger()
    for _ in range(_SCOUTS_LOOKED_AT):
        ledger.note_selection_input()
        await execute_action(
            {"type": "press", "key": _IDLE_ARMY_KEY, "intent": "Select one idle soldier"}
        )
        if not await _grid_shows("patrol", capture):
            return False
        named = ledger.selected_name if await _selection_refresh() else None
        if not is_siege_name(named):
            return True
    return False


# Keys of the Town Center's panel, from the game's own key file.
_BELL_KEY = "b"
_BACK_TO_WORK_KEY = "v"


async def _handle_shelter_villagers(_action_dict: dict[str, object], intent: str) -> ActionResult:
    """Ring the town bell: the villagers near the Town Center hide inside buildings."""
    if failure := await _press_at_town_center(_BELL_KEY, f"Ring the town bell ({intent})"):
        return ActionResult(False, failure)
    ledger = current_ledger()
    ledger.shelter.note_bell(_now())
    log.warning("town_bell_rung", villagers=ledger.villagers)
    return ActionResult(True, "the villagers hide inside buildings")


async def _handle_call_villagers_back(_action_dict: dict[str, object], intent: str) -> ActionResult:
    """Send the villagers inside back to work, from each Town Center: the order reaches
    only the buildings near the one that gives it."""
    ledger = current_ledger()
    for _ in range(max(ledger_policy_state(ledger).count_of(WORKER_HOME), 1)):
        if failure := await _press_at_town_center(_BACK_TO_WORK_KEY, f"Back to work ({intent})"):
            return ActionResult(False, failure)
    ledger.shelter.note_call_back()
    log.info("villagers_called_back", idle=ledger.idle_count)
    return ActionResult(True, "the villagers go back to work")


async def _press_at_town_center(key: str, intent: str) -> str | None:
    """Press a key of the Town Center's panel; why no Town Center took it, or None."""
    if failure := await _press_goto(TOWN_CENTER_KEY, (), intent):
        return failure
    if failure := _check_building_selected(WORKER_HOME):
        return failure
    pressed = await execute_action({"type": "press", "key": key, "intent": intent})
    return None if pressed.success else pressed.detail


async def _handle_repair(_action_dict: dict[str, object], intent: str) -> ActionResult:
    """Look at the building most in need of it, and send a villager there if it is damaged."""
    job = current_ledger().next_repair(_now())
    if job is None:
        return ActionResult(False, "no building to look at")
    result = await _look_and_repair(job.building, intent)
    await _look_at_base()
    return result


async def _look_and_repair(building: str, intent: str) -> ActionResult:
    """Show `building` and its life with its "go to" key, and repair it if that is worth it.

    A later look tells whether the repair works: the life rises.
    """
    ledger = current_ledger()
    keys = goto_keys(building)
    if keys is None:
        return ActionResult(False, f"no key shows the {building}")
    standing = ledger_policy_state(ledger).count_of(building)
    for _ in range(ledger.upkeep.buildings_to_pass(building, standing)):
        await _pass_building(*keys)
    if failure := await _press_goto(*keys, f"Look at the {building} ({intent})"):
        return ActionResult(False, failure)
    if rejection := _check_building_selected(building):
        return ActionResult(False, rejection)
    life = ledger.selected_life
    if life is None:
        return ActionResult(False, f"the life of the {building} was not read")
    if life >= WORTH_REPAIR:
        ledger.upkeep.note_in_order(building)
        return ActionResult(True, f"the {building} has {life:.0%} of its life")
    if failure := await _send_repairer(building, intent):
        return ActionResult(False, failure)
    # The panel should now name the villager's new role.
    role = ledger.selected_name if await _selection_refresh() else None
    log.info("repair_ordered", building=building, life=round(life, 2), role=role)
    return ActionResult(True, f"a villager repairs the {building} at {life:.0%} of its life")


async def _send_repairer(building: str, intent: str) -> str | None:
    """Order a villager in view to repair `building`, in the middle of the view; why it
    failed, or None."""
    ledger = current_ledger()
    # A right-click does it. Where the last one changed nothing, the repair key is tried.
    by_key = ledger.upkeep.tries_in_vain(building) % 2 == 1
    ledger.upkeep.note_try(building, _now())
    if failure := await _select_villager(intent):
        return f"no repairer near the {building}: {failure}"
    if not await _spatial_refresh():
        return "no fresh view of the building"
    target = _nearest_to_middle(frozenset({building}))
    if target is None:
        return f"no {building} in view"
    if not by_key:
        return await _order_on(target, "right_click", intent)
    armed = await execute_action({"type": "press", "key": _REPAIR_KEY, "intent": "Repair"})
    return await _order_on(target, "click", intent) if armed.success else armed.detail


async def _handle_finish_building(_action_dict: dict[str, object], intent: str) -> ActionResult:
    """Look at a building that should stand by now, or that needs more builders, and send
    villagers if it doesn't stand."""
    ledger = current_ledger()
    site = ledger.worksites.next_due(_now())
    if site is None:
        return ActionResult(False, "no building to look at")
    ledger.worksites.note_look(site, _now() + _NEXT_LOOK_SECONDS)
    if failure := await _select_site(site, intent):
        return await _send_crew_unseen(site, failure, intent)
    life = ledger.selected_life
    if life is None:
        return ActionResult(False, f"the life of the {site.building} was not read")
    if life >= _FINISHED_LIFE:
        _note_site_finished(site)
        return ActionResult(True, f"the {site.building} stands")
    sent, failure = await _send_crew(site, _crew_missing(site, life), intent)
    if not sent:
        return ActionResult(False, failure)
    _note_crew_sent(site, sent, life)
    return ActionResult(True, f"{sent} more to complete the {site.building} at {life:.0%}")


async def _send_crew_unseen(site: Worksite, failure: str, intent: str) -> ActionResult:
    """Send a crew to a building that no click selects because of `failure`, if it defends the
    base.

    A click selects nothing where nobody of the own side is near. On 2026-12-31 the first
    castle was given up after 3 such looks, and its 650 stone were lost.
    """
    if not _stands_unseen(site):
        return ActionResult(False, failure)
    sent, crew_failure = await _send_crew(site, _crew_missing(site, site.life), intent)
    if not sent:
        return ActionResult(False, f"{failure}; {crew_failure}")
    log.info("crew_sent_unseen", building=site.building, sent=sent, reason=failure)
    return ActionResult(True, f"{sent} sent to the {site.building} that no click selects")


def _stands_unseen(site: Worksite) -> bool:
    """Whether a building that defends the base was paid for at `site`, and nobody saw it yet.

    One that somebody saw before is gone: on 2026-12-31 two crews went to a tower that the
    enemy had destroyed.
    """
    seen_before = site.life > 0
    paid = _purchase_of(site) is not None
    return site.building in DEFENSIVE_BUILDINGS and paid and not seen_before


async def _select_site(site: Worksite, intent: str) -> str | None:
    """Select the building at `site`; why no view shows it, or None.

    The minimap brings back the view it was placed in: on 2026-12-30 a castle stood too far
    from the Town Center to be seen from there, and was given up. Without such a view, a
    site is known by its way from the Town Center it was placed at. Where several stand,
    each press of their key shows another one, so the site is looked for at each of them.
    """
    if site.view is not None:
        return await _move_view(site.view.minimap_point) or await _select_building_at(
            site.view.place, site.building, intent
        )
    failure: str | None = "no Town Center to look from"
    for _ in range(max(ledger_policy_state().count_of(WORKER_HOME), 1)):
        failure = await _select_site_in_next_view(site, intent)
        if failure is None:
            return None
    return failure


async def _select_site_in_next_view(site: Worksite, intent: str) -> str | None:
    """Show the next Town Center and select what stands at `site` from there."""
    await _look_at_base()
    if not await _spatial_refresh():
        return "no fresh view of the base"
    place = _place_of(site)
    if place is None:
        return _not_in_view(site)
    return await _select_building_at(place, site.building, intent)


def _place_of(site: Worksite) -> tuple[int, int] | None:
    """Where `site` is in this view, or None when it can't be clicked there."""
    if site.view is not None and site.view.minimap_point == current_ledger().view_point:
        return site.view.place
    place = None if site.offset is None else _place_at(site.offset)
    return place if place is not None and _layout().on_map(place) else None


async def _select_building_at(place: tuple[int, int], building: str, intent: str) -> str | None:
    """Click a building where it was placed; why the panel doesn't name it, or None."""
    clicked = await execute_action(
        {
            "type": "click",
            "x": place[0],
            "y": place[1],
            "expected_class": building,
            "intent": f"Look at the {building} ({intent})",
        }
    )
    if not clicked.success:
        return clicked.detail
    if not await _selection_refresh():
        return "selection unread after the click"
    return _selection_rejection(building)


def _crew_missing(site: Worksite, life: float) -> int:
    """How many more builders the building at `site` needs, with this share of its life."""
    return max(_crew_for(site.building, life) - site.builders, 1)


async def _send_crew(site: Worksite, crew: int, intent: str) -> tuple[int, str]:
    """Order `crew` villagers to complete `site`, one after another. How many go, and why no
    more do."""
    for sent in range(crew):
        if failure := await _send_builder(site, intent):
            log.info("crew_incomplete", building=site.building, sent=sent, of=crew, reason=failure)
            return sent, failure
    return crew, ""


async def _send_builder(site: Worksite, intent: str) -> str | None:
    """Order one villager to complete `site`; why it failed, or None."""
    if failure := await _select_villager_here_or_at_base(intent, _place_of(site)):
        return failure
    if failure := await _show_site(site):
        return failure
    place = _place_of(site)
    if place is None:
        return _not_in_view(site)
    ordered = await execute_action(
        {
            "type": "right_click",
            "x": place[0],
            "y": place[1],
            "expected_class": site.building,
            "intent": f"Complete the {site.building} ({intent})",
        }
    )
    if not ordered.success:
        return ordered.detail
    log.info("building_resumed", building=site.building, x=place[0], y=place[1])
    return None


async def _show_site(site: Worksite) -> str | None:
    """Bring `site` into view, with a villager selected; why that failed, or None."""
    if _place_of(site) is not None:
        return None
    if site.view is None:
        return _not_in_view(site)
    return await _look_at(site.view.minimap_point)


def _not_in_view(site: Worksite) -> str:
    return f"the place of the {site.building} is not in view"


def _note_crew_sent(site: Worksite, crew: int, life: float) -> None:
    """Give the building its construction time again, from now on."""
    next_look = _next_look(site.building, crew + site.builders)
    current_ledger().worksites.note_crew(site, life, _now(), next_look)
    _renew_purchase(site)


def _renew_purchase(site: Worksite) -> None:
    """Keep the building from being bought again while a crew is at `site`. Somebody paid for
    it, even if nobody saw that."""
    ledger = current_ledger()
    paid = ledger.building_purchases.get(site.building)
    if paid is None:
        _, cap = ledger.population or (0, 0)
        paid = _PurchasedBuilding(site.operation_id, _ids_in_view(site.building), cap)
    if paid.operation_id == site.operation_id:
        ledger.building_purchases[site.building] = replace(paid, purchased_at=_now())


def _note_site_finished(site: Worksite) -> None:
    """Count a building whose panel shows that it stands."""
    ledger = current_ledger()
    ledger.worksites.finish(site.operation_id)
    if _purchase_of(site) is not None:
        record_confirmed_buildings([site.building])
        return
    ledger.count_building(site.building)
    ledger.buildings_confirmed.add(site.building)


def _purchase_of(site: Worksite) -> _PurchasedBuilding | None:
    """What was paid for `site`, or None once it was given up before anybody saw it."""
    purchase = current_ledger().building_purchases.get(site.building)
    if purchase is None or purchase.operation_id != site.operation_id:
        return None
    return purchase


async def _handle_aim_siege(_action_dict: dict[str, object], intent: str) -> ActionResult:
    """Order a siege unit at the enemy the army was last sent to to attack a building there.

    An attack-move leaves such a unit packed. An order against a building makes it set
    itself up in range.
    """
    ledger = current_ledger()
    order = ledger.last_attack
    enemy = None if order is None else ledger_policy_state(ledger).town_of(order.color)
    if enemy is None:
        return ActionResult(False, "no enemy the army was sent to")
    ledger.siege.note_try(_now())
    failure = await _move_view(enemy.point) or await _aim_siege_in_view(intent)
    await _look_at_base()
    if failure is not None:
        return ActionResult(False, failure)
    ledger.siege.worked = True
    log.info("siege_aimed", point=enemy.point)
    return ActionResult(True, "a siege unit attacks a building")


async def _aim_siege_in_view(intent: str) -> str | None:
    """Select a siege unit in view and send it against a building; why not, or None."""
    unit = _nearest_to_middle(NEEDS_TARGET)
    if unit is None:
        return "no siege unit in view at the enemy"
    if failure := await _select_unit(
        unit.entity_id, unit.class_name, f"Select a siege unit ({intent})"
    ):
        return failure
    if not await _spatial_refresh():
        return "no fresh view of the enemy"
    target = _nearest_to_middle(GATE_BUILDING_CLASSES)
    if target is None:
        return "no building in view"
    return await _order_on(target, "right_click", intent)


async def _select_unit(entity_id: str, class_name: str, intent: str) -> str | None:
    """Click a detected unit and check that the panel names it; why it failed, or None."""
    ledger = current_ledger()
    selected = await execute_action(
        {
            "type": "click",
            "target_id": entity_id,
            "expected_class": class_name,
            "spatial_revision": ledger.input_revision,
            "target_camera_revision": ledger.camera_revision,
            "intent": intent,
        }
    )
    if not selected.success:
        return selected.detail
    if not await _selection_refresh():
        return "selection unread after the click"
    # The panel can say more than the class, such as "Trebuchet (Packed)".
    shown = ledger.selected_unit or ""
    if ledger.selected_at_revision == ledger.input_revision and class_name in shown:
        return None
    return f"{class_name} not selected, but {shown!r}"


async def _order_on(
    target: ClickTarget, button: Literal["click", "right_click"], intent: str
) -> str | None:
    """Give the selected unit an order on `target`; why it failed, or None."""
    ledger = current_ledger()
    ordered = await execute_action(
        {
            "type": button,
            "target_id": target.entity_id,
            "expected_class": target.class_name,
            "expected_coords": (int(target.center[0]), int(target.center[1])),
            "spatial_revision": ledger.input_revision,
            "target_camera_revision": ledger.camera_revision,
            "intent": intent,
        }
    )
    return None if ordered.success else ordered.detail


def _nearest_to_middle(classes: frozenset[str]) -> ClickTarget | None:
    """The detected thing of `classes` nearest the middle of the view that a click reaches."""
    width, height = _window_size()
    return nearest_target(_detected_entities, classes, (width / 2, height / 2), _layout())


def _note_idle_soldiers_ordered(orders: _ArmyOrders) -> None:
    """Note that no soldier is idle but the guard, and that all those bought so far have an
    order."""
    if orders.selections == 0 and orders.failure is not None:
        return
    ledger = current_ledger()
    ledger.army = ArmyReading(idle=orders.kept > 0, at=_now(), soldiers=orders.kept)
    ledger.soldiers_ordered = ledger.units_bought.total()


async def _order_army(
    point: tuple[int, int], capture: PreviewCapture, select: _SelectSoldiers, *, keep: int = 0
) -> _ArmyOrders:
    """Order idle soldiers to a minimap point a selection at a time, until `select` finds
    no more than the `keep` that stay."""
    orders = _ArmyOrders()
    for _ in range(_ARMY_SELECTION_LIMIT):
        one = await _order_selection(point, capture, select, keep=keep)
        orders = orders.followed_by(one)
        if not one.selections:
            break
    return orders


async def _order_selection(
    point: tuple[int, int], capture: PreviewCapture, select: _SelectSoldiers, *, keep: int = 0
) -> _ArmyOrders:
    """Order the soldiers that `select` finds to a minimap point, all but `keep` of them.

    Where the panel can't be read nobody can be taken out, so all of them go.
    """
    selection = await select(capture)
    if not selection.soldiers:
        return _ArmyOrders(failure=selection.failure)
    if 0 < selection.army.soldiers <= keep:
        return _ArmyOrders(kept=selection.size)
    leaving = await _without_guard(selection, keep, select, capture)
    if failure := await _attack_move(point, capture):
        return _ArmyOrders(failure=failure)
    return _ArmyOrders(1, leaving.size, kept=max(selection.size - leaving.size, 0))


async def _without_guard(
    selection: _ArmySelection, guard: int, select: _SelectSoldiers, capture: PreviewCapture
) -> _ArmySelection:
    """What `select` selected, with `guard` of its fighters taken out.

    The last pictures go first, as those after a picture that goes move up. If the clicks on
    the panel don't do what they should, all of them stay in from then on: an attack without
    a guard is better than one with a few soldiers.
    """
    ledger = current_ledger()
    if guard == 0 or selection.army.fighters == 0 or ledger.unit_clicks_fail:
        return selection
    staying = selection.army.fighting[-guard:]
    await _click_holding(_UNSELECT_ONE, *reversed(staying))
    left = read_selected_army(await capture(time.monotonic() + _GRID_SETTLE_SECONDS))
    if left.soldiers == selection.army.soldiers - len(staying):
        log.info("guard_stays", soldiers=len(staying), leaving=left.soldiers)
        return replace(selection, army=left)
    ledger.unit_clicks_fail = True
    log.warning("unit_click_failed", before=selection.army.soldiers, after=left.soldiers)
    return await select(capture)


async def _select_idle_soldiers(capture: PreviewCapture) -> _ArmySelection:
    """Select up to 60 idle soldiers."""
    return await _select_soldiers("ctrl", "Select idle soldiers", capture)


async def _select_any_soldiers(capture: PreviewCapture) -> _ArmySelection:
    """Select up to 60 soldiers, also those that fight."""
    return await _select_soldiers("shift", "Select the army", capture)


async def _select_any_fighters(capture: PreviewCapture) -> _ArmySelection:
    """Select up to 60 soldiers, also those that fight, without the siege units."""
    return await _without_siege(_select_any_soldiers, capture)


async def _select_idle_fighters(capture: PreviewCapture) -> _ArmySelection:
    """Select up to 60 idle soldiers, without the siege units."""
    return await _without_siege(_select_idle_soldiers, capture)


async def _select_soldiers(modifier: str, intent: str, capture: PreviewCapture) -> _ArmySelection:
    """Press a key that selects soldiers: the command grid shows Patrol when it did."""
    current_ledger().note_selection_input()
    selected = await execute_action(
        {"type": "press", "key": _IDLE_ARMY_KEY, "modifiers": [modifier], "intent": intent}
    )
    if not selected.success:
        return _ArmySelection(soldiers=False, failure=selected.detail)
    frame = await _frame_showing("patrol", capture)
    if frame is None:
        return _ArmySelection(soldiers=False)
    return _ArmySelection(soldiers=True, army=read_selected_army(frame))


async def _without_siege(select: _SelectSoldiers, capture: PreviewCapture) -> _ArmySelection:
    """What `select` selects, with the siege units taken out, one kind after another.

    No soldiers are left where only siege units were selected. If a click on the panel
    doesn't do what it should, all of them stay in from then on: a defence with rams in
    it is better than none.
    """
    ledger = current_ledger()
    selection = await select(capture)
    while selection.army.siege and not ledger.panel_clicks_fail:
        if selection.army.fighters == 0:
            return replace(selection, soldiers=False)
        await _click_holding(_UNSELECT_KIND, selection.army.siege[0])
        left = read_selected_army(await capture(time.monotonic() + _GRID_SETTLE_SECONDS))
        if not left.lost_only_siege_of(selection.army):
            ledger.panel_clicks_fail = True
            log.warning("panel_click_failed", before=selection.army, after=left)
            return await select(capture)
        selection = replace(selection, army=left)
    return selection


async def _click_holding(modifiers: Sequence[str], *points: tuple[int, int]) -> None:
    """Left-click frame points that move no camera with modifier keys held."""
    held = _mac_chord(modifiers, "")[0] if _platform == "macos" else list(modifiers)
    for name in held:
        pyautogui.keyDown(name)
    try:
        for point in points:
            await _click_frame_point(point)
    finally:
        for name in reversed(held):
            pyautogui.keyUp(name)


async def _attack_move(point: tuple[int, int], capture: PreviewCapture) -> str | None:
    """Order the selected soldiers to attack-move to a minimap point; why not, or None."""
    armed = await execute_action(
        {"type": "press", "key": _ATTACK_MOVE_KEY, "intent": "Wait for an attack-move target"}
    )
    if not armed.success:
        return armed.detail
    if not await _grid_shows("cancel", capture):
        return "attack-move did not wait for a target"
    await _click_frame_point(point)
    log.info("attack_move_click", x=point[0], y=point[1])
    if await _grid_shows("stop", capture):
        return None
    await _cancel_attack_move(capture)
    return "no Stop button after the minimap click"


async def _grid_shows(icon: CommandIcon, capture: PreviewCapture) -> bool:
    """Whether the command grid comes to show `icon` within a few looks."""
    return await _frame_showing(icon, capture) is not None


async def _frame_showing(icon: CommandIcon, capture: PreviewCapture) -> np.ndarray | None:
    """The first of a few frames whose command grid shows `icon`, or None."""
    for _ in range(_GRID_LOOKS):
        frame = await capture(time.monotonic() + _GRID_SETTLE_SECONDS)
        if shows(frame, icon):
            return frame
    return None


async def _cancel_attack_move(capture: PreviewCapture) -> None:
    """Click the cancel X if attack-move still waits for a target. Never Escape."""
    frame = await capture(time.monotonic())
    point = icon_point("cancel", len(frame))
    if point is None or not shows(frame, "cancel"):
        return
    await _click_frame_point(point)
    log.info("attack_move_cancelled")


async def _click_frame_point(point: tuple[int, int]) -> None:
    """Left-click a frame point that moves no camera, such as the minimap or a button."""
    current_ledger().note_input()
    await _mouse_click(*_translate(*point), "left")


# Dispatch table: action type -> handler
_ACTION_HANDLERS: dict[
    str,
    Callable[[dict[str, object], str], Awaitable[ActionResult]],
] = {
    "click": _handle_click,
    "right_click": _handle_right_click,
    "press": _handle_press,
    "build": _handle_build,
    "research": _handle_research,
    "queue_villager": _handle_queue_villager,
    "train_unit": _handle_train_unit,
    "assign_idle": _handle_assign_idle,
    "reassign": _handle_reassign,
    "attack_army": _handle_attack_army,
    "defend_base": _handle_defend_base,
    "gather_army": _handle_gather_army,
    "scout": _handle_scout,
    "search_enemy": _handle_search_enemy,
    "repair": _handle_repair,
    "shelter_villagers": _handle_shelter_villagers,
    "call_villagers_back": _handle_call_villagers_back,
    "finish_building": _handle_finish_building,
    "aim_siege": _handle_aim_siege,
    "trade": _handle_trade,
    "read_unique_unit": _handle_read_unique_unit,
    "read_army": _handle_read_army,
    "drag": _handle_drag,
    "scroll": _handle_scroll,
    "detect": _handle_detect,
    "wait": _handle_wait,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def execute_action(action: dict[str, object] | Action) -> ActionResult:
    """Execute a single action from LLM output."""
    # Normalize to dict — isinstance(BaseModel) narrows the type for pyright,
    # which `hasattr` does not.
    if isinstance(action, BaseModel):
        # pyright 1.1.409 fails to narrow `dict[str, object] | Action` to the
        # BaseModel branch here when Action is an Annotated discriminated union.
        action_dict = cast(
            "dict[str, object]",
            action.model_dump(),  # pyright: ignore[reportAttributeAccessIssue]
        )
    else:
        validated = validate_action(action)
        if not validated:
            log.warning("invalid_action", action=action)
            return ActionResult(False, "invalid action format")
        action_dict = cast("dict[str, object]", validated.model_dump())

    action_type_raw = action_dict.get("type", "")
    intent_raw = action_dict.get("intent", "")
    action_type = action_type_raw if isinstance(action_type_raw, str) else ""
    intent = intent_raw if isinstance(intent_raw, str) else ""

    handler = _ACTION_HANDLERS.get(action_type)
    if not handler:
        log.warning("unknown_action", action_type=action_type, action=action_dict)
        return ActionResult(False, f"unknown action type '{action_type}'")

    try:
        # Refresh window offset, input scale and platform before each action
        rect = _refresh_input_geometry()
        if withheld := _withheld_input():
            return withheld

        result = await handler(action_dict, intent)

        # Move cursor to window center to prevent AoE2 edge-scrolling.
        # Leaving the cursor near screen edges causes camera drift during delays.
        if rect:
            width, height = _size_of(rect)
            pyautogui.moveTo(*_translate(width // 2, height // 2))

        # Small delay between actions for stability
        await asyncio.sleep(config.action_delay)
        return result

    except KeyError as e:
        log.error("missing_action_param", action=action_dict, missing=str(e))
        return ActionResult(False, f"missing parameter: {e}")
    except Exception as e:
        log.error("action_failed", action=action_dict, error=str(e))
        return ActionResult(False, f"execution error: {e}")


def as_dict(action: dict[str, object] | Action) -> dict[str, object]:
    """Plain-dict view of an action for inspection (models are dumped)."""
    if isinstance(action, BaseModel):
        return cast("dict[str, object]", action.model_dump())
    return action


def _moves_camera(action_dict: dict[str, object]) -> bool:
    return action_dict.get("type") == "press" and (
        bool(action_dict.get("rescan")) or str(action_dict.get("key", "")).lower() in CAMERA_KEYS
    )


def _uses_raw_coords_only(action_dict: dict[str, object]) -> bool:
    """A click resolved purely from literal x/y — the form camera moves break."""
    return (
        action_dict.get("type") in ("click", "right_click")
        and action_dict.get("x") is not None
        and not action_dict.get("target_id")
        and not action_dict.get("target_class")
        and not action_dict.get("auto_placement")
    )


async def execute_actions(actions: Sequence[dict[str, object] | Action]) -> list[ActionResult]:
    """Execute a list of actions sequentially.

    A raw-coordinate click after a camera-moving press in the same batch is
    refused instead of executed: its x/y were computed from the pre-move frame
    and land on arbitrary terrain (run 8, F-33 — villagers walked to nothing).
    The failure detail teaches the LLM to name targets instead.

    On macOS the game is never pulled back to the front here: switching away is how
    a person stops the agent, so the batch is refused instead.
    """
    if game_platform() == "macos":
        if not game_in_front():
            log.warning("input_withheld", reason="game_not_in_front", actions=len(actions))
            return [ActionResult(False, GAME_NOT_IN_FRONT)]
    elif not ensure_game_focused():
        log.warning("could_not_focus_before_actions")
        await asyncio.sleep(0.5)
        ensure_game_focused()

    results: list[ActionResult] = []
    camera_moved = False
    for action in actions:
        preview = as_dict(action)
        if camera_moved and _uses_raw_coords_only(preview):
            log.warning("stale_coords_rejected", intent=preview.get("intent", ""))
            results.append(ActionResult(False, STALE_COORDS_DETAIL))
            continue
        result = await execute_action(action)
        results.append(result)
        if not result.success:
            break
        camera_moved = camera_moved or _moves_camera(preview)
    return results
