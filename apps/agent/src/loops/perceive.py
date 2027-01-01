"""The perceive clock: one frame in, one `Perception` out.

The only writer of `memory.game_state` and the build gates, so "how old is this
reading" has one answer. Input-triggered spatial refreshes also read the HUD.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

from ..config import config
from ..entity_snapshot import snapshot_entities
from ..entity_utils import extract_attrs
from ..executor import (
    confirmed_building_counts,
    confirmed_buildings,
    current_ledger,
    get_detected_entities,
    hud_reading_superseded,
    ledger_policy_state,
    minimap_enemies,
    observe_age,
    observe_hud,
    paid_research,
    record_observed_buildings,
    set_detected_entities,
    set_ground_frame,
    units_bought,
    villagers_ordered,
)
from ..goals import THREAT_CLASSES
from ..policy.state import from_game_state
from ..screen import save_screenshot
from ..turn_timing import PERCEIVE_LOOP, TickTimings
from ..window import ensure_game_focused, is_game_running

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from detection.inference.ownership import Owner

    from ..executor import ActionLedger
    from ..goals import GoalManager
    from ..memory import AgentMemory
    from ..policy.state import PolicyState
    from ..resource_ocr import ResourceReadings
    from .context import LoopContext
    from .snapshot import Perception, SpatialRefresh
    from .source import GameSource, RawSpatial, Sighting, StreamCapture

log = structlog.stdlib.get_logger()

# Consecutive focus failures before the run aborts as "lost_focus". Run 1 burned
# 12 of 30 iterations on an unfocusable window with no end-reason label (F-1).
_MAX_FOCUS_FAILURES = 15
_FOCUS_RETRY_DELAY = 1.0
_DETECTION_INTERVAL = 0.2
_HUD_INTERVAL = 0.5
_DETECT_DRAIN_TIMEOUT = 12.0


async def perceive_loop(ctx: LoopContext) -> None:
    """Gate, perceive, pace — until something ends the game. `max_iterations`
    bounds frames: this is the loop that always runs, so it is what to count."""
    from .source import GameSource

    if isinstance(ctx.source, GameSource):
        await _stream_perceive_loop(ctx, ctx.source)
        return
    tick = 0
    while not ctx.stopping:
        if not await _wait_until_playable(ctx):
            return
        request = ctx.frames.pending_spatial_refresh()
        if request is not None:
            await _refresh_spatial_once(ctx, request)
            continue
        tick += 1
        await perceive_hud_once(ctx, tick)
        if ctx.stopping:
            return
        capture_task = asyncio.create_task(perceive_once(ctx, tick))
        refresh_task = asyncio.create_task(ctx.frames.wait_for_spatial_request())
        stop_task = asyncio.create_task(ctx.stop.wait())
        try:
            done, _pending = await asyncio.wait(
                {capture_task, refresh_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_task in done and capture_task not in done:
                capture_task.cancel()
                await asyncio.gather(capture_task, return_exceptions=True)
                return
            if refresh_task in done and capture_task not in done:
                capture_task.cancel()
                await asyncio.gather(capture_task, return_exceptions=True)
                log.info("background_perception_preempted", frame_tick=tick)
                await _refresh_spatial_once(ctx, refresh_task.result())
                tick -= 1  # A canceled frame was never published.
                continue
            await capture_task
        finally:
            refresh_task.cancel()
            stop_task.cancel()
            await asyncio.gather(refresh_task, stop_task, return_exceptions=True)
        if ctx.max_iterations is not None and tick >= ctx.max_iterations:
            ctx.request_stop("iterations_exhausted")
            return
        if ctx.frames.pending_spatial_refresh() is None:
            await ctx.frames.wait_for_due(config.perceive_interval)


async def _stream_perceive_loop(ctx: LoopContext, source: GameSource) -> None:
    """Latest-frame lanes: capture never waits for OCR or detector inference."""
    tick = 0
    next_capture = time.monotonic()
    next_detection = next_capture
    next_hud = next_capture
    capture_task: asyncio.Task[StreamCapture] | None = None
    detect_task: asyncio.Task[RawSpatial | None] | None = None
    hud_task: asyncio.Task[Sighting | None] | None = None
    pending_detection: StreamCapture | None = None
    pending_hud: StreamCapture | None = None
    refresh_task: asyncio.Task[asyncio.Future[SpatialRefresh]] | None = None
    stop_task = asyncio.create_task(ctx.stop.wait())
    try:
        if not await _wait_until_playable(ctx):
            return
        while not ctx.stopping:
            now = time.monotonic()
            if capture_task is None and now >= next_capture:
                capture_task = asyncio.create_task(source.capture_stream())
                next_capture = max(
                    next_capture + config.perceive_interval, now + config.perceive_interval
                )
            if refresh_task is None:
                refresh_task = asyncio.create_task(ctx.frames.wait_for_spatial_request())
            active: set[asyncio.Task[object]] = {stop_task, refresh_task}
            for task in (capture_task, detect_task, hud_task):
                if task is not None:
                    active.add(task)
            done, _ = await asyncio.wait(
                active,
                timeout=(
                    None if capture_task is not None else max(0.0, next_capture - time.monotonic())
                ),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_task in done:
                return
            if refresh_task in done:
                request = refresh_task.result()
                refresh_task = None
                await _refresh_spatial_once(ctx, request)
                continue
            if detect_task is not None and detect_task in done:
                raw = detect_task.result()
                detect_task = None
                if raw is not None:
                    sighting = await source.integrate_spatial(raw)
                    if sighting is not None:
                        _publish_spatial(ctx, sighting.frame.tick, sighting)
            if hud_task is not None and hud_task in done:
                sighting = hud_task.result()
                hud_task = None
                if sighting is not None:
                    _publish_hud(ctx, sighting.frame.tick, sighting)
            if capture_task is not None and capture_task in done:
                capture = capture_task.result()
                capture_task = None
                tick += 1
                if ctx.max_iterations is not None and tick >= ctx.max_iterations:
                    ctx.request_stop("iterations_exhausted")
                if capture.pixels.captured_at >= next_detection:
                    pending_detection = capture
                    next_detection = capture.pixels.captured_at + _DETECTION_INTERVAL
                if capture.pixels.captured_at >= next_hud:
                    pending_hud = capture
                    next_hud = capture.pixels.captured_at + _HUD_INTERVAL
            if ctx.frames.background_allowed():
                if detect_task is None and pending_detection is not None:
                    detect_task = asyncio.create_task(
                        source.detect_stream(pending_detection, pending_detection.capture_id)
                    )
                    pending_detection = None
                if hud_task is None and pending_hud is not None:
                    hud_task = asyncio.create_task(
                        source.read_stream_hud(pending_hud, pending_hud.capture_id)
                    )
                    pending_hud = None
    finally:
        tasks: list[asyncio.Task[object]] = []
        for task in (capture_task, hud_task, refresh_task, stop_task):
            if task is not None:
                task.cancel()
                tasks.append(task)
        for task in tasks:
            await asyncio.gather(task, return_exceptions=True)
        # Detector work may be running inside a thread. Cancelling its coroutine
        # would release our capacity while that inference kept running unseen.
        if detect_task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(detect_task), timeout=_DETECT_DRAIN_TIMEOUT)
            except TimeoutError:
                log.error("detector_shutdown_drain_timed_out", seconds=_DETECT_DRAIN_TIMEOUT)
                detect_task.cancel()
                await asyncio.gather(detect_task, return_exceptions=True)
            except Exception as exc:
                log.warning("detector_shutdown_failed", error=repr(exc))


# Owners that rule out a building being ours. Buildings are almost never classified
# "own": live, a finished lumber camp read own in 0 of 332 frames, so it was never
# confirmed and its purchase expired.
_FOREIGN_OWNERS = frozenset({"ally", "enemy"})


def _possibly_ours(
    entities: Iterable[object], ownership: Mapping[str, tuple[Owner, float]]
) -> frozenset[tuple[str, str]]:
    """IDs and classes of entities not classified as another player's."""
    found: set[tuple[str, str]] = set()
    for entity in entities:
        attrs = extract_attrs(entity)
        owner = ownership.get(attrs.entity_id)
        if owner is None or owner[0].value not in _FOREIGN_OWNERS:
            found.add((attrs.entity_id, attrs.class_name))
    return frozenset(found)


async def _refresh_spatial_once(ctx: LoopContext, request: asyncio.Future[SpatialRefresh]) -> None:
    """Service an input-triggered capture before starting another full OCR pass."""
    timings = TickTimings()
    try:
        skip_selection = ctx.frames.skip_selection(request)
        if skip_selection:
            refresh = await ctx.source.capture_spatial(timings, skip_selection=True)
        else:
            refresh = await ctx.source.capture_spatial(
                timings, selection_only=ctx.frames.selection_only(request)
            )
        if refresh.spatial_valid and refresh.sighting is not None:
            _publish_spatial(ctx, refresh.sighting.frame.tick, refresh.sighting)
        elif (
            refresh.spatial_valid
            and refresh.entities is not None
            and snapshot_entities(get_detected_entities()) != refresh.entities
        ):
            set_detected_entities(refresh.entities)
            set_ground_frame(refresh.screenshot)
        if refresh.spatial_valid and refresh.hud_readings and refresh.sighting is None:
            sync_world_state(
                ctx.memory,
                ctx.goal_manager,
                refresh.hud_readings,
                captured_at=refresh.captured_at,
                input_revision=refresh.input_revision,
            )
            if ctx.ledger is not None:
                save_action_evidence(ctx, refresh.screenshot)
        if ctx.ledger is not None and not skip_selection:  # It didn't read the selection.
            ctx.ledger.selected_unit = refresh.selected_unit
            ctx.ledger.selected_job = refresh.selected_job
            ctx.ledger.selected_name = refresh.selected_name
            ctx.ledger.selected_at_revision = refresh.input_revision
            ctx.ledger.note_selected_life(refresh.selected_life, refresh.captured_at)
        ctx.frames.complete_spatial_refresh(request, refresh)
    finally:
        log.info(
            "spatial_refresh_latency",
            total_ms=round(timings.total_ms),
            **{f"{name}_ms": round(value) for name, value in timings.phases.items()},
        )


async def perceive_hud_once(ctx: LoopContext, tick: int) -> None:
    """Publish known economy facts without granting any spatial click authority."""
    timings = TickTimings()
    sighting = await ctx.source.capture_hud(tick, timings)
    if sighting is None:
        return
    _publish_hud(ctx, tick, sighting)


def _publish_hud(ctx: LoopContext, tick: int, sighting: Sighting) -> None:
    frame = sighting.frame
    if frame.result is not None:
        ctx.request_stop(frame.result)
        return
    if ctx.ledger is not None and frame.economic_revision != ctx.ledger.economic_revision:
        return
    if ctx.ledger is not None:
        ctx.ledger.observe_players_out(frame.players_out)
        _note_minimap(ctx.ledger, frame)
        if frame.attack_warned:
            ctx.ledger.note_attack_message(frame.captured_at)
    if not frame.hud_readings or not _apply_hud(ctx, tick, frame):
        return
    world = _world_state(ctx, frame.captured_at, hud_captured_at=frame.captured_at)
    ctx.frames.put_hud(
        replace(
            frame,
            world=replace(world, captured_at=frame.captured_at, spatial_valid=False),
            alarm=ctx.memory.game_state.under_attack and _alarm_calls_the_executor(),
        )
    )
    log.info("hud_observation_published", frame_tick=tick, age_ms=round(frame.age_ms))


def _note_minimap(ledger: ActionLedger, frame: Perception) -> None:
    """Pass on what the frame shows of the map; a frame can come without either reading."""
    if frame.minimap is not None:
        ledger.observe_minimap(frame.minimap, frame.captured_at)
    if frame.surroundings is not None:
        ledger.observe_surroundings(frame.surroundings, frame.captured_at)


def _apply_hud(ctx: LoopContext, tick: int, frame: Perception) -> bool:
    """Take the frame's HUD reading into the state and the goals. False when it was old."""
    applied = sync_world_state(
        ctx.memory,
        ctx.goal_manager,
        frame.hud_readings,
        captured_at=frame.hud_read_at,
        input_revision=frame.input_revision,
    )
    if applied:
        ctx.goal_manager.evaluate_progress(
            ctx.memory.game_state, tick, frozenset(frame.hud_readings)
        )
    return applied


def _world_state(ctx: LoopContext, captured_at: float, *, hud_captured_at: float) -> PolicyState:
    """The facts to decide on: the ledger's, as old as the HUD reading they came from, or
    the memory's in a run without a ledger."""
    if ctx.ledger is not None:
        return ledger_policy_state(ctx.ledger, captured_at=hud_captured_at)
    return from_game_state(
        ctx.memory.game_state,
        captured_at=captured_at,
        known_resources=ctx.goal_manager.observed_resource_fields,
    )


def _alarm_raised(
    ctx: LoopContext, entities: list[object], ownership: Mapping[str, tuple[Owner, float]]
) -> bool:
    """Whether the base is under attack, by the evidence of the decider in charge.

    The needs go by the posture. The ladder counts enemy units in view, which only a
    verified profile can tell apart.
    """
    if config.decider == "needs":
        return ctx.ledger is not None and ctx.ledger.base_watch.posture.posture == "attack"
    return bool(entities) and ctx.goal_manager.check_alarm(entities, ownership)


def _alarm_calls_the_executor() -> bool:
    """Whether an alarm hands the game to the LLM executor. The needs decide on the
    defence themselves, and would stand still meanwhile."""
    return config.decider == "ladder"


async def _wait_until_playable(ctx: LoopContext) -> bool:
    """Block until the window is focused. False means the run is over.

    Retries are not billed as frames: an unplayable window is not a turn.
    """
    failures = 0
    while not ctx.stopping:
        if not is_game_running():
            log.error("game_not_found", message="AoE2 window not found")
            ctx.request_stop("game_not_found")
            return False
        if ensure_game_focused():
            return True
        failures += 1
        if failures >= _MAX_FOCUS_FAILURES:
            log.error("focus_lost_giving_up", failures=failures)
            ctx.request_stop("lost_focus")
            return False
        log.warning("could_not_focus_game", failures=failures)
        await asyncio.sleep(_FOCUS_RETRY_DELAY)
    return False


async def perceive_once(ctx: LoopContext, tick: int) -> None:
    """One pass: capture, sync the state it feeds, publish the frame."""
    with ctx.latency.tick(PERCEIVE_LOOP, tick) as timings:
        sighting = await ctx.source.capture(tick, timings)
        _publish_spatial(ctx, tick, sighting)


def _publish_spatial(ctx: LoopContext, tick: int, sighting: Sighting) -> None:
    frame = sighting.frame
    if _camera_moved_since(ctx, frame):
        ctx.frames.request_now()
        return
    if _brings_newer_hud(ctx, frame):
        _apply_hud(ctx, tick, frame)
    if ctx.ledger is not None:
        save_action_evidence(ctx, frame.screenshot)
        ctx.ledger.spatial_valid = True
        _note_minimap(ctx.ledger, frame)

    entities = list(frame.entities)
    alarm = _alarm_raised(ctx, entities, sighting.ownership)
    ctx.memory.game_state.under_attack = alarm
    record_observed_buildings(_possibly_ours(entities, sighting.ownership))
    ctx.memory.game_state.buildings_seen = confirmed_buildings()
    ctx.memory.game_state.building_counts = confirmed_building_counts()
    world = _world_in_view(ctx, frame, entities, sighting.ownership)
    set_detected_entities(frame.entities)
    set_ground_frame(frame.screenshot)
    ctx.frames.put_spatial(
        replace(
            frame,
            alarm=alarm and _alarm_calls_the_executor(),
            world=world,
            ownership=tuple(
                (entity_id, str(owner), confidence)
                for entity_id, (owner, confidence) in sighting.ownership.items()
            ),
        )
    )


def _camera_moved_since(ctx: LoopContext, frame: Perception) -> bool:
    """Whether the frame's boxes are of no use, because the camera shows another place."""
    current = ctx.ledger.camera_revision if ctx.ledger is not None else None
    if frame.spatial_valid and current in (None, frame.camera_revision):
        return False
    log.info(
        "perception_discarded",
        frame_tick=frame.tick,
        camera_revision=frame.camera_revision,
        current_camera_revision=current,
    )
    return True


def _brings_newer_hud(ctx: LoopContext, frame: Perception) -> bool:
    latest = ctx.frames.latest()
    if not frame.hud_readings:
        return False
    return (
        latest is None
        or latest.hud_captured_at is None
        or frame.hud_read_at >= latest.hud_captured_at
    )


def _world_in_view(
    ctx: LoopContext,
    frame: Perception,
    entities: list[object],
    ownership: Mapping[str, tuple[Owner, float]],
) -> PolicyState:
    """The facts to decide on, with what this frame shows of the map."""
    latest = ctx.frames.latest()
    hud_captured_at = latest.hud_captured_at if latest is not None else None
    in_view = [extract_attrs(entity) for entity in entities]
    own_classes = {
        attrs.class_name
        for attrs in in_view
        if attrs.entity_id in ownership and ownership[attrs.entity_id][0].value == "own"
    }
    return replace(
        _world_state(ctx, frame.captured_at, hud_captured_at=hud_captured_at or frame.captured_at),
        idle_count=ctx.memory.game_state.idle_count,
        idle_streak=ctx.memory.game_state.idle_streak,
        visible_classes=frozenset(attrs.class_name for attrs in in_view),
        own_army_present=not own_classes.isdisjoint(THREAT_CLASSES),
        spatial_valid=True,
    )


def sync_world_state(
    memory: AgentMemory,
    goal_manager: GoalManager,
    hud_readings: ResourceReadings,
    *,
    captured_at: float,
    input_revision: int | None = None,
) -> bool:
    """State upkeep from one HUD reading. The perceive loop is its only caller.

    NOT in update_from_observations, which fires more than once per frame: the
    idle streak, buildings-seen and the build gates need one write per reading.
    `captured_at` is when the reading's capture was taken: a reading that jumped
    must hold steady over captures, not over slow OCR, before it is let in.
    False means the reading was older than the one already applied and was dropped.
    """
    if hud_reading_superseded(input_revision):
        log.info("hud_reading_superseded", input_revision=input_revision)
        return False
    memory.resource_filter, held_back = memory.resource_filter.admit(
        hud_readings, captured_at, current_ledger().reservations()
    )
    readings = {name: value for name, value in hud_readings.items() if name not in held_back}
    if held_back:
        log.info(
            "hud_reading_held",
            held={name: hud_readings.get(name) for name in sorted(held_back)},
            kept={name: memory.game_state.resources.get(name) for name in sorted(held_back)},
        )
    goal_manager.update_resource_readings(readings, memory)
    game_state = memory.game_state
    game_state.idle_streak = (game_state.idle_streak + 1) if game_state.idle_present else 0
    observe_hud(
        game_state.population,
        game_state.population_cap,
        game_state.resources,
        idle_present=game_state.idle_present,
        idle_count=game_state.idle_count,
        known_resources=goal_manager.observed_resource_fields,
        population_known=goal_manager.observed_population,
        input_revision=input_revision,
        villagers=hud_readings.get("villagers"),
        worker_counts={
            kind: value
            for kind in ("food", "wood", "gold", "stone")
            if isinstance(value := readings.get(f"{kind}_workers"), int)
        },
    )
    observe_age(
        game_state.current_age if "age" in hud_readings else None,
        input_revision=input_revision,
    )
    game_state.buildings_seen = confirmed_buildings()
    game_state.building_counts = confirmed_building_counts()
    game_state.research_paid = paid_research()
    game_state.enemies = minimap_enemies()
    game_state.units_bought = units_bought()
    game_state.villagers_ordered = villagers_ordered()
    return True


def save_action_evidence(ctx: LoopContext, screenshot: bytes) -> None:
    """Keep the observation behind a failure/uncertainty with its operation ID."""
    ledger = ctx.ledger
    if not screenshot or ledger is None:
        return
    for outcome in ledger.outcomes:
        if outcome.status not in {"failed", "uncertain"}:
            continue
        if outcome.operation_id in ledger.outcome_screenshots:
            continue
        path = (
            Path(config.log_dir)
            / "action_screenshots"
            / (f"action_{outcome.operation_id}_{outcome.status}.jpg")
        )
        if ctx.writer is not None:
            if not ctx.writer.submit(path, screenshot, operation_evidence=True):
                continue
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            save_screenshot(screenshot, str(path))
        ledger.outcome_screenshots[outcome.operation_id] = str(path)
        log.info(
            "action_evidence_queued" if ctx.writer is not None else "action_evidence_saved",
            action_id=outcome.operation_id,
            status=outcome.status,
            screenshot=str(path),
        )


__all__ = ["perceive_loop", "perceive_once", "save_action_evidence", "sync_world_state"]
