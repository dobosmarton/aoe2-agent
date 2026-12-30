"""Where a frame comes from, and where an action goes.

Two seams, so the clocks are not welded to one environment: the real game behind
them here, `world_sim` behind them in plan 5.3, lists behind them in a test.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeAlias

import numpy as np
import structlog

from ..background import in_background
from ..camera_motion import (
    MOBILE_CLASSES,
    MotionLimits,
    analysis_pixels,
    cursor_exclusions,
    estimate_motion,
)
from ..close_look import CloseLook, food_in_cut, with_food
from ..config import config
from ..detection_phase import DetectionBusyError, detect_frame, summarize_frame, takes_pixels
from ..detector_scale import DetectorScale, frame_image, restore, shrunk_jpeg
from ..entity_snapshot import snapshot_entities
from ..entity_utils import build_entity_summary
from ..executor import execute_actions
from ..game_messages import attack_warned
from ..game_screen import game_result
from ..life_bar import life_left
from ..minimap import read_minimap, read_surroundings
from ..providers.strategist import read_hud_pixels
from ..resource_ocr import (
    calibration_for,
    read_selection_name_pixels,
    role_as_class,
    villager_job,
)
from ..score_list import players_out
from ..screen import NativeCapture, capture_native
from ..tracking import Tracking, make_tracking
from ..turn_timing import TickTimings
from ..window import get_game_window_rect
from .snapshot import FramePipe, Perception, SpatialRefresh

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from pathlib import Path

    from detection.inference.detector import EntityDetector
    from detection.inference.ownership import Owner
    from detection.inference.remote_detector import RemoteDetector
    from PIL import Image

    from ..diagnostic_writer import DiagnosticWriter
    from ..entity_snapshot import EntitySnapshot
    from ..executor import ActionLedger, ActionResult
    from ..game_profile import GameProfile
    from ..game_screen import GameResult
    from ..models import Action
    from ..overlay import DetectionOverlay
    from ..players import EnemyColor, PlayerGroup, Surroundings
    from ..resource_ocr import ResourceReadings
    from ..temporal_entities import PreparedDetection

    # Mirrors `detection_phase.Detector` — local weights or the remote server.
    Detector: TypeAlias = EntityDetector | RemoteDetector

log = structlog.stdlib.get_logger()

# Frames between screenshot saves. Saving every frame was affordable at ~10 s
# per turn; the perceive loop runs far more often, and the write blocks it.
_SCREENSHOT_SAMPLE = 10
# A dependent click cannot wait indefinitely for fresh spatial evidence.
_REFRESH_TIMEOUT = 5.0
# How often the game's messages are read: each one shows for longer than this.
_MESSAGES_SECONDS = 5.0


def frame_refresh(
    frames: FramePipe, *, selection_only: bool = False, skip_selection: bool = False
) -> Callable[[], Awaitable[bool]]:
    """Wait for a post-input view, optionally skipping detection or the selection read."""

    async def refresh() -> bool:
        asked = time.monotonic()
        request = frames.request_spatial_refresh(
            selection_only=selection_only, skip_selection=skip_selection
        )
        try:
            result = await asyncio.wait_for(request, timeout=_REFRESH_TIMEOUT)
        except TimeoutError:
            log.warning("frame_refresh_timed_out", seconds=_REFRESH_TIMEOUT)
            return False
        finally:
            frames.clear_spatial_refresh(request)
        if result.captured_at <= asked or not result.spatial_valid:
            log.warning(
                "frame_refresh_rejected",
                reason="old_capture" if result.captured_at <= asked else "input_changed",
                input_revision=result.input_revision,
            )
            return False
        log.info(
            "frame_refresh_completed",
            waited_ms=round((time.monotonic() - asked) * 1000),
            input_revision=result.input_revision,
        )
        return True

    return refresh


@dataclass(frozen=True, slots=True)
class Sighting:
    """One perception pass. Ownership rides alongside the frame because only the
    alarm check reads it, and re-classifying cost 15 s (run 2026-08-20)."""

    frame: Perception
    ownership: Mapping[str, tuple[Owner, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "ownership", MappingProxyType(dict(self.ownership)))


@dataclass(frozen=True, slots=True)
class StreamCapture:
    pixels: NativeCapture
    capture_id: int
    input_revision: int
    camera_revision: int
    camera_command_revision: int
    economic_revision: int
    selection_revision: int


@dataclass(frozen=True, slots=True)
class RawSpatial:
    """Worker result only; publishing owns camera and track state changes."""

    capture: StreamCapture
    screenshot: bytes
    prepared: tuple[PreparedDetection, ...]
    analysis: bytes
    ownership: Mapping[str, tuple[Owner, float]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "ownership", MappingProxyType(dict(self.ownership)))

    @property
    def entities(self) -> tuple[EntitySnapshot, ...]:
        return tuple(item.entity for item in self.prepared)


class FrameSource(Protocol):
    """Perception, whatever is behind it."""

    async def capture(self, tick: int, timings: TickTimings) -> Sighting:
        """One frame. Records its own `capture`/`ocr`/`detect` phases."""
        ...

    async def capture_hud(self, tick: int, timings: TickTimings) -> Sighting | None:
        """A quick HUD-only observation, when supported by this source."""
        ...

    async def capture_spatial(
        self, timings: TickTimings, *, selection_only: bool = False, skip_selection: bool = False
    ) -> SpatialRefresh:
        """Capture after input; skip detection, or the selected-unit read."""
        ...

    def close(self) -> None:
        """Release whatever the source owns. Never raises."""
        ...


class Actuator(Protocol):
    """Action, whatever is behind it."""

    async def execute(self, actions: Sequence[Action | dict[str, object]]) -> list[ActionResult]:
        """Run the actions in order and report what each one did."""
        ...


def _prepare_spatial(
    capture: NativeCapture, entities: tuple[EntitySnapshot, ...], tracking: Tracking
) -> tuple[bytes, tuple[PreparedDetection, ...], float, float]:
    """Prepare camera and appearance evidence off the event loop."""
    pixels = capture.pixels()
    analysis_started = time.perf_counter()
    analysis = analysis_pixels(capture.rgb, capture.width, capture.height, MotionLimits())
    appearance_started = time.perf_counter()
    prepared = tracking.prepare(entities, pixels)
    return (
        analysis.tobytes(),
        prepared,
        (appearance_started - analysis_started) * 1000,
        (time.perf_counter() - appearance_started) * 1000,
    )


async def _timed_jpeg(pixels: NativeCapture) -> tuple[bytes, float]:
    """The capture's JPEG, and how long encoding it took in milliseconds."""
    started = time.monotonic()
    jpeg = await in_background(pixels.jpeg)
    return jpeg, (time.monotonic() - started) * 1000


class GameSource:
    """The real game: mss, YOLO and local OCR."""

    def __init__(
        self,
        detector: Detector | None = None,
        overlay: DetectionOverlay | None = None,
        screenshots_dir: Path | None = None,
        ledger: ActionLedger | None = None,
        profile: GameProfile | None = None,
        writer: DiagnosticWriter | None = None,
    ) -> None:
        self._detector = detector
        self._messages_read_at = -math.inf
        self._overlay = overlay
        self._screenshots_dir = screenshots_dir
        self._ledger = ledger
        self._profile = profile
        self._writer = writer
        self._inference_lock = asyncio.Lock()
        self._overlay_lock = asyncio.Lock()
        self._tracking = make_tracking()
        self._history = self._tracking.tracker
        self._scale = DetectorScale()
        self._close_look = CloseLook()
        self._routine_hud_reads = 0
        self._last_analysis: np.ndarray | None = None
        self._last_camera_command_revision = -1
        self._last_geometry: tuple[int, int, tuple[int, int, int, int] | None] | None = None
        self._last_spatial_at = -1.0
        self._last_moving_boxes: tuple[tuple[float, float, float, float], ...] = ()
        self._capture_id = 0
        self._published_spatial = 0
        self._discarded_busy = 0
        self._discarded_camera = 0
        self._discarded_late = 0
        self._camera_resets = 0
        self._camera_pans = 0

    async def capture_stream(self, *, after: float | None = None) -> StreamCapture:
        started_at = time.monotonic()
        async with self._overlay_lock:
            if self._overlay:
                self._overlay.hide()
            pixels = await in_background(capture_native, after=after)
        log.debug(
            "native_capture_completed",
            capture_ms=round((time.monotonic() - started_at) * 1000, 1),
            captured_at=pixels.captured_at,
        )
        self._capture_id += 1
        ledger = self._ledger
        return StreamCapture(
            pixels,
            self._capture_id,
            ledger.input_revision if ledger else 0,
            ledger.camera_revision if ledger else 0,
            ledger.camera_command_revision if ledger else 0,
            ledger.economic_revision if ledger else 0,
            ledger.selection_revision if ledger else 0,
        )

    async def read_stream_hud(self, capture: StreamCapture, tick: int) -> Sighting | None:
        timings = TickTimings()
        readings, minimap, out, surroundings, warned, result = await asyncio.gather(
            self._hud(capture.pixels, tick, timings),
            self._minimap(capture.pixels, timings),
            self._players_out(capture.pixels, timings),
            self._surroundings(capture.pixels, timings),
            self._attack_warned(capture.pixels, timings),
            self._result(capture.pixels, timings),
        )
        ledger = self._ledger
        if ledger is not None and capture.economic_revision != ledger.economic_revision:
            log.info("hud_result_discarded", capture_id=capture.capture_id, reason="economic_input")
            return None
        return Sighting(
            Perception(
                hud_readings=readings,
                minimap=minimap,
                surroundings=surroundings,
                players_out=out,
                attack_warned=warned,
                result=result,
                input_revision=capture.input_revision,
                camera_revision=capture.camera_revision,
                economic_revision=capture.economic_revision,
                captured_at=capture.pixels.captured_at,
                hud_captured_at=capture.pixels.captured_at,
                tick=tick,
                hud_only=True,
                spatial_valid=False,
                capture_id=capture.capture_id,
                hud_capture_id=capture.capture_id,
                window_rect=capture.pixels.window_rect,
            )
        )

    async def detect_stream(self, capture: StreamCapture, tick: int) -> RawSpatial | None:
        """Run one detector call without touching published camera or track state."""
        raw, _screenshot = await self._detect_with_screenshot(capture, tick)
        return raw

    async def _detect_with_screenshot(
        self, capture: StreamCapture, tick: int
    ) -> tuple[RawSpatial | None, bytes]:
        """Retain the request JPEG even when the detector is temporarily busy."""
        del tick
        async with self._inference_lock:
            pixels = capture.pixels
            # The JPEG is kept for samples and evidence. An in-process detector reads
            # pixels, so it is encoded alongside detection; the HTTP detector sends it.
            encoding = asyncio.create_task(_timed_jpeg(pixels))
            request = None if takes_pixels(self._detector) else (await encoding)[0]
            detect_started = time.monotonic()
            try:
                entities = await self._detect(request, pixels.pixels())
            except DetectionBusyError:
                self._discarded_busy += 1
                log.info("spatial_result_discarded", capture_id=capture.capture_id, reason="busy")
                return None, (await encoding)[0]
            detector_ms = (time.monotonic() - detect_started) * 1000
            screenshot, encode_ms = await encoding
            analysis, prepared, analysis_ms, appearance_ms = await in_background(
                _prepare_spatial, pixels, entities, self._tracking
            )
            analyzed_at = time.monotonic()
            _summary, ownership = await summarize_frame(
                entities, screenshot, profile=self._profile, rgb_pixels=pixels.pixels()
            )
            log.info(
                "spatial_worker_latency",
                capture_id=capture.capture_id,
                encode_ms=round(encode_ms, 1),
                detector_ms=round(detector_ms, 1),
                analysis_ms=round(analysis_ms, 1),
                appearance_ms=round(appearance_ms, 1),
                ownership_ms=round((time.monotonic() - analyzed_at) * 1000, 1),
            )
            return RawSpatial(capture, screenshot, prepared, analysis, ownership), screenshot

    async def integrate_spatial(self, raw: RawSpatial) -> Sighting | None:
        """Publish a worker result only if its capture still matches this view."""
        capture = raw.capture
        pixels = capture.pixels
        ledger = self._ledger
        if ledger is not None and ledger.camera_command_revision != capture.camera_command_revision:
            self._discarded_camera += 1
            log.info(
                "spatial_result_discarded", capture_id=capture.capture_id, reason="camera_input"
            )
            return None
        if not self._history.accepts(capture.capture_id, pixels.captured_at):
            self._discarded_late += 1
            log.info(
                "spatial_result_discarded", capture_id=capture.capture_id, reason="older_capture"
            )
            return None
        async with self._overlay_lock:
            # Capture and overlay cannot overlap; recheck after acquiring the lock.
            if (
                ledger is not None
                and ledger.camera_command_revision != capture.camera_command_revision
            ):
                self._discarded_camera += 1
                return None
            geometry = (pixels.width, pixels.height, pixels.window_rect)
            # A slow frame is no reason to reset: the motion estimate compares the
            # two views and resets when they don't align, and the tracker stretches
            # its lifetimes over slow frames. Resetting on any gap over 1 s cost
            # every track ID 58 times in a 6-minute Mac game, with the camera still.
            reset = (
                self._last_geometry != geometry
                or self._last_camera_command_revision != capture.camera_command_revision
            )
            previous = None if reset else self._last_analysis
            limits = MotionLimits()
            analysis = np.frombuffer(raw.analysis, dtype=np.float32).reshape(
                (limits.analysis_height, limits.analysis_width)
            )
            current_moving_boxes = tuple(
                item.bbox
                for item in raw.entities
                if item.class_name in MOBILE_CLASSES and item.bbox is not None
            )
            cursor_box = cursor_exclusions(pixels.cursor, limits)
            camera_started = time.monotonic()
            motion = estimate_motion(
                previous,
                analysis,
                full_size=(pixels.width, pixels.height),
                limits=limits,
                excluded_boxes=(*self._last_moving_boxes, *current_moving_boxes, *cursor_box),
            )
            camera_ms = (time.monotonic() - camera_started) * 1000
            self._camera_resets += motion.kind == "reset"
            self._camera_pans += motion.kind == "pan"
            if motion.kind != "stable" and self._last_spatial_at >= 0 and ledger is not None:
                ledger.camera_revision += 1
                ledger.spatial_valid = False
            revision = ledger.camera_revision if ledger else capture.camera_revision
            association_started = time.monotonic()
            aligned = self._history.observe(
                raw.prepared,
                capture_id=capture.capture_id,
                captured_at=pixels.captured_at,
                camera_revision=revision,
                motion=motion,
            )
            association_ms = (time.monotonic() - association_started) * 1000
            self._last_analysis = analysis
            self._last_camera_command_revision = capture.camera_command_revision
            self._last_geometry = geometry
            self._last_spatial_at = pixels.captured_at
            self._last_moving_boxes = current_moving_boxes
            fresh_raw = (item for item in raw.entities if item.bbox is not None)
            ownership = {
                current.id: raw.ownership[detected.id]
                for current, detected in zip(aligned, fresh_raw, strict=True)
                if detected.id in raw.ownership
            }
            summary = build_entity_summary(list(aligned), ownership_results=ownership)
            if self._overlay:
                self._overlay.show(aligned, get_game_window_rect())
            self._published_spatial += 1
            if self._published_spatial % _SCREENSHOT_SAMPLE == 0:
                self._save_sample(raw.screenshot, capture.capture_id)
            log.info(
                "fresh_detection_published",
                capture_id=capture.capture_id,
                count=len(aligned),
                motion=motion.kind,
                age_ms=round((time.monotonic() - pixels.captured_at) * 1000),
                camera_ms=round(camera_ms, 1),
                association_ms=round(association_ms, 1),
                candidate_ms=round(self._history.last_candidate_ms, 1),
                matching_ms=round(self._history.last_matching_ms, 1),
            )
            return Sighting(
                Perception(
                    screenshot=raw.screenshot,
                    width=pixels.width,
                    height=pixels.height,
                    entities=aligned,
                    entity_summary=summary,
                    input_revision=capture.input_revision,
                    camera_revision=revision,
                    economic_revision=capture.economic_revision,
                    selection_revision=capture.selection_revision,
                    spatial_captured_at=pixels.captured_at,
                    captured_at=pixels.captured_at,
                    tick=capture.capture_id,
                    capture_id=capture.capture_id,
                    spatial_capture_id=capture.capture_id,
                    window_rect=pixels.window_rect,
                ),
                ownership,
            )

    async def capture_hud(self, tick: int, timings: TickTimings) -> Sighting | None:
        """Publish economic facts before the more expensive full detector pass."""
        ledger = self._ledger
        revision = ledger.input_revision if ledger is not None else 0
        camera_revision = ledger.camera_revision if ledger is not None else 0
        economic_revision = ledger.economic_revision if ledger is not None else 0
        pixels = await self._screen(timings)
        screenshot = await in_background(pixels.jpeg)
        hud_readings, minimap, out, surroundings, result = await asyncio.gather(
            self._hud(pixels, tick, timings),
            self._minimap(pixels, timings),
            self._players_out(pixels, timings),
            self._surroundings(pixels, timings),
            self._result(pixels, timings),
        )
        valid = ledger is None or ledger.economic_revision == economic_revision
        if not valid:
            return None
        return Sighting(
            Perception(
                screenshot=screenshot,
                width=pixels.width,
                height=pixels.height,
                hud_readings=hud_readings,
                minimap=minimap,
                surroundings=surroundings,
                players_out=out,
                result=result,
                tick=tick,
                captured_at=pixels.captured_at,
                input_revision=revision,
                camera_revision=camera_revision,
                economic_revision=economic_revision,
                spatial_valid=False,
                hud_only=True,
            )
        )

    async def capture(self, tick: int, timings: TickTimings) -> Sighting:
        ledger = self._ledger
        revision = ledger.input_revision if ledger is not None else 0
        camera_revision = ledger.camera_revision if ledger is not None else 0
        economic_revision = ledger.economic_revision if ledger is not None else 0
        pixels = await self._screen(timings)
        screenshot = await in_background(pixels.jpeg)
        hud_readings, minimap, surroundings, entity_result = await asyncio.gather(
            self._hud(pixels, tick, timings),
            self._minimap(pixels, timings),
            self._surroundings(pixels, timings),
            self._entities(screenshot, timings, pixels.pixels()),
        )
        entities, entity_summary, ownership = entity_result
        spatial_valid = ledger is None or ledger.camera_revision == camera_revision
        return Sighting(
            frame=Perception(
                screenshot=screenshot,
                width=pixels.width,
                height=pixels.height,
                entities=tuple(entities),
                entity_summary=entity_summary,
                hud_readings=hud_readings,
                minimap=minimap,
                surroundings=surroundings,
                tick=tick,
                captured_at=pixels.captured_at,
                input_revision=revision,
                camera_revision=camera_revision,
                economic_revision=economic_revision,
                spatial_valid=spatial_valid,
            ),
            ownership=ownership,
        )

    async def capture_spatial(
        self, timings: TickTimings, *, selection_only: bool = False, skip_selection: bool = False
    ) -> SpatialRefresh:
        """One native post-input capture; a requested detector refresh has priority.

        `skip_selection` skips the selected-unit read (RapidOCR): published boxes are
        as old as the slowest lane, and it spiked to 947 ms live. The resource bar
        is still read; a placement needs its wood baseline. The frame is drawn after
        this call starts, so after the input that asked for it.
        """
        capture = await self.capture_stream(after=time.monotonic())
        pixels = capture.pixels
        calibration = calibration_for(pixels.width, pixels.height)

        async def selected() -> str | None:
            if calibration is None:
                return None
            return await in_background(read_selection_name_pixels, pixels.pixels(), calibration)

        if selection_only:
            hud_readings, selected_name, screenshot = await asyncio.gather(
                self._hud(pixels, 0, timings), selected(), in_background(pixels.jpeg)
            )
            entities: tuple[EntitySnapshot, ...] | None = None
            sighting: Sighting | None = None
            observed_camera_revision = capture.camera_revision
        else:
            if skip_selection:
                selected_name = None
                hud_readings, (raw, screenshot) = await asyncio.gather(
                    self._hud(pixels, 0, timings), self._detect_with_screenshot(capture, 0)
                )
            else:
                hud_readings, selected_name, detected = await asyncio.gather(
                    self._hud(pixels, 0, timings),
                    selected(),
                    self._detect_with_screenshot(capture, 0),
                )
                raw, screenshot = detected
            sighting = await self.integrate_spatial(raw) if raw is not None else None
            entities = snapshot_entities(sighting.frame.entities) if sighting is not None else None
            if sighting is not None:
                sighting = Sighting(
                    replace(
                        sighting.frame,
                        hud_readings=hud_readings,
                        hud_captured_at=pixels.captured_at,
                        hud_capture_id=capture.capture_id,
                    ),
                    sighting.ownership,
                )
            observed_camera_revision = (
                sighting.frame.camera_revision if sighting is not None else capture.camera_revision
            )
        selected_unit = role_as_class(selected_name)
        spatial_valid = self._ledger is None or (
            self._ledger.camera_revision == observed_camera_revision
        )
        if entities is None and not selection_only:
            spatial_valid = False
        log.info(
            "spatial_refresh_captured",
            entity_count=len(entities) if entities is not None else 0,
            input_revision=capture.input_revision,
            spatial_valid=spatial_valid,
            selected_unit=selected_unit,
            selected_name=selected_name,
            selection_only=selection_only,
        )
        return SpatialRefresh(
            captured_at=pixels.captured_at,
            input_revision=capture.input_revision,
            spatial_valid=spatial_valid,
            hud_readings=hud_readings,
            selected_unit=selected_unit,
            selected_job=villager_job(selected_name),
            selected_name=selected_name,
            selected_life=None if selected_name is None else life_left(pixels.pixels()),
            screenshot=screenshot,
            entities=entities,
            sighting=sighting,
        )

    async def _screen(self, timings: TickTimings) -> NativeCapture:
        """Grab the frame. The overlay hides first, so it stays out of the shot."""
        with timings.phase("capture"):
            if self._overlay:
                self._overlay.hide()
            return await in_background(capture_native)

    async def _hud(
        self,
        pixels: NativeCapture,
        tick: int,
        timings: TickTimings,
    ) -> ResourceReadings:
        """Read the resource bar, and show the OCR boxes it calibrated."""
        routine = tick > 0
        with timings.phase("ocr"):
            hud_readings, calib = await read_hud_pixels(
                pixels.pixels(),
                turn=self._routine_hud_reads,
                full_size=(pixels.width, pixels.height),
                mode="routine" if routine else "critical",
            )
        # The age is read on one routine reading in a few. Counted by frames it was missed
        # for up to 106 s in the game of 2026-12-29: the bar was read on every fifth one.
        if routine:
            self._routine_hud_reads += 1
        if self._overlay is not None and calib is not None:
            self._overlay.set_ocr_fields(calib.field_rects())
        return hud_readings

    async def _minimap(
        self, pixels: NativeCapture, timings: TickTimings
    ) -> tuple[PlayerGroup, ...]:
        """Find each player's groups on the minimap."""
        with timings.phase("minimap"):
            return await in_background(read_minimap, pixels.pixels())

    async def _players_out(
        self, pixels: NativeCapture, timings: TickTimings
    ) -> frozenset[EnemyColor]:
        """Find the enemies the score list crosses out."""
        with timings.phase("score_list"):
            return await in_background(players_out, pixels.pixels())

    async def _surroundings(self, pixels: NativeCapture, timings: TickTimings) -> Surroundings:
        """Find the mines and every enemy square on the minimap."""
        with timings.phase("surroundings"):
            return await in_background(read_surroundings, pixels.pixels())

    async def _attack_warned(self, pixels: NativeCapture, timings: TickTimings) -> bool:
        """Read the game's attack warning, once every few seconds: it stays that long."""
        if pixels.captured_at - self._messages_read_at < _MESSAGES_SECONDS:
            return False
        self._messages_read_at = pixels.captured_at
        with timings.phase("messages"):
            return await in_background(attack_warned, pixels.pixels())

    async def _result(self, pixels: NativeCapture, timings: TickTimings) -> GameResult | None:
        """Read the result screen's title, if the game has ended."""
        with timings.phase("result"):
            return await in_background(game_result, pixels.pixels())

    async def _entities(
        self, screenshot: bytes, timings: TickTimings, pixels: np.ndarray
    ) -> tuple[list[EntitySnapshot], str, Mapping[str, tuple[Owner, float]]]:
        """Detect, then tag ownership. Empty without a detector."""
        with timings.phase("detect"):
            entities = await self._detect_entities(screenshot, pixels)
            entity_summary, ownership = await summarize_frame(
                entities, screenshot, profile=self._profile, rgb_pixels=pixels
            )
        return entities, entity_summary, ownership

    async def _detect_entities(self, screenshot: bytes, pixels: np.ndarray) -> list[EntitySnapshot]:
        entities = list(await self._detect(screenshot, pixels))
        if self._overlay is not None:
            self._overlay.show(entities, get_game_window_rect())
        return entities

    async def _detect(
        self, screenshot: bytes | None, pixels: np.ndarray
    ) -> tuple[EntitySnapshot, ...]:
        """Detect at the object size the detector learned; boxes come back in frame pixels.

        An in-process detector gets the pixels. The HTTP detector gets `screenshot`,
        or a freshly encoded frame when there is none or the frame must shrink.
        """
        detector = self._detector
        if not detector:
            return ()
        scale = self._scale.scale
        if takes_pixels(detector):
            image = await in_background(frame_image, pixels, scale)
            entities = await self._look_closer(await detect_frame(detector, image), image)
        elif scale == 1.0 and screenshot is not None:
            entities = await detect_frame(detector, screenshot)
        else:
            request = await in_background(shrunk_jpeg, pixels, scale, config.screenshot_quality)
            entities = await detect_frame(detector, request)
        if scale != 1.0:
            entities = restore(entities, scale)
        self._scale.observe(entities, (pixels.shape[1], pixels.shape[0]))
        return entities

    async def _look_closer(
        self, entities: tuple[EntitySnapshot, ...], image: Image.Image
    ) -> tuple[EntitySnapshot, ...]:
        """`entities`, with the food a second detection around the Town Center finds, if due."""
        detector = self._detector
        now = time.monotonic()
        cut = self._close_look.cut(entities, image.size, now)
        if detector is None or cut is None:
            return entities
        closer = await detect_frame(detector, image.crop((cut.x0, cut.y0, cut.x1, cut.y1)))
        found = food_in_cut(closer, cut)
        self._close_look.note(found, now)
        return with_food(entities, found, cut)

    def _save_sample(self, screenshot: bytes, tick: int) -> None:
        """Write a sampled published detection using its existing JPEG."""
        if not (config.save_screenshots and self._screenshots_dir):
            return
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = self._screenshots_dir / f"{stamp}_{tick:05d}.jpg"
        if self._writer is None:
            log.warning("diagnostic_write_dropped", kind="sample", reason="writer_unavailable")
            return
        self._writer.submit(path, screenshot)

    def close(self) -> None:
        log.info(
            "perception_stream_summary",
            captured=self._capture_id,
            published_spatial=self._published_spatial,
            discarded_busy=self._discarded_busy,
            discarded_camera=self._discarded_camera,
            discarded_late=self._discarded_late,
            camera_resets=self._camera_resets,
            camera_pans=self._camera_pans,
        )
        if self._overlay:
            self._overlay.close()

    async def aclose(self) -> None:
        """Release the overlay and remote HTTP connection after workers drain."""
        self.close()
        if self._detector is None:
            return
        from detection.inference.remote_detector import RemoteDetector

        if isinstance(self._detector, RemoteDetector):
            await self._detector.close()


class GameActuator:
    """The real game: synthetic mouse and keyboard through pyautogui."""

    async def execute(self, actions: Sequence[Action | dict[str, object]]) -> list[ActionResult]:
        return await execute_actions(actions)


__all__ = ["Actuator", "FrameSource", "GameActuator", "GameSource", "Sighting"]
