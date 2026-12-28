"""Unit tests for loops/perceive.py — the clock that reads the world."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest
from gameplay_agent import executor as ex
from gameplay_agent.entity_snapshot import snapshot_entity
from gameplay_agent.goal_logger import GoalLogger
from gameplay_agent.goals import GoalManager
from gameplay_agent.loops import perceive
from gameplay_agent.loops import source as source_module
from gameplay_agent.loops.context import LoopContext
from gameplay_agent.loops.snapshot import Perception, SpatialRefresh
from gameplay_agent.loops.source import (
    GameSource,
    RawSpatial,
    Sighting,
    StreamCapture,
    frame_refresh,
)
from gameplay_agent.memory import AgentMemory
from gameplay_agent.players import MineSquare, PlayerGroup, Surroundings
from gameplay_agent.screen import NativeCapture
from gameplay_agent.turn_timing import PERCEIVE_LOOP, TickTimings

from tests.factories import make_entity as _ent
from tests.loop_fakes import FakeActuator, FakeSource

if TYPE_CHECKING:
    from collections.abc import Awaitable
    from pathlib import Path

    from gameplay_agent.game_screen import GameResult
    from pytest import MonkeyPatch


def _run(coro: Awaitable[object]) -> object:
    """Drive a coroutine to completion in a fresh event loop."""
    return asyncio.run(coro)


def _install_stream_capture(
    monkeypatch: MonkeyPatch, source: GameSource, width: int, height: int
) -> None:
    async def capture(*, after: float | None = None) -> StreamCapture:
        del after
        ledger = source._ledger
        pixels = NativeCapture(
            rgb=bytes(width * height * 3),
            width=width,
            height=height,
            captured_at=time.monotonic(),
            window_rect=(0, 0, width, height),
        )
        return StreamCapture(
            pixels,
            1,
            ledger.input_revision if ledger else 0,
            ledger.camera_revision if ledger else 0,
            ledger.camera_command_revision if ledger else 0,
            ledger.economic_revision if ledger else 0,
            ledger.selection_revision if ledger else 0,
        )

    monkeypatch.setattr(source, "capture_stream", capture)


def _raw(capture: StreamCapture) -> RawSpatial:
    return RawSpatial(capture, b"jpeg", (), bytes(320 * 180 * 4), {})


@pytest.fixture
def gates():
    ex.reset_build_gates()
    yield
    ex.reset_build_gates()


def _context(tmp_path, source: FakeSource) -> LoopContext:
    return LoopContext(
        memory=AgentMemory(),
        goal_manager=GoalManager(),
        goal_logger=GoalLogger(tmp_path),
        source=source,
        actuator=FakeActuator(),
    )


def test_a_pass_publishes_a_frame(tmp_path, gates) -> None:
    ctx = _context(tmp_path, FakeSource([Perception(width=800, height=600)]))
    _run(perceive.perceive_once(ctx, tick=1))
    frame = ctx.frames.latest()
    assert frame is not None and frame.width == 800


def test_spatial_refresh_detaches_mutable_hud_readings() -> None:
    source = {"food": 150}
    refresh = SpatialRefresh(time.monotonic(), 0, True, source)
    source["food"] = 0
    assert refresh.hud_readings["food"] == 150
    with pytest.raises(TypeError):
        refresh.hud_readings["food"] = 20


def test_perception_normalizes_mutable_entities_once() -> None:
    original = {
        "id": "sheep-1",
        "class": "sheep",
        "center": [120, 130],
        "bbox": [110, 120, 130, 140],
        "confidence": 0.95,
    }
    frame = Perception(entities=(original,))
    original["center"] = [400, 400]
    assert frame.entities[0].center == (120, 130)
    assert frame.entities[0].id == "sheep-1"
    assert Perception(entities=frame.entities).entities == frame.entities


def test_sighting_detaches_mutable_ownership() -> None:
    from detection.inference.ownership import Owner

    source = {"unit-1": (Owner.OWN, 0.9)}
    sighting = Sighting(Perception(), source)
    source.clear()
    assert sighting.ownership["unit-1"] == (Owner.OWN, 0.9)
    with pytest.raises(TypeError):
        sighting.ownership["unit-2"] = (Owner.ENEMY, 0.9)


def test_the_frame_id_is_the_pass_number(tmp_path, gates) -> None:
    """`act_decided` names the frame it acted on, so the id must be the pipe's."""
    ctx = _context(tmp_path, FakeSource([Perception(), Perception()]))
    _run(perceive.perceive_once(ctx, tick=1))
    _run(perceive.perceive_once(ctx, tick=2))
    frame = ctx.frames.latest()
    assert frame is not None and frame.tick == 2


def test_a_pass_records_its_own_latency(tmp_path, gates) -> None:
    """`loop_arch` and the perceive budget both read this recorder."""
    ctx = _context(tmp_path, FakeSource())
    _run(perceive.perceive_once(ctx, tick=1))
    assert PERCEIVE_LOOP in ctx.latency.snapshot().loops


def test_spatial_capture_includes_hud_baseline(monkeypatch) -> None:
    game_source = GameSource()
    detected: list[int] = []

    async def detect(capture: StreamCapture, tick: int) -> tuple[RawSpatial, bytes]:
        del tick
        detected.append(capture.capture_id)
        return _raw(capture), b"jpeg"

    async def hud(*_args):
        return {"food": 200}

    _install_stream_capture(monkeypatch, game_source, 800, 600)
    monkeypatch.setattr(game_source, "_detect_with_screenshot", detect)
    monkeypatch.setattr(game_source, "_hud", hud)

    refresh = _run(game_source.capture_spatial(TickTimings()))

    assert refresh.spatial_valid is True
    assert detected == [1]
    assert refresh.hud_readings == {"food": 200}


def test_requested_refresh_publishes_its_spatial_and_hud_capture(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    source = GameSource()
    ctx = _context(tmp_path, source)

    async def detect(capture: StreamCapture, _tick: int) -> RawSpatial:
        return _raw(capture)

    async def hud(*_args):
        return {"food": 200}

    _install_stream_capture(monkeypatch, source, 800, 600)
    monkeypatch.setattr(source, "detect_stream", detect)
    monkeypatch.setattr(source, "_hud", hud)

    async def drive() -> None:
        request = ctx.frames.request_spatial_refresh()
        await perceive._refresh_spatial_once(ctx, request)

    asyncio.run(drive())
    frame = ctx.frames.latest()
    assert frame is not None
    assert frame.hud_readings["food"] == 200
    assert frame.spatial_capture_id == frame.hud_capture_id == 1
    assert frame.spatial_version == frame.hud_version == 1


def test_post_camera_refresh_replaces_old_targets_with_its_own_detection(
    tmp_path: Path, gates: None, monkeypatch: MonkeyPatch
) -> None:
    source = FakeSource()
    ctx = _context(tmp_path, source)
    ex.set_detected_entities(
        [
            {
                "id": "old_sheep",
                "class": "sheep",
                "center": (300, 300),
                "bbox": (280, 280, 320, 320),
                "confidence": 0.9,
            },
        ]
    )

    async def refreshed(_timings: TickTimings, *, selection_only: bool = False) -> SpatialRefresh:
        assert not selection_only
        return SpatialRefresh(
            captured_at=time.monotonic(),
            input_revision=0,
            spatial_valid=True,
            selected_unit="villager",
            entities=(
                snapshot_entity(
                    {
                        "id": "new_sheep",
                        "class": "sheep",
                        "center": (900, 700),
                        "bbox": (880, 680, 920, 720),
                        "confidence": 0.9,
                    }
                ),
            ),
        )

    monkeypatch.setattr(source, "capture_spatial", refreshed)

    async def drive() -> None:
        request = ctx.frames.request_spatial_refresh()
        await perceive._refresh_spatial_once(ctx, request)

    _run(drive())
    assert [entity["id"] for entity in ex.get_detected_entities()] == ["new_sheep"]


def test_a_refreshed_selection_reaches_the_ledger_with_its_job(
    tmp_path: Path, gates: None, monkeypatch: MonkeyPatch
) -> None:
    source = FakeSource()
    ctx = dataclasses.replace(_context(tmp_path, source), ledger=ex.ActionLedger())

    async def refreshed(_timings: TickTimings, *, selection_only: bool = False) -> SpatialRefresh:
        del selection_only
        return SpatialRefresh(
            time.monotonic(), 0, True, selected_unit="villager", selected_job="wood"
        )

    monkeypatch.setattr(source, "capture_spatial", refreshed)

    async def drive() -> None:
        await perceive._refresh_spatial_once(ctx, ctx.frames.request_spatial_refresh())

    _run(drive())
    assert ctx.ledger is not None and ctx.ledger.selected_job == "wood"


def test_selection_refresh_skips_object_detection(monkeypatch: MonkeyPatch) -> None:
    refresh = _selection_refresh(monkeypatch, "town_center")
    assert (refresh.spatial_valid, refresh.hud_readings, refresh.screenshot is not None) == (
        True,
        {"food": 150},
        True,
    )


@pytest.mark.parametrize(
    ("name", "unit", "job"),
    [("town_center", "town_center", None), ("lumberjack", "villager", "wood")],
)
def test_selection_refresh_reads_the_unit_and_its_job(
    monkeypatch: MonkeyPatch, name: str, unit: str, job: str | None
) -> None:
    refresh = _selection_refresh(monkeypatch, name)
    assert (refresh.selected_unit, refresh.selected_job) == (unit, job)


def _selection_refresh(monkeypatch: MonkeyPatch, name: str) -> SpatialRefresh:
    """A selection-only refresh with the selection panel naming `name`."""
    source = GameSource()

    async def detect(_capture: StreamCapture, _tick: int) -> tuple[RawSpatial, bytes]:
        pytest.fail("selection/HUD verification must not wait for object detection")

    async def hud(*_args):
        return {"food": 150}

    _install_stream_capture(monkeypatch, source, 3024, 1672)
    monkeypatch.setattr(source, "_detect_with_screenshot", detect)
    monkeypatch.setattr(source, "_hud", hud)
    monkeypatch.setattr(
        "gameplay_agent.loops.source.read_selection_name_pixels",
        lambda _pixels, _calibration: name,
    )

    return _run(source.capture_spatial(TickTimings(), selection_only=True))


def test_selection_refresh_requests_critical_hud_mode(monkeypatch: MonkeyPatch) -> None:
    from gameplay_agent.loops import source as source_module

    source = GameSource()
    modes: list[str] = []

    async def read_hud(
        _pixels: object,
        *,
        turn: int | None,
        full_size: tuple[int, int] | None,
        mode: str,
    ) -> tuple[dict[str, int], None]:
        modes.append(mode)
        return {"food": 200}, None

    def selected_unit(_pixels: object, _calibration: object) -> str:
        return "villager"

    _install_stream_capture(monkeypatch, source, 3024, 1672)
    monkeypatch.setattr(source_module, "read_hud_pixels", read_hud)
    monkeypatch.setattr(source_module, "read_selection_name_pixels", selected_unit)

    _run(source.capture_spatial(TickTimings(), selection_only=True))

    assert modes == ["critical"]


def test_spatial_capture_rejects_input_that_changes_during_detection(monkeypatch) -> None:
    ledger = ex.ActionLedger()
    game_source = GameSource(ledger=ledger)

    async def detect(capture: StreamCapture, tick: int) -> tuple[RawSpatial, bytes]:
        del tick
        ledger.note_camera_input()
        return _raw(capture), b"jpeg"

    _install_stream_capture(monkeypatch, game_source, 800, 600)
    monkeypatch.setattr(game_source, "_detect_with_screenshot", detect)

    refresh = _run(game_source.capture_spatial(TickTimings()))

    assert refresh.spatial_valid is False


def test_requested_refresh_runs_hud_and_detection_on_same_capture_concurrently(
    monkeypatch,
) -> None:
    source = GameSource()
    hud_started = asyncio.Event()
    detect_started = asyncio.Event()

    async def hud(pixels, _tick, _timings):
        assert pixels.width == 800 and pixels.height == 600
        assert pixels.hud_pixels().shape == (300, 800, 3)
        hud_started.set()
        await detect_started.wait()
        return {"food": 200}

    async def detect(capture: StreamCapture, tick: int) -> tuple[RawSpatial, bytes]:
        del tick
        assert capture.capture_id == 1
        detect_started.set()
        await hud_started.wait()
        return _raw(capture), b"jpeg"

    _install_stream_capture(monkeypatch, source, 800, 600)
    monkeypatch.setattr(source, "_hud", hud)
    monkeypatch.setattr(source, "_detect_with_screenshot", detect)
    refresh = _run(asyncio.wait_for(source.capture_spatial(TickTimings()), timeout=0.5))
    assert refresh.hud_readings == {"food": 200}


def test_requested_refresh_preempts_an_unfinished_background_detection(
    tmp_path, monkeypatch
) -> None:
    class SlowSource:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.cancelled = asyncio.Event()

        async def capture(self, _tick, _timings):
            self.started.set()
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled.set()

        async def capture_hud(self, _tick, _timings):
            return None

        async def capture_spatial(self, _timings, *, selection_only=False):
            return SpatialRefresh(time.monotonic(), 0, True)

        def close(self):
            pass

    source = SlowSource()
    ctx = _context(tmp_path, source)

    async def playable(_ctx):
        return True

    monkeypatch.setattr(perceive, "_wait_until_playable", playable)

    async def drive() -> None:
        loop = asyncio.create_task(perceive.perceive_loop(ctx))
        await asyncio.wait_for(source.started.wait(), timeout=1.0)
        assert await asyncio.wait_for(frame_refresh(ctx.frames)(), timeout=1.0)
        ctx.request_stop("test_complete")
        await asyncio.wait_for(loop, timeout=1.0)
        assert source.cancelled.is_set()

    asyncio.run(drive())


def test_selection_refresh_request_reaches_perception_without_detection(
    tmp_path, monkeypatch
) -> None:
    class SelectionSource(FakeSource):
        def __init__(self) -> None:
            super().__init__()
            self.selection_only: bool | None = None

        async def capture_spatial(self, timings, *, selection_only=False):
            self.selection_only = selection_only
            return await super().capture_spatial(timings, selection_only=selection_only)

    source = SelectionSource()
    ctx = _context(tmp_path, source)

    async def drive() -> None:
        callback = frame_refresh(ctx.frames, selection_only=True)
        waiting = asyncio.create_task(callback())
        await asyncio.sleep(0)
        request = ctx.frames.pending_spatial_refresh()
        assert request is not None
        await perceive._refresh_spatial_once(ctx, request)
        assert await waiting

    asyncio.run(drive())
    assert source.selection_only is True


def test_fast_hud_observation_publishes_before_full_detection(tmp_path, gates) -> None:
    source = FakeSource()
    ctx = _context(tmp_path, source)

    async def capture_hud(tick, _timings):
        return Sighting(
            Perception(
                tick=tick,
                hud_readings={
                    "food": 200,
                    "wood": 200,
                    "gold": 100,
                    "stone": 200,
                    "population": "4/5",
                    "villagers": 3,
                    "idle_present": True,
                    "idle_count": 3,
                },
                spatial_valid=False,
                hud_only=True,
            )
        )

    source.capture_hud = capture_hud
    _run(perceive.perceive_hud_once(ctx, 1))
    frame = ctx.frames.latest()
    assert frame is not None and frame.hud_only
    assert frame.world is not None and frame.world.villagers == 3
    assert frame.world.spatial_valid is False


@pytest.mark.parametrize("result", ["victory", "defeat"])
def test_the_result_screen_ends_the_game_without_a_hud(tmp_path: Path, result: GameResult) -> None:
    """The result screen hides the resource bar, so there are no readings to go with it."""
    source = FakeSource()
    ctx = _context(tmp_path, source)

    async def capture_hud(tick, _timings):
        return Sighting(Perception(tick=tick, result=result, spatial_valid=False, hud_only=True))

    source.capture_hud = capture_hud
    _run(perceive.perceive_hud_once(ctx, 1))

    assert ctx.stopping
    assert ctx.memory.game_end_reason == result


def test_the_stream_reads_the_result_screen(monkeypatch: MonkeyPatch) -> None:
    async def unreadable(*_args: object, **_kwargs: object) -> tuple[dict[str, object], None]:
        return {}, None

    monkeypatch.setattr(source_module, "read_hud_pixels", unreadable)
    monkeypatch.setattr(source_module, "read_minimap", lambda _pixels: ())
    monkeypatch.setattr(source_module, "read_surroundings", lambda _pixels: Surroundings())
    monkeypatch.setattr(source_module, "game_result", lambda _pixels: "victory")
    pixels = NativeCapture(bytes(64 * 36 * 3), 64, 36, time.monotonic(), (0, 0, 64, 36))

    sighting = _run(GameSource().read_stream_hud(StreamCapture(pixels, 1, 0, 0, 0, 0, 0), 1))

    assert sighting is not None
    assert sighting.frame.result == "victory"


def test_stream_spatial_publications_continue_while_hud_is_slow(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    source = GameSource()
    ctx = _context(tmp_path, source)
    hud_started = asyncio.Event()
    release_hud = asyncio.Event()
    captures = 0

    async def capture(*, after: float | None = None) -> StreamCapture:
        del after
        nonlocal captures
        captures += 1
        pixels = NativeCapture(bytes(64 * 36 * 3), 64, 36, time.monotonic(), (0, 0, 64, 36))
        return StreamCapture(pixels, captures, 0, 0, 0, 0, 0)

    async def hud(frame: StreamCapture, tick: int) -> Sighting:
        hud_started.set()
        await release_hud.wait()
        return Sighting(
            Perception(
                tick=tick,
                capture_id=frame.capture_id,
                captured_at=frame.pixels.captured_at,
                hud_readings={"food": 200},
                hud_captured_at=frame.pixels.captured_at,
                spatial_valid=False,
                hud_only=True,
            )
        )

    async def detect(frame: StreamCapture, _tick: int) -> RawSpatial:
        return RawSpatial(frame, b"jpeg", (), bytes(320 * 180 * 4), {})

    async def integrate(raw: RawSpatial) -> Sighting:
        return Sighting(
            Perception(
                tick=raw.capture.capture_id,
                capture_id=raw.capture.capture_id,
                captured_at=raw.capture.pixels.captured_at,
                spatial_captured_at=raw.capture.pixels.captured_at,
            )
        )

    async def playable(_ctx: LoopContext) -> bool:
        return True

    monkeypatch.setattr(source, "capture_stream", capture)
    monkeypatch.setattr(source, "read_stream_hud", hud)
    monkeypatch.setattr(source, "detect_stream", detect)
    monkeypatch.setattr(source, "integrate_spatial", integrate)
    monkeypatch.setattr(perceive, "_wait_until_playable", playable)

    async def drive() -> None:
        loop = asyncio.create_task(perceive.perceive_loop(ctx))
        await asyncio.wait_for(hud_started.wait(), timeout=1.0)
        while (latest := ctx.frames.latest()) is None or latest.spatial_version < 2:
            await asyncio.sleep(0.01)
        assert latest.hud_version == 0
        assert captures >= 3
        release_hud.set()
        while (latest := ctx.frames.latest()) is None or latest.hud_version == 0:
            await asyncio.sleep(0.01)
        ctx.request_stop("test_complete")
        await asyncio.wait_for(loop, timeout=1.0)

    asyncio.run(asyncio.wait_for(drive(), timeout=2.0))


def _passes_around_a_pause(tmp_path: Path, monkeypatch: MonkeyPatch) -> tuple[list[str], list[str]]:
    """The background passes started while perception was paused for three
    captures, and all those started up to a second after the pause ended."""
    source = GameSource()
    ctx = _context(tmp_path, source)
    started: list[str] = []
    captures = 0

    three_captures = asyncio.Event()

    async def capture(*, after: float | None = None) -> StreamCapture:
        del after
        nonlocal captures
        captures += 1
        if captures >= 3:
            three_captures.set()
        pixels = NativeCapture(bytes(64 * 36 * 3), 64, 36, time.monotonic(), (0, 0, 64, 36))
        return StreamCapture(pixels, captures, 0, 0, 0, 0, 0)

    async def detect(_frame: StreamCapture, _tick: int) -> None:
        started.append("detect")

    async def hud(_frame: StreamCapture, _tick: int) -> None:
        started.append("hud")

    async def playable(_ctx: LoopContext) -> bool:
        return True

    monkeypatch.setattr(source, "capture_stream", capture)
    monkeypatch.setattr(source, "detect_stream", detect)
    monkeypatch.setattr(source, "read_stream_hud", hud)
    monkeypatch.setattr(perceive, "_wait_until_playable", playable)

    async def drive() -> tuple[list[str], list[str]]:
        with ctx.frames.background_paused():
            loop = asyncio.create_task(perceive.perceive_loop(ctx))
            await asyncio.wait_for(three_captures.wait(), timeout=1.0)
            paused = list(started)
        deadline = time.monotonic() + 1.0
        while {"detect", "hud"} - set(started) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        ctx.request_stop("test_complete")
        await asyncio.wait_for(loop, timeout=1.0)
        return paused, started

    return asyncio.run(drive())


def test_paused_perception_starts_no_background_pass(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    paused, _resumed = _passes_around_a_pause(tmp_path, monkeypatch)
    assert paused == []


def test_background_passes_resume_after_the_pause(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    _paused, resumed = _passes_around_a_pause(tmp_path, monkeypatch)
    assert {"detect", "hud"} <= set(resumed)


def test_stream_shutdown_drains_started_inference(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    source = GameSource()
    ctx = _context(tmp_path, source)
    started = asyncio.Event()
    release = asyncio.Event()
    captures = 0

    async def capture(*, after: float | None = None) -> StreamCapture:
        del after
        nonlocal captures
        captures += 1
        pixels = NativeCapture(bytes(64 * 36 * 3), 64, 36, time.monotonic(), (0, 0, 64, 36))
        return StreamCapture(pixels, captures, 0, 0, 0, 0, 0)

    async def detect(frame: StreamCapture, _tick: int) -> RawSpatial:
        started.set()
        await release.wait()
        return _raw(frame)

    async def hud(_frame: StreamCapture, _tick: int) -> None:
        return None

    async def playable(_ctx: LoopContext) -> bool:
        return True

    monkeypatch.setattr(source, "capture_stream", capture)
    monkeypatch.setattr(source, "detect_stream", detect)
    monkeypatch.setattr(source, "read_stream_hud", hud)
    monkeypatch.setattr(perceive, "_wait_until_playable", playable)

    async def drive() -> None:
        loop = asyncio.create_task(perceive.perceive_loop(ctx))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        ctx.request_stop("test_complete")
        await asyncio.sleep(0.02)
        assert not loop.done()
        release.set()
        await asyncio.wait_for(loop, timeout=1.0)

    asyncio.run(drive())


def test_game_source_closes_remote_detector_client() -> None:
    import httpx
    from detection.inference.remote_detector import RemoteDetector

    async def drive() -> None:
        client = httpx.AsyncClient()
        source = GameSource(detector=RemoteDetector("http://localhost:8420", client=client))
        await source.aclose()
        assert client.is_closed

    asyncio.run(drive())


def _read_hud(tmp_path) -> LoopContext:
    """One pass over a frame carrying a HUD reading."""
    ctx = _context(
        tmp_path,
        FakeSource([Perception(hud_readings={"food": 120, "wood": 250, "population": "12/20"})]),
    )
    _run(perceive.perceive_once(ctx, tick=1))
    return ctx


def test_a_hud_reading_reaches_the_game_state(tmp_path, gates) -> None:
    assert _read_hud(tmp_path).memory.game_state.resources.get("wood") == 250


def test_a_jumped_reading_does_not_reach_the_game_state(tmp_path, gates) -> None:
    # Game 13: 4,383 food read as 35 for a moment.
    ctx = _context(tmp_path, FakeSource([]))
    revision = ex._build_gates.input_revision
    for second, food in enumerate((4383, 35)):
        perceive.sync_world_state(
            ctx.memory,
            ctx.goal_manager,
            {"food": food},
            captured_at=float(second),
            input_revision=revision,
        )
    assert ctx.memory.game_state.resources["food"] == 4383


@pytest.mark.parametrize(
    ("frame", "read_at"),
    [
        (Perception(hud_captured_at=5.0, captured_at=9.0), 5.0),
        (Perception(captured_at=9.0), 9.0),
    ],
    ids=["hud_from_an_earlier_capture", "hud_from_this_capture"],
)
def test_a_frames_hud_is_timed_by_its_own_capture(frame: Perception, read_at: float) -> None:
    assert frame.hud_read_at == read_at


def test_capture_crossing_input_cannot_replace_observed_hud(tmp_path, gates) -> None:
    ctx = _context(
        tmp_path,
        FakeSource([Perception(hud_readings={"food": 999}, spatial_valid=False)]),
    )
    before = ctx.memory.game_state.resources["food"]
    _run(perceive.perceive_once(ctx, tick=1))
    assert ctx.memory.game_state.resources["food"] == before
    assert ctx.frames.latest() is None


def _late_reading_after_refresh(tmp_path) -> LoopContext:
    """A go-to press, its refresh, then OCR of a capture taken before the press."""
    gates = ex._build_gates
    ctx = _context(tmp_path, FakeSource([]))
    gates.note_camera_input()
    perceive.sync_world_state(
        ctx.memory,
        ctx.goal_manager,
        {"food": 300},
        captured_at=0.0,
        input_revision=gates.input_revision,
    )
    late = Perception(hud_readings={"food": 120}, input_revision=gates.input_revision - 1)
    perceive._publish_hud(ctx, 2, Sighting(late))
    return ctx


def test_a_reading_from_before_the_refresh_keeps_the_purchase_baseline(tmp_path, gates) -> None:
    _late_reading_after_refresh(tmp_path)
    assert ex._build_gates.resources_current()


def test_a_reading_from_before_the_refresh_cannot_replace_its_resources(tmp_path, gates) -> None:
    ctx = _late_reading_after_refresh(tmp_path)
    assert ctx.memory.game_state.resources["food"] == 300


def test_a_hud_reading_reaches_the_build_gates(tmp_path, gates) -> None:
    """The perceive loop is the only writer of the gates' HUD snapshot."""
    ctx = _read_hud(tmp_path)
    assert ex._build_gates.resources == ctx.memory.game_state.resources


def test_no_entities_means_no_alarm(tmp_path, gates) -> None:
    """An empty frame must not cost an alarm check — it cannot find a threat."""
    ctx = _context(tmp_path, FakeSource([Perception()]))
    _run(perceive.perceive_once(ctx, tick=1))
    frame = ctx.frames.latest()
    assert frame is not None and frame.alarm is False


def test_an_attack_on_the_base_does_not_stop_the_needs(tmp_path, gates) -> None:
    """The frame's alarm hands the game to the LLM executor; the needs defend themselves."""
    ledger = ex.current_ledger()
    ledger.base_watch.posture.posture = "attack"
    ctx = dataclasses.replace(_context(tmp_path, FakeSource([Perception()])), ledger=ledger)
    _run(perceive.perceive_once(ctx, tick=1))
    frame = ctx.frames.latest()
    assert frame is not None
    assert (frame.alarm, ctx.memory.game_state.under_attack) == (False, True)


def test_the_alarm_rides_on_the_frame(tmp_path, gates, monkeypatch) -> None:
    """Act reads the alarm off the frame, so it must be stamped there, not on
    a variable only the old single tick could see."""
    monkeypatch.setattr(perceive.config, "decider", "ladder")
    # 3 is the alarm floor: one stray spearman once rang the town bell and
    # garrisoned the whole economy (exp_0013, turn 14).
    threats = tuple(_ent("knight_line", (100.0, 100.0), f"knight_{i}") for i in range(3))
    owner = _enemy_owner()
    ctx = _context(
        tmp_path,
        FakeSource(
            [Perception(entities=threats)],
            ownership={f"knight_{i}": (owner, 0.9) for i in range(3)},
        ),
    )
    _run(perceive.perceive_once(ctx, tick=1))
    frame = ctx.frames.latest()
    assert frame is not None and frame.alarm is True


def test_the_loop_stops_when_the_game_is_gone(tmp_path, gates, monkeypatch) -> None:
    """Perceive is the loop that can see the window close."""
    monkeypatch.setattr(perceive, "is_game_running", lambda: False)
    ctx = _context(tmp_path, FakeSource())
    _run(perceive.perceive_loop(ctx))
    assert ctx.memory.game_end_reason == "game_not_found"


def _unfocusable(tmp_path, monkeypatch) -> tuple[LoopContext, FakeSource]:
    """A window that never focuses, with the retry wait removed."""
    monkeypatch.setattr(perceive, "is_game_running", lambda: True)
    monkeypatch.setattr(perceive, "ensure_game_focused", lambda: False)
    monkeypatch.setattr(perceive, "_MAX_FOCUS_FAILURES", 3)
    monkeypatch.setattr(perceive, "_FOCUS_RETRY_DELAY", 0.0)
    source = FakeSource()
    ctx = _context(tmp_path, source)
    _run(perceive.perceive_loop(ctx))
    return ctx, source


def test_permanent_focus_loss_ends_the_run_labelled(tmp_path, gates, monkeypatch) -> None:
    """F-1: 12 of 30 iterations went to an unfocusable window, unlabelled."""
    ctx, _source = _unfocusable(tmp_path, monkeypatch)
    assert ctx.memory.game_end_reason == "lost_focus"


def test_an_unplayable_window_is_never_billed_a_frame(tmp_path, gates, monkeypatch) -> None:
    _ctx, source = _unfocusable(tmp_path, monkeypatch)
    assert source.captures == 0


def test_the_loop_resumes_when_focus_returns(tmp_path, gates, monkeypatch) -> None:
    """A transient focus loss must not end the run — it costs frames, not the game."""
    monkeypatch.setattr(perceive, "is_game_running", lambda: True)
    monkeypatch.setattr(perceive.config, "perceive_interval", 0.0)
    focus = iter([False, False, True])
    monkeypatch.setattr(perceive, "ensure_game_focused", lambda: next(focus, True))
    monkeypatch.setattr(perceive, "_FOCUS_RETRY_DELAY", 0.0)
    source = FakeSource()
    ctx = _context(tmp_path, source)

    async def drive() -> None:
        task = asyncio.create_task(perceive.perceive_loop(ctx))
        while source.captures < 2:
            await asyncio.sleep(0)
        ctx.request_stop("interrupted")
        await asyncio.wait_for(task, timeout=1.0)

    _run(drive())
    assert source.captures >= 2  # the loop resumed once focus came back


def _enemy_owner():
    """The classifier's enemy label — an ownership map keys the alarm on it."""
    from detection.inference.ownership import Owner

    return Owner.ENEMY


def test_a_slow_frame_with_a_still_camera_keeps_its_history() -> None:
    """Game 2: 58 of 137 camera resets followed a gap over 1 s with no camera input."""
    source = GameSource()
    texture = np.random.default_rng(0).random((180, 320), dtype=np.float32).tobytes()

    def raw(capture_id: int, at: float) -> RawSpatial:
        pixels = NativeCapture(bytes(64 * 36 * 3), 64, 36, at, (0, 0, 64, 36))
        return RawSpatial(
            StreamCapture(pixels, capture_id, 0, 0, 0, 0, 0), b"jpeg", (), texture, {}
        )

    asyncio.run(source.integrate_spatial(raw(1, 10.0)))
    asyncio.run(source.integrate_spatial(raw(2, 12.5)))
    assert source._camera_resets == 1  # Only the first frame, which has nothing before it.


_GOLD_MINE = MineSquare("gold", (2700, 1750), (0.65, 0.35))
_RED_BASE = PlayerGroup("red", (2846, 1713), 305, (0.58, 0.13))


def _minimap_groups(ledger: ex.ActionLedger) -> tuple[PlayerGroup, ...]:
    return ledger.minimap.groups if ledger.minimap is not None else ()


def _publish_hud_with_minimap(
    tmp_path, ledger: ex.ActionLedger, minimap: tuple[PlayerGroup, ...] | None
) -> None:
    """One HUD publication carrying `minimap`, into `ledger`."""
    source = FakeSource()
    ctx = dataclasses.replace(_context(tmp_path, source), ledger=ledger)

    async def capture_hud(tick, _timings):
        return Sighting(
            Perception(
                tick=tick,
                hud_readings={"food": 200, "population": "4/5"},
                minimap=minimap,
                spatial_valid=False,
                hud_only=True,
            )
        )

    source.capture_hud = capture_hud
    _run(perceive.perceive_hud_once(ctx, 1))


def test_a_minimap_reading_reaches_the_ledger(tmp_path, gates) -> None:
    ledger = ex.ActionLedger()
    _publish_hud_with_minimap(tmp_path, ledger, (_RED_BASE,))
    assert _minimap_groups(ledger) == (_RED_BASE,)


def test_a_frame_without_a_minimap_reading_keeps_the_last(tmp_path, gates) -> None:
    ledger = ex.ActionLedger()
    ledger.observe_minimap((_RED_BASE,), captured_at=0.0)
    _publish_hud_with_minimap(tmp_path, ledger, None)
    assert _minimap_groups(ledger) == (_RED_BASE,)


def test_an_older_minimap_reading_does_not_replace_a_newer() -> None:
    ledger = ex.ActionLedger()
    ledger.observe_minimap((_RED_BASE,), captured_at=10.0)
    ledger.observe_minimap((), captured_at=9.0)
    assert _minimap_groups(ledger) == (_RED_BASE,)


def test_the_surroundings_reach_the_ledger(tmp_path, gates) -> None:
    ledger = ex.ActionLedger()
    ledger.observe_minimap((PlayerGroup("blue", (2800, 1800), 400, (0.8, 0.4)),), captured_at=0.0)
    ledger.observe_surroundings(Surroundings(mines=(_GOLD_MINE,)), captured_at=0.0)
    source = FakeSource()
    ctx = dataclasses.replace(_context(tmp_path, source), ledger=ledger)

    async def capture_hud(tick, _timings):
        return Sighting(
            Perception(
                tick=tick,
                surroundings=Surroundings(mines=(_GOLD_MINE,)),
                captured_at=30.0,
                spatial_valid=False,
                hud_only=True,
            )
        )

    source.capture_hud = capture_hud
    _run(perceive.perceive_hud_once(ctx, 1))
    assert ledger.base_watch.last_reading_at == 30.0
