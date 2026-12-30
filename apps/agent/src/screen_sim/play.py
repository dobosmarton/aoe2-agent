"""One building order from start to end, with the agent's real eyes and hands.

The loop that watches the screen runs as in a game. Only the order is given: no strategist,
no policy and no model that costs money takes part.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, cast

from ..config import config
from ..executor import (
    ActionLedger,
    bind_ledger,
    clear_refresh_callbacks,
    ledger_policy_state,
    unbind_ledger,
)
from ..game_loop import connect_executor
from ..goal_logger import GoalLogger
from ..goals import GoalManager
from ..loops.context import LoopContext
from ..loops.perceive import perceive_loop
from ..loops.snapshot import FramePipe
from ..loops.source import GameActuator, GameSource
from ..memory import AgentMemory
from ..policy.candidates import blocked_by, candidate_for
from ..policy.catalog import BY_ID
from .desktop import LiveScene, use_desktop
from .scene import Scene
from .village import add_idle_villager, make_village

if TYPE_CHECKING:
    from collections.abc import Iterator

    from detection.inference.detector import DetectedEntity, EntityDetector
    from PIL import Image

    from ..loops.snapshot import SpatialRefresh
    from ..policy.candidates import Block
    from ..policy.catalog import ActionSpec
    from .album import Album
    from .blueprint import Blueprint

# In every third village somebody is idle, so a key finds the builder and no click is needed.
_IDLE_EVERY = 3
_TICK = 0.05
_FIRST_VIEW_TIMEOUT = 20.0


@dataclass(frozen=True, slots=True)
class Attempt:
    """What came of one order."""

    seed: int
    idle_villager: bool  # Whether there was one to find with a key.
    placed: bool
    failure: str  # Why the agent says it failed, or "".
    villagers_queued: int  # Trained by a key meant for the build menu.
    seconds: float
    view_ages: tuple[float, ...]  # Of each view the agent asked for, when it arrived.


@dataclass(frozen=True, slots=True)
class Trial:
    """What the agent is told to build, and how long each detection takes meanwhile."""

    building: Blueprint
    delays: tuple[float, ...]


class LateDetector:
    """The detector, as late as it was in a recorded game.

    A game keeps the computer busy. Without that, each view here would be fresher than any
    in a game, and the faults that come from an old view would never show.
    """

    takes_pixels = True

    def __init__(self, detector: EntityDetector, delays: tuple[float, ...], rng: Random) -> None:
        self._detector = detector
        self._delays = delays
        self._rng = rng

    def detect_fast(self, screenshot: bytes | Image.Image) -> list[DetectedEntity]:
        ready_at = time.monotonic() + self._next_delay()
        found = self._detector.detect_fast(screenshot)
        time.sleep(max(0.0, ready_at - time.monotonic()))
        return found

    def _next_delay(self) -> float:
        """A random delay, spread as the recorded ones are."""
        place = self._rng.uniform(0, len(self._delays) - 1)
        below = min(int(place), len(self._delays) - 2)
        low, high = self._delays[below], self._delays[below + 1]
        return low + (high - low) * (place - below)


class _TimedPipe(FramePipe):
    """The pipe between the loops, with a note of how old each view it hands over is."""

    __slots__ = ("view_ages",)

    def __init__(self) -> None:
        super().__init__()
        self.view_ages: list[float] = []

    def complete_spatial_refresh(
        self, request: asyncio.Future[SpatialRefresh], refresh: SpatialRefresh
    ) -> None:
        if refresh.sighting is not None:  # None: only the selection was read.
            self.view_ages.append(time.monotonic() - refresh.captured_at)
        super().complete_spatial_refresh(request, refresh)


@dataclass(frozen=True, slots=True)
class _Player:
    """The agent's loops around one scene, and what it is told to build."""

    order: ActionSpec
    ctx: LoopContext
    ledger: ActionLedger
    frames: _TimedPipe


async def order_building(
    trial: Trial, seed: int, detector: EntityDetector, album: Album | None = None
) -> Attempt:
    """Give the order of `trial` in the village of `seed`, and show it in `album`."""
    rng = Random(seed)
    scene = _scene(trial.building, seed, rng)
    idle_villager = scene.idle_count > 0
    late_detector = LateDetector(detector, trial.delays, rng)
    order = BY_ID[trial.building.action_id]
    with use_desktop(LiveScene(scene), album), _playing(order, late_detector) as player:
        watching = asyncio.create_task(perceive_loop(player.ctx))
        try:
            await _until_possible(player)
            asked_at = time.monotonic()
            failure = await _give_order(player)
            seconds = time.monotonic() - asked_at
        finally:
            player.ctx.stop.set()
            await watching
    return Attempt(
        seed=seed,
        idle_villager=idle_villager,
        placed=bool(scene.foundations),
        failure=failure,
        villagers_queued=scene.villagers_queued,
        seconds=seconds,
        view_ages=tuple(player.frames.view_ages),
    )


def _scene(ordered: Blueprint, seed: int, rng: Random) -> Scene:
    village = make_village(rng)
    if seed % _IDLE_EVERY == 0:
        add_idle_villager(village, rng)
    # An order starts as the one before it ends: with the Town Center selected.
    return Scene(village, ordered, selected=village.town_center)


async def _until_possible(player: _Player) -> None:
    """Wait until the agent has seen the village and would think of the building at all."""
    give_up_at = time.monotonic() + _FIRST_VIEW_TIMEOUT
    while (block := _block(player)) is not None:
        if time.monotonic() > give_up_at:
            raise TimeoutError(f"the agent never wanted to {player.order.id}: {block}")
        await asyncio.sleep(_TICK)


def _block(player: _Player) -> Block | None:
    return blocked_by(player.order, ledger_policy_state(player.ledger))


async def _give_order(player: _Player) -> str:
    """Give the order as the act loop does; why it failed, or ""."""
    order = candidate_for(player.order, ledger_policy_state(player.ledger))
    async with player.ctx.input_lock:
        results = await player.ctx.actuator.execute(order.render())
    return next((result.detail for result in results if not result.success), "")


@contextmanager
def _playing(order: ActionSpec, detector: LateDetector) -> Iterator[_Player]:
    """The agent with a fresh memory, wired up as in a game."""
    ledger = ActionLedger()
    ledger.buildings_confirmed.add("town_center")
    memory = AgentMemory()
    memory.action_ledger = ledger
    frames = _TimedPipe()
    with tempfile.TemporaryDirectory(prefix="screen-sim-") as folder:
        ctx = LoopContext(
            memory=memory,
            goal_manager=GoalManager(),
            goal_logger=GoalLogger(Path(folder)),
            # It has the one method the source calls, but is no subclass of the real detector.
            source=GameSource(cast("EntityDetector", cast("object", detector)), ledger=ledger),
            actuator=GameActuator(),
            ledger=ledger,
            frames=frames,
        )
        token, log_dir = bind_ledger(ledger), config.log_dir
        config.log_dir = Path(folder)
        connect_executor(frames)
        try:
            yield _Player(order, ctx, ledger, frames)
        finally:
            clear_refresh_callbacks()
            config.log_dir = log_dir
            unbind_ledger(token)


__all__ = ["Attempt", "LateDetector", "Trial", "order_building"]
