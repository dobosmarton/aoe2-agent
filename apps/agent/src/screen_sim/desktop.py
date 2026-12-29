"""What stands in for the computer the game runs on: its window, its screen and its input.

The agent reaches the game in 3 places only. Each has a stand-in here, so nothing is ever
clicked, typed or captured on the real desktop.
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, NamedTuple, cast

from .. import executor
from ..capture import Frame
from ..screen import use_grabber
from ..window import GameGeometry, NullBackend, use_backend
from .drawing import draw
from .ground import Pixel
from .scene import HEIGHT, WIDTH

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

    from .album import Album
    from .scene import Scene

# Seconds the real input library waits after each call.
_INPUT_PAUSE = 0.02


@dataclass(slots=True)
class LiveScene:
    """A scene that goes on in real time. One thread can draw it while another clicks."""

    scene: Scene
    seen_at: float = field(default_factory=time.monotonic)
    lock: Lock = field(default_factory=Lock)

    @contextmanager
    def now(self) -> Iterator[Scene]:
        with self.lock:
            instant = time.monotonic()
            self.scene.advance(instant - self.seen_at)
            self.seen_at = instant
            yield self.scene


class SceneWindow(NullBackend):
    """The game's window, always in front."""

    def geometry(self) -> GameGeometry | None:
        return GameGeometry(0, 0, WIDTH, HEIGHT)


@dataclass(frozen=True, slots=True)
class SceneGrabber:
    """The screen capture."""

    live: LiveScene

    def grab(
        self, geometry: GameGeometry | None, monitor: int, *, after: float | None = None
    ) -> Frame:
        del geometry, monitor, after  # The picture is drawn now, so it is always later.
        with self.live.now() as scene:
            captured_at = time.monotonic()
            picture = draw(scene)
        return Frame(picture.tobytes(), picture.width, picture.height, captured_at)

    def close(self) -> None:
        return None


class CursorPosition(NamedTuple):
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class SceneInput:
    """The mouse and the keyboard, with the names of the real input library.

    Only what one order uses is here. Another call raises, so the order fails visibly.
    """

    live: LiveScene
    album: Album | None = None  # Where each input is shown to a person, if anywhere.

    def moveTo(self, x: int, y: int) -> None:
        with self.live.now() as scene:
            scene.cursor = Pixel(x, y)
        time.sleep(_INPUT_PAUSE)

    def click(self, x: int, y: int) -> None:
        with self.live.now() as scene:
            scene.cursor = Pixel(x, y)
            self._show(f"Click at {x}, {y}", scene)
            scene.click()
        time.sleep(_INPUT_PAUSE)

    def press(self, key: str) -> None:
        with self.live.now() as scene:
            self._show(f"Key {key}", scene)
            scene.press(key)
        time.sleep(_INPUT_PAUSE)

    def position(self) -> CursorPosition:
        with self.live.now() as scene:
            return CursorPosition(round(scene.cursor.x), round(scene.cursor.y))

    def _show(self, what: str, scene: Scene) -> None:
        if self.album is not None:
            self.album.add(what, scene)


@contextmanager
def use_desktop(live: LiveScene, album: Album | None = None) -> Iterator[None]:
    """Give the agent this scene in place of the real window, screen, mouse and keyboard."""
    stand_in = cast("ModuleType", cast("object", SceneInput(live, album)))
    real_module, real_input = sys.modules["pyautogui"], executor.pyautogui
    with use_backend(SceneWindow()), use_grabber(SceneGrabber(live)):
        executor.pyautogui = stand_in
        sys.modules["pyautogui"] = stand_in  # The capture asks it for the cursor.
        try:
            yield
        finally:
            executor.pyautogui, sys.modules["pyautogui"] = real_input, real_module


__all__ = ["LiveScene", "use_desktop"]
