#!/usr/bin/env python
"""Find out what macOS does to the agent's speed in a game, and how short a key can be.

Start a new game, full screen, and give no orders: the probe needs an idle villager. Then
run from Terminal.app, as for `macos_probe.py`:

    uv run --package gameplay-agent python scripts/macos_speed_probe.py

It takes under a minute and has two parts. The first sends nothing to the game: it times
short waits, the detector and the text reader. The second selects the Town Center and an idle villager in turn, with
shorter and shorter keys, and counts how many the game takes. The results are added to
logs/mac-probe/report.json.
"""

from __future__ import annotations

import os
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import macos_probe
import pyautogui
import Quartz
from detection.inference.detector import get_detector
from gameplay_agent.config import config
from gameplay_agent.keyboard_macos import release_stuck_modifiers, use_layout_keys
from gameplay_agent.process_speed import measure_speed
from gameplay_agent.resource_ocr import (
    calibration_for,
    read_selection_name_pixels,
    read_text_lines,
    role_as_class,
)
from gameplay_agent.screen import capture_native
from gameplay_agent.window_macos import input_allowed
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Callable

    from detection.inference.detector import EntityDetector
    from gameplay_agent.screen import NativeCapture

_GAME_MODE_SECONDS = 3.0  # Game Mode came on under a second after the game was in front.
_LOOKS = 5
_READS = 2
_HOLDS = (0.12, 0.05, 0.03, 0.01)  # The first is what the slowed agent did in every game.
_KEYS_FOR_EACH_HOLD = 10
# The part of the picture that holds the resource bar.
_BAR_HEIGHT, _BAR_WIDTH = 90, 1500
_SHOWN_WITHIN_SECONDS = 0.8
_BETWEEN_KEYS_SECONDS = 0.1
_TOWN_CENTER = "town_center"
_VILLAGER = "villager"
_KEY_OF = {_TOWN_CENTER: "h", _VILLAGER: "."}
_OTHER = {_VILLAGER: _TOWN_CENTER, _TOWN_CENTER: _VILLAGER}


@dataclass(frozen=True, slots=True)
class Speed:
    """How fast the agent runs beside the game. Times are medians in milliseconds."""

    priority: int  # 4 is the background class.
    wait_ms: float
    detector_ms: float
    text_ms: float


@dataclass(frozen=True, slots=True)
class KeyCount:
    """How many keys of one length the game took."""

    asked_ms: int
    held_ms: float
    sent: int
    taken: int
    shown_after_ms: float | None


def main() -> None:
    app, _ = macos_probe.require_game()
    _require_input_permission()
    use_layout_keys()
    detector = _agent_detector()
    if not macos_probe.bring_to_front(app):
        raise SystemExit("Couldn't bring the game to the front, so nothing was measured.")
    macos_probe.resting_window(app)
    time.sleep(_GAME_MODE_SECONDS)

    pid = app.processIdentifier()
    macos_probe.update_report("speed", asdict(measure_beside_game(pid, detector)))
    for hold in _HOLDS:
        count = count_keys(pid, hold)
        macos_probe.update_report(f"keys of {count.asked_ms} ms", asdict(count))


def _require_input_permission() -> None:
    if not input_allowed():
        raise SystemExit(
            "Allow this terminal in System Settings > Privacy & Security > Accessibility."
        )


def _agent_detector() -> EntityDetector:
    """The detector as the agent uses it in a game."""
    return get_detector(
        use_mock=False,
        imgsz=config.detection_imgsz,
        use_sahi=False,
        model_name=config.detection_model,
    )


def measure_beside_game(pid: int, detector: EntityDetector) -> Speed:
    _require_front(pid)
    rgb = capture_native().pixels()
    image = Image.fromarray(rgb)
    bar = rgb[:_BAR_HEIGHT, :_BAR_WIDTH]
    return Speed(
        priority=_own_priority(),
        wait_ms=round(measure_speed().wait_ms, 1),
        detector_ms=_median_ms(lambda: detector.detect_fast(image), _LOOKS),
        text_ms=_median_ms(lambda: read_text_lines(bar), _READS),
    )


def _require_front(pid: int) -> None:
    if not macos_probe.frontmost_is_game(pid):
        raise SystemExit("The game is no longer in front, so the probe stopped.")


def _own_priority() -> int:
    shown = subprocess.run(
        ["/bin/ps", "-o", "pri=", "-p", str(os.getpid())],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(shown.stdout)


def _median_ms(work: Callable[[], object], times: int) -> float:
    work()  # The first run also loads what the others find ready.
    return round(statistics.median(_took_ms(work) for _ in range(times)), 1)


def _took_ms(work: Callable[[], object]) -> float:
    started = time.perf_counter()
    work()
    return (time.perf_counter() - started) * 1000


def count_keys(pid: int, hold: float) -> KeyCount:
    """Select the Town Center and an idle villager in turn, with keys held for `hold`.

    Each key must change the selection, so after a lost key the same one is sent again.
    """
    selected = _start_selection(pid)
    held: list[float] = []
    shown: list[float] = []
    for _ in range(_KEYS_FOR_EACH_HOLD):
        wanted = _OTHER[selected]
        held.append(_hold_key(pid, _KEY_OF[wanted], hold))
        after = _shown_after(wanted)
        if after is not None:
            shown.append(after)
            selected = wanted
        time.sleep(_BETWEEN_KEYS_SECONDS)
    return KeyCount(
        asked_ms=round(hold * 1000),
        held_ms=round(statistics.median(held) * 1000, 1),
        sent=len(held),
        taken=len(shown),
        shown_after_ms=round(statistics.median(shown) * 1000) if shown else None,
    )


def _start_selection(pid: int) -> str:
    """Select the Town Center, then a villager, with keys as long as in every game so far."""
    for selection in (_TOWN_CENTER, _VILLAGER):
        _hold_key(pid, _KEY_OF[selection], _HOLDS[0])
        if _shown_after(selection) is None:
            raise SystemExit(f"The game showed no {selection}: start with idle villagers.")
        time.sleep(_BETWEEN_KEYS_SECONDS)
    return _VILLAGER


def _hold_key(pid: int, key: str, hold: float) -> float:
    """Press `key` for `hold` seconds, and return how long it really was down."""
    _require_front(pid)
    release_stuck_modifiers()
    code = pyautogui.platformModule.keyboardMapping[key]
    pressed = time.perf_counter()
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateKeyboardEvent(None, code, True))
    try:
        time.sleep(hold)
    finally:
        Quartz.CGEventPost(
            Quartz.kCGHIDEventTap, Quartz.CGEventCreateKeyboardEvent(None, code, False)
        )
    return time.perf_counter() - pressed


def _shown_after(selection: str) -> float | None:
    """How long until a picture was taken in which the panel names `selection`, or None
    when that takes too long."""
    released = time.monotonic()
    while time.monotonic() - released < _SHOWN_WITHIN_SECONDS:
        capture = capture_native(after=time.monotonic())
        if _selection_in(capture) == selection:
            return capture.captured_at - released
    return None


def _selection_in(capture: NativeCapture) -> str | None:
    calibration = calibration_for(capture.width, capture.height)
    if calibration is None:
        raise SystemExit(f"No calibration for a game of {capture.width}x{capture.height}.")
    return role_as_class(read_selection_name_pixels(capture.pixels(), calibration))


if __name__ == "__main__":
    main()
