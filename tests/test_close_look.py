"""The second look around the Town Center, for food the full picture misses."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import numpy as np
import pytest
from core import DetectedEntity
from gameplay_agent.close_look import CloseLook, food_in_cut, with_food
from gameplay_agent.entity_snapshot import EntitySnapshot
from gameplay_agent.hud_layout import Rect
from gameplay_agent.loops.source import GameSource

if TYPE_CHECKING:
    from PIL import Image

_FRAME = (3024, 1898)
_CUT = Rect(500, 300, 2500, 1550)


def _seen(cls: str, center: tuple[float, float], confidence: float = 0.9) -> EntitySnapshot:
    x, y = center
    return EntitySnapshot(f"{cls}_0", cls, (x - 20, y - 20, x + 20, y + 20), center, confidence)


_HOME = _seen("town_center", (1500, 950))
_UNSURE_SHEEP = _seen("sheep", (1520, 990), confidence=0.3)


def test_a_look_goes_to_the_ground_around_the_town_center() -> None:
    cut = CloseLook().cut([_HOME], _FRAME, now=0.0)
    assert cut is not None and cut.contains(_HOME.center)


def test_a_cut_stays_inside_the_frame() -> None:
    cut = CloseLook().cut([_seen("town_center", (100, 1800))], _FRAME, now=0.0)
    assert cut is not None and Rect(0, 0, *_FRAME).encloses(cut)


def test_unsure_food_is_looked_at_again() -> None:
    assert CloseLook().cut([_HOME, _UNSURE_SHEEP], _FRAME, now=0.0) is not None


@pytest.mark.parametrize(
    "seen",
    [[_HOME, _seen("berry_bush", (1200, 1300))], [_seen("house", (1500, 950))]],
    ids=["sure food in view", "no town center in view"],
)
def test_no_look_without_a_reason_or_a_place(seen: list[EntitySnapshot]) -> None:
    assert CloseLook().cut(seen, _FRAME, now=0.0) is None


@pytest.mark.parametrize(("later", "looks"), [(1.0, False), (6.0, True)])
def test_a_look_that_found_nothing_is_not_repeated_at_once(later: float, looks: bool) -> None:
    look = CloseLook()
    look.note([], now=0.0)
    assert (look.cut([_HOME], _FRAME, now=later) is not None) is looks


def test_a_look_that_found_food_is_repeated_at_once() -> None:
    look = CloseLook()
    look.note([_seen("sheep", (1520, 990))], now=0.0)
    assert look.cut([_HOME], _FRAME, now=0.1) is not None


def test_food_in_a_cut_is_moved_to_its_place_in_the_frame() -> None:
    (sheep,) = food_in_cut([_seen("sheep", (1000, 700))], _CUT)
    assert (sheep.center, sheep.bbox) == ((1500, 1000), (1480, 980, 1520, 1020))


def test_only_sure_food_is_taken_from_a_cut() -> None:
    assert food_in_cut([_HOME, _UNSURE_SHEEP], _CUT) == ()


def test_found_food_replaces_what_the_frame_was_unsure_of() -> None:
    found = food_in_cut([_seen("sheep", (1020, 690))], _CUT)
    assert with_food([_HOME, _UNSURE_SHEEP], found, _CUT) == (_HOME, *found)


def test_a_look_without_a_find_changes_nothing() -> None:
    assert with_food([_HOME, _UNSURE_SHEEP], (), _CUT) == (_HOME, _UNSURE_SHEEP)


class _NearSightedDetector:
    """Sees the Town Center on a whole frame, and the sheep beside it only on a cut."""

    takes_pixels = True

    def detect_fast(self, image: Image.Image) -> list[DetectedEntity]:
        if image.width == _FRAME[0]:
            return [DetectedEntity("raw", "town_center", (1310, 820, 1690, 1080), (1500, 950), 0.9)]
        return [DetectedEntity("raw", "sheep", (980, 620, 1020, 660), (1000, 640), 0.8)]


def test_perception_adds_the_food_of_the_second_look() -> None:
    source = GameSource(detector=_NearSightedDetector())  # type: ignore[arg-type]
    pixels = np.full((_FRAME[1], _FRAME[0], 3), 40, dtype=np.uint8)
    seen = asyncio.run(source._detect(None, pixels))
    assert [entity.class_name for entity in seen] == ["town_center", "sheep"]
