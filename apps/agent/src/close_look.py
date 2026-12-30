"""A second, closer look at the ground around the Town Center, for food the first one missed.

Villagers eat sheep right beside the Town Center. There the detector was unsure of them on
the full picture: on 2026-12-29 it missed them in 12 of 18 pictures of the first minute, so
new villagers cut wood instead. On a cut of the same picture the detector sees them larger,
and was sure of them in all 12.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .detector_scale import TC_CLASS
from .entity_utils import GATHER_CLASSES_BY_KIND
from .hud_layout import Rect
from .targeting import MIN_TARGET_CONFIDENCE

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .entity_snapshot import EntitySnapshot

_FOOD = GATHER_CLASSES_BY_KIND["food"]
# The cut has the shape of the frame and this share of its width.
_CUT_SHARE = 0.66
# After a look that found nothing the next one waits: later in a game there is no wild food.
_SECONDS_AFTER_VAIN_LOOK = 5.0


@dataclass(slots=True)
class CloseLook:
    """When to look closer, and where."""

    _next_at: float = -math.inf

    def cut(
        self, entities: Iterable[EntitySnapshot], frame_size: tuple[int, int], now: float
    ) -> Rect | None:
        """The part of the frame around the Town Center to detect again, if a look is due."""
        seen = list(entities)
        home = next((entity for entity in seen if entity.class_name == TC_CLASS), None)
        if home is None or now < self._next_at or any(_is_sure_food(entity) for entity in seen):
            return None
        return _cut_around(home.center, frame_size)

    def note(self, found: Sequence[EntitySnapshot], now: float) -> None:
        """Take in what the look at `now` found."""
        self._next_at = now if found else now + _SECONDS_AFTER_VAIN_LOOK


def food_in_cut(entities: Iterable[EntitySnapshot], cut: Rect) -> tuple[EntitySnapshot, ...]:
    """The sure food among what was detected in `cut`, at its place in the whole frame."""
    return tuple(_moved(entity, cut) for entity in entities if _is_sure_food(entity))


def with_food(
    entities: Iterable[EntitySnapshot], found: Sequence[EntitySnapshot], cut: Rect
) -> tuple[EntitySnapshot, ...]:
    """What the frame shows, with the food `found` in `cut` for what it was unsure of there."""
    if not found:
        return tuple(entities)
    kept = (entity for entity in entities if not (_is_food(entity) and cut.contains(entity.center)))
    return (*kept, *found)


def _is_food(entity: EntitySnapshot) -> bool:
    return entity.class_name in _FOOD


def _is_sure_food(entity: EntitySnapshot) -> bool:
    return _is_food(entity) and entity.confidence >= MIN_TARGET_CONFIDENCE


def _cut_around(center: tuple[float, float], frame_size: tuple[int, int]) -> Rect:
    """The cut with `center` in its middle, moved inside the frame where it would leave it."""
    width, height = frame_size
    cut_width, cut_height = round(width * _CUT_SHARE), round(height * _CUT_SHARE)
    x0 = min(max(round(center[0] - cut_width / 2), 0), width - cut_width)
    y0 = min(max(round(center[1] - cut_height / 2), 0), height - cut_height)
    return Rect(x0, y0, x0 + cut_width, y0 + cut_height)


def _moved(entity: EntitySnapshot, cut: Rect) -> EntitySnapshot:
    """`entity` at its place in the frame, with an id that no detection of the frame has."""
    box = entity.bbox
    if box is not None:
        box = (box[0] + cut.x0, box[1] + cut.y0, box[2] + cut.x0, box[3] + cut.y0)
    center = (entity.center[0] + cut.x0, entity.center[1] + cut.y0)
    return replace(entity, id=f"close_{entity.id}", bbox=box, center=center)


__all__ = ["CloseLook", "food_in_cut", "with_food"]
