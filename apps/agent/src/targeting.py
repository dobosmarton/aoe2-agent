"""Where to click an object so that the click reaches it.

A click on a HUD panel never reaches the map. A click where another object overlaps
the target may select that object instead: live, clicks meant for villagers
selected a cow, the Town Center and, 28 times in game 13, a spearman. Choosing a
target and clicking it both go through `click_point`, so the click lands where the
choice was judged and a chosen target is never refused at the click.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from .camera_motion import MOBILE_CLASSES
from .detector_scale import TC_CLASS
from .entity_snapshot import snapshot_entities
from .entity_utils import (
    CLASSES_BY_KIND,
    DROP_OFF_CLASSES_BY_KIND,
    GATHER_CLASSES_BY_KIND,
    ResourceKind,
    dist,
)
from .hud_layout import Rect
from .placement_rules import tiles_to_nearest

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from .entity_snapshot import Box, EntitySnapshot
    from .hud_layout import HudLayout

# Ground a unit is drawn above, so a click on a unit standing on it still selects
# the unit. A farm is left out: its farmer walks the field, so a click that lands
# after the farmer has moved on selects the farm. Game 14 lost 8 builder clicks so,
# 7 of them on farmers that had stood still in the two views before.
_GROUND_CLASSES: frozenset[str] = frozenset(
    {*CLASSES_BY_KIND["wood"], *CLASSES_BY_KIND["gold"], *CLASSES_BY_KIND["stone"]} | {"berry_bush"}
)
# An animal is eaten at the Town Center, inside the detected box but in front of the
# building: seen there at all, it takes the click.
_EATEN_AT_HOME: frozenset[str] = GATHER_CLASSES_BY_KIND["food"] & MOBILE_CLASSES
_GATHER_CLASSES: frozenset[str] = frozenset().union(*GATHER_CLASSES_BY_KIND.values())
# Where a click aims, as a share of the box height from the top: the box centre,
# or for the classes listed, the body. An animal or carcass at a villager's feet
# took clicks aimed at the centre.
_CENTRE_AIM = 0.5
_BODY_AIM: Mapping[str, float] = MappingProxyType({"villager": 0.35})
# Detections less sure than this don't authorize a right-click order.
MIN_TARGET_CONFIDENCE = 0.45
# Points tried across a box when its aim point is covered, per side, within the
# inner half of the box: a box's corners are often bare ground.
_SAMPLES_PER_SIDE = 5
_SAMPLE_MARGIN = 0.25
# How far a clear point keeps from another object's box, as a share of the target
# box's shorter side: detected boxes are a few pixels off the drawn sprite.
_CLEARANCE = 0.15


@dataclass(frozen=True, slots=True)
class ClickPoint:
    """Where to click an object, and whether no other object overlaps that point."""

    point: tuple[int, int]
    clear: bool


@dataclass(frozen=True, slots=True)
class ClickTarget:
    """An object and the point where a click reaches it."""

    entity_id: str
    class_name: str
    center: tuple[float, float]  # The box centre, which tells the object between frames.
    point: tuple[int, int]


def takes_click_from(target: str, other: str) -> bool:
    """Whether an `other` object overlapping `target` could receive a click meant for it.

    One of the same kind can't: any tree serves a click meant for a tree. A unit is
    drawn above the ground it stands on.
    """
    same_kind = other == target or any(
        target in classes and other in classes for classes in GATHER_CLASSES_BY_KIND.values()
    )
    unit_over_ground = (
        target in MOBILE_CLASSES and target not in _GATHER_CLASSES and other in _GROUND_CLASSES
    )
    animal_at_home = target in _EATEN_AT_HOME and other == TC_CLASS
    return not (same_kind or unit_over_ground or animal_at_home)


def _aim_point(class_name: str, box: Box) -> tuple[float, float]:
    """Where a click on this object should land when nothing is in the way."""
    x0, y0, x1, y1 = box
    share = _BODY_AIM.get(class_name, _CENTRE_AIM)
    return ((x0 + x1) / 2, y0 + (y1 - y0) * share)


def click_point(
    target: EntitySnapshot, others: Iterable[EntitySnapshot], layout: HudLayout
) -> ClickPoint | None:
    """Where to click `target`: the point of its box nearest its aim point.

    A point clear of other objects is preferred; without one, the aim point is
    returned as not clear. None when the target has no box or its aim point and
    every clear point lie under a HUD panel.
    """
    if target.bbox is None:
        return None
    x0, y0, x1, y1 = target.bbox
    clearance = min(x1 - x0, y1 - y0) * _CLEARANCE
    # Only a box overlapping the target can reach its inner half once grown by the
    # clearance, so the rest are left out up front.
    blockers = [
        _grown(other.bbox, clearance)
        for other in others
        if other.id != target.id
        and other.bbox is not None
        and Rect(*other.bbox).intersects(Rect(*target.bbox))
        and takes_click_from(target.class_name, other.class_name)
    ]
    aim = _aim_point(target.class_name, target.bbox)
    for point in sorted(_samples(target.bbox, aim), key=lambda sample: dist(sample, aim)):
        if layout.on_map(point) and not any(_inside(point, box) for box in blockers):
            return ClickPoint(_pixel(point), clear=True)
    return ClickPoint(_pixel(aim), clear=False) if layout.on_map(aim) else None


def gather_target(
    entities: Sequence[object],
    kind: ResourceKind,
    origin: tuple[float, float],
    layout: HudLayout,
    tile_width: float,
) -> ClickTarget | None:
    """The thing to gather `kind` from with the shortest way to a building that takes it in,
    of those a right-click order reaches cleanly; the nearest to `origin` with none in view.

    A villager walks to its first tree once, but to the camp with each load: on 2026-12-29
    most of them cut trees of a forest 13 tiles from the camp that stood between two others.
    """
    scene = snapshot_entities(list(entities))
    sources = _sure(scene, GATHER_CLASSES_BY_KIND[kind])
    drop_offs = [
        entity.center for entity in scene if entity.class_name in DROP_OFF_CLASSES_BY_KIND[kind]
    ]
    if not drop_offs:
        return _nearest_clear(sources, scene, origin, layout)

    def way(source: EntitySnapshot) -> tuple[int, float]:
        # In whole tiles: of two about as far from the camp the nearer to `origin` is better.
        to_drop_off = round(tiles_to_nearest(source.center, drop_offs, tile_width))
        return (to_drop_off, dist(source.center, origin))

    return _first_clear(sorted(sources, key=way), scene, layout)


def nearest_target(
    entities: Sequence[object],
    classes: frozenset[str],
    origin: tuple[float, float],
    layout: HudLayout,
) -> ClickTarget | None:
    """The nearest object of `classes` to `origin` that a click reaches cleanly.

    A label without a sure, current box can't authorize a physical right-click,
    and a point another object overlaps could order the villager there instead.
    """
    scene = snapshot_entities(list(entities))
    return _nearest_clear(_sure(scene, classes), scene, origin, layout)


def nearest_of(
    entities: Sequence[object],
    ids: Collection[str],
    origin: tuple[float, float],
    layout: HudLayout,
) -> ClickTarget | None:
    """The nearest object among `ids` to `origin` that a click reaches cleanly."""
    scene = snapshot_entities(list(entities))
    return _nearest_clear([entity for entity in scene if entity.id in ids], scene, origin, layout)


def _sure(scene: Iterable[EntitySnapshot], classes: frozenset[str]) -> list[EntitySnapshot]:
    """The objects of `classes` that are detected surely enough to order a villager to."""
    return [
        entity
        for entity in scene
        if entity.class_name in classes
        and (entity.raw_class_name is None or entity.raw_class_name in classes)
        and entity.confidence >= MIN_TARGET_CONFIDENCE
    ]


def _nearest_clear(
    candidates: Iterable[EntitySnapshot],
    scene: Sequence[EntitySnapshot],
    origin: tuple[float, float],
    layout: HudLayout,
) -> ClickTarget | None:
    nearest_first = sorted(candidates, key=lambda entity: dist(entity.center, origin))
    return _first_clear(nearest_first, scene, layout)


def _first_clear(
    candidates: Iterable[EntitySnapshot], scene: Sequence[EntitySnapshot], layout: HudLayout
) -> ClickTarget | None:
    for candidate in candidates:
        found = click_point(candidate, scene, layout)
        if found is not None and found.clear:
            return ClickTarget(candidate.id, candidate.class_name, candidate.center, found.point)
    return None


def _samples(box: Box, aim: tuple[float, float]) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    steps = [
        _SAMPLE_MARGIN + (1 - 2 * _SAMPLE_MARGIN) * i / (_SAMPLES_PER_SIDE - 1)
        for i in range(_SAMPLES_PER_SIDE)
    ]
    return [aim, *((x0 + width * sx, y0 + height * sy) for sx in steps for sy in steps)]


def _grown(box: Box, margin: float) -> Box:
    return (box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin)


def _inside(point: tuple[float, float], box: Box) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def _pixel(point: tuple[float, float]) -> tuple[int, int]:
    """The pixel holding `point`."""
    return (int(point[0]), int(point[1]))
