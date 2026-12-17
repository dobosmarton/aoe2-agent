"""Pure eligibility and executable descriptions for the bounded action catalog."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias, cast

from ..entity_utils import CLASSES_BY_KIND, GATHER_CLASSES_BY_KIND, RESOURCE_KINDS, ResourceKind
from ..players import ENEMY_COLORS, sighting_of
from .allocation import gatherable_kinds, move_source
from .catalog import (
    AGE_UPS,
    BY_ID,
    ELITE_UNIQUE_UNIT,
    POPULATION_LIMIT,
    RESEARCH,
    SPECS,
    UNIQUE_UNIT,
    ActionSpec,
    age_reached,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..players import EnemyColor, EnemySighting
    from .state import PolicyState

CandidateId: TypeAlias = str
_HOUSE_HEADROOM = 2
# Villagers ordered but not yet delivered. With one, the Town Center idled between
# a villager's arrival and the next order: 2-3 s of every 16 s cycle live.
_VILLAGER_QUEUE_DEPTH = 2


def housing_needed(state: PolicyState) -> bool:
    """One TC needs a house when committed population leaves little room."""
    return (
        state.population_known
        and 0 < state.population_cap < POPULATION_LIMIT
        and state.population_cap - state.population - state.pending_population <= _HOUSE_HEADROOM
    )


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    """One eligible action; templates are copied at the validation boundary."""

    id: CandidateId
    description: str
    cost: Mapping[str, int]
    actions: tuple[Mapping[str, object], ...]

    def render(self) -> list[dict[str, object]]:
        return [dict(action) for action in self.actions]


def eligible(spec: ActionSpec, state: PolicyState) -> bool:
    """Game feasibility only. Goals and preferred timing belong to the selector."""
    if spec.id == "wait":
        return True
    if spec.id in state.pending_actions or spec.id in state.suppressed_actions:
        return False
    if not state.civilization.offers(spec):
        return False
    if not state.age_known and (spec.kind == "research" or spec.age != "Dark Age"):
        return False
    if not age_reached(state.age, spec.age):
        return False
    if not spec.requires.issubset(state.buildings_seen):
        return False
    if any(
        kind not in state.known_resources or state.uncommitted(kind) < price
        for kind, price in state.civilization.cost_of(spec)
    ):
        return False

    if spec.kind == "build":
        if not state.spatial_valid or spec.subject in state.pending_buildings:
            return False
        if state.idle_present is not True and "villager" not in state.visible_classes:
            return False
        if spec.unique and spec.subject in state.buildings_seen:
            return False
        if spec.subject == "house" and not housing_needed(state):
            return False
        if spec.subject == "lumber_camp" and "tree" not in state.visible_classes:
            return False
        if (
            spec.subject == "mining_camp"
            and not {"gold_mine", "stone_mine"} & state.visible_classes
        ):
            return False
    if spec.kind == "research":
        if (
            spec.subject in state.researched
            or spec.subject in state.pending_research
            or spec.subject in state.research_purchases
        ):
            return False
        if spec.id in _AGE_UP_IDS and not _age_up_ready(spec.id, state):
            return False
        if spec.after and not _line_reached(spec.after, state):
            return False
    if spec.kind == "train" and (
        not state.population_known
        or state.population_cap <= 0
        or state.population + state.pending_population >= state.population_cap
    ):
        return False
    if spec.id == "queue_villager" and state.pending_villagers >= _VILLAGER_QUEUE_DEPTH:
        return False
    if spec.kind == "assign":
        if not state.spatial_valid or not state.idle_present or state.assignment_pending:
            return False
        if spec.subject not in RESOURCE_KINDS:
            return False
        if spec.subject not in gatherable_kinds(state.age):
            return False
        if not GATHER_CLASSES_BY_KIND[cast("ResourceKind", spec.subject)] & state.visible_classes:
            return False
    if spec.kind == "reassign" and (
        not state.spatial_valid
        or state.assignment_pending
        or _reassignment_source(cast("ResourceKind", spec.subject), state) is None
    ):
        return False
    if spec.kind == "attack" and not _can_attack(spec.subject, state):
        return False
    return spec.kind != "handoff" or state.own_army_present


def _line_reached(earlier: str, state: PolicyState) -> bool:
    """Whether research `earlier` is done, or the civilization got it free: either
    way the next upgrade of its line takes its slot."""
    return earlier in state.research_time_elapsed or RESEARCH[earlier].id in state.civilization.free


def _can_attack(color: str, state: PolicyState) -> bool:
    """Whether there are soldiers to send, none known to be busy, and an enemy group of
    `color` to send them to."""
    army_busy = state.army is not None and not state.army.idle
    return (
        bool(state.military)
        and not army_busy
        and color in ENEMY_COLORS
        and state.largest_group(color) is not None
    )


def _attack_texts(color: EnemyColor, state: PolicyState) -> tuple[str, ...]:
    """Where the enemy is, how much of it is left, and when the army last went there."""
    sighting = sighting_of(color, state.enemies)
    order = state.last_attack
    texts = () if sighting is None else (_sighting_text(sighting),)
    if order is None or order.color != color:
        return texts
    return (
        *texts,
        f"The army was last sent against it {order.seconds_ago(state.captured_at)} s ago, "
        f"when it covered {order.target_area} minimap pixels.",
    )


def _sighting_text(sighting: EnemySighting) -> str:
    """Where an enemy is and how much of it is left, as the minimap shows it."""
    size = (
        f"It covers {sighting.area} minimap pixels, of the {sighting.peak_area} it covered at most."
    )
    if sighting.distance is None:
        return size
    return f"It is {sighting.distance:.2f} map widths from your base. {size}"


def _reassignment_source(target: ResourceKind, state: PolicyState) -> ResourceKind | None:
    """The resource a working villager moved to `target` comes from, or None.

    The allocation in force decides whether a move is due (`move_source`). Both ends
    must be in view: a villager by its source's resource to click, and a `target`
    to send it to. Every worker count must be read, or a share could not be judged.
    """
    kinds = gatherable_kinds(state.age)
    if (
        state.allocation is None
        or target not in kinds
        or any(kind not in state.villager_jobs for kind in kinds)
        or "villager" not in state.visible_classes
        or not GATHER_CLASSES_BY_KIND[target] & state.visible_classes
    ):
        return None
    in_view: list[ResourceKind] = [
        kind for kind in kinds if CLASSES_BY_KIND[kind] & state.visible_classes
    ]
    return move_source(state.allocation, state.villager_jobs, target, in_view)


_AGE_UP_IDS = frozenset(age_up.action_id for age_up in AGE_UPS.values())


def _age_up_ready(action_id: str, state: PolicyState) -> bool:
    """Whether this is the current age's age-up and its buildings stand."""
    age_up = AGE_UPS.get(state.age)
    return (
        age_up is not None
        and age_up.action_id == action_id
        and len(state.buildings_seen & age_up.buildings) >= age_up.buildings_needed
    )


def feasible_candidates(state: PolicyState) -> tuple[ActionCandidate, ...]:
    return tuple(candidate_for(spec, state) for spec in SPECS if eligible(spec, state))


def find_candidate(
    candidates: tuple[ActionCandidate, ...], candidate_id: str
) -> ActionCandidate | None:
    return next((candidate for candidate in candidates if candidate.id == candidate_id), None)


def candidate_for(spec: ActionSpec, state: PolicyState) -> ActionCandidate:
    commands: tuple[dict[str, object], ...]
    description = state.civilization.description_of(spec)
    if spec.kind == "build":
        commands = (
            {
                "type": "build",
                "menu": spec.menu,
                "building_key": spec.key,
                "intent": f"Build {spec.subject.replace('_', ' ')} (TypeSafe)",
            },
        )
    elif spec.kind == "research":
        if spec.id == ELITE_UNIQUE_UNIT.id:
            bought = state.units_bought.get(UNIQUE_UNIT.subject, 0)
            description = f"{description} Unique units bought so far this game: {bought}."
        commands = ({"type": "research", "tech": spec.subject, "intent": spec.id},)
    elif spec.kind == "train" and spec.subject == "villager":
        commands = ({"type": "queue_villager", "intent": spec.id},)
    elif spec.kind == "train":
        bought = state.units_bought.get(spec.subject, 0)
        description = f"{description} Bought so far this game: {bought}."
        commands = ({"type": "train_unit", "unit": spec.subject, "intent": spec.id},)
    elif spec.kind == "assign":
        commands = ({"type": "assign_idle", "resource": spec.subject, "intent": spec.id},)
    elif spec.kind == "reassign":
        source = _reassignment_source(cast("ResourceKind", spec.subject), state)
        if source is None:
            raise ValueError(f"{spec.id} offered with no villager due to move")
        description = f"{description} Now that is {source}."
        commands = (
            {"type": "reassign", "source": source, "resource": spec.subject, "intent": spec.id},
        )
    elif spec.kind == "attack" and spec.subject in ENEMY_COLORS:
        description = " ".join((description, *_attack_texts(spec.subject, state)))
        commands = ({"type": "attack_army", "color": spec.subject, "intent": spec.id},)
    else:
        commands = ()
    return ActionCandidate(
        id=spec.id,
        description=description,
        cost=MappingProxyType(dict(state.civilization.cost_of(spec))),
        actions=tuple(MappingProxyType(dict(command)) for command in commands),
    )


def candidate_by_id(candidate_id: str, state: PolicyState) -> ActionCandidate | None:
    spec = BY_ID.get(candidate_id)
    if spec is None or not eligible(spec, state):
        return None
    return candidate_for(spec, state)


__all__ = [
    "ActionCandidate",
    "CandidateId",
    "candidate_by_id",
    "eligible",
    "feasible_candidates",
    "find_candidate",
    "housing_needed",
]
