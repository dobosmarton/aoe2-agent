"""The facts the strategist plans from: the situation, the gap to the next age, and the rules.

Everything here is read from the agent's own records or the action catalog. None
of it says what to do next; the strategist works that out from the objective.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .entity_utils import GATHER_CLASSES_BY_KIND, RESOURCE_KINDS
from .policy.allocation import gatherable_kinds
from .policy.army import unit_name, units_on_record
from .policy.catalog import (
    AGE_ORDER,
    AGE_UPS,
    BY_ID,
    POPULATION_LIMIT,
    PURCHASE_KINDS,
    SPECS,
    age_reached,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .players import EnemySighting
    from .policy.catalog import ActionSpec, Cost, Resource
    from .policy.sites import KnownMine
    from .policy.state import PolicyState

_UNREAD = "not read"
# A bank this large with no use for it is worth telling the strategist.
_STOCK_WORTH_TELLING = 1000
_MINES_LISTED = 8


def strategist_brief(
    state: PolicyState, recent_failures: Sequence[str], stuck: Sequence[str] = ()
) -> str:
    """The situation, the next age's gap, and the actions this age allows."""
    sections = [
        "## Situation (from the agent's records)",
        *_situation_lines(state, recent_failures),
        *_trouble_lines(state, stuck),
        "",
        "## Next age",
        _age_gap_line(state),
        "",
        "## Actions the agent can take in this age",
        *_rule_lines(state),
    ]
    return "\n".join(sections)


def _situation_lines(state: PolicyState, recent_failures: Sequence[str]) -> list[str]:
    lines = [
        _civilization_line(state),
        _villager_line(state),
        _population_line(state),
        _army_line(state),
        _enemy_line(state),
    ]
    lines.append(f"Buildings standing: {_counted_names(state)}.")
    lines.append(f"Researched: {_names(state.researched | state.research_purchases)}.")
    if state.building_purchases:
        lines.append(f"Paid for, not yet seen finished: {_names(state.building_purchases)}.")
    unpaid = state.pending_buildings - state.building_purchases
    if unpaid:
        lines.append(f"Placed, payment not yet seen: {_names(unpaid)}.")
    food_in_view = state.visible_classes & GATHER_CLASSES_BY_KIND["food"]
    lines.append(f"Natural food in view (sheep, berries, ...): {_names(food_in_view)}.")
    lines.append(
        f"Resources the agent gathers in this age: {', '.join(gatherable_kinds(state.age))}."
    )
    if recent_failures:
        lines.append("Recent failed actions: " + "; ".join(recent_failures) + ".")
    return lines


def _trouble_lines(state: PolicyState, stuck: Sequence[str]) -> list[str]:
    """What stands in the way: danger, losses, and needs no action can serve now."""
    lines = [_posture_line(state), _mine_line(state)]
    if state.lost_buildings:
        lines.append(f"Buildings lost and not rebuilt: {_names(state.lost_buildings)}.")
    if state.players_out:
        lines.append(f"Out of the game, no target any more: {_names(state.players_out)}.")
    if state.repair is not None and state.repair.life is not None:
        lines.append(f"Damaged: {state.repair.building}, {state.repair.life:.0%} of its life left.")
    unused = [kind for kind in RESOURCE_KINDS if state.spare(kind) >= _STOCK_WORTH_TELLING]
    if unused:
        lines.append(f"Banked and not used: {', '.join(unused)}.")
    if state.fruitless_targets:
        lines.append(
            "Attacks changed nothing on the minimap for: "
            f"{_names(frozenset(state.fruitless_targets))}. They may be out of the game."
        )
    if stuck:
        lines.append(f"No action can serve these now: {' | '.join(stuck)}.")
    return lines


def _posture_line(state: PolicyState) -> str:
    match state.posture:
        case "attack":
            return "The base is under attack: enemies move inside it."
        case "threat":
            return "Enemies move near the base."
        case "peace":
            return "No enemy moves near the base."


def _mine_line(state: PolicyState) -> str:
    """The mines the minimap shows, by distance in map widths."""
    if not state.mines:
        return "Gold and stone mines on the minimap: none known."
    mines = ", ".join(
        f"{mine.kind} at {mine.distance:.2f} ({_mine_text(mine)})"
        for mine in state.mines[:_MINES_LISTED]
    )
    return f"Mines on the minimap, in map widths from your base: {mines}."


def _mine_text(mine: KnownMine) -> str:
    if mine.running_low:
        return "nearly used up"
    if mine.has_camp:
        return "camp built"
    return "free" if mine.safe else "enemies near"


def _civilization_line(state: PolicyState) -> str:
    civilization = state.civilization
    unit = civilization.unique_unit
    if unit is None:
        return f"Civilization: {civilization.name}."
    return (
        f"Civilization: {civilization.name}. Its castle trains its unique unit "
        f"(train_unique_unit), the {unit.facts()}"
    )


def _villager_line(state: PolicyState) -> str:
    if state.villagers is None:
        return "Villagers: count not read."
    jobs = ", ".join(f"{kind} {state.villager_jobs.get(kind, _UNREAD)}" for kind in RESOURCE_KINDS)
    idle = "unknown" if state.idle_count is None else str(state.idle_count)
    return f"Villagers: {state.villagers} ({jobs}, idle {idle})."


def _population_line(state: PolicyState) -> str:
    if not state.population_known:
        return "Population: not read."
    return (
        f"Population: {state.population}/{state.population_cap}, "
        f"with {state.pending_population} more in production. "
        f"The game never allows more than {POPULATION_LIMIT}, villagers and army together."
    )


def _army_line(state: PolicyState) -> str:
    if state.military is None:
        return "Military units: not read."
    free = max(POPULATION_LIMIT - state.population, 0)
    texts = (
        f"Military units: {state.military} (population minus villagers).",
        f"{free} population slots are left before the limit.",
        *_bought_texts(state),
        _idle_army_text(state),
    )
    return " ".join(texts)


def _bought_texts(state: PolicyState) -> tuple[str, ...]:
    bought = units_on_record(state)
    if not bought:
        return ()
    counts = ", ".join(f"{unit_name(unit, state)} {count}" for unit, count in bought.items())
    return (f"Bought this game (losses not counted): {counts}.",)


def _idle_army_text(state: PolicyState) -> str:
    army = state.army
    if army is None:
        return "Whether soldiers are idle is not read yet."
    checked = army.seconds_ago(state.captured_at)
    if army.idle:
        return f"Soldiers are idle (checked {checked} s ago)."
    return f"No soldier was idle when last checked, {checked} s ago."


def _enemy_line(state: PolicyState) -> str:
    """Where each enemy is and how much of it is left, as the minimap shows it."""
    if not state.enemies:
        return "Enemies on the minimap: none seen."
    places = "; ".join(_sighting_text(enemy) for enemy in state.enemies)
    order = state.last_attack
    if order is None:
        return f"Enemies on the minimap: {places}."
    return (
        f"Enemies on the minimap: {places}. The army was last sent against "
        f"{order.color} {order.seconds_ago(state.captured_at)} s ago, when {order.color} "
        f"covered {order.target_area} minimap pixels."
    )


def _sighting_text(enemy: EnemySighting) -> str:
    place = "" if enemy.distance is None else f" {enemy.distance:.2f} map widths from your base"
    return (
        f"{enemy.color}{place}, {enemy.area} of the {enemy.peak_area} minimap pixels "
        "it covered at most"
    )


def _age_gap_line(state: PolicyState) -> str:
    age_up = AGE_UPS.get(state.age)
    if not state.age_known or age_up is None:
        return "No further age to reach." if state.age_known else "Current age not read."
    spec = BY_ID[age_up.action_id]
    costs = ", ".join(
        f"{price} {kind} (have {_banked(state, kind)})"
        for kind, price in state.civilization.cost_of(spec)
    )
    standing = state.buildings_seen & age_up.buildings
    missing = age_up.missing(standing)
    verdict = "requirement met" if missing == 0 else f"{missing} more needed"
    alone = f", or a {_names(age_up.enough_alone)} alone" if age_up.enough_alone else ""
    return (
        f"{_next_age(state.age)} costs {costs}. It also needs any {age_up.buildings_needed} of "
        f"{_names(age_up.buildings)}{alone}: {len(standing)} standing ({_names(standing)}), "
        f"{verdict}."
    )


def _banked(state: PolicyState, kind: Resource) -> int | str:
    return state.banked(kind) if kind in state.known_resources else _UNREAD


def _next_age(age: str) -> str:
    return AGE_ORDER[AGE_ORDER.index(age) + 1]


def _rule_lines(state: PolicyState) -> list[str]:
    """Each purchase of this age and before that the civilization offers, with its
    price. With the age unread, the Dark Age's."""
    return [
        _rule_line(spec, state.civilization.cost_of(spec))
        for spec in SPECS
        if spec.kind in PURCHASE_KINDS
        and (spec.age == "Dark Age" or age_reached(state.age, spec.age))
        and state.civilization.offers(spec)
    ]


def _rule_line(spec: ActionSpec, cost: Cost) -> str:
    price = ", ".join(f"{amount} {kind}" for kind, amount in cost) or "free"
    needs = f"; needs {_names(spec.requires)}" if spec.requires else ""
    return f"- {spec.id}: {price}{needs}."


def _counted_names(state: PolicyState) -> str:
    """The buildings that stand, with the number of those that stand more than once."""
    counts = {name: state.count_of(name) for name in sorted(state.buildings_seen)}
    return ", ".join(f"{name} x{n}" if n > 1 else name for name, n in counts.items()) or "none"


def _names(items: frozenset[str]) -> str:
    return ", ".join(sorted(items)) or "none"


__all__ = ["strategist_brief"]
