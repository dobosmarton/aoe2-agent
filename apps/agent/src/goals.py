"""Goal management for AoE2 LLM Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import structlog

from .entity_utils import extract_attrs
from .memory import AGE_SCORES, AgentMemory, GameState
from .players import enemy_named, sighting_of
from .policy.army import building_goal, unit_goal
from .policy.state import military_count

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .policy.allocation import Allocation

log = structlog.stdlib.get_logger()

# Enemy military classes from YOLO detection that trigger alarm
ALARM_CONFIDENCE_GATE = 0.45
RESOURCE_REWARD_DIVISOR = 1000.0
POPULATION_REWARD_FACTOR = 0.05
MAX_DISPLAY_GOALS = 5

THREAT_CLASSES = frozenset(
    {
        "militia_line",
        "spearman_line",
        "eagle_line",
        "archer_line",
        "skirmisher_line",
        "cavalry_archer",
        "hand_cannoneer",
        "scout_line",
        "knight_line",
        "camel_line",
        "battle_elephant",
        "ram",
        "mangonel_line",
        "scorpion",
        "trebuchet",
        "siege_tower",
        "unique_archer",
        "unique_cavalry",
        "unique_infantry",
        "unique_siege",
        "monk",
    }
)


@dataclass
class Goal:
    """A single goal for the agent to pursue."""

    name: str
    type: Literal["local", "global"]
    metric: (
        str  # observed villagers/workers, population, military, resources, age, or a named thing
    )
    target: int | float | str  # Numeric for resource/pop goals, string for "Feudal Age"
    priority: int  # 1-10 (10 = most urgent)
    created_turn: int
    deadline_turns: int | None = None
    progress: float = 0.0  # 0.0 to 1.0
    completed: bool = False
    failed: bool = False


def _enemy_progress(state: GameState, target: str) -> float | None:
    """How much of the most the named enemy showed on the minimap is gone; unknown
    while the minimap has not shown it."""
    sighting = sighting_of(enemy_named(target), state.enemies)
    return None if sighting is None else 1.0 - sighting.share_left


def _unit_progress(state: GameState, target: str) -> float:
    """The share bought of the units a goal asks for; none for a target it can't read."""
    goal = unit_goal(target)
    if goal is None:
        return 0.0
    return _share(state.units_bought.get(goal.unit, 0), goal.count)


def _building_progress(state: GameState, target: str) -> float:
    """The share standing of the buildings a goal asks for; none for a target it can't
    read."""
    goal = building_goal(target)
    if goal is None:
        return 0.0
    standing = int(goal.building in state.buildings_seen)
    return _share(state.building_counts.get(goal.building, standing), goal.count)


def _share(count: float, target: int | float | str) -> float:
    """Progress toward a numeric target; none toward a target of zero or less.

    Raises ValueError for a target that isn't a number.
    """
    goal = float(target)
    return count / goal if goal > 0 else 0.0


class GoalManager:
    """Manages active and completed goals, computes progress and rewards."""

    def __init__(self) -> None:
        self.active_goals: list[Goal] = []
        self.completed_goals: list[Goal] = []
        self._prev_state: dict[str, object] | None = None
        self._resource_readings: dict[str, object] = {}
        self._alarm_active: bool = False
        # Latest strategist allocation; None until it answers, and for the
        # whole game when the LLM is down — the seeded per-age mix covers that.
        self.allocation: Allocation | None = None
        self.revision: int = 0

    def set_goals(self, goals: list[Goal]) -> None:
        """Replace active goals with new ones from the strategist.

        Merges progress for goals in both lists and revises the actor's goal
        generation when the strategic target changes.
        """
        old_signature = tuple((g.name, g.metric, g.target, g.priority) for g in self.active_goals)
        old_by_name = {g.name: g for g in self.active_goals}
        for goal in goals:
            old = old_by_name.get(goal.name)
            if old:
                goal.progress = old.progress
                goal.completed = old.completed
        self.active_goals = [g for g in goals if not g.completed]
        if (
            tuple((g.name, g.metric, g.target, g.priority) for g in self.active_goals)
            != old_signature
        ):
            self.revision += 1

    def set_allocation(self, allocation: Allocation | None) -> None:
        if self.allocation != allocation:
            self.allocation = allocation
            self.revision += 1

    def evaluate_progress(
        self,
        game_state: GameState,
        turn: int,
        observed_keys: frozenset[str] | None = None,
    ) -> None:
        """Update progress for all active goals based on current game state."""
        for goal in self.active_goals:
            if goal.completed or goal.failed:
                continue

            progress = self._compute_goal_progress(goal, game_state, observed_keys)
            if progress is not None:
                goal.progress = min(1.0, max(0.0, progress))

            if goal.progress >= 1.0:
                goal.completed = True
                self.completed_goals.append(goal)

            # Check deadline
            if goal.deadline_turns is not None:
                turns_elapsed = turn - goal.created_turn
                if turns_elapsed > goal.deadline_turns and not goal.completed:
                    goal.failed = True

        # Remove completed/failed from active
        self.active_goals = [g for g in self.active_goals if not g.completed and not g.failed]

    def _compute_goal_progress(
        self, goal: Goal, state: GameState, observed_keys: frozenset[str] | None = None
    ) -> float | None:
        """Compute progress from a known metric; unreadable data stays unknown."""
        metric = goal.metric
        target = goal.target

        # Numeric metrics — target must be convertible to float
        try:
            if metric == "population":
                if observed_keys is not None and "population" not in observed_keys:
                    return None
                return _share(state.population, target)

            if metric == "villagers":
                if state.villagers is None or (
                    observed_keys is not None and "villagers" not in observed_keys
                ):
                    return None
                return _share(state.villagers, target)

            if metric == "military":
                if state.villagers is None or (
                    observed_keys is not None and not {"population", "villagers"} <= observed_keys
                ):
                    return None
                return _share(military_count(state.population, state.villagers), target)

            if metric.endswith("_workers"):
                kind = metric.removesuffix("_workers")
                count = state.worker_counts.get(kind)
                if count is None or (observed_keys is not None and metric not in observed_keys):
                    return None
                return _share(count, target)

            if metric in ("food", "wood", "gold", "stone"):
                if observed_keys is not None and metric not in observed_keys:
                    return None
                return _share(state.resources.get(metric, 0), target)
        except (ValueError, TypeError):
            return 0.0

        if metric == "building":
            return _building_progress(state, str(target))

        if metric == "research":
            return float(target in state.research_paid)

        if metric == "enemy":
            return _enemy_progress(state, str(target))

        if metric == "unit":
            return _unit_progress(state, str(target))

        if metric == "age" and isinstance(target, str):
            if observed_keys is not None and "age" not in observed_keys:
                return None
            current_score = AGE_SCORES.get(state.current_age, 0.0)
            target_score = AGE_SCORES.get(target, 1.0)
            return current_score / target_score if target_score > 0 else 0.0

        # Unknown metric (or age with a non-string target) — can't compute
        return 0.0

    def compute_turn_reward(self, prev_state: GameState, curr_state: GameState) -> dict:
        """Compute reward breakdown from state deltas, weighted by goal priorities."""
        reward = {"total": 0.0}

        # Resource deltas
        for res in ("food", "wood", "gold", "stone"):
            prev = prev_state.resources.get(res, 0)
            curr = curr_state.resources.get(res, 0)
            delta = curr - prev
            reward[res] = round(delta / RESOURCE_REWARD_DIVISOR, 4)
            reward["total"] += reward[res]

        # Population delta
        pop_delta = curr_state.population - prev_state.population
        reward["population"] = round(pop_delta * POPULATION_REWARD_FACTOR, 4)
        reward["total"] += reward["population"]

        # Age progress
        prev_age = AGE_SCORES.get(prev_state.current_age, 0.0)
        curr_age = AGE_SCORES.get(curr_state.current_age, 0.0)
        age_delta = curr_age - prev_age
        reward["age"] = round(age_delta, 4)
        reward["total"] += reward["age"]

        reward["total"] = round(reward["total"], 4)
        return reward

    def get_context_for_llm(self) -> str:
        """Format active goals for injection into executor context."""
        if not self.active_goals:
            return ""

        sorted_goals = sorted(self.active_goals, key=lambda g: g.priority, reverse=True)
        top_goals = sorted_goals[:MAX_DISPLAY_GOALS]

        lines = ["## Active Goals (follow in priority order)"]
        for goal in top_goals:
            priority_label = (
                "HIGH" if goal.priority >= 8 else "MED" if goal.priority >= 5 else "LOW"
            )
            type_label = "LOCAL" if goal.type == "local" else "GLOBAL"
            pct = int(goal.progress * 100)

            if isinstance(goal.target, (int, float)):
                current = int(goal.progress * goal.target)
                progress_str = f"{current}/{int(goal.target)} ({pct}%)"
            else:
                progress_str = f"{pct}%"

            lines.append(f"  [{priority_label}] [{type_label}] {goal.name}: {progress_str}")

        # Recently completed (last 3)
        if self.completed_goals:
            recent_completed = self.completed_goals[-3:]
            lines.append("")
            for goal in recent_completed:
                lines.append(f"  [DONE] {goal.name}")

        return "\n".join(lines)

    def get_state_snapshot(self, game_state: GameState) -> dict[str, object]:
        """Get a serializable snapshot of game state for the strategist."""
        return {
            "resources": dict(game_state.resources),
            "population": game_state.population,
            "population_cap": game_state.population_cap,
            "villagers": game_state.villagers,
            "worker_counts": dict(game_state.worker_counts),
            "age": game_state.current_age,
            "idle_tc": game_state.idle_tc,
            "under_attack": game_state.under_attack,
            "enemy_located": game_state.enemy_located,
        }

    def get_goals_summary(self) -> str:
        """Get a text summary of current goals for the strategist."""
        lines = []
        for goal in self.active_goals:
            pct = int(goal.progress * 100)
            status = "DONE" if goal.completed else f"{pct}%"
            lines.append(f"  {goal.type}/{goal.name} P{goal.priority}: {status}")
        for goal in self.completed_goals[-5:]:
            lines.append(f"  COMPLETED: {goal.name}")
        return "\n".join(lines) if lines else "No goals yet."

    # --- Resource readings cache ---

    @property
    def observed_resource_fields(self) -> frozenset[str]:
        """Resource names present in the most recent authoritative OCR read."""
        return frozenset(self._resource_readings) & frozenset({"food", "wood", "gold", "stone"})

    @property
    def observed_population(self) -> bool:
        return "population" in self._resource_readings

    def update_resource_readings(
        self, readings: dict[str, object], memory: AgentMemory | None = None
    ) -> None:
        """Cache perception OCR readings and update observed game state."""
        if not readings:
            self._resource_readings = {}
            if memory is not None:
                memory.apply_hud_readings({})
            return
        self._resource_readings = readings
        log.debug("resource_readings_cached", **readings)

        # Also update the memory's game state if provided
        if memory:
            memory.apply_hud_readings(readings)
            # Age goes through a dedicated observation channel; model responses
            # cannot change the current age.
            if "age" in readings:
                memory.update_age(cast("str", readings["age"]))

    def get_resource_context(self) -> str:
        """Format cached resource readings for executor context."""
        if not self._resource_readings:
            return ""
        r = self._resource_readings
        lines = [
            "## Resource Status (from perception OCR)",
            f"- Food: {r.get('food', '?')}",
            f"- Wood: {r.get('wood', '?')}",
            f"- Gold: {r.get('gold', '?')}",
            f"- Stone: {r.get('stone', '?')}",
            f"- Population: {r.get('population', '?')}",
            f"- Age: {r.get('age', '?')}",
        ]
        return "\n".join(lines)

    # --- Alarm system ---

    def check_alarm(self, detected_entities: list, ownership: Mapping[str, tuple]) -> bool:
        """Scan YOLO entities for enemy military threats.

        `ownership` is the detection pass's colour classification, keyed by
        entity id. It is passed in rather than recomputed: classifying the same
        frame twice cost 15 s of the detect phase (run 2026-08-20).

        Returns True if enemy threat detected, also injects emergency goals.
        """
        # Step 1: Find candidate military entities (confidence gate to avoid false alarms)
        candidates = []
        for entity in detected_entities:
            attrs = extract_attrs(entity)
            if attrs.class_name in THREAT_CLASSES and attrs.confidence >= ALARM_CONFIDENCE_GATE:
                candidates.append(entity)

        if not candidates:
            self._alarm_active = False
            return False

        # Step 2: Only positively identified enemies can trigger a team alarm.
        # Unknown units may be allied; a failed classifier is not evidence of
        # hostility and must not pull the economy into defensive control.
        threats_found = []
        if ownership:
            from detection.inference.ownership import Owner

            candidate_ids = {extract_attrs(e).entity_id for e in candidates}
            for eid, (owner, _ratio) in ownership.items():
                if eid in candidate_ids and owner is Owner.ENEMY:
                    threats_found.append(eid)

        # Require at least 3 enemy military units before raising the alarm.
        # exp_0013 (turn 14) showed a single spearman triggered alarm reasoning
        # that led the executor to ring the town bell, garrisoning all villagers
        # and collapsing economy. A single scout / spearman is not a threat —
        # the TC's auto-arrows handle one stray unit.
        if len(threats_found) >= 3:
            self._alarm_active = True
            log.warning("alarm_triggered", threats=threats_found[:5], count=len(threats_found))
            self._inject_emergency_goals(threats_found)
            return True

        if threats_found:
            log.debug("alarm_below_threshold", threats=threats_found, count=len(threats_found))

        self._alarm_active = False
        return False

    def _inject_emergency_goals(self, threats: list[str]) -> None:
        """Inject high-priority defensive goals when threats are detected."""
        # Don't duplicate if emergency goals already active
        emergency_names = {g.name for g in self.active_goals if g.priority == 10}
        if "Defend base" in emergency_names:
            return

        threat_types = set(threats)
        emergency_goals = [
            Goal(
                name="Defend base",
                type="local",
                metric="population",
                target=0,
                priority=10,
                created_turn=0,
            ),
        ]

        # Add to front of active goals (highest priority)
        self.active_goals = emergency_goals + self.active_goals
        self.revision += 1
        log.info("emergency_goals_injected", threat_types=list(threat_types)[:5])
