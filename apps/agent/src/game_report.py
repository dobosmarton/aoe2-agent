"""What went wrong in one game, as numbers read from its run log.

Usage: python -m gameplay_agent.game_report logs/runs/<game>.jsonl [more logs]

Give it two games, or a game before and after a change, to compare them. The measures
are the weaknesses found in the game lost on 2026-12-27, and the pace of the agent. The
time of the Town Center comes from the decisions in logs/states/, where they were kept.
"""

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, TypeAlias, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .decision_log import DecisionRecord, decisions_file, read_decisions
from .pace import OPENING_MINUTES, OrderRun, Pace, pace_of, unused_town_center
from .policy.beliefs import BeliefState
from .policy.catalog import BY_ID, POPULATION_LIMIT
from .policy.posture import Posture

# A longer gap between two HUD readings counts as this much: the state in it is unknown.
_MAX_GAP_MINUTES = 0.2
# Gold income is judged over stretches of this many minutes; less than this much
# gathered in one is weak. At its best the lost game gathered 2,700.
_STRETCH_MINUTES = 5
_WEAK_GOLD = 400
# A larger rise between two readings is a misread, not a load of gold.
_MAX_GOLD_RISE = 200
_BOUGHT = frozenset({"purchased", "confirmed"})
# How many of a ranking's entries the report prints.
_SHOWN_ENTRIES = 3
# How wide the column with the names of the measures is.
_NAME_WIDTH = 34


class _Logged(BaseModel):
    """A line of the run log; fields the report doesn't read are ignored."""

    model_config = ConfigDict(frozen=True, extra="ignore")


class _Stamp(_Logged):
    timestamp: datetime


class HudReading(_Logged):
    event: Literal["ocr_readings"] = "ocr_readings"
    age: str | None = None
    # The population and its cap, such as "105/110".
    population: str | None = None
    villagers: int | None = None
    idle_count: int | None = None
    gold: int | None = None


class ActionOutcome(_Logged):
    event: Literal["action_outcome"] = "action_outcome"
    action: str
    status: str


class ActDecided(_Logged):
    event: Literal["act_decided"] = "act_decided"
    action: str
    state_age_ms: float


class OrderEnded(_Logged):
    event: Literal["act_execution_outcome"] = "act_execution_outcome"


class AttackOrdered(_Logged):
    event: Literal["army_attack_ordered"] = "army_attack_ordered"
    action: str


class PostureChanged(_Logged):
    event: Literal["posture_changed"] = "posture_changed"
    posture: Posture


class BeliefChanged(_Logged):
    event: Literal["belief_changed"] = "belief_changed"
    name: str
    state: BeliefState


LogEvent: TypeAlias = (
    HudReading
    | ActionOutcome
    | ActDecided
    | OrderEnded
    | AttackOrdered
    | PostureChanged
    | BeliefChanged
)
_LOG_EVENT: TypeAdapter[LogEvent] = TypeAdapter(Annotated[LogEvent, Field(discriminator="event")])
# How the log writes each event the report reads. The rest of a log, most of it one
# line per detected entity, is skipped before it is parsed.
_MARKERS = tuple(
    f'"event": "{name}"'
    for name in (
        "ocr_readings",
        "action_outcome",
        "act_decided",
        "act_execution_outcome",
        "army_attack_ordered",
        "posture_changed",
        "belief_changed",
    )
)


class Timed(NamedTuple):
    """An event and the minutes since its log began."""

    minute: float
    event: LogEvent


@dataclass(frozen=True, slots=True)
class Loss:
    """A building found lost, and how many minutes later it stood again, if ever."""

    building: str
    at: float
    back_after: float | None = None


@dataclass(frozen=True, slots=True)
class GameReport:
    minutes: float
    # The minute each age was first read.
    ages: Mapping[str, float]
    peak_population: int
    peak_villagers: int
    peak_army: int
    idle_villager_minutes: float
    housed_minutes: float
    # The minute each stretch of weak gold income began.
    weak_gold: Sequence[int]
    decisions: Counter[str]
    # The most failures in a row of each action, without a success between them.
    failure_runs: Counter[str]
    research: frozenset[str]
    attacks: Counter[str]
    # The minute each attack on the base was noticed.
    alarms: Sequence[float]
    losses: Sequence[Loss]
    pace: Pace | None
    # The share of the opening in which the Town Center could train a villager and did not.
    town_center_unused: float | None

    @property
    def blacksmith_upgrades(self) -> int:
        return sum(
            "blacksmith" in BY_ID[action].requires for action in self.research if action in BY_ID
        )


class _HudMoment(NamedTuple):
    minute: float
    # The minutes since the reading before, as far as its state is known to have held.
    gap: float
    hud: HudReading


class _Room(NamedTuple):
    """How many of the places the houses give are taken."""

    used: int
    cap: int

    @property
    def lacks_houses(self) -> bool:
        return self.used >= self.cap and self.cap < POPULATION_LIMIT


def read_log(path: Path) -> Iterator[Timed]:
    """The events the report needs. A last line cut off by a stopped agent is left out."""
    with path.open(encoding="utf-8") as lines:
        first = next(lines, None)
        if first is None:
            return
        started = _Stamp.model_validate_json(first).timestamp
        for line in lines:
            if line.endswith("\n") and any(marker in line for marker in _MARKERS):
                at = _Stamp.model_validate_json(line).timestamp
                minute = (at - started).total_seconds() / 60
                yield Timed(minute, _LOG_EVENT.validate_json(line))


def report_on(events: Iterable[Timed], decisions: Sequence[DecisionRecord] = ()) -> GameReport:
    timed = list(events)
    moments = _hud_moments(timed)
    minutes = moments[-1].minute if moments else 0.0
    outcomes = [event for _, event in timed if isinstance(event, ActionOutcome)]
    return GameReport(
        minutes=minutes,
        ages=_first_read(moments),
        peak_population=max((room.used for _, room in _rooms(moments)), default=0),
        peak_villagers=max((hud.villagers or 0 for *_, hud in moments), default=0),
        peak_army=max(
            (
                room.used - moment.hud.villagers
                for moment, room in _rooms(moments)
                if moment.hud.villagers is not None
            ),
            default=0,
        ),
        idle_villager_minutes=sum((hud.idle_count or 0) * gap for _, gap, hud in moments),
        housed_minutes=sum(moment.gap for moment, room in _rooms(moments) if room.lacks_houses),
        weak_gold=_weak_gold(moments),
        decisions=Counter(event.action for _, event in timed if isinstance(event, ActDecided)),
        failure_runs=_failure_runs(outcomes),
        research=frozenset(
            outcome.action
            for outcome in outcomes
            if outcome.status in _BOUGHT and outcome.action.startswith("research_")
        ),
        attacks=Counter(event.action for _, event in timed if isinstance(event, AttackOrdered)),
        alarms=[
            minute
            for minute, event in timed
            if isinstance(event, PostureChanged) and event.posture == "attack"
        ],
        losses=_losses(timed),
        pace=pace_of(_order_runs(timed), minutes),
        town_center_unused=unused_town_center(decisions),
    )


def _order_runs(timed: Sequence[Timed]) -> list[OrderRun]:
    """Each order with its end; one the game ended before is left out."""
    steps = [each for each in timed if isinstance(each.event, ActDecided | OrderEnded)]
    return [
        OrderRun(began, ended, decided.state_age_ms)
        for (began, decided), (ended, after) in pairwise(steps)
        if isinstance(decided, ActDecided) and isinstance(after, OrderEnded)
    ]


def _hud_moments(timed: Sequence[Timed]) -> list[_HudMoment]:
    readings = [(minute, event) for minute, event in timed if isinstance(event, HudReading)]
    if not readings:
        return []
    first_minute, first_hud = readings[0]
    return [
        _HudMoment(first_minute, 0.0, first_hud),
        *(
            _HudMoment(minute, min(minute - earlier, _MAX_GAP_MINUTES), hud)
            for (earlier, _), (minute, hud) in pairwise(readings)
        ),
    ]


def _first_read(moments: Sequence[_HudMoment]) -> dict[str, float]:
    """When each age was first read."""
    ages: dict[str, float] = {}
    for minute, _, hud in moments:
        if hud.age is not None:
            ages.setdefault(hud.age, minute)
    return ages


def _rooms(moments: Sequence[_HudMoment]) -> list[tuple[_HudMoment, _Room]]:
    """The moments whose population could be read, each with it."""
    return [
        (moment, room)
        for moment in moments
        if (room := _parse_room(moment.hud.population)) is not None
    ]


def _parse_room(population: str | None) -> _Room | None:
    used, _, cap = (population or "").partition("/")
    return _Room(int(used), int(cap)) if used.isdigit() and cap.isdigit() else None


def _weak_gold(moments: Sequence[_HudMoment]) -> list[int]:
    """The minutes at which a stretch of weak gold income began, after the first that
    was not weak: an early game needs no gold."""
    if not moments:
        return []
    gathered = _gold_by_stretch(moments)
    finished = range(int(moments[-1].minute // _STRETCH_MINUTES))
    first_strong = next((index for index in finished if gathered[index] >= _WEAK_GOLD), None)
    if first_strong is None:
        return []
    return [
        index * _STRETCH_MINUTES
        for index in finished[first_strong:]
        if gathered[index] < _WEAK_GOLD
    ]


def _gold_by_stretch(moments: Sequence[_HudMoment]) -> Counter[int]:
    gathered: Counter[int] = Counter()
    banked = [(minute, hud.gold) for minute, _, hud in moments if hud.gold is not None]
    for (_, before), (minute, after) in pairwise(banked):
        if 0 < after - before <= _MAX_GOLD_RISE:
            gathered[int(minute // _STRETCH_MINUTES)] += after - before
    return gathered


def _failure_runs(outcomes: Sequence[ActionOutcome]) -> Counter[str]:
    running: Counter[str] = Counter()
    longest: Counter[str] = Counter()
    for action, status in ((outcome.action, outcome.status) for outcome in outcomes):
        if status == "failed":
            running[action] += 1
            longest[action] = max(longest[action], running[action])
        elif status in _BOUGHT:
            running[action] = 0
    return longest


def _losses(timed: Sequence[Timed]) -> list[Loss]:
    losses: list[Loss] = []
    for minute, event in timed:
        if not isinstance(event, BeliefChanged):
            continue
        if event.state == "lost":
            losses.append(Loss(event.name, minute))
        elif event.state == "standing":
            losses = [_restored(loss, event.name, minute) for loss in losses]
    return losses


def _restored(loss: Loss, building: str, minute: float) -> Loss:
    """`loss`, ended if `building` standing again at `minute` ends it."""
    if loss.building != building or loss.back_after is not None:
        return loss
    return replace(loss, back_after=minute - loss.at)


def rows(report: GameReport) -> list[tuple[str, str]]:
    """Each measure's name and its value as text."""
    return [
        ("Length", f"{report.minutes:.1f} min"),
        ("Ages", _listed(f"{age.split()[0]} {at:.1f}" for age, at in report.ages.items())),
        ("Population at most", str(report.peak_population)),
        ("Villagers at most", str(report.peak_villagers)),
        ("Soldiers at most", str(report.peak_army)),
        ("Idle villager-minutes", f"{report.idle_villager_minutes:.0f}"),
        ("Minutes without room", f"{report.housed_minutes:.1f}"),
        ("Minutes of weak gold income", _weak_gold_text(report.weak_gold)),
        ("Blacksmith upgrades", str(report.blacksmith_upgrades)),
        ("Researches bought", str(len(report.research))),
        ("Failures in a row", _counts_text(report.failure_runs.most_common(_SHOWN_ENTRIES))),
        ("Attack orders", _counts_text(report.attacks.most_common())),
        ("Attacks on the base from", _listed(f"{at:.1f}" for at in report.alarms)),
        ("Buildings lost", _listed(_loss_text(loss) for loss in report.losses)),
        ("Decisions", f"{report.decisions.total()}: {_shares_text(report.decisions)}"),
        *_pace_rows(report.pace),
        (
            f"Town Center unused, first {OPENING_MINUTES} min",
            _share_text(report.town_center_unused),
        ),
    ]


def _pace_rows(pace: Pace | None) -> list[tuple[str, str]]:
    if pace is None:
        return [("Time per order", "unknown")]
    return [
        ("Time per order", f"{pace.mean_seconds:.1f} s, 1 in 10 over {pace.slow_seconds:.1f} s"),
        ("Orders per minute", f"{pace.per_minute:.1f}, busy {pace.busy:.0%} of the time"),
        ("Age of the picture at an order", f"{pace.picture_age_ms / 1000:.1f} s"),
    ]


def _share_text(share: float | None) -> str:
    return "unknown" if share is None else f"{share:.0%}"


def _weak_gold_text(began: Sequence[int]) -> str:
    return f"{len(began) * _STRETCH_MINUTES} (from {began[0]})" if began else "0"


def _loss_text(loss: Loss) -> str:
    ending = "never back" if loss.back_after is None else f"back after {loss.back_after:.1f} min"
    return f"{loss.building} at {loss.at:.1f}, {ending}"


def _counts_text(counts: Iterable[tuple[str, int]]) -> str:
    return _listed(f"{name} {count}" for name, count in counts)


def _shares_text(counts: Counter[str]) -> str:
    total = counts.total()
    return _listed(
        f"{name} {count / total:.0%}" for name, count in counts.most_common(_SHOWN_ENTRIES)
    )


def _listed(texts: Iterable[str]) -> str:
    return ", ".join(texts) or "none"


def _decisions_of(run_file: Path) -> list[DecisionRecord]:
    """The decisions of the game in `run_file`; none for a game before they were kept."""
    kept = decisions_file(run_file)
    return list(read_decisions(kept)) if kept.exists() else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    # argparse types every parsed argument as Any.
    for path in cast("list[Path]", parser.parse_args().logs):
        print(f"\n{path.stem}")
        for name, value in rows(report_on(read_log(path), _decisions_of(path))):
            print(f"  {name:<{_NAME_WIDTH}}{value}")


if __name__ == "__main__":
    main()
