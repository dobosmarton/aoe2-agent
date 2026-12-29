"""Every decision of a game with all it was made from, so that it can be made again.

One line per decision: the state, the goals, the advisor's probabilities and what the
arbiter remembered. A line stands alone, so new code can be asked about minute 47 of an
old game without the minutes before it (`decision_replay`).

A field that holds its default is left out. A line without a field reads as the default,
and a field the code no longer has is ignored: old games stay readable.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Set
from dataclasses import MISSING, Field, dataclass, field, fields, is_dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias, cast

import structlog
from pydantic import TypeAdapter

from .game_profile import PlayerColor
from .players import (
    AttackOrder,
    DarkPlace,
    EnemyColor,
    MapPlace,
    MineKind,
    PlayerGroup,
)
from .policy.advice import PolicyGoal
from .policy.allocation import Allocation
from .policy.arbiter import Arbiter
from .policy.army import ArmyReading
from .policy.catalog import Cost, Resource
from .policy.civilization import Civilization
from .policy.frontline import GuardPost
from .policy.posture import Posture
from .policy.sites import KnownMine
from .policy.state import PolicyState
from .policy.upkeep import RepairJob

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path
    from typing import TextIO

    from .policy.decide import Decided

log = structlog.stdlib.get_logger()

Json: TypeAlias = "str | int | float | bool | None | list[Json] | dict[str, Json]"

# JSON has no infinity; pydantic reads these words as one.
_INFINITY = "Infinity"


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """One decision, and everything it was made from."""

    # Monotonic seconds: the times inside the state are on the same clock.
    now: float
    state: PolicyState
    action: str
    need: str
    goals: tuple[PolicyGoal, ...] = ()
    probabilities: Mapping[str, float] = field(default_factory=dict)
    # What the arbiter remembered before it chose.
    arbiter: Arbiter = field(default_factory=Arbiter)


# The names that annotations of the recorded types use, and that their modules import for
# the type checker only.
_TYPES: Mapping[str, object] = MappingProxyType(
    {
        each.__name__: each
        for each in (
            Allocation,
            Arbiter,
            ArmyReading,
            AttackOrder,
            Civilization,
            DarkPlace,
            GuardPost,
            KnownMine,
            Mapping,
            PlayerGroup,
            PolicyGoal,
            PolicyState,
            RepairJob,
        )
    }
    | {
        "Cost": Cost,
        "EnemyColor": EnemyColor,
        "MapPlace": MapPlace,
        "MineKind": MineKind,
        "PlayerColor": PlayerColor,
        "Posture": Posture,
        "Resource": Resource,
    }
)


def as_json(value: object) -> Json:
    """`value` as JSON can hold it; of a dataclass, the fields that aren't the default."""
    match value:
        case None | bool() | int() | str():
            return value
        case float():
            return _number(value)
        case Mapping():
            items = cast("Mapping[object, object]", value).items()
            return {str(key): as_json(each) for key, each in items}
        case Set():
            return sorted((as_json(each) for each in cast("Set[object]", value)), key=str)
        case tuple() | list():
            return [as_json(each) for each in cast("Sequence[object]", value)]
        case _ if is_dataclass(value):
            return {
                each.name: as_json(held)
                for each in fields(value)
                if (held := cast("object", getattr(value, each.name))) != _default(each)
            }
        case _:
            raise TypeError(f"a decision can't be recorded with a {type(value).__name__}")


def _number(value: float) -> Json:
    if math.isinf(value):
        return _INFINITY if value > 0 else f"-{_INFINITY}"
    return value


def _default(each: Field[object]) -> object:
    if each.default is not MISSING:
        return each.default
    return MISSING if each.default_factory is MISSING else each.default_factory()


@dataclass(slots=True)
class DecisionLog:
    """Writes each decision of one game to a file. It is never worth failing a game for:
    after the first line that can't be written it stops, and says so once."""

    path: Path
    _file: TextIO | None = None
    _broken: bool = False

    def snapshot(self, arbiter: Arbiter) -> Json:
        """What the arbiter remembers now: taken before it chooses, as choosing changes it."""
        return as_json(arbiter)

    def write(
        self,
        *,
        now: float,
        state: PolicyState,
        goals: Sequence[PolicyGoal],
        probabilities: Mapping[str, float],
        remembered: Json,
        decided: Decided,
    ) -> None:
        if self._broken:
            return
        try:
            line = {
                "now": now,
                "action": decided.candidate.id,
                "need": decided.need,
                "goals": as_json(tuple(goals)),
                "probabilities": as_json(probabilities),
                "arbiter": remembered,
                "state": as_json(state),
            }
            self._open().write(json.dumps(line, separators=(",", ":")) + "\n")
        except (OSError, TypeError, ValueError) as error:
            self._broken = True
            log.warning("decision_log_stopped", error=repr(error))

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _open(self) -> TextIO:
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8", buffering=1)
        return self._file


def log_of_run(run_file: Path) -> DecisionLog:
    """The decision log beside the run log `logs/runs/<game>.jsonl`."""
    return DecisionLog(decisions_file(run_file))


def decisions_file(run_file: Path) -> Path:
    """Where the decisions of the game in `run_file` are kept."""
    return run_file.parent.parent / "states" / run_file.name


def read_decisions(path: Path) -> Iterator[DecisionRecord]:
    """The decisions of one game. A last line cut off by a stopped agent is left out."""
    reader: TypeAdapter[DecisionRecord] = TypeAdapter(DecisionRecord)
    reader.rebuild(force=True, _types_namespace=dict(_TYPES))
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.endswith("\n"):
                yield reader.validate_json(line)


__all__ = [
    "DecisionLog",
    "DecisionRecord",
    "Json",
    "as_json",
    "decisions_file",
    "log_of_run",
    "read_decisions",
]
