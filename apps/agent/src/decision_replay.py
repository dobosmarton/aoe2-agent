"""Asks today's code about the decisions of a recorded game.

Usage: python -m gameplay_agent.decision_replay logs/states/<game>.jsonl [--from 40 --to 50]
       python -m gameplay_agent.decision_replay logs/states/<game>.jsonl --at 47

The first form lists where the code decides otherwise than in the game; the second
explains the decision at one minute. The code that played the game shows no difference.

A replay can't show what a different decision leads to: the next state is the one the game
had. The town simulator plays that on (`gameplay_agent.town_sim`).
"""

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from .decision_log import DecisionRecord, read_decisions
from .policy.decide import Decided, decide
from .strategist_brief import strategist_brief

# How many of the kinds of difference the summary names.
_SHOWN_KINDS = 12


@dataclass(frozen=True, slots=True)
class Replayed:
    """One recorded decision beside what the code decides on the same facts now."""

    minute: float
    record: DecisionRecord
    decided: Decided

    @property
    def changed(self) -> bool:
        return self.decided.candidate.id != self.record.action

    @property
    def before(self) -> str:
        return f"{self.record.action} ({self.record.need})"

    @property
    def after(self) -> str:
        return f"{self.decided.candidate.id} ({self.decided.need})"


def replay(records: Iterable[DecisionRecord]) -> Iterator[Replayed]:
    """Each decision made again, with its minute since the first one."""
    started: float | None = None
    for record in records:
        started = record.now if started is None else started
        # Choosing changes what the arbiter remembers, and the record is asked again.
        decided = decide(
            record.state,
            record.goals,
            deepcopy(record.arbiter),
            record.now,
            record.probabilities,
        )
        yield Replayed((record.now - started) / 60, record, decided)


def differences(replayed: Sequence[Replayed]) -> list[str]:
    """How many decisions changed, the kinds of change, and each one with its minute."""
    changed = [each for each in replayed if each.changed]
    kinds = Counter((each.record.action, each.decided.candidate.id) for each in changed)
    return [
        f"{len(replayed)} decisions, {len(changed)} changed",
        *(
            f"  {count:>4}  {before} -> {after}"
            for (before, after), count in kinds.most_common(_SHOWN_KINDS)
        ),
        *(f"{each.minute:7.1f}  {each.before} -> {each.after}" for each in changed),
    ]


def explanation(each: Replayed) -> list[str]:
    """What one decision was made from: the situation, the options and what is saved for."""
    record, decided = each.record, each.decided
    lines = [
        f"Minute {each.minute:.1f}: the game had {each.before}, the code now has {each.after}",
        "",
        strategist_brief(record.state, ()),
        "",
        "## Goals",
        *(f"- P{goal.priority} {goal.name} ({goal.metric} {goal.target})" for goal in record.goals),
        "",
        "## Options",
    ]
    if decided.plan is None or decided.choice is None:
        return [*lines, "A reading was due, so no need was weighed."]
    ranked = record.arbiter.ranked(
        decided.plan, decided.choice.saving, record.state, record.now, record.probabilities
    )
    saving = decided.choice.saving
    return [
        *lines,
        *(
            f"- {option.rank.name:<8}{score:5.2f}  {option.action}  for {' < '.join(option.path)}"
            for option, score in ranked
        ),
        "",
        "Saved for: " + ("nothing" if saving is None else f"{saving.action} ({saving.need})"),
        *(f"Stuck: {reason}" for reason in decided.plan.stuck),
    ]


def nearest(replayed: Sequence[Replayed], minute: float) -> Replayed:
    """The decision closest to `minute`."""
    return min(replayed, key=lambda each: abs(each.minute - minute))


class _Arguments(argparse.Namespace):
    log: Path
    since: float
    until: float
    at: float | None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--from", dest="since", type=float, default=0.0, help="first minute")
    parser.add_argument("--to", dest="until", type=float, default=float("inf"), help="last minute")
    parser.add_argument("--at", type=float, default=None, help="explain the decision at a minute")
    args = parser.parse_args(namespace=_Arguments())
    replayed = list(replay(read_decisions(args.log)))
    if not replayed:
        parser.error(f"{args.log} holds no decision")
    if args.at is not None:
        print("\n".join(explanation(nearest(replayed, args.at))))
        return
    asked = [each for each in replayed if args.since <= each.minute <= args.until]
    print("\n".join(differences(asked)))


if __name__ == "__main__":
    main()
