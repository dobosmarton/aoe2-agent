"""Play the agent's decisions in simulated towns, many times each, and check the result.

Usage: python -m gameplay_agent.town_sim.run [scenario ...] [--runs 20]
       python -m gameplay_agent.town_sim.run lost_building --seed 7 [--record states.jsonl]

Without a name it plays every scenario in `scenarios/towns`. With `--seed` it plays one run
and shows what happened minute by minute. It ends with 1 when a scenario fails.
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, TypeAlias

import structlog

from ..decision_log import DecisionLog
from .deciders import ByLadder, ByNeed
from .measures import Judged, judge
from .play import play
from .scenario import load_scenario
from .timeline import timeline

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .deciders import Decider
    from .scenario import Scenario

SCENARIOS = Path(__file__).parent.parent / "scenarios" / "towns"
_RUNS = 20

DeciderName: TypeAlias = Literal["needs", "ladder"]


class Job(NamedTuple):
    """One run to play, small enough to hand to another process."""

    scenario: Scenario
    seed: int
    decider: DeciderName


class Outcome(NamedTuple):
    scenario: str
    seed: int
    judged: tuple[Judged, ...]

    @property
    def passed(self) -> bool:
        return all(each.holds for each in self.judged)


@dataclass(frozen=True, slots=True)
class Verdict:
    """What all the runs of one scenario came to."""

    scenario: Scenario
    outcomes: tuple[Outcome, ...]

    @property
    def share(self) -> float:
        return sum(outcome.passed for outcome in self.outcomes) / len(self.outcomes)

    @property
    def passed(self) -> bool:
        return self.share >= self.scenario.pass_share

    def lines(self) -> list[str]:
        """The scenario on one line, and one for each check with its worst and usual value."""
        word = "pass" if self.passed else "FAIL"
        lines = [f"{word}  {self.scenario.name:<28}{self.share:>5.0%} of {len(self.outcomes)} runs"]
        for index, check in enumerate(self.scenario.checks):
            judged = [outcome.judged[index] for outcome in self.outcomes]
            failed = [outcome.seed for outcome in self.outcomes if not outcome.judged[index].holds]
            usual = statistics.median(each.value for each in judged)
            seeds = f"  not in seeds {_listed(failed)}" if failed else ""
            lines.append(f"        {check.text:<44}median {usual:>7.1f}{seeds}")
        return lines


def run_job(job: Job) -> Outcome:
    played = play(job.scenario, job.seed, _decider(job.decider))
    return Outcome(job.scenario.name, job.seed, judge(played))


def run_all(
    scenarios: Sequence[Scenario], runs: int, decider: DeciderName = "needs"
) -> list[Verdict]:
    """Play every scenario `runs` times, on all processors."""
    jobs = [Job(scenario, seed, decider) for scenario in scenarios for seed in range(1, runs + 1)]
    with ProcessPoolExecutor(initializer=silence_logs) as pool:
        outcomes = list(pool.map(run_job, jobs, chunksize=4))
    return [
        Verdict(scenario, tuple(each for each in outcomes if each.scenario == scenario.name))
        for scenario in scenarios
    ]


def silence_logs() -> None:
    """The executor's bookkeeping logs every order: thousands of lines a run."""
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))


def _decider(name: DeciderName) -> Decider:
    return ByNeed() if name == "needs" else ByLadder()


def _listed(seeds: Iterable[int], most: int = 6) -> str:
    shown = [str(seed) for seed in seeds]
    return ", ".join(shown[:most]) + (", ..." if len(shown) > most else "")


class _Arguments(argparse.Namespace):
    names: list[str]
    runs: int
    seed: int | None
    decider: DeciderName
    record: Path | None


def main() -> None:
    known = sorted(path.stem for path in SCENARIOS.glob("*.yaml"))
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", help=f"any of: {', '.join(known)}")
    parser.add_argument("--runs", type=int, default=_RUNS)
    parser.add_argument("--seed", type=int, help="play this one run and show what happened")
    parser.add_argument("--decider", choices=("needs", "ladder"), default="needs")
    parser.add_argument("--record", type=Path, help="write each decision of the one run here")
    arguments = parser.parse_args(namespace=_Arguments())
    if unknown := sorted(set(arguments.names).difference(known)):
        parser.error(f"no scenario {', '.join(unknown)}; there are: {', '.join(known)}")
    silence_logs()
    scenarios = [load_scenario(SCENARIOS / f"{name}.yaml") for name in arguments.names or known]
    if arguments.seed is not None:
        for scenario in scenarios:
            _show_one(Job(scenario, arguments.seed, arguments.decider), arguments.record)
        return
    verdicts = run_all(scenarios, arguments.runs, arguments.decider)
    print("\n".join(line for verdict in verdicts for line in verdict.lines()))
    failed = [verdict.scenario.name for verdict in verdicts if not verdict.passed]
    print(f"\n{len(verdicts) - len(failed)} of {len(verdicts)} scenarios pass")
    sys.exit(1 if failed else 0)


def _show_one(job: Job, record: Path | None) -> None:
    log = None if record is None else DecisionLog(record)
    played = play(job.scenario, job.seed, _decider(job.decider), log)
    if log is not None:
        log.close()
    print("\n".join(timeline(played)))
    for each in judge(played):
        print(f"{'pass' if each.holds else 'FAIL'}  {each.check.text:<44}{each.value:.1f}")


if __name__ == "__main__":
    main()
