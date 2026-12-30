"""Order a building in many drawn villages, and count how often the first order brings it.

Usage: python -m gameplay_agent.screen_sim.run [--villages 30] [--building castle] [--speed slowed]
       python -m gameplay_agent.screen_sim.run --seed 7 [--show tmp/village]

With `--seed` it plays one village and prints what the agent logs. With `--show` it also
writes a page that shows each input, to open in a browser. It ends with 1 when too few
orders bring the building.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeAlias

import structlog
from detection.inference.detector import get_detector

from ..config import config
from ..entity_snapshot import MAX_SPATIAL_AGE_SECONDS
from .album import Album
from .blueprint import BLUEPRINTS
from .play import Attempt, Trial, order_building

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from detection.inference.detector import EntityDetector


_VILLAGES = 30
# More would keep the detector longer than the recorded delays, and views would be too old.
_PROCESSES = 4
_PASS_SHARE = 0.9
Speed: TypeAlias = Literal["full", "slowed"]
# Seconds that one detection takes, from the fastest in steps of a tenth of all, in two
# games of 2026-12-29: one at full speed, and one where macOS slowed the agent and a view
# was 0.9 s old in the middle when it arrived. Clicks that go where something stood a
# moment ago only fail in the second.
_DELAYS: Mapping[Speed, tuple[float, ...]] = MappingProxyType(
    {
        "full": (0.047, 0.049, 0.05, 0.051, 0.052, 0.053, 0.054, 0.056, 0.06, 0.073, 0.125),
        "slowed": (0.05, 0.13, 0.18, 0.24, 0.32, 0.43, 0.51, 0.62, 0.78, 1.04, 2.0),
    }
)


class _Arguments(argparse.Namespace):
    villages: int
    seed: int | None
    show: Path | None
    speed: Speed
    building: str


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--villages", type=int, default=_VILLAGES)
    parser.add_argument("--seed", type=int, help="play this one village and show the log")
    parser.add_argument("--show", type=Path, help="write a page with the pictures of --seed here")
    parser.add_argument("--speed", choices=tuple(_DELAYS), default="full")
    parser.add_argument("--building", choices=tuple(BLUEPRINTS), default="house")
    arguments = parser.parse_args(namespace=_Arguments())
    trial = Trial(BLUEPRINTS[arguments.building], _DELAYS[arguments.speed])
    if arguments.seed is not None:
        _show_one(arguments.seed, trial, arguments.show)
        return
    attempts = play_villages(range(1, arguments.villages + 1), trial)
    print("\n".join(summary(attempts)))
    sys.exit(0 if share_placed(attempts) >= _PASS_SHARE else 1)


def play_villages(seeds: Sequence[int], trial: Trial) -> list[Attempt]:
    with ProcessPoolExecutor(_PROCESSES, initializer=_silence_logs) as pool:
        return list(pool.map(partial(_play_village, trial=trial), seeds))


def _play_village(seed: int, trial: Trial, album: Album | None = None) -> Attempt:
    return asyncio.run(order_building(trial, seed, _detector(), album))


def _show_one(seed: int, trial: Trial, folder: Path | None) -> None:
    album = None if folder is None else Album()
    line = _line(_play_village(seed, trial, album))
    print(line)
    if album is not None and folder is not None:
        print(f"open {album.write(folder, line)}")


def share_placed(attempts: Sequence[Attempt]) -> float:
    return sum(attempt.placed for attempt in attempts) / len(attempts)


def summary(attempts: Sequence[Attempt]) -> list[str]:
    ages = [age for attempt in attempts for age in attempt.view_ages]
    too_old = sum(age > MAX_SPATIAL_AGE_SECONDS for age in ages) / len(ages)
    failures = Counter(attempt.failure for attempt in attempts if not attempt.placed)
    return [
        *(_line(attempt) for attempt in attempts),
        "",
        f"{share_placed(attempts):.0%} of {len(attempts)} orders brought the building",
        f"  builder found with the key: {_score(each for each in attempts if each.idle_villager)}",
        f"  builder found with a click: {_score(each for each in attempts if not each.idle_villager)}",
        *(f"  {count} x {failure}" for failure, count in failures.most_common()),
        f"villagers trained by mistake: {sum(each.villagers_queued for each in attempts)}",
        f"seconds for an order: {statistics.median(each.seconds for each in attempts):.1f}",
        f"views too old for a click: {too_old:.0%} of {len(ages)}",
    ]


def _score(attempts: Iterable[Attempt]) -> str:
    placed = [attempt.placed for attempt in attempts]
    return f"{sum(placed)} of {len(placed)}"


def _line(attempt: Attempt) -> str:
    result = "built" if attempt.placed else f"not built: {attempt.failure}"
    ages = " ".join(f"{age:.1f}" for age in attempt.view_ages)
    return f"village {attempt.seed:>3}  {attempt.seconds:>4.1f} s  views {ages:<24}  {result}"


@cache
def _detector() -> EntityDetector:
    """The model the agent uses in a game, once for each process."""
    detector = get_detector(
        use_mock=False,
        imgsz=config.detection_imgsz,
        use_sahi=False,
        model_name=config.detection_model,
    )
    if detector.use_mock:
        raise FileNotFoundError(f"no weights of {config.detection_model} to look at the pictures")
    return detector


def _silence_logs() -> None:
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))


if __name__ == "__main__":
    main()
