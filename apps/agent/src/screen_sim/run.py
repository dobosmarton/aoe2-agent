"""Order a house in many drawn villages, and count how often the first order brings one.

Usage: python -m gameplay_agent.screen_sim.run [--villages 30]
       python -m gameplay_agent.screen_sim.run --seed 7 [--show tmp/village]

With `--seed` it plays one village and prints what the agent logs. With `--show` it also
writes a page that shows each input, to open in a browser. It ends with 1 when too few
orders bring a house.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import structlog
from detection.inference.detector import get_detector

from ..config import config
from ..entity_snapshot import MAX_SPATIAL_AGE_SECONDS
from .album import Album
from .play import Attempt, order_house

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from detection.inference.detector import EntityDetector

_VILLAGES = 30
# More would keep the detector longer than the recorded delays, and views would be too old.
_PROCESSES = 4
_PASS_SHARE = 0.9
# Seconds that one detection takes, from the fastest in steps of a tenth of all. With these,
# a view is as old when it arrives as in the game of 2026-12-29: 0.9 s in the middle, and
# 21% of 518 views too old for a click.
_DELAYS = (0.05, 0.13, 0.18, 0.24, 0.32, 0.43, 0.51, 0.62, 0.78, 1.04, 2.0)


class _Arguments(argparse.Namespace):
    villages: int
    seed: int | None
    show: Path | None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--villages", type=int, default=_VILLAGES)
    parser.add_argument("--seed", type=int, help="play this one village and show the log")
    parser.add_argument("--show", type=Path, help="write a page with the pictures of --seed here")
    arguments = parser.parse_args(namespace=_Arguments())
    if arguments.seed is not None:
        _show_one(arguments.seed, arguments.show)
        return
    attempts = play_villages(range(1, arguments.villages + 1))
    print("\n".join(summary(attempts)))
    sys.exit(0 if share_placed(attempts) >= _PASS_SHARE else 1)


def play_villages(seeds: Sequence[int]) -> list[Attempt]:
    with ProcessPoolExecutor(_PROCESSES, initializer=_silence_logs) as pool:
        return list(pool.map(play_village, seeds))


def play_village(seed: int) -> Attempt:
    return asyncio.run(order_house(seed, _detector(), _DELAYS))


def _show_one(seed: int, folder: Path | None) -> None:
    album = None if folder is None else Album()
    line = _line(asyncio.run(order_house(seed, _detector(), _DELAYS, album)))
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
        f"{share_placed(attempts):.0%} of {len(attempts)} orders brought a house",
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
    result = "house" if attempt.placed else f"no house: {attempt.failure}"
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
