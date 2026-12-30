"""How much memory the Mac has left for a game.

On 2026-12-28 the Mac ran out of memory in the middle of a game: 7 GB of the game were
swapped out, the Mac stopped to answer, and the user had to switch it off.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
from dataclasses import dataclass
from typing import cast

_FREE_SHARE = "kern.memorystatus_level"
_SWAP = "vm.swapusage"
_SYSCTL_TIMEOUT_SECONDS = 2.0
# Below this share of free memory, or above this much swap, a game that grows to 8 GB
# has no room.
_LEAST_FREE_PERCENT = 30
_MOST_SWAP_MB = 4096.0
_BYTES_PER_MB = 1024 * 1024
# `struct rusage_info_v0` of libproc: 16 bytes of identity, then 10 counters. The eighth
# is the memory of the process that Activity Monitor shows.
_USAGE_VERSION = 0
_USAGE_WORDS = 12
_FOOTPRINT_WORD = 9
_SWAP_USED = re.compile(r"used = ([\d.]+)M")


@dataclass(frozen=True, slots=True)
class MemoryReading:
    """The free share of the memory, and how much of it was moved to the disk."""

    free_percent: int
    swap_used_mb: float

    @property
    def is_low(self) -> bool:
        return self.free_percent < _LEAST_FREE_PERCENT or self.swap_used_mb > _MOST_SWAP_MB


def parse_reading(output: str) -> MemoryReading | None:
    """The reading in what `sysctl -n` prints: the free share, then the swap."""
    first, _, rest = output.strip().partition("\n")
    swap = _SWAP_USED.search(rest)
    if not first.isdigit() or swap is None:
        return None
    return MemoryReading(int(first), float(swap.group(1)))


def read_memory() -> MemoryReading | None:
    """The memory the Mac has left now, or None when it can't be read."""
    try:
        done = subprocess.run(
            ["/usr/sbin/sysctl", "-n", _FREE_SHARE, _SWAP],
            capture_output=True,
            text=True,
            timeout=_SYSCTL_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_reading(done.stdout)


def agent_memory_mb() -> int | None:
    """The memory this process holds on a Mac, or None when it can't be read.

    It counts what macOS compressed or swapped out, which the resident size leaves out:
    on 2026-12-29 the agent held 7.3 GB while its resident size never passed 1.1 GB.
    """
    usage = (ctypes.c_uint64 * _USAGE_WORDS)()
    try:
        # ctypes can't know what a C function gives back; this one gives an int.
        failed = cast("int", ctypes.CDLL(None).proc_pid_rusage(os.getpid(), _USAGE_VERSION, usage))
    except (AttributeError, OSError, TypeError):
        return None
    return None if failed else usage[_FOOTPRINT_WORD] // _BYTES_PER_MB


__all__ = ["MemoryReading", "agent_memory_mb", "parse_reading", "read_memory"]
