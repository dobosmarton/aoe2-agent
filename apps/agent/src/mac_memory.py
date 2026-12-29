"""How much memory the Mac has left for a game.

On 2026-12-28 the Mac ran out of memory in the middle of a game: 7 GB of the game were
swapped out, the Mac stopped to answer, and the user had to switch it off.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

_FREE_SHARE = "kern.memorystatus_level"
_SWAP = "vm.swapusage"
_SYSCTL_TIMEOUT_SECONDS = 2.0
# Below this share of free memory, or above this much swap, a game that grows to 8 GB
# has no room.
_LEAST_FREE_PERCENT = 30
_MOST_SWAP_MB = 4096.0
_BYTES_PER_MB = 1024 * 1024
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


def agent_peak_mb() -> int:
    """The most memory this process has held so far on a Mac, which counts it in bytes."""
    import resource  # Windows has no such module.

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // _BYTES_PER_MB


__all__ = ["MemoryReading", "agent_peak_mb", "parse_reading", "read_memory"]
