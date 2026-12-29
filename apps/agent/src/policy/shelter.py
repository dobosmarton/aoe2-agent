"""When the villagers hide inside buildings: the very last way to save them.

The bell stops the whole economy. Villagers that find no place inside stand idle beside
the building, in the middle of the attack, and need new orders one after another later.
So it is only for a few villagers, all of whom fit inside, when nobody is left to defend
them and nothing that defends can be bought.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# They come out after this long even while enemies are near: a base in which nobody works
# is lost as well.
LONGEST_SHELTER_SECONDS = 90.0
# The bell doesn't ring again before this long.
SECONDS_BETWEEN_BELLS = 600.0
# The call back to work is given this often: once more costs nothing, and villagers
# that stay inside cost the game.
_CALLS_BACK = 2


@dataclass(slots=True)
class Shelter:
    """When the bell last rang, and whether villagers can still be inside."""

    rang_at: float = -math.inf
    _calls_left: int = 0

    @property
    def villagers_inside(self) -> bool:
        return self._calls_left > 0

    def note_bell(self, at: float) -> None:
        self.rang_at = at
        self._calls_left = _CALLS_BACK

    def note_call_back(self) -> None:
        self._calls_left = max(self._calls_left - 1, 0)


__all__ = ["LONGEST_SHELTER_SECONDS", "SECONDS_BETWEEN_BELLS", "Shelter"]
