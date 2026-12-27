"""The gold and stone mines the minimap has shown, kept while units stand on them.

A mine's square goes out of sight whenever a unit or a building covers it, and a
stray grey pixel can look like stone for a moment. So a mine counts once it was seen
often enough over a while, and it is remembered until it stayed unseen for minutes.
The square says that a mine exists, not how much is left in it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..players import MapPlace, MineKind, MineSquare, PlayerGroup

SiteState: TypeAlias = Literal["free", "dangerous", "unseen"]

# Squares this close, in map widths, are the same mine: its centre moves as units
# cover parts of it.
_SAME_SITE = 0.025
# How often and over how long a mine must have been seen before it counts.
_MIN_SIGHTINGS = 3
_MIN_SEEN_SECONDS = 20.0
# The least share of the readings between its first and last sighting that showed it:
# in two recorded games every mine had 0.2 or more, and stray grey 0.1 or less.
_MIN_SEEN_SHARE = 0.15
# Unseen for this long, a mine is probably used up, or under a building.
_UNSEEN_SECONDS = 180.0
# An enemy square this close to a mine makes work there dangerous.
_DANGER_DISTANCE = 0.08


@dataclass(frozen=True, slots=True)
class ResourceSite:
    kind: MineKind
    # Where a minimap click shows it, and where it lies on the map.
    point: tuple[int, int]
    place: MapPlace
    first_seen: float
    last_seen: float
    # Which reading of the minimap showed it first, and which last.
    first_reading: int
    last_reading: int
    sightings: int = 1

    @property
    def proven(self) -> bool:
        """Whether it was seen often enough to be a mine, not a stray pixel."""
        readings_since_first = self.last_reading - self.first_reading + 1
        return (
            self.sightings >= _MIN_SIGHTINGS
            and self.last_seen - self.first_seen >= _MIN_SEEN_SECONDS
            and self.sightings / readings_since_first >= _MIN_SEEN_SHARE
        )

    def is_of(self, mine: MineSquare) -> bool:
        return self.kind == mine.kind and math.dist(self.place, mine.place) <= _SAME_SITE

    def state(self, enemies: Sequence[PlayerGroup], now: float) -> SiteState:
        if now - self.last_seen >= _UNSEEN_SECONDS:
            return "unseen"
        if any(math.dist(self.place, enemy.place) <= _DANGER_DISTANCE for enemy in enemies):
            return "dangerous"
        return "free"


@dataclass(slots=True)
class SiteBook:
    """Every mine square the minimap has shown this game."""

    _sites: list[ResourceSite] = field(default_factory=list)
    _readings: int = 0

    def observe(self, mines: Sequence[MineSquare], at: float) -> None:
        self._readings += 1
        for mine in mines:
            self._see(mine, at)

    def nearest_first(self, kind: MineKind, base: MapPlace) -> list[ResourceSite]:
        """The proven mines of `kind`, nearest `base` first."""
        return sorted(
            (site for site in self._sites if site.kind == kind and site.proven),
            key=lambda site: math.dist(site.place, base),
        )

    def _see(self, mine: MineSquare, at: float) -> None:
        for index, site in enumerate(self._sites):
            if site.is_of(mine):
                self._sites[index] = _seen_again(site, at, self._readings)
                return
        self._sites.append(
            ResourceSite(
                kind=mine.kind,
                point=mine.point,
                place=mine.place,
                first_seen=at,
                last_seen=at,
                first_reading=self._readings,
                last_reading=self._readings,
            )
        )


def _seen_again(site: ResourceSite, at: float, reading: int) -> ResourceSite:
    """`site` seen in this reading; two of its squares in one reading count once."""
    if site.last_reading == reading:
        return site
    return replace(site, last_seen=at, last_reading=reading, sightings=site.sightings + 1)


__all__ = ["ResourceSite", "SiteBook", "SiteState"]
