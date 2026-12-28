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
    from collections.abc import Callable, Sequence

    from ..players import MapPlace, MineKind, MineSquare, PlayerGroup

SiteState: TypeAlias = Literal["free", "dangerous", "unseen", "empty"]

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
# Below this share of the most it ever covered, for this long, a mine is nearly used up.
# The near gold of 2026-12-27 covered 29 pixels, then 10, and was gone 4 minutes later.
# Villagers cover some of it too, so one small reading says nothing.
_LOW_SHARE = 0.45
_LOW_SECONDS = 60.0
# Looks at a mine that found nothing to gather, this far apart, before it counts as
# empty; and for how long it then does, as the detector can miss a mine.
_LOOKS_TO_EMPTY = 2
_SECONDS_BETWEEN_LOOKS = 20.0
_EMPTY_SECONDS = 600.0
# Within this many map widths of the base a mine is near. One further away is worked only
# once the near ones end, and its walk is longer, so enemies must be further from it.
MINE_REACH = 0.35
_FAR_DANGER_DISTANCE = 0.16
# An enemy square this close to a mine makes work there dangerous.
_DANGER_DISTANCE = 0.08
# Mines this close to a camp's own mine are worked from that camp.
_CAMP_REACH = 0.04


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
    # The most minimap pixels it covered, and since when it covers much less.
    peak_area: int = 0
    low_since: float | None = None
    # Looks in a row that found nothing to gather there, and when the last one was.
    fruitless_looks: int = 0
    last_look: float = -math.inf

    @property
    def proven(self) -> bool:
        """Whether it was seen often enough to be a mine, not a stray pixel."""
        readings_since_first = self.last_reading - self.first_reading + 1
        return (
            self.sightings >= _MIN_SIGHTINGS
            and self.last_seen - self.first_seen >= _MIN_SEEN_SECONDS
            and self.sightings / readings_since_first >= _MIN_SEEN_SHARE
        )

    @property
    def running_low(self) -> bool:
        """Whether it stayed much smaller than it was: it soon ends."""
        return self.low_since is not None and self.last_seen - self.low_since >= _LOW_SECONDS

    def is_of(self, mine: MineSquare) -> bool:
        return self.kind == mine.kind and math.dist(self.place, mine.place) <= _SAME_SITE

    def state(self, enemies: Sequence[PlayerGroup], now: float) -> SiteState:
        if now - self.last_seen >= _UNSEEN_SECONDS:
            return "unseen"
        if self.fruitless_looks >= _LOOKS_TO_EMPTY and now - self.last_look < _EMPTY_SECONDS:
            return "empty"
        if any(math.dist(self.place, enemy.place) <= _DANGER_DISTANCE for enemy in enemies):
            return "dangerous"
        return "free"


@dataclass(frozen=True, slots=True)
class KnownMine:
    """A mine that still shows, as the planner sees it."""

    kind: MineKind
    # Where a minimap click shows it.
    point: tuple[int, int]
    place: MapPlace
    # Map widths from the own base.
    distance: float
    # Whether no enemy stands beside it.
    safe: bool
    # Whether the agent paid for a mining camp there.
    has_camp: bool
    # Whether it is nearly used up.
    running_low: bool = False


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

    def known(
        self,
        base: MapPlace,
        camps: Sequence[MapPlace],
        enemies: Sequence[PlayerGroup],
        now: float,
    ) -> tuple[KnownMine, ...]:
        """Every proven mine that still shows, nearest `base` first."""
        mines = [
            KnownMine(
                site.kind,
                site.point,
                site.place,
                math.dist(site.place, base),
                safe=site.state(enemies, now) == "free" and _way_is_safe(site, base, enemies),
                has_camp=any(math.dist(site.place, camp) <= _CAMP_REACH for camp in camps),
                running_low=site.running_low,
            )
            for site in self._sites
            if site.proven and site.state(enemies, now) not in ("unseen", "empty")
        ]
        return tuple(sorted(mines, key=lambda mine: mine.distance))

    def note_find(self, place: MapPlace) -> None:
        """Something to gather was in view at the mine at `place`."""
        self._change(place, lambda site: replace(site, fruitless_looks=0))

    def note_fruitless_look(self, place: MapPlace, at: float) -> None:
        """Nothing to gather was in view at the mine at `place`."""
        self._change(place, lambda site: _looked_in_vain(site, at))

    def _change(self, place: MapPlace, change: Callable[[ResourceSite], ResourceSite]) -> None:
        self._sites = [change(site) if site.place == place else site for site in self._sites]

    def _see(self, mine: MineSquare, at: float) -> None:
        for index, site in enumerate(self._sites):
            if site.is_of(mine):
                self._sites[index] = _seen_again(site, mine, at, self._readings)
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
                peak_area=mine.area,
            )
        )


def _way_is_safe(site: ResourceSite, base: MapPlace, enemies: Sequence[PlayerGroup]) -> bool:
    """Whether a mine is near the base, or no enemy is anywhere around it."""
    if math.dist(site.place, base) <= MINE_REACH:
        return True
    return all(math.dist(site.place, enemy.place) > _FAR_DANGER_DISTANCE for enemy in enemies)


def _seen_again(site: ResourceSite, mine: MineSquare, at: float, reading: int) -> ResourceSite:
    """`site` seen in this reading; two of its squares in one reading count once."""
    if site.last_reading == reading:
        return site
    peak = max(site.peak_area, mine.area)
    is_low = mine.area < peak * _LOW_SHARE
    low_since = at if site.low_since is None else site.low_since
    return replace(
        site,
        last_seen=at,
        last_reading=reading,
        sightings=site.sightings + 1,
        peak_area=peak,
        low_since=low_since if is_low else None,
    )


def _looked_in_vain(site: ResourceSite, at: float) -> ResourceSite:
    """`site` after a look that found nothing; two looks close together are one."""
    if at - site.last_look < _SECONDS_BETWEEN_LOOKS:
        return site
    return replace(site, fruitless_looks=site.fruitless_looks + 1, last_look=at)


__all__ = ["MINE_REACH", "KnownMine", "ResourceSite", "SiteBook", "SiteState"]
