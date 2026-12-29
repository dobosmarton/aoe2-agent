"""Keeps what the minimap shows around the base: the mines, the enemies near it and the
sides they come from."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

from .players import MINE_KINDS
from .policy.frontline import Frontline
from .policy.posture import PostureTracker
from .policy.scouting import ScoutBook
from .policy.sites import SiteBook

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .players import DarkPlace, MapPlace, PlayerGroup, Surroundings
    from .policy.frontline import GuardPost
    from .policy.sites import KnownMine

log = structlog.stdlib.get_logger()

# How often the known mines are written to the log.
_SITES_LOG_SECONDS = 60.0


@dataclass(slots=True)
class BaseWatch:
    """The mines the minimap has shown, and how safe the base is."""

    sites: SiteBook = field(default_factory=SiteBook)
    posture: PostureTracker = field(default_factory=PostureTracker)
    scouts: ScoutBook = field(default_factory=ScoutBook)
    frontline: Frontline = field(default_factory=Frontline)
    last_reading_at: float = -math.inf
    # Where the last reading put the own base, and every enemy square it showed.
    base: PlayerGroup | None = None
    enemies: tuple[PlayerGroup, ...] = ()
    # The parts of the map it showed nobody has seen.
    dark: tuple[DarkPlace, ...] = ()
    _sites_logged_at: float = -math.inf

    def observe(self, base: PlayerGroup, surroundings: Surroundings, at: float) -> None:
        """Take in one minimap reading; one older than the last is dropped."""
        if at <= self.last_reading_at:
            return
        self.last_reading_at = at
        self.base = base
        self.enemies = surroundings.enemies
        self.dark = surroundings.dark
        self.sites.observe(surroundings.mines, at)
        change = self.posture.observe(base.place, surroundings.enemies, at)
        self.frontline.note_raiders(base, self.posture.raiders)
        if change is not None:
            log.info("posture_changed", posture=change.posture, near=dict(change.near))
        if at - self._sites_logged_at >= _SITES_LOG_SECONDS:
            self._sites_logged_at = at
            self._log_sites(base.place, surroundings, at)

    def mines(self, camps: Sequence[MapPlace]) -> tuple[KnownMine, ...]:
        """The mines the last reading knew, nearest the base first; `camps` are the
        places of the mining camps."""
        if self.base is None:
            return ()
        return self.sites.known(self.base.place, camps, self.enemies, self.last_reading_at)

    def dark_places(self) -> tuple[DarkPlace, ...]:
        """The unseen parts of the map a scout can look at now, nearest the base first."""
        if self.base is None:
            return ()
        return self.scouts.worth_a_look(
            self.dark, self.base.place, self.enemies, self.last_reading_at
        )

    def search_places(self) -> tuple[DarkPlace, ...]:
        """The unseen parts of the map to look for an enemy at now, the best first."""
        if self.base is None:
            return ()
        return self.scouts.worth_a_search(self.dark, self.base.place, self.last_reading_at)

    def guard_post(self) -> GuardPost | None:
        """Where the next building that shoots belongs, if a side of the base needs one."""
        return None if self.base is None else self.frontline.open_post(self.base)

    def place_for_defence(self) -> GuardPost | None:
        """Where a building that shoots is worth most: on an attacked side without one, or
        else on the way to the nearest enemy building. None while neither is known."""
        if self.base is None:
            return None
        nearest = min(self.posture.buildings, key=self.base.distance_to, default=None)
        towards = None if nearest is None else self.frontline.post_towards(self.base, nearest)
        return self.guard_post() or towards

    def _log_sites(self, base: MapPlace, surroundings: Surroundings, at: float) -> None:
        """Log each mine as its distance from the base in map widths and its state."""
        sites = {
            kind: [
                f"{math.dist(site.place, base):.2f} {site.state(surroundings.enemies, at)}"
                for site in self.sites.nearest_first(kind, base)
            ]
            for kind in MINE_KINDS
        }
        log.info("mine_sites", **sites)


__all__ = ["BaseWatch"]
