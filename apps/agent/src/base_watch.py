"""Keeps what the minimap shows around the base: the mines and the enemies near it."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

from .players import MINE_KINDS
from .policy.posture import PostureTracker
from .policy.scouting import ScoutBook
from .policy.sites import SiteBook

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .players import DarkPlace, MapPlace, PlayerGroup, Surroundings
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
    last_reading_at: float = -math.inf
    # Where the last reading put the own base, and every enemy square it showed.
    base: MapPlace | None = None
    enemies: tuple[PlayerGroup, ...] = ()
    # The parts of the map it showed nobody has seen.
    dark: tuple[DarkPlace, ...] = ()
    _sites_logged_at: float = -math.inf

    def observe(self, base: MapPlace, surroundings: Surroundings, at: float) -> None:
        """Take in one minimap reading; one older than the last is dropped."""
        if at <= self.last_reading_at:
            return
        self.last_reading_at = at
        self.base = base
        self.enemies = surroundings.enemies
        self.dark = surroundings.dark
        self.sites.observe(surroundings.mines, at)
        change = self.posture.observe(base, surroundings.enemies, at)
        if change is not None:
            log.info("posture_changed", posture=change.posture, near=dict(change.near))
        if at - self._sites_logged_at >= _SITES_LOG_SECONDS:
            self._sites_logged_at = at
            self._log_sites(base, surroundings, at)

    def mines(self, camps: Sequence[MapPlace]) -> tuple[KnownMine, ...]:
        """The mines the last reading knew, nearest the base first; `camps` are the
        places of the mining camps."""
        if self.base is None:
            return ()
        return self.sites.known(self.base, camps, self.enemies, self.last_reading_at)

    def dark_places(self) -> tuple[DarkPlace, ...]:
        """The unseen parts of the map a scout can look at now, nearest the base first."""
        if self.base is None:
            return ()
        return self.scouts.worth_a_look(self.dark, self.base, self.enemies, self.last_reading_at)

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
