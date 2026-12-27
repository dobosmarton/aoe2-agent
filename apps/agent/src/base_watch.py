"""Keeps what the minimap shows around the base, and logs it.

Logged only: no decision reads these facts yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

from .players import MINE_KINDS
from .policy.posture import PostureTracker
from .policy.sites import SiteBook

if TYPE_CHECKING:
    from .players import MapPlace, Surroundings

log = structlog.stdlib.get_logger()

# How often the known mines are written to the log.
_SITES_LOG_SECONDS = 60.0


@dataclass(slots=True)
class BaseWatch:
    """The mines the minimap has shown, and how safe the base is."""

    sites: SiteBook = field(default_factory=SiteBook)
    posture: PostureTracker = field(default_factory=PostureTracker)
    last_reading_at: float = -math.inf
    _sites_logged_at: float = -math.inf

    def observe(self, base: MapPlace, surroundings: Surroundings, at: float) -> None:
        """Take in one minimap reading; one older than the last is dropped."""
        if at <= self.last_reading_at:
            return
        self.last_reading_at = at
        self.sites.observe(surroundings.mines, at)
        change = self.posture.observe(base, surroundings.enemies, at)
        if change is not None:
            log.info("posture_changed", posture=change.posture, near=dict(change.near))
        if at - self._sites_logged_at >= _SITES_LOG_SECONDS:
            self._sites_logged_at = at
            self._log_sites(base, surroundings, at)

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
