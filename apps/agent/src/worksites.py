"""Paid buildings nobody has seen finished: when to look at each, and how often.

A builder can die or be called away before the building stands, and a finished building can
hide behind others in every view. Both look the same to the detector, so the agent goes
there: the panel of the building tells which it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

# Looks at one site before it is given up: its place may be under another building.
_MOST_LOOKS = 3


@dataclass(frozen=True, slots=True)
class Worksite:
    """A building under way, and when to look whether it stands."""

    operation_id: int
    building: str
    # Where it was placed, from the Town Center.
    offset: tuple[int, int]
    look_at: float
    looks: int = 0


@dataclass(slots=True)
class Worksites:
    """The buildings under way, the oldest first."""

    _sites: list[Worksite] = field(default_factory=list)

    def add(self, site: Worksite) -> None:
        self._sites.append(site)

    def finish(self, operation_id: int) -> None:
        """Forget a building that stands."""
        self._sites = [site for site in self._sites if site.operation_id != operation_id]

    def next_due(self, now: float) -> Worksite | None:
        """The oldest building that should stand by now."""
        return next((site for site in self._sites if now >= site.look_at), None)

    def due_building(self, now: float) -> str:
        """The name of the oldest building that should stand by now, or "" without one."""
        site = self.next_due(now)
        return "" if site is None else site.building

    def note_look(self, looked_at: Worksite, next_look: float) -> None:
        """Plan the next look at a site, or give it up after the last one."""
        looks = looked_at.looks + 1
        self._sites = [
            replace(site, looks=looks, look_at=next_look)
            if site.operation_id == looked_at.operation_id
            else site
            for site in self._sites
            if site.operation_id != looked_at.operation_id or looks < _MOST_LOOKS
        ]

    def postpone(self, operation_id: int, look_at: float) -> None:
        """Plan the next look anew: a builder works at the site."""
        self._sites = [
            replace(site, look_at=look_at) if site.operation_id == operation_id else site
            for site in self._sites
        ]


__all__ = ["Worksite", "Worksites"]
