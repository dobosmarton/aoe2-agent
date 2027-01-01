"""Paid buildings nobody has seen finished: when to look at each, and who works there.

A builder can die, be called away or never arrive, and a finished building can hide behind
others in every view. Both look the same to the detector, so the agent goes there: the panel
of the building tells which it is. On 2026-12-30 nobody had started 10 of the buildings the
agent looked at.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

# Looks at one site that told nothing before it is given up: its place may be under another
# building.
_MOST_LOOKS = 3
# Crews sent to one site, and nothing built since, before it is given up: nobody gets there.
_MOST_CREWS_IN_VAIN = 6

# One more builder pays off for each part of the work this long. Each one that joins does
# less: 3 of them build in 60% of the time, 5 in 43%.
_SECONDS_PER_BUILDER = 40
_LARGEST_CREW = 5
# The rest of the villagers go on with their work.
_VILLAGERS_PER_BUILDER = 5


@dataclass(frozen=True, slots=True)
class SiteView:
    """A view that a click on the minimap brings back, and the place of a site in it."""

    minimap_point: tuple[int, int]
    place: tuple[int, int]


@dataclass(frozen=True, slots=True)
class Worksite:
    """A building under way, and when to look whether it stands."""

    operation_id: int
    building: str
    # Where it was placed, from the Town Center, if that was in view.
    offset: tuple[int, int] | None
    look_at: float
    looks: int = 0
    # The view it was placed in, if the minimap can bring it back.
    view: SiteView | None = None
    # How many villagers should be at work there at the next look.
    builders: int = 0
    # The share of its life at the last look, and the crews sent since it last grew.
    life: float = 0.0
    crews_in_vain: int = 0
    # When villagers were last sent there.
    crew_sent_at: float = -math.inf


@dataclass(slots=True)
class Worksites:
    """The buildings under way, the one somebody last set out for at the end."""

    _sites: list[Worksite] = field(default_factory=list)

    def add(self, site: Worksite) -> None:
        self._sites.append(site)

    def add_last_look(self, site: Worksite) -> None:
        """Add a site that one look settles: nobody knows whether anything was placed there."""
        self.add(replace(site, looks=_MOST_LOOKS - 1))

    def finish(self, operation_id: int) -> None:
        """Forget a building that stands."""
        self._sites = [site for site in self._sites if site.operation_id != operation_id]

    def is_open(self, operation_id: int) -> bool:
        """Whether somebody still looks at that building."""
        return any(site.operation_id == operation_id for site in self._sites)

    def next_due(self, now: float) -> Worksite | None:
        """The first building somebody should look at now."""
        return next((site for site in self._sites if now >= site.look_at), None)

    def due_building(self, now: float) -> str:
        """The name of the first building somebody should look at now, or "" without one."""
        site = self.next_due(now)
        return "" if site is None else site.building

    def manned(self) -> tuple[Worksite, ...]:
        """The sites villagers were sent to after a look."""
        return tuple(site for site in self._sites if math.isfinite(site.crew_sent_at))

    def note_look(self, looked_at: Worksite, next_look: float) -> None:
        """Plan the next look at a site, or give it up after the last one."""
        looks = looked_at.looks + 1
        planned = replace(looked_at, looks=looks, look_at=next_look)
        self._take_over(planned if looks < _MOST_LOOKS else None, looked_at.operation_id)

    def note_crew(self, looked_at: Worksite, life: float, now: float, next_look: float) -> None:
        """Villagers go to a site that has this share of its life: look again when it should
        stand, or give it up when no crew gets there."""
        in_vain = 1 if life > looked_at.life else looked_at.crews_in_vain + 1
        planned = replace(
            looked_at,
            look_at=next_look,
            looks=0,
            builders=0,
            life=life,
            crews_in_vain=in_vain,
            crew_sent_at=now,
        )
        # This look can have been the last one planned, so the site is added anew.
        self.finish(looked_at.operation_id)
        if in_vain < _MOST_CREWS_IN_VAIN:
            self.add(planned)

    def _take_over(self, planned: Worksite | None, operation_id: int) -> None:
        """Put `planned` in the place of the site it comes from; None leaves the site out."""
        kept = [planned if site.operation_id == operation_id else site for site in self._sites]
        self._sites = [site for site in kept if site is not None]


def crew_for(seconds: float, villagers: int) -> int:
    """How many builders `seconds` of work for one of them are worth."""
    most = min(max(villagers // _VILLAGERS_PER_BUILDER, 1), _LARGEST_CREW)
    return min(max(int(seconds // _SECONDS_PER_BUILDER), 1), most)


def pace_of(crew: int) -> float:
    """How fast a crew builds, against one builder: the game's own rule."""
    return (crew + 2) / 3


__all__ = ["SiteView", "Worksite", "Worksites", "crew_for", "pace_of"]
