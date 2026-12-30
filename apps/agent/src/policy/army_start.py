"""When the army starts to grow. Until then the resources bring the next age sooner.

On 2026-12-30 about 3,000 food went into soldiers of the Feudal Age, and the Castle Age came
at minute 20. In four games against the Moderate AI no large raid came before that minute.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from .catalog import age_reached
from .traits import SOLDIER_BUILDINGS, SOLDIERS

if TYPE_CHECKING:
    from .catalog import ActionSpec, Age
    from .state import PolicyState

ARMY_AGE: Final[Age] = "Castle Age"


def waits_for_the_army_age(spec: ActionSpec, state: PolicyState) -> bool:
    """Whether `spec` is a soldier, or a building that trains some, and it is too early."""
    if spec.kind == "train":
        return spec.subject in SOLDIERS and not _army_may_grow(state)
    return (
        spec.kind == "build"
        and spec.subject in SOLDIER_BUILDINGS
        and not army_buildings_may_rise(state)
    )


def _army_may_grow(state: PolicyState) -> bool:
    """Whether to train soldiers: from their age on, or against an attack at any time."""
    return age_reached(state.age, ARMY_AGE) or _attack_comes(state)


def army_buildings_may_rise(state: PolicyState) -> bool:
    """Whether to build what trains soldiers: that can start while their age is researched."""
    return age_reached(state.age_ahead, ARMY_AGE) or _attack_comes(state)


def _attack_comes(state: PolicyState) -> bool:
    """Whether the base needs soldiers now. A scout that looks around is no attack."""
    return state.base_in_danger or (state.large_raid_near and not state.outnumbers_intruders)


__all__ = ["ARMY_AGE", "army_buildings_may_rise", "waits_for_the_army_age"]
