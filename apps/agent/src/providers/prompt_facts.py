"""The numbers the prompts state, from the rules that enforce them.

A number written into a prompt stays when its rule changes: the age prompts asked for 30
villagers before the next age while the agent saved for that age from 26 on.
"""

from __future__ import annotations

from string import Template
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..policy.aims import MOST_WORKERS, WORKER_TARGET
from ..policy.army_start import ARMY_AGE
from ..policy.candidates import ATTACK_SIZE
from ..policy.catalog import (
    BY_ID,
    LARGE_TRAINING_BATCH,
    POPULATION_LIMIT,
    TRAINING_BANK_SHARE,
    TRAINING_BATCH_LIMIT,
    price_text,
)
from ..policy.home_guard import GUARD_PER_ENEMY, SOLDIERS_AT_ONCE
from ..policy.needs import FIRST_WORKERS
from ..policy.state import LARGE_RAID_GUARD

if TYPE_CHECKING:
    from collections.abc import Mapping


_FACTS: Mapping[str, object] = MappingProxyType(
    {
        "population_limit": POPULATION_LIMIT,
        "training_batch_limit": TRAINING_BATCH_LIMIT,
        "large_training_batch": LARGE_TRAINING_BATCH,
        "training_bank_share": f"{TRAINING_BANK_SHARE:.0%}",
        "attack_size": ATTACK_SIZE,
        "guard_per_enemy": GUARD_PER_ENEMY,
        "large_raid_guard": LARGE_RAID_GUARD,
        "soldiers_at_once": SOLDIERS_AT_ONCE,
        "army_age": ARMY_AGE,
        "castle_cost": price_text(BY_ID["build_castle"].cost),
        "tower_cost": price_text(BY_ID["build_tower"].cost),
        "dark_workers": FIRST_WORKERS["Dark Age"],
        "feudal_workers": FIRST_WORKERS["Feudal Age"],
        "castle_workers": FIRST_WORKERS["Castle Age"],
        "worker_target": WORKER_TARGET,
        "most_workers": MOST_WORKERS,
    }
)


def with_facts(prompt: str) -> str:
    """`prompt` with each `$name` replaced by its fact. An unknown name stays as it is:
    the files are also edited between games, and a bad edit must not stop one."""
    return Template(prompt).safe_substitute(_FACTS)


__all__ = ["with_facts"]
