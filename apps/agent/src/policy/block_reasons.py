"""Why an order was refused, in words a model can act on.

On 2026-12-31 a farm was refused 4 times in 4 minutes with "no longer eligible". Nobody could
tell from it that a farm that stood waited for a farmer.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from .candidates import Block, BlockKind, blocked_by

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .catalog import ActionSpec
    from .state import PolicyState

# `{}` is the subject of the block.
_REASONS: Mapping[BlockKind, str] = MappingProxyType(
    {
        "unavailable": "it was bought already, or this civilization or age does not offer it",
        "pending": "one is already under way",
        "held": "it failed a moment ago and waits for its next try",
        "unread": "the {} is not read yet",
        "age": "it waits for the {}",
        "building": "no {} stands",
        "age_buildings": "too few of the buildings the next age asks for stand",
        "research": "{} comes first",
        "stock": "not enough {} that no other purchase has claimed",
        "room": "no room is left: a house comes first",
        "worker": "no villager can be picked for it now",
        "source": "no place to gather {} is known or in view",
        "enough": "there are enough for now",
        "not_due": "it is not due now",
        "target": "no army is free for it, or there is nobody to send it to",
        "strength": "too few soldiers, for the target or to protect the base",
    }
)


def block_reason(spec: ActionSpec, state: PolicyState) -> str | None:
    """Why `spec` can't be done now, or None if it can."""
    block = blocked_by(spec, state)
    return None if block is None else f"refused: {_words(block)}"


def _words(block: Block) -> str:
    return _REASONS[block.kind].format(block.subject.replace("_", " "))


__all__ = ["block_reason"]
