"""A refused order says what is missing."""

from __future__ import annotations

from dataclasses import replace
from typing import get_args

import pytest
from gameplay_agent.policy import block_reasons
from gameplay_agent.policy.block_reasons import block_reason
from gameplay_agent.policy.candidates import BlockKind
from gameplay_agent.policy.catalog import BY_ID, SHELTER_VILLAGERS
from gameplay_agent.policy.state import PolicyState

_TOWN = PolicyState(
    food=1200,
    wood=500,
    gold=900,
    population=60,
    population_cap=70,
    villagers=60,
    age="Castle Age",
    buildings_seen=frozenset({"mill", "monastery", "university"}),
    visible_classes=frozenset({"villager"}),
)


def test_every_block_has_words() -> None:
    assert set(block_reasons._REASONS) == set(get_args(BlockKind))


@pytest.mark.parametrize(
    ("action", "words"),
    [
        ("advance_to_imperial", "too few soldiers"),
        ("build_castle", "not enough stone"),
        ("train_archer", "no archery range stands"),
        ("research_crop_rotation", "it waits for the Imperial Age"),
        ("assign_gold", "no place to gather gold"),
    ],
)
def test_a_refusal_names_what_is_missing(action: str, words: str) -> None:
    assert words in str(block_reason(BY_ID[action], _TOWN))


def test_an_unread_fact_is_named() -> None:
    """The words had a gap here: "the  is not read yet"."""
    raided = replace(_TOWN, posture="attack", villagers=None, villagers_dying=True)
    assert "the population is not read" in str(block_reason(BY_ID[SHELTER_VILLAGERS], raided))


def test_what_is_possible_is_not_refused() -> None:
    assert block_reason(BY_ID["build_barracks"], _TOWN) is None
