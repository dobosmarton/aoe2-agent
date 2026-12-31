"""The keys the prompts teach must be the keys the action catalog presses.

The prompts are hand-written, so a fix in the catalog does not reach them: the
market moved to the economic menu, and the age prompts kept teaching `v` + `d`.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from gameplay_agent.policy.catalog import AGE_UPS, BUILDINGS, BY_ID, RESEARCH, UNITS
from gameplay_agent.policy.needs import FIRST_WORKERS
from gameplay_agent.policy.state import LARGE_RAID_GUARD
from gameplay_agent.policy.traits import DEFENSIVE_BUILDINGS
from gameplay_agent.providers.action_tools import _ACTION_TOOLS
from gameplay_agent.providers.executor_provider import PROMPTS_DIR
from gameplay_agent.providers.prompt_facts import with_facts

if TYPE_CHECKING:
    from pathlib import Path

_AGE_PROMPTS = sorted((PROMPTS_DIR / "ages").glob("*.md"))
_HOTKEYS = (PROMPTS_DIR / "hotkeys.md").read_text(encoding="utf-8")

# `menu="q"` `building_key="d"` in prose, and "menu": "q", "building_key": "d" in templates.
_BUILD_CALL = re.compile(
    r"(?:\"?menu\"?\s*[=:]\s*\"(?P<menu>\w)\"[`,\s]*)?\"?building_key\"?\s*[=:]\s*\"(?P<key>\w)\""
)
_MENU_SECTION = re.compile(
    r"### Villager Build — \w+ \(select villager, press (?P<menu>\w)\)\n(?P<rows>(?:- .+\n)+)"
)
_MENU_ROW = re.compile(
    r"- (?P<key>\w): (?P<name>[A-Z][A-Za-z ]+?) \((?P<cost>\d+ \w+(?: \+ \d+ \w+)*)"
)
# A raw key sequence such as "Villager → V → C" bypasses the catalog's checks.
_RAW_BUILD = re.compile(r"Villager → \w → \w")
_TECH_CALL = re.compile(r"`tech=\"(\w+)\"`")
# A bare lowercase name in backticks is a unit, a technology or a tool.
_NAMED = re.compile(r"`([a-z]+(?:_[a-z]+)*)`")
_TOOLS = {str(tool["name"]) for tool in _ACTION_TOOLS}


def test_the_hotkey_reference_lists_every_catalog_building() -> None:
    taught = {
        (section["menu"].lower(), row["key"].lower()): (
            row["name"].lower().replace(" ", "_"),
            tuple((price.split()[1], int(price.split()[0])) for price in row["cost"].split(" + ")),
        )
        for section in _MENU_SECTION.finditer(_HOTKEYS)
        for row in _MENU_ROW.finditer(section["rows"])
    }

    assert taught == {binding: (spec.subject, spec.cost) for binding, spec in BUILDINGS.items()}


@pytest.mark.parametrize("prompt", _AGE_PROMPTS, ids=lambda path: path.stem)
def test_age_prompts_teach_only_catalog_build_keys(prompt: Path) -> None:
    text = prompt.read_text(encoding="utf-8")
    taught = {(call["menu"] or "q", call["key"]) for call in _BUILD_CALL.finditer(text)}

    assert taught <= set(BUILDINGS)
    assert not _RAW_BUILD.search(text)


@pytest.mark.parametrize(
    ("age", "building", "binding"),
    [
        ("feudal", "market", ("q", "d")),
        ("castle", "university", ("q", "g")),
        ("castle", "monastery", ("q", "f")),
        ("castle", "castle", ("w", "c")),
    ],
)
def test_age_prompts_name_the_binding_of_each_age_building(
    age: str, building: str, binding: tuple[str, str]
) -> None:
    menu, key = binding
    text = (PROMPTS_DIR / "ages" / f"{age}.md").read_text(encoding="utf-8")

    assert BUILDINGS[binding].subject == building
    assert f'`menu="{menu}"` `building_key="{key}"`' in text


@pytest.mark.parametrize("prompt", _AGE_PROMPTS, ids=lambda path: path.stem)
def test_age_prompts_name_only_actions_the_agent_has(prompt: Path) -> None:
    """Trade carts and monks were recommended for months with no tool to train them."""
    text = prompt.read_text(encoding="utf-8")
    # `v` is named only to say that it opens no menu.
    named = set(_NAMED.findall(text)) - {"v"}

    assert set(_TECH_CALL.findall(text)) <= set(RESEARCH)
    assert named <= set(UNITS) | set(RESEARCH) | _TOOLS


@pytest.mark.parametrize(
    ("prompt", "age"), [("dark", "Dark Age"), ("feudal", "Feudal Age"), ("castle", "Castle Age")]
)
def test_age_prompts_state_the_age_up_as_the_catalog_does(prompt: str, age: str) -> None:
    text = (PROMPTS_DIR / "ages" / f"{prompt}.md").read_text(encoding="utf-8")
    age_up = AGE_UPS[age]
    spec = BY_ID[age_up.action_id]
    cost = " and ".join(f"{amount} {kind}" for kind, amount in spec.cost)

    assert f'`research` `tech="{spec.subject}"` costs {cost}' in text
    assert all(building.replace("_", " ") in text for building in age_up.buildings)


def _told(prompt: str) -> str:
    """An age prompt as the model reads it."""
    return with_facts((PROMPTS_DIR / "ages" / f"{prompt}.md").read_text(encoding="utf-8"))


@pytest.mark.parametrize("prompt", sorted(PROMPTS_DIR.rglob("*.md")), ids=lambda path: path.stem)
def test_every_fact_a_prompt_asks_for_is_known(prompt: Path) -> None:
    assert "$" not in with_facts(prompt.read_text(encoding="utf-8"))


def test_the_castle_prompt_states_the_soldiers_the_last_age_waits_for() -> None:
    assert f"a castle stands or {LARGE_RAID_GUARD} soldiers are at home" in _told("castle")


@pytest.mark.parametrize(("prompt", "age"), [("dark", "Dark Age"), ("feudal", "Feudal Age")])
def test_age_prompts_save_for_the_next_age_when_the_needs_do(prompt: str, age: str) -> None:
    assert f"until about {FIRST_WORKERS[age]}" in _told(prompt)


def test_the_castle_prompt_knows_every_building_that_shoots() -> None:
    text = _told("castle")
    unnamed = [name for name in DEFENSIVE_BUILDINGS if name.replace("_", " ") not in text]
    assert not unnamed
