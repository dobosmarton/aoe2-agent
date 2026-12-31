"""Programmatic facts bound the choices exposed to the dynamic policy."""

from dataclasses import replace

import pytest
from gameplay_agent.entity_utils import RESOURCE_KINDS
from gameplay_agent.policy.allocation import Allocation, move_source, short_resources
from gameplay_agent.policy.candidates import feasible_candidates
from gameplay_agent.policy.civilization import civilization_named
from gameplay_agent.policy.controller import AgentController
from gameplay_agent.policy.state import PolicyState


def _ids(state: PolicyState) -> set[str]:
    return {candidate.id for candidate in feasible_candidates(state)}


def test_unaffordable_actions_are_never_exposed_to_the_model() -> None:
    assert _ids(PolicyState(population=4, population_cap=10)) == {"wait"}


def test_exact_feudal_cost_and_prerequisites_stay_in_code() -> None:
    almost_ready = PolicyState(
        food=499,
        population=20,
        population_cap=30,
        buildings_seen=frozenset({"mill", "lumber_camp"}),
    )
    ready = PolicyState(
        food=500,
        population=20,
        population_cap=30,
        buildings_seen=frozenset({"mill", "lumber_camp"}),
    )

    assert "advance_to_feudal" not in _ids(almost_ready)
    assert "advance_to_feudal" in _ids(ready)


def test_magyar_scout_discount_is_shared_with_candidate_preflight() -> None:
    base = {
        "age": "Castle Age",
        "population": 10,
        "population_cap": 20,
        "buildings_seen": frozenset({"stable"}),
        "civilization": civilization_named("Magyars"),
    }
    assert "train_scout_cavalry" not in _ids(PolicyState(food=67, **base))
    assert "train_scout_cavalry" in _ids(PolicyState(food=68, **base))


def test_hud_only_frames_do_not_reset_idle_worker_deadline() -> None:
    controller = AgentController()
    hud = PolicyState(
        villagers=4,
        idle_present=True,
        visible_classes=frozenset({"sheep"}),
        spatial_valid=False,
        food=0,
        captured_at=0.0,
    )
    for now in (0.0, 2.0, 4.0):
        assert controller.overdue(hud, feasible_candidates(hud), None, now=now) is None
    unknown = replace(hud, idle_present=None, captured_at=4.5)
    assert controller.overdue(unknown, feasible_candidates(unknown), None, now=4.5) is None
    spatial = replace(hud, spatial_valid=True, captured_at=5.0)
    overdue = controller.overdue(spatial, feasible_candidates(spatial), None, now=5.1)
    assert overdue is not None
    assert overdue.id == "assign_food"


def test_unrelated_action_does_not_reset_tc_deadline() -> None:
    controller = AgentController()
    state = PolicyState(
        food=50,
        villagers=4,
        population=5,
        population_cap=10,
        idle_present=False,
        captured_at=0.0,
    )
    candidates = feasible_candidates(state)
    assert controller.overdue(state, candidates, None, now=0.0) is None
    controller.record_attempt("build_house")
    overdue = controller.overdue(state, candidates, None, now=5.1)
    assert overdue is not None
    assert overdue.id == "queue_villager"


def test_tc_service_survives_unreadable_villager_count() -> None:
    controller = AgentController()
    state = PolicyState(
        food=100,
        villagers=None,
        population=6,
        population_cap=10,
        idle_present=False,
        captured_at=0.0,
    )
    candidates = feasible_candidates(state)
    assert controller.overdue(state, candidates, None, now=0.0) is None
    overdue = controller.overdue(state, candidates, None, now=5.1)
    assert overdue is not None
    assert overdue.id == "queue_villager"


def test_dark_age_does_not_divert_idle_workers_to_gold() -> None:
    state = PolicyState(
        food=120,
        population=6,
        population_cap=10,
        villagers=5,
        idle_present=True,
        visible_classes=frozenset({"gold_mine"}),
        villager_jobs={"food": 2, "wood": 2, "gold": 0},
    )
    assert "assign_gold" not in _ids(state)


def test_house_requires_known_cap_worker_and_low_headroom() -> None:
    unknown = PolicyState(population=0, population_cap=0, wood=25, idle_present=True)
    without_worker = PolicyState(population=5, population_cap=10, wood=25)
    premature = PolicyState(population=5, population_cap=10, wood=25, idle_present=True)
    useful = PolicyState(population=8, population_cap=10, wood=25, idle_present=True)

    assert "build_house" not in _ids(unknown)
    assert "build_house" not in _ids(without_worker)
    assert "build_house" not in _ids(premature)
    assert "build_house" in _ids(useful)


def test_pending_house_is_hidden_until_settlement_finishes() -> None:
    pending = PolicyState(
        population=8,
        population_cap=10,
        wood=25,
        idle_present=True,
        pending_buildings=frozenset({"house"}),
    )
    settled = PolicyState(population=8, population_cap=10, wood=25, idle_present=True)

    assert ("build_house" in _ids(pending), "build_house" in _ids(settled)) == (False, True)


def test_pending_idle_assignment_hides_other_idle_assignments() -> None:
    state = PolicyState(
        population=4,
        population_cap=5,
        idle_present=True,
        assignment_pending=True,
        visible_classes=frozenset({"sheep", "tree"}),
    )

    assert not {"assign_food", "assign_wood"} & _ids(state)


# Game 13: the strategist wanted 48/18/40 and the base had 22 on food, 78 on wood, 4 on gold.
_CASTLE_MIX = Allocation({"food": 2, "wood": 1, "gold": 2, "stone": 0})
_WOOD_HEAVY = {"food": 22, "wood": 78, "gold": 4, "stone": 0}


@pytest.mark.parametrize(
    ("jobs", "source"),
    [
        (_WOOD_HEAVY, "wood"),
        ({"food": 2, "wood": 3, "gold": 2, "stone": 0}, None),  # Gold 0.8 short, wood 1.6 over.
        ({"food": 2, "wood": 1, "gold": 0, "stone": 0}, None),  # Gold 1.2 short, none 1 over.
        ({"food": 30, "wood": 30, "gold": 50, "stone": 0}, None),  # Gold is over its share.
        ({"food": 60, "wood": 30, "gold": 10, "stone": 0}, "food"),  # The furthest over gives.
    ],
    ids=["wood_heavy", "target_within_one", "surplus_split", "gold_staffed", "furthest_over"],
)
def test_a_move_is_due_only_when_both_ends_are_a_villager_off_their_share(
    jobs: dict[str, int], source: str | None
) -> None:
    assert move_source(_CASTLE_MIX, jobs, "gold", RESOURCE_KINDS) == source


@pytest.mark.parametrize(
    ("allocation", "short"),
    [(_CASTLE_MIX, {"food", "gold"}), (None, frozenset())],
    ids=["shares", "no shares"],
)
def test_a_resource_is_short_when_villagers_should_move_to_it(
    allocation: Allocation | None, short: frozenset[str]
) -> None:
    state = PolicyState(villager_jobs=_WOOD_HEAVY, allocation=allocation)
    assert short_resources(state) == short


def _castle_base(**facts: object) -> PolicyState:
    state = PolicyState(
        age="Castle Age",
        population=104,
        population_cap=150,
        allocation=_CASTLE_MIX,
        villager_jobs=_WOOD_HEAVY,
        visible_classes=frozenset({"villager", "tree", "gold_mine"}),
    )
    return replace(state, **facts)


def test_a_working_villager_is_offered_a_move_to_the_short_resource() -> None:
    candidate = next(c for c in feasible_candidates(_castle_base()) if c.id == "reassign_to_gold")
    assert candidate.render() == [
        {"type": "reassign", "source": "wood", "resource": "gold", "intent": "reassign_to_gold"}
    ]


@pytest.mark.parametrize(
    "facts",
    [
        {"allocation": None},
        {"villager_jobs": {"food": 22, "wood": 78, "gold": 4}},
        {"visible_classes": frozenset({"villager", "gold_mine"})},
        {"visible_classes": frozenset({"villager", "tree"})},
        {"visible_classes": frozenset({"tree", "gold_mine"})},
        {"assignment_pending": True},
    ],
    ids=[
        "no_allocation",
        "a_count_unread",
        "no_source_in_view",
        "no_target_in_view",
        "no_villager_in_view",
        "assignment_pending",
    ],
)
def test_no_move_is_offered_without_what_it_needs(facts: dict[str, object]) -> None:
    assert "reassign_to_gold" not in _ids(_castle_base(**facts))


def test_tc_queue_keeps_two_villagers_ordered() -> None:
    def state(pending: int) -> PolicyState:
        return PolicyState(
            food=200,
            population=4,
            population_cap=10,
            pending_population=pending,
            pending_villagers=pending,
        )

    assert "queue_villager" in _ids(state(1))
    assert "queue_villager" not in _ids(state(2))


def test_render_returns_fresh_mutable_action_dictionaries() -> None:
    house = next(
        candidate
        for candidate in feasible_candidates(
            PolicyState(population=4, population_cap=5, wood=25, idle_present=True)
        )
        if candidate.id == "build_house"
    )

    first = house.render()
    first[0]["intent"] = "changed"

    assert house.render()[0]["intent"] == "Build house (TypeSafe)"


def test_idle_food_worker_builds_a_farm_when_no_food_is_in_view() -> None:
    controller = AgentController()
    state = PolicyState(
        food=100,
        wood=300,
        population=20,
        population_cap=30,
        villagers=19,
        idle_present=True,
        visible_classes=frozenset({"villager", "tree"}),
        buildings_seen=frozenset({"mill"}),
        villager_jobs={"food": 4, "wood": 14},
        captured_at=0.0,
    )
    candidates = feasible_candidates(state)
    assert controller.overdue(state, candidates, None, now=0.0) is None
    overdue = controller.overdue(state, candidates, None, now=5.1)
    assert overdue is not None
    assert overdue.id == "build_farm"


def test_a_dark_age_gold_target_does_not_route_idle_villagers_past_farms() -> None:
    controller = AgentController()
    state = PolicyState(
        food=100,
        wood=300,
        population=20,
        population_cap=30,
        villagers=19,
        idle_present=True,
        visible_classes=frozenset({"villager", "tree"}),
        buildings_seen=frozenset({"mill"}),
        villager_jobs={"food": 13, "wood": 5},
        captured_at=0.0,
    )
    with_gold = Allocation(targets={"food": 16, "wood": 5, "gold": 5})
    candidates = feasible_candidates(state)
    controller.overdue(state, candidates, with_gold, now=0.0)
    overdue = controller.overdue(state, candidates, with_gold, now=5.1)
    assert overdue is not None
    assert overdue.id == "build_farm"


def test_economic_buildings_use_the_grid_slots_the_game_shows() -> None:
    """The Mac game's economic menu (q), captured with a villager selected."""
    from gameplay_agent.policy.catalog import SPECS

    bindings = {spec.subject: (spec.menu, spec.key) for spec in SPECS if spec.kind == "build"}
    seen_in_game = {
        "house": ("q", "q"),
        "mill": ("q", "w"),
        "mining_camp": ("q", "e"),
        "lumber_camp": ("q", "r"),
        "farm": ("q", "a"),
        "blacksmith": ("q", "s"),
        "market": ("q", "d"),
        "monastery": ("q", "f"),
    }
    assert {name: bindings[name] for name in seen_in_game} == seen_in_game
