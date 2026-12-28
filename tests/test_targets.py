"""When the army stops going to an enemy its attacks take nothing from."""

from __future__ import annotations

from gameplay_agent.policy.targets import TargetBook


def _attacked(*times: float, area: int = 12) -> TargetBook:
    book = TargetBook()
    for at in times:
        book.note_attack("cyan", area, at)
    return book


def test_two_attacks_without_a_change_end_the_attacks() -> None:
    assert _attacked(0.0, 200.0).fruitless({"cyan": 12}, 330.0) == {"cyan"}


def test_one_attack_is_not_enough() -> None:
    assert _attacked(0.0).fruitless({"cyan": 12}, 200.0) == frozenset()


def test_orders_close_together_are_one_attack() -> None:
    assert _attacked(0.0, 20.0, 60.0).fruitless({"cyan": 12}, 200.0) == frozenset()


def test_an_enemy_that_changed_is_a_target_again() -> None:
    assert _attacked(0.0, 200.0).fruitless({"cyan": 40}, 330.0) == frozenset()


def test_an_attack_gets_time_to_arrive() -> None:
    assert _attacked(0.0, 200.0).fruitless({"cyan": 12}, 250.0) == frozenset()


def test_the_enemy_is_tried_again_later_and_then_rests_longer() -> None:
    book = _attacked(0.0, 200.0)
    assert book.fruitless({"cyan": 12}, 510.0) == frozenset()
    book.note_attack("cyan", 12, 510.0)
    assert book.fruitless({"cyan": 12}, 1000.0) == {"cyan"}
