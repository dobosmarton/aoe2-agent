"""The agent reads its castle's unique unit from the game, once a castle stands."""

from __future__ import annotations

import asyncio
import contextlib
import string
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from gameplay_agent import executor as ex
from gameplay_agent.help_panel import button_point
from gameplay_agent.policy.civilization import civilization_named
from gameplay_agent.policy.reading import READ_UNIQUE_UNIT, unique_unit_reading_due
from gameplay_agent.policy.state import PolicyState

from tests.help_panel_frames import FRAME_HEIGHT, FRAME_SIZE, HUSZAR, frame, reading

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np

_CASTLE = PolicyState(
    age="Castle Age",
    age_known=True,
    buildings_seen=frozenset({"castle"}),
    civilization=civilization_named("Magyars"),
)
_IMPERIAL = replace(
    _CASTLE, age="Imperial Age", civilization=_CASTLE.civilization.with_unique_unit(HUSZAR)
)


# ---------------------------------------------------------------------------
# When the reading is due
# ---------------------------------------------------------------------------


def test_a_castle_with_an_unread_unique_unit_is_read() -> None:
    assert unique_unit_reading_due(_CASTLE)


def test_nothing_is_read_without_a_castle() -> None:
    assert not unique_unit_reading_due(replace(_CASTLE, buildings_seen=frozenset()))


def test_a_deferred_reading_is_not_due() -> None:
    waiting = replace(_CASTLE, suppressed_actions=frozenset({READ_UNIQUE_UNIT}))
    assert not unique_unit_reading_due(waiting)


def test_a_read_unit_is_not_read_again_before_its_elite_upgrade_shows() -> None:
    assert not unique_unit_reading_due(replace(_IMPERIAL, age="Castle Age"))


def test_the_elite_upgrade_is_read_in_the_imperial_age() -> None:
    assert unique_unit_reading_due(_IMPERIAL)


def test_a_bought_elite_upgrade_is_not_read() -> None:
    bought = replace(_IMPERIAL, research_purchases=frozenset({"elite_unique_unit"}))
    assert not unique_unit_reading_due(bought)


def test_a_read_elite_upgrade_is_not_read_again() -> None:
    elite = replace(HUSZAR, elite_cost=(("food", 800), ("gold", 600)))
    read = replace(_IMPERIAL, civilization=_IMPERIAL.civilization.with_unique_unit(elite))
    assert not unique_unit_reading_due(read)


# ---------------------------------------------------------------------------
# Reading the castle's buttons
# ---------------------------------------------------------------------------


class _Game:
    """A castle whose buttons open the probe's panels; the rest of the screen is map."""

    def __init__(self, panels: dict[str, str]) -> None:
        self.panels = panels
        self.cursor: list[tuple[int, int]] = []
        self.pressed: list[str] = []
        self.shown: list[str] = []
        self.paused = False
        # Whether background perception was paused as each frame was taken.
        self.paused_when_shown: list[bool] = []

    @contextlib.contextmanager
    def pause_background(self) -> Iterator[None]:
        self.paused = True
        try:
            yield
        finally:
            self.paused = False

    def moveTo(self, x: int, y: int) -> None:
        self.cursor.append((x, y))

    async def press(self, action: dict[str, object]) -> ex.ActionResult:
        self.pressed.append(str(action["key"]))
        return ex.ActionResult(True, "ok")

    async def capture(self, _after: float) -> np.ndarray:
        hovered = next(
            (
                key
                for key in string.ascii_lowercase
                if button_point(key, FRAME_HEIGHT) == self.cursor[-1]
            ),
            "",
        )
        self.shown.append(self.panels.get(hovered, "castle_selected"))
        self.paused_when_shown.append(self.paused)
        return frame(self.shown[-1])


@pytest.fixture
def ledger(ledger: ex.ActionLedger) -> ex.ActionLedger:
    """The executor's ledger, playing the Magyars."""
    ledger.civilization = civilization_named("Magyars")
    return ledger


def _read(
    monkeypatch: pytest.MonkeyPatch, panels: dict[str, str], age: str
) -> tuple[ex.ActionResult, _Game]:
    """Run the reading against a castle whose buttons open `panels`, in `age`."""
    game = _Game(panels)
    monkeypatch.setattr(ex, "pyautogui", game)
    monkeypatch.setattr(ex, "execute_action", game.press)
    monkeypatch.setattr(ex, "_selection_rejection", lambda _expected: None)
    monkeypatch.setattr(ex, "_window_size", lambda: FRAME_SIZE)
    monkeypatch.setattr(ex, "_preview_capture_fn", game.capture)
    monkeypatch.setattr(ex, "_background_pause_fn", game.pause_background)
    # The panels are OCR'd once for every test; the reading is the real reader's.
    monkeypatch.setattr(ex, "read_help_panel", lambda _frame: reading(game.shown[-1]))
    monkeypatch.setattr(ex, "_window_offset", (0, 0))
    monkeypatch.setattr(ex, "_input_scale", 1.0)
    ex.observe_age(age)
    return asyncio.run(ex._handle_read_unique_unit({}, "")), game


@pytest.mark.usefixtures("ledger")
def test_reading_selects_the_castle(monkeypatch: pytest.MonkeyPatch) -> None:
    _result, game = _read(monkeypatch, {"q": "castle_q"}, "Castle Age")
    assert game.pressed == ["v"]


def test_the_read_unit_joins_the_civilization(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _read(monkeypatch, {"q": "castle_q"}, "Castle Age")
    assert ledger.civilization.unique_unit == HUSZAR


@pytest.mark.usefixtures("ledger")
def test_the_elite_upgrade_is_left_for_the_imperial_age(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its button isn't there before."""
    _result, game = _read(monkeypatch, {"q": "castle_q"}, "Castle Age")
    assert game.cursor == [button_point("q", FRAME_HEIGHT)]


def test_the_elite_upgrade_price_is_read_in_the_imperial_age(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _read(monkeypatch, {"q": "castle_q", "a": "castle_a"}, "Imperial Age")
    assert ledger.civilization.unique_unit == replace(
        HUSZAR, elite_cost=(("food", 800), ("gold", 600))
    )


@pytest.mark.usefixtures("ledger")
def test_an_unreadable_panel_fails_the_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _game = _read(monkeypatch, {}, "Castle Age")
    assert not result.success


def test_an_unreadable_panel_leaves_the_unit_unknown(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _read(monkeypatch, {}, "Castle Age")
    assert ledger.civilization.unique_unit is None


@pytest.mark.usefixtures("ledger")
def test_a_failed_reading_waits_before_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    _read(monkeypatch, {}, "Castle Age")
    assert READ_UNIQUE_UNIT in ex.ledger_policy_state().suppressed_actions


def test_another_buttons_panel_is_not_taken(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    """A panel says which hotkey it belongs to; the elite upgrade's says A, not Q."""
    _read(monkeypatch, {"q": "castle_a"}, "Castle Age")
    assert ledger.civilization.unique_unit is None


def test_a_unit_read_before_a_failed_elite_reading_is_kept(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    """The elite button shows another button's panel: that reading fails."""
    _read(monkeypatch, {"q": "castle_q", "a": "castle_s"}, "Imperial Age")
    assert ledger.civilization.unique_unit == HUSZAR


@pytest.mark.usefixtures("ledger")
def test_a_wrong_panel_on_the_elite_button_fails_the_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _game = _read(monkeypatch, {"q": "castle_q", "a": "castle_s"}, "Imperial Age")
    assert not result.success


# The castle in the Imperial Age once its elite upgrade is bought: no panel on A.
_ELITE_BOUGHT = {"q": "castle_q"}


@pytest.mark.usefixtures("ledger")
def test_a_missing_elite_button_ends_the_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _game = _read(monkeypatch, _ELITE_BOUGHT, "Imperial Age")
    assert result.success


def test_a_missing_elite_button_counts_as_bought(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _read(monkeypatch, _ELITE_BOUGHT, "Imperial Age")
    assert "elite_unique_unit" in ledger.researched


def test_a_missing_elite_button_keeps_the_unit(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger
) -> None:
    _read(monkeypatch, _ELITE_BOUGHT, "Imperial Age")
    assert ledger.civilization.unique_unit == HUSZAR


@pytest.fixture
def known_unit(ledger: ex.ActionLedger) -> ex.ActionLedger:
    """The ledger with the unit read in the Castle Age."""
    ledger.civilization = ledger.civilization.with_unique_unit(HUSZAR)
    return ledger


def test_a_missing_elite_button_is_checked_against_the_unit_button(
    monkeypatch: pytest.MonkeyPatch, known_unit: ex.ActionLedger
) -> None:
    _result, game = _read(monkeypatch, _ELITE_BOUGHT, "Imperial Age")
    assert game.cursor[-1] == button_point("q", FRAME_HEIGHT)


def test_a_known_unit_with_no_elite_button_counts_as_bought(
    monkeypatch: pytest.MonkeyPatch, known_unit: ex.ActionLedger
) -> None:
    _read(monkeypatch, _ELITE_BOUGHT, "Imperial Age")
    assert "elite_unique_unit" in known_unit.researched


def test_no_panel_on_either_button_proves_nothing(
    monkeypatch: pytest.MonkeyPatch, known_unit: ex.ActionLedger
) -> None:
    """The castle may not be selected, or may still be going up."""
    result, _game = _read(monkeypatch, {}, "Imperial Age")
    assert (result.success, "elite_unique_unit" in known_unit.researched) == (False, False)


@pytest.mark.usefixtures("ledger")
def test_background_perception_waits_while_both_panels_are_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _result, game = _read(monkeypatch, {"q": "castle_q", "a": "castle_a"}, "Imperial Age")
    assert game.paused_when_shown == [True, True]


@pytest.mark.usefixtures("ledger")
def test_background_perception_resumes_after_the_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    _result, game = _read(monkeypatch, {"q": "castle_q"}, "Castle Age")
    assert not game.paused


@pytest.mark.usefixtures("ledger")
def test_background_perception_resumes_after_a_failed_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _result, game = _read(monkeypatch, {}, "Castle Age")
    assert not game.paused
