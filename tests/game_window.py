"""A game window for tests that run the executor's own handlers.

It takes the real key presses, sells what the selected building sells, and shows what
changed only once the screen is read again. The simulated town of `town_sim` replaces the
handlers, so it can't find an order that goes out against an old reading: on 2026-12-29 one
more key before each order made every order to train a unit fail.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from gameplay_agent import executor as ex
from gameplay_agent.policy.catalog import buildings_with_a_key, goto_keys

from tests.army_frames import blank, panel

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    import pytest
    from gameplay_agent.policy.catalog import ActionSpec

# The panel fixture with several buildings shows this many.
STANDING_OF_EACH = 4
_WORKER_HOME = "town_center"
_ALL_OF_A_KIND = ("ctrl", "shift")
_PEOPLE = (100, 200)


def _keys_of_buildings() -> Mapping[tuple[str, ...], str]:
    """The building each chord selects one of."""
    chords = {name: goto_keys(name) for name in (*buildings_with_a_key(), _WORKER_HOME)}
    return {(*keys[1], keys[0]): name for name, keys in chords.items() if keys is not None}


@dataclass(slots=True)
class GameWindow:
    """A rich town with several of each building, whose only wish is to buy `wanted`."""

    ledger: ex.ActionLedger
    wanted: ActionSpec
    bank: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(("food", "wood", "gold", "stone"), 20_000)
    )
    selected: str | None = None
    all_selected: bool = False
    # How often the game took the order, and the keys that bought nothing.
    bought: int = 0
    lost_keys: list[str] = field(default_factory=list)

    # ── What `pyautogui` offers ───────────────────────────────────────────

    FAILSAFE = False

    def press(self, key: str) -> None:
        self._take((key,))

    def hotkey(self, *keys: str) -> None:
        self._take(keys)

    def moveTo(self, *_point: int) -> None:
        return None

    # ── The game ──────────────────────────────────────────────────────────

    def _take(self, chord: tuple[str, ...]) -> None:
        *held, key = chord
        one = _keys_of_buildings()
        everywhere = {(*_ALL_OF_A_KIND, keys[-1]): name for keys, name in one.items()}
        if chord in one or chord in everywhere:
            self.selected = one.get(chord) or everywhere[chord]
            self.all_selected = chord in everywhere
        elif not held and (self.selected, key) == (self.wanted.producer, self.wanted.key):
            self._sell()
        else:
            self.lost_keys.append("+".join(chord))

    def _sell(self) -> None:
        self.bought += 1
        for resource, amount in self.wanted.cost:
            self.bank[resource] -= amount

    # ── What the agent sees ───────────────────────────────────────────────

    async def read_screen(self) -> bool:
        """Publish the HUD and the selection as they are now."""
        ex.observe_hud(
            *_PEOPLE, dict(self.bank), input_revision=self.ledger.input_revision, villagers=60
        )
        self.ledger.selected_unit = None if self.all_selected else self.selected
        self.ledger.selected_at_revision = self.ledger.input_revision
        return True

    async def capture(self, _after: float) -> np.ndarray:
        return panel("barracks_4") if self.all_selected else blank()


def open_window(
    monkeypatch: pytest.MonkeyPatch, ledger: ex.ActionLedger, wanted: ActionSpec
) -> GameWindow:
    """Send the executor's keys to a fake game, and its readings back."""
    game = GameWindow(ledger, wanted)
    monkeypatch.setattr(ex, "pyautogui", game)
    monkeypatch.setattr(ex, "_rescan_fn", game.read_screen)
    monkeypatch.setattr(ex, "_selection_refresh_fn", game.read_screen)
    monkeypatch.setattr(ex, "_preview_capture_fn", game.capture)
    monkeypatch.setattr(ex, "RESCAN_SETTLE_DELAY", 0.0)
    monkeypatch.setattr(ex, "_GRID_SETTLE_SECONDS", 0.0)
    monkeypatch.setattr(ex.config, "action_delay", 0.0)
    return game
