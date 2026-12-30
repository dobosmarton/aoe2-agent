"""Command grids and a minimap the game drew in the army probe of 2026-12-17, and a
fake game that answers the army's key presses and clicks with those grids.

Each fixture is a crop of a 3024x1898 frame, named `<what>_<left>_<top>.png` by
where it was cut. The crop is put back there on a black frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from gameplay_agent import executor as ex
from gameplay_agent.command_grid import icon_point
from PIL import Image

if TYPE_CHECKING:
    import pytest

FRAME_SIZE = (3024, 1898)
_FIXTURES = Path(__file__).parent / "fixtures/army"
_PANELS = Path(__file__).parent / "fixtures/panels"
# What the command grid showed in each state.
GRIDS = (
    "idle_group",  # soldiers selected: Patrol in Q, nothing in G
    "attack_armed",  # attack-move waiting for a target: only the cancel X
    "ordered",  # soldiers with an order: Patrol and Stop
    "nothing_selected",  # an empty grid
    "town_center",  # the Town Center's own buttons
    "one_militia",  # one soldier, selected with comma alone
)


def blank() -> np.ndarray:
    return np.zeros((FRAME_SIZE[1], FRAME_SIZE[0], 3), dtype=np.uint8)


def paste(pixels: np.ndarray, name: str, folder: Path = _FIXTURES) -> np.ndarray:
    """`pixels` with the crop called `name` put back where it was cut."""
    path = next(folder.glob(f"{name}_*.png"))
    left, top = (int(edge) for edge in path.stem.rsplit("_", 2)[1:])
    crop = np.asarray(Image.open(path).convert("RGB"))
    pasted = pixels.copy()
    pasted[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
    return pasted


def panel(name: str) -> np.ndarray:
    """A frame with one panel of the HUD: a score list, or a selection's life bar."""
    return paste(blank(), name, _PANELS)


def grid(state: str) -> np.ndarray:
    """A frame whose command grid is the one the game drew in `state`."""
    return paste(blank(), f"grid_{state}")


def minimap() -> np.ndarray:
    """A frame with the probe's minimap: five players in the Imperial Age."""
    return paste(blank(), "minimap_imperial")


class ArmyGame:
    """Idle soldiers in groups of up to 60, others that do something, and the command grid
    the game shows them."""

    def __init__(
        self,
        idle_groups: int,
        *,
        others: bool = False,
        arms_on_r: bool = True,
        takes_minimap_click: bool = True,
    ) -> None:
        self.idle_groups = idle_groups
        self.others = others
        self.arms_on_r = arms_on_r
        self.takes_minimap_click = takes_minimap_click
        self.selected = False
        self.armed = False
        self.ordered = False
        self.keys: list[str] = []
        self.clicks: list[tuple[int, int]] = []

    async def press(self, action: dict[str, object]) -> ex.ActionResult:
        key = str(action["key"])
        modifiers = action.get("modifiers", [])
        self.keys.append("+".join([*modifiers, key]) if isinstance(modifiers, list) else key)
        if key == ",":
            found = self.idle_groups > 0 or (modifiers == ["shift"] and self.others)
            self.selected, self.armed, self.ordered = found, False, False
        elif key == "r" and self.selected and self.arms_on_r:
            self.armed = True
        return ex.ActionResult(True, "ok")

    def click(self, x: int, y: int) -> None:
        self.clicks.append((x, y))
        if not self.armed:
            return
        if (x, y) == icon_point("cancel", FRAME_SIZE[1]):
            self.armed = False
        elif self.takes_minimap_click:
            self.armed, self.ordered = False, True
            self.idle_groups = max(self.idle_groups - 1, 0)

    async def capture(self, _after: float) -> np.ndarray:
        if self.armed:
            return grid("attack_armed")
        if self.ordered:
            return grid("ordered")
        return grid("idle_group" if self.selected else "nothing_selected")


class HeldKeysGame(ArmyGame):
    """An army game that also takes held keys, and notes which were down at each click."""

    def __init__(self, idle_groups: int) -> None:
        super().__init__(idle_groups)
        self.held: list[str] = []
        self.held_at_click: list[tuple[str, ...]] = []

    def keyDown(self, name: str) -> None:
        self.held.append(name)

    def keyUp(self, name: str) -> None:
        self.held.remove(name)

    def click(self, x: int, y: int) -> None:
        self.held_at_click.append(tuple(self.held))
        super().click(x, y)


def play(monkeypatch: pytest.MonkeyPatch, game: ArmyGame) -> None:
    """Send the executor's key presses, clicks and frames to `game`."""
    monkeypatch.setattr(ex, "pyautogui", game)
    monkeypatch.setattr(ex, "execute_action", game.press)
    monkeypatch.setattr(ex, "_preview_capture_fn", game.capture)
    monkeypatch.setattr(ex, "_window_offset", (0, 0))
    monkeypatch.setattr(ex, "_input_scale", 1.0)
    monkeypatch.setattr(ex, "_GRID_SETTLE_SECONDS", 0.0)
