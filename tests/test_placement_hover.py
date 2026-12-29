"""Before clicking, the agent hovers candidate spots and lets the preview judge them."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import gameplay_agent.executor as ex
import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

_SPOTS = [(1000, 900), (1400, 900), (1800, 900)]
_ACTION: dict[str, object] = {"auto_placement": True, "building_key": "q", "menu": "q"}


class _Cursor:
    def __init__(self) -> None:
        self.moves: list[tuple[int, int]] = []

    def moveTo(self, x: int, y: int) -> None:
        self.moves.append((x, y))


_NORMAL = (180, 150, 110)  # A house preview in its own colours.
_RED = (210, 40, 40)


def _capture_red_at(
    cursor: _Cursor, red: set[tuple[int, int]], *, drawn: bool = True
) -> ex.PreviewCapture:
    """A game drawing a house preview at the cursor: red at `red`, normal elsewhere."""
    width, height = ex._window_size()

    async def capture(_after: float) -> np.ndarray:
        pixels = np.zeros((height, width, 3), dtype=np.uint8)
        x, y = cursor.moves[-1]
        if drawn and ex._layout().on_map((x, y)):  # No preview over a panel.
            pixels[y - 100 : y + 20, x - 60 : x + 60] = _RED if (x, y) in red else _NORMAL
        return pixels

    return capture


@pytest.fixture
def cursor(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Cursor]:
    fake = _Cursor()
    monkeypatch.setattr(ex, "pyautogui", fake)
    monkeypatch.setattr(ex, "_spatial_rejection", lambda _action: None)
    ground = ex._PlacementGround(list(_SPOTS), spacing=100)
    monkeypatch.setattr(ex, "placement_ground", lambda _key, *, menu="q": ground)
    ex._window_offset, ex._input_scale = (0, 0), 1.0
    yield fake


def _place(capture: ex.PreviewCapture) -> tuple[str, tuple[int, int] | None]:
    return asyncio.run(ex._previewed_placement(_ACTION, capture))


def test_the_first_spot_the_preview_accepts_is_chosen(cursor: _Cursor) -> None:
    assert _place(_capture_red_at(cursor, {_SPOTS[0]})) == ("", _SPOTS[1])


def test_every_spot_red_means_no_placement(cursor: _Cursor) -> None:
    detail, point = _place(_capture_red_at(cursor, set(_SPOTS)))
    assert (point, "preview was red at 3 spots" in detail) == (None, True)


@pytest.mark.parametrize(
    ("red", "noted"), [(set(_SPOTS), "_note_no_room"), (set(_SPOTS[:1]), "_note_room")]
)
def test_the_mine_learns_whether_it_has_room(
    cursor: _Cursor, monkeypatch: pytest.MonkeyPatch, red: set[tuple[int, int]], noted: str
) -> None:
    notes: list[str] = []
    monkeypatch.setattr(ex, "_note_room", lambda: notes.append("_note_room"))
    monkeypatch.setattr(ex, "_note_no_room", lambda: notes.append("_note_no_room"))
    _place(_capture_red_at(cursor, red))
    assert notes == [noted]


def test_the_cursor_rests_over_the_command_panel_before_hovering(cursor: _Cursor) -> None:
    _place(_capture_red_at(cursor, set()))
    assert not ex._layout().on_map(cursor.moves[0])


def test_nothing_on_the_cursor_is_not_an_accepted_spot(cursor: _Cursor) -> None:
    detail, point = _place(_capture_red_at(cursor, set(), drawn=False))
    assert (point, "on the cursor" in detail) == (None, True)


def test_a_red_spot_is_remembered_as_refused_ground(
    cursor: _Cursor, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = ex.ActionLedger()
    token = ex.bind_ledger(ledger)
    monkeypatch.setattr(ex, "_resolve_target_class", lambda _cls: (600, 500))
    try:
        _place(_capture_red_at(cursor, {_SPOTS[0]}))
        assert ex._near_refused(_SPOTS[0], (600, 500))
    finally:
        ex.unbind_ledger(token)


def test_a_spot_without_a_preview_is_not_remembered(
    cursor: _Cursor, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = ex.ActionLedger()
    token = ex.bind_ledger(ledger)
    monkeypatch.setattr(ex, "_resolve_target_class", lambda _cls: (600, 500))
    try:
        _place(_capture_red_at(cursor, set(_SPOTS), drawn=False))
        assert ledger.refused_ground == []
    finally:
        ex.unbind_ledger(token)


def test_refused_ground_is_forgotten_after_five_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [1000.0]
    monkeypatch.setattr(ex, "_now", lambda: clock[0])
    ledger = ex.ActionLedger()
    token = ex.bind_ledger(ledger)
    try:
        ledger.refused_ground.append(ex.RefusedGround((400, 400), clock[0]))
        clock[0] += 301.0
        assert not ex._near_refused((1000, 900), (600, 500))
    finally:
        ex.unbind_ledger(token)
