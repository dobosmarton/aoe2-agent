"""The score list: which players the game crosses out.

The crops hold the computer players' rows alone, cut from 3024x1898 frames of a game
against the Standard AI.
"""

from __future__ import annotations

import numpy as np
import pytest
from gameplay_agent import executor as ex
from gameplay_agent.players import MineSquare, PlayerGroup, Surroundings
from gameplay_agent.score_list import players_out
from PIL import Image

from tests.army_frames import panel

_OUT = frozenset({"yellow", "red", "green"})
_BASE = PlayerGroup("blue", (2800, 1700), 900, (0.8, 0.4))
_RED = PlayerGroup("red", (2600, 1750), 200, (0.3, 0.4))
_CYAN = PlayerGroup("cyan", (2700, 1800), 230, (0.4, 0.8))


@pytest.mark.parametrize(
    ("crop", "out"), [("three_out", _OUT), ("all_playing", frozenset())], ids=["3 out", "none out"]
)
def test_the_crossed_out_players_are_out(crop: str, out: frozenset[str]) -> None:
    assert players_out(panel(crop)) == out


def test_the_list_is_read_on_a_smaller_frame() -> None:
    small = Image.fromarray(panel("three_out")).resize((2016, 1265), Image.Resampling.LANCZOS)
    assert players_out(np.asarray(small)) == _OUT


def _observe(ledger: ex.ActionLedger, out: frozenset[str], times: int) -> None:
    for _ in range(times):
        ledger.observe_players_out(out)
    ledger.observe_minimap((_BASE, _RED, _CYAN), ex._now())


@pytest.mark.parametrize(
    ("times", "left"), [(2, {"red", "cyan"}), (3, {"cyan"})], ids=["2 readings", "3 readings"]
)
def test_a_player_that_is_out_is_no_target_any_more(
    ledger: ex.ActionLedger, times: int, left: set[str]
) -> None:
    _observe(ledger, frozenset({"red"}), times)
    assert {enemy.color for enemy in ex.minimap_enemies()} == left


def test_a_player_that_is_out_stays_out(ledger: ex.ActionLedger) -> None:
    _observe(ledger, frozenset({"red"}), 3)
    _observe(ledger, frozenset(), 3)
    assert ledger.players_out == {"red"}


def test_the_squares_of_a_player_that_is_out_make_no_mine_dangerous(
    ledger: ex.ActionLedger,
) -> None:
    _observe(ledger, frozenset({"red"}), 3)
    mine = MineSquare("gold", (2600, 1750), (0.3, 0.42), 20)
    now = ex._now()
    for second in range(30):
        ledger.observe_surroundings(Surroundings((_RED,), (mine,)), now + second)
    assert [known.safe for known in ledger.base_watch.mines(())] == [True]
