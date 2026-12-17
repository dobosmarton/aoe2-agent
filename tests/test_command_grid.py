"""The command grid's answer to an army order, read on the probe's frames."""

from __future__ import annotations

import cv2
import pytest
from gameplay_agent.command_grid import CommandIcon, shows

from tests.army_frames import GRIDS, blank, grid

# The icons each probe state showed; every other icon must not be seen.
_SHOWN: dict[str, frozenset[CommandIcon]] = {
    "idle_group": frozenset({"patrol"}),
    "attack_armed": frozenset({"cancel"}),
    "ordered": frozenset({"patrol", "stop"}),
    "nothing_selected": frozenset(),
    "town_center": frozenset(),
    "one_militia": frozenset({"patrol"}),
}
_ICONS: tuple[CommandIcon, ...] = ("patrol", "stop", "cancel")


@pytest.mark.parametrize("state", GRIDS)
@pytest.mark.parametrize("icon", _ICONS)
def test_an_icon_is_seen_only_where_the_game_drew_it(state: str, icon: CommandIcon) -> None:
    assert shows(grid(state), icon) == (icon in _SHOWN[state])


@pytest.mark.parametrize("icon", _ICONS)
def test_a_black_frame_shows_nothing(icon: CommandIcon) -> None:
    assert not shows(blank(), icon)


def test_an_icon_is_seen_on_a_smaller_frame() -> None:
    small = cv2.resize(grid("ordered"), (2690, 1672), interpolation=cv2.INTER_AREA)
    assert shows(small, "stop")
