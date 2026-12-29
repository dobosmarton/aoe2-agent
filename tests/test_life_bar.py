"""The life bar under the picture of the selection, on crops of 3024x1898 frames."""

from __future__ import annotations

import pytest
from gameplay_agent.life_bar import life_left

from tests.army_frames import panel


@pytest.mark.parametrize(
    ("crop", "life"),
    [("life_777_of_2100", 0.37), ("life_full", 1.0), ("life_78_of_5808", 0.0)],
    ids=["777/2100", "full", "78/5808"],
)
def test_the_life_bar_shows_the_share_of_life_left(crop: str, life: float) -> None:
    assert life_left(panel(crop)) == pytest.approx(life, abs=0.02)


def test_without_a_selection_there_is_no_life_bar() -> None:
    assert life_left(panel("nothing_selected")) is None
