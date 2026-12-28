"""A building's whole footprint, not just its centre, must land on clear ground."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gameplay_agent.executor as ex
import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

_TC_BOX = (1300.0, 700.0, 1700.0, 1000.0)  # 400 px wide: a 4-tile Town Center.


@pytest.fixture(autouse=True)
def _clear_entities() -> Iterator[None]:
    yield
    ex.clear_detected_entities()


def _box(cls: str, box: tuple[float, float, float, float]) -> dict[str, object]:
    x0, y0, x1, y1 = box
    return {"class": cls, "id": cls, "bbox": box, "center": ((x0 + x1) / 2, (y0 + y1) / 2)}


def _with_town_center(*others: dict[str, object]) -> None:
    ex.set_detected_entities([_box("town_center", _TC_BOX), *others])


def test_a_farm_is_three_quarters_of_the_town_center_wide() -> None:
    _with_town_center()
    assert ex._footprint("farm") == ex._Footprint(150.0, 75.0, ex.PreviewKind.OUTLINE)


def test_a_clear_centre_next_to_a_mill_is_blocked_for_a_farm() -> None:
    _with_town_center(_box("mill", (2000.0, 800.0, 2150.0, 900.0)))
    assert ex._footprint_blocked((1900, 850), ex._footprint("farm"))


def test_the_same_spot_is_clear_for_a_point() -> None:
    _with_town_center(_box("mill", (2000.0, 800.0, 2150.0, 900.0)))
    assert ex._clutter_score((1900, 850)) < ex._BLOCKED_CLUTTER


def test_villagers_do_not_block_a_footprint() -> None:
    _with_town_center(_box("villager", (1880.0, 820.0, 1920.0, 880.0)))
    assert not ex._footprint_blocked((1900, 850), ex._footprint("farm"))


def test_a_blocked_footprint_ranks_below_a_clear_one() -> None:
    _with_town_center(_box("mill", (2000.0, 800.0, 2150.0, 900.0)))
    farm = ex._footprint("farm")
    first = ex._open_ground_candidates((1500, 850), footprint=farm)[0]
    assert not ex._footprint_blocked(first, farm)


def test_a_farm_placement_avoids_the_town_center() -> None:
    _with_town_center()
    point = ex.default_build_placement("a")  # Farm, in the economic menu.
    assert point is not None
    assert not ex._footprint_blocked(point, ex._footprint("farm"))


def test_a_crowded_ring_falls_back_to_clear_ground_elsewhere_in_view() -> None:
    width, height = ex._window_size()
    crowded = _box("farm", (0.0, 0.0, width * 0.75, float(height)))  # Every ring point.
    _with_town_center(crowded)
    point = ex.default_build_placement("q")
    assert point is not None
    assert not ex._footprint_blocked(point, ex._footprint("house"))


def test_no_clear_ground_in_view_means_no_placement() -> None:
    width, height = ex._window_size()
    _with_town_center(_box("tree", (0.0, 0.0, float(width), float(height))))
    assert ex.default_build_placement("a") is None


def test_the_strip_the_bottom_panel_covers_is_not_map() -> None:
    # Live, a farm was "placed" 248 px above the bottom edge: on the selection panel.
    _width, height = ex._window_size()
    assert not ex._layout().on_map((1206, height - 248))


def test_ring_candidates_keep_the_footprint_above_the_bottom_panel() -> None:
    _with_town_center()
    farm = ex._footprint("farm")
    _width, height = ex._window_size()
    candidates = ex._open_ground_candidates((1500, height - 500), footprint=farm)
    assert candidates
    assert all(ex._footprint_on_map(point, farm, ex._layout()) for point in candidates)


def test_a_footprint_reaching_under_a_panel_is_not_on_the_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ex, "_window_size", lambda: (3024, 1898))
    # Centred on the map just above the selection panel, which starts at y 1594.
    assert not ex._footprint_on_map((700, 1560), ex._Footprint(100, 50), ex._layout())


def test_the_cursor_rests_on_a_panel_where_no_preview_is_drawn() -> None:
    assert not ex._layout().on_map(ex._layout().selection_panel_point)


def test_a_search_for_free_ground_asks_for_the_window_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Asked for each of 800 points, it stopped the agent for 11 s per building."""
    asked: list[int] = []

    def window_size() -> tuple[int, int]:
        asked.append(1)
        return (3024, 1898)

    monkeypatch.setattr(ex, "_window_size", window_size)
    ex._free_ground((1500, 900), ex._Footprint(110, 75))
    assert len(asked) == 1
