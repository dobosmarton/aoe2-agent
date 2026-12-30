"""The drawn screen: it must do what the game does with a key, a click and a building spot."""

from __future__ import annotations

import asyncio
import math
from random import Random
from typing import TYPE_CHECKING

import numpy as np
import pytest
from gameplay_agent import executor as ex
from gameplay_agent.hud_layout import hud_layout_for
from gameplay_agent.placement_preview import PreviewRegion, changed_share, red_share
from gameplay_agent.resource_ocr import (
    calibration_for,
    detect_idle_present,
    idle_badge_box,
    prepare_hud_pixels,
    read_resource_bar_pixels,
)
from gameplay_agent.screen import capture_native
from gameplay_agent.screen_sim import run
from gameplay_agent.screen_sim.album import Album
from gameplay_agent.screen_sim.blueprint import CASTLE
from gameplay_agent.screen_sim.desktop import LiveScene, use_desktop
from gameplay_agent.screen_sim.drawing import draw
from gameplay_agent.screen_sim.ground import Pixel, facing, on_ground, overlap, place_at
from gameplay_agent.screen_sim.play import Attempt, LateDetector
from gameplay_agent.screen_sim.scene import HEIGHT, WIDTH, Scene
from gameplay_agent.screen_sim.sprites import sprites
from gameplay_agent.screen_sim.village import (
    Stop,
    Villager,
    add_idle_villager,
    make_village,
)

if TYPE_CHECKING:
    from pathlib import Path

_FREE_GROUND = Pixel(1100, 1250)
_TOWN_CENTER = Pixel(WIDTH / 2, HEIGHT / 2)
_NO_WALK = Stop((0.0, 0.0), math.inf)


@pytest.fixture
def scene() -> Scene:
    return Scene(make_village(Random(1)))


@pytest.fixture
def scene_with_idle() -> Scene:
    village = make_village(Random(1))
    add_idle_villager(village, Random(1))
    return Scene(village)


def _click(scene: Scene, at: Pixel) -> None:
    scene.cursor = at
    scene.click()


def _hold_house(scene: Scene) -> None:
    """Put a house on the cursor, as a selected villager's menu does."""
    scene.selected = scene.village.villagers[0]
    scene.press("q")
    scene.press("q")


def _pixels(scene: Scene) -> np.ndarray:
    return np.asarray(draw(scene))


# ---------------------------------------------------------------------------
# The ground
# ---------------------------------------------------------------------------


def test_a_place_is_found_again_at_its_pixel() -> None:
    assert place_at(on_ground((3.0, -7.5))) == pytest.approx((3.0, -7.5))


@pytest.mark.parametrize(
    ("end", "expected"),
    [((1, -1), 0), ((1, 1), 4), ((-1, 1), 8), ((-1, -1), 12)],
    ids=["right", "to the viewer", "left", "away"],
)
def test_a_unit_looks_where_it_walks(end: tuple[float, float], expected: int) -> None:
    assert facing((0, 0), end) == expected


@pytest.mark.parametrize(("other", "shares"), [((2, 0), False), ((1, 1), True)])
def test_plots_side_by_side_share_no_ground(other: tuple[float, float], shares: bool) -> None:
    assert overlap((0, 0), 2, other, 2) is shares


# ---------------------------------------------------------------------------
# The villagers
# ---------------------------------------------------------------------------


def test_a_villager_walks_as_fast_as_in_the_recorded_game() -> None:
    to_the_right = Stop((10.0, -10.0), 0.0)
    walker = Villager("none", "m", (to_the_right,), (0.0, 0.0))
    walker.advance(1.0)
    assert 75 <= on_ground(walker.place).x <= 125  # Recorded: about 100 pixels a second.


def test_a_villager_makes_its_round_again_and_again() -> None:
    village = make_village(Random(2))
    miner = next(each for each in village.villagers if each.job == "gold")
    stops_seen = set[int]()
    for _ in range(600):
        miner.advance(0.1)
        stops_seen.add(miner.heading)
    assert stops_seen == {0, 1}


@pytest.mark.parametrize("seed", range(1, 6))
def test_every_picture_a_villager_needs_exists(seed: int) -> None:
    village = make_village(Random(seed))
    needed = set[str]()
    for _ in range(300):
        for villager in village.villagers:
            villager.advance(0.2)
            needed.add(villager.sprite)
    assert needed <= sprites().keys()


@pytest.mark.parametrize("seed", range(1, 6))
def test_nothing_shares_ground_but_the_trees_of_a_wood(seed: int) -> None:
    things = [thing for thing in make_village(Random(seed)).things if thing.tiles]
    pairs = [(one, other) for i, one in enumerate(things) for other in things[i + 1 :]]
    clashes = [
        (one.sprite, other.sprite)
        for one, other in pairs
        if overlap(one.place, one.tiles, other.place, other.tiles)
        and (one.name, other.name) != ("Oak Tree", "Oak Tree")
    ]
    assert clashes == []


# ---------------------------------------------------------------------------
# Keys and clicks
# ---------------------------------------------------------------------------


def test_the_town_center_key_selects_it_and_shows_it(scene: Scene) -> None:
    scene.camera = (9.0, 9.0)
    scene.press("h")
    assert (scene.selected, scene.camera) == (scene.village.town_center, (0.0, 0.0))


def test_the_idle_key_does_nothing_while_nobody_is_idle(scene: Scene) -> None:
    scene.press("h")
    scene.press(".")
    assert scene.selected == scene.village.town_center


def test_the_idle_key_selects_an_idle_villager(scene_with_idle: Scene) -> None:
    scene_with_idle.press(".")
    assert isinstance(scene_with_idle.selected, Villager) and scene_with_idle.selected.idle


def test_the_menu_key_trains_a_villager_while_the_town_center_is_selected(scene: Scene) -> None:
    scene.press("h")
    scene.press("q")
    assert (scene.villagers_queued, scene.menu) == (1, "none")


def test_a_click_selects_the_building_under_it(scene: Scene) -> None:
    scene.village.villagers = []
    _click(scene, _TOWN_CENTER)
    assert scene.selected == scene.village.town_center


@pytest.mark.parametrize(
    ("beside", "selected"),
    [(0, True), (24, True), (70, False)],
    ids=["on it", "close", "walked on"],
)
def test_a_click_misses_a_villager_that_walked_on(
    scene: Scene, beside: int, selected: bool
) -> None:
    spot = place_at(Pixel(_FREE_GROUND.x - WIDTH / 2, _FREE_GROUND.y - HEIGHT / 2))
    villager = Villager("wood", "m", (_NO_WALK,), spot, stays=math.inf)
    scene.village.villagers = [villager]
    _click(scene, Pixel(_FREE_GROUND.x + beside, _FREE_GROUND.y - 15))
    assert (scene.selected is villager) is selected


def test_a_click_on_a_panel_does_not_reach_the_map(scene: Scene) -> None:
    scene.press("h")
    _click(scene, Pixel(*hud_layout_for(WIDTH, HEIGHT).selection_panel_point))
    assert scene.selected == scene.village.town_center


# ---------------------------------------------------------------------------
# A house
# ---------------------------------------------------------------------------


def test_a_house_on_free_ground_is_paid_and_gets_its_builder(scene: Scene) -> None:
    builder = scene.village.villagers[0]
    before = scene.bank["wood"]
    _hold_house(scene)
    _click(scene, _FREE_GROUND)
    assert (len(scene.foundations), before - scene.bank["wood"], builder.job) == (1, 25, "build")


def test_a_house_on_taken_ground_is_refused(scene: Scene) -> None:
    before = scene.bank["wood"]
    _hold_house(scene)
    _click(scene, _TOWN_CENTER)
    assert (scene.foundations, scene.bank["wood"], scene.placing) == ([], before, True)


@pytest.mark.parametrize(
    ("at", "red"), [(_FREE_GROUND, False), (_TOWN_CENTER, True)], ids=["free", "taken"]
)
def test_the_agent_reads_the_house_on_the_cursor(scene: Scene, at: Pixel, red: bool) -> None:
    without = _pixels(scene)
    _hold_house(scene)
    scene.cursor = at
    shown = _pixels(scene)
    region = PreviewRegion.around((int(at.x), int(at.y)), 96, 48, (WIDTH, HEIGHT))
    rise = red_share(shown, region) - red_share(without, region)
    assert (rise > 0.001, changed_share(without, shown, region) > 0.08) == (red, True)


# ---------------------------------------------------------------------------
# A castle
# ---------------------------------------------------------------------------


def _with_castle_on_cursor() -> Scene:
    scene = Scene(make_village(Random(1)), CASTLE)
    scene.selected = scene.village.villagers[0]
    for key in ("w", "c"):
        scene.press(key)
    return scene


def test_the_military_menu_leads_to_a_castle_paid_with_stone() -> None:
    scene = _with_castle_on_cursor()
    _click(scene, _FREE_GROUND)
    assert (len(scene.foundations), scene.bank) == (1, {"wood": 2249, "stone": 260})


def test_the_economic_menu_has_no_castle() -> None:
    scene = Scene(make_village(Random(1)), CASTLE)
    scene.selected = scene.village.villagers[0]
    for key in ("q", "c"):
        scene.press(key)
    assert not scene.placing


def test_a_castle_needs_more_ground_than_a_house() -> None:
    castle = _with_castle_on_cursor()
    castle.village.things = [castle.village.town_center]
    house = Scene(castle.village)
    for scene in (castle, house):
        scene.cursor = scene.on_screen((-3.0, 0.0))  # The Town Center ends at -2.
    assert (castle.building_fits(), house.building_fits()) == (False, True)


# ---------------------------------------------------------------------------
# The screen
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stone", [910, 260, 65])
def test_the_agent_reads_a_number_put_together_from_the_games_digits(stone: int) -> None:
    scene = Scene(make_village(Random(1)))
    scene.bank["stone"] = stone
    calibration = calibration_for(WIDTH, HEIGHT)
    assert calibration is not None
    bar = prepare_hud_pixels(_pixels(scene), (WIDTH, HEIGHT))
    readings = read_resource_bar_pixels(bar, calibration, backend="template")
    assert readings["stone"] == stone


@pytest.mark.parametrize("idle", [False, True], ids=["nobody idle", "one idle"])
def test_the_agent_reads_the_idle_badge(scene: Scene, scene_with_idle: Scene, idle: bool) -> None:
    calibration = calibration_for(WIDTH, HEIGHT)
    assert calibration is not None
    badge = idle_badge_box(calibration, calibration.fields["population"])
    assert detect_idle_present(_pixels(scene_with_idle if idle else scene), badge) is idle


def test_the_agent_captures_the_drawn_screen(scene: Scene) -> None:
    with use_desktop(LiveScene(scene)):
        capture = capture_native()
    assert (capture.width, capture.height, len(capture.rgb)) == (WIDTH, HEIGHT, WIDTH * HEIGHT * 3)


def test_the_agents_keys_reach_the_scene_only(scene: Scene) -> None:
    with use_desktop(LiveScene(scene)):
        asyncio.run(ex.execute_action({"type": "press", "key": "h", "intent": "test"}))
    assert scene.selected == scene.village.town_center


def test_the_real_input_is_back_afterwards(scene: Scene) -> None:
    before = ex.pyautogui
    with use_desktop(LiveScene(scene)):
        pass
    assert ex.pyautogui is before


def test_each_input_is_shown_on_the_page(scene: Scene, tmp_path: Path) -> None:
    album = Album()
    with use_desktop(LiveScene(scene), album):
        ex.pyautogui.press("h")
        ex.pyautogui.click(1100, 1250)
    page = album.write(tmp_path, "a village").read_text()
    assert [line in page for line in ("1. Key h", "2. Click at 1100, 1250")] == [True, True]


# ---------------------------------------------------------------------------
# The measure
# ---------------------------------------------------------------------------


class _SeesNothing:
    def detect_fast(self, _screenshot: object) -> list[object]:
        return []


def test_the_detector_is_as_late_as_recorded() -> None:
    late = LateDetector(_SeesNothing(), (0.1, 0.2, 1.0), Random(1))
    delays = sorted(late._next_delay() for _ in range(2001))
    assert (delays[0] >= 0.1, delays[1000], delays[-1] <= 1.0) == (
        True,
        pytest.approx(0.2, abs=0.03),
        True,
    )


def _attempt(*, placed: bool, idle_villager: bool = False) -> Attempt:
    failure = "" if placed else "no builder: old view"
    return Attempt(1, idle_villager, placed, failure, 0, 2.0, (0.5, 2.5))


def test_the_summary_tells_how_the_builder_was_found() -> None:
    attempts = [_attempt(placed=True, idle_villager=True), _attempt(placed=False)]
    lines = run.summary(attempts)
    expected = [
        "50% of 2 orders brought the building",
        "  builder found with the key: 1 of 1",
        "  builder found with a click: 0 of 1",
        "  1 x no builder: old view",
        "views too old for a click: 50% of 4",
    ]
    assert [line for line in expected if line not in lines] == []
