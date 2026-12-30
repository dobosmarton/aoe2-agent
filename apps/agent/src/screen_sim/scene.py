"""The game as far as one building order goes: what each key and each click does.

Only the player's side of the screen is here: the view, the selection, the build menu and
the building on the cursor. Everything a key or a click does is what the game does with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..hud_layout import REFERENCE_HEIGHT, REFERENCE_WIDTH, hud_layout_for
from .blueprint import HOUSE, MENU_BY_KEY
from .ground import Pixel, Place, on_ground, place_at
from .sprites import sprites
from .village import Stop, Thing, Village, Villager

if TYPE_CHECKING:
    from .blueprint import Blueprint, Menu, Stock
    from .sprites import Picture

WIDTH, HEIGHT = REFERENCE_WIDTH, REFERENCE_HEIGHT
_MIDDLE = Pixel(WIDTH / 2, HEIGHT / 2)

_TOWN_CENTER_KEY = "h"
_IDLE_KEY = "."
_TRAIN_KEY = "q"
# A click this many pixels beside a villager still selects it. How far the game goes is not
# known; this is generous, so a miss here is a miss there.
_NEAR = 8
_BUILDS_FOR = 1000.0
_FRAMES_PER_SECOND = 12


def _full_bank() -> dict[Stock, int]:
    return {"wood": 2249, "stone": 910}


@dataclass(slots=True)
class Scene:
    """The village on the screen, and what the player did with it."""

    village: Village
    ordered: Blueprint = HOUSE  # The building the menus lead to.
    camera: Place = (0.0, 0.0)  # The place in the middle of the screen.
    cursor: Pixel = _MIDDLE
    selected: Thing | Villager | None = None
    menu: Menu = "none"
    placing: bool = False
    clock: float = 0.0
    bank: dict[Stock, int] = field(default_factory=_full_bank)
    foundations: list[Thing] = field(default_factory=list)
    villagers_queued: int = 0

    @property
    def idle_count(self) -> int:
        return sum(villager.idle for villager in self.village.villagers)

    def advance(self, seconds: float) -> None:
        self.clock += seconds
        for villager in self.village.villagers:
            villager.advance(seconds)

    def press(self, key: str) -> None:
        if key == _TOWN_CENTER_KEY:
            self._select(self.village.town_center)
            self.camera = self.village.town_center.place
        elif key == _IDLE_KEY:
            self._select_idle()
        elif isinstance(self.selected, Villager):
            self._press_on_villager(key)
        elif self.selected == self.village.town_center and key == _TRAIN_KEY:
            self.villagers_queued += 1

    def click(self) -> None:
        """Click where the cursor is."""
        if not hud_layout_for(WIDTH, HEIGHT).on_map(self.cursor):
            return
        if self.placing:
            self._place_building()
        else:
            self._select(self._under_cursor())

    def on_screen(self, place: Place) -> Pixel:
        ground, middle = on_ground(place), on_ground(self.camera)
        return Pixel(ground.x - middle.x + WIDTH / 2, ground.y - middle.y + HEIGHT / 2)

    def building_place(self) -> Place:
        """Where the building on the cursor would stand: the game keeps to whole tiles."""
        middle = on_ground(self.camera)
        a, b = place_at(
            Pixel(
                self.cursor.x - WIDTH / 2 + middle.x,
                self.cursor.y - HEIGHT / 2 + middle.y,
            )
        )
        return (round(a), round(b))

    def building_fits(self) -> bool:
        return self.village.is_free(self.building_place(), self.ordered.tiles)

    def picture_of(self, each: Thing | Villager) -> Picture:
        """How `each` looks now."""
        frames = sprites()[each.sprite]
        still = isinstance(each, Villager) and not each.moves
        return frames[0 if still else int(self.clock * _FRAMES_PER_SECOND) % len(frames)]

    def _select(self, chosen: Thing | Villager | None) -> None:
        self.selected, self.menu, self.placing = chosen, "none", False

    def _select_idle(self) -> None:
        """The key does nothing while nobody is idle: the selection stays as it was."""
        idle = next((each for each in self.village.villagers if each.idle), None)
        if idle is not None:
            self._select(idle)
            self.camera = idle.place

    def _press_on_villager(self, key: str) -> None:
        if self.menu == "none":
            self.menu = MENU_BY_KEY.get(key, "none")
        elif self.menu == self.ordered.menu and key == self.ordered.key:
            self.placing = True

    def _under_cursor(self) -> Thing | Villager | None:
        """What a click selects: what stands in front, else a villager close by, else a field."""
        standing: list[Thing | Villager] = [
            *(thing for thing in self.village.things if thing.name and not thing.flat),
            *self.village.villagers,
        ]
        fields = [thing for thing in self.village.things if thing.flat]
        return (
            max(filter(self._is_hit, standing), key=lambda each: sum(each.place), default=None)
            or next(filter(self._is_near, self.village.villagers), None)
            or next(filter(self._is_hit, fields), None)
        )

    def _is_hit(self, each: Thing | Villager) -> bool:
        return self.picture_of(each).covers(*self._cursor_from(each.place))

    def _is_near(self, villager: Villager) -> bool:
        return self.picture_of(villager).surrounds(*self._cursor_from(villager.place), _NEAR)

    def _cursor_from(self, place: Place) -> Pixel:
        at = self.on_screen(place)
        return Pixel(self.cursor.x - at.x, self.cursor.y - at.y)

    def _place_building(self) -> None:
        """Lay the foundation and send the selected villager to it, unless the ground is taken."""
        if not self.building_fits() or not isinstance(self.selected, Villager):
            return
        place, tiles = self.building_place(), self.ordered.tiles
        foundation = Thing("house_site_0", self.ordered.name, place, tiles)
        self.village.things.append(foundation)
        self.foundations.append(foundation)
        self.bank[self.ordered.paid_with] -= self.ordered.price
        beside = (place[0] + tiles / 2 + 0.3, place[1])
        self.selected.send_to(Stop(beside, _BUILDS_FOR, "build", 10), "build")
        self.placing, self.menu = False, "none"


__all__ = ["HEIGHT", "WIDTH", "Scene"]
