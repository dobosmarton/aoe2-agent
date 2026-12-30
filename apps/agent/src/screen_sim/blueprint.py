"""The buildings an order on the drawn screen can ask for, and what the game asks for them."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Mapping

Menu: TypeAlias = Literal["none", "economic", "military"]
Stock: TypeAlias = Literal["wood", "stone"]

MENU_BY_KEY: Mapping[str, Menu] = MappingProxyType({"q": "economic", "w": "military"})


@dataclass(frozen=True, slots=True)
class Blueprint:
    name: str  # What the selection panel calls it.
    age: str
    menu: Menu
    key: str
    paid_with: Stock
    price: int
    tiles: int  # The edge of its plot.
    sprite: str

    @property
    def action_id(self) -> str:
        """The agent's action that builds it."""
        return f"build_{self.name.lower()}"


HOUSE = Blueprint("House", "Feudal Age", "economic", "q", "wood", 25, 2, "house_0")
# The sheet has no castle. The Town Center takes as much ground, and on the cursor the
# agent only reads whether the building is red.
CASTLE = Blueprint("Castle", "Castle Age", "military", "c", "stone", 650, 4, "town_center")
BLUEPRINTS: Mapping[str, Blueprint] = MappingProxyType({"house": HOUSE, "castle": CASTLE})

__all__ = ["BLUEPRINTS", "CASTLE", "HOUSE", "MENU_BY_KEY", "Blueprint", "Menu", "Stock"]
