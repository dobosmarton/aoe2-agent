"""Validated boundaries for the first supported screen-control game setup."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .policy.civilization import CIVILIZATION_NAMES

# The players a game can have.
_FEWEST_PLAYERS = 2
_MOST_PLAYERS = 8

if TYPE_CHECKING:
    from pathlib import Path

    from .window import Platform as RunningPlatform

Relationship = Literal["own", "ally", "enemy"]
PlayerColor = Literal["blue", "red", "green", "yellow", "cyan", "purple", "gray", "orange"]
Platform = Literal["windows", "macos"]
Modifier = Literal["ctrl", "command", "option", "shift"]

# The game area's height on each supported setup. The Mac game runs full screen on a
# 3024x1964 Retina panel and leaves 66 pixels under the menu bar.
CAPTURE_HEIGHT: dict[Platform, int] = {"windows": 1672, "macos": 1898}
# Zoom steps go in from full zoom-out; the probe tried up to this many.
MAX_ZOOM_STEPS = 30


class PlayerSlot(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    number: int = Field(ge=1, le=8)
    name: str = Field(min_length=1)
    color: PlayerColor
    team: int = Field(ge=1)
    relationship: Relationship


class GameProfile(BaseModel):
    """One roster and HUD/hotkey setup; no implied team from a unit's color."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    # The player's civilization, as the aoe2techtree data names it ("Magyars").
    civilization: str
    # Recorded for comparison only: the screen reader can't recognize a map. The
    # detector works best on grassland, so a mostly green map plays best.
    map_name: str = Field(min_length=1)
    resources: Literal["standard"]
    population_limit: Literal[200]
    locked_teams: Literal[True]
    language: Literal["en"]
    platform: Platform = "windows"
    capture_width: Literal[3024]
    capture_height: Literal[1672, 1898]
    # macOS only. The game may bind Cmd where Windows uses Ctrl; this maps the
    # catalog's modifiers to the keys the Mac game expects.
    modifier_map: dict[Modifier, Modifier] = Field(default_factory=dict)
    # macOS only. Steps in from full zoom-out, giving the same zoom every game.
    zoom_steps: int = Field(default=0, ge=0, le=MAX_ZOOM_STEPS)
    # The mouse button that gives units orders. Right on Windows; the Mac game
    # can give them with the left button, and then its right button deselects.
    command_button: Literal["right", "left"] = "right"
    ui_scale: float = Field(gt=0)
    hotkey_profile: str = Field(min_length=1)
    game_data_version: str = Field(min_length=1)
    players: tuple[PlayerSlot, ...]
    roster_verified: bool = False
    hotkeys_verified: bool = False
    ownership_verified: bool = False

    @field_validator("civilization")
    @classmethod
    def validate_civilization(cls, name: str) -> str:
        if name not in CIVILIZATION_NAMES:
            raise ValueError(f"unknown civilization {name!r}")
        return name

    @model_validator(mode="after")
    def validate_platform(self) -> GameProfile:
        expected = CAPTURE_HEIGHT[self.platform]
        if self.capture_height != expected:
            raise ValueError(
                f"a {self.platform} game area is {expected} pixels high, not {self.capture_height}"
            )
        if self.platform != "macos" and (self.modifier_map or self.zoom_steps):
            raise ValueError("modifier_map and zoom_steps apply only to the macOS game")
        return self

    @model_validator(mode="after")
    def validate_roster(self) -> GameProfile:
        if not _FEWEST_PLAYERS <= len(self.players) <= _MOST_PLAYERS:
            raise ValueError(
                f"the roster must contain {_FEWEST_PLAYERS} to {_MOST_PLAYERS} player slots"
            )
        if {player.number for player in self.players} != set(range(1, len(self.players) + 1)):
            raise ValueError("the roster must record each player number once")
        if len({player.color for player in self.players}) != len(self.players):
            raise ValueError("the roster must record each color once")
        relationships = [player.relationship for player in self.players]
        if relationships.count("own") != 1:
            raise ValueError("the roster must identify exactly one controlled player")
        if "enemy" not in relationships:
            raise ValueError("the roster must identify at least one enemy")
        own = next(player for player in self.players if player.relationship == "own")
        if own.number != 1 or own.color != "blue":
            raise ValueError("the controlled first-profile player must be blue player 1")
        if any(
            (player.team == own.team) != (player.relationship != "enemy") for player in self.players
        ):
            raise ValueError("locked-team relationships contradict recorded team numbers")
        return self


def load_profile(path: Path) -> GameProfile:
    """Parse one explicitly supplied, recorded lobby/profile file."""
    return GameProfile.model_validate_json(path.read_text(encoding="utf-8"))


def platform_problem(profile: GameProfile | None, platform: RunningPlatform) -> str | None:
    """Why `profile` can't drive the game on `platform`, or None when it can.

    The Mac game needs its profile. Without one, the agent orders with the right
    mouse button, which deselects in a game that orders with the left, and keeps
    the camera fully zoomed out.
    """
    if platform == "none":
        return None
    if profile is None:
        if platform == "macos":
            return "no game profile is set, and the Mac game needs one (AOE2_GAME_PROFILE)"
        return None
    if profile.platform != platform:
        return f"the game profile is for {profile.platform}, but the game runs on {platform}"
    return None


def recording_qualification(profile: GameProfile | None) -> tuple[str, ...]:
    """Missing declarations that make a screen-controlled run comparable."""
    if profile is None:
        return ("profile",)
    checks = (
        ("roster", profile.roster_verified),
        ("hotkeys", profile.hotkeys_verified),
        ("ownership_colors", profile.ownership_verified),
    )
    return tuple(name for name, verified in checks if not verified)


__all__ = [
    "CAPTURE_HEIGHT",
    "GameProfile",
    "PlayerSlot",
    "load_profile",
    "platform_problem",
    "recording_qualification",
]
