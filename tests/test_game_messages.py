"""The game's attack warning, as OCR reads it off the frame."""

from __future__ import annotations

import pytest
from gameplay_agent import game_messages
from gameplay_agent.resource_ocr import TextPiece

from tests.army_frames import blank


@pytest.mark.parametrize(
    ("lines", "warned"),
    [
        (["--Villager Created--", "--Warning: You are being attacked by"], True),
        (["--Warning:You are Deing attackea Dy"], True),
        (["--Villager Created--"], False),
        (["Click to attack this area."], False),
        ([], False),
    ],
    ids=["warning", "misread letters", "another message", "a hint", "nothing"],
)
def test_the_warning_is_told_from_other_text(
    monkeypatch: pytest.MonkeyPatch, lines: list[str], warned: bool
) -> None:
    pieces = [TextPiece((0, 0, 1, 1), line) for line in lines]
    monkeypatch.setattr(game_messages, "read_text_lines", lambda _crop: pieces)
    assert game_messages.attack_warned(blank()) is warned
