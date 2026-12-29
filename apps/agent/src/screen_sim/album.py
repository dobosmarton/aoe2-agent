"""A page that shows one order step by step, for a person to look at in a browser.

Each picture is the screen at the moment of an input. The boxes are what the agent had
found by then, so a box beside its villager shows how far the villager walked since.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from typing import TYPE_CHECKING, NamedTuple

from PIL import ImageDraw

from ..entity_snapshot import snapshot_entities
from ..executor import get_detected_entities
from .drawing import draw

if TYPE_CHECKING:
    from pathlib import Path

    from PIL import Image

    from .scene import Scene

_SIZE = (1512, 949)  # Half of the screen.
_VILLAGER = (255, 235, 60)
_OTHER = (120, 220, 255)
_CURSOR = (255, 60, 60)
_CURSOR_REACH = 26
_PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>{title}</title>
<style>
  body {{ margin: 2rem auto; max-width: 95rem; padding: 0 1rem; font: 1rem/1.5 system-ui; }}
  body {{ background: #14110d; color: #efe6d6; }}
  img {{ display: block; width: 100%; height: auto; }}
  figure {{ margin: 0 0 2.5rem; }}
  figcaption {{ padding: 0.5rem 0; }}
</style>
<h1>{title}</h1>
<p>Yellow: the villagers the agent found. Blue: everything else it found. Red: the cursor.</p>
{steps}
</html>
"""


class _Step(NamedTuple):
    what: str
    picture: Image.Image


@dataclass(frozen=True, slots=True)
class Album:
    """The inputs of one order, each with the screen it was given on."""

    steps: list[_Step] = field(default_factory=list)

    def add(self, what: str, scene: Scene) -> None:
        """Note an input that `scene` is about to get."""
        picture = draw(scene)
        pen = ImageDraw.Draw(picture)
        for entity in snapshot_entities(get_detected_entities()):
            if entity.bbox is not None:
                colour = _VILLAGER if entity.class_name == "villager" else _OTHER
                pen.rectangle(entity.bbox, outline=colour, width=4)
        x, y = scene.cursor
        pen.circle((x, y), _CURSOR_REACH, outline=_CURSOR, width=6)
        self.steps.append(_Step(what, picture.resize(_SIZE)))

    def write(self, folder: Path, title: str) -> Path:
        """Write the page and its pictures into `folder`; the path of the page."""
        folder.mkdir(parents=True, exist_ok=True)
        figures: list[str] = []
        for number, step in enumerate(self.steps, start=1):
            name = f"step_{number:02}.jpg"
            step.picture.save(folder / name, quality=85)
            what = escape(step.what)
            figures.append(
                f'<figure><figcaption>{number}. {what}</figcaption><img src="{name}" alt="{what}">'
                "</figure>"
            )
        page = folder / "index.html"
        page.write_text(_PAGE.format(title=escape(title), steps="\n".join(figures)))
        return page


__all__ = ["Album"]
