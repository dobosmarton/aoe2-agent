"""Local, LLM-free resource-bar reader.

Reads ``food / wood / gold / stone / population`` (+ ``age``, best-effort) from an
AoE2:DE screenshot **without** calling an LLM — the strategist's source of truth
for the HUD, which replaced Claude vision. The output dict uses the same keys as
``StrategistProvider``'s ``ResourceReadings`` and scores directly against
``gameplay_agent.strategist_eval.evaluate_resource_readings``.

Backends (``read_resource_bar(..., backend=...)``)
--------------------------------------------------
- ``"rapidocr"`` (configured text/fallback backend): PaddleOCR models on
  onnxruntime — pip-only, no system binary. Exact-resolution digit templates
  run first in the live HUD path; RapidOCR handles unresolved fields and age.
- ``"template"``: OpenCV NCC against per-digit glyph crops; needs only ``opencv``
  plus per-resolution templates. Useful with no OCR engine, and as a
  lone-single-digit fallback for the engine backends.
- ``"tesseract"`` (optional): ``pytesseract`` digit-whitelist OCR; needs the
  Tesseract binary.

Field geometry is resolution-specific and supplied two ways, in precedence order:
``autodetect_calibration`` localizes the bar from the live frame at runtime
(resolution-independent, no assets needed), and a hand-tuned
``resource_ocr_assets/calibration.<W>x<H>.yaml`` overrides it when present (see
``resource_ocr_assets/README.md``). Geometry is data, never hardcoded.

On-screen field order is Wood → Food → Gold → Stone → Population
(``prompts/strategist.md``), which differs from the ResourceReadings field order.

Run ``python -m gameplay_agent.resource_ocr --selftest`` to verify the OCR
machinery with synthesized digits (no real screenshots needed).
"""

from __future__ import annotations

import difflib
import functools
import io
import statistics
import threading
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NamedTuple, NotRequired, TypedDict, cast

import numpy as np
from PIL import Image

from .policy.catalog import SPECS, UNIQUE_UNIT

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from PIL import ImageFont
    from rapidocr_onnxruntime import RapidOCR

    from .entity_utils import ResourceKind

    # RapidOCR.__call__ is untyped; this is the structural shape we consume.
    _OcrLine = tuple[Sequence[Sequence[float]], str, float]  # (quad, text, score)
    _OcrResult = list[_OcrLine]

# On-screen left-to-right order of the four resource counters + population.
RESOURCE_FIELDS: tuple[str, ...] = ("wood", "food", "gold", "stone")
POP_FIELD = "population"
WORKER_FIELDS = ("wood_workers", "food_workers", "gold_workers", "stone_workers")

# Idle-villager PRESENCE (not count). The idle badge sits on the resource row just
# right of population; its disc glows bright yellow when villagers are idle and is
# grey when none are, which colour saturation separates: on the 812 frames of games
# 13 and 14, the disc measured under 5 or over 75, so 25 sits in a wide dead zone.
# Each calibration measures the disc as its `idle_badge` field. Only a calibration
# found at runtime falls back to the strip just right of the population number, and
# that strip catches the yellow flash of a capped population: in game 14 it read 37
# grey badges as idle, and each sent the "select idle" key to nobody.
_IDLE_SAT_THRESHOLD = 25.0
_IDLE_BADGE_WIDTH_SHARE = 0.7  # of the population field width, starting at its right edge
_IDLE_BADGE_Y_PAD = 6
# Idle-villager COUNT (read_idle_count). The badge's corner digit(s) are the HUD
# digit font — white strokes with a black outline — at a fixed offset right of the
# population field's LEFT edge (pop.x1 shifts with the number's width; pop.x0 is
# stable HUD geometry). Window bounds are in pop-field-height units, sized to
# cover the digit area while excluding the pop number (left) and the age emblem's
# white Roman numerals (right). Measured on the real fixtures: digit strokes have
# min(R,G,B) ≥ ~200 on all HUD skins; the yellow badge fill fails the blue
# channel, grey disc/stone stay ≤ ~170 — 185 splits them. Correct NCC matches
# score 0.62 to 0.80 against the bank, wrong shapes ≤ 0.44 — 0.45 floor.
_IDLE_COUNT_X_LO = 3.5
_IDLE_COUNT_X_HI = 6.8
_IDLE_COUNT_Y_HI = 1.8
_IDLE_WHITE_THR = 185
_IDLE_COUNT_MIN_NCC = 0.45
_WORKFORCE_COUNT_MIN_NCC = 0.38
# Digit-candidate component filter, in pop-field-height fractions (glyphs are
# roughly one pop-row tall; anything squatter/taller/wider is disc edge or noise).
_IDLE_DIGIT_MIN_H_FRAC = 0.45
_IDLE_DIGIT_MAX_H_FRAC = 1.3
_IDLE_DIGIT_MAX_W_FRAC = 1.2
_IDLE_DIGIT_MIN_AREA = 12  # px; drops anti-aliasing specks
_HUD_DIGITS_DIR = Path(__file__).parent / "resource_ocr_assets" / "templates" / "hud_digits"
# Canonical glyph size every segmented digit / template is resized to before NCC.
_GLYPH_HW: tuple[int, int] = (28, 20)

Backend = Literal["template", "tesseract", "rapidocr"]


class ResourceReadings(TypedDict, total=False):
    """One frame's cleaned HUD readings — a key is present only when read."""

    food: int
    wood: int
    gold: int
    stone: int
    population: str
    age: str
    idle_present: bool
    idle_count: int
    wood_workers: int
    food_workers: int
    gold_workers: int
    stone_workers: int
    villagers: int


# Per-field character sets — used as the Tesseract whitelist and to filter the
# RapidOCR output (which has no whitelist option).
_DIGITS = "0123456789"
_DIGITS_SLASH = "0123456789/"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz "


def _filter_charset(text: str, charset: str) -> str:
    return "".join(c for c in text if c in charset)


# ---------------------------------------------------------------------------
# Calibration (resolution-specific; loaded from YAML, never hardcoded)
# ---------------------------------------------------------------------------


@dataclass
class FieldBox:
    """Pixel box (inclusive-exclusive) of one reading in the full screenshot."""

    x0: int
    y0: int
    x1: int
    y1: int

    def crop(self, img: np.ndarray) -> np.ndarray:
        return cast("np.ndarray", img[self.y0 : self.y1, self.x0 : self.x1])


class _CalibrationData(TypedDict):
    """Shape of a calibration YAML — the boundary type for ``yaml.safe_load``."""

    width: int
    height: int
    fields: dict[str, list[int]]
    template_dir: NotRequired[str]
    count_white_threshold: NotRequired[int]
    count_template_dir: NotRequired[str]


@dataclass
class Calibration:
    """Where each reading sits, for a single capture resolution.

    `fields` maps a field name (wood/food/gold/stone/population, optionally age)
    to its FieldBox. `template_dir` holds `0.png`..`9.png` and `slash.png`
    glyph crops taken from a real screenshot at this resolution.
    """

    width: int
    height: int
    fields: dict[str, FieldBox]
    template_dir: Path
    # Brightness a pixel needs, in every channel, to count as part of a small HUD
    # count (workers, villagers). The Mac draws the thin strokes of these digits
    # dimmer, so a "0" broke into two "1"s at the VM's level.
    count_white_threshold: int = _IDLE_WHITE_THR
    # Extra small-count digit samples for this resolution, added to the shared HUD
    # digit bank. The Mac draws a 9 the shared bank took for a 0 (29 read as 20).
    count_template_dir: Path | None = None

    def field_rects(self) -> dict[str, tuple[int, int, int, int]]:
        """Per-field ``(x0, y0, x1, y1)`` rectangles in screenshot pixels.

        A plain-tuple view of ``fields`` so callers (e.g. the debug overlay) can
        draw the reading regions without importing ``FieldBox``.
        """
        return {name: (box.x0, box.y0, box.x1, box.y1) for name, box in self.fields.items()}

    @classmethod
    def from_yaml(cls, path: str | Path) -> Calibration:
        import yaml

        path = Path(path)
        data = cast("_CalibrationData", yaml.safe_load(path.read_text()))
        fields = {
            name: FieldBox(int(box[0]), int(box[1]), int(box[2]), int(box[3]))
            for name, box in data["fields"].items()
        }
        tdir = Path(data.get("template_dir", "templates"))
        if not tdir.is_absolute():
            tdir = path.parent / tdir
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fields=fields,
            template_dir=tdir,
            count_white_threshold=int(data.get("count_white_threshold", _IDLE_WHITE_THR)),
            count_template_dir=(
                path.parent / data["count_template_dir"] if "count_template_dir" in data else None
            ),
        )


ASSETS_DIR = Path(__file__).parent / "resource_ocr_assets"


def calibration_for(width: int, height: int) -> Calibration | None:
    """Load the calibration matching a capture resolution, or None if absent.

    Lets callers (e.g. the strategist) auto-select the right per-resolution
    calibration from ``resource_ocr_assets/calibration.<W>x<H>.yaml``.
    """
    path = ASSETS_DIR / f"calibration.{width}x{height}.yaml"
    return Calibration.from_yaml(path) if path.exists() else None


# ---------------------------------------------------------------------------
# Image helpers (kept dependency-light; cv2 imported lazily so import works
# even where OpenCV is absent — only the template backend needs it)
# ---------------------------------------------------------------------------


def decode_rgb_pixels(screenshot_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes to an RGB uint8 array (RapidOCR detection input)."""
    img = Image.open(io.BytesIO(screenshot_bytes)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class HudPixels:
    """One prepared HUD crop with the original capture's geometry."""

    rgb: np.ndarray
    gray: np.ndarray
    width: int
    height: int


def prepare_hud_pixels(rgb: np.ndarray, full_size: tuple[int, int]) -> HudPixels:
    """Convert the small top band to grayscale once per reading pass."""
    import cv2

    width, height = full_size
    band = rgb[: min(len(rgb), 300), :width].view()
    band.setflags(write=False)
    gray = cast("np.ndarray", cv2.cvtColor(band, cv2.COLOR_RGB2GRAY))
    gray.setflags(write=False)
    return HudPixels(band, gray, width, height)


def _binarize_digits(gray: np.ndarray) -> np.ndarray:
    """Threshold so digits are white (255) on black (0).

    AoE2 resource numbers are light glyphs on a dark bar. We Otsu-threshold and,
    if the result came out mostly white (dark text on light), invert so the
    foreground is always the digits.
    """
    import cv2

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() > 127:  # foreground should be the minority (the digits)
        binary = cv2.bitwise_not(binary)
    return binary


def _normalize_glyph(glyph: np.ndarray) -> np.ndarray:
    """Tight-crop the foreground, then aspect-preserving-resize into _GLYPH_HW.

    Aspect preservation keeps '1' narrow and '0' round; plain stretching to a
    fixed box destroys that, which is exactly the cue NCC needs to separate
    digits on a fixed font. Applied identically to templates and candidates.
    """
    import cv2

    g = glyph if glyph.dtype == np.uint8 else cast("np.ndarray", glyph.astype(np.uint8))
    ys, xs = np.where(g > 0)
    if ys.size == 0:
        return np.zeros(_GLYPH_HW, dtype=np.uint8)
    ymin, ymax = cast("int", ys.min()), cast("int", ys.max())
    xmin, xmax = cast("int", xs.min()), cast("int", xs.max())
    g = cast("np.ndarray", g[ymin : ymax + 1, xmin : xmax + 1])
    out_h, out_w = _GLYPH_HW
    h, w = cast("tuple[int, int]", g.shape)
    scale = min(out_h / h, out_w / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros(_GLYPH_HW, dtype=np.uint8)
    y0, x0 = (out_h - nh) // 2, (out_w - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
    return out


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation of two equal-size arrays."""
    af = cast("np.ndarray", a.astype(np.float32).ravel())
    bf = cast("np.ndarray", b.astype(np.float32).ravel())
    af -= cast("float", af.mean())
    bf -= cast("float", bf.mean())
    denom = cast("float", np.linalg.norm(af)) * cast("float", np.linalg.norm(bf))
    if denom == 0.0:
        return 0.0
    return cast("float", np.dot(af, bf)) / denom


# ---------------------------------------------------------------------------
# Template backend
# ---------------------------------------------------------------------------


TemplateBank = dict[str, tuple[np.ndarray, ...]]


def _load_glyph(path: Path) -> np.ndarray:
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    # Fixed polarity, NOT _binarize_digits: templates are saved white-on-black
    # by the harvest scripts, and Otsu's minority-foreground auto-invert FLIPS
    # a tight crop whose glyph fills most of its own image (8 of 11 digits at
    # 3024x1672 loaded inverted and everything classified as '3'/'7').
    return _normalize_glyph(np.where(gray > 127, 255, 0).astype(np.uint8))


@functools.cache
def load_templates(template_dir: Path, *, include_slash: bool) -> TemplateBank:
    """Load digit (+ optional slash) glyph templates, binarized and resized.

    `<name>.png` is required for each character; extra samples `<name>_<n>.png`
    join it, and a glyph is read as the character of its best-matching sample.
    Loaded once per directory: re-reading the Mac's 108 samples on every frame
    took the bar read from 39 ms to 526 ms under game load.
    """
    chars = [str(d) for d in range(10)]
    paths = {c: template_dir / f"{c}.png" for c in chars}
    if include_slash:
        paths["/"] = template_dir / "slash.png"
    templates: TemplateBank = {}
    for char, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"missing glyph template: {p}")
        extra = sorted(template_dir.glob(f"{p.stem}_*.png"))
        templates[char] = tuple(_load_glyph(sample) for sample in (p, *extra))
    return templates


# Only a "1" is this narrow in the HUD's small digits: width over height measured
# 0.38 for the Mac's 1 and 0.57-0.69 for every other digit. Stretched to template
# size a lone 1 matched 4 (0.64) better than 1 (0.54) live, and 11 read as 40.
_NARROW_ONE_ASPECT = 0.45


def _segment_components(
    binary: np.ndarray,
    *,
    min_h: float,
    max_h: float | None = None,
    max_w: float | None = None,
    min_area: int,
) -> list[tuple[int, np.ndarray, float]]:
    """Glyph-sized connected components of `binary`, normalized, left-to-right.

    Returns (x, normalized_glyph, width_over_height) triples. Size bounds are
    absolute pixels — the caller derives them from its own geometry (field height,
    badge row height). The ratio survives normalization, which stretches a glyph.
    """
    import cv2

    n, _labels, stats, _centroids = cast(
        "tuple[int, np.ndarray, np.ndarray, np.ndarray]",
        cv2.connectedComponentsWithStats(binary),
    )
    glyphs: list[tuple[int, np.ndarray, float]] = []
    for i in range(1, n):  # skip background label 0
        stat_row = cast("np.ndarray", stats[i])  # [x, y, w, h, area]
        x, y, w, h, area = (int(v) for v in cast("list[int]", stat_row.tolist()))
        if h < min_h or area < min_area:
            continue
        if (max_h is not None and h > max_h) or (max_w is not None and w > max_w):
            continue
        glyph = cast("np.ndarray", binary[y : y + h, x : x + w])
        glyphs.append((x, _normalize_glyph(glyph), w / h))
    glyphs.sort(key=lambda g: g[0])
    return glyphs


def _classify_bank(
    glyph: np.ndarray, bank: Mapping[str, Sequence[np.ndarray]]
) -> tuple[str, float]:
    """Best NCC match of `glyph` across a multi-sample template bank."""
    best_char, best_score = "", -2.0
    for char, samples in bank.items():
        for tmpl in samples:
            score = _ncc(glyph, tmpl)
            if score > best_score:
                best_char, best_score = char, score
    return best_char, best_score


# Reject a field read when any glyph's best template match falls below this.
# Touching digits merge into one unfamiliar blob (best NCC ≤ 0.31 on the logged
# frames) while correct matches measured ≥ 0.49 — "" keeps the last-known value
# instead of guessing a wrong number.
_FIELD_MIN_NCC = 0.4


# A component at least this wide (width over height) is two or more touching
# digits. The widest digit measures 0.73; the Mac's tight kerning joins pairs like
# "60", "90" and "44" into one blob of about 1.4-1.5.
_SPLIT_ASPECT = 1.0


def _field_components(binary: np.ndarray) -> list[np.ndarray]:
    """Glyph-sized components of a field, left-to-right, cropped but not normalized."""
    import cv2

    field_h = cast("int", binary.shape[0])
    n, _labels, stats, _centroids = cast(
        "tuple[int, np.ndarray, np.ndarray, np.ndarray]",
        cv2.connectedComponentsWithStats(binary),
    )
    found: list[tuple[int, np.ndarray]] = []
    for i in range(1, n):
        stat_row = cast("np.ndarray", stats[i])  # [x, y, w, h, area]
        x, y, w, h, area = (int(v) for v in cast("list[int]", stat_row.tolist()))
        if h >= 0.3 * field_h and area >= 6:
            found.append((x, cast("np.ndarray", binary[y : y + h, x : x + w])))
    found.sort(key=lambda item: item[0])
    return [glyph for _x, glyph in found]


def _trim(glyph: np.ndarray) -> np.ndarray:
    """The glyph without empty border rows and columns."""
    inked = glyph > 0
    rows = cast("list[int]", np.flatnonzero(cast("np.ndarray", inked.any(axis=1))).tolist())
    cols = cast("list[int]", np.flatnonzero(cast("np.ndarray", inked.any(axis=0))).tolist())
    if not rows or not cols:
        return glyph
    return glyph[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def _split_pair(glyph: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """A blob of touching digits cut in two along the thinnest run of columns in its
    middle third, the bridge where they touch. Each part may hold more than one."""
    width = cast("int", glyph.shape[1])
    ink = cast("list[int]", cast("np.ndarray", (glyph > 0).sum(axis=0)).tolist())
    start, stop = width // 3, width - width // 3
    if stop <= start:
        return None
    thinnest = min(ink[start:stop])
    first = start + ink[start:stop].index(thinnest)
    last = first
    while last + 1 < stop and ink[last + 1] == thinnest:
        last += 1
    left, right = _trim(glyph[:, :first]), _trim(glyph[:, last + 1 :])
    if left.size == 0 or right.size == 0:
        return None
    return left, right


def _read_field(field_img: np.ndarray, templates: TemplateBank) -> str:
    """Read a field glyph by glyph, or "" when any glyph can't be read, rather than guess."""
    binary = _binarize_digits(field_img)
    chars: list[str] = []
    for glyph in _field_components(binary):
        read = _read_glyph(glyph, templates)
        if read is None:
            return ""
        chars.append(read)
    return "".join(chars)


def _read_glyph(glyph: np.ndarray, templates: TemplateBank) -> str | None:
    """The digits one component holds, or None if it can't be read.

    Its width decides how many before any template is asked: stretched to template
    size, the touching "44" of 44,112 wood matched "0" (0.42) and the agent read
    112 wood for minutes in game 13. A component two digits wide is split, and each
    part read the same way, so three touching digits are read too.
    """
    height, width = cast("int", glyph.shape[0]), cast("int", glyph.shape[1])
    if width >= _SPLIT_ASPECT * height:
        pair = _split_pair(glyph)
        if pair is None:
            return None
        left, right = (_read_glyph(part, templates) for part in pair)
        return None if left is None or right is None else left + right
    char, score = _classify_bank(_normalize_glyph(glyph), templates)
    return char if score >= _FIELD_MIN_NCC else None


# ---------------------------------------------------------------------------
# OCR-engine backends (game glyphs are white-on-dark; both engines want
# dark-on-light with margin, so binarize → invert → pad → upscale first)
# ---------------------------------------------------------------------------


def _preprocess_for_ocr(field_img: np.ndarray, *, pad: int, binarize: bool = True) -> Image.Image:
    """Prep a field crop for an OCR engine.

    Digits → binarize/invert/pad (clean, tuned for tiny white-on-dark glyphs).
    Larger text (age) → raw grayscale upscale: the engines read it more reliably
    than an over-thresholded binarization, which corrupts the bigger letters.
    """
    import cv2

    if binarize:
        proc = cast("np.ndarray", cv2.bitwise_not(_binarize_digits(field_img)))  # black on white
        proc = cast(
            "np.ndarray",
            cv2.copyMakeBorder(
                proc,
                pad,
                pad,
                pad + 10,
                pad + 10,
                cv2.BORDER_CONSTANT,
                value=(255.0, 255.0, 255.0, 255.0),
            ),
        )
        scale = 4
    else:
        proc = field_img  # raw grayscale; engines handle light-on-dark text fine
        scale = 3
    pil = Image.fromarray(proc)
    return pil.resize((pil.width * scale, pil.height * scale), Image.Resampling.LANCZOS)


def _read_field_tesseract(field_img: np.ndarray, *, whitelist: str, binarize: bool = True) -> str:
    import pytesseract

    pil = _preprocess_for_ocr(field_img, pad=16, binarize=binarize)
    # psm 7 (one text line) handles multi-glyph fields; it can return empty on a
    # lone single glyph, so fall back to psm 10 (single character).
    for psm in (7, 10):
        text = pytesseract.image_to_string(
            pil, config=f"--psm {psm} -c tessedit_char_whitelist={whitelist}"
        )
        cleaned = _filter_charset(text, whitelist)
        if cleaned:
            return cleaned
    return ""


_ENGINES: dict[str, RapidOCR] = {}
# Serializes engine construction: the startup warm-up thread (warm_up_ocr) and the
# first read_hud_readings worker race here; without the lock both would build the
# same engine, and the build took 32 s on the VM.
_ENGINE_LOCK = threading.Lock()


# RapidOCR's stock `limit_type: min` scales an image UP until its shortest side
# reaches 736, so a 552x336 field crop became 1216x736 and the 6 field reads cost
# more pixels than the whole screenshot. Capping the LONGEST side leaves the crop
# alone: 3852 -> 845 ms per frame over the real fixtures, identical readings.
def _engine(name: str) -> RapidOCR:
    """One cached engine per name. Init is expensive, so build it once."""
    with _ENGINE_LOCK:
        if name not in _ENGINES:
            from rapidocr_onnxruntime import RapidOCR

            _ENGINES[name] = (
                RapidOCR(det_limit_type="max", det_limit_side_len=3072, use_cls=False)
                if name == "field"
                else RapidOCR()
            )
        return _ENGINES[name]


def _field_engine() -> RapidOCR:
    """The engine for one tight field crop."""
    return _engine("field")


def _band_engine() -> RapidOCR:
    """The engine for the full-width bar band that auto-calibration scans.

    Stock settings on purpose: the band is wide and short, and the min-side
    upscale is what makes its digits big enough to detect. Built only when no
    `calibration.<W>x<H>.yaml` matches, so a pinned resolution never pays for it.
    """
    return _engine("band")


def warm_up_ocr() -> None:
    """Eagerly build the RapidOCR engine and run one tiny inference.

    Engine construction + first inference cost ~10-15 s (CPU model loads); paid
    lazily they land inside the first game turn — the bulk of the post-startup
    freeze. The game loop runs this in a background thread at startup instead,
    so the first real read only waits on the construction lock, not a cold start.
    Never raises: warm-up is opportunistic.
    """
    import time

    import structlog

    log = structlog.stdlib.get_logger()
    try:
        started = time.monotonic()
        engine = _field_engine()
        engine(np.zeros((32, 96, 3), dtype=np.uint8))
        log.info("ocr_engine_warmed", seconds=round(time.monotonic() - started, 1))
    except Exception as e:
        log.warning("ocr_warmup_failed", error=str(e))


def _read_field_rapidocr(field_img: np.ndarray, *, whitelist: str, binarize: bool = True) -> str:
    """RapidOCR (PaddleOCR models on onnxruntime) — pip-only, no system binary.
    RapidOCR has no whitelist, so we filter its recognized text to `whitelist`.
    """
    pil = _preprocess_for_ocr(field_img, pad=20, binarize=binarize).convert("RGB")
    # RapidOCR.__call__ is untyped — cast to the structural result shape we rely on.
    raw, _elapse = cast("tuple[_OcrResult | None, object]", _field_engine()(np.asarray(pil)))
    if not raw:
        return ""
    return _filter_charset("".join(line[1] for line in raw), whitelist)


def read_text_lines(image: np.ndarray) -> list[TextPiece]:
    """Each piece of text RapidOCR finds in an RGB image."""
    # RapidOCR.__call__ is untyped: cast to the result shape declared above.
    raw, _elapse = cast("tuple[_OcrResult | None, object]", _field_engine()(image))
    return [TextPiece(_bbox(quad), text) for quad, text, _score in raw or []]


_AGE_KEYWORDS = (
    ("imperial", "Imperial Age"),
    ("castle", "Castle Age"),
    ("feudal", "Feudal Age"),
    ("dark", "Dark Age"),
)


def _map_age(text: str) -> str:
    """Map (possibly noisy) OCR'd age text to a canonical age by keyword, else ""."""
    low = text.lower()
    for keyword, canonical in _AGE_KEYWORDS:
        if keyword in low:
            return canonical
    return ""


# ---------------------------------------------------------------------------
# Runtime auto-calibration: localize the resource bar in ONE live frame.
#
# These detection helpers (``_bbox/_detect/_extract/_column_centers/_assign``)
# are the same logic the offline ``scripts/calibrate_resource_bar.py`` uses to
# build a per-resolution YAML — they live here so the live agent and the CLI run
# one implementation. ``autodetect_calibration`` runs them on a single frame to
# synthesize a ``Calibration`` on the fly, so a brand-new capture resolution
# needs no hand-made YAML or templates (the production ``rapidocr`` backend reads
# fine with zero templates).
# ---------------------------------------------------------------------------


class Box(NamedTuple):
    """Axis-aligned pixel box (inclusive-exclusive) from text detection."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def middle_y(self) -> float:
        return (self.y0 + self.y1) / 2


class TextPiece(NamedTuple):
    """One piece of text OCR found, and where."""

    box: Box
    text: str


def _bbox(quad: Sequence[Sequence[float]]) -> Box:
    """Axis-aligned bbox of a RapidOCR quad (four [x, y] points)."""
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    return Box(int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


def _detect(engine: RapidOCR, image: np.ndarray, top_frac: float) -> list[tuple[Box, str]]:
    """RapidOCR detections in the top band, returned as (bbox, text) full-frame."""
    band_h = int(cast("int", image.shape[0]) * top_frac)
    band = cast("np.ndarray", image[:band_h, :])
    # RapidOCR.__call__ is untyped — cast to the structural result shape we rely on.
    raw, _elapse = cast("tuple[_OcrResult | None, object]", engine(band))
    dets: list[tuple[Box, str]] = []
    for quad, text, _score in raw or []:
        dets.append((_bbox(quad), "".join(text.split())))
    return dets


def _extract(dets: list[tuple[Box, str]]) -> tuple[list[Box], Box | None, Box | None]:
    """Per-frame: (main-row numeric boxes, population box, age box).

    Population (the only "/"-bearing field) anchors the main row's y; resources
    share it and villager sub-counts sit lower → excluded. Numerics are returned
    UNASSIGNED — assignment to wood/food/gold/stone happens by x-column, so a
    field missing in a frame doesn't shift the others.
    """
    numeric = [b for b, t in dets if t.isdigit()]
    pop_dets = [b for b, t in dets if "/" in t and t.replace("/", "").isdigit()]
    age = [b for b, t in dets if _map_age(t)]
    pop_box = max(pop_dets, key=lambda b: b.y1 - b.y0) if pop_dets else None
    if pop_box is not None:
        yc = (pop_box.y0 + pop_box.y1) / 2
        band = 0.5 * (pop_box.y1 - pop_box.y0)
        main = [b for b in numeric if abs((b.y0 + b.y1) / 2 - yc) <= band]
    else:
        hmax = max((b.y1 - b.y0 for b in numeric), default=0)
        main = [b for b in numeric if (b.y1 - b.y0) >= 0.8 * hmax]
    return main, pop_box, (age[0] if age else None)


def idle_badge_box(calibration: Calibration, pop: FieldBox) -> FieldBox:
    """Where the idle-villager badge's disc is sampled.

    The calibration's measured `idle_badge` box when it has one. Otherwise a slice
    0.7x the population width, starting at its right edge: wide enough to land on
    the disc, narrow enough to clear the (also golden) age emblem further right.
    """
    measured = calibration.fields.get("idle_badge")
    if measured is not None:
        return measured
    width = pop.x1 - pop.x0
    return FieldBox(
        pop.x1,
        pop.y0 - _IDLE_BADGE_Y_PAD,
        pop.x1 + int(_IDLE_BADGE_WIDTH_SHARE * width),
        pop.y1 + _IDLE_BADGE_Y_PAD // 2,
    )


def detect_idle_present(rgb: np.ndarray, badge: FieldBox) -> bool:
    """Whether any villager is idle, from the colour of the idle badge's disc.

    Bright yellow (high saturation) = idle villagers present; grey = none.
    `rgb` is the full-frame HxWx3 array.
    """
    x0, y0, x1, y1 = badge.x0, badge.y0, badge.x1, badge.y1
    h, w = cast("tuple[int, int]", rgb.shape[:2])
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return False
    import cv2

    patch = rgb[y0:y1, x0:x1].astype(np.float32)
    channel_range = cast("np.ndarray", patch.max(axis=2) - patch.min(axis=2))
    saturation = cv2.mean(channel_range)[0]
    return saturation > _IDLE_SAT_THRESHOLD


def _load_digit_samples(directory: Path) -> dict[str, list[np.ndarray]]:
    bank: dict[str, list[np.ndarray]] = {}
    for p in sorted(directory.glob("[0-9]_*.png")):
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
        bank.setdefault(p.stem[0], []).append(np.where(arr > 127, 255, 0).astype(np.uint8))
    return bank


@functools.cache
def _load_hud_digit_bank(extra_dir: Path | None = None) -> dict[str, list[np.ndarray]]:
    """Digit → glyph samples for the HUD font, cached after first load.

    The bank was harvested from resource-bar digits on the real vision fixtures
    (same font/rendering as the badge count); several samples per digit absorb
    rendering variance. Glyphs are stored already `_normalize_glyph`-canonical
    (28x20 binary), so any capture resolution matches after normalization.
    `extra_dir` adds a resolution's own samples to the shared ones.
    """
    bank = _load_digit_samples(_HUD_DIGITS_DIR)
    if extra_dir is not None:
        for digit, samples in _load_digit_samples(extra_dir).items():
            bank.setdefault(digit, []).extend(samples)
    return bank


def read_idle_count(
    rgb: np.ndarray,
    pop: FieldBox,
    idle_box: FieldBox | None = None,
    white_threshold: int = _IDLE_WHITE_THR,
    extra_digits: Path | None = None,
) -> int | None:
    """Idle-villager COUNT from the badge's corner digit(s); None = unreadable.

    The count is drawn bottom-right of the badge in the HUD digit font: white
    glyphs with a black outline, over backgrounds that vary by HUD skin (dark
    bar, yellow badge fill, light stone). A near-white mask (all channels
    bright) isolates exactly the glyph strokes on every skin — the yellow fill
    fails the blue channel, the grey disc and stone sit below the threshold —
    then connected components of digit-like size are NCC-classified against the
    HUD digit bank. Anchored on `pop.x0` (the field's left edge is fixed HUD
    geometry; `pop.x1` shifts with the number's width). Verified 7/7 on the
    real vision fixtures (counts 0, 3, and the two-digit 18) across both HUD
    skins; engine OCR misreads this icon-overlapped digit, which is why the
    template path exists.
    """
    ph = pop.y1 - pop.y0
    frame_h, frame_w = cast("tuple[int, int]", rgb.shape[:2])
    if idle_box is None:
        x0 = pop.x0 + int(_IDLE_COUNT_X_LO * ph)
        x1 = pop.x0 + int(_IDLE_COUNT_X_HI * ph)
        y0 = pop.y0
        y1 = pop.y0 + int(_IDLE_COUNT_Y_HI * ph)
    else:
        x0, y0, x1, y1 = idle_box.x0, idle_box.y0, idle_box.x1, idle_box.y1
    x0, x1 = max(0, x0), min(frame_w, x1)
    y0, y1 = max(0, y0), min(frame_h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    bank = _load_hud_digit_bank(extra_digits)
    if not bank:
        return None

    patch = rgb[y0:y1, x0:x1]
    white_mask = cast("np.ndarray", patch.min(axis=2) >= white_threshold)
    mask = cast("np.ndarray", white_mask.astype(np.uint8) * 255)
    glyphs = _segment_components(
        mask,
        min_h=10 if idle_box is not None else _IDLE_DIGIT_MIN_H_FRAC * ph,
        max_h=18 if idle_box is not None else _IDLE_DIGIT_MAX_H_FRAC * ph,
        max_w=14 if idle_box is not None else _IDLE_DIGIT_MAX_W_FRAC * ph,
        min_area=_IDLE_DIGIT_MIN_AREA,
    )
    if not glyphs:
        return None

    digits = ""
    for _x, glyph, aspect in glyphs:
        if aspect < _NARROW_ONE_ASPECT:
            digits += "1"
            continue
        best_char, best_score = _classify_bank(glyph, bank)
        if best_score < _IDLE_COUNT_MIN_NCC:  # unfamiliar shape — don't guess
            return None
        digits += best_char
    return int(digits) if digits.isdigit() else None


def _read_idle_badge(
    rgb: np.ndarray, calibration: Calibration, pop: FieldBox
) -> tuple[bool, int | None]:
    """Whether villagers are idle, and how many when the badge's digit reads.

    The disc's colour decides first. A grey disc means none, and its digit is not
    read: with no digit there, the reader classifies whatever else is in the region,
    and run 2026_08_15_1 got a phantom count on 52 of 52 grey-badge frames. A lit
    disc's digit sizes the batch, and outranks the colour when it reads 0, since a
    lit disc never shows 0: the yellow lit the sample from elsewhere.
    """
    if not detect_idle_present(rgb, idle_badge_box(calibration, pop)):
        return False, 0
    count = read_idle_count(
        rgb,
        pop,
        calibration.fields.get("idle_count"),
        calibration.count_white_threshold,
        calibration.count_template_dir,
    )
    return count != 0, count


def read_hud_count(
    rgb: np.ndarray,
    box: FieldBox,
    white_threshold: int = _IDLE_WHITE_THR,
    extra_digits: Path | None = None,
) -> int | None:
    """Read a small white-on-icon workforce count without guessing on bad glyphs."""
    patch = box.crop(rgb)
    if patch.size == 0:
        return None
    white_mask = cast("np.ndarray", patch.min(axis=2) >= white_threshold)
    mask = cast("np.ndarray", white_mask.astype(np.uint8) * 255)
    glyphs = _segment_components(mask, min_h=10, max_h=28, max_w=22, min_area=10)
    if not glyphs or len(glyphs) > 3:
        return None
    bank = _load_hud_digit_bank(extra_digits)
    digits = ""
    for _x, glyph, aspect in glyphs:
        if aspect < _NARROW_ONE_ASPECT:
            digits += "1"
            continue
        char, score = _classify_bank(glyph, bank)
        if score < _WORKFORCE_COUNT_MIN_NCC:
            return None
        digits += char
    return int(digits) if digits.isdigit() else None


def _column_centers(x0s: list[int], k: int = 4, gap: int = 70) -> list[int]:
    """Cluster numeric left-edges into the k resource columns (1D, split on gaps)."""
    if not x0s:
        return []
    xs = sorted(x0s)
    groups: list[list[int]] = [[xs[0]]]
    for x in xs[1:]:
        (groups.append([x]) if x - groups[-1][-1] > gap else groups[-1].append(x))
    groups.sort(key=len, reverse=True)  # keep the k most-populated columns
    return sorted(int(statistics.median(g)) for g in groups[:k])


def _assign(main: list[Box], centers: list[int], tol: float) -> dict[str, Box]:
    """Assign each main-row numeric to its nearest resource column (within tol)."""
    out: dict[str, Box] = {}
    if not centers:
        return out
    for b in main:
        idx = min(range(len(centers)), key=lambda j: abs(b.x0 - centers[j]))
        if idx < len(RESOURCE_FIELDS) and abs(b.x0 - centers[idx]) <= tol:
            name = RESOURCE_FIELDS[idx]
            if name not in out or abs(b.x0 - centers[idx]) < abs(out[name].x0 - centers[idx]):
                out[name] = b
    return out


_Y_TOP_PAD = 2  # tiny top margin; bottom is left tight to exclude the sub-count row


def _build_fields_single_frame(
    assigned: dict[str, Box],
    pop: Box | None,
    age: Box | None,
    *,
    frame_w: int,
    pad: int,
) -> dict[str, FieldBox]:
    """Build field boxes from ONE frame, hugging each detected number tightly.

    Boxes are deliberately TIGHT — RapidOCR grows unreliable with empty margin
    around small text (it invents trailing digits), so we don't reserve "growth
    room": each strategist tick re-detects, so the box always fits the current
    value. Three edges are anchored to avoid the surrounding UI:
      * left  = detected x0 (the resource/population icon sits just left of it),
      * bottom = detected y1, un-padded (the villager gather sub-count sits just
        below and to the right; a looser box reads its digits),
      * right = detected x1 + a few px, capped before the next field.
    Resource fields share one y-band so a 1-digit field reads like a 4-digit one.
    """
    present: dict[str, Box] = {n: assigned[n] for n in RESOURCE_FIELDS if n in assigned}
    if pop is not None:
        present[POP_FIELD] = pop
    order = [n for n in (*RESOURCE_FIELDS, POP_FIELD) if n in present]
    if not order:
        return {}
    row_boxes = [present[n] for n in order]
    y0 = max(0, min(b.y0 for b in row_boxes) - _Y_TOP_PAD)
    y1 = max(b.y1 for b in row_boxes)

    x0s = [present[n].x0 for n in order]
    gaps = [b - a for a, b in pairwise(x0s)]
    pitch = statistics.median(gaps) if gaps else 150
    safety = max(2, round(0.06 * pitch))

    fields: dict[str, FieldBox] = {}
    for i, name in enumerate(order):
        b = present[name]
        x0 = max(0, b.x0)
        x1 = b.x1 + pad
        if i + 1 < len(order):
            x1 = min(x1, present[order[i + 1]].x0 - safety)  # never reach the next field
        x1 = min(max(x1, b.x1), frame_w)
        fields[name] = FieldBox(x0, y0, x1, y1)

    if age is not None:  # age is large standalone text (no icon-digit / sub-count risk)
        fields["age"] = FieldBox(
            max(0, age.x0), max(0, age.y0 - pad), min(frame_w, age.x1 + pad), age.y1 + pad
        )
    return fields


def autodetect_calibration(
    screenshot_bytes: bytes,
    *,
    top_frac: float = 0.15,
    pad: int = 4,
) -> Calibration | None:
    """Derive a ``Calibration`` from ONE live frame via RapidOCR localization.

    Returns ``None`` when the bar can't be localized (no population box AND fewer
    than two resource columns) so the caller falls back to last-known state — the
    single most important guard against a hidden HUD / wrong layout / blank frame.
    ``template_dir`` points at the per-resolution templates dir when it exists,
    else a guaranteed-absent sentinel so ``read_resource_bar``'s template fallback
    is simply skipped (the ``rapidocr`` backend needs no templates).
    """
    try:
        rgb = decode_rgb_pixels(screenshot_bytes)
    except Exception:  # any decode failure (truncated/empty bytes) → caller falls back
        return None
    h, w = cast("tuple[int, int]", rgb.shape[:2])
    return autodetect_calibration_pixels(rgb, full_size=(w, h), top_frac=top_frac, pad=pad)


def autodetect_calibration_pixels(
    rgb: np.ndarray,
    *,
    full_size: tuple[int, int],
    top_frac: float = 0.15,
    pad: int = 4,
) -> Calibration | None:
    """Localize the HUD from native pixels while retaining full capture geometry."""
    w, h = full_size
    dets = _detect(_band_engine(), rgb, top_frac)
    main, pop, age = _extract(dets)
    centers = _column_centers([b.x0 for b in main])
    pitch = (centers[-1] - centers[0]) / (len(centers) - 1) if len(centers) >= 2 else 150
    assigned = _assign(main, centers, 0.4 * pitch)
    if pop is None and len(assigned) < 2:  # acceptance gate
        return None
    fields = _build_fields_single_frame(assigned, pop, age, frame_w=w, pad=pad)
    if not fields:
        return None
    tdir = ASSETS_DIR / "templates" / f"{w}x{h}"
    if not tdir.exists():
        tdir = ASSETS_DIR / "templates" / "__autodetect_none__"  # absent → no template fallback
    return Calibration(width=w, height=h, fields=fields, template_dir=tdir)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def read_resource_bar(
    screenshot_bytes: bytes,
    calibration: Calibration,
    *,
    backend: Backend = "template",
) -> dict[str, object]:
    """Read the resource bar into a ResourceReadings-shaped dict.

    Returns keys ``food, wood, gold, stone`` (int), ``population`` (str "cur/max"),
    and ``age`` (str; "" if not calibrated / not read). Fields that fail to parse
    are omitted or left at a sentinel so the scorer reports a clear failure rather
    than a crash.
    """
    rgb = decode_rgb_pixels(screenshot_bytes)
    height, width = cast("tuple[int, int]", rgb.shape[:2])
    return read_resource_bar_pixels(
        prepare_hud_pixels(rgb, (width, height)), calibration, backend=backend
    )


def read_resource_bar_pixels(
    hud: HudPixels,
    calibration: Calibration,
    *,
    backend: Backend = "template",
) -> dict[str, object]:
    """Read the resource bar without image encoding or another full-frame decode."""
    gray = hud.gray
    # Load templates when available. Required for the template backend; also used
    # as a per-field fallback for the tesseract backend, which structurally can't
    # read a lone isolated digit (e.g. a single "1") that template matching gets.
    templates_num = templates_pop = None
    try:
        templates_num = load_templates(calibration.template_dir, include_slash=False)
        templates_pop = load_templates(calibration.template_dir, include_slash=True)
    except FileNotFoundError:
        if backend == "template":
            raise  # templates are mandatory for this backend

    def ocr(crop: np.ndarray, whitelist: str, *, binarize: bool = True) -> str:
        if backend == "rapidocr":
            return _read_field_rapidocr(crop, whitelist=whitelist, binarize=binarize)
        return _read_field_tesseract(crop, whitelist=whitelist, binarize=binarize)

    def read_num(crop: np.ndarray) -> str:
        if backend == "template":
            assert templates_num is not None
            return _read_field(crop, templates_num)
        digits = ocr(crop, _DIGITS)
        if not digits and templates_num is not None:  # engine empty → template fallback
            digits = _read_field(crop, templates_num)
        return digits

    def read_pop(crop: np.ndarray) -> str:
        if backend == "template":
            assert templates_pop is not None
            return _read_field(crop, templates_pop)
        raw = ocr(crop, _DIGITS_SLASH)
        if "/" not in raw and templates_pop is not None:
            raw = _read_field(crop, templates_pop)
        return raw

    out: dict[str, object] = {}

    for name in RESOURCE_FIELDS:
        box = calibration.fields.get(name)
        if box is None:
            continue
        digits = read_num(box.crop(gray))
        if digits.isdigit():
            out[name] = int(digits)

    pop_box = calibration.fields.get(POP_FIELD)
    rgb = hud.rgb
    for name in (*WORKER_FIELDS, "villagers"):
        box = calibration.fields.get(name)
        if box is None:
            continue
        value = read_hud_count(
            rgb, box, calibration.count_white_threshold, calibration.count_template_dir
        )
        if value is not None:
            out[name] = value
    if pop_box is not None:
        raw = read_pop(pop_box.crop(gray))
        if "/" in raw:
            out[POP_FIELD] = raw
        # Both idle readings are omitted when population isn't calibrated (no
        # anchor → unknown, caller skips).
        idle_present, idle_count = _read_idle_badge(rgb, calibration, pop_box)
        out["idle_present"] = idle_present
        if idle_count is not None:
            out["idle_count"] = idle_count

    # Age is text ("Dark/Feudal/Castle/Imperial Age") — OCR it and keyword-map.
    # The pure-template backend has no OCR engine, so age is left "" there.
    age_box = calibration.fields.get("age")
    if age_box is not None and backend != "template" and not age_up_in_progress(rgb, age_box):
        # Age is large text — OCR the raw crop (binarize corrupts the bigger letters).
        out["age"] = _map_age(ocr(age_box.crop(gray), _LETTERS, binarize=False))
    else:
        out["age"] = ""

    return out


# While an age-up researches, the age field shows the NEXT age's name over a red
# progress bar that starts left of the calibrated box and grows ~2 px/s. Live, the
# agent read "Feudal Age" from it two minutes before the age arrived. The strip
# the bar starts in turns red within a second; across 406 Mac frames it held
# 0.89-0.90 red during the research and 0.00 otherwise.
_AGE_BAR_LEAD = 0.033  # The bar starts this share of the box width left of it.
_AGE_BAR_ROWS = (0.25, 0.75)  # The bar's rows, as shares of the box height.
_AGE_BAR_RED_SHARE = 0.3
_BAR_RED_MIN = 120  # A bar pixel's red channel, 0-255.


def age_up_in_progress(rgb: np.ndarray, age_box: FieldBox) -> bool:
    """Whether the age field shows an age-up's progress bar, not the current age."""
    width, height = age_box.x1 - age_box.x0, age_box.y1 - age_box.y0
    lead = max(1, round(width * _AGE_BAR_LEAD))
    top = age_box.y0 + int(height * _AGE_BAR_ROWS[0])
    bottom = age_box.y0 + int(height * _AGE_BAR_ROWS[1])
    strip = rgb[top:bottom, max(0, age_box.x0 - lead) : age_box.x0].astype(np.int16)
    if strip.size == 0:
        return False
    red, green, blue = strip[..., 0], strip[..., 1], strip[..., 2]
    bar = (red > _BAR_RED_MIN) & (red > 2 * green) & (red > 2 * blue)
    return float(np.mean(bar)) >= _AGE_BAR_RED_SHARE


def read_age(screenshot_bytes: bytes, calibration: Calibration) -> str:
    """Read the age field alone via RapidOCR (the template backend can't).

    Sampled by the caller every few ticks — age changes ~3x/game and an empty
    read keeps the last-known age downstream. "" when the field isn't
    calibrated or unreadable.
    """
    rgb = decode_rgb_pixels(screenshot_bytes)
    height, width = cast("tuple[int, int]", rgb.shape[:2])
    return read_age_pixels(prepare_hud_pixels(rgb, (width, height)), calibration)


def read_age_pixels(hud: HudPixels, calibration: Calibration) -> str:
    """Read the age text from the already prepared HUD grayscale band."""
    age_box = calibration.fields.get("age")
    if age_box is None or age_up_in_progress(hud.rgb, age_box):
        return ""
    crop = age_box.crop(hud.gray)
    # Age is large text — OCR the raw crop (binarize corrupts the bigger letters).
    return _map_age(_read_field_rapidocr(crop, whitelist=_LETTERS, binarize=False))


def read_selected_unit(screenshot_bytes: bytes, calibration: Calibration) -> str | None:
    """Read the command-panel selection; unknown labels never authorize input."""
    return read_selected_unit_pixels(decode_rgb_pixels(screenshot_bytes), calibration)


def _read_line_rapidocr(field_img: np.ndarray, *, whitelist: str) -> str:
    """Recognize one known line of text, skipping RapidOCR's text detection.

    Detection is most of the cost: on the Mac's selected-unit name it took the read
    from 650-1025 ms to 125-373 ms under game load, with the same labels.
    """
    pil = _preprocess_for_ocr(field_img, pad=20, binarize=False).convert("RGB")
    raw, _elapse = cast(
        "tuple[list[tuple[str, float]] | None, object]",
        _field_engine()(np.asarray(pil), use_det=False, use_cls=False, use_rec=True),
    )
    if not raw:
        return ""
    return _filter_charset("".join(line[0] for line in raw), whitelist)


def read_selected_unit_pixels(rgb: np.ndarray, calibration: Calibration) -> str | None:
    """The unit or building selected, with every villager role read as "villager"."""
    return role_as_class(read_selection_name_pixels(rgb, calibration))


def read_selection_name_pixels(rgb: np.ndarray, calibration: Calibration) -> str | None:
    """The selection panel's name, converting only its small crop: a villager's role
    ("lumberjack") rather than "villager".

    A calibration with a `selection_name` box (the name line alone) is read with
    recognition only, and read again with full OCR when that names nothing known;
    otherwise the `selection` box is read with full OCR.
    """
    import cv2

    name_box = calibration.fields.get("selection_name")
    box = name_box or calibration.fields.get("selection")
    if box is None:
        return None
    gray = cast("np.ndarray", cv2.cvtColor(box.crop(rgb), cv2.COLOR_RGB2GRAY))
    if name_box is None:
        return _selection_name_by_full_ocr(gray)
    fast = selection_name(_label(_read_line_rapidocr(gray, whitelist=_LETTERS)))
    if fast is None or fast in _KNOWN_SELECTIONS:
        return fast
    return _reread_selection_name(gray, fast)


def _reread_selection_name(gray: np.ndarray, fast: str) -> str:
    """The name read again with text detection, after recognition alone gave `fast`.

    The name is small in its wide box, and recognition alone drops thin letters:
    it read "Mill" as "Ml" 26 times in game 16, where full OCR reads "Mill".
    """
    import time

    import structlog

    started = time.perf_counter()
    full = _selection_name_by_full_ocr(gray)
    structlog.stdlib.get_logger().info(
        "selection_name_reread",
        fast=fast,
        full=full,
        ms=round((time.perf_counter() - started) * 1000),
    )
    return full or fast


def _selection_name_by_full_ocr(gray: np.ndarray) -> str | None:
    return selection_name(_label(_read_field_rapidocr(gray, whitelist=_LETTERS, binarize=False)))


def _label(text: str) -> str:
    """OCR text as a name: "Town Center" as "town_center"."""
    return text.strip().lower().replace(" ", "_")


# The resource a villager's role names.
_JOB_BY_ROLE: Mapping[str, ResourceKind] = MappingProxyType(
    {
        "farmer": "food",
        "forager": "food",
        "shepherd": "food",
        "hunter": "food",
        "fisherman": "food",
        "lumberjack": "wood",
        "gold_miner": "gold",
        "stone_miner": "stone",
    }
)
# A builder, a repairer or an idle "villager" gathers none.
_VILLAGER_ROLES = frozenset({"villager", "builder", "repairer", *_JOB_BY_ROLE})
# What the game calls a tower, by its upgrades.
_TOWER_NAMES = frozenset({"watch_tower", "guard_tower", "keep"})
# Names the agent checks a selection against. A misread one is matched to the
# closest of these (live, "Mill" was read as "mil" and Horse Collar failed 7 times),
# and one that matches none is read again with full OCR. The trained units are here
# so that a soldier in front of a builder needs no second read; the castle's unit is
# named by the game, not the catalog.
_KNOWN_SELECTIONS = tuple(
    sorted(
        (
            _VILLAGER_ROLES
            | _TOWER_NAMES
            | {spec.subject for spec in SPECS if spec.kind in {"build", "train"}}
            | {"town_center"}
        )
        - {UNIQUE_UNIT.subject}
    )
)
_SELECTION_MATCH_CUTOFF = 0.8  # "mil" scores 0.86 against "mill".


def selection_name(label: str) -> str | None:
    """The known unit, role or building a selection-panel label names, or None if empty.

    An unknown label passes through unchanged, so it never authorizes input.
    """
    if not label:
        return None
    matches = difflib.get_close_matches(
        label, _KNOWN_SELECTIONS, n=1, cutoff=_SELECTION_MATCH_CUTOFF
    )
    return matches[0] if matches else label


def selection_class(label: str) -> str | None:
    """The unit or building a selection-panel label names, every villager role as
    "villager"; None if empty."""
    return role_as_class(selection_name(label))


def role_as_class(name: str | None) -> str | None:
    """A name `selection_name` gave, every villager role as "villager" and every kind of
    tower as "tower"."""
    if name in _VILLAGER_ROLES:
        return "villager"
    return "tower" if name in _TOWER_NAMES else name


def villager_job(name: str | None) -> ResourceKind | None:
    """The resource a selected villager's role says it gathers, or None."""
    return None if name is None else _JOB_BY_ROLE.get(name)


# ---------------------------------------------------------------------------
# Self-test: synthesize digits with PIL and verify the template backend.
# Proves the machinery runs on the installed stack (cv2 + PIL) with NO real
# screenshots. Run: python -m gameplay_agent.resource_ocr --selftest
# ---------------------------------------------------------------------------


_SELFTEST_FONTS = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",  # macOS
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
    "DejaVuSans.ttf",
)


def _selftest_font(size: int = 32) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    from PIL import ImageFont

    for path in _SELFTEST_FONTS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:  # Pillow >= 10 accepts a size for the built-in bitmap font
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _render_digit_image(text: str) -> np.ndarray:
    """Render `text` as white glyphs on black, tight-cropped to content.

    Tight-cropping makes the glyphs fill the field height regardless of which
    font is available, so segmentation's height filter behaves like it does on a
    real (digit-row-tight) resource-bar crop.
    """
    from PIL import ImageDraw

    font = _selftest_font()
    canvas = Image.new("L", (400, 80), color=0)
    ImageDraw.Draw(canvas).text((10, 10), text, fill=255, font=font)
    bbox = canvas.getbbox()  # non-zero (white text) region
    if bbox is None:
        return np.zeros((40, 40), dtype=np.uint8)
    x0, y0, x1, y1 = bbox
    pad = 3
    crop = canvas.crop((max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad))
    return np.asarray(crop, dtype=np.uint8)


def _selftest() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        # Render single-glyph templates 0-9 and slash from the same font.
        for d in range(10):
            Image.fromarray(_render_digit_image(str(d))).save(tdir / f"{d}.png")
        Image.fromarray(_render_digit_image("/")).save(tdir / "slash.png")
        templates_num = load_templates(tdir, include_slash=False)
        templates_pop = load_templates(tdir, include_slash=True)

        cases_num = ["0", "7", "42", "200", "1530"]
        cases_pop = ["8/15", "12/200"]
        ok = True
        for want in cases_num:
            got = _read_field(_render_digit_image(want), templates_num)
            mark = "ok " if got == want else "ERR"
            if got != want:
                ok = False
            print(f"  [{mark}] number  want={want!r:>8}  got={got!r}")
        for want in cases_pop:
            got = _read_field(_render_digit_image(want), templates_pop)
            mark = "ok " if got == want else "ERR"
            if got != want:
                ok = False
            print(f"  [{mark}] pop     want={want!r:>8}  got={got!r}")

    print("\nSELFTEST:", "PASS" if ok else "FAIL")
    print(
        "(This validates the segmentation+classification machinery on a synthetic\n"
        " font. Real-game accuracy still requires calibration + real screenshots —\n"
        " see resource_ocr_assets/README.md.)"
    )
    return 0 if ok else 1


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Local resource-bar OCR.")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Synthesize digits and verify the template backend (no screenshots needed).",
    )
    args = parser.parse_args()
    if cast("bool", args.selftest):
        return _selftest()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
