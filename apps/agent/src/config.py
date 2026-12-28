"""Configuration settings for the AoE2 LLM Agent."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, get_args

from pydantic import BaseModel, Field

from .env_file import load_env_file

EffortLevel = Literal["low", "medium", "high"]  # Every model of both wires takes these
WireName = Literal["anthropic", "openai", "zen"]
# Who picks the next action: the needs and their arbiter, or the older fixed ladder of
# obligations, Jev's confident pick and a preference list.
DeciderName = Literal["needs", "ladder"]

# The generative-model credential, whichever vendor is serving.
KEY_ENV = "AOE2_LLM_API_KEY"
WIRE_ENV = "AOE2_LLM_WIRE"
DECIDER_ENV = "AOE2_DECIDER"
TYPESAFE_KEY_ENV = "TYPESAFE_API_KEY"
# Derived from the Literal so the valid set is written once.
_WIRES: Final[tuple[WireName, ...]] = get_args(WireName)
_DECIDERS: Final[tuple[DeciderName, ...]] = get_args(DeciderName)


@dataclass(frozen=True, slots=True)
class WireModels:
    """The 3 model roles one vendor serves."""

    executor: str  # every turn — pick speed
    strategist: str  # every 3-10 turns — pick reasoning
    memory: str  # post-game only — pick price


# OpenCode Zen resells the same GPT models over the OpenAI request shape.
_GPT_MODELS: Final = WireModels(
    executor="gpt-6-luna",
    strategist="gpt-6.1-terra",
    memory="gpt-6-luna",
)

# The defaults follow the wire because a model name belongs to its vendor:
# "gpt-6-luna" against the Anthropic endpoint fails every call.
_MODELS_BY_WIRE: Final[dict[WireName, WireModels]] = {
    "openai": _GPT_MODELS,
    "zen": _GPT_MODELS,
    "anthropic": WireModels(
        executor="claude-haiku-5-5",
        strategist="claude-sonnet-5-5",
        memory="claude-haiku-5-5",
    ),
}


def _parse_optional_int(value: str | None) -> int | None:
    """Parse an optional integer env var. Treats missing or empty as None."""
    if value is None or value == "":
        return None
    return int(value)


def _parse_optional_float(value: str | None) -> float | None:
    """Parse an optional float env var. Treats missing or empty as None."""
    if value is None or not value.strip():
        return None
    return float(value)


def _parse_effort(value: str | None) -> EffortLevel:
    """Parse the executor effort env var. Unknown or missing falls back to "low"."""
    if value in ("low", "medium", "high"):
        return value
    return "low"


def _parse_wire(value: str | None) -> WireName:
    """Parse the wire env var. Missing defaults to openai; an unknown name raises.

    Unlike the other parsers, this one refuses to fall back: a wrong effort costs
    a knob, a wrong vendor costs a whole run. Config is built at import, so a bad
    value fails every module that imports it — which is the point.
    """
    if value is None or not value.strip():
        return "openai"
    normalized = value.strip().lower()
    if normalized not in _WIRES:
        expected = ", ".join(repr(wire) for wire in _WIRES)
        raise ValueError(f"unknown {WIRE_ENV}={value!r}; expected one of {expected}")
    return normalized


def _parse_decider(value: str | None) -> DeciderName:
    """Parse the decider env var. Missing defaults to needs; an unknown name raises, as a
    game run with the wrong decider would be compared wrongly."""
    if value is None or not value.strip():
        return "needs"
    normalized = value.strip().lower()
    if normalized not in _DECIDERS:
        expected = ", ".join(repr(name) for name in _DECIDERS)
        raise ValueError(f"unknown {DECIDER_ENV}={value!r}; expected one of {expected}")
    return normalized


class Config(BaseModel):
    """Agent configuration."""

    # Screenshot settings
    screenshot_quality: int = 85  # JPEG quality (1-100)

    # LLM settings
    llm_wire: WireName = "openai"  # AOE2_LLM_WIRE; each adapter has its own endpoint
    # Empty means "use the adapter's own endpoint" — only set this to reach a
    # non-default host (a staging gateway, a self-hosted proxy).
    llm_base_url: str = ""  # AOE2_LLM_BASE_URL
    llm_api_key: str = ""  # AOE2_LLM_API_KEY — the only credential
    model: str = _GPT_MODELS.executor  # AOE2_MODEL
    max_tokens: int = 1536
    max_tool_iterations: int = 7  # Max tool calls per game turn in agentic loop
    executor_effort: EffortLevel = "low"  # reasoning effort for the executor tool loop
    strategist_model: str = _GPT_MODELS.strategist  # AOE2_STRATEGIST_MODEL
    strategist_period: float = Field(default=25.0, gt=0)  # Seconds between strategist runs
    memory_model: str = _GPT_MODELS.memory  # AOE2_MEMORY_MODEL
    # TypeSafe drives routine policy; exact game mechanics remain code-owned.
    typesafe_api_key: str = ""
    typesafe_model: str = "jev-1.14.0"
    decider: DeciderName = "needs"  # AOE2_DECIDER
    policy_timeout: float = Field(default=2.0, gt=0)
    policy_min_confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    # Resource bar is read locally (Claude vision dropped). Backend: rapidocr
    # (pip-only, runs on onnxruntime) | tesseract (needs binary) | template.
    ocr_backend: str = "rapidocr"  # AOE2_OCR_BACKEND
    game_profile_path: Path | None = None  # AOE2_GAME_PROFILE

    # Determinism knobs (Phase 3). Pin model snapshots via AOE2_MODEL /
    # AOE2_STRATEGIST_MODEL to a dated form rather than the floating family
    # alias for reproducible runs. pricing.py keys on the exact name, so a
    # dated snapshot costs $0.00 until it is added there.
    # Unset means "do not send it", so each model applies its own default. The
    # gpt-5.6 family rejects every value but 1, so a hardcoded 0.0 made every
    # call a 400 (run 2026_08_15_1: 88 of 88 failed).
    temperature: float | None = None  # AOE2_TEMPERATURE
    seed: int | None = None  # Local RNG seed; None = OS entropy (today's behavior)

    # Detection settings
    # Inference resolution must match the served model's training res. v12
    # (YOLO26n) is trained at 1280 and serves at the same scale for better
    # small-object recall (villagers, sheep, mills). NOTE: the ONNX must be a
    # *static* export (export_onnx.py --no-dynamic): the CoreML/ANE provider
    # cannot build a plan for a dynamic graph at 1280. A static graph accepts
    # only its own shape; the server and the local detector read that shape from
    # the graph, so a 736x1280 export ignores this value.
    # History: v6 was trained @640; upscaling it to 1280 tanked F1 (0.42→0.21) —
    # that penalty is a train/inference scale mismatch, not a property of 1280.
    detection_imgsz: int = 1280
    # Served YOLO model — SINGLE SOURCE OF TRUTH for the version the agent runs
    # locally (detection.inference.detector resolves this name in its bundled
    # models dir). The remote detection server picks its model via --model at
    # launch; keep the two in sync. detection_imgsz above must match this
    # model's training resolution (v12 trained @1280). v12 = run D (real frames,
    # renders and copy-paste composites, MuSGD): independent-test F1 0.867 vs
    # v9's 0.842; more villagers and animals. It has 65 classes (v9: 60) and
    # embeds its class names in the ONNX metadata. The served file is the same
    # weights exported at 736x1280 with the one-to-many head (`_nms736`: the
    # server and the local decoder run a class-wise NMS): F1 0.873, and the
    # CoreML forward pass takes 10 ms instead of 15 ms on an M2 Pro.
    detection_model: str = "aoe2_yolo_v12_nms736"  # AOE2_DETECTION_MODEL
    detection_host: str = ""  # Remote CoreML server URL (e.g., "http://192.168.64.1:8420")

    # Timing settings
    action_delay: float = 0.05  # Seconds between actions

    # The actor and deliberate loop consume published frames; only perception
    # has a time-based cadence.
    perceive_interval: float = 0.1  # AOE2_PERCEIVE_INTERVAL — capture cadence
    # How frames are grabbed: auto (a ScreenCaptureKit stream on macOS, mss
    # elsewhere), stream, window or mss. See capture.py.
    capture_method: str = "auto"  # AOE2_CAPTURE_METHOD

    # Logging
    log_dir: Path = Path("logs")
    save_screenshots: bool = True

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        wire = _parse_wire(os.environ.get(WIRE_ENV))
        models = _MODELS_BY_WIRE[wire]
        # An exported-but-empty override means "unset", as it does for the wire.
        return cls(
            llm_wire=wire,
            llm_base_url=os.environ.get("AOE2_LLM_BASE_URL", ""),
            llm_api_key=os.environ.get(KEY_ENV, ""),
            model=os.environ.get("AOE2_MODEL") or models.executor,
            executor_effort=_parse_effort(os.environ.get("AOE2_EXECUTOR_EFFORT")),
            strategist_model=os.environ.get("AOE2_STRATEGIST_MODEL") or models.strategist,
            strategist_period=float(os.environ.get("AOE2_STRATEGIST_PERIOD", "25")),
            memory_model=os.environ.get("AOE2_MEMORY_MODEL") or models.memory,
            typesafe_api_key=os.environ.get(TYPESAFE_KEY_ENV, ""),
            typesafe_model=os.environ.get("AOE2_TYPESAFE_MODEL") or "jev-1.14.0",
            decider=_parse_decider(os.environ.get(DECIDER_ENV)),
            policy_timeout=float(os.environ.get("AOE2_POLICY_TIMEOUT", "2.0")),
            policy_min_confidence=float(os.environ.get("AOE2_POLICY_MIN_CONFIDENCE", "0.65")),
            ocr_backend=os.environ.get("AOE2_OCR_BACKEND", "rapidocr"),
            game_profile_path=(
                Path(path) if (path := os.environ.get("AOE2_GAME_PROFILE")) else None
            ),
            perceive_interval=float(os.environ.get("AOE2_PERCEIVE_INTERVAL", "0.1")),
            capture_method=os.environ.get("AOE2_CAPTURE_METHOD", "auto"),
            save_screenshots=os.environ.get("AOE2_SAVE_SCREENSHOTS", "true").lower() == "true",
            detection_host=os.environ.get("AOE2_DETECTION_HOST", ""),
            detection_model=os.environ.get("AOE2_DETECTION_MODEL", "aoe2_yolo_v12_nms736"),
            temperature=_parse_optional_float(os.environ.get("AOE2_TEMPERATURE")),
            seed=_parse_optional_int(os.environ.get("AOE2_SEED")),
        )


# Global config instance. The file load comes first: `from_env` reads `os.environ`.
load_env_file()
config = Config.from_env()
