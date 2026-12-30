# Configuration and startup

How to configure the [gameplay agent](./overview.md), what it does before the first action, where a run writes its output, and what happens when a part is missing. For a first installation, follow the [deployment runbook](../runbooks/deployment.md).

## In short

- **Only two variables are always required:** `AOE2_LLM_API_KEY` and `TYPESAFE_API_KEY`. On macOS a [game profile](#platforms-and-game-profiles) is required too.
- **`AOE2_LLM_WIRE` picks the vendor, and the default models follow it**, because a model name belongs to its vendor.
- **An empty `AOE2_DETECTION_HOST` runs the detector inside the agent.** The Windows VM setup points it at a server on the Mac host.
- **To review a game, open its file in `logs/runs/`.** It holds [every event as one JSON line](#run-output).
- **Most missing parts [do not stop a game](#when-a-dependency-is-missing).** The agent stops when it cannot see or control the game.

## Environment variables

`apps/agent/src/config.py` reads the environment once, on import. It first loads the nearest `.env` at or above `apps/agent/src/`, normally the one at the repo root. A variable already exported in the shell wins over the file.

### Credentials

If one is missing, the agent exits with `missing_api_key`.

| Variable | Used by |
|---|---|
| `AOE2_LLM_API_KEY` | The strategist and the executor, on the selected wire |
| `TYPESAFE_API_KEY` | The policy |

### Models and decisions

| Variable | Default | Effect |
|---|---|---|
| `AOE2_LLM_WIRE` | `openai` | Vendor adapter: `openai`, `zen` or `anthropic`; any other value stops the start |
| `AOE2_LLM_BASE_URL` | empty | Endpoint override for `openai` and `zen` |
| `AOE2_MODEL` | `gpt-6-luna` | Executor model; the default follows the wire |
| `AOE2_STRATEGIST_MODEL` | `gpt-6.1-terra` | Strategist model; the default follows the wire |
| `AOE2_MEMORY_MODEL` | `gpt-6-luna` | Memory extraction and prompt mutation; the default follows the wire |
| `AOE2_TYPESAFE_MODEL` | `jev-1.14.0` | Policy model |
| `AOE2_DECIDER` | `needs` | `needs`, or `ladder` for the [older decider](./decision-loops.md#the-older-decider); any other value stops the start |
| `AOE2_STRATEGIST_PERIOD` | `25` | Seconds between strategist runs |
| `AOE2_POLICY_TIMEOUT` | `2.0` | Seconds the act loop waits for the policy |
| `AOE2_POLICY_MIN_CONFIDENCE` | `0.65` | Below this, the policy's allocation focus is not used. With `AOE2_DECIDER=ladder`, the [fallback](./decision-loops.md#the-deterministic-fallback) then chooses the action as well |
| `AOE2_EXECUTOR_EFFORT` | `low` | `low`, `medium` or `high`; see [LLM providers](./llm-providers.md) |
| `AOE2_TEMPERATURE` | unset | Unset means the field is not sent |
| `AOE2_SEED` | unset | Parsed, but no agent module reads it |

On the `anthropic` wire the executor and memory models default to `claude-haiku-5-5`, and the strategist to `claude-sonnet-5-5`.

### Perception and logging

| Variable | Default | Effect |
|---|---|---|
| `AOE2_GAME_PROFILE` | unset | Path to a game profile; required on macOS |
| `AOE2_DETECTION_HOST` | empty | Detection server URL, such as `http://192.168.64.1:8420` |
| `AOE2_DETECTION_MODEL` | `aoe2_yolo_v12_nms736` | Weights for the in-process detector; a server serves its own `--model` |
| `AOE2_TRACKER` | `native` | `native`, `python` or `shadow`; see [tracker backends](./tracking.md#backends) |
| `AOE2_OCR_BACKEND` | `rapidocr` | `rapidocr`, `tesseract` or `template`; see [HUD reading](./perception.md#hud-reading) |
| `AOE2_CAPTURE_METHOD` | `auto` | `auto`, `stream`, `window` or `mss`; see [capture](./perception.md#capture) |
| `AOE2_PERCEIVE_INTERVAL` | `0.1` | Seconds between captures |
| `AOE2_SAVE_SCREENSHOTS` | `true` | Keeps every tenth published detection frame |

## Command-line flags

`aoe2-agent` (or `just agent`) takes three flags:

| Flag | Effect |
|---|---|
| `--wire NAME` | Changes the executor's adapter for this run; model names still follow `AOE2_LLM_WIRE` |
| `--iterations N` | Stops after N perception frames, not N model turns |
| `--overlay` | Draws detections and HUD reading regions over the game (Windows only) |

## Platforms and game profiles

| | Windows VM | Native macOS |
|---|---|---|
| Game and agent | Both in the VM | Both on the Mac; the agent runs from Terminal.app |
| Game area | 3024x1672 | 3024x1898: the 3024x1964 Retina panel minus the strip under the menu bar |
| Capture | `mss` region grab | ScreenCaptureKit stream, with Quartz window capture as fallback, which never frees its pictures on macOS 26 |
| Detection | HTTP to `aoe2-server` on the Mac host | In-process ONNX Runtime with CoreML, or a local `aoe2-server` |
| Input | `pyautogui` | `pyautogui`, adjusted for the keyboard layout and the Retina scale |
| Game profile | Optional | Required |

A game profile is a JSON file that describes the lobby and the setup:

- **Civilization:** sets which actions exist and what some of them cost.
- **Roster:** the two to eight players of a game with locked teams, with the agent as blue player 1. Allies are optional; at least one player is an enemy.
- **Capture size and platform:** a profile for the wrong platform stops the run.
- **Three verification flags**, for the roster, the hotkeys and the ownership colours. A recorded experiment counts only when all three are set.
- **On macOS:** the mouse button that gives orders, the zoom and the modifier keys, because the Mac game can bind them differently.
- **Map name:** recorded only; it changes nothing at runtime.

The schema is `GameProfile` in `apps/agent/src/game_profile.py`, and examples are in `apps/agent/profiles/`.

## What happens at startup

`main.py` checks both keys, builds the executor and the policy, and awaits `game_loop`, which prepares the game once:

1. It imports the vendor SDK and, with the `rapidocr` backend, loads the text-recognition engine. Both are slow the first time, so they run in the background.
2. On macOS it checks the Screen Recording and Accessibility permissions, and that the keyboard layout can type every key the agent uses.
3. It loads the game profile and checks it against the platform.
4. It builds the detector, the tracker and the default goals.
5. On macOS it warns with `memory_low` when less than 30% of the memory is free or more than 4 GB are swapped out. The game alone grows to about 8 GB, and a full memory once stopped a Mac with 16 GB. The agent then brings the game to the front, refuses to start behind an open menu, and sets the zoom.
6. It sends the scout exploring and starts the loops. On Windows it scrolls to zoom in first.

Twice a minute during a game, the agent measures how long a wait of 10 ms takes. Over 40 ms it warns with `agent_slowed`: macOS Game Mode is on, and the [deployment runbook](../runbooks/deployment.md#native-macos-game) says how to turn it off. At full speed the event is `agent_speed`.

On macOS it also logs `memory_use` once a minute: its own memory (`agent_mb`), the free share and the swap. Its own memory must not grow steadily.

Captures, detection and text recognition run on the agent's own threads (`background.py`). The default threads of asyncio also look up host names, and lookups that hung once held up every capture for a minute.

The first loop to return ends the game, and so does the optional time budget. The agent then marks unsettled actions as uncertain and logs `game_metrics_final`.

## Run output

A run writes to `logs/`, which git ignores:

| Path | Contents |
|---|---|
| `runs/<UTC start>.jsonl` | Every log event as one JSON line |
| `states/<UTC start>.jsonl` | Each decision with the state it was made from, for the [decision replay](decision-loops.md#recorded-decisions) |
| `goals.log` | Goals created and changed, and the game end |
| `screenshots/` | Every tenth published detection frame |
| `action_screenshots/` | The frame behind each failed or uncertain action |

The recorded game runner (`just experiment`) also appends a row to `experiments/results.tsv` and writes a trace under `apps/autoresearch/experiments/traces/`.

## When a dependency is missing

### The run stops

| Cause | End reason or log event |
|---|---|
| An API key is missing | `missing_api_key`, before the game loop |
| macOS permission is missing | `macos_permission_missing` |
| The keyboard layout cannot type an agent key | `keyboard_layout_cannot_type` |
| The profile is missing on macOS, or is for the wrong platform | `game_profile_unusable` |
| A menu is open at the start (macOS) | `game_menu_open` |
| No game window at the start | `game_not_found` |
| The game cannot be focused at the start | `game_not_in_front` on macOS; `lost_focus` after 15 failed attempts |

### The run continues

| Missing or failing | What the agent does | Log event |
|---|---|---|
| Detector package, or a detector that fails to build | Plays with an empty object list | `detection_not_available`, `detector_init_failed` |
| Configured weights, in-process | Loads the newest bundled weights; with none at all, returns mock detections | `detector_initialized` |
| Detection server | Uses local weights if present, else sees no objects; checks again after 30 s | `remote_detection_failed` |
| `screentrack` | Uses the Python tracker | `tracker_native_unavailable` |
| ScreenCaptureKit stream | Uses Quartz window capture for the rest of the run | `capture_fell_back` |
| HUD calibration for this size | Finds the resource bar itself; if that fails, HUD readings stay empty | `ocr_autodetect` |
| Policy answer | The arbiter picks the action without it | `policy_advice_outcome` |
| Strategist answer | Keeps the current goals, or the three default Dark Age goals before the first success; retries after 5 s | `strategist_error` |
| Debug overlay | Runs without it | `overlay_init_failed` |

A recorded game is stricter: it refuses a missing or mock detector, and a detection outage ends it with `detector_unavailable`.
