# AoE2 LLM Agent

An AI agent that plays Age of Empires 2: Definitive Edition using three AI roles: a strategist sets goals, TypeSafe System One chooses routine economy, age-up, and basic military actions, and an executor handles combat and bounded recovery. Every role receives text derived from local OCR and YOLO; no screenshot is sent to a model.

## Architecture

```
Screenshot → YOLO Detection → Entity List (text)
Screenshot → Local OCR (RapidOCR) → Resource Readings (text)
                                    ↓
Resource Readings → Strategist (LLM, text) → Goals
                                    ↓
Immutable observed snapshot + goals + action ledger → TypeSafe policy → Named action
                                    ↓
Alarm / tactical handoff / repeated failure → Executor (LLM, text) → Tactical or recovery tools
                                                             ↓
                                                       Mouse/Keyboard
```

**Three-role design:**

| Role | Model | Input | Output | Frequency |
|------|-------|-------|--------|-----------|
| Strategist | `gpt-6.1-terra` | Observed state and goals | Goals + allocation | Periodically, or on alarm |
| Policy | `jev-1.14.0` | Immutable snapshot, goals, feasible catalog | Typed action and allocation choices | Every new routine frame |
| Executor | `gpt-6-luna` | Observed text and action outcomes | Guarded tactical or recovery tools | Alarm, handoff, or recovery only |

The actor waits up to two seconds for one TypeSafe answer. A newer frame can revalidate that choice; changed input, age, goals, alarms, or eligibility reject it. Failed or timed-out advice falls back to the same action catalog and advances the highest unmet goal. Opening goals are observed villager growth and food-worker coverage; they do not override an eligible TypeSafe choice. The catalog prevents premature or duplicate houses. Idle-worker assignments bind an exact target after the camera jump and remain pending until a matching HUD worker-count increase confirms the assignment. The executor uses a tool loop only for combat, handoff, or recovery; recovery is limited to three guarded tools.

The executor never sees screenshots. All visual information comes from YOLO entity detection (text list of class/position/confidence) and the strategist's cached resource readings.

## The Game Loop

Three concurrent loops share immutable observations:

1. **Capture** — Screenshot the game window via `mss`
2. **Detect** — Run YOLO v9 (single-pass @1280) on screenshot → list of entities with IDs, classes, positions
3. **Classify ownership** — Color-based blue-dominance check on military units (own vs enemy)
4. **Alarm check** — Scan for enemy military → inject emergency defense goals if found
5. **Publish** — Perception is the only writer of observed resources, population, age, idle workers, entities, and ownership; missing readings stay unknown
6. **Strategist** (periodic) — sets goals and allocation from observed state
7. **Actor** — TypeSafe chooses one feasible named action; the actor revalidates it against the latest observation under the input lock or chooses a deterministic fallback
8. **Execute** — shared preflight checks costs, prerequisites, reservations, and spatial validity before pyautogui input
9. **Reconcile** — a per-game ledger settles purchases from later observations, keeps paid age advances and buildings distinct from completed ones, and feeds actual failures to bounded recovery

## Requirements

- Windows 10/11 with AoE2:DE installed
- Python 3.11+ (x64, not ARM64)
- An API key for whichever adapter you use (`AOE2_LLM_API_KEY`)
- A TypeSafe API key for routine policy (`TYPESAFE_API_KEY`)

## Installation

The repo is a polyglot monorepo:

- **Python (`uv workspace`)** — 10 workspace members. Deployable units live in `apps/`
  (agent, api, arena, autoresearch, detection-server); reusable libraries
  live in `packages/` (core, data, detection, evaluation). One `uv sync` installs every
  member editable into a shared `.venv/`, plus the dev dependency-group (ruff,
  basedpyright, pytest, fakeredis, hypothesis, pre-commit).
- **TypeScript (`bun workspace`)** — two frontend apps (`apps/dashboard` Vite/React,
  `apps/landing` Astro) share a single root `bun.lock` and hoisted `node_modules/`.
  One `bun install` from the repo root resolves both apps.

```bash
# Install uv: https://docs.astral.sh/uv/getting-started/installation/
uv sync                        # everything (members + dev)
uv sync --no-dev               # slim install, no dev tools
# Or run a specific package's entry point directly:
uv run --package gameplay-agent aoe2-agent
uv run --package arena aoe2-arena race
uv run --package detection-server aoe2-server --model <path>
```

For an offline production-path replay, run `uv run --no-sync python -m gameplay_agent.scenario_runner --all`. Its fixtures under `apps/agent/src/scenarios/production/` drive the real perception, candidate, actor, and executor paths with scripted low-level input; an `after` observation advances only after the expected spending input. These replays do not verify the shipped hotkeys in the Windows game; new bindings still need a controlled in-game smoke test.

Per-package optional extras (e.g. `.mlpackage` CoreML builds need CoreML,
detection training needs ultralytics) are declared on each package's own
`pyproject.toml`. Reach them via `uv sync --all-extras`.

## Configuration

The project reads configuration from environment variables. For local development we keep
them in a gitignored `.env` file (loaded by `docker compose` automatically, and by the
agent when launched via `just agent`). A documented template lives at `.env.example`.

### Quick start

```bash
cp .env.example .env        # then edit .env and fill in the values below
```

Set `AOE2_LLM_API_KEY` and `TYPESAFE_API_KEY` for the **gameplay agent**. Every other
credential in `.env.example` is for the **Synthetic Arena infrastructure** (Langfuse + MinIO +
ClickHouse + Redis + Postgres) and is only consumed by `just arena-infra-up`. If you're
not running the arena stack yet, leaving those blank is fine.

### Gameplay agent (real-game tier)

```bash
# Windows VM
set AOE2_LLM_API_KEY=your-key-here
set TYPESAFE_API_KEY=your-typesafe-key

# macOS / Linux
export AOE2_LLM_API_KEY=your-key-here
export TYPESAFE_API_KEY=your-typesafe-key
```

The agent defaults to GPT-5.6 Luna on the OpenAI API. Each adapter supplies its own
endpoint, so switching vendor is one variable: set `AOE2_LLM_WIRE=zen` for OpenCode Zen,
or `AOE2_LLM_WIRE=anthropic` plus an `AOE2_MODEL` Claude model for Claude. The key is
`AOE2_LLM_API_KEY` either way — supply the one that matches the adapter.

The name tolerates case and surrounding whitespace, so `ZEN` and `" zen "` both work. An
unrecognised name stops the process at startup rather than falling back to a default, because
a silent fallback means playing a whole game on a vendor you did not choose:

```
ValueError: unknown AOE2_LLM_WIRE='zzz'; expected one of 'anthropic', 'openai', 'zen'
```

| Env Var | Default | Purpose |
|---------|---------|---------|
| `AOE2_LLM_API_KEY` | — | Model API authentication (required) |
| `AOE2_LLM_WIRE` | `openai` | Adapter: `openai`, `zen` (OpenCode Zen) or `anthropic` |
| `AOE2_LLM_BASE_URL` | — | Endpoint override; empty uses the adapter's own |
| `AOE2_MODEL` | `gpt-6-luna` | Executor model (fast; runs every turn) |
| `AOE2_EXECUTOR_EFFORT` | `low` | Executor effort (`low`/`medium`/`high`) |
| `AOE2_STRATEGIST_MODEL` | `gpt-6.1-terra` | Strategist model (strong; runs every 3-10 turns) |
| `AOE2_STRATEGIST_PERIOD` | `25` | Seconds between strategist runs (it also runs on a new age or an alarm) |
| `TYPESAFE_API_KEY` | — | TypeSafe credential for the required routine policy |
| `AOE2_TYPESAFE_MODEL` | `jev-1.14.0` | TypeSafe System One model |
| `AOE2_POLICY_TIMEOUT` | `2.0` | Maximum seconds the actor waits before revalidating advice on the latest frame |
| `AOE2_POLICY_MIN_CONFIDENCE` | `0.65` | Minimum confidence for applying advice |
| `AOE2_LOOP_DELAY` | `0.3` | Seconds between iterations |
| `AOE2_SAVE_SCREENSHOTS` | `true` | Save screenshots to logs/ |
| `AOE2_TRACKER` | `native` | Object tracker: `native` (screentrack), `python` (the reference) or `shadow` (both, acting on Python and logging differences). Falls back to `python` where no screentrack wheel exists |
| `AOE2_OCR_BACKEND` | `rapidocr` | Exact-resolution HUD templates run first; this backend resolves unreadable fields and age text |
| `AOE2_GAME_PROFILE` | — | Path to a declared 4v4 profile; recorded scores require verified roster, hotkeys, and ownership colors. The map is metadata only; play a mostly green, temperate or highland map such as Highland for the best detection. |
| `AOE2_DETECTION_HOST` | — | Remote detection server URL (e.g., `http://192.168.64.1:8420`) |
| `AOE2_TEMPERATURE` | — | Sampling temperature; unset = not sent. `gpt-5.6` and the Claude 5.5 models reject any value but their default |
| `AOE2_SEED` | — | Local RNG seed; unset = OS entropy |

### Event broker backend (Phase C)

The arena runs every event through an `EventBroker` (see
`docs/arena/event-broker.md`). The default in-process broker has
zero external dependencies and is fine for single-machine work — local
development, CI, and `just arena-smoke` all use it implicitly.

For cross-process replay (a producer in one process feeding consumers in
another — e.g. the FastAPI web server live-tailing a CLI race), switch to the
Redis backend:

| Env Var | Default | Purpose |
|---|---|---|
| `ARENA_BROKER_BACKEND` | `inprocess` | `inprocess` or `redis`. Read once at `make_broker()`; any other value raises `ValueError`. |
| `REDIS_URL` | see below | Explicit connection URL when backend is `redis`. Takes priority over the smart default. |
| `REDIS_PASSWORD` | unset | If set (and `REDIS_URL` is *not* set), the default becomes `redis://:${REDIS_PASSWORD}@localhost:6379/0` — the compose-stack path. Otherwise the default is bare `redis://localhost:6379/0`. |

```bash
# Bring up the compose stack (provides Redis with REDIS_PASSWORD auth):
just arena-infra-up

# Point the agent at it. REDIS_PASSWORD is already in .env from the
# compose setup; the broker will auto-build the URL with it:
export ARENA_BROKER_BACKEND=redis
just arena-smoke   # or any other arena CLI

# Or set REDIS_URL explicitly for non-compose Redis (managed cloud, remote
# host, etc.):
export REDIS_URL="redis://:secret@redis.example.com:6380/0"
```

Install the Redis client when using this backend (`fakeredis` covers CI tests;
real-Redis local work needs the `broker-redis` extra):

```bash
pip install -e ".[broker-redis]"
```

### Reproducibility (Phase 3)

Determinism is asymptotic — per [arxiv 2408.04667](https://arxiv.org/html/2408.04667v5), expect ~5–12% per-decision variance even with `temperature=0`. Promise *statistical* replay over N trials, not byte-identical traces.

Three knobs to make runs as reproducible as the model vendor and the Python stack allow:

- **`AOE2_TEMPERATURE`** is unset by default, which means the field is not sent and each model applies its own. Set `0.0` for the lowest variance on adapters that allow it. The `gpt-5.6` family does **not**: it accepts only its default of 1 and returns `400 unsupported_value` for anything else. Claude Haiku 5.5 and Sonnet 5.5 reject any value but their default too. Whether the `gpt-6` defaults accept one is not yet checked.
- **`AOE2_SEED=<int>`** seeds the local RNG used in `executor.py`'s build-retry jitter and Phase 1's `world_sim.render()` default fallback. Two runs with the same seed produce the same RNG sequence. Leave unset to get today's stochastic behavior (OS entropy). **Not passed to the model API** — neither adapter's call path accepts `seed=`; this is purely for the local code paths.
- **Pin model snapshots.** Set `AOE2_MODEL` and `AOE2_STRATEGIST_MODEL` to a dated snapshot rather than the floating family alias. Floating tags can move under you between runs. `providers/pricing.py` keys on the exact name, so add the dated name there too or every cost figure reads $0.00.
- **The defaults follow the wire.** A model name belongs to its vendor, so `AOE2_LLM_WIRE=anthropic` defaults the executor to `claude-haiku-5-5` and the strategist to `claude-sonnet-5-5`. `config._MODELS_BY_WIRE` holds the table; an env override still wins per role.

### Synthetic Arena infrastructure (optional)

Required only when bringing up the Docker stack (`just arena-infra-up`). The
credentials below must be set to non-empty values — Langfuse refuses to boot with empty
secrets. **Never commit the populated `.env`** (it's gitignored).

**Prerequisites:**
- A running Docker daemon (Docker Desktop, OrbStack, or compatible). The current `docker-compose.yml` is tested against OrbStack on macOS; if OrbStack is installed but not running, start it first with `orb start` — `just arena-infra-up` will otherwise fail with `dial unix .../docker.sock: no such file or directory`.
- **At least ~10 GiB of free disk** before the first pull. The full stack (langfuse, postgres, clickhouse, minio, redis, otel-collector) is ~7 GB of images plus a few GB of volumes. Pulls that run out of space mid-extraction leave Docker's layer database in an inconsistent state (`failed to register layer: file exists`), which then poisons all subsequent pulls — see the troubleshooting section below.

| Env Var | How to generate | Notes |
|---|---|---|
| `LANGFUSE_SALT` | `openssl rand -base64 32` | Password-hashing salt inside Langfuse |
| `LANGFUSE_NEXTAUTH_SECRET` | `openssl rand -base64 32` | Session-cookie signing secret |
| `LANGFUSE_ENCRYPTION_KEY` | `openssl rand -hex 32` | **Must be 32-byte hex.** Encrypts API keys at rest |
| `LANGFUSE_DB_PASSWORD` | `openssl rand -base64 24 \| tr -d '=+/'` | Postgres password (no special chars; ends up in a `DATABASE_URL`) |
| `CLICKHOUSE_PASSWORD` | `openssl rand -base64 24 \| tr -d '=+/'` | ClickHouse `default` user password |
| `REDIS_PASSWORD` | `openssl rand -base64 24 \| tr -d '=+/'` | Redis AUTH password |
| `MINIO_ROOT_USER` | Pick a username (default in `.env.example`: `arena`) | MinIO admin user |
| `MINIO_ROOT_PASSWORD` | `openssl rand -base64 24 \| tr -d '=+/'` | Min 8 chars; MinIO rejects shorter |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Leave as `http://localhost:4318` | Where the native agent sends OTLP spans |

**One-shot generator** — paste this once after copying `.env.example` to `.env`, then fill the
output back into `.env` (or pipe directly with a script of your choosing):

```bash
{
  echo "LANGFUSE_SALT=$(openssl rand -base64 32)"
  echo "LANGFUSE_NEXTAUTH_SECRET=$(openssl rand -base64 32)"
  echo "LANGFUSE_ENCRYPTION_KEY=$(openssl rand -hex 32)"
  echo "LANGFUSE_DB_PASSWORD=$(openssl rand -base64 24 | tr -d '=+/')"
  echo "CLICKHOUSE_PASSWORD=$(openssl rand -base64 24 | tr -d '=+/')"
  echo "REDIS_PASSWORD=$(openssl rand -base64 24 | tr -d '=+/')"
  echo "MINIO_ROOT_PASSWORD=$(openssl rand -base64 24 | tr -d '=+/')"
}
```

Verify the stack accepts the values:

```bash
just arena-infra-up        # docker compose up -d --wait
just arena-infra-status    # every service should be "healthy"
```

Langfuse UI lands at <http://localhost:3000>; MinIO console at <http://localhost:9001>.

> **Langfuse v4 reset boundary:** this Compose stack is configured as a fresh v4
> deployment. If you previously started the repository's v3 stack, run
> `just arena-infra-nuke` once before starting v4. This permanently removes the
> local Langfuse, ClickHouse, Redis, and MinIO volumes. Preserve existing traces
> only by following the staged [Langfuse v3-to-v4 migration guide](https://langfuse.com/self-hosting/upgrade/upgrade-guides/upgrade-v3-to-v4)
> instead of resetting the volumes.

#### Notes on the compose file

- `langfuse-web` and `langfuse-worker` healthchecks target `http://$(hostname):PORT/...` rather than `http://localhost:...`. Keep the `CMD-SHELL` form (with `$$(hostname)` to escape Compose interpolation) if you adjust these. The worker probe also checks that v4 event propagation is not stuck.
- `otel-collector` runs `healthcheck: disable: true` because the upstream image (`otel/opentelemetry-collector-contrib`) is distroless: no shell, no `wget`, no `busybox` — any in-container probe fails with `OCI runtime exec failed: ... no such file or directory`. The collector logs `"Everything is ready"` itself once started, and nothing in the stack `depends_on` its health.

#### Troubleshooting

| Symptom (from `just arena-infra-up`) | Likely cause | Fix |
|---|---|---|
| `dial unix .../docker.sock: no such file or directory` | Docker daemon not running | `orb start` (OrbStack) or launch Docker Desktop |
| `failed to register layer: rename .../tmp/write-set-N .../sha256/<hex>: file exists` | Orphan layers in `layerdb` from a previously-killed pull (usually caused by disk filling up mid-extraction) | First free disk: `docker image prune -a -f`. Then `orb restart docker` and retry. If errors persist on different SHAs, the daemon has multiple orphan chain-ids whose `diff` digest isn't referenced by any image manifest — `prune` won't remove them because they're unreachable from any image. The reliable fix is to compute the set of reachable chain-ids from all manifests in `imagedb/content/sha256/` (fold `rootfs.diff_ids` as `chain[i] = sha256("sha256:<chain[i-1]> sha256:<diff[i]>")`) and `rm -rf` the unreachable entries from `layerdb/sha256/` plus their `cache-id` overlay2 backings. Last-resort: `orb delete -f docker` (nukes all Docker data) |
| `unexpected EOF` mid-pull | Either flaky network *or* the Docker daemon crashed (often disk pressure) | Check `df -h` and `orb status` — if OrbStack went to `Stopped`, the daemon died; bring it back with `orb start` and free disk before retrying |
| `dependency failed to start: container ... is unhealthy` | A service started but its healthcheck never goes green | `docker logs <container>` to see if the app is actually up. If yes, the healthcheck itself is wrong (wrong port, wrong host, missing tooling in image) — inspect with `docker inspect <container> --format '{{json .State.Health}}'` |

## Usage

```bash
# Run the agent
just agent

# Run N iterations
just agent --iterations 20

# Run the detection server (macOS host)
just server --model packages/detection/src/inference/models/aoe2_yolo_v12_nms736.onnx

# Frontend dev servers (workspace-wide install happens once at repo root)
bun install
just arena-ui-dev          # apps/dashboard (Vite + React, dashboard SPA)
just landing-dev           # apps/landing (Astro docs site)

# Autoresearch: timed experiment with metrics
uv run --package autoresearch python -m autoresearch.game_runner --time-budget 600 --description "test run"
```

## Project Structure

```
agent/                                     # monorepo root (uv + bun workspaces)
├── pyproject.toml                         # uv workspace declaration + shared tool config
├── package.json                           # bun workspace declaration (apps/dashboard, apps/landing)
├── bun.lock                               # single root lockfile for the JS workspace
├── justfile                               # cross-language task runner
├── docs/                                  # Architecture chapters, ADRs, runbooks
├── tests/                                 # Cross-package integration tests
├── apps/                                  # Deployable units (services, CLIs, frontends)
│   ├── agent/                             # Python — real-game loop + providers + scenarios (was packages/gameplay-agent)
│   ├── api/                               # Python — FastAPI + SSE backend for replay/fork (was packages/arena-web)
│   ├── arena/                             # Python — synthetic arena CLI (race / smoke / rank)
│   ├── autoresearch/                      # Python — prompt-optimization loop
│   ├── dashboard/                         # TypeScript — Vite + React arena replay UI (was ui/)
│   ├── detection-server/                  # Python — macOS-hosted YOLO inference endpoint
│   └── landing/                           # TypeScript — Astro docs site (was web/)
├── packages/                              # Reusable libraries (imported by apps)
│   ├── core/                              # Pure types: Event, Payload, WorldState, DetectedEntity
│   ├── data/                              # AoE2 game-knowledge SQLite DB
│   ├── detection/                         # YOLO inference, training, labeling, SLD extraction
│   └── evaluation/                        # Event broker, DuckDB persister, world sim, fork
└── logs/                                  # Runtime: screenshots, goal logs, DuckDB event files
```

Each Python workspace member has its own `pyproject.toml` declaring deps + optional
extras. The dependency graph is one-way (`apps/` → `packages/`, never the reverse),
enforced by uv at install time via `[tool.uv.sources]` in the workspace root. uv
resolves members **by package name**, not by directory path — so internal
dependencies like `dependencies = ["core", "detection"]` work regardless of which
subdirectory the member lives in.

For the full chapter-level walkthrough see [`docs/index.md`](docs/index.md).

## Key Systems

### Goal Management (`gameplay_agent/goals.py`)

The strategist creates prioritized goals (e.g., "Reach 10 population", "Advance to Feudal Age"). The executor receives these as context and follows them in priority order. Goals have:
- **Type**: local (complete quickly) or global (long-term)
- **Metric**: population, food, wood, gold, stone, age
- **Priority**: 1-10 (10 = most urgent)
- **Progress**: 0.0-1.0, auto-computed from game state

### Alarm System (`gameplay_agent/goals.py`)

Scans YOLO detections for 21 enemy military classes. Uses color-based ownership detection (`detection/inference/ownership.py`) to distinguish own units (blue, Player 1) from enemy units. On enemy detection:
- Injects priority-10 "Defend base" goal
- Triggers early strategist wake-up

### Entity Detection (`detection/`)

65-class YOLO v12 model served single-pass @1280 (independent-test micro-F1 0.867; v9 was 0.842; the older 92.2% mAP50 was a synthetic v5-lineage figure). Entities persist across frames via IoU tracking (e.g., `sheep_0` stays `sheep_0`). The executor supports 9 base action types (click, right_click, press, build, queue_villager, drag, wait, scroll, detect) and can target entities by class (`target_class: "sheep"`) or by ID (`target_id: "sheep_0"`).

### Remote Detection Server (`server/`)

Offloads YOLO inference to the macOS host's Neural Engine via CoreML (~15ms per tile vs ~1.2s on VM CPU). The agent talks to it over HTTP with automatic fallback to local ONNX.

### Action Feedback (`gameplay_agent/game_loop.py`)

Action success/failure is tracked via `ActionResult` objects returned by the executor. Failed actions (e.g., unresolved target_id) are recorded in memory and fed back to the LLM as context for the next turn.

### Autoresearch (`autoresearch/`)

Automated experiment framework. Runs timed games, collects metrics (peak population, food gathered, survival time, confirmed economic-action success rate), and scores performance for prompt optimization. Input acceptance is reported separately. Unverified economic commitments invalidate a recorded score, and the new outcome/food-income accounting establishes a new baseline: do not compare these scores directly with older runs.

### Synthetic Perception (`evaluation/world_sim.py`)

Projects an in-memory `WorldState` to the same `DetectedEntity` schema the real YOLO detector emits, so the agent's perception layer can be exercised against a fully deterministic, in-process world — no game, no screenshots, no model weights. This is the first step of the synthetic-arena buildout (Langfuse + the perception projection live in the same tier).

Two API surfaces:

- `evaluation.world_sim.render(state, width, height, seed=None) -> list[DetectedEntity]` — pure projection. One `town_center` always, `state.population` villagers, one entity per `state.buildings` entry placed on a stable index-based grid. Villagers in `villager_queue` are deliberately excluded (queued for production, not yet on the map). Confidence is `1.0` (ground truth). Same `state` + same dims + same seed ⇒ identical output.
- `detection.inference.mock.mock_detect_from_world(screenshot, id_factory, world_state) -> list[DetectedEntity]` — sibling of `mock_detect()` that delegates to `render()`. Use this where the real-game tier would call `mock_detect()`.

Example:

```python
from evaluation.world_sim import WorldState, render

state = WorldState(
    food=200.0, wood=200.0, gold=0.0, stone=0.0,
    population=5, pop_cap=25, age="Dark Age",
    buildings=["mill"], villager_queue=[], age_up_ticks_remaining=0, turn=0,
)
entities = render(state, 1920, 1080)  # list[DetectedEntity], confidence=1.0
```

**Schema lock.** `tests/test_detector.py::TestSyntheticRenderSchemaContract` is parametrized over both `mock_detect` (legacy) and `mock_detect_from_world` (new), asserting 10 invariants on each (id non-empty, class_name in canonical YOLO list, bbox well-ordered and within dims, center inside bbox, confidence ∈ [0,1], area > 0, `to_dict()` keys, sort order, id uniqueness) plus a state-sensitivity test (`population=15` yields 7 more villager entities than `population=8`). Any future drift between the two perception surfaces fails CI.

**Real-game tier impact: zero.** Nothing in `gameplay_agent/` was modified; the existing `mock_detect()` keeps its frozen Dark-Age fixture behavior. Synthetic-arena callers (Phase 2 and beyond) reach for the new function explicitly.

## Documentation

See [docs/index.md](docs/index.md) for the full table of contents.

- **Gameplay agent**: [overview](docs/agent/overview.md), [perception](docs/agent/perception.md), [tracking](docs/agent/tracking.md), [decision loops](docs/agent/decision-loops.md), [actions and execution](docs/agent/actions-and-execution.md), [LLM providers](docs/agent/llm-providers.md), [prompts and context](docs/agent/prompts-and-context.md), [game knowledge](docs/agent/game-knowledge.md).
- **Detection**: [entity detector](docs/detection/detector.md), [serving and evaluation](docs/detection/serving-and-evaluation.md), [training](docs/detection/training.md), [labeling](docs/detection/labeling.md), [sprite extraction](docs/detection/sprite-extraction.md).
- **Synthetic arena**: [overview](docs/arena/overview.md), [world sim](docs/arena/world-sim.md), [ranking](docs/arena/ranking.md), [event broker](docs/arena/event-broker.md), [event log and replay](docs/arena/event-log-and-replay.md).
- **Arena web**: [architecture](docs/web/architecture.md), [run viewer](docs/web/run-viewer.md), [running locally](docs/web/running-locally.md).
- **Autoresearch**: [overview](docs/autoresearch/overview.md), [mutation and memory](docs/autoresearch/mutation-and-memory.md).
- **Why decisions were made**: [Architecture Decision Records](docs/adr/) (broker-first, Redis Streams, basedpyright, Bradley-Terry, arena UI stack).
- **Operational checklists**: [Runbooks](docs/runbooks/) (deployment, Windows VM bring-up, detector retraining, baseline experiments, Redis ops, switching broker backend, debugging a stuck fork).
- **Deployment**: [deployment runbook](docs/runbooks/deployment.md) (first-time setup on a Windows VM or native macOS).
- **Background**: [appendix](docs/appendix/) (YOLO, event brokers and Redis Streams, Bradley-Terry) and the [glossary](docs/glossary.md).
- **Detection internals**: [packages/detection/README.md](packages/detection/README.md).

## License

MIT
