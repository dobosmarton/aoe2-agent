# AoE2 LLM Agent

An AI agent that plays Age of Empires II: Definitive Edition from the screen. A YOLO detector and local OCR turn each frame into text, three AI roles decide what to do from that text, and the agent plays with mouse and keyboard. None of these roles ever gets a screenshot.

The repository also holds the tools around the agent: detector training and serving, a synthetic arena for comparing prompts and models, a web viewer for arena runs, and a runner that scores real games.

**Documentation:** [aoe2.martondobos.com/docs](https://aoe2.martondobos.com/docs), or [docs/index.md](docs/index.md) in this repository.

## How it works

```mermaid
flowchart TB
    GAME["AoE2 window"] -->|frames| SEE["Perceive<br/>YOLO detector, tracker, HUD OCR"]
    SEE -->|text facts| ACT["Act<br/>needs, TypeSafe policy, arbiter"]
    SEE -->|text facts| THINK["Deliberate<br/>strategist and executor LLMs"]
    THINK -->|goals| ACT
    ACT --> EXEC["Checks and action ledger"]
    THINK -->|tool calls| EXEC
    EXEC -->|mouse and keys| GAME
```

| Role | Default model | When it runs | What it decides |
|---|---|---|---|
| Strategist | `gpt-6.1-terra` | Every 25 s, and early on a new age or an alarm | Goals and how many villagers each resource gets |
| Policy | `jev-1.14.0` (TypeSafe) | On fresh frames, at most one request per 0.5 s | One action from a catalog of actions that are possible right now |
| Executor | `gpt-6-luna` | When the agent is stuck: three failures in a row, or no progress for 30 s | A way out, through guarded tools |

- **Slow models do not stall the game.** Perceiving, acting and deliberating run as separate loops. If the policy takes longer than 2 s, the agent picks from the same catalog by its own needs.
- **Advice is checked before it is used.** An answer runs only if its action is still possible on the newest frame.
- **Actions are verified, not assumed.** A per-game ledger settles each purchase against later screen readings and feeds failures back to the models.

The [agent overview](docs/agent/overview.md) covers this in full.

## Try it without the game

You need [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just). None of these commands needs an API key:

```bash
git clone https://github.com/dobosmarton/aoe2-agent.git
cd aoe2-agent
just install        # uv sync: every Python package, plus dev tools
just eval-all       # replay a scripted game through the real decision and execution code
just town-sim       # play the agent's decisions in simulated towns, about 1 minute
just arena-smoke    # run the synthetic arena with a mock model
```

To look at the arena run in the browser, install [Bun](https://bun.sh), start `just arena-web-dev` and `just arena-ui-dev` in two terminals, and open <http://localhost:5173>.

## Play a real game

You need AoE2: DE on Windows or macOS, an LLM key and a TypeSafe key.

1. Copy the environment template with `cp .env.example .env`, then set `AOE2_LLM_API_KEY` and `TYPESAFE_API_KEY`. OpenAI is the default vendor; `AOE2_LLM_WIRE` switches to `anthropic` or `zen`.
2. Download the detector weights, which are not in git, and set up the game window. The [deployment runbook](docs/runbooks/deployment.md) has the steps for a Windows VM with a Mac detection server, and for the native Mac game.
3. On a Mac, turn [Game Mode off](docs/runbooks/deployment.md#native-macos-game) for the game. With it on, macOS slows the agent down, and an order takes more than 3 times as long.
4. Start a skirmish, then run `just agent`.

All settings are listed in [configuration and startup](docs/agent/configuration.md).

## Find your way around

| I want to... | Read |
|---|---|
| Understand the agent | [Overview](docs/agent/overview.md), then [decision loops](docs/agent/decision-loops.md) |
| See how it reads the screen | [Perception](docs/agent/perception.md) and [tracking](docs/agent/tracking.md) |
| Use, train or serve the detector | [Entity detector](docs/detection/detector.md), [training](docs/detection/training.md), [serving](docs/detection/serving-and-evaluation.md) |
| Test its decisions without the game | [Town simulator](docs/arena/town-sim.md) and [screen simulator](docs/arena/screen-sim.md) |
| Compare prompts or models | [Synthetic arena](docs/arena/overview.md) and [ranking](docs/arena/ranking.md) |
| Replay and fork arena runs | [Run viewer](docs/web/run-viewer.md) |
| Score real games | [Autoresearch](docs/autoresearch/overview.md) |
| Know why something was built this way | [Decision records](docs/adr/) |
| Operate or debug it | [Runbooks](docs/runbooks/) |
| Look up a term | [Glossary](docs/glossary.md) |

## Repository layout

| Path | Contents |
|---|---|
| [`apps/agent`](apps/agent/README.md) | The gameplay agent |
| [`apps/detection-server`](apps/detection-server/README.md) | YOLO inference over HTTP |
| [`apps/arena`](apps/arena/README.md) | Synthetic arena CLI |
| [`apps/api`](apps/api/README.md) | Backend for replaying and forking arena runs |
| `apps/dashboard` | React viewer for arena runs |
| [`apps/autoresearch`](apps/autoresearch/README.md) | Scored games, the experiment ledger and prompt tournaments |
| `apps/landing` | The documentation site, built from `docs/` |
| [`packages/core`](packages/core/README.md) | Shared types |
| [`packages/detection`](packages/detection/README.md) | Inference, training, labeling and sprite extraction |
| [`packages/evaluation`](packages/evaluation/README.md) | Event broker, DuckDB log and world sim |
| [`packages/data`](packages/data/README.md) | Game reference database, not used at runtime |

Python is a uv workspace of nine members; the two frontends are a Bun workspace. Apps depend on packages, never the reverse.

## Develop

```bash
just install-all    # adds every optional extra, as CI does
just check          # ruff, basedpyright and pytest
just --list         # every other recipe
```

`uv run pre-commit install` runs the lint, format, type and lockfile checks on each commit.

## License

The code is MIT. The [published detector weights](https://huggingface.co/martondobos/aoe2-entity-detector) are AGPL-3.0, because they are fine-tuned from Ultralytics YOLO26n.
