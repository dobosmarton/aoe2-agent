# Synthetic arena

The synthetic arena compares prompt and model variants on a small in-memory model of the AoE2 economy, with no game, VM, screenshots or detector. Each variant is a named profile. The arena plays every profile from the same starting state for a fixed number of turns, records every event to a DuckDB file, and prints a comparison. The CLI is `aoe2-arena`, in `apps/arena/src/`.

## In short

- One turn is one model call: the model reads the state as a line of text and answers with a JSON list of actions, which keeps a comparison cheap and limited to the prompt and the model ([how a variant plays](#how-a-variant-plays)).
- `smoke` checks the plumbing without an API key, `race` plays one game per profile, and `rank` repeats games over several starts because single games disagree ([commands](#commands)).
- Every event passes through a broker into DuckDB, so a run can be replayed, watched live and forked from any turn ([events and the web UI](#events-and-the-web-ui)).
- A result says which prompt or model handles this small economy better, not how well the full agent plays ([what a result does not tell you](#what-a-result-does-not-tell-you)).

## Commands

| Command | `just` recipe | Default profile file | Model calls | Prints |
|---|---|---|---|---|
| `aoe2-arena smoke` | `just arena-smoke` | None: built-in `mock-a` and `mock-b`, 10 turns | None | Results table |
| `aoe2-arena race [profile.yaml]` | `just arena-race [profile]` | `apps/arena/src/profiles/v1.yaml` | One per turn per profile | Results table |
| `aoe2-arena rank [profile.yaml]` | `just arena-rank [profile]` | `apps/arena/src/profiles/ranking-v1.yaml` | Every profile, on every scenario, for every round | Bradley-Terry ratings with 95% intervals |

- **`smoke`**: run it after changing arena, world-sim, event-log or broker code. It still goes through the broker and DuckDB.
- **`race`**: watch two or more profiles play one game each from the standard start.
- **`rank`**: use it when the comparison has to hold up statistically. It prints a cost estimate and asks `Proceed? [y/N]` when run from a terminal. See [ranking](ranking.md).

`race` and `rank` stop with `error: AOE2_LLM_API_KEY not set` before spending anything if the key is missing. `just arena-race-redis` and `just arena-rank-redis` select the Redis broker, so a separate web server can show the run live.

## Profiles

A profile file is YAML, validated by the Pydantic models in `apps/arena/src/config_profile.py`. `race` reads `turns` (default 50) and at least two `profiles`; `rank` adds the fields listed in [ranking](ranking.md#configuration). Each profile has:

| Field | Default | Meaning |
|---|---|---|
| `name` | required | Label in the results table and in every `turn_start` event |
| `model` | `gpt-6-luna` | Model name sent to the API, also used for pricing |
| `temperature` | unset | 0 to 1. Unset means the field is not sent |
| `prompt_variant` | `strategy` | Key into `PROMPTS` in `apps/arena/src/prompts.py` |
| `wire` | `openai` | `openai`, `zen` or `anthropic` (see [LLM providers](../agent/llm-providers.md)) |
| `base_url` | unset | Endpoint override for the `openai` and `zen` wires |

All profiles share the one `AOE2_LLM_API_KEY`, so a run can only mix models from one vendor.

There are two prompt variants. Both list the available actions and ask for a JSON array only. `bare` adds a one-line goal. `strategy` adds the four age-up prerequisites and a rule for when to stop queueing villagers. To add a variant, add a key to `PROMPTS`.

> **Warning:** the two shipped files set a `temperature` (0.0 in `v1.yaml`, 0.5 in `ranking-v1.yaml`) on `gpt-5.6-luna`. Comments in `config_profile.py` and `wire_openai.py` record that the gpt-5.6 models reject every value except 1, and the arena does not catch the API error. Delete the `temperature` lines before using these files with that model.

## How a variant plays

```mermaid
flowchart TB
    CLI["aoe2-arena<br/>race, rank or smoke"] --> L["synth_game_loop<br/>one per profile"]
    L <-->|"state in, actions out"| I["model call<br/>or mock"]
    L <-->|"actions in, new state out"| WS["world_sim"]
    L -->|events| B["EventBroker"]
    B --> D[("DuckDB log")]
    B -->|"live CLI runs, Redis only"| API["aoe2-arena-web"]
    D -->|"finished runs"| API
    API --> UI["dashboard"]
```

The profiles of a race run concurrently, each in its own `synth_game_loop` with its own model client and `run_id`. `race` and `smoke` start from 200 food, 150 wood, no gold or stone, population 8 of 25, Dark Age, no buildings. `rank` uses its [scenarios](ranking.md#scenarios) instead.

On each turn the loop:

1. Sends the variant's system prompt and the state as one line of text, with no tools and at most 256 output tokens. The exact line is in [world sim](world-sim.md#what-the-model-sees).
2. Parses the reply as a JSON array of actions. If the whole reply is not one, it tries the text from the first `[` to the last `]`. If that fails too, the turn has no actions.
3. Applies the actions, then advances the world one turn.

`smoke` replaces the model with a stub that returns no actions at zero cost.

`race` and `smoke` end with one row per profile, sorted by final population: age, population, food, wood, building count, action count, cost and turns.

## Events and the web UI

Each command writes one file, `logs/arena/<YYYY-MM-DD>/<race|smoke|rank>-<HHMMSS>.duckdb`, that holds every run it played.

| To learn about | Read |
|---|---|
| How events reach the log and live viewers | [Event broker](event-broker.md) |
| Event types, the file format, replay and forking | [Event log and replay](event-log-and-replay.md) |
| Starting the web server and dashboard | [Running locally](../web/running-locally.md) |
| What the dashboard shows | [Run viewer](../web/run-viewer.md) |

## What a result does not tell you

The arena shares four things with the `gameplay_agent` package: the turn loop (`synth_game_loop`), the model wires, the price table and the API key. It has its own prompts, and it does not run the executor's tool loop, the strategist, the TypeSafe policy, perception or the action executor. A result compares prompts and models on one economy decision per turn. To test the agent's own decisions without a game, use the [town simulator](town-sim.md). To measure the full agent, play scored games with [autoresearch](../autoresearch/overview.md).

## Optional Docker stack

The CLI needs nothing running with the default in-process broker. `just arena-infra-up` starts the `aoe2-arena` stack from `docker-compose.yml`:

| Service | Host port | Used for |
|---|---|---|
| `redis` | none | The Redis broker backend, and Langfuse |
| `langfuse-web`, `langfuse-worker` | `127.0.0.1:3000` (web) | Langfuse UI and API |
| `langfuse-db`, `clickhouse`, `minio` | `127.0.0.1:9000` and `9001` (MinIO) | Langfuse storage |
| `otel-collector` | none | Receives OTLP inside the compose network and prints it |

Only Redis is used by code in this repository, and only with `ARENA_BROKER_BACKEND=redis`. Nothing sends traces to Langfuse or the collector yet. Compose does not publish the Redis port, so [expose it](../runbooks/redis-broker-ops.md#reach-redis-from-the-host) before pointing the arena at it. `just arena-infra-down` stops the stack, `arena-infra-nuke` also deletes its volumes, and `arena-infra-logs` and `arena-infra-status` inspect it. `.env.example` lists the required secrets.
