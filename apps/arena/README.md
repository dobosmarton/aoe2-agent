# Synthetic arena (`arena`)

Compares prompts and models in an in-memory AoE2-lite economy: no game, no VM, no screenshots. Each run writes its full event log to a DuckDB file.

## Commands

```bash
just arena-smoke                   # mock model, no API key, no cost
just arena-race [profile.yaml]     # one game per profile, real model calls
just arena-rank [profile.yaml]     # repeated games, Bradley-Terry ratings with 95% intervals
```

`race` and `rank` need `AOE2_LLM_API_KEY`. `rank` prints a cost estimate and asks before it spends anything. Logs go to `logs/arena/<YYYY-MM-DD>/<label>-<HHMMSS>.duckdb`; view them with the [arena web app](../api/README.md).

> The shipped profiles, `v1.yaml` and `ranking-v1.yaml`, set a `temperature` on `gpt-5.6-luna`. The notes in `config_profile.py` say the gpt-5.6 models reject any value but 1, so remove `temperature` or change `model` before a paid run.

## Code

| File in `apps/arena/src/` | Holds |
|---|---|
| `__main__.py` | The `aoe2-arena` command |
| `race.py`, `ranking.py` | Concurrent races; ratings and bootstrap intervals |
| `invoke.py` | One model call per turn, or the mock |
| `scenarios.py` | Named starting states for ranking |
| `prompts.py` | Prompt variants, looked up by `prompt_variant` |
| `config_profile.py`, `profiles/` | Profile schema and the shipped YAML files |
| `metrics.py` | The results table |

The turn loop is `synth_game_loop` in `gameplay-agent`; the economy is `world_sim` in `packages/evaluation`.

## Conventions

- Profiles load into frozen Pydantic models, so a new YAML field needs a model field.
- Each profile builds its own `ChatWire` from its `wire` field and shares no client state. All profiles in a run share one API key, so they must use the same vendor.

## Read more

- [Synthetic arena overview](../../docs/arena/overview.md): commands and profile fields
- [Ranking](../../docs/arena/ranking.md)
- [World sim](../../docs/arena/world-sim.md)
- [Event broker](../../docs/arena/event-broker.md)
