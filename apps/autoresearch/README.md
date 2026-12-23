# Autoresearch (`autoresearch`)

Plays real games with the agent, scores them and keeps a ledger. A merge gate checks that ledger, and a tournament loop, inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch), is meant to evolve prompts against the scores.

## Commands

Start a game yourself first; nothing here launches AoE2.

```bash
just experiment "what changed" --time-budget 1200   # play one game, add one ledger row
just experiment-gate                                 # pass only if HEAD has a valid scored game
just autoresearch --max-experiments 5                # prompt tournaments (see the warning)
```

A scored game needs a working detector and a [game profile](../agent/README.md#game-profiles) with all three flags verified. The full procedure is in [record a scored game](../../docs/runbooks/baseline-experiments.md).

> **Warning:** `just autoresearch` does not work today. `prompt_mutator.py` edits `apps/autoresearch/prompts/system.md`, which does not exist; the agent's prompts are in `apps/agent/src/prompts/`. [The tournament](../../docs/autoresearch/overview.md#the-tournament) has the details.

## Code

| File in `apps/autoresearch/src/` | Holds |
|---|---|
| `game_runner.py` | Plays one game, scores it, saves memories and a trace |
| `metrics.py` | `GameScore` and its weights |
| `experiment_log.py`, `experiment_gate.py` | The ledger, `experiments/results.tsv`, and the merge gate |
| `orchestrator.py`, `pareto.py` | The tournament and its Pareto frontier |
| `prompt_mutator.py` | Model-proposed prompt edits, with protected sections |
| `trace.py` | Short per-game traces for the mutator |
| `config.yaml` | Not read by any code; settings come from CLI flags and constants |

The ledger is ignored by git and stays on the machine that played the games. Cross-game memory (`memory_chain.py`) lives in `gameplay-agent`.

## Autoresearch or the arena?

| | `just arena-rank` | Autoresearch |
|---|---|---|
| World | Synthetic economy | Real AoE2 |
| Compares | Profiles you wrote | Commits, or proposed prompt edits |
| Evidence | Many games, 95% intervals | A few games, no intervals |
| Needs | An API key | The game, a detector and someone to start each match |

## Read more

- [Autoresearch overview](../../docs/autoresearch/overview.md): scoring, ledger, gate and tournament
- [Mutation and memory](../../docs/autoresearch/mutation-and-memory.md)
