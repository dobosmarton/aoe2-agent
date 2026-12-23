# Autoresearch

`apps/autoresearch` plays real games with the agent, scores each one from 0 to 1, and records the result in an experiment ledger. A merge gate can then require a scored game at the current commit. You can use both today. The prompt tournament, which is meant to improve the agent's prompt from game results, **does not run today**: it edits a prompt file that no longer exists, so `just autoresearch` stops before it proposes any edit.

## In short

- A score is mostly about reaching the next age, and how fast: age and age speed carry 65% of the weight ([how a game is scored](#how-a-game-is-scored)).
- A game counts only if the agent could verify its own actions and the game setup was declared as checked, so a lucky or misread game cannot pass the gate ([invalid games](#when-a-game-does-not-count)).
- The gate passes only with a valid game at the current commit, because offline tests do not show how a change plays ([merge gate](#merge-gate)).
- The tournament's design is to race a few small prompt edits, drop the weak ones early and keep at most one, because every game has to be started by hand ([the tournament](#the-tournament)).

## What you can run today

| Command | Does | Status |
|---|---|---|
| `just experiment "<description>" [args]` | Plays one game and adds one ledger row | Usable |
| `just experiment-baseline [n] [args]` | Plays `n` games (default 3) for the current commit | Usable |
| `just experiment-gate [--sha S] [--any]` | Fails without a ledger row at the commit | Usable |
| `just autoresearch [args]` | Runs prompt tournaments | [Broken](#the-tournament) |

Every game is a real AoE2 game that someone has started on the machine the agent controls. Nothing here launches the game. The step-by-step procedure is in [baseline experiments](../runbooks/baseline-experiments.md).

A recorded game needs a real detector: the run fails at the start if neither `AOE2_DETECTION_HOST` nor a local model is available. The agent itself is described in the [agent overview](../agent/overview.md).

## How a game is scored

| Component | Weight | Computed from |
|---|---|---|
| `age` | 0.40 | Highest age: Dark 0, Feudal 0.33, Castle 0.66, Imperial 1.0. A `victory` end counts as 1.0 |
| `age_speed` | 0.25 | `min(1, 600 / seconds to Feudal)`; 0 if Feudal was never reached |
| `economy` | 0.20 | Food gathered, divided by 5000, at most 1 |
| `action_success` | 0.10 | Confirmed economic actions divided by attempted ones |
| `survival` | 0.05 | Game seconds divided by 1200, at most 1 |

The weights are in `apps/autoresearch/src/metrics.py`. An earlier version weighted survival and population most, and ranked the only recorded game that reached Feudal third of 14, behind two games that never left the Dark Age.

### When a game does not count

A game is invalid if:

- **An action was never confirmed.** When the game ends, every placement, purchase, training order, research, age-up or villager assignment whose effect was not seen is marked uncertain. One is enough.
- **The setup was not verified.** The profile in `AOE2_GAME_PROFILE` must exist and have `roster_verified`, `hotkeys_verified` and `ownership_verified` set.

An invalid game is still scored and logged, with `accepted=false` and `(reverted)` instead of the git SHA, so the gate ignores it. `game_runner` exits with `Run invalid for scoring`.

A valid game also feeds the [memory chain](mutation-and-memory.md#memory-chain). Every game with at least one turn saves a trace of its last ten turns in `apps/autoresearch/experiments/traces/`, for the tournament to learn from.

## Experiment ledger

Each game adds a tab-separated row to `experiments/results.tsv` in the repo root. The ledger is ignored by git, so it exists only on the machine that plays the games.

A row holds the experiment ID, description, composite and component scores, end reason, turn count, `accepted`, git SHA, model error rate, latencies and, for tournaments, the candidate and round. Compare rows only when their `score_version` matches (currently 3).

## Merge gate

`just experiment-gate` prints `PASS:` or `FAIL:` and exits 0 or 1. It passes when the ledger has a row for the short SHA of HEAD, or of `--sha`. Invalid games carry no SHA, so they never satisfy it. `--any` only checks that the ledger is not empty. Run it on the machine that holds the ledger; CI does not run it.

## The tournament

> **Warning:** `just autoresearch` does not work today. `PROMPT_FILE` in `prompt_mutator.py` is `apps/autoresearch/prompts/system.md`, which is not in the repository. The agent's prompts are in `apps/agent/src/prompts/`. Reading the missing file raises an error before any edit is proposed.

The rest of this section describes the code as written.

```mermaid
flowchart TD
    A["recent ledger rows and traces"] --> B["model proposes<br/>3 prompt edits"]
    B --> D["play one game per edit"]
    D --> H["keep the best half,<br/>plus one all-round contender"]
    H --> I{"rounds and games left?"}
    I -- yes --> D
    I -- no --> J{"best mean close to<br/>best score so far?"}
    J -- yes --> K["commit the edit"]
    J -- no --> L["leave the prompt as is"]
```

1. **Propose.** The [prompt mutator](mutation-and-memory.md#prompt-mutator) suggests edits from the last two game traces and the latest scores. An edit whose text to replace is not in the prompt is dropped.
2. **Play.** Each surviving edit plays one game per round. The operator starts each game and presses Enter. The edit is committed for the game and reverted afterwards.
3. **Halve.** The top fraction by mean score survives. One more survives if no other candidate beats it on every score component (Pareto dominance), so an edit that is strong on one axis is not lost early.
4. **Decide.** The winner is kept if its mean is at least the best accepted tournament score minus 0.02. With no accepted row in the ledger that score is 0, so the first tournament always accepts.

| Flag | Default | Meaning |
|---|---|---|
| `--max-experiments` | unlimited | Tournaments to run |
| `--time-budget` | 1200 s | Length of each game |
| `--n-candidates` | 3 | Edits proposed |
| `--halving-rounds` | 2 | Rounds |
| `--keep-fraction` | 0.5 | Fraction kept per round |
| `--games-budget` | 6 | Most games per tournament |

### Other problems to fix before using it

- **The revert does not undo a trial.** It runs `git checkout --` after the trial was committed, which restores the trial text and not the original.
- **Invalid games count.** The tournament does not check `score_valid`.
- **The mutator gets the wrong picture of the score.** See [what the mutator is told](mutation-and-memory.md#what-the-mutator-is-told).
- **`config.yaml` has no effect.** No code loads `apps/autoresearch/src/config.yaml`, and its scoring weights are the old ones. Use the flags above.

## Related

- [Ranking pipeline](../arena/ranking.md) compares prompts in the synthetic arena, without real games.
