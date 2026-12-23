# Ranking pipeline

`aoe2-arena rank` plays a set of prompt and model profiles against each other in the synthetic world and gives each one a Bradley-Terry rating with a 95% bootstrap confidence interval. The code is `apps/arena/src/ranking.py`. The statistics are explained in [Bradley-Terry and bootstrap intervals](../appendix/03-bradley-terry-and-bootstrap.md).

## In short

- Each profile plays every scenario several times, because model sampling makes a single game unreliable ([scenarios](#scenarios)).
- A final state is scored by age, then population, then food plus wood, so reaching the Feudal Age always beats a bigger Dark Age stockpile ([scoring](#scoring-a-race)).
- Only the order inside a race counts: a race becomes pairwise wins, and the wins become one rating per profile ([rating](#from-wins-to-ratings)).
- If two intervals overlap, the run has not separated those profiles; add rounds before claiming an order ([reading the output](#reading-the-output)).

## Running it

```bash
just arena-rank                                   # apps/arena/src/profiles/ranking-v1.yaml
just arena-rank path/to/other-ranking.yaml
just arena-rank-redis                             # same, on the Redis broker, to watch it live
```

The command exits if `AOE2_LLM_API_KEY` is unset. It then prints a cost estimate and, in a terminal, asks `Proceed? [y/N]`. **Without a terminal it starts straight away.** Every turn of every race goes to `logs/arena/<YYYY-MM-DD>/rank-<HHMMSS>.duckdb`.

The estimate assumes 215 input and 15 output tokens per turn at each model's list price. The shipped config makes 2,400 model calls, estimated at about $0.15. The event log records the actual cost.

`rank_with_mock` runs the same pipeline without a key, for tests.

## Configuration

| Field | Default | Meaning |
|---|---|---|
| `profiles` | required, at least 2 | The variants; fields are in [arena overview](overview.md#profiles) |
| `turns` | 60 | Turns per race |
| `scenarios` | `[]` | Scenario names; empty means all four |
| `rounds` | 5 | Times each scenario is replayed |
| `bootstrap_samples` | 1000, minimum 100 | Bootstrap resamples |
| `bootstrap_seed` | 42 | Makes the intervals reproducible |

The shipped `ranking-v1.yaml` compares the `bare` and `strategy` prompts on `gpt-5.6-luna`. Read the [temperature warning](overview.md#profiles) before running it.

## Scenarios

Each scenario in `apps/arena/src/scenarios.py` is a Dark Age start with no buildings, an empty queue, and no gold or stone.

| Name | Food | Wood | Population | Pop cap |
|---|---|---|---|---|
| `balanced` | 200 | 150 | 8 | 25 |
| `food-poor` | 80 | 200 | 8 | 25 |
| `wood-poor` | 300 | 40 | 8 | 25 |
| `late-start` | 120 | 120 | 6 | 20 |

## Scoring a race

```mermaid
flowchart TD
    A["each round, each scenario"] --> B["race: all profiles<br/>from the same state"]
    B --> C["score each final state"]
    C --> D["pairwise wins<br/>within each race"]
    D --> F["Bradley-Terry fit"]
    C --> G["bootstrap: resample scores,<br/>rebuild wins, refit"]
    F --> H["rating per profile"]
    G --> I["95% interval per profile"]
```

Races run one after another; the profiles inside a race run concurrently. `composite_score` turns a final state into a tuple that is compared left to right:

```python
(AGE_SEQUENCE.index(state.age), state.population, state.food + state.wood)
```

A profile is only compared with the others in the same round and scenario. Each strictly higher score is one win over that opponent, and a tie adds nothing to either side. `rank` accepts a different `score_fn`.

## From wins to ratings

- **Fit.** `_solve_bt` uses Hunter's Minorization-Maximization update. It first adds 0.5 wins in each direction for every pair, which keeps an undefeated profile's rating finite and lets an all-ties run solve. It stops when no strength moves by more than `1e-6`, and raises `RankingError` after 1000 iterations.
- **Rating.** The result is the log of each strength, shifted so the ratings average 0. A gap of `d` means the model expects the higher profile to win with probability `1 / (1 + exp(-d))`.
- **Interval.** `_bootstrap_ci` resamples the per-profile outcomes with replacement and refits each time; the interval is the 2.5th to 97.5th percentile. It resamples single outcomes, not whole races, so a resampled race can hold a profile twice or miss one. Resamples that do not converge are skipped.

## Reading the output

```
Rank  Profile                   Rating  95% CI                Wins/Total
```

`Wins` counts pairwise wins and `Total` is the number of races. With more than two profiles, a profile meets several opponents per race, so wins can exceed the total.

Each run stands alone: no rating carries over to the next one. The ratings and interval bounds are also stored in the log as `metric` events under the run ID `ranking`. That run has no turns, so the dashboard's experiment overview leaves it out, but the run list still shows it.

## Related

- [ADR 0004: Bradley-Terry ranking](../adr/0004-bradley-terry-ranking.md)
