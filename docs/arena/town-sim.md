# Town simulator

`just town-sim` plays the agent's real decision code in a small model of a town, its neighbours and their attacks. A game against the Standard AI takes one to three hours, and most faults show only late in it. The simulator starts where the fault begins, plays 8 to 90 minutes in one or two seconds, and repeats that from 20 random starts. The code is in `apps/agent/src/town_sim/`.

It is not the [world sim](world-sim.md), which is a Dark Age economy for comparing prompts and models. Here no model is called: the subject is the [needs and the arbiter](../agent/decision-loops.md).

## In short

- A scenario is a YAML file that says how the town starts, what happens to it, and what must hold at the end ([scenarios](#scenarios)).
- The decisions, the goals, the action ledger and its settlement are the real ones. The game, the screen and the mouse are the model's ([what is real](#what-is-real-and-what-is-not)).
- Most scenarios come from a fault seen in a recorded game. The older decider that lost the first of those games fails 13 of the 18 ([does it find faults](#does-it-find-faults)).
- A pass says that the decisions are sound in that situation. It doesn't prove that a hotkey works or that the agent wins, so a real game stays the last test ([limits](#limits)).

## Commands

```bash
just town-sim                                   # every scenario, 20 runs each, about 40 s
just town-sim lost_building army_away           # only these
just town-sim lost_building --runs 100          # more starts
just town-sim lost_building --seed 7            # one run, minute by minute
just town-sim lost_building --decider ladder    # the older decider
```

The command ends with 1 when a scenario fails. Each check is listed with its median over the runs and the seeds that did not meet it:

```text
FAIL  no_gold_left                  70% of 20 runs
        gathered_lately gold >= 700                 median   931.0  not in seeds 1, 5, 13, 15
        minutes_short gold <= 1                     median     0.4  not in seeds 1, 2, 5, 13, 15, 19
```

A seed always gives the same run. To see why a seed failed, play it with `--seed`. To see why the agent chose something at one minute, record the run and [ask the replay](../agent/decision-loops.md#recorded-decisions):

```bash
just town-sim no_gold_left --seed 5 --record states.jsonl
just replay-decisions states.jsonl --at 14
```

## Scenarios

The files are in `apps/agent/src/scenarios/towns/`. A number can be a range, and each seed draws its own value from it.

```yaml
name: lost_building
about: >-
  2026-12-27, first game: the stable was destroyed at minute 38 and never built again.
minutes: 18
town:
  age: Castle Age
  bank: {food: [1200, 2500], wood: [1000, 2500], gold: [900, 2000], stone: [100, 400]}
  workers: {food: 24, wood: 20, gold: 14}
  buildings: {town_center: 1, house: 18, stable: 1, barracks: 1}
enemies: [{color: red}]
goals:
  - {metric: unit, target: 120 knight, priority: 8}
events: [{minute: [2, 5], lose: stable}]
checks:
  - {measure: minutes_missing, of: stable, at_most: 5}
```

| Field | Meaning |
|---|---|
| `town` | What stands at the start. Left out, it is the start of a game |
| `mines` | Gold and stone, with the distance from the base, the amount, whether anybody has seen them, and whether a camp finds room there |
| `enemies` | Neighbours with their size, their soldiers and when they raid. With `unit: knight` a raid is made of riders |
| `dark_places` | How many other parts of the map nobody has seen |
| `goals` | Goals of the strategist, each from the minute `since`. Left out, a scripted strategist sets them by age |
| `events` | What happens at a minute: a lost building, a raid, ships beside the base, dead villagers, the end of a mine |
| `checks` | What must hold at the end. The measures are listed in `town_sim/scenario.py` |
| `pass_share` | The share of the runs that must meet every check, 0.9 unless set |
| `clumsiness` | How often orders fail, against how often they did in the recorded games |

A range matters more than it looks. A rule that only fits one start passes a fixed scenario and fails in a game.

To add a scenario, take a fault from a [game report](../agent/actions-and-execution.md#game-report), write the minutes before it as a `town`, and check the result a player would want, not the action you expect. Then switch the rule off and make sure the scenario fails. `tests/test_town_sim.py` does that for seven of them. Play new seeds as well before you trust a new rule: `--runs 40` adds 20 that you did not look at while you wrote it.

## What is real and what is not

```mermaid
flowchart LR
    W["world<br/>town, mines, neighbours"] -->|"resource bar, minimap, view"| S["PolicyState<br/>through the action ledger"]
    S --> D["needs and arbiter<br/>decide()"]
    D -->|order| H["hands"]
    H -->|"price, work, fights"| W
    H -->|"the same notes as in a game"| S
```

- **Real**: `decide`, the allocation of villagers, `GoalManager`, the ledger with its purchases, reservations and beliefs, and the settlement of each action.
- **Modelled**: gathering, building, training, mines that end, fights, raids, and how long each order takes. An order fails about as often as it did in the game of 2026-12-28.
- **Left out**: capture, detection, OCR, clicks, the LLM strategist and Jev's probabilities. A script stands in for the strategist.

The numbers come from the recorded games. This is the number of villagers in the game won on 2026-12-28, and in four simulated games:

| Minute | Recorded | Simulated |
|---|---|---|
| 5 | 17 | 15 to 17 |
| 10 | 29 | 27 to 30 |
| 20 | 51 | 47 to 54 |
| 30 | 68 | 64 to 68 |
| 35 | 79 | 76 to 80 |

The recorded game was won at minute 87, the simulated ones between 69 and 82.

## Does it find faults

A simulator that passes everything proves nothing, so it was tried on code with known faults:

- **The older decider** lost the first game against the Standard AI. It fails 13 of 18 scenarios, and `whole_game` in all 20 runs. In a few of them, such as `unseen_enemy`, it never had the action that is needed.
- **Single rules switched off**: without the rule, `army_away`, `army_in_a_won_town`, `many_idle`, `mine_without_room`, `no_gold_left`, `ships_at_the_shore` and `villagers_killed` fail. `riders_in_the_base` passes in 0 of 40 runs without the 3 rules it led to, and each of them alone makes a difference.
- **Faults nobody had named**: `no_gold_left` and `unseen_gold` failed when they were new. Trade for a missing resource had the lowest class, so it waited while other work went on, and thousands of wood lay unused beside almost no gold. An army that had won also stood in the empty town for about 3 minutes. Both are corrected.
- **Two weak spots are left**: `riders_in_the_base` passes in 57 of 100 runs, so its `pass_share` is only 0.3. In the others the riders kill too many villagers before the castle stands. `villagers_killed` passes with seeds 1 to 20, and in 75 of 80 runs with more of them. In the others the town doesn't recover in time.

`last_villagers`, `many_idle`, `ships_at_the_shore` and `villagers_killed` pass with both deciders. For the last three a switched-off rule shows what they guard; `last_villagers` only guards against a step back.

## Limits

- The handlers that press keys and click are replaced, so an order that goes out against an old reading of the screen is not found here. In the game of 2026-12-29 one more key before each order made every order to train a unit fail. `tests/test_orders_reach_the_game.py` guards that: it runs each unit, research and trade through the real handlers, against a fake window (`tests/game_window.py`) that shows a change only once the screen is read again. Orders to build are not part of it; the [screen simulator](screen-sim.md) plays those.
- Fights are sums of strength. Which unit beats which counts only against riders, and only roughly: for its price a spearman is worth 1.2 times as much there, and an archer 0.4 times.
- Placement always finds ground or fails at random. Whether a farm lands beside a mill is not checked here.
- An enemy grows and raids by its numbers. It doesn't scout, adapt or rebuild.
- A limit in a check is a choice. Change it when a recorded game shows a better one, not to make a scenario pass.
