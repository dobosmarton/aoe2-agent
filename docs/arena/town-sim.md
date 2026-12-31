# Town simulator

`just town-sim` plays the agent's real decision code in a small model of a town, its neighbours and their attacks. A game against the Standard AI takes one to three hours, and most faults show only late in it. The simulator starts where the fault begins, plays 8 to 90 minutes in one or two seconds, and repeats that from 20 random starts. The code is in `apps/agent/src/town_sim/`.

It is not the [world sim](world-sim.md), which is a Dark Age economy for comparing prompts and models. Here no model is called: the subject is the [needs and the arbiter](../agent/decision-loops.md).

## In short

- A scenario is a YAML file that says how the town starts, what happens to it, and what must hold at the end ([scenarios](#scenarios)).
- The decisions, the goals, the action ledger and its settlement are the real ones. The game, the screen and the mouse are the model's ([what is real](#what-is-real-and-what-is-not)).
- Most scenarios come from a fault seen in a recorded game. The older decider that lost the first of those games fails 23 of the 31 ([does it find faults](#does-it-find-faults)).
- A pass says that the decisions are sound in that situation. It doesn't prove that a hotkey works or that the agent wins, so a real game stays the last test ([limits](#limits)).

## Commands

```bash
just town-sim                                   # every scenario, 20 runs each, about 1 minute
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
| `town` | What stands at the start, how many idle villagers are `shut_in` between buildings, and how many `false_farms` only look like a free farm. Left out, it is the start of a game |
| `mines` | Gold and stone, with the distance from the base, the amount, whether anybody has seen them, and whether a camp finds room there |
| `enemies` | Neighbours with their size, their soldiers and when they raid. With `unit: knight` a raid is made of riders. With `glimpsed` only so many pixels show on the minimap, until soldiers come near |
| `dark_places` | How many other parts of the map nobody has seen |
| `goals` | Goals of the strategist, each from the minute `since`. Left out, a scripted strategist sets them by age |
| `events` | What happens at a minute: a lost building, a raid, ships beside the base, scouts that harm nobody, dead villagers, the end of a mine. A raid with `keeps_to` stays that far from the base, and with `glimpsed` only so many pixels of it show there |
| `checks` | What must hold at the end. The measures are listed in `town_sim/scenario.py` |
| `pass_share` | The share of the runs that must meet every check, 0.9 unless set |
| `clumsiness` | How often orders fail, against how often they did in the recorded games |

A range matters more than it looks. A rule that only fits one start passes a fixed scenario and fails in a game.

To add a scenario, take a fault from a [game report](../agent/actions-and-execution.md#game-report), write the minutes before it as a `town`, and check the result a player would want, not the action you expect. Then switch the rule off and make sure the scenario fails. `tests/test_town_sim.py` does that for 20 of them. Play new seeds as well before you trust a new rule: `--runs 40` adds 20 that you did not look at while you wrote it.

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

The times of the orders come from the game of 2026-12-29 at full speed, the first one that macOS did not slow down: 1.2 s to train a unit, 3 s for a building. With the rules the agent had then, the model gives the villagers and the ages of that game: 29 villagers at minute 10 against 28, the Feudal Age at 10.8 against 10.1, and the Castle Age at 17.0 against 17.6. The corrected rules are faster in the model. This is the number of villagers in the recorded game and in four simulated ones:

| Minute | Recorded | Simulated |
|---|---|---|
| 5 | 14 | 14 to 19 |
| 10 | 28 | 27 to 34 |
| 15 | 48 | 38 to 39 |
| 20 | 58 | 52 to 55 |

A raid ended the recorded economy after minute 20. The simulated games were won between minute 70 and 79.

## Does it find faults

A simulator that passes everything proves nothing, so it was tried on code with known faults:

- **The older decider** lost the first game against the Standard AI. It fails 25 of 33 scenarios, and `whole_game` in all 20 runs. In a few of them, such as `unseen_enemy`, it never had the action that is needed.
- **Single rules switched off**: without the rule, `age_in_a_long_alarm`, `army_away`, `army_in_a_won_town`, `army_in_the_fog`, `castle_with_a_crew`, `early_army_goals`, `false_farms`, `far_unknown_town`, `few_raiders_stay`, `group_outside_the_base`, `many_idle`, `mine_without_room`, `near_enemy_first`, `raid_before_the_army`, `scouts_in_the_base`, `ships_at_the_shore`, `shut_in_villager`, `strong_neighbours`, `tower_before_the_castle` and `villagers_killed` fail. `no_gold_left` and `riders_in_the_base` pass now even without the rules they led to, because newer rules reach the same end; the unit tests still guard those rules. `ships_at_the_shore` fails only without both of its rules: the one that keeps the army out of the water, and the one that lets it leave while a few enemies are near.
- **Faults nobody had named**: `no_gold_left` and `unseen_gold` failed when they were new. Trade for a missing resource had the lowest class, so it waited while other work went on, and thousands of wood lay unused beside almost no gold. An army that had won also stood in the empty town for about 3 minutes. Both are corrected.
- **The weak spots**: `strong_neighbours`, the game lost on 2026-12-29 at minute 36, passes in 188 of 200 runs. Before the rules this game led to, the base survived in 11 of 40 runs. `far_unknown_town`, the game lost on 2026-12-30 at minute 28, passes in 172 of 200 runs. With the old size of an attack it passes in 11 of 100. The `pass_share` of both is 0.7.

`army_in_the_fog`, `group_outside_the_base`, `last_villagers`, `lost_building`, `lost_production`, `raid_with_full_bank`, `ships_at_the_shore` and `villagers_killed` pass with both deciders. For `army_in_the_fog`, `group_outside_the_base`, `ships_at_the_shore` and `villagers_killed` a switched-off rule shows what they guard; the others only guard against a step back.

Three scenarios play the second game of 2026-12-30 again, with the rules of the same evening and without them:

| Scenario | What happens | With | Without |
|---|---|---|---|
| `early_army_goals` | The strategist asks for a barracks, a stable and soldiers in the Feudal Age | 58 of 60 | 32 of 60 |
| `near_enemy_first` | The strategist asks for the far enemy first | 40 of 40 | 0 of 40 |
| `raid_behind_the_army` | About 25 riders come while the army is at another town | 54 of 60 | 43 of 60 |

The last one is about chance as much as about the guard, so its `pass_share` is 0.7 and unit tests guard the rule.

Three come from the game won on the same day:

| Scenario | What happens | With | Without |
|---|---|---|---|
| `shut_in_villager` | One idle villager stands between buildings and goes nowhere | 38 of 40 | 0 of 40 |
| `castle_with_a_crew` | A castle must stand within 1.8 minutes | 38 of 40 | 0 of 40 |
| `few_raiders_stay` | 3 to 5 enemies ride around in the base, and a large raid comes later | 59 of 60 | 7 of 60 |

Without its rule, `shut_in_villager` spends 225 orders in 12 minutes on idle villagers, and 103 with it. The castle stands after 1.2 minutes with a crew, and after 2.2 with one builder. In `few_raiders_stay` the first attack leaves after half a minute, and without the rule after 11. It changes nothing in `army_away`, `far_unknown_town`, `near_enemy_first`, `raid_behind_the_army`, `riders_in_the_base` and `strong_neighbours`: each passes as often with it as without it in 60 runs.

Two come from the game lost in the evening of that day, at minute 67:

| Scenario | What happens | With | Without |
|---|---|---|---|
| `age_in_a_long_alarm` | Enemies are near the base for 14 minutes, and the strategist asks for 80 soldiers before the Imperial Age | 60 of 60 | 17 of 60 |
| `army_in_the_fog` | After a raid about 30 soldiers stand outside the base, and the minimap shows one of them | 60 of 60 | 20 of 60 |

In `age_in_a_long_alarm` the Imperial Age comes after 4 minutes. In `army_in_the_fog` 11 soldiers fall, all of them against the raid, and 39 without the rule.

Two come from the game lost on 2026-12-31, at minute 28:

| Scenario | What happens | With | Without |
|---|---|---|---|
| `false_farms` | Two things in view look like free farms, beside 7 real ones and 2,000 wood | 57 of 60 | 1 of 60 |
| `raid_before_the_army` | The bank pays for the Imperial Age, no soldier and no castle stand, and about 26 riders come | 57 of 60 | 33 of 60 |

In `false_farms` the town of the older rules reaches the Castle Age after 10 minutes or never, and after 8.5 with the rule. The simulator doesn't show whether the agent takes a false farm for a real one: `tests/test_farm_watch.py` guards that.

Barracks that go up while the Castle Age is still researched were tried as well. They give more soldiers and a later castle, and the base survives the raid of that game no more often: 28 of 42 runs, against 32 without them and 39 with the rule above.

`army_away` passes in 168 of 200 runs, and in 41 when nobody calls the army home, so its `pass_share` is 0.7. Since the rules of 2026-12-30 the base often survives without the recall, because its villagers gather for a castle. So the check asks for 68 of the 72 villagers, and not for 60.

## Limits

- The handlers that press keys and click are replaced, so an order that goes out against an old reading of the screen is not found here. In the game of 2026-12-29 one more key before each order made every order to train a unit fail. `tests/test_orders_reach_the_game.py` guards that: it runs each unit, research and trade through the real handlers, against a fake window (`tests/game_window.py`) that shows a change only once the screen is read again. Orders to build are not part of it; the [screen simulator](screen-sim.md) plays those.
- Fights are sums of strength. Which unit beats which counts only against riders, and only roughly: for its price a spearman is worth 1.2 times as much there, and an archer 0.4 times.
- Placement always finds ground or fails at random. Whether a farm lands beside a mill is not checked here.
- An enemy grows and raids by its numbers. It doesn't adapt or rebuild, and it scouts only where an event says so.
- A limit in a check is a choice. Change it when a recorded game shows a better one, not to make a scenario pass.
