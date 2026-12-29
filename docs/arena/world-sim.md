# World sim

`packages/evaluation/src/world_sim.py` is a small model of the AoE2 Dark Age economy. The arena drives it instead of the real game: a model reads the state and returns actions, and the sim applies them and advances one turn. It is coarse on purpose. It has enough economy to compare prompts and models cheaply and to catch regressions such as stuck loops or a failed age-up.

The agent's own decisions are tested in another model, the [town simulator](town-sim.md).

## In short

- The goal a model can reach is the Feudal Age, which needs a mill, a lumber camp, 22 population and 500 food at the same time ([actions and costs](#actions-and-costs)).
- Income is flat, +20 food and +15 wood per turn, so the only decision is what to spend it on ([differences from the real game](#differences-from-the-real-game)).
- An action the state cannot afford does nothing and gives the model no error, so a prompt that does not check prerequisites wastes turns.
- The economy has no randomness: differences between runs come from the model alone ([determinism](#determinism)).

## State

`WorldState` lives in `packages/core/src/world_state.py`, so other code can use the type without importing the simulator.

| Field | Type | Notes |
|---|---|---|
| `food`, `wood`, `gold`, `stone` | float | Stockpiles |
| `population` | int | Villagers on the map |
| `pop_cap` | int | Raised by houses |
| `age` | str | `Dark Age`, `Feudal Age`, `Castle Age` or `Imperial Age` |
| `buildings` | list of str | Building names; duplicates allowed |
| `villager_queue` | list of int | Turns left for each queued villager |
| `age_up_ticks_remaining` | int | 0 when no age-up is running |
| `turn` | int | Incremented once per turn |

The sim never changes a state in place: every function returns a modified copy. The event log stores a snapshot at the start of each turn, which is what [forking](event-log-and-replay.md#forking-a-run) restarts from.

## One turn

```mermaid
flowchart TD
    S[WorldState] --> I["model returns actions"]
    I --> A["apply each action"]
    A --> Q["villager countdowns -1<br/>finished ones join population"]
    Q --> G["age-up countdown -1<br/>advance age at 0"]
    G --> R["food +20, wood +15, turn +1"]
    R --> S
```

Actions apply before income, so a turn cannot spend what it is about to gather. The loop is `synth_game_loop` in `apps/agent/src/synth_game_loop.py`; the events it emits are in [event log and replay](event-log-and-replay.md#events).

## Actions and costs

| Action | Effect | Requirement |
|---|---|---|
| `{"type": "queue_villager"}` | Food -50; a villager arrives after 3 turns | Food at least 50 |
| `{"type": "build", "building_key": k}` | Pays the wood and adds the building; a house adds 5 to `pop_cap` | Known key, enough wood |
| `{"type": "press", "key": "z"}` | Food -500; the Feudal Age arrives after 6 turns | Dark Age, food at least 500, population at least 22, a `mill` and a `lumber_camp`, no age-up running |

| Key | Building | Wood |
|---|---|---|
| `q` | house | 25 |
| `w` | mill | 100 |
| `e` | mining_camp | 100 |
| `r` | lumber_camp | 100 |
| `a` | farm | 60 |
| `s` | blacksmith | 150 |
| `t` | dock | 150 |

Everything else is accepted and ignored: other key presses, unknown types, and the real agent's mouse actions. The model is not told that an action failed. The event log is: each `action_result` event has `state_changed`, which is false for an ignored or refused action.

## What the model sees

The model never sees entities. It gets the profile's system prompt and one line, built by `_state_to_prompt` in `apps/arena/src/invoke.py`:

```
food=200 wood=150 gold=0 stone=0 pop=8/25 age=Dark Age buildings=[none] queued_villagers=0 age_up=not started
```

Both prompt variants state the gather rates and list every action above except the dock.

## Differences from the real game

- Gathering is flat, whatever the villager count. Gold and stone never change.
- `pop_cap` is never enforced, although both prompts say it is. Villagers cost only food, so houses do not affect growth.
- Queued villagers all count down in parallel. A real Town Center trains one at a time.
- Only the Feudal Age is reachable: `press z` does nothing after the Dark Age.
- Buildings have no position, build time or builder. Apart from houses, the mill and the lumber camp, they do nothing.
- There is no map, enemy or military, and no way to lose.

## Determinism

The same state and actions always give the same next state. All variation between runs comes from the model, so the mock model behind `just arena-smoke` gives identical results every time.

## Parts the arena does not use

- `render(state, ...)` turns a `WorldState` into the `DetectedEntity` list that YOLO inference produces: a town center, one villager per unit of population and one entity per building, all with confidence 1.0. The layout is seeded with `seed`, or with `state.turn`, so it is reproducible. `mock_detect_from_world` in `packages/detection/src/inference/mock.py` wraps it, and `tests/test_detector.py` holds its output to the real entity schema.
- `init_from_fixture`, `state_to_fixture_inputs` and `evaluate_end_state` convert test fixtures and check end states. Only `tests/test_world_sim.py` calls them.
