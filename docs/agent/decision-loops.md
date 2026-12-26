# Decision loops

Three roles decide what the agent does, and all of them read the same immutable perception frames. The TypeSafe policy picks routine actions from a catalog of what is possible right now. An LLM strategist sets goals in the background. An LLM executor acts only on an alarm, a tactical handoff or a recovery trigger.

## In short

- Three asyncio loops run side by side, so a slow LLM call does not stop the agent from seeing the game or taking routine actions.
- The policy can only choose from [actions that are feasible now](#the-feasible-action-catalog), so it cannot invent one or pick one it cannot pay for.
- Advice is checked again on the newest frame. When it is late, stale or unsure, a [deterministic fallback](#the-deterministic-fallback) picks instead.
- Idle villagers and an idle Town Center are [obligations](#obligations-the-policy-cannot-decline): after 5 s they run first, because the policy once skipped an overdue villager for 18 s.
- The LLM executor wakes for [three triggers only](#the-deliberate-loop), and the game stops after three recovery cycles without progress.

## Roles and clocks

| Role | Runs | Produces |
|---|---|---|
| Policy | On each frame, at most one request per 0.5 s | One catalog action and an allocation focus |
| Strategist | In the background, [every 25 s or sooner](#when-the-strategist-runs) | Goals and a villager allocation |
| Executor | On an alarm, a tactical handoff or recovery | Tool calls, each checked before the next |

The act loop runs the policy. The deliberate loop starts the strategist and runs the executor. The third loop, [perceive](perception.md), produces the frames. They share one input lock, the goals and the action ledger, and the first loop to return ends the game. Perceive also ends it when it reads the [victory or defeat screen](perception.md).

The models are in [LLM providers](llm-providers.md#wire-selection-and-model-defaults).

## One routine decision

```mermaid
sequenceDiagram
    participant P as perceive_loop
    participant A as act_loop
    participant T as TypeSafe
    participant X as executor.py
    participant L as ActionLedger
    P->>A: frame n
    A->>A: state, feasible candidates, goals
    A->>T: advise(request)
    P-->>A: frames n+1, n+2
    Note over A: give up on alarm, other input,<br/>overdue obligation, 2 s timeout
    T-->>A: action, allocation focus, confidences
    A->>A: take input lock, rebuild candidates
    A->>X: catalog commands
    X->>L: pending operation
    P->>L: later HUD reading settles it
```

A newer frame alone never invalidates advice. The choice runs if it is still feasible on the frame that is current when the act loop takes the input lock.

The act loop works through one frame like this:

1. Skip the frame when an alarm is up or another loop holds the input lock.
2. Build a frozen `PolicyRequest`: state, feasible candidates, active goals, revisions and the last five failures.
3. Skip the model call when an obligation is overdue or a [reading](#readings-the-agent-takes-itself) is due.
4. Otherwise wait for advice, up to `AOE2_POLICY_TIMEOUT` (2.0 s). Give up early on shutdown, an alarm, another loop's input, or an obligation that became overdue.
5. Take the input lock and read the latest frame. An alarm or an input the frame has not seen ends the attempt as `superseded`.
6. Rebuild the candidates from that frame and [choose](#applying-or-rejecting-advice).
7. Run the action. `tactical_handoff` only sets an event for the deliberate loop.

Positions older than 5 s count as invalid here, which hides build and assign actions. The limit was 1 s until that hid them at 61% of decisions in a Mac game. The executor still takes a fresh view before it clicks.

## The feasible action catalog

The catalog has 98 entries, each with a cost, a minimum age, required buildings and key bindings.

| Kind | Entries |
|---|---|
| Buildings | 14 |
| Units | 13, `queue_villager` among them |
| Technologies | 57, the three age advances among them |
| `assign_<resource>`, `reassign_to_<resource>` | 4 each |
| `attack_<colour>` | 4: red, green, yellow, cyan |
| `tactical_handoff`, `wait` | 1 each |

The policy sees only the entries that are possible now. The filter judges what the game allows; goals and timing are left to the policy.

| Kind | Eligible only when |
|---|---|
| Any but `wait` | Not pending or held back; offered by the player's civilization; age reached; required buildings confirmed; the stock minus reservations covers the price. An unread stock counts as not enough; an unread age blocks research and anything past the Dark Age |
| Build | View valid; a villager idle or in view; same class not pending; one of each building except houses and farms. A house only when 2 or fewer population slots are left. A lumber camp needs a tree in view, a mining camp a gold or stone mine |
| Research | Not bought or pending; the upgrade before it in the line is finished. An age advance needs 2 buildings of the current age |
| Train | Population read and below the cap, pending units included. At most 2 villagers pending |
| Assign | An idle villager; no gather order pending; the resource in view; no gold or stone in the Dark Age |
| Reassign | No gather order pending; all worker counts read; the target resource at least one villager short of its share and another at least one over; both in view |
| Attack | Soldiers exist and are not known to be busy; that colour has a group on the minimap |
| `tactical_handoff` | An own military unit is in view |

Every colour but blue counts as an enemy. The player's civilization changes the list too: what it lacks or gets free is removed, prices are adjusted, and the unique unit appears once its price has been read from the castle.

| To reach | Two of |
|---|---|
| Feudal Age | Mill, lumber camp, mining camp, barracks |
| Castle Age | Archery range, stable, blacksmith, market |
| Imperial Age | Siege workshop, monastery, university, castle |

What each action does in the game is in [actions and execution](actions-and-execution.md). What the policy is asked, and how, is in [LLM providers](llm-providers.md#typesafe-policy-client).

## Applying or rejecting advice

The act loop takes the first match and logs `policy_advice_outcome` with the status and reason:

| Condition | Runs | Status | Reason |
|---|---|---|---|
| An obligation is overdue | The obligation | `fallback` | `obligation_overdue` |
| A reading is due | The reading | `reading` | `reading_due` |
| The policy timed out | Fallback | `timed_out` | `provider_timeout` |
| The policy failed | Fallback | `fallback` | The failure |
| Advice is for another frame | Fallback | `rejected` | `source_frame_mismatch` |
| Input, goals or age changed since | Fallback | `rejected` | `input_revision_changed`, `goal_revision_changed`, `age_changed` |
| The choice is no longer feasible | Fallback | `rejected` | `candidate_unavailable` |
| Confidence below 0.65 | Fallback | `rejected` | `low_confidence` |
| Same, but the fallback would only `wait` | The policy's choice | `applied` | `fallback_had_nothing` |
| Otherwise | The policy's choice | `applied` | `eligible_on_latest_frame` |

The threshold is `AOE2_POLICY_MIN_CONFIDENCE`. The allocation focus is judged separately: with advice that is not stale and a focus confidence of 0.65 or more, it applies even when the action is rejected. The log event also carries the policy's own pick, its confidence and its top three actions, so a run review can compare them with what ran.

## Obligations the policy cannot decline

There are two: an idle villager, and a Town Center with nothing in production. Once one has waited 5 s and its action is feasible, it runs before the policy is asked, while it is answering, or in place of its answer.

An idle villager goes to the resource furthest below its allocation share, or builds a farm when food is wanted and none is in view. Each attempt restarts the 5 s.

## Readings the agent takes itself

Some facts can only be read by looking them up in the game, so the act loop runs two readings that no model chooses:

| Reading | Due when |
|---|---|
| `read_unique_unit` | A castle stands and its unique unit is unread, or, in the Imperial Age, the elite upgrade's price |
| `read_army` | Soldiers exist and an enemy shows on the minimap: once, then every 30 s while the last look found none idle |

## The deterministic fallback

The fallback takes the first feasible match:

1. **Stalls.** `queue_villager` when the Town Center stalled; `assign_food`, `build_farm` or `build_mill` when food did.
2. **The top unmet goal**, for villagers, food workers, an age, an enemy (attack it) or a unit (train it).
3. **An idle villager**, sent to the most-wanted resource.
4. **A house**, when housing is needed.
5. **The next age**: the advance itself, then two buildings that count toward it.
6. **Villagers**, up to 30 ordered in the Dark Age and 35 in the Feudal Age, uncapped later.
7. **Army and economy**: barracks, archery range, stable, the age's units, then five economy technologies.
8. **`wait`.**

It never chooses `tactical_handoff`.

## Goals

The strategist's goals steer the policy and the fallback. When the goals or the allocation change, advice requested before the change is rejected. A game starts with three default goals: villagers to 10, 3 food workers, Feudal Age.

Each goal names a metric the agent can measure (`GoalMetric`, 16 names):

| Metrics | Progress |
|---|---|
| `villagers`, `population`, `military`, `<resource>_workers`, `food`, `wood`, `gold`, `stone` | Count against the target |
| `age`, `building`, `research` | Reached, standing or bought |
| `enemy` | The share of that colour's largest minimap area that is gone |
| `unit` | Units bought this game against the count, as in "knight 40". Losses are not seen |

An unread metric keeps its last progress.

## Villager allocation

The allocation is a target villager count per resource. Three writers set it, and the latest wins: the strategist, a confident policy focus (the default mix plus one on that resource), and these defaults:

| Age | Food | Wood | Gold | Stone |
|---|---|---|---|---|
| Dark | 3 | 2 | 0 | 0 |
| Feudal | 2 | 2 | 1 | 0 |
| Castle | 2 | 1 | 2 | 1 |
| Imperial | 1 | 1 | 2 | 1 |

The targets are then adjusted to the moment:

- Only food and wood are gathered in the Dark Age.
- Food under 60 puts everyone on food, or food 2 and wood 1 when wood is under 80 as well.
- In the Feudal Age, gold under 200 adds one gold slot.

Idle villagers go to the resource furthest below its share. A working villager moves only when the target is at least one short and its current resource at least one over, so a move never overshoots and is never undone by the next one.

## When the strategist runs

The deliberate loop checks on every tick and never starts a second call while one is in flight.

| Condition | Runs |
|---|---|
| No run yet, or the age changed since the last plan | At once |
| Alarm | At once, at most every 10 s |
| The last run failed, or every goal is met | 5 s after the last run started |
| Otherwise | `AOE2_STRATEGIST_PERIOD` (25 s) after the last run started |

A failed run keeps the current goals, or the defaults when no plan exists yet. What the strategist reads is in [prompts and context](prompts-and-context.md#strategist-input).

## Alarms

Three or more enemy military units in view raise the alarm. Only units in the 21 `THREAT_CLASSES`, detected at confidence 0.45 or higher and marked `ENEMY` by the ownership classifier, count.

During an alarm the act loop stands aside and drops advice in flight, the LLM executor takes over, the strategist may run early, and a priority-10 "Defend base" goal is added once.

## The deliberate loop

The deliberate loop starts the strategist when it is due and picks at most one trigger per frame:

```mermaid
flowchart TD
    F["Frame published"] --> H{"HUD-only frame?"}
    H -->|yes| N["No executor call"]
    H -->|no| A{"Alarm or<br/>tactical handoff?"}
    A -->|yes| ACT["provider.act<br/>14 tools"]
    A -->|no| R{"Recovery due?"}
    R -->|no| N
    R -->|yes| B{"Recovery budget left?"}
    B -->|yes| REC["provider.act_recovery<br/>6 tools, 3 actions"]
    B -->|no| S["Stop the game:<br/>essential_progress_unverified"]
```

Recovery is due after three failed actions in a row, or after 30 s without progress in food income or villager count, at most once per 30 s. A stall does not count while a villager or a gather order is still pending. The budget is three recovery cycles, and any progress resets it.

The model's tool calls take the input lock one at a time. The loop drops the rest of a response once other input has gone out, so the act loop keeps working while the model thinks. Output that is not a tool call is logged and never executed.

## Where the code lives

Paths are under `apps/agent/src/`.

| File | Holds |
|---|---|
| `game_loop.py`, `loops/context.py` | Starting and ending the loops; what they share |
| `loops/act.py`, `loops/deliberate.py` | The act loop and its choice; the deliberate loop and its triggers |
| `policy/catalog.py`, `policy/candidates.py` | The actions; which are feasible |
| `policy/controller.py`, `policy/reading.py`, `policy/fallback.py` | Obligations; readings; the fallback |
| `policy/allocation.py`, `goals.py` | Villager shares; goals and alarms |
| `strategist_phase.py`, `strategist_brief.py` | Running the strategist; the facts it plans from |
