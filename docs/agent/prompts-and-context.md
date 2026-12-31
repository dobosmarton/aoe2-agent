# Prompts and context

Three model roles read text about the game: the executor, the strategist and the TypeSafe policy. This page shows what each one is told, where that text comes from, and how notes from earlier games get into it. When each role runs is in [decision loops](decision-loops.md).

## In short

- Every fact in a prompt comes from perception or the action ledger; nothing a model says is written back as game state.
- Unread values are marked as unknown in the policy input, the strategist brief and the executor state, so a model does not act on a number nobody saw.
- The executor's rules sit in [two cached system blocks](#executor-system-prompt), and only the per-turn facts are new.
- The strategist gets [facts and no advice](#strategist-input): it has to work out what is holding the agent back.
- After an autoresearch game a model writes up to three rules to itself, and [later games load them](#cross-game-memory) with priority over the default prompts.

## Prompt files

The files are in `apps/agent/src/prompts/`. Autoresearch edits them between games; see [mutation and memory](../autoresearch/mutation-and-memory.md).

| File | Read by | Content |
|---|---|---|
| `core.md` | Executor | Its role and triggers, what counts as observed state, tool boundaries, when to report `victory` or `defeat` |
| `hotkeys.md` | Executor | Navigation keys, build menus, unit commands, and every technology with its building, key and cost |
| `ages/dark.md`, `feudal.md`, `castle.md`, `imperial.md` | Executor | The split between economy and military for that age: what to build, train and research, the next age's requirements and what to do under attack |
| `strategist.md` | Strategist | The objective, how goals are used, game facts, the 16 goal metrics and the villager allocation |

The strategist's objective is to win by defeating the enemies with an army. The economy and the ages are the means. From the Castle Age on, a base that can defend itself comes before the next age. The file sets no build order.

`core.md` treats the context as the source of truth: the observed age is authoritative, and a successful keypress is not proof of a purchase. It tells the model to buy only through named tools, and the code refuses raw purchase keys.

A limit that the agent's own rules set has a name in the prompts, as in `$large_raid_guard`. `providers/prompt_facts.py` fills in the number from the code that enforces it. A test makes sure that every name is known. Before that, `castle.md` said that there is no tower, and `dark.md` asked for 30 villagers where the agent saves from 26 on.

The policy has no prompt file. Its input is [built in code](#routine-policy-input).

## Executor system prompt

The provider reads the files once per game and returns two blocks, both cacheable:

| Block | Text | Changes |
|---|---|---|
| 1 | `core.md` + `hotkeys.md` + [notes from earlier games](#cross-game-memory) | Never within a game |
| 2 | `ages/<age>.md` | On an age change |

A missing `core.md` falls back to a one-line prompt, and a missing age file to `dark.md`.

The age is the observed one from the frame, never one named in the context text, where a goal can already name the next age. While an age-up is researched, the prompt stays on the current age.

## Executor user turn

```mermaid
flowchart TB
    FRAME["Perception frame"] --> U3
    LEDGER["Action ledger"] --> U2
    LEDGER --> U3
    GM["Goals"] --> U4
    WM["Recent turns"] --> U6
    subgraph USER["User turn, top to bottom"]
        U1["Window size"] --> U2["Trigger and recent failures"]
        U2 --> U3["Detected entities and buildings"]
        U3 --> U4["Active goals"]
        U4 --> U5["Current game state"]
        U5 --> U6["Recent decisions"]
    end
    FRAME --> U5
```

| Section | Content |
|---|---|
| Header | Window size, centre and valid coordinate ranges |
| Trigger | `recovery`, or `alarm` and `handoff` with the [older decider](decision-loops.md#the-older-decider), plus the last five failures |
| Detected Entities | Up to 20 entities as `id: class [owner] at (x,y) [confidence]` |
| Villagers by job | Approximate counts, from which resource each villager stands near |
| Known buildings | Confirmed classes, pending placements, and sightings marked "unverified, NOT owned" |
| Feudal-Age buildings | Feudal Age only: how many Castle Age prerequisites are confirmed |
| Currently refused | What the executor will refuse this turn |
| Active Goals | The top 5 by priority with progress, and the last 3 completed |
| Current Game State | Resources, population, age, idle villagers, confirmed buildings, pending actions, reserved resources, what the bank keeps for a larger purchase, and which part of the economy stands still |
| Recent Decisions | The last 3 turns: reasoning cut to 100 characters, up to 5 actions |

The entity and building lines appear only when the frame has entities.

Inside the tool loop, the model sees each tool's outcome (`success`, `detail`) before its next call. `build`, `send_villager`, `send_all_idle` and a `press` that waits for a fresh view also return the first 20 detected entities.

The prompt code can also warn "Last N actions had NO EFFECT" after three such turns, but nothing in the live agent sets the field it reads, so the warning never appears.

## Strategist input

The strategist gets one system block, `strategist.md`, with no hotkeys, age file or notes. Its user turn contains:

| Part | Content |
|---|---|
| Alarm banner | Only while the base is under attack: the agent defends first, and the goals name what the defence lacks |
| Current game state | Resources and population |
| Entities and known buildings | The same lines the executor sees |
| Strategist brief | The facts below |
| Current goals | Each active goal with its progress, then the last 5 completed |

The brief reports facts and recommends nothing:

| Section | Content |
|---|---|
| Economy | Villagers per resource and idle, population and units in production, natural food in view |
| Danger and losses | Whether enemies move near or in the base, buildings lost or damaged, players that are out, enemies that attacks took nothing from, and needs that no action can serve, with the reason |
| Mines and stock | Each mine on the minimap with its distance and state; resources banked and not used |
| Buildings and research | Standing (with a count, as in "castle x2"), paid but unfinished, placed but unpaid, and what has been researched |
| Army | Soldiers, free population slots, how many soldiers an attack needs now, units bought this game, whether any soldier is idle |
| Enemies | Each colour on the minimap: its distance, how much of its peak area is left, and the last attack |
| Civilization | Its name, and its unique unit once read from the castle |
| Next age | The present age. Then the cost of the next one against the bank, how many required buildings stand, and whether the base is safe enough for it; or that it is paid for |
| Available actions | Every build, train and research action that is still open in this age, with cost and prerequisites. Not what was bought for good, and no army before the Castle Age |
| Failures | Recent failed actions |

The brief alone names the age. The game shows the next age as soon as it is paid, so the message once held two ages. In the game lost on 2026-12-31 the strategist also did not learn that the Imperial Age was paid: for 2.5 minutes it moved villagers to food for it.

The shape of its answer is in [LLM providers](llm-providers.md#strategist-provider).

## Routine policy input

The policy gets a JSON state and the actions that serve a need, each with a description and its immediate cost. Unknown values are `null`.

| Key | Content |
|---|---|
| `game` | Age, resources, population, buildings that stand or were lost, research, pending actions, reserved resources, danger at the base, visible classes, villager jobs and targets |
| `game.army`, `game.enemies` | Soldiers, whether any is idle, units bought and the last attack; each enemy's distance and remaining minimap area |
| `computed_signals` | `food_crisis`, `food_progress_stalled`, `town_center_progress_stalled`, `idle_assignment_pending`, `population_blocked` |
| `needs` | The most important needs, with the actions that serve them |
| `active_goals` | Name, metric, target, priority, progress |
| `recent_failures` | The ledger's last five failures |

How the candidates are chosen is in [decision loops](decision-loops.md#needs-and-the-ways-to-serve-them).

## Cross-game memory

Each note is one Markdown file in `apps/agent/memories/`, named `NNN_<title>.md`. The folder does not exist in a fresh checkout; the agent creates it. The files are plain text, so a bad note can be read and deleted.

```text
---
type: economy
title: build_house_at_pop_cap_minus_5
game_id: unknown
applies_when: Dark Age AND population >= (pop_cap - 5)
score_impact: negative
created: 2026-04-25T08:58:20+00:00
---

I should build a house the moment population reaches pop_cap minus 5. ...
```

```mermaid
flowchart TB
    RUN["Autoresearch game ends"] --> EX["A model writes 0 to 3 notes"]
    EX --> FILES["apps/agent/memories/"]
    FILES --> B1["Next game: executor system block 1"]
    B1 --> TAG["Reasoning starts with<br/>[applied: title]"]
    TAG --> MET["memories_used metric"]
```

### Writing notes

Only the autoresearch game runner writes notes, after a game with a valid score. The memory model gets the result, the score components and the last 10 turns. It is asked for first-person rules with concrete thresholds, and for none when nothing new happened. Empty notes and titles that already exist are skipped.

### Loading notes

Notes that hurt the score load first (`score_impact: negative`, traps to avoid), then positive, then neutral, newest first within each. Loading stops at 20 notes or about 800 tokens.

The header tells the model that a note overrides a conflicting rule in `core.md` or the age prompt, because it rests on evidence from the agent's own games. If loading fails, the agent logs it and plays without notes.

### Counting which notes were used

`core.md` asks the model to start its reasoning with `[applied: title]` when a note drove the action. The tag is stripped, and known titles are counted into the metrics snapshot and the experiment log.

**Known gap.** The game loop copies the list of loaded titles before the provider has filled it. With a fresh provider the list is empty, so every tag is logged as `memories_applied_unknown`. The list also includes notes that were cut for length.

## Where the code lives

Paths are under `apps/agent/src/`.

| File | Holds |
|---|---|
| `providers/executor_provider.py` | System blocks, age detection, the turn's header |
| `turn_phases.py`, `memory.py` | The executor's per-turn text; recent turns |
| `providers/strategist.py`, `strategist_brief.py` | The strategist's turn; the facts in it |
| `policy/request.py`, `providers/typesafe_policy.py` | The policy's request and JSON state |
| `memory_chain.py` | Writing and loading notes |

The reference database in `packages/data` is not part of any prompt; see [game knowledge](game-knowledge.md).
