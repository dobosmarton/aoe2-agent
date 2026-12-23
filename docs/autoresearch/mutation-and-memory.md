# Prompt mutation and memory

Two pieces of the [autoresearch](overview.md) loop call a model outside the game. `PromptMutator` proposes edits to a system prompt for the tournament. `MemoryChain` turns a finished game into short rules that the next game reads. Both use the memory model, `AOE2_MEMORY_MODEL` (see [LLM providers](../agent/llm-providers.md)).

## In short

- The memory chain runs after every valid scored game; the mutator is only used by the tournament, which [does not run today](overview.md#the-tournament).
- A memory is one first-person rule with a concrete threshold and a trigger, because "manage housing better" is no use next game ([writing memories](#writing-memories)).
- Memories are plain Markdown files, so you can read, edit or delete a bad one by hand.
- The mutator may only make small text replacements, but the code enforces less than the prompt asks for ([what the code enforces](#what-the-code-enforces)).

## Memory chain

```mermaid
flowchart TB
    A["valid game ends"] --> B["memory model writes<br/>0 to 3 rules"]
    B --> C["apps/agent/memories/<br/>NNN_title.md"]
    C --> D["next game loads them<br/>into the executor prompt"]
    D --> E["executor tags its reasoning<br/>[applied: title]"]
```

The code is `apps/agent/src/memory_chain.py`.

### Writing memories

`game_runner` calls `extract_memories` after a game with a valid score and at least one turn. The model gets the end reason, the scores, duration, peak population, highest age and the last ten turns. It answers with up to three notes:

| Field | Values |
|---|---|
| `type` | `strategy`, `economy`, `military`, `detection`, `failure` |
| `title` | Short snake_case |
| `content` | The rule ("I should..."), with one sentence of evidence |
| `applies_when` | Trigger in plain English, such as `food < 50` |
| `score_impact` | `positive`, `negative`, `neutral` |

Each note becomes `apps/agent/memories/<NNN>_<title>.md`, with the fields as frontmatter and the rule as the body. A note with no content, or with a title that already exists, is skipped. The game ID is always `unknown`, because no caller passes one. If the model call fails, the error is logged and the run continues.

### Reading memories back

The executor loads the notes once per game into the cached part of its system prompt, so they cost little per turn. Notes about mistakes come first (`negative`, then `positive`, then `neutral`), newest first, up to 20 notes and about 800 tokens. The prompt tells the model that a memory overrides a conflicting default rule. The details are in [prompts and context](../agent/prompts-and-context.md#cross-game-memory).

### Tracking which memories are used

When a memory drives a decision, the executor starts its reasoning with `[applied: title]`. The agent counts the tags, and the ledger has two columns for them, `memories_loaded` and `memories_used_count`.

**Both columns read 0 today, even when memories are in the prompt.** `game_loop` copies the list of loaded titles before the executor has loaded its prompt, so the list is empty and every tag is logged as `memories_applied_unknown`.

## Prompt mutator

The code is `apps/autoresearch/src/prompt_mutator.py`. `propose_changes` makes one model call and returns a list of edits, each with `description`, `old_text`, `new_text` and `rationale`. If the call or the parsing fails, the list is empty and the tournament ends with `no_candidates`.

### What the mutator is told

The request holds the full current prompt, the last two game traces, the latest component scores and a few failure hints. The instructions ask for edits that change at most five lines, fix one weakness each, use concrete thresholds and leave `## Output Format` and `## Game State Detection` alone.

Three parts of that request are out of date with the [current score](overview.md#how-a-game-is-scored):

- **Weights.** The prompt still says survival 30%, population 25%, age 20%, economy 15% and action success 10%.
- **Component scores.** It gets `population`, which is no longer scored and always reads 0, and not `age_speed`. The request says the lowest score is the best opportunity, which points at population.
- **Failure hints.** The empty `population` column makes the parsing fail, so the hint is always "No clear failure patterns".

### What the code enforces

| Check | Where | Effect |
|---|---|---|
| `old_text` is not empty and is in the prompt | `Orchestrator._candidate_applies` | Edit dropped before any game |
| `old_text` is in the prompt | `apply_change` | Edit refused |
| `old_text` starts inside a protected section | `apply_change` | Edit refused |

The gaps:

- The five-line limit is only an instruction. No code counts lines.
- An edit that starts before a protected section and runs into it is accepted.
- The tournament ignores a refusal, so a refused edit still costs a game, played on the unchanged prompt.
