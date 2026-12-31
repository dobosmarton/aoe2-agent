# LLM providers

The agent calls three model services. Two of them, the executor and the strategist, reach their model through a wire: an adapter that holds everything specific to one vendor's API, so the game logic can switch vendor without changing. The third, the routine policy, uses a TypeSafe client with its own interface.

## In short

- One environment variable, `AOE2_LLM_WIRE`, picks the vendor, and the [default models follow it](#wire-selection-and-model-defaults).
- Tools, turns and results have one vendor-neutral form, and [each wire converts them](#what-a-wire-does).
- No model gets a screenshot; every request is text.
- A failed call never ends the game: the executor waits one second, the strategist keeps its goals, and the act loop [decides without the policy](decision-loops.md#the-arbiter).
- Costs come from [one price table](#cost-accounting), and a model missing from it counts as $0.00.

## Provider, wire, vendor

```mermaid
classDiagram
    class ChatWire {
        <<Protocol>>
        tool_turn(request, tools)
        parse_structured(request, schema)
    }
    class TextCompleter {
        <<Protocol>>
        complete(system, user, max_tokens)
    }
    class PolicyAdvisor {
        <<Protocol>>
        advise(request)
    }
    ExecutorProvider --> ChatWire
    StrategistProvider --> ChatWire
    ChatWire <|.. AnthropicWire
    ChatWire <|.. OpenAIWire
    MemoryChain --> TextCompleter
    TextCompleter <|.. AnthropicTextCompleter
    TextCompleter <|.. OpenAITextCompleter
    PolicyAdvisor <|.. TypeSafePolicyAdvisor
```

All of it lives in `apps/agent/src/providers/`. `base.py` defines the vendor-neutral types, `wire_anthropic.py` and `wire_openai.py` implement them, and `wire_factory.py` is the only place a wire is chosen by name.

## Wire selection and model defaults

| `AOE2_LLM_WIRE` | Class | Endpoint |
|---|---|---|
| `openai` (default) | `OpenAIWire` | The OpenAI SDK default |
| `zen` | `OpenAIWire` | `https://opencode.ai/zen/v1` |
| `anthropic` | `AnthropicWire` | The Anthropic SDK default |

Any other name raises `ValueError` while `config` is imported, so the process stops before a game starts. `AOE2_LLM_API_KEY` is the credential for whichever wire is selected. `AOE2_LLM_BASE_URL` overrides the endpoint for `openai` and `zen` only.

Model defaults follow the wire, and a variable overrides each role. An empty override counts as unset.

| Wire | Executor (`AOE2_MODEL`) | Strategist (`AOE2_STRATEGIST_MODEL`) | Memory (`AOE2_MEMORY_MODEL`) |
|---|---|---|---|
| `openai`, `zen` | `gpt-6-luna` | `gpt-6.1-terra` | `gpt-6-luna` |
| `anthropic` | `claude-haiku-5-5` | `claude-sonnet-5-5` | `claude-haiku-5-5` |

The `--wire` flag of `aoe2-agent` swaps the executor's adapter only. Model names and the strategist still follow `AOE2_LLM_WIRE`. All variables are in [configuration](configuration.md).

## Request settings

| Setting | Value | Notes |
|---|---|---|
| `max_tokens` | 1536 executor, 2048 strategist | The strategist's limit counts reasoning, and a cut-off answer is a failed run |
| Temperature | `AOE2_TEMPERATURE`, unset by default | Unset means the field is omitted and the model applies its own default |
| Effort | `AOE2_EXECUTOR_EFFORT`: `low` (default), `medium`, `high` | Changes the tool loop only on the Anthropic wire, because the OpenAI wire always sends `none` there. The strategist always runs at `low` |
| Tool iterations | 7 per deliberate turn | `Config.max_tool_iterations` |
| Seed | `AOE2_SEED` | Parsed into `config.seed`, but nothing sends or reads it |

## What a wire does

A provider builds a `ChatRequest` and calls one of two methods. `tool_turn` runs one iteration of a tool loop and returns text, tool calls and token usage. `parse_structured` runs one call constrained to a Pydantic schema and returns the parsed model.

Tool schemas are written once, in Anthropic's shape, and the OpenAI wire converts them. Both wires serialise a tool result with the same function, so the model reads identical JSON whichever vendor serves it.

| | `AnthropicWire` | `OpenAIWire` |
|---|---|---|
| API | Messages | Chat Completions |
| System prompt | One text block per `SystemBlock` | Blocks joined into one system message |
| Tool results | One user message of `tool_result` blocks | One `tool` message per outcome |
| A reply sent back | Its content blocks as returned, thinking included | Rebuilt from its text and tool calls |
| Effort | `output_config.effort` on both calls | `reasoning_effort` on `parse_structured`; `none` on `tool_turn` |
| Refusal | `stop_reason == "refusal"` | `message.refusal` |
| Usage | Cache reads and writes reported | Cache reads subtracted from the prompt; cache writes are 0 |

Two details would make the next request invalid if they were wrong:

- Claude's thinking blocks must go back unchanged before the results of the tool calls they led to.
- The OpenAI wire keeps a tool call whose arguments do not parse, with empty arguments, because every `tool_call_id` needs an answer.

Both wires raise `ModelRefusedError` on a refusal. Retries of 429 and 5xx responses are left to the SDKs: 3 for the executor, 2 for the strategist.

## Executor provider

`ExecutorProvider` assembles the system prompt, runs the tool loop, executes each tool, and turns any failure into a safe result.

| Method | What it runs | Called on |
|---|---|---|
| `act` | Tool loop over all 14 tools | Alarm or tactical handoff, with the [older decider](decision-loops.md#the-older-decider) only |
| `act_recovery` | Tool loop over 6 tools, at most 3 tool actions | Recovery |

`plan` and `get_actions`, which can ask for one structured answer instead, have no callers outside the tests.

```mermaid
sequenceDiagram
    participant D as Deliberate loop
    participant P as ExecutorProvider
    participant W as ChatWire
    participant X as executor.py
    D->>P: act(context, gate)
    loop up to 7 iterations
        P->>W: tool_turn(request, tools)
        W-->>P: text, tool calls, usage
        loop each tool call
            P->>P: take input lock, check input revision
            P->>X: execute_action
            X-->>P: success, detail
        end
    end
    P-->>D: LLMResult
```

The loop ends when the model asks for no more tools, after 7 iterations, at the tool-action cap, or when other input has gone out since the frame the model saw. In the last case the remaining calls are dropped and `deliberate_tool_superseded` is logged.

- **Refused keys.** `press` accepts only `h`, `.`, `,`, `space`, `home`, `g`, `b`, `t` and the Ctrl go-to combinations. Any other key returns a failed result that tells the model to use a named action. The tools are listed in [actions and execution](actions-and-execution.md#tools-the-llm-executor-can-call).
- **Failed calls.** An exception becomes a result with one 1000 ms `wait` and `error=True`. These turns count into `llm_error_rate`, and the third in a row logs `executor_outage`.

## Strategist provider

`StrategistProvider` makes one `parse_structured` call per run. Its system prompt is `prompts/strategist.md`, with numbers such as the population limit and the castle's cost [filled in from the rules](prompts-and-context.md#prompt-files). What it reads each run is in [prompts and context](prompts-and-context.md#strategist-input).

The answer has three fields:

| Field | Content |
|---|---|
| `reasoning` | What holds the objective back |
| `goals` | Name, type, priority 1 to 10, target, and a metric from the closed set of 16 names that the agent [can measure](decision-loops.md#goals) |
| `allocation` | Villagers wanted per resource. All zeros goes back to the [default mix](decision-loops.md#villager-allocation) for the age |

A successful call logs `strategist_response`. A failed one logs `strategist_error`; if no run has succeeded yet it returns three default Dark Age goals, and otherwise the current goals stand.

## TypeSafe policy client

`TypeSafePolicyAdvisor` makes one `system_one` call per request, with a JSON state and up to two `Choice` questions.

| Question | Asked when | Options |
|---|---|---|
| `allocation_focus` | Always, but only the [older decider](decision-loops.md#the-older-decider) uses the answer | `balanced`, `food`, `wood`, `gold`, `stone` |
| `gameplay_action` | More than one action serves a need | The action ids, each described with its immediate cost |

The answer comes back as a `PolicyAdvice` with a choice, a confidence and a probability map per question. A single candidate is returned at confidence 1.0 without asking.

The model is `AOE2_TYPESAFE_MODEL`, default `jev-1.14.0`. The client never retries and times out after `AOE2_POLICY_TIMEOUT` (2.0 s). An SDK error, a missing answer or a choice outside the offered set raises `PolicyAdvisorError`. `TYPESAFE_API_KEY` is required, and `main.py` exits without it. How advice is used is in [decision loops](decision-loops.md#the-arbiter).

## Prompt caching

The executor marks both of its system blocks cacheable. The Anthropic wire puts a `cache_control` breakpoint on each, plus a moving one at the end of the conversation, so later iterations of a tool loop read the prefix from cache. OpenAI-compatible endpoints cache prefixes on their own; the stable core block goes first, so the prefix stays the same within an age.

## Cost accounting

`pricing.py` holds the only price table, in US dollars per million tokens. Cache reads cost 0.1x input and cache writes 1.25x input, except that `claude-sonnet-5-5` reads cache at 0.10.

| Model | Input | Output |
|---|---|---|
| `claude-opus-5`, `claude-opus-4-7` | 5.00 | 25.00 |
| `claude-sonnet-5-5`, `claude-sonnet-5` | 2.00 | 10.00 |
| `claude-sonnet-4-6` | 3.00 | 15.00 |
| `claude-haiku-5-5` | 0.10 | 0.50 |
| `claude-haiku-4-5`, `claude-haiku-4-5-20251001` | 1.00 | 5.00 |
| `gpt-6-luna` | 0.10 | 0.50 |
| `gpt-6.1-terra` | 1.00 | 5.00 |
| `gpt-5.6-luna` | 0.20 | 1.20 |
| `gpt-5.6-terra` | 2.00 | 12.00 |
| `kimi-k2.7-code` | 0.95 | 4.00 |

Three things can make a figure wrong:

- The table is keyed by exact model name. A missing name, including a dated snapshot, costs $0.00 and logs `pricing_unknown_model`.
- A gateway that resells a model is priced at the first-party rate, so check the `endpoint` field before trusting a figure from `zen`.
- `claude-haiku-5-5` really costs 0.50 and 2.50 for prompts over 100K tokens. The table does not model that, because no agent prompt is that long.

| Event | Emitted | Contents |
|---|---|---|
| `api_cost` | After each executor call path | Model, endpoint, cumulative token counts, `cumulative_cost_usd` for the game |
| `strategist_usage` | After each strategist call | Model, tokens, `cost_usd` for that call |

The arena prices its synthetic turns with the same table. TypeSafe calls are not priced; `PolicyAdvice` carries their token counts.

## Text completer

Memory extraction and prompt mutation need one blocking prompt-in, text-out call with no tools. They use a `TextCompleter` on the memory model, under the same wire selection. The callers are `MemoryChain` (see [cross-game memory](prompts-and-context.md#cross-game-memory)) and `PromptMutator` (see [mutation and memory](../autoresearch/mutation-and-memory.md)).
