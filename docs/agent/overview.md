# Gameplay agent

The gameplay agent plays Age of Empires II: Definitive Edition the way a person does: it looks at the screen and uses the mouse and keyboard. A YOLO object detector and local text recognition turn each capture of the game window into text. Three models read that text and decide what to do, and code checks every action before it reaches the game.

## In short

- **No model that decides ever gets a screenshot.** The agent reads the screen locally and passes on text: the objects in view, the resources, the population and the age.
- **[Three roles](#roles) split the decisions.** A strategist sets goals, a small policy model helps to pick each action, and an executor helps when the agent is stuck.
- **[Three loops](#three-loops) run at once.** Capture never waits for a model, and a slow strategist never holds up the next villager.
- **Code owns the rules of the game.** The policy chooses only from actions that are possible right now, and the agent's own [needs](./decision-loops.md#needs-and-the-ways-to-serve-them) decide when it is late or unsure.
- **A purchase counts only when the screen shows it.** It stays pending until a later reading of the resources confirms it.

## Roles

| Role | Default model | Runs | Decides |
|---|---|---|---|
| Strategist | `gpt-6.1-terra` | Every 25 s, and at once on a new age or an alarm | Goals, and how many villagers gather each resource |
| Policy | `jev-1.14.0` | On new frames, at most every 0.5 s | How likely each possible action is the best one: build, train, research, assign, attack and more |
| Executor | `gpt-6-luna` | On a recovery | Tool calls, run one at a time |

The strategist and the executor are LLMs. Each is reached through a **wire**, the agent's name for a vendor adapter: OpenAI by default, OpenCode Zen or Anthropic by configuration. On the Anthropic wire they default to `claude-sonnet-5-5` and `claude-haiku-5-5`.

The **TypeSafe policy** is different. TypeSafe is a hosted service, and its Jev model writes no free text: it picks one option from a list and says how confident it is. That suits a question asked every half second. Its answer is one part of the score that picks the action, and below a confidence of 0.3 it adds nothing.

## Three loops

```mermaid
flowchart TB
    G["AoE2 window"] -->|pixels| P["Perceive loop<br/>detector, tracker, text reading"]
    P -->|text frame| A["Act loop"]
    P -->|text frame| D["Deliberate loop"]
    A -->|asks| J["Policy model"]
    D -->|every 25 s| S["Strategist LLM"]
    D -->|recovery| X["Executor LLM"]
    S -->|goals| A
    A -->|one action| K["Mouse and keyboard"]
    X -->|tool calls| K
    K --> G
```

- **Perceive** captures the window every 0.1 s. It finds the objects and reads the HUD, the game's on-screen bar of resources, population and age. It judges the danger at the base from the minimap, from villagers that die and from the game's own warning.
- **Act** asks the policy for one action and waits up to 2 s. It works out what the game needs now, and the answer is one part of the score that picks the action. If the answer is late or unsure, the needs alone decide. During an attack it defends the base.
- **Deliberate** runs the strategist in the background, and the executor when it is needed. Recovery starts after three failed actions in a row, or when villager production or food income stalls. After three recoveries without progress it stops the game.

The act loop and the executor share one input lock, so only one of them uses the mouse and keyboard at a time.

## Where to go next

| To learn | Read |
|---|---|
| How pixels become a text frame | [Perception](./perception.md) |
| Why an object keeps its ID between frames | [Tracking](./tracking.md) |
| How one action is chosen, and what happens when a model fails | [Decision loops](./decision-loops.md) |
| How an action becomes clicks, and how it is verified | [Actions and execution](./actions-and-execution.md) |
| What each model is told | [Prompts and context](./prompts-and-context.md) |
| Vendors, models and costs | [LLM providers](./llm-providers.md) |
| Environment variables, logs and failure behaviour | [Configuration and startup](./configuration.md) |
| How to install and run it | [Deployment runbook](../runbooks/deployment.md) |

## Deployment options

- **Windows VM:** the game and the agent run in the VM, and the detector runs on the Mac host as an HTTP server.
- **Native macOS:** the game, the agent and the detector all run on the Mac.

What differs between them is in [platforms and game profiles](./configuration.md#platforms-and-game-profiles).

## Repository layout

| Path | Contents |
|---|---|
| `apps/agent` | This agent |
| `apps/detection-server` | HTTP server for the YOLO detector |
| `apps/arena` | [Synthetic arena](../arena/overview.md) that compares prompts and models without the game |
| `apps/api`, `apps/dashboard` | [Web backend and viewer](../web/architecture.md) for arena runs |
| `apps/autoresearch` | [Scored games](../autoresearch/overview.md) and prompt optimization |
| `apps/landing` | This site |
| `packages/detection` | Detector inference, training and labeling |
| `packages/evaluation` | Event broker, run logs and the simulated economy |
| `packages/core`, `packages/data` | Shared types; [game-knowledge](./game-knowledge.md) database |

Python packages form a uv workspace, and the two frontends a bun workspace. The object tracker, [screentrack](./tracking.md#screentrack), has its own repository. In `apps/agent/src`, start with `game_loop.py`, then `loops/`, `policy/` and `providers/`.
