# Documentation

This project is an agent that plays Age of Empires II: Definitive Edition from screen pixels, plus the tools around it: a detection model and server, a synthetic arena for comparing prompts and models, a web viewer for arena runs, and a runner that scores real games.

## Start with a question

| Question | Read |
|---|---|
| What is it, in two minutes? | [Agent overview](agent/overview.md), the "In short" list |
| How does it decide what to do? | [Decision loops](agent/decision-loops.md) |
| How does it see the game? | [Perception](agent/perception.md) |
| How accurate is the detector? | [Release accuracy](detection/serving-and-evaluation.md#release-accuracy) |
| How do I run it? | [Deployment](runbooks/deployment.md) |
| How do I test the agent without the game? | [Town simulator](arena/town-sim.md) for its decisions, [screen simulator](arena/screen-sim.md) for its eyes and hands |
| How do I compare prompts or models without the game? | [Synthetic arena](arena/overview.md) |
| Why was it built this way? | [Decision records](#decisions) |
| What does this term mean? | [Glossary](glossary.md) |

The rest of this page lists every document. Most guide pages open with an "In short" list, so you can stop after a few lines.

## The system

```mermaid
flowchart TB
    GAME["AoE2: DE<br/>Windows VM or macOS"] -->|pixels| AGENT["Gameplay agent<br/>apps/agent"]
    AGENT -->|frames| DET["Detection server<br/>apps/detection-server"]
    DET -->|boxes| AGENT
    AGENT -->|mouse and keys| GAME
    AGENT --> LLM["Strategist and executor LLMs"]
    AGENT --> TS["TypeSafe policy"]
    AUTO["Autoresearch<br/>apps/autoresearch"] -->|plays and scores| AGENT
    ARENA["Synthetic arena<br/>apps/arena"] --> SIM["World sim"]
    ARENA --> BROKER["Event broker"]
    BROKER --> DUCK[("DuckDB logs")]
    BROKER --> API["Arena web API<br/>apps/api"]
    DUCK --> API
    API --> UI["Dashboard<br/>apps/dashboard"]
```

The agent and the arena run separately. The agent plays the real game; the arena drives a text model against a simulated economy. Code paths in these pages are relative to the repository root.

## Gameplay agent

| Page | Covers |
|---|---|
| [Overview](agent/overview.md) | Roles, the three loops, where it runs, repository layout |
| [Perception](agent/perception.md) | Window capture, detection, HUD reading, unit ownership, the published frame |
| [Tracking](agent/tracking.md) | Stable object IDs across frames, camera motion, the Rust tracker |
| [Decision loops](agent/decision-loops.md) | Who decides what and when: the action catalog, needs, the arbiter, goals, recovery |
| [Actions and execution](agent/actions-and-execution.md) | From a decision to a verified result: spend checks, building placement, attacks, input, the action ledger, offline replays |
| [LLM providers](agent/llm-providers.md) | Choosing a vendor and models, the TypeSafe client, cost accounting |
| [Prompts and context](agent/prompts-and-context.md) | What each role reads per turn, prompt files, cross-game memories |
| [Game knowledge](agent/game-knowledge.md) | Where the agent's game facts live, and the separate reference database |
| [Configuration and startup](agent/configuration.md) | Environment variables, startup and run output, what happens when a dependency is missing |

## Detection

| Page | Covers |
|---|---|
| [Entity detector](detection/detector.md) | The served YOLO26n model, its 65 classes, thresholds, pre- and postprocessing |
| [Detector accuracy and serving](detection/serving-and-evaluation.md) | Measured accuracy and its limits, the detection server, model export and registry |
| [Training](detection/training.md) | Real, synthetic and composite data, training settings, promotion |
| [Labeling](detection/labeling.md) | Capturing and reviewing real frames, the independent test set |
| [Sprite extraction](detection/sprite-extraction.md) | Decoding `.sld` sprites into PNGs for the synthetic generators |

## Synthetic arena

| Page | Covers |
|---|---|
| [Overview](arena/overview.md) | The `aoe2-arena` commands, profiles, how a variant plays, the Docker stack |
| [World sim](arena/world-sim.md) | The AoE2-lite economy model and what the arena model sees |
| [Town simulator](arena/town-sim.md) | The agent's real decisions in a modelled town: scenarios, checks, limits |
| [Screen simulator](arena/screen-sim.md) | The agent's real eyes and hands on a drawn screen: what it draws, what it measures, limits |
| [Ranking](arena/ranking.md) | Round-robin play over scenarios, Bradley-Terry ratings, bootstrap intervals |
| [Event broker](arena/event-broker.md) | The `EventBroker` protocol, in-process and Redis Streams backends, backpressure |
| [Event log and replay](arena/event-log-and-replay.md) | Event types, the DuckDB log, forking a run |

## Arena web

| Page | Covers |
|---|---|
| [Architecture](web/architecture.md) | Endpoints, live and replayed event streams, forks, dashboard routes |
| [Run viewer](web/run-viewer.md) | Using the run page: timeline, panels, forking |
| [Running locally](web/running-locally.md) | `just` recipes, the Vite proxy, environment variables, deployment modes |

## Autoresearch

| Page | Covers |
|---|---|
| [Overview](autoresearch/overview.md) | Playing and scoring real games, the experiment ledger and merge gate, the prompt tournament |
| [Mutation and memory](autoresearch/mutation-and-memory.md) | `PromptMutator` and `MemoryChain` |

## Runbooks

- [Deployment](runbooks/deployment.md): first-time setup on a Windows VM or native macOS.
- [Start the agent on the Windows VM](runbooks/windows-vm-agent-bringup.md): the everyday start on a prepared VM, and what to do when it fails.
- [Retrain the detector](runbooks/retrain-detector.md): from captured frames to a deployed model.
- [Record a scored game](runbooks/baseline-experiments.md): adding games to the experiment ledger, and the merge gate.
- [Redis broker operations](runbooks/redis-broker-ops.md): running the Docker stack, inspecting and cleaning up Redis.
- [Switching the broker backend](runbooks/switching-broker-backend.md): watching an arena run live in the web viewer.
- [Debugging a stuck fork](runbooks/debug-stuck-fork.md): a fork that fails, stops early or never ends.

## Decisions

Short records of what was chosen, over what, and why.

- [0001 Broker-first event architecture](adr/0001-broker-first-architecture.md)
- [0002 Redis Streams for cross-process events](adr/0002-redis-streams-for-cross-process.md)
- [0003 basedpyright](adr/0003-basedpyright.md)
- [0004 Bradley-Terry ranking](adr/0004-bradley-terry-ranking.md)
- [0005 Arena UI stack](adr/0005-arena-ui-stack.md)

## Background

- [YOLO and object detection](appendix/01-yolo-and-object-detection.md)
- [Event brokers and Redis Streams](appendix/02-event-brokers-and-redis-streams.md)
- [Bradley-Terry and the bootstrap](appendix/03-bradley-terry-and-bootstrap.md)
- [Tracker benchmark](tracker-benchmark.md): the full results behind the tracker choice
- [Glossary](glossary.md)
