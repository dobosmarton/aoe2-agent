# Gameplay agent (`gameplay-agent`)

Plays the real game: it captures the AoE2: DE window on Windows or macOS, reads the HUD and detects entities locally, decides, and sends mouse and keyboard input. How it works is in the [agent overview](../../docs/agent/overview.md).

## Run it

```bash
just agent                      # play until stopped
just agent --iterations 50      # stop after 50 perception frames
just eval-all                   # offline: replay every production scenario
just eval apps/agent/src/scenarios/production/castle_imperial_army.yaml
just game-report logs/runs/<game>.jsonl   # what went wrong in a game, from its log
just town-sim                   # offline: the decisions in simulated towns, about 1 minute
just screen-sim                 # offline: a house or a castle on a drawn screen, about 45 s
just replay-decisions logs/states/<game>.jsonl   # what the present code would do in that game
```

The offline commands need no API key; `just screen-sim` needs the detector weights. A real game needs `AOE2_LLM_API_KEY`, `TYPESAFE_API_KEY` and detector weights or a detection server. First-time setup is in the [deployment runbook](../../docs/runbooks/deployment.md).

On a Mac, turn Game Mode off for the game first: with it on, macOS slows the agent down, and an order takes more than 3 times as long ([how](../../docs/runbooks/deployment.md#native-macos-game)).

Play on a mostly green map such as Highland. The detector works best on grassland: on a snow map it missed sheep and trees, and other terrain has not been checked.

## Game profiles

A profile records the lobby, the capture size and the hotkeys. It is required on macOS and for scored games, and optional otherwise.

1. Copy the [Windows](profiles/magyars_highland_4v4.example.json) or [macOS](profiles/magyars_highland_4v4.macos.example.json) example and fill in the real roster.
2. With the game open and a villager or the Town Center selected, run the preflight. It sends no clicks or keys, and exits 1 while a blocking check fails:

   ```bash
   uv run --package gameplay-agent python -m gameplay_agent.preflight --profile my-profile.json
   ```
3. Set `AOE2_GAME_PROFILE=my-profile.json` and start the agent.

Set the `roster_verified`, `hotkeys_verified` and `ownership_verified` flags only after checking those things in the game yourself. Without all three, a scored game is invalid.

## Where things are

Paths are under `apps/agent/src/`, imported as `gameplay_agent`.

| Path | Holds |
|---|---|
| `main.py`, `game_loop.py` | The `aoe2-agent` entry point; per-game setup and shutdown |
| `loops/` | The perceive, act and deliberate loops, and the frame they share |
| `policy/` | Action catalog, eligibility, needs, the arbiter, civilizations, villager allocation |
| `providers/` | LLM vendor adapters, strategist, executor, TypeSafe client, pricing |
| `executor.py`, `targeting.py` | Carrying out actions, the action ledger, where to click |
| `ground_search.py`, `ground_look.py`, `placement_rules.py`, `placement_preview.py` | Where a building can go |
| `command_grid.py`, `army_panel.py` | What a selection shows: its commands, soldiers and siege units |
| `resource_ocr.py`, `help_panel.py`, `life_bar.py`, `game_messages.py`, `score_list.py`, `minimap.py` | Reading the HUD, its panels and messages, and the minimap |
| `base_watch.py`, `worksites.py`, `farms.py` | The mines and the danger at the base; unfinished buildings; free farms |
| `detection_phase.py`, `close_look.py`, `tracking.py`, `temporal_entities.py` | Detection, a second and closer look at the Town Center, ownership and tracking |
| `capture.py`, `screen*.py`, `window*.py`, `keyboard_macos.py` | Capture, window and input per platform |
| `goals.py`, `memory.py`, `memory_chain.py` | Goals and alarms, in-game memory, cross-game memory |
| `prompts/` | `core.md`, `hotkeys.md`, `strategist.md` and one file per age |
| `scenario_runner.py`, `scenarios/production/` | Offline replays |
| `game_report.py`, `pace.py` | The report on a game, and the pace of the agent in it |
| `process_speed.py`, `mac_memory.py` | Noticing that macOS slows the agent down, or that the memory runs out |
| `decision_log.py`, `decision_replay.py` | Recording each decision, and asking it again |
| `town_sim/`, `scenarios/towns/` | The simulated town, and its scenarios |
| `screen_sim/` | The drawn screen for the detector, the text reader and the executor |
| `synth_game_loop.py` | The loop the synthetic arena uses instead of `game_loop.py` |

## Limits

Replays, simulated towns and tests cover decisions, ledger settlement and scripted input. They do not prove that a hotkey does the right thing in the live game, so a new binding still needs a smoke test there.

## Conventions

- This package may import `core`, `detection` and `evaluation`. They never import it.
- Prompts, scenarios and `policy/*.json` ship in the wheel through `package-data` in `pyproject.toml`.

## Read more

- [Decision loops](../../docs/agent/decision-loops.md)
- [Actions and execution](../../docs/agent/actions-and-execution.md)
- [LLM providers](../../docs/agent/llm-providers.md)
- [Prompts and context](../../docs/agent/prompts-and-context.md)
