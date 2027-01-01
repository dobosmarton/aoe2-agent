# Perception

Perception turns the game window into `Perception` frames: text and numbers that the act and deliberate loops read. It captures the window, finds and [tracks](tracking.md) objects, reads the resource bar and the minimap, and publishes the result through one `FramePipe`.

## In short

- **[Three lanes](#three-lanes) run side by side**, so a slow detector or OCR read never delays the next capture. A lane that falls behind skips frames instead of queueing them.
- **Everything is read locally.** YOLO finds the objects, and template matching or OCR [reads the HUD](#hud-reading), the game's own on-screen panels. No image goes to an LLM.
- **Unknown stays unknown.** A field that cannot be read is left out, and a resource value that jumps is held back until it holds steady, because a misread bank once made the planner think it was empty.
- **[Every frame says how old it is](#the-published-frame).** Boxes and HUD readings carry their own capture IDs and times, so fresh numbers never make old boxes look clickable.
- **A click that depends on an earlier input waits for [a new view](#refresh-after-input)** captured after that input.

## Capture

`window.py` finds the game and reports its position and size. `capture.py` grabs the pixels. `AOE2_CAPTURE_METHOD` picks the method:

| Method | Platform | Behaviour |
|---|---|---|
| `auto` (default) | Both | `mss` on Windows. On macOS `stream`, and `window` for the rest of the run once the stream fails |
| `stream` | macOS | ScreenCaptureKit stream at 30 fps; each grab takes the newest frame, or one new ScreenCaptureKit picture when that frame is older than 0.25 s or than the last input |
| `window` | macOS | One Quartz window capture per call |
| `mss` | Windows | One screen region grab per call |

A method the platform lacks raises `ValueError`. Without a game window, macOS raises an error, because the whole display would show the terminal; Windows grabs the whole monitor.

`screen.capture_native` wraps each grab in a `NativeCapture`: immutable RGB bytes, the capture time, the window rectangle and the cursor position. Detection, OCR, ownership and camera analysis all read these same bytes. The JPEG is encoded once per detection, for the HTTP detector and for saved evidence.

On macOS the agent refuses to start while a menu is open (`menu_open`). The game dims everything behind its menus, so `game_screen.popup_open` checks the brightness of the resource bar and the bottom panel.

The victory and defeat screens dim the game too, and hide the resource bar and the bottom panel. When the place of the bottom panel is dark in an HUD capture, `game_screen.game_result` reads the title in the middle of the screen, and the run ends as `victory` or `defeat`. A menu has no such title, so the run continues.

## Three lanes

`perceive_loop` (`apps/agent/src/loops/perceive.py`) waits for a focused game window, then runs three lanes over `GameSource` (`loops/source.py`).

```mermaid
flowchart TB
    C["Capture lane"] --> D["Detection lane<br/>YOLO, ownership, signatures"]
    C --> H["HUD lane<br/>resource bar, minimap"]
    D --> I["integrate_spatial<br/>camera motion, tracker"]
    I --> F["FramePipe"]
    H --> F
    F --> A["Act loop"]
    F --> B["Deliberate loop"]
```

| Lane | Starts at most every | Rule |
|---|---|---|
| Capture | 0.1 s (`AOE2_PERCEIVE_INTERVAL`) | One capture at a time |
| Detection | 0.2 s (`_DETECTION_INTERVAL`) | One detector call at a time; a newer capture replaces the waiting one |
| HUD | 0.5 s (`_HUD_INTERVAL`) | One read at a time; same single waiting slot |

Detection and HUD reads do not start while a [refresh](#refresh-after-input) is pending, or while an action holds `FramePipe.background_paused`. Reading the castle's help panels holds it, because the lanes compete for the processor: two panels took 22 s in one game. Captures continue during a pause.

`--iterations` counts captures. On shutdown the loop waits up to 12 s for a running detector call, because cancelling the task would not stop its thread.

Other frame sources, such as the scenario runner and test fakes, use a simpler sequential loop.

## Detection

The detector is a remote `aoe2-server` when `AOE2_DETECTION_HOST` is set, otherwise the local model named by `AOE2_DETECTION_MODEL`. An in-process detector gets pixels; the HTTP detector gets the JPEG. When the server is busy, the frame is dropped. The model and server are covered in [detector](../detection/detector.md) and [serving and evaluation](../detection/serving-and-evaluation.md).

**Object size.** The detector loses accuracy when objects are larger than in its training frames. `DetectorScale` (`detector_scale.py`) measures this from the Town Centers it sees, against the VM's size. Above 1.15x it shrinks the frame onto a canvas of the same size and scales the boxes back. Below 0.9x it only logs `objects_smaller_than_detector_training`, since enlarging would crop the view.

**Late results.** `integrate_spatial` drops a result when the executor moved the camera after the capture (`camera_input`), or when a newer capture was already published (`older_capture`). Otherwise it estimates camera motion, runs the tracker and builds the text summary; see [tracking](tracking.md).

**A closer look for food.** Villagers eat sheep right beside the Town Center, where the detector often misses them on the full frame: in 21 of 40 frames of the first 90 s of a game it found no food an order could use. So while no sure food is in view, `close_look.py` cuts out two thirds of the frame around the Town Center and detects once more. There the sheep are larger, and 39 of 40 frames gave a target. A look takes about 20 ms. After one that finds nothing the next waits 5 s. Only the detector in this process does it, not the HTTP one.

### Ownership

`classify_entities_pixels` (`packages/detection/src/inference/ownership.py`) labels military units and the buildings the agent can build by player colour. It samples a strip above the box and the top 30% of the box:

1. With a game profile whose roster and ownership are verified, a colour that covers at least 4% of the pixels, and twice the runner-up, gives that player's relationship.
2. Otherwise at least 4% blue means `own`, because the agent plays blue.
3. Anything else is `unknown`, never `enemy`.

The older decider's alarm counts only units marked `enemy`, so it needs a verified profile.

## HUD reading

`read_hud_pixels` in `providers/strategist.py` reads the resource bar with `resource_ocr.py`:

1. **Find the fields.** A calibration file for the capture size wins (`resource_ocr_assets/calibration.<W>x<H>.yaml`; 3024x1672, 3024x1898 and 3024x1964 ship). Without one, RapidOCR locates the bar.
2. **Read the digits.** Template matching runs first when digit templates ship for that size, or when `AOE2_OCR_BACKEND` is `template`. Otherwise the OCR backend it names reads them.
3. **Fill the gaps.** If population or more than one resource is missing, the OCR backend rereads the bar and fills only the missing fields.
4. **Reject bad frames.** A reading with fewer than three of the four resources is dropped (`ocr_frame_discarded`). Worker counts that contradict the villager count or the population are removed.
5. **Read the age.** It changes about three times a game, so the template path reads it on one routine reading in 5. The readings are counted, not the captures: the bar was read on every fifth capture for long times, and the age was then missed for up to 106 s. While an age advance is being researched the field shows the next age's name over a red bar, so the read is skipped.

The result is a `ResourceReadings` dict with only the keys that were read: `food`, `wood`, `gold`, `stone`, `population`, `age`, `villagers`, four `*_workers` counts, `idle_present` and `idle_count`. Idle villagers are read from the colour of the idle badge, and counted only when it is lit.

**Held readings.** Before a resource value enters the game state, `reading_filter.py` compares it with the last accepted one. A change of more than 50% and more than 200 is held back until readings that agree with it have lasted 1.5 s (`hud_reading_held`). In one game 4,383 food read as 35. The cost is that a real jump, such as a sale at the market, arrives 1.5 s late. A fall by the price of the purchases that are still open is no jump, and enters at once: on 2026-12-31 the payments of 2 castles and of the Imperial Age were held back.

**Selected unit.** A refresh can also read the name in the selection panel. `selection_name` matches it to the closest known unit, building or villager role. A name that matches nothing passes through unchanged, so it can never authorize an action. A role also gives the villager's job: "lumberjack" means wood.

**Life.** `life_bar.py` reads how full the bar under the selection's picture is. It is the only sign of damage the agent has: the detector gives a building that burns the same class. An empty bar reads as a life of 0: a foundation nobody has worked on, or a building about to fall.

`python -m gameplay_agent.resource_ocr --selftest` checks the reader on synthetic digits.

### Minimap

The HUD lane also reads the minimap (`minimap.py`). It finds groups of pixels in each player's colour and gives each group a position and an area. The attack actions aim at these groups, and the strategist and the policy see each enemy's size and distance.

It also reads the mines, the enemy squares of every size and the black parts of the map that nobody has seen (`read_surroundings`). The ledger turns them into 4 facts that the [needs](decision-loops.md#needs-and-the-ways-to-serve-them) use:

- **Mines** (`policy/sites.py`): each gold and stone mine with its distance from the base, and whether it is `free`, `dangerous` (an enemy stands beside it), `unseen` for 3 minutes or `empty`. A mine is empty for 10 minutes after 2 looks, at least 20 s apart, found nothing to gather there or no room for a camp. One that covers less than 45% of its largest area for 60 s is nearly used up. Event: `mine_sites`, once a minute.
- **Posture** (`policy/posture.py`): `peace`, `threat` or `attack`, from moving enemy squares near the base. A square that stays in one place for 90 s is a building and does not count. Harm raises it: with an enemy near the base it is an attack, without one a threat. The enemies near the base count for 20 s after the last reading that showed them, with the largest area of those readings, because units that fight cover each other's squares. Of several groups the soldiers go to the largest one in the base, then to the largest one outside it, and to ships last. Event: `posture_changed`.
- **Unseen places** (`policy/scouting.py`): the parts of the map near the base a scout can look at. A place that stays black after a visit is left alone for 10 minutes. For the search for a hidden enemy, the black parts of the whole map count. Event: `scout_sent`.
- **Attacked sides** (`policy/frontline.py`): the base has 8 sides, and enemies that move near it count for the side they stand on. A side with enough of them is where the next castle or tower goes, until one stands there. Before the first castle a tower goes there only in danger.

A group of enemy pixels with water around at least 35% of it counts as ships.

**Players that are out** (`score_list.py`): the game draws a line through the name of a defeated player in the score list. After 3 readings in a row the player is out for the rest of the game. Its squares on the minimap are then no target and no danger. Event: `players_out`.

Harm has 2 sources:

- **Villagers that die** (`policy/losses.py`): 2 or more within 60 s, by the villager count in the HUD. Soldiers do not count, because they also die in the agent's own attacks. Event: `villagers_dying`.
- **The game's warning** (`game_messages.py`): "You are being attacked", read by OCR from the messages at the top left every 5 s. It does not count for 180 s after an attack order or after a scout left, because the game also shows it when the army is hit far away.

It knows five colours: blue, red, green, yellow and cyan. Every colour except blue counts as an enemy, whatever the game profile's roster says. This differs from [ownership](#ownership), which uses the roster.

## Entity snapshots

Every published object is an immutable `EntitySnapshot` (`entity_snapshot.py`):

| Field | Meaning |
|---|---|
| `id` | Track ID, `track_N` |
| `class_name` | Smoothed label from the tracker |
| `raw_class_name` | The detector's label on this frame |
| `class_agreement` | Share of the tracker's label vote; `None` before two observations |
| `bbox`, `center`, `confidence` | This frame's detector box |
| `capture_id`, `camera_revision`, `captured_at` | The capture the box came from |

`build_entity_summary` writes the first 20 as `id: class [owner] at (x,y) [conf%]` lines for the prompts. `villager_roles.infer_jobs` guesses a villager's job from the resource or drop-off camp within 140 px of it. How the prompts use both is in [prompts and context](prompts-and-context.md).

## The published frame

`Perception` (`loops/snapshot.py`) is a frozen dataclass shared by reference. Boxes and HUD readings arrive at different times, so each half keeps its own identity:

| Field | What it tells the reader |
|---|---|
| `spatial_capture_id`, `hud_capture_id` | Which capture the boxes and the HUD reading came from |
| `spatial_captured_at`, `hud_captured_at` | When those captures were taken; `captured_at` is the later one |
| `spatial_version`, `hud_version` | How often each half was published |
| `publication_version` | Counts every publication; readers wait for the next one |
| `input_revision`, `camera_revision`, `economic_revision`, `selection_revision` | The action ledger's counters at capture time |
| `spatial_valid` | Whether the boxes still match the camera position |
| `hud_only` | Whether the last publication changed only the HUD |

The pipe merges a new half with the last one of the other kind:

- **New boxes** keep the last HUD reading, unless the agent has spent resources since. Boxes from an old camera position are dropped, and a new capture is requested.
- **A new HUD reading** keeps the last boxes with their old capture time. A reading taken before the latest spending input is dropped.

Three limits in `entity_snapshot.py` decide how old a box may be:

| Constant | Value | Applies to |
|---|---|---|
| `MAX_SPATIAL_AGE_SECONDS` | 1.5 s | A click on something that moves |
| `STATIC_SPATIAL_AGE_SECONDS` | 4.0 s | A click on something that stays put, at the same camera position |
| `POLICY_SPATIAL_AGE_SECONDS` | 5.0 s | Offering an action to the policy; the executor takes a fresh view before it clicks |

## Refresh after input

An action whose next click depends on its last input asks for a view captured after that input. There are three kinds: a full refresh, `selection_only` (HUD and selected unit, no detection) and `skip_selection` (HUD and detection, for placements). Only one can be pending.

```mermaid
sequenceDiagram
    participant X as Executor
    participant F as FramePipe
    participant P as Perceive loop
    X->>F: request_spatial_refresh
    F-->>P: wake, other lanes pause
    P->>P: capture after the request, then read
    P->>F: publish frame, complete request
    F-->>X: result within 5 s
```

The refresh fails when no result arrives within 5 s, when the capture predates the request, or when the boxes are unusable because the detector was busy or the camera moved. How actions use refreshes is in [actions and execution](actions-and-execution.md).

## Diagnostics

| Event | When |
|---|---|
| `fresh_detection_published` | Each published detection: count, camera motion, age, tracker time |
| `spatial_worker_latency` | Each detector call, with the time per step |
| `spatial_result_discarded` | A detection dropped as `busy`, `camera_input` or `older_capture` |
| `perception_discarded` | Boxes from an old camera position were refused |
| `hud_observation_published`, `hud_result_discarded` | HUD lane results |
| `hud_reading_held` | A resource value jumped and is held back |
| `frame_refresh_completed`, `frame_refresh_timed_out`, `frame_refresh_rejected` | Requested refreshes |
| `help_panel_look` | Each look at a command button's help panel |
| `perception_stream_summary` | At shutdown: captures, publications, discards, camera pans and resets |

Every tenth published detection is saved to `logs/screenshots/`, and the frame behind each failed or uncertain action to `logs/action_screenshots/`. Writes go through a queue of 24 that never blocks perception; when it is full, samples are dropped before action evidence. On Windows, `aoe2-agent --overlay` draws the boxes and OCR fields over the game.

## Capture and replay tools

| Module | Purpose |
|---|---|
| `gameplay_agent.capture_sequence` | Saves native PNGs and `sequence.jsonl` without touching the game input |
| `gameplay_agent.sequence_replay` | Scores detections and tracker output against reviewed labels for a captured sequence |
| `gameplay_agent.capture_dataset` | Captures lossless frames for detector evaluation; see [labeling](../detection/labeling.md) |

```bash
uv run python -m gameplay_agent.capture_sequence --output logs/sequence-01 --count 50 --interval 0.2
uv run python -m gameplay_agent.sequence_replay --sequence logs/sequence-01 \
  --detections logs/sequence-01/raw.jsonl --labels logs/sequence-01/labels.jsonl --infer
```

`--infer` runs the local weights once and writes the detections file.
