# Tracking

The detector starts from zero on every frame, so its boxes carry no identity. The tracker links them: it gives each object a stable ID (`track_N`) and a smoothed class label, so an ID that a model saw on one frame still names the same object on a later one. It runs once per published detection; how frames reach it is in [perception](perception.md).

## In short

- **It never invents an object.** The output is exactly one entity per detector box, with that frame's position. An object the detector missed is remembered but not published.
- **When it is unsure, it gives up the ID.** Near-equal matches are [refused](#how-a-box-finds-its-track), because a wrong ID could send a click to the wrong object.
- **Units and buildings follow different rules.** Only units may continue on a box they do not touch, and buildings and resources are remembered longer.
- **[Camera motion](#camera-motion) is handled first.** Tracks shift with a pan and are dropped when the view jumps.
- **The default backend is [screentrack](#screentrack), a Rust library.** In the [benchmark](#tracker-benchmark) it made the same decisions as the Python reference and ran 38 to 59 times faster.

## What the tracker may and may not do

It returns one entity per detector box, in detector order, with that frame's box, center and confidence. It changes only the ID, the class label, the agreement score and the capture stamps. IDs are never reused, and a reset keeps the counter.

A smoothed label or a high agreement score does not authorize a click. The executor also requires:

- boxes that match the current camera position and are [fresh enough](perception.md#the-published-frame);
- for a target chosen earlier, the same capture, camera position, class and coordinates as when it was chosen, no other input since, and a raw detector label that agrees;
- for a villager, a raw `villager` label with confidence of at least 0.65, and not one that is building an unfinished foundation.

The rest of the click path is in [actions and execution](actions-and-execution.md).

## How a box finds its track

Both backends make the same decisions with the same values.

```mermaid
flowchart TB
    A["New frame"] --> B{"Newer than the last?"}
    B -->|no| Z["Return nothing"]
    B -->|yes| C["Drop expired tracks,<br/>or all after a camera reset"]
    C --> D["Shift tracks by the pan"]
    D --> G["Pair tracks and boxes<br/>gates, then cost"]
    G --> H["Refuse ambiguous pairs"]
    H --> I["Match by lowest cost"]
    I --> J["Stamp IDs and labels"]
```

1. **Gates** refuse impossible pairs: too far, too different in colour, or too little overlap.
2. **Cost** ranks the rest: position plus appearance distance, plus a penalty for a label change. Position is `1 - IoU` for boxes that overlap, and `1 + distance / allowed` for boxes that do not.
3. **Ambiguity** comes next. If an identity's second-cheapest pair is within 0.15 of its cheapest, it is not matched on this frame. Neither is one whose first choice is ambiguous on the other side: falling back to a second choice once handed a farm's ID to the farm next to it.
4. **Matching** takes the remaining pairs in cost order. A box without a track gets the next `track_N`.

| Rule | Value | `Config` field |
|---|---|---|
| Unit remembered without a box | `max(1.0 s, 3 x frame gap)` | `history_s`, `gap_factor` |
| Building or resource remembered | At least 5.0 s | `static_memory_s` |
| Farthest move | `max(box w, box h, 12) x 0.75 + 65 px/s x elapsed` | `size_factor`, `min_size_px`, `speed_px_per_s` |
| Largest appearance distance (RGB mean and standard deviation) | 0.55 | `max_appearance_distance` |
| IoU needed when the label changes | 0.5 | `relabel_overlap` |
| IoU needed unless both labels are units | 0.1 | `static_overlap` |
| Cost of a label change | 1.0 | `label_penalty` |
| Tie margin | 0.15 | `ambiguity_margin` |
| IoU above which an unmatched track is dropped as a duplicate of a fresh one with the same label | 0.5 | `stale_overlap` |

### How the label is smoothed

The label is a vote over the track's last three observations within 1.0 s. Each vote weighs `confidence x 2^(-age / 0.4 s)`. The track moves away from the label the detector gives now only when another label has at least two observations and leads by at least 0.25 of the total. `class_agreement` is the winning share, or `None` with fewer than two observations. The `Config` fields are `max_observations`, `label_half_life_s` and `min_label_margin`.

## Camera motion

`estimate_motion` in `camera_motion.py` compares a 320x180 grey copy of this capture with the last published one:

| Result | Meaning | Effect on tracks |
|---|---|---|
| `stable` | The terrain did not move | None |
| `pan` | At least three of six terrain regions agree on one shift | Boxes shift before matching |
| `reset` | The views do not align | All tracks are dropped |

It looks only at the terrain, not at the HUD, and masks moving units and the cursor. Each region's shift comes from phase correlation. A pan also has to pass checks on texture, overlap and the difference left after alignment; the limits are in `MotionLimits`.

A changed window or a camera command from the executor forces a reset without an estimate. A slow frame alone does not: resetting on every gap over 1 s once cost every track ID 58 times in a six-minute game with the camera still. Any pan or reset after the first frame bumps the ledger's `camera_revision`, which invalidates older boxes for clicking.

## Backends

`make_tracking` in `apps/agent/src/tracking.py` reads `AOE2_TRACKER` once per game:

| Value | Tracker | Use |
|---|---|---|
| `native` (default) | screentrack, through `NativeTemporalEntities` | Playing |
| `python` | `TemporalEntities` in `temporal_entities.py` | The reference, and the fallback without a screentrack wheel |
| `shadow` | Both on the same evidence; the agent acts on Python's output | Checking screentrack in a real game; logs `tracker_shadow_differs` |

An unknown value uses `native` and logs `tracker_backend_unknown`. If `screentrack` cannot be imported, `native` and `shadow` fall back to `python` and log `tracker_native_unavailable`. `tracker_backend` logs the choice.

## screentrack

[screentrack](https://github.com/dobosmarton/screentrack) is a Rust library with Python bindings, in its own repository. Its core knows nothing about the game: the tuned values above live in `Config.aoe2()`, and the agent passes in the labels of things that move (`camera_motion.MOBILE_CLASSES`).

The agent installs the `v0.1.0` release wheel on macOS arm64, Linux x86_64 and Windows AMD64. The URLs are in the root `pyproject.toml`.

| Python API | Use |
|---|---|
| `Tracker(config, unit_labels)` | One per game |
| `Tracker.observe(...)` | Returns `(track_ids, labels, agreements)` in detection order, or `None` for a frame that is not newer than the last |
| `Tracker.accepts`, `Tracker.reset` | Checks frame order; drops every track but keeps the ID counter |
| `rgb_mean_std(pixels, boxes)` | Appearance signatures for all boxes in one call, without holding the GIL |

**What keeps the two in step.** screentrack's `fixtures/` hold golden output from the Python tracker. `fixtures/manifest.json` names the exact file version (git blob `c712bf45` for `v0.1.0`), which is still the version of `temporal_entities.py` in the agent. After a rule change there, export new fixtures with `scripts/export_screentrack_fixtures.py` and port the change. screentrack's contract is in its `docs/SPEC.md`.

## Tracker benchmark

`scripts/tracker_benchmark` answers two questions: does screentrack match Python and run faster, and are the IDs any good? It compares both with a simple overlap matcher (`iou`), with no tracking (`raw`) and with perfect tracking (`oracle`). The pass rules are in `gates.toml`.

| Measure | Python | screentrack | IoU |
|---|---|---|---|
| Frames that differ from Python | | 0 | |
| IDs on the same object after 2 s, generated scenes | 89.0% | 89.0% | 88.8% |
| IDs on the same object after 2 s, held-out match 5 | 95.8% | not judged; same decisions | 93.0% |
| Tracker p95 per frame, typical scene | 101.54 ms | 1.99 ms | |
| Camera analysis plus tracker p95 (limit 20 ms) | 116.2 ms | 17.0 ms | |

The Python times use the reference's own NumPy signatures. The live `python` backend computes the same signatures faster, with OpenCV (`appearance.py`).

The full results, the recorded matches behind them and the failed attempts are in the [tracker benchmark report](../tracker-benchmark.md).

```bash
just tracker-compare --no-report   # full run, printed only
just tracker-compare --quick       # fewer scenes, printed only
```

The recipe uses the screentrack checkout at `${SCREENTRACK:-../screentrack}`, so check out the version you want to test. **Without `--no-report`, a full run overwrites the whole report file**, including the parts written by hand.

`scripts/bench_temporal.py` times the Python tracker alone on synthetic layouts.
