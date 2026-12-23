# Entity detector

The detector turns one game frame into a list of `DetectedEntity` boxes (class, box, centre, confidence) with a fine-tuned YOLO26n model. The library is `packages/detection/src/inference/`. The agent runs it in its own process or calls the [detection server](serving-and-evaluation.md) over HTTP.

## In short

- Both paths share one preprocessing function and one decoder, so the model sees and returns the same thing [in the agent or on the server](#from-frame-to-entity-list).
- The served model, release v12, knows 65 classes and scores [F1 0.873 on held-out Dark Age screenshots](serving-and-evaluation.md#release-accuracy).
- Objects must reach the model at the size it trained on, so the agent runs one pass over the whole frame and [never tiles it](#tiled-and-multi-pass-inference).
- [Confidence thresholds](#confidence-thresholds) differ per class: low for small animals that are easy to miss, high for the mill, where a false detection stops the agent from building one.
- When the server is down, the agent gets a real local model's boxes or none, never invented ones, and [a recorded experiment stops](#choosing-a-detector).

## From frame to entity list

```mermaid
flowchart TB
    F["RGB frame"] --> S{"AOE2_DETECTION_HOST set?"}
    S -- no --> L["EntityDetector<br/>in the agent process"]
    S -- yes --> R["RemoteDetector<br/>sends a JPEG"]
    R --> V["Detection server"]
    L --> I["letterbox, ONNX pass,<br/>decode_example"]
    V --> I
    I --> T["Class thresholds,<br/>boxes back to frame pixels"]
    T --> E["nms, then the<br/>DetectedEntity list"]
```

The live agent calls only `detect_fast`, through `detect_frame` in `apps/agent/src/detection_phase.py`. Before that call it may shrink the frame so objects match their training size (`apps/agent/src/detector_scale.py`, see [perception](../agent/perception.md)).

Each call is independent. IDs restart on every call, so `sheep_0` in one frame and `sheep_0` in the next are unrelated. Identity across frames is the job of the [tracker](../agent/tracking.md).

## Choosing a detector

`detection_phase.py` builds the detector once per game: `init_detector` for interactive play, `init_required_detector` for recorded experiments (`apps/autoresearch/src/game_runner.py`).

| `AOE2_DETECTION_HOST` | Interactive game | Recorded experiment |
|---|---|---|
| Unset | `EntityDetector` with the weights named by `AOE2_DETECTION_MODEL`. If no weights load, it returns mock detections | Same detector, but raises `DetectionUnavailableError` instead of using the mock |
| Set | `RemoteDetector`. On failure it uses a local model if this machine has real weights, otherwise returns an empty list | `RequiredRemoteDetector`, which raises `DetectionUnavailableError` on failure |

`resolve_model_path` looks for `<name>.onnx`, then `<name>.pt`, in `packages/detection/src/inference/models/`. Weights there are gitignored except v5, so each host copies them in. If the configured name is missing, the detector logs a warning and loads the highest-numbered `aoe2_yolo_v<N>` file it finds. On a fresh clone that is v5.

## The served model

| Property | Value |
|---|---|
| Name | `aoe2_yolo_v12_nms736` (`detection_model` in `apps/agent/src/config.py`, env `AOE2_DETECTION_MODEL`) |
| Base | Ultralytics YOLO26n, fine-tuned at image size 1280 |
| Classes | 65, with the names embedded in the ONNX metadata |
| Input | `[1, 3, 736, 1280]` float32, static |
| Output | `[1, 69, 19320]`: 4 box rows (cx, cy, w, h) and 65 class scores for each of 19,320 anchors |
| Head | One-to-many, so the host runs NMS |

Two export choices define this file:

- **736x1280 instead of 1280x1280.** A 16:9 or wider frame keeps the scale the model trained on, with 42% fewer pixels to compute. The CoreML forward pass on an M2 Pro takes 10.0 ms instead of 15.3 ms (`export_onnx.py`). A narrower frame, such as 16:10, is scaled down more than in training.
- **One-to-many head instead of end-to-end.** With the same weights it scored F1 0.876 against 0.867 on the independent test set (`onnx_layout.py`). The price is that the decoder must remove duplicate boxes. [Two heads](../appendix/01-yolo-and-object-detection.md#two-heads) explains the difference.

A static graph accepts only its own shape, so the detector and the server read the shape from the graph and ignore `detection_imgsz` (1280).

## Backends

`EntityDetector` picks the backend from the file extension.

| File | Backend | Notes |
|---|---|---|
| `.onnx` | onnxruntime | First available of DirectML (Windows), CoreML (macOS), CPU |
| `.pt` | Ultralytics `YOLO` | Without `ultralytics` installed, tries the `.onnx` beside it |
| Missing or unreadable | mock | `mock_detect`: a fixed Dark Age scene with a town centre, sheep, 3 villagers and a scout |

CoreML must compile to `ModelFormat: MLProgram`. Its default format stores integers as floats, which breaks the end-to-end head: v9 fell from F1 0.842 to 0.282 (`onnx_providers`).

Class names come from the model's own metadata when it has them, otherwise from `training/config/classes.yaml`. The synthetic arena uses neither: `mock_detect_from_world` turns a `WorldState` into detections (see [world sim](../arena/world-sim.md)).

## Preprocessing

`letterbox` in `preprocess.py` resizes the frame by one factor for both axes, centres it on a `(114, 114, 114)` grey canvas, and returns a float32 tensor in `[0, 1]` with the scale and padding. A 3024x1672 capture shrinks by 0.423 to 1280x708 and gets 14 px of grey above and below. Boxes map back with `orig = (coord - pad) / scale`.

The resize uses `cv2.INTER_AREA`. Bilinear skips pixels at this shrink factor and changed a tenth of the detections on Mac frames.

## Decoding and postprocessing

`decode_example` in `onnx_layout.py` is the only decoder. It accepts two layouts per image:

| Layout | Shape | Handling |
|---|---|---|
| One-to-many (served) | `(4 + num_classes, num_anchors)` | Best class per anchor, confidence floor, class-wise NMS at IoU 0.5 |
| End-to-end | `(num_boxes, 6)` as x1, y1, x2, y2, confidence, class | Confidence floor only |

Any other shape raises `UnknownOnnxLayoutError`; callers log it and return no detections. The floor is the lowest per-class threshold, 0.20.

The caller then applies each class's own threshold, maps the boxes back to the frame, clips them and drops empty ones. A last `postprocess.nms` compares boxes of the same class only, so a villager may overlap a house.

## Confidence thresholds

`thresholds.py` holds the thresholds as a literal, so every change shows up as a diff.

| Class | Threshold |
|---|---|
| Default | 0.35 |
| `deer`, `relic`, `sheep` | 0.20 |
| `berry_bush`, `villager` | 0.25 |
| `mill` | 0.55 |

The mill floor exists because a house misread as a mill makes the agent believe its food drop-off is already built. Only `get_threshold` applies it, which the server and the release evaluation use. The in-process `EntityDetector` reads `CLASS_THRESHOLDS` directly, so there the mill threshold is 0.35.

To tune thresholds after a retrain, run `packages/detection/src/testing/evaluate_real.py --conf-sweep`, then merge its best-F1 values into the file. Without `--write` the command only prints them:

```bash
uv run --package detection python -m detection.inference.sync_thresholds path/to/eval_real_summary.json --write
```

## Remote client

`RemoteDetector.detect_fast` posts a JPEG to `/detect` with a 10 s timeout, validates the JSON, assigns `{class}_{n}` IDs and applies the same `nms`. Its `remote_detection_latency` log line separates server time from transport.

| Server answer | Client behaviour |
|---|---|
| 200 | Returns the detections |
| 503 with `reason: detector_busy` | Raises `DetectionBusyError`. The frame is discarded, not retried, and the server still counts as available |
| Connection error, other HTTP error, invalid JSON | Marks the server unavailable and uses the fallback from [Choosing a detector](#choosing-a-detector) |
| Any call while unavailable | Uses the fallback for 30 s, then probes `GET /health` and resumes on 200 |

A mock detector is never the remote fallback, so an outage cannot produce invented detections.

## Ownership

`ownership.py` labels units and buildings by player colour after detection. It runs in the agent process whichever detector produced the boxes, and only for threat classes and the buildings the agent can build.

`classify_entity` samples the strip around the health bar (14 px high, from 12 px above the box) and the top 30% of the box:

1. With a game profile whose roster and ownership are verified, it scores seven colours. A colour that covers at least 4% of a region and at least twice the runner-up gives that player's relationship, or `unknown` if the colour is not in the roster.
2. Otherwise, at least 4% blue pixels means `own`, since player 1 is blue.
3. Anything else is `unknown`. A unit that is not blue may be an ally, so it is not called an enemy.

## Tiled and multi-pass inference

The library also has inference modes that the live agent does not use:

- `EntityDetector.detect` cuts frames wider than 640 px into 640x640 tiles when `use_sahi` is true, which is the default of `get_detector`.
- `detect_fast_multi` adds a second pass on the centre half of the frame.
- `sahi.py` has helpers that tile only regions of interest.

Tiling enlarges small objects, but a 640 px tile of a 3024 px capture shows them about 2.4 times larger than the model learned. On real frames an earlier comparison gave F1 0.04 with tiles and 0.42 with a single pass (comment in `init_detector`).

## Class taxonomy

`packages/detection/src/training/config/classes.yaml` defines the 65 classes.

| IDs | Group | Classes |
|---|---|---|
| 0-8 | Resources and nature | tree, gold_mine, stone_mine, berry_bush, relic, deer, boar, wolf, sheep |
| 9-16 | Economy buildings | town_center, house, lumber_camp, mining_camp, mill, market, dock, farm |
| 17-24 | Military buildings | barracks, archery_range, stable, blacksmith, siege_workshop, monastery, castle, university |
| 25-29 | Defensive and special | gate, wall, tower, wonder, krepost |
| 30-32 | Civilian units | villager, trade_cart, fishing_ship |
| 33-43 | Cavalry, archers, infantry | scout_line, knight_line, camel_line, battle_elephant, archer_line, skirmisher_line, cavalry_archer, hand_cannoneer, militia_line, spearman_line, eagle_line |
| 44-49 | Siege, monk, king | ram, mangonel_line, scorpion, trebuchet, monk, king |
| 50-54 | Unique units | unique_archer, unique_cavalry, unique_infantry, unique_siege, unique_ship |
| 55-58 | Naval and siege tower | fish, galley, fire_galley, siege_tower |
| 59-64 | Animals | goose, goat, cow, buffalo, horse, rhinoceros |

- A `_line` class covers a unit's upgrade path: `militia_line` is Militia through Champion.
- A `unique_*` class groups civilisation units by type.
- Reviewers also label `ibex` and `elephant`, which train as `deer` and `boar` (see [label aliases](labeling.md#label-aliases-and-class-mapping)).

The detection server bundles its own `classes.yaml` with the first 60 names, used only for a model without embedded names.

## Related

- [YOLO and object detection](../appendix/01-yolo-and-object-detection.md): the concepts this page assumes
- [Detector accuracy and serving](serving-and-evaluation.md): scores and their limits, the server, exports
- [Training](training.md), [labeling](labeling.md) and [sprite extraction](sprite-extraction.md): where the model comes from
