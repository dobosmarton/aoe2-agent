# Independent real-frame test protocol (v12)

This report describes a **fixed operating point of the application detector**
on a session-held-out test set. It is not a general-purpose object-detection
benchmark and not a game-play success rate. The v9 release reported a
validation score on frames from its own training sessions (F1 0.688 on 32
frames); that number is not comparable with this one. v9 was scored again on
this test set below.

## Data and provenance

- 40 real screenshots (3024 × 1672) from 10 capture sessions, 4 frames per
  session, with 1,248 labeled entity boxes. All frames are early Dark Age.
- No frame from these 10 sessions is in any training or validation manifest,
  and no copy-paste composite uses a test frame as background.
- The labels were pre-labeled by a model and then reviewed by a person. Ibex
  are labeled `ibex` and scored as `deer` (35 boxes); the fine label is kept
  for a separate recall check (v12: 22 of 35).
- The ordered image-and-label manifest SHA-256 is
  `863d088576d8e7e37e349cea6e6d60d65f5d498993553f3ba278cdf7f463a2bb`.
  The model SHA-256 is
  `838c1a10198f7629c761cda7bbb35ae4b61d60992c4d91899f4d025487d3a209`.
- Screenshots and labels are not distributed in this model repository. The
  hashes make the result auditable by someone with the private data; they do
  not make the evaluation publicly reproducible.

## Inference and scoring

1. Load the exact `model.onnx` bytes with ONNX Runtime's CPU provider. The
   served path on the Mac (CoreML execution provider, MLProgram format) gave
   identical counts on all 40 frames.
2. Letterbox to the graph's static 736 × 1280 input. Decode the one-to-many
   output: best class per anchor, the committed confidence floors (0.35
   default; 0.25 berry bush and villager; 0.20 deer, relic and sheep; 0.55
   mill), and a class-wise NMS at IoU 0.50. Apply the remote client's same-class
   NMS at IoU 0.50 (a no-op after the decoder NMS).
3. Match predictions to ground truth **within each image and class**, in
   descending confidence order, with one-to-one greedy IoU ≥ 0.50 matching.
   Unmatched predictions are false positives; unmatched labels are false
   negatives. Report micro precision, recall and F1. Classes with no labels
   still add their false positives to the micro count. This is not mAP.
4. The thresholds were last changed in July 2026, before this test set existed.
   No temporal tracker, cached boxes, OCR, owner classifier or action logic is
   evaluated.

In `evaluation.json`, `inference.input_size` (1280) is the requested size; the
static graph shape (736 × 1280) overrides it. `class_schema_sha256` hashes the
detector server's fallback class list; the evaluator used the 65 class names
embedded in the model, which match `classes.yaml` in this repository.

## Results

| Model | Images | Labels | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v9 (previous release) | 40 | 1,248 | 934 | 36 | 314 | 0.963 | 0.748 | 0.842 |
| **v12 (this release)** | 40 | 1,248 | 1,027 | 77 | 221 | 0.930 | 0.823 | 0.873 |

v12 − v9: F1 +0.031. An exact permutation test that swaps the two models
within each of the 10 sessions (1,024 sign patterns) gives p = 0.045; v12 is
better in 8 of 10 sessions.

### Per-class results

The test-box column counts labeled boxes in the test set only.

| Class | Test boxes | v12 precision | v12 recall | v12 F1 | v9 recall | v9 F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tree | 405 | 0.978 | 0.877 | 0.924 | 0.921 | 0.948 |
| Villager | 335 | 0.854 | 0.800 | 0.826 | 0.657 | 0.776 |
| House | 101 | 1.000 | 0.970 | 0.985 | 0.901 | 0.948 |
| Gold mine | 71 | 1.000 | 0.761 | 0.864 | 0.817 | 0.892 |
| Sheep | 66 | 0.929 | 0.591 | 0.722 | 0.455 | 0.588 |
| Deer (incl. ibex) | 62 | 0.857 | 0.581 | 0.692 | 0.210 | 0.342 |
| Boar | 55 | 0.898 | 0.964 | 0.930 | 0.582 | 0.711 |
| Stone mine | 49 | 0.971 | 0.673 | 0.795 | 0.776 | 0.844 |
| Berry bush | 40 | 0.938 | 0.750 | 0.833 | 0.500 | 0.667 |
| Town center | 39 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Mill | 9 | 0.900 | 1.000 | 0.947 | 0.778 | 0.875 |
| Scout line | 9 | 1.000 | 0.667 | 0.800 | 0.667 | 0.750 |

Farm, lumber camp and tower have 2 or 3 boxes each, all found by both models.
v12 also gives false positives for 3 classes with no test boxes: goose (2), goat
(1) and wolf (1). The full 65-class breakdown is in
[`evaluation.json`](evaluation.json).

Gold-mine recall depends strongly on the training seed: 71 boxes come from
about 7 physical mines seen in consecutive frames, and a second training seed
of the same recipe found 0.732 instead of 0.648 (end-to-end head). Treat
per-class differences of this size as noise.

Of the villager false positives with no label nearby, we inspected 16. About
10 were real villagers that the game draws as player-colour outlines behind
buildings or trees, and 2 were the blue gather-point flag. The test labels omit
such occluded units, so the precision for villagers is somewhat understated.

## Reproduction by a data holder

From the agent repository root (source revision
`38af32ff9751014d5275ade8585a35524186e401`), with the private test files
present:

```bash
uv run --package detection-server python -m detection_server.evaluate \
  --model packages/detection/src/inference/models/aoe2_yolo_v12_nms736.onnx \
  --data tmp/test_data_independent_20261030 --split test \
  --output packages/detection/registry/aoe2-entity-detector/evaluation.json
```

Verify the model and manifest hashes before you compare numbers.

## What the test does not cover

The test set is small (40 frames) and covers only early Dark Age openings.
Later ages, armies, castles, walls, other maps and other capture resolutions
need a new held-out set. Do not choose thresholds or retrain on this test set;
if it is used for iteration, create another untouched holdout.
