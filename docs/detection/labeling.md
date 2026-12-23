# Real-screenshot labeling

Real game frames get labels in three steps: a model proposes boxes, a person corrects every box in X-AnyLabeling, and a converter turns the reviewed export into training or test data.

## In short

- A model's suggestions are never ground truth: the converters refuse any image that a person has not [marked as checked](#review-in-x-anylabeling).
- Every frame carries its source session from capture to dataset, so frames from one match never land on both sides of a split.
- Test frames take [their own path](#independent-test-set). The training tool refuses them, and the test builder refuses any session used in training.
- Reviewers [label finer than the model trains](#label-aliases-and-class-mapping), because a fine label can be merged later but a coarse one cannot be split.

## Workflow

```mermaid
flowchart TB
    CAP["capture_dataset.py"] --> BATCH["Labeling batch<br/>images + manifest.csv"]
    LOGS["Agent run frames"] --> BATCH
    BATCH --> PRE["Model prelabels"]
    PRE --> XAL["X-AnyLabeling review"]
    XAL -- "development batch" --> PREP["COCO export,<br/>prepare_training.py"]
    XAL -- "test batch" --> TS["build_test_set.py"]
    PREP --> DS["Training dataset"]
    TS --> TEST["Independent test set"]
```

The step-by-step version with every command is in [retrain the detector](../runbooks/retrain-detector.md).

## Capture

`apps/agent/src/capture_dataset.py` saves lossless PNGs of the game window on the Windows VM or the Mac. It fails if it cannot find the window and never grabs the whole display instead.

```bash
uv run --no-sync python -m gameplay_agent.capture_dataset \
  --session-id dev_20261005_match01 --split development --source replay \
  --map Highland --civilization Magyars --game-version "<build>" \
  --graphics-preset high --ui-scale 100% --game-stage dark_age --zoom default \
  --count 20 --interval 15
```

- One session is one match, and its split (`development` or `final_test`) is fixed at capture. `final_test` refuses `--source scenario`.
- `--append` adds frames to a session. It fails if the match or capture settings changed, or if labeling has started.
- Each session directory under `packages/detection/src/real_screenshots/quality_sessions/` holds `images/` and `capture.json`, with a timestamp, stage, zoom and SHA-256 per frame.

The other source of real frames is the JPEGs that agent runs save under `logs/<session>/images/`. The independent test set is built from those.

## Labeling batches

Reviewers work on a batch folder under `packages/detection/src/real_screenshots/`. That directory is gitignored, so batches exist only on the maintainer's machine.

| File | Content |
|---|---|
| `images/` | Byte copies of the selected frames |
| `manifest.csv` | `image`, `source_path`, `source_session`, `split`, `width`, `height`, `sha256` per frame |
| `classes.txt` | The labels a reviewer may choose: 65 classes in ID order, then the aliases |
| `prelabels.coco.json` | Model suggestions |
| `images/*.json` | X-AnyLabeling sidecars, one per image, with a `checked` flag |

## Prelabeling

The suggestions come from the served ONNX model through the detection server's own decoder and thresholds:

```bash
uv run --no-sync python -m detection_server.session_tools \
  prelabel-batch --manifest <batch>/manifest.csv \
  --model packages/detection/src/inference/models/aoe2_yolo_v12_nms736.onnx \
  --output <batch>/prelabels.coco.json
```

The command verifies image hashes and refuses any frame that is not `development`, so test frames are not anchored on one model's output. The independent test batch got the merged suggestions of v9, v10 and v11 instead, with model names and scores removed so that review could not favour a candidate.

### Other prelabelers

`detection.labeling.prelabel` works on a plain folder of screenshots with an Ultralytics `.pt` model (default `aoe2_yolo_v6.pt`) and writes YOLO labels and preview images. `detection.labeling.export_coco` converts them to COCO.

For classes the model does not know yet, `--open-vocab` asks a text-prompted detector:

| Backend | Runs | Needs |
|---|---|---|
| `yoloe` | `yoloe-11l-seg.pt` locally | The `autolabel` extra |
| `dinox` | The hosted DINO-X API | `DINOX_API_KEY` |

The prompts are the class names plus the `examples` listed in `classes.yaml`.

## Review in X-AnyLabeling

```bash
xanylabeling --filename <batch>/images --labels <batch>/classes.txt \
  --work-dir <batch> --no-auto-update-check --nodata
```

1. Label every visible, identifiable instance of a supported class, including what the prelabels missed.
2. Fix classes and box extents, and delete false positives.
3. Draw boxes tight around the visible artwork. Cover only the visible part of an occluded object, and leave out shadows, health bars and selection circles.
4. Mark the image checked only after reviewing all of it.

Then export COCO to a directory that does not exist yet:

```bash
xanylabeling convert --task xlabel2coco --mode detect \
  --images <batch>/images --labels <batch>/images \
  --output <batch>/export_<name> --classes <batch>/classes.txt
```

## Label aliases and class mapping

`label_aliases` in `classes.yaml` lists labels that reviewers use but the model does not train as classes of their own:

| Label | Trains as | Why |
|---|---|---|
| `ibex` | `deer` | Hunted like deer and runs away |
| `elephant` | `boar` | Fights back like boar |

`class_mapping.py` is the one place that reads class names and aliases. Converters map by class name, never by numeric ID. `build_test_set` also keeps each box's fine label, so the evaluator can report ibex recall separately.

## Converting to a training dataset

`detection.labeling.prepare_training` reads the export, the images with their sidecars and the batch manifests. A COCO export from another tool such as CVAT works too; without checked sidecars, the caller asserts review with `--reviewed-export`. Its checks and the dataset layout are in [training](training.md#building-the-dataset).

## Independent test set

`detection.labeling.build_test_set` is the only path from a test batch to YOLO labels:

```bash
uv run --no-sync python -m detection.labeling.build_test_set \
  --batch packages/detection/src/real_screenshots/labeling_batch_20261029_independent_test \
  --training-manifest packages/detection/src/training_data_reviewed_20261018/dataset_manifest.json \
  --output tmp/test_data_independent_20261030
```

It refuses:

- a row whose split is not `test`
- a session that any `--training-manifest` lists for training or validation
- a changed image, an unchecked sidecar or a shape that is not a rectangle

The current set is 40 frames at 3024×1672, four from each of ten agent runs, all early Dark Age. Results on it are in [release accuracy](serving-and-evaluation.md#release-accuracy).

## Session tools

Captured sessions can also be labeled and scored one by one, without a batch folder: `python -m detection_server.session_tools <command>`. `--root`, placed before the command, overrides the `quality_sessions/` directory.

| Command | Effect |
|---|---|
| `prelabel --session-id --model` | Writes `prelabels.coco.json` in a `development` session |
| `import-coco --session-id --coco` | Converts a corrected COCO export into YOLO labels. `--replace-unsealed` archives earlier labels |
| `seal --session-id --reviewer` | Records label hashes, reviewer and time. Sealed labels cannot be replaced |
| `audit --output` | Reports class support, coverage, unreviewed sessions and near duplicates across splits |
| `qa-gallery --output-dir` | Draws labels over sample frames for a visual check |

`detection_server.evaluate_sessions` [scores sealed sessions](serving-and-evaluation.md#evaluation-tools).

## Active learning and hard negatives

These older helpers choose which images to label next. They use an Ultralytics `.pt` model (default `aoe2_yolo_v6.pt`) on `real_screenshots/raw/`.

| Command | Effect |
|---|---|
| `active_learning triage` | Ranks images by how unsure the model is: many low-confidence boxes, few boxes or none |
| `active_learning prepare --batch-size 20` | Copies the top images with prelabels into a new batch folder |
| `active_learning integrate --cvat-export` | Copies a YOLO export into `training_data/train/` |
| `hard_negatives --max-conf 0.5` | Lists low-confidence detections of the cavalry classes the model confuses |

Run them as `python -m detection.labeling.<command>`. `integrate` records no source session, so its output cannot go through `prepare_training`.
