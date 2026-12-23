# Retrain the detector

Use this when you have new real frames, or a training change to test, and want a new detector release. You end up with a model scored against the served one on the same test frames and, if it wins, registered and running on the server.

| Steps | What happens | Where |
|---|---|---|
| 1 to 2 | Get and label real frames | Game machine, then the Mac |
| 3 to 5 | Build the training dataset | Mac |
| 6 | Train | NVIDIA GPU |
| 7 to 8 | Export and score the candidate | Mac |
| 9 to 10 | Register and deploy the winner | Mac |

Before you start:

- Run commands from the repository root. `<date>` and `vN` stand for the dataset date and the next model version, `<batch>` for the batch folder's path.
- The dataset, test-set and export directories you name as outputs must not exist yet; the tools refuse to overwrite.
- The existing datasets, labeling batches, test set and sprites (`tmp/sprites_v8`) are gitignored and not published. Without the maintainer's copies, build your own first: [labeling](../detection/labeling.md), [sprite extraction](../detection/sprite-extraction.md) and [training](../detection/training.md) explain how.

## 1. Get frames

Use frames already in `packages/detection/src/real_screenshots/`, or capture a session on the machine running the game:

```bash
uv run --no-sync python -m gameplay_agent.capture_dataset --session-id dev_<date>_match01 \
  --split development --source live_game --map <map> --civilization <civ> \
  --game-version "<build>" --graphics-preset <preset> --ui-scale <scale> \
  --game-stage dark_age --zoom default --count 20 --interval 15
```

1. Copy whole session directories to the Mac without re-encoding.
2. Put the chosen frames in `packages/detection/src/real_screenshots/labeling_batch_<date>_<name>/images/`. Do not pick frames from a session in the independent test batch (`labeling_batch_20261029_independent_test/manifest.csv`).
3. Write the batch's `manifest.csv` with the columns `image` (path relative to the batch folder), `source_path`, `source_session`, `split` (`development`), `width`, `height`, `sha256`.

## 2. Prelabel and review

```bash
uv run --no-sync python -m detection_server.session_tools prelabel-batch \
  --manifest <batch>/manifest.csv \
  --model packages/detection/src/inference/models/aoe2_yolo_v12_nms736.onnx \
  --output <batch>/prelabels.coco.json
uv run --no-sync python -c "from detection.labeling.class_mapping import get_annotation_labels; print('\n'.join(get_annotation_labels()))" > <batch>/classes.txt
```

Import the prelabels into X-AnyLabeling, then review every image:

```bash
xanylabeling --filename <batch>/images --labels <batch>/classes.txt \
  --work-dir <batch> --no-auto-update-check --nodata
```

Fix and add boxes per the convention in [labeling](../detection/labeling.md#review-in-x-anylabeling), and mark each image checked only after reviewing all of it. Then export:

```bash
xanylabeling convert --task xlabel2coco --mode detect \
  --images <batch>/images --labels <batch>/images \
  --output <batch>/export_<date> --classes <batch>/classes.txt
```

## 3. Build the real-only dataset

The composites in step 4 use this dataset's training frames as backgrounds. `prepare_training` takes one `--images-dir`, and the exports together must cover exactly the frames in the manifests. Copy the images and sidecars of every reviewed batch into one directory (`<reviewed>`), then pass every export and every manifest:

```bash
R=packages/detection/src/real_screenshots
uv run --no-sync python -m detection.labeling.prepare_training \
  --cvat-export $R/labeling_batch_20261011_xanylabeling_review/export_relabel_20261030 \
  --cvat-export <batch>/export_<date> \
  --images-dir <reviewed> \
  --manifest $R/labeling_batch_20261011_development/manifest.csv \
  --manifest $R/labeling_batch_20261011_scenario_addendum/manifest.csv \
  --manifest <batch>/manifest.csv \
  --historical-real packages/detection/src/training_data_v9_slim \
  --oversample-real 4 \
  --output packages/detection/src/training_data_real_<date> --dry-run
```

Check the summary (real train and validation counts, classes without real boxes), then rerun without `--dry-run`.

## 4. Generate composites and the synthetic source

```bash
uv run python -m detection.training.generate_composites \
  --dataset packages/detection/src/training_data_real_<date> \
  --sprites tmp/sprites_v8 \
  --output packages/detection/src/training_data_composite_<date> \
  --train 1000 --val 100
```

Open a sample of `train/images/` with its labels before going on.

Then join the renders and the composites in `packages/detection/src/training_data_synth_<date>/`. No script does this:

- Copy the composite set's `dataset.yaml` into it.
- In `train/` and `val/`, fill `images/` and `labels/` with symlinks to the files of `training_data_v9_synth` (prefix the names with `render_`) and of the composite set (prefix `comp_`).
- Each image and its label need the same stem.

## 5. Build the training dataset

Repeat the step 3 command with the same exports, images and manifests, plus `--synthetic packages/detection/src/training_data_synth_<date>` and `--output packages/detection/src/training_data_<date>`. Check the dry run, then rerun without `--dry-run`. The real train/validation split comes out the same because the session split uses the same seed.

## 6. Train

On a machine with an NVIDIA GPU and the repo:

```bash
just train yolo26n.pt --data packages/detection/src/training_data_<date>/dataset.yaml \
  --name aoe2_yolo_vN --cache ram
```

On a rented GPU, tar the dataset, upload it with `packages/detection/src/training/train_yolo.py`, and run `python train_yolo.py --model yolo26n.pt` with the same flags. [Where training runs](../detection/training.md#where-training-runs) covers smaller uploads and the maintainer's RunPod scripts.

Keep the defaults (MuSGD, lr 0.01, 150 epochs, no early stop) unless the change is the experiment.

Copy the final checkpoint, `runs/aoe2_yolo_vN/weights/last.pt`, to `packages/detection/src/inference/models/aoe2_yolo_vN.pt`. Do not use `best.pt`: it was picked on a validation split too small to choose by.

## 7. Export

```bash
M=packages/detection/src/inference/models
cp $M/aoe2_yolo_vN.pt $M/aoe2_yolo_vN_nms736.pt
just export-onnx $M/aoe2_yolo_vN_nms736.pt --imgsz 736 1280 --no-end2end
```

## 8. Score on the independent test set

Rebuild the test set with the candidate dataset's manifest added; the build fails if any test session was used for training:

```bash
uv run --no-sync python -m detection.labeling.build_test_set \
  --batch packages/detection/src/real_screenshots/labeling_batch_20261029_independent_test \
  --training-manifest packages/detection/src/training_data_reviewed_20261018/dataset_manifest.json \
  --training-manifest packages/detection/src/training_data_<date>/dataset_manifest.json \
  --output tmp/test_data_independent_<date>
```

Score the served model and the candidate on the same set:

```bash
for m in aoe2_yolo_v12_nms736 aoe2_yolo_vN_nms736; do
  uv run --no-sync python -m detection_server.evaluate --split test \
    --model packages/detection/src/inference/models/$m.onnx \
    --data tmp/test_data_independent_<date> \
    --output tmp/evaluations/$m-independent-<date>.json
done
```

Compare:

- micro precision, recall and F1
- recall per class for villager, sheep, deer, boar, berry bush, town center and house
- ibex recall, under `fine_labels`

Promote only a candidate that wins on the same frames. A frame that informed training or threshold choice cannot stay in the test set; if one did, label a fresh test batch.

## 9. Register

1. Update `packages/detection/registry/aoe2-entity-detector/`: `README.md`, `EVALUATION.md`, `evaluation.json` from step 8, and `inference-contract.json` with the SHA-256 of the model, checkpoint and class schema.
2. Commit those files.
3. Publish them to the Hugging Face repository with `model.onnx`, `model.pt` and `classes.yaml`, as a tagged version.

[Model registry](../detection/serving-and-evaluation.md#model-registry) lists what each file holds.

## 10. Deploy

On the Mac, restart the detection server on the exported file and check the reported model and class count:

```bash
just server --model packages/detection/src/inference/models/aoe2_yolo_vN_nms736.onnx
curl http://localhost:8420/health
```

Point the agent at the same version: set `AOE2_DETECTION_MODEL=aoe2_yolo_vN_nms736`, or change the `detection_model` default in `apps/agent/src/config.py`. Keep the previous `.onnx` for rollback.
