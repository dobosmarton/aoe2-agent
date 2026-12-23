# Detector training

The entity detector is a YOLO26n model fine-tuned on three kinds of images: reviewed real screenshots, synthetic scenes rendered from game sprites, and composites that paste sprites onto real frames. The code is in `packages/detection/src/training/` and `packages/detection/src/labeling/`. The model it produces is described in [the detector](detector.md).

## In short

- v12 trained on only 264 unique real frames, so [most training images are generated](#training-data-sources) from the game's own sprites.
- Synthetic renders draw objects 2 to 3 times too large, so [composites](#scale-matched-composites) paste sprites onto real frames at the size the game draws them.
- Train and validation frames are [split by whole session](#building-the-dataset), because frames from one match are near duplicates.
- Every [training setting is explicit](#training-entry-point). Ultralytics' automatic optimizer picked a learning rate that underfits (mean F1 0.840 against 0.861).
- The [final epoch is the model](#training-entry-point), and a separate 40-frame test set [decides promotion](#evaluation-and-promotion): 8 validation frames cannot pick a checkpoint.

## Data flow

```mermaid
flowchart TB
    SP["Sprite PNGs"] --> GEN["generate_training_data.py"]
    TER["Terrain backgrounds"] --> GEN
    SP --> COMP["generate_composites.py"]
    REAL["Real frames"] --> P1["prepare_training.py<br/>real only"]
    P1 --> COMP
    GEN --> P2["prepare_training.py<br/>real + synthetic"]
    COMP --> P2
    REAL --> P2
    P2 --> TRAIN["train_yolo.py"]
    TRAIN --> EXP["export_onnx.py"]
    EXP --> EVAL["evaluate.py on the<br/>independent test set"]
```

`prepare_training.py` runs twice. The first pass gives the composite generator a set of real training frames to use as backgrounds, and the second builds the final dataset. Sprites come from [sprite extraction](sprite-extraction.md), real labels from the [labeling workflow](labeling.md).

## Training data sources

What the served v12 model was trained on:

| Source | Made by | Unique images | Images on disk |
|---|---|---:|---:|
| Reviewed real frames | X-AnyLabeling review, see [labeling](labeling.md) | 45 | 180 |
| Historical real frames | An older labeled set | 219 | 876 |
| Synthetic renders | `generate_training_data.py` | 2,400 | 2,400 |
| Copy-paste composites | `generate_composites.py` | 1,000 | 1,000 |
| Total | | 3,664 | 4,456 |

- Each real image is repeated 4 times (`--oversample-real 4`).
- Validation is 8 real frames from held-out sessions. Another 700 synthetic images go to a separate `synthetic_val/` split that the trainer never sees.
- Eleven of the 65 classes have no real box anywhere in the dataset: wonder, krepost, trade_cart, hand_cannoneer, eagle_line, scorpion, trebuchet, king, unique_infantry, unique_siege and unique_ship.
- The historical frames are 1280×831 screenshots of the whole VM window, with menu bar and dock. Their old train and validation images are near duplicates of each other, so all of them go to training.

The datasets, real screenshots and sprites are gitignored and not published. The commands on this page need your own copies.

## Synthetic renders

`generate_training_data.py` pastes extracted sprites onto a background and writes YOLO labels from the paste positions. By default it writes 1280×720 images with an 80/20 train and validation split and seed 42.

| Feature | Setting |
|---|---|
| Backgrounds | `--backgrounds` (terrain PNGs), `--real-screenshots` with `--real-bg-ratio` (default 0.5), or procedural biome colours |
| Water scenes | `--water-backgrounds` with `--water-fraction` (default 0.15); boats and fish then appear only on water |
| Rare classes | `_OVERSAMPLE_WEIGHTS` raises per-image counts 2 to 2.5 times for confusable cavalry and unique units |
| Distant units | A quarter of unit instances drawn at 0.18 to 0.30 scale |
| UI on units | Selection outlines, health bars and garrison badges drawn over some sprites; boxes unchanged |
| Image effects | Brightness, contrast, saturation, blur, fog, fake HUD panels, JPEG artefacts, colour shift, vignette. `--no-enhanced-aug` keeps only the first four, and also turns off the UI and zoom rows |
| Occlusion | A label is dropped when at least half of its box is under fog or a panel |
| Zoom | 30% of images scaled by 0.7 to 1.3, labels included |

`build_terrain_backgrounds.py` makes the terrain PNGs by cropping, jittering and blending the game's DDS ground textures.

## Scale-matched composites

`generate_composites.py` uses real training frames as canvases and keeps every reviewed label already in them.

- **Size.** Sprites are scaled by `frame width / 3024`, with a jitter of 0.92 to 1.08. Real building labels match native sprite sizes at that scale.
- **Placement.** Sprites stay out of the HUD, off dark or unexplored ground, and clear of existing labels.
- **Scenes.** `plan_groups` mixes villager groups, a herd, wildlife, sometimes an army and one or two buildings. Trees and mines are never pasted, because one sprite cannot reproduce a labeled group of them.
- **Seams.** Sprites are pasted in isometric draw order, and half get a slight edge blur, so the detector cannot learn to spot paste marks.
- **Labels.** Unit boxes are padded 4.5% per side to match how reviewers draw them. `ibex` and `elephant` sprites are written as the class they [train as](labeling.md#label-aliases-and-class-mapping).

Only frames with a known HUD layout are used (3024×1672 captures and 1280×831 VM screenshots). `composite_manifest.json` records the seed, source hashes and pasted counts per image.

## Building the dataset

`detection.labeling.prepare_training` assembles every training dataset from annotation exports (`--cvat-export`), the original images and the batch manifests. It is strict, because one leaked frame makes a score meaningless:

1. It accepts only frames marked `development` and checks each image's hash and size against its manifest.
2. It requires review evidence: a checked X-AnyLabeling sidecar per image, or `--reviewed-export` for exports without sidecars.
3. It maps classes by name, not by ID, applies label aliases and validates every box.
4. It splits real frames into train and validation by whole session (`--val-split` 0.15, `--seed` 42).
5. It adds `--historical-real` frames to training only, and splits `--synthetic` data between training and `synthetic_val/`.
6. It refuses identical images in training and validation, and an `--output` that already exists.

`--dry-run` prints the summary without writing.

```
training_data_<name>/
├── dataset.yaml            # train/images, val/images, names from classes.yaml
├── dataset_manifest.json   # input hashes, sessions per split, every image
├── merge_summary.json      # counts per source and class
├── train/{images,labels}/  # real_*, historical_*, synth_*
├── val/{images,labels}/    # real frames from validation sessions
└── synthetic_val/          # diagnostics only
```

`--synthetic` takes one directory. For v12 it was a folder of symlinks that joined the renders and the composites; no script in the repo builds it. The [runbook](../runbooks/retrain-detector.md#4-generate-composites-and-the-synthetic-source) describes the layout.

## Training entry point

```bash
just train yolo26n.pt --data packages/detection/src/<dataset>/dataset.yaml --name aoe2_yolo_vN
```

The first argument is the base model and must come before the flags. `--data` and `--name` are required.

| Flag | Default | Notes |
|---|---|---|
| `--imgsz` | 1280 | Inference must letterbox at the same scale |
| `--epochs`, `--batch` | 150, 16 | |
| `--optimizer`, `--lr0`, `--momentum` | `MuSGD`, 0.01, 0.9 | Never `auto`; see below |
| `--warmup-bias-lr` | 0.0 | |
| `--patience` | 0 | No early stop |
| `--seed` | 0 | Training also sets `deterministic=True`; vary the seed to measure noise |
| `--cache` | `none` | `ram` or `disk` skips image decoding after epoch 1 |
| `--device`, `--workers` | 0, 8 | `--device` is a CUDA index |
| `--save-period` | -1 | 1 keeps every epoch, for checkpoint averaging |
| `--cls-gain`, `--box-gain`, `--dfl-gain` | unset | Loss-gain overrides |
| `--resume` | off | Continues `runs/<name>/weights/last.pt` |
| `--export-onnx` | off | Writes a square 1280 ONNX, which is [not the served export](#export) |

**Why not `--optimizer auto`.** Ultralytics chooses by iteration count: AdamW at lr 0.000145 below 10,000 iterations, MuSGD at lr 0.01 above. Adding data therefore changed the learning rate about 70 times without anyone asking. In an experiment with two seeds per setting, AdamW reached a mean F1 of 0.840 on the independent test set and MuSGD 0.861 on the same data.

**Why `last.pt`.** The model of record is the final epoch, `runs/<name>/weights/last.pt`, never `best.pt`. Ultralytics picks `best.pt` on the validation split, and 8 frames are too few to choose by.

**Augmentation.** The script adds hue, saturation and brightness jitter, up to 10° rotation, scaling, horizontal flips, mosaic and mixup. There is no vertical flip, since the game's view is isometric.

## Where training runs

Training needs an NVIDIA GPU. `train_yolo.py` also runs on its own: on a rented machine without the `detection` package it needs only `ultralytics`, and it prints which files to download.

`scripts/pack_dataset_for_runpod.py --src <dataset> --out <dataset>_slim` re-encodes the images as JPEG with a long side of 1280 for a faster upload.

The maintainer's checkout also has RunPod scripts in `tmp/r1_optimizer_2x2/` that create a pod with a price limit and a terminate-after time, upload the data, start the run, download the results and delete the pod. `tmp/` is gitignored, and the scripts hard-code the datasets of the optimizer experiment.

## Export

The served graph is 736×1280 with the one-to-many head:

```bash
cp aoe2_yolo_vN.pt aoe2_yolo_vN_nms736.pt
just export-onnx packages/detection/src/inference/models/aoe2_yolo_vN_nms736.pt --imgsz 736 1280 --no-end2end
```

[The served model](detector.md#the-served-model) gives the reasons for both choices, and [exporting a model](serving-and-evaluation.md#exporting-a-model) the other options.

## Evaluation and promotion

A candidate is compared with the served model on the [independent test set](labeling.md#independent-test-set): 40 real frames from 10 sessions that no training or validation manifest uses. `python -m detection_server.evaluate --split test` scores the exact ONNX file through the server's decoder and thresholds. The validation split and the synthetic images play no part in the choice.

Next steps: [scores and tools](serving-and-evaluation.md#release-accuracy), or the full procedure in [retrain the detector](../runbooks/retrain-detector.md).
