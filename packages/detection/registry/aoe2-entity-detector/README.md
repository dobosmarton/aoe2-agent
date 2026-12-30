---
license: agpl-3.0
pipeline_tag: object-detection
library_name: ultralytics
tags:
  - age-of-empires-ii
  - yolo26
  - onnx
  - pytorch
model-index:
  - name: aoe2-entity-detector
    results:
      - task:
          type: object-detection
        dataset:
          name: AoE2:DE independent real-frame test set (40 frames, 10 held-out sessions)
          type: private
        metrics:
          - type: precision
            value: 0.930
            name: Micro precision (IoU 0.50, deployed thresholds)
          - type: recall
            value: 0.823
            name: Micro recall (IoU 0.50, deployed thresholds)
          - type: f1
            value: 0.873
            name: Micro F1 (IoU 0.50, deployed thresholds)
---

# AoE2 entity detector

This model detects 65 entity classes in Age of Empires II: Definitive Edition
screenshots. It is the perception model of a game-playing agent. `model.onnx`
is the file that the project's Mac-hosted detector server runs; `model.pt` is
the matching Ultralytics checkpoint for further training. This repository is an
artifact registry, not a hosted inference API. Each version is a new commit with
a tag (`v9`, `v12`); consumers must pin a commit or a tag.

## Release v12 (November 2026)

| | v9 (previous release) | v12 (this release) |
| --- | --- | --- |
| Classes | 60 | 65 (adds goat, cow, buffalo, horse, rhinoceros) |
| ONNX input | 1 × 3 × 1280 × 1280 | 1 × 3 × 736 × 1280 |
| ONNX head | end-to-end, 300 rows of xyxy, score, class | one-to-many, raw anchors; **NMS required** |
| Independent test F1 | 0.842 (P 0.963, R 0.748) | **0.873** (P 0.930, R 0.823) |

Both models were scored on the same independent test set with the same
pipeline. The F1 gain is +0.031 (exact session permutation test over the 10
test sessions, p = 0.045; v12 is better in 8 of 10 sessions).

The v12 gain comes from units and animals. Recall against v9: villager 0.800 vs
0.657, sheep 0.591 vs 0.455, deer 0.581 vs 0.210, boar 0.964 vs 0.582, berry
bush 0.750 vs 0.500. Three resource classes lost some recall: tree 0.877 vs
0.921, gold mine 0.761 vs 0.817, stone mine 0.673 vs 0.776. v12 also makes more
false positives (77 vs 36 on 1,248 boxes).

## Intended use

The supported use is screen-based perception for the project's game agent on
1080p-class or Retina captures of the game window. The model is fine-tuned from
the Ultralytics YOLO26n base model.

## Training

- Data: 264 unique real game screenshots with reviewed labels (each repeated 4
  times per epoch), 2,400 synthetic scenes rendered from game sprites on game
  terrain, and 1,000 copy-paste composites (game sprites pasted onto real
  training screenshots at the real screen scale). Neither the images nor the
  extracted sprites are released.
- Labels: reviewers label ibex and elephant separately; the model trains them as
  `deer` and `boar` (`label_aliases` in `classes.yaml`).
- Recipe: Ultralytics 8.4.54, YOLO26n, imgsz 1280, batch 16, 150 epochs, no early
  stop, final epoch exported, MuSGD (lr 0.01, momentum 0.9), seed 0.
- A controlled 2 × 2 experiment with 2 seeds per cell (optimizer × composites)
  showed that AdamW at lr 0.000145, which earlier releases used, underfits
  (mean F1 0.840 vs 0.861 on the same data). The F1 spread between seeds is
  about 0.005; per-class recall on rare classes moves more (gold mine up to
  0.085).

## Continue training

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

checkpoint = hf_hub_download("martondobos/aoe2-entity-detector", "model.pt", revision="v12")
model = YOLO(checkpoint)
model.train(data="your_dataset.yaml", imgsz=1280, optimizer="MuSGD", lr0=0.01)
```

PyTorch checkpoints use pickle; load them only from sources you trust. To get
the end-to-end ONNX graph instead of the served one, export the checkpoint with
`end2end=True`.

## Inference contract

See `inference-contract.json` and `classes.yaml`. The class names are also in
the ONNX metadata (`names`).

1. Letterbox the RGB screenshot into 736 (height) × 1280 (width): resize with
   scale `min(1280 / w, 736 / h)`, centre it on a (114, 114, 114) canvas.
   Normalize to float32 in `[0, 1]` and transpose to NCHW.
2. The output `output0` is `[1, 69, 19320]`: rows 0 to 3 are box centre x,
   centre y, width and height in model-input pixels; rows 4 to 68 are one score
   per class.
3. Keep the best class per anchor, apply the confidence thresholds (0.35
   default; 0.25 villager and berry bush; 0.20 sheep, deer and relic; 0.55
   mill), then run a **class-wise NMS at IoU 0.5**. Without the NMS the output
   has many duplicate boxes.
4. Map boxes back with `orig = (coord - pad) / scale`.

The 736 × 1280 shape keeps the training scale for frames with an aspect ratio
of 1.74 or wider (16:9, or the 3024 × 1672 captures used here). A narrower
frame (4:3, 16:10) is scaled down more than in training and loses small
objects; export `model.pt` at 1280 × 1280 for such frames. On an Apple M2 Pro
the CoreML execution provider (MLProgram format) runs the forward pass in about
10 ms.

## Evaluation and limitations

On an **independent test set** of 40 real screenshots (1,248 labeled boxes)
from 10 capture sessions that no training or validation manifest used, the
served `model.onnx` reaches micro **precision 0.930, recall 0.823 and F1 0.873**
at IoU ≥ 0.50, with the deployed thresholds and the decoder described above.
The thresholds were last changed in July 2026, before the test set existed.

Limitations:

- All 40 test frames are early Dark Age. Feudal and Castle Age armies, castles
  and walls are not tested.
- The test labels omit some occluded units that the game draws as outlines.
  About 10 of 16 villager false positives that we inspected were such units.
- The score is a still-frame score. It does not show that the agent gathers or
  fights better; that needs game-level runs.
- Rare classes have few or no test boxes, so their numbers are not reliable.

See [the evaluation protocol and per-class results](EVALUATION.md) and
[machine-readable counts and hashes](evaluation.json). The screenshots and
labels are not released.

## License and terms

The model weights are available under the [GNU Affero General Public License
v3.0 (AGPL-3.0)](LICENSE). You may use, modify, and redistribute them,
including commercially, subject to that license. This project imposes no
additional noncommercial-use restriction or fee.

Users integrating the model into an application or service must meet applicable
AGPL-3.0 obligations, including corresponding-source requirements. For
different terms covering Ultralytics technology, contact Ultralytics about its
Enterprise license. This is an independent fine-tune, not an official
Ultralytics release. The model is provided as-is, without warranty.

## Provenance

- Served registry artifact: `model.onnx`
- ONNX SHA-256: `838c1a10198f7629c761cda7bbb35ae4b61d60992c4d91899f4d025487d3a209`
- Fine-tuning artifact: `model.pt`
- PyTorch SHA-256: `f33bae04e68417438a7774a2fb9a03078bbe6d13dd5f43ceafe9b1c573eefb02`
- Class schema SHA-256: `262f2d248e7a81ef688284456bc59e9fd63b8c5f8a3f5eb8c1572d543aa789b3`
- Detector source revision: `38af32ff9751014d5275ade8585a35524186e401`

For reproducible game runs, download a tag- or commit-pinned revision and
verify the ONNX and class-schema checksums before starting the detector server.
Do not download weights in the agent's frame-processing loop.
