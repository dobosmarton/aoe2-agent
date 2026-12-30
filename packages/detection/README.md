# Entity detection (`detection`)

The AoE2: DE entity detector and everything used to make it: inference, training, labeling and sprite extraction. The served model is `aoe2_yolo_v12_nms736`, a fine-tuned YOLO26n with 65 classes that takes a 736x1280 input.

## Use it

```python
from detection.inference.detector import get_detector

detector = get_detector(imgsz=1280, use_sahi=False, model_name="aoe2_yolo_v12_nms736")
entities = detector.detect_fast(screenshot_bytes)
```

Results are for a single frame. Tracking and ownership over time belong to the agent ([tracking](../../docs/agent/tracking.md)).

Only the old v5 weights are in git. Download v12 as described in the [deployment runbook](../../docs/runbooks/deployment.md#detector-weights). If the named model is missing, the detector loads the newest numbered weights it finds and logs a warning.

## Code

| Path in `packages/detection/src/` | Holds |
|---|---|
| `inference/` | Local detector, HTTP client, pre- and postprocessing, thresholds, ownership |
| `training/` | Synthetic scenes, composites, training, ONNX and CoreML export |
| `training/config/classes.yaml` | The 65-class schema |
| `labeling/` | Prelabels, class mapping, dataset and test-set builders |
| `extraction/` | Sprites from the game's `.sld` files |

`packages/detection/registry/aoe2-entity-detector/` holds the [model card](registry/aoe2-entity-detector/README.md), the evaluation and the inference contract of the v12 release. The weights are at tag `v12` of the [model repository](https://huggingface.co/martondobos/aoe2-entity-detector/tree/v12).

Training, labeling and CoreML export need optional extras: `just install-all`.

## Read more

- [Entity detector](../../docs/detection/detector.md): model, thresholds and classes
- [Detector accuracy and serving](../../docs/detection/serving-and-evaluation.md): accuracy and how it is measured
- [Training](../../docs/detection/training.md) and [labeling](../../docs/detection/labeling.md)
- [Retrain the detector](../../docs/runbooks/retrain-detector.md): the full procedure
