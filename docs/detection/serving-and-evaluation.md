# Detector accuracy and serving

On 40 real Dark Age screenshots from games it never trained on, the served detector (release v12) reaches precision 0.930, recall 0.823 and F1 0.873. This page explains how that was measured and what it leaves out, then how the model is served, exported and released.

## In short

- When the detector reports an object, it is right [93% of the time](#release-accuracy). It finds 82% of the objects a person labelled. The previous release, v9, scored F1 0.842 on the same frames.
- Sheep and deer are the weak spot: it finds fewer than 60% of them.
- [Later ages are untested](#what-the-score-leaves-out): the test frames have no castles or walls, and no army units except nine scouts.
- The evaluator runs the server's own code on the exact ONNX file, so the score [describes what is served](#how-it-is-measured).
- [The server](#running-the-server) runs on the Mac, off the Windows VM that runs the game. It handles one frame at a time and [refuses a second](#one-inference-at-a-time) instead of queueing it, because a frame that waits is stale.

## Release accuracy

Release v12 on the independent test set, with the deployed confidence thresholds. The raw output is the release's [`evaluation.json`](https://huggingface.co/martondobos/aoe2-entity-detector/blob/v12/evaluation.json):

| Images | Labels | TP | FP | FN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | 1,248 | 1,027 | 77 | 221 | 0.930 | 0.823 | 0.873 |

Per class, for classes with at least 9 test boxes:

| Class | Boxes | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| tree | 405 | 0.978 | 0.877 | 0.924 |
| villager | 335 | 0.854 | 0.800 | 0.826 |
| house | 101 | 1.000 | 0.970 | 0.985 |
| gold_mine | 71 | 1.000 | 0.761 | 0.864 |
| sheep | 66 | 0.929 | 0.591 | 0.722 |
| deer (incl. ibex) | 62 | 0.857 | 0.581 | 0.692 |
| boar | 55 | 0.898 | 0.964 | 0.930 |
| stone_mine | 49 | 0.971 | 0.673 | 0.795 |
| berry_bush | 40 | 0.938 | 0.750 | 0.833 |
| town_center | 39 | 1.000 | 1.000 | 1.000 |
| mill | 9 | 0.900 | 1.000 | 0.947 |
| scout_line | 9 | 1.000 | 0.667 | 0.800 |

### What the score leaves out

- **Later ages.** All 40 frames are early Dark Age. Armies, castles and walls are untested.
- **Rare classes.** Only the 12 classes above have at least 9 test boxes. Farm, lumber camp and tower have 2 or 3, and the other 50 have none.
- **Exact villager precision.** The labels omit occluded units that the game draws as outlines, so the real figure is somewhat higher.
- **Play.** It scores still frames and says nothing about game outcomes.

## How it is measured

- **Test set.** 40 real 3024x1672 screenshots, four from each of 10 agent games that no training or validation set used, with 1,248 boxes [reviewed by a person](labeling.md#independent-test-set).
- **Matching.** Each prediction is matched to at most one label of the same class at IoU 0.5 or more. Precision, recall and F1 pool the counts over all classes. This is [not mAP](../appendix/01-yolo-and-object-detection.md#scoring-a-detector).
- **Code path.** The evaluator calls the server's own `_detect_single` on the exact ONNX file, then the client's NMS. It uses the CPU provider, while the Mac server uses CoreML.

### Evaluation tools

| Module | Scores | Use it to |
|---|---|---|
| `detection_server.evaluate` | A YOLO dataset, `--split val` or `test`, `real_*` images only | Write a release's `evaluation.json` |
| `detection_server.evaluate_sessions` | Sealed, reviewed capture sessions, `--split development` or `final_test` | Score whole sessions. `final_test` refuses to run without `--attest-isolated-final-test` |
| `detection_server.benchmark_latency` | The `val` split, on CPU | Get median and p95 time from decoded image to final boxes |

The release command:

```bash
uv run --package detection-server python -m detection_server.evaluate \
  --model packages/detection/src/inference/models/aoe2_yolo_v12_nms736.onnx \
  --data tmp/test_data_independent_20261030 --split test \
  --output packages/detection/registry/aoe2-entity-detector/evaluation.json
```

The test screenshots and labels are not published. [Retrain the detector](../runbooks/retrain-detector.md) covers comparing and promoting a candidate.

## Running the server

The detection server is a FastAPI app in `apps/detection-server/` that loads one model and answers single-frame requests over HTTP. It runs on the macOS host so inference can use CoreML.

```bash
just server --model packages/detection/src/inference/models/aoe2_yolo_v12_nms736.onnx
```

Other flags are `--host` (default `0.0.0.0`) and `--port` (default `8420`). Model weights are gitignored, so copy them onto the host first.

The server chooses its model from `--model` alone. `AOE2_DETECTION_MODEL` names the model for the agent's in-process detector and fallback, so point both at the same file.

| Model file | Backend reported | Runtime |
|---|---|---|
| `.onnx`, CoreML provider available | `onnx_coreml` | onnxruntime with the CoreML provider (`ModelFormat: MLProgram`), then CPU |
| `.onnx`, no CoreML provider | `onnx_cpu` | onnxruntime on CPU |
| `.mlpackage`, `.mlmodel` or a directory | `coreml` | `coremltools` on CPU and Neural Engine. Needs the `coreml` extra of `detection`. If loading fails it tries the `.onnx` beside it |

## Endpoints

| Method and path | Parameters | Returns |
|---|---|---|
| `GET /health` | none | `{status, model_path, backend, num_classes}` |
| `POST /detect` | multipart `file`; query `imgsz` 320 to 1920, default 640 | One letterboxed pass. A static ONNX graph overrides `imgsz`. On the `coreml` backend, an `imgsz` above the model's input size switches to tiling |
| `POST /detect/sahi` | multipart `file`; `tile_size` 320 to 1280 (default 640); `overlap` 0 to 128 (default 32) | Square tiles, merged into one list. The served 736x1280 graph does not accept square tiles, and the agent never calls this |

Both detection endpoints return a `DetectionResponse`:

| Field | Content |
|---|---|
| `detections` | `class_name`, `bbox` (x1, y1, x2, y2 in original pixels), `center`, `confidence`, `area`. No IDs; the client assigns them |
| `inference_ms` | Server time for the inference |
| `tile_count` | 1 for `/detect` |
| `image_size` | Width, height |

The server applies the [per-class thresholds](detector.md#confidence-thresholds), including the 0.55 floor for mills.

## One inference at a time

One lock guards the model. A request that finds it taken returns immediately:

```http
HTTP/1.1 503 Service Unavailable
Retry-After: 1

{"reason": "detector_busy", "retry_after_ms": 200}
```

```mermaid
sequenceDiagram
    participant G as GameSource
    participant C as RemoteDetector
    participant S as Detection server
    G->>C: detect_fast(jpeg)
    C->>S: POST /detect?imgsz=1280
    alt lock free
        S->>S: letterbox, infer, decode, thresholds
        S-->>C: 200 DetectionResponse
        C-->>G: entities after client NMS
    else lock held
        S-->>C: 503 detector_busy
        C-->>G: DetectionBusyError
        G->>G: discard frame, count it as busy
    end
```

An inference whose client has disconnected still releases the lock when it finishes. For connection errors and other failures, see [remote client](detector.md#remote-client).

## Connecting the agent

Set `AOE2_DETECTION_HOST` to the server's base URL, for example `http://192.168.64.1:8420` from a VM on the Mac's bridge network. With it unset the agent runs the detector in its own process. Host networking is in [deployment](../runbooks/deployment.md#on-the-macos-host), the everyday start procedure in [Start the agent on the Windows VM](../runbooks/windows-vm-agent-bringup.md).

## Exporting a model

The ONNX file is written next to the checkpoint with the same stem, so the served export starts by copying the checkpoint to the served name:

```bash
cp packages/detection/src/inference/models/aoe2_yolo_v12.pt \
   packages/detection/src/inference/models/aoe2_yolo_v12_nms736.pt
just export-onnx packages/detection/src/inference/models/aoe2_yolo_v12_nms736.pt --imgsz 736 1280 --no-end2end
```

Without flags, `just export-onnx` writes a static 1280x1280 graph with the end-to-end head. [The served model](detector.md#the-served-model) explains why v12 uses neither. Keep exports static: the onnxruntime CoreML provider cannot build a plan for a dynamic graph at 1280.

`just export-coreml <model.pt>` writes an `.mlpackage` at image size 640. Always pass the model, because the recipe's default path does not exist from the repository root. v12 is served from ONNX.

## Model registry

Releases live in the Hugging Face model repository [martondobos/aoe2-entity-detector](https://huggingface.co/martondobos/aoe2-entity-detector). Each release is a tagged commit, and consumers pin a tag or commit. The served release is `v12`.

`packages/detection/registry/aoe2-entity-detector/` is the source of the release documents. **The copy in this repository still describes release v9** (60 classes, 1280x1280 input, F1 0.688 on a 32-image validation split), so do not read v12 figures or hashes from it.

| File | Holds |
|---|---|
| `README.md` | Model card: intended use, limitations, AGPL-3.0 terms, provenance hashes |
| `inference-contract.json` | Machine-readable contract: input, output layout, thresholds, NMS, SHA-256 of the model and class schema |
| `EVALUATION.md` | Evaluation protocol, per-class results, reproduction command |
| `evaluation.json` | Output of `detection_server.evaluate`: counts, per-class metrics, thresholds, runtime versions, input hashes |

A published release also carries `model.onnx`, `model.pt` and `classes.yaml`. In v12, `model.onnx` is the file served locally as `aoe2_yolo_v12_nms736.onnx`. Verify the ONNX and class-schema hashes before serving a downloaded model.
