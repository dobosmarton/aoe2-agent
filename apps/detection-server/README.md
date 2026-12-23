# Detection server (`detection-server`)

A small FastAPI server that runs the YOLO detector on a Mac, so a Windows VM only has to capture the screen and send input. It handles one frame at a time and replies `503 detector_busy` rather than queueing, because a queued frame would be stale.

## Run it

Weights are not in git. Download them as described in the [deployment runbook](../../docs/runbooks/deployment.md#detector-weights), then:

```bash
just server --model packages/detection/src/inference/models/aoe2_yolo_v12_nms736.onnx
curl -s http://localhost:8420/health
# {"status":"ok","model_path":"...","backend":"onnx_coreml","num_classes":65}
```

It listens on `0.0.0.0:8420`; change that with `--host` and `--port`. Point the agent at it with `AOE2_DETECTION_HOST=http://<mac-ip>:8420`.

An `.onnx` model uses the CoreML provider when onnxruntime has one, and the CPU otherwise. An `.mlpackage` needs the `coreml` extra (`just install-all`).

## Code

| File in `apps/detection-server/src/` | Holds |
|---|---|
| `app.py` | `GET /health`, `POST /detect`, `POST /detect/sahi` |
| `classes.yaml` | Fallback class names (60), used only when a model file has none embedded. v12 embeds its 65 |
| `evaluate.py`, `evaluate_sessions.py` | Precision, recall and F1 on labeled frames |
| `benchmark_latency.py` | CPU latency |
| `session_tools.py` | Prelabels, imports, audits and seals capture sessions |

## Read more

- [Detector accuracy and serving](../../docs/detection/serving-and-evaluation.md): backends, endpoints, exports
- [Entity detector](../../docs/detection/detector.md): the model it serves
