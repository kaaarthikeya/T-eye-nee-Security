# On-device ML: non-autoregressive decisions on embedded hardware

ECE 690D project. A camera watches a space, a small vision model turns each frame into a short
text description, and [Laya](https://huggingface.co/convaiinnovations/laya) (a non-autoregressive
ModernBERT decision model) answers typed yes/no questions about it in one forward pass, all on an
**Arduino UNO Q** (4-core ARM64, 3.6 GB RAM, no GPU).

**Current status (2026-12-01):**

- **Live pipeline (2026-11-22):** the full camera → YOLO → Laya pipeline runs live on the UNO Q. The
  UCA fine-tuned model is 2.1× faster than the default (7.8 s vs 16.5 s per decision), but neither
  model is accurate enough yet. See [`live_bench/RESULTS.md`](live_bench/RESULTS.md).
- **Training data (2026-11-29 – 12-01):** to train Laya on the kind of text the camera produces, UCF-Crime
  videos have been turned into YOLO + tracker text states (one per 3 s window): **195,623 states**, 84,332 from the
  13 anomaly classes (944 videos) and 111,291 from 430 normal training videos. The team labels each state itself,
  because UCF-Crime's class is per video, not per window. Draft labels from the source class are in
  `state_genetation/cleaned_data.csv` (`label.py`). See [`state_genetation/README.md`](state_genetation/README.md).
- **Next:** label the states, fine-tune Laya on them (proposed format in
  [`label_format.json`](label_format.json)), then re-run the live benchmark. Open items are in [`TODO.md`](TODO.md).

## Repo layout

| Folder | What it is |
|---|---|
| [`live_bench/`](live_bench/) | **Live A/B benchmark on the UNO Q**: camera → YOLO11n → sentence → default and UCA Laya models on the same input. Harness, scene scripts, results, [`RUNBOOK.md`](live_bench/RUNBOOK.md), [`RESULTS.md`](live_bench/RESULTS.md) |
| [`state_genetation/`](state_genetation/) | **Training data**: UCF-Crime videos → YOLO11n + ByteTrack → one text state per 3 s window, as CSVs per class. Per-class counts, how anomaly vs normal videos are processed, and run notes are in its [`README.md`](state_genetation/README.md) |
| [`label_format.json`](label_format.json) | Proposed training example format for Laya on the states: incident type, severity, needs_alert |
| [`pin_training/`](pin_training/) | UCA (UCF-Crime captions) fine-tuning of Laya and INT8 quantization of its encoder: produces the "UCA" model |
| [`method_a/`](method_a/) | Prototype of the text-state approach: YOLOv8 tracks → text state → Laya on a video clip (PyTorch, GPU) |
| [`method_b/`](method_b/) | Prototype of injecting visual embeddings (SigLIP) straight into Laya's token stream |
| [`docs/architecture/`](docs/architecture/) | Architecture diagrams and how the deployed pipeline differs from the designs |
| [`prjt/`](prjt/) | Early warm-up: MNIST character recognition (Keras) |
| [`TODO.md`](TODO.md) | Open work and team decisions |

## Architecture

```mermaid
flowchart LR
  cam[C920 camera<br/>640×480] --> yolo[YOLO11n ONNX<br/>person boxes]
  yolo --> rules[Team rules<br/>count · lying · motion · timers]
  rules --> describe["describe()<br/>one English sentence"]
  describe --> laya[Laya ONNX<br/>3 yes/no questions]
  laya --> out[emergency · expected activity · needs employee]
```

Only the boxes come from YOLO. Lying, motion, timers and the sentence are our own code (`describe()`),
so the model only ever sees what we choose to write. Details, plus the method A/B design diagrams:
[`docs/architecture/README.md`](docs/architecture/README.md).

## What lives where

| Thing | Location |
|---|---|
| This repo | GitHub `kaaarthikeya/ondevice_ml` |
| Board code: deployed pipeline, older bench scripts | UNO Q `~/laya/src/` (`pipeline.py`, `bench.py`, `test_laya.py`, `test_yolo.py`). **Not in git yet.** |
| Default Laya model | UNO Q `~/laya/models/laya.onnx` (HF `bgoldfarb93/laya-int8`) |
| UCA Laya model | UNO Q `~/laya/UCA_INT8_Test/laya.int8.onnx` (built by `pin_training/quantize_encoder.py`) |
| YOLO11n | UNO Q `~/laya/models/yolo11n.onnx` |
| Python env on the board | `~/laya-env` (laya 0.4.8, onnxruntime 1.32, opencv 5.1) |
| UCF-Crime videos (~60 GB) | Local only, `state_genetation/videos/<Class>/` (gitignored). The generated state CSVs are in git |

Model files and videos are gitignored because of their size.

## Run the live benchmark

From `live_bench/` on a Mac on the same WiFi as the board (SSH key set up):

```sh
scp live_bench.py report.py *.json arduino@<board-ip>:laya/live_bench/
BOARD="ssh arduino@<board-ip>" ./run.sh --scenes scenes.json --repeat 2
```

The Mac speaks each scene instruction. Full steps are in [`live_bench/RUNBOOK.md`](live_bench/RUNBOOK.md).
