# On-device ML: non-autoregressive decisions on embedded hardware

ECE 690D project. A camera watches a space, a small vision model turns each frame into a short
text description, and [Laya](https://huggingface.co/convaiinnovations/laya) (a non-autoregressive
ModernBERT decision model) answers typed yes/no questions about it in one forward pass, all on an
**Arduino UNO Q** (4-core ARM64, 3.6 GB RAM, no GPU).

**Current status (2026-12-02):**

- **Live pipeline (2026-11-22):** the full camera → YOLO → Laya pipeline runs live on the UNO Q. The
  UCA fine-tuned model is 2.1× faster than the default (7.8 s vs 16.5 s per decision), but neither
  model is accurate enough yet. See [`live_bench/RESULTS.md`](live_bench/RESULTS.md).
- **Training data (2026-11-29 – 12-01):** to train Laya on the kind of text the camera produces, UCF-Crime
  videos have been turned into YOLO + tracker text states (one per 3 s window): **195,623 states**, 84,332 from the
  13 anomaly classes (944 videos) and 111,291 from 430 normal training videos. See
  [`state_genetation/README.md`](state_genetation/README.md).
- **Tracker-state model (2026-12-02):** Laya fine-tuned (FP32) on 77,315 distinct labeled states with
  `state_genetation/train_tracker.py`, following [`trainingPlanFinal.md`](state_genetation/model_training_data/trainingPlanFinal.md). Held-out test
  mean macro-F1 **0.9996** vs 0.2833 for base Laya and 0.9455 for a four-field lookup rule. This is agreement
  with rule-made labels on a random split of overlapping windows, not proof it works on new video.
- **Next:** put the model on the UNO Q and hand it to the team for quantization / pruning. Step-by-step
  plan: [`docs/tracker_model_handoff.md`](docs/tracker_model_handoff.md).

## Repo layout

```
ondevice_ml/
├── live_bench/          live A/B benchmark on the UNO Q (harness, scenes, results)
├── state_genetation/    UCF-Crime videos → text states, and Laya training on them
│   ├── model_training_data/   intervals/, states/, labeled/ data + trainingPlanFinal.md
│   └── runs/            training runs (gitignored)
├── pin_training/        UCA caption fine-tuning + INT8 export (the "UCA" model)
├── docs/                architecture, model handoff plan, label format
├── paper/               final report (LaTeX + PDF) and the presentation
└── prototypes/          method A, method B, MNIST warm-up
```

| Folder | What it is |
|---|---|
| [`live_bench/`](live_bench/) | **Live A/B benchmark on the UNO Q**: camera → YOLO11n → sentence → default and UCA Laya models on the same input. Harness, scene scripts, results, [`RUNBOOK.md`](live_bench/RUNBOOK.md), [`RESULTS.md`](live_bench/RESULTS.md) |
| [`state_genetation/`](state_genetation/) | **Training data and training**: UCF-Crime videos → YOLO11n + ByteTrack → one text state per 3 s window; `train_tracker.py` fine-tunes Laya on them following [`trainingPlanFinal.md`](state_genetation/model_training_data/trainingPlanFinal.md). Data is in `model_training_data/`. Details in its [`README.md`](state_genetation/README.md) |
| [`pin_training/`](pin_training/) | UCA (UCF-Crime captions) fine-tuning of Laya and INT8 quantization of its encoder: produces the "UCA" model |
| [`docs/tracker_model_handoff.md`](docs/tracker_model_handoff.md) | How to put the tracker model on the board and share it for quantization / pruning |
| [`docs/architecture.md`](docs/architecture.md) | Architecture diagrams (images in `docs/architecture/`) and how the deployed pipeline differs from the designs |
| [`docs/label_format.json`](docs/label_format.json) | Proposed training example format for Laya on the states: incident type, severity, needs_alert |
| [`paper/`](paper/) | Final report (LaTeX source and PDF) and the final presentation (`690D Final Presentation.pptx`) |
| [`prototypes/method_a/`](prototypes/method_a/) | Prototype of the text-state approach: YOLOv8 tracks → text state → Laya on a video clip (PyTorch, GPU) |
| [`prototypes/method_b/`](prototypes/method_b/) | Prototype of injecting visual embeddings (SigLIP) straight into Laya's token stream |
| [`prototypes/prjt/`](prototypes/prjt/) | Early warm-up: MNIST character recognition (Keras) |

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
[`docs/architecture.md`](docs/architecture.md).

## What lives where

| Thing | Location |
|---|---|
| This repo | GitHub `kaaarthikeya/ondevice_ml` |
| Board code: deployed pipeline, older bench scripts | UNO Q `~/laya/src/` (`pipeline.py`, `bench.py`, `test_laya.py`, `test_yolo.py`). **Not in git yet.** |
| Default Laya model | UNO Q `~/laya/models/laya.onnx` (HF `bgoldfarb93/laya-int8`) |
| UCA Laya model | UNO Q `~/laya/UCA_INT8_Test/laya.int8.onnx` (built by `pin_training/quantize_encoder.py`) |
| Tracker-state Laya model (FP32) | PC `state_genetation/runs/tracker-dec02/final/checkpoint/` (gitignored, 1.7 GB); report in `handoff/REPORT.md` next to it. Sharing: see [`docs/tracker_model_handoff.md`](docs/tracker_model_handoff.md) |
| YOLO11n | UNO Q `~/laya/models/yolo11n.onnx` |
| Python env on the board | `~/laya-env` (laya 0.4.8, onnxruntime 1.32, opencv 5.1) |
| UCF-Crime videos (~60 GB) | Local only, `state_genetation/videos/<Class>/` (gitignored). The generated state CSVs are in git |
| Labeled states used for training | `state_genetation/model_training_data/labeled/all_data.zip` (unzips to `all_data.jsonl`, gitignored) |

Model files and videos are gitignored because of their size.

## Run the live benchmark

From `live_bench/` on a Mac on the same WiFi as the board (SSH key set up):

```sh
scp live_bench.py report.py *.json arduino@<board-ip>:laya/live_bench/
BOARD="ssh arduino@<board-ip>" ./run.sh --scenes scenes.json --repeat 2
```

The Mac speaks each scene instruction. Full steps are in [`live_bench/RUNBOOK.md`](live_bench/RUNBOOK.md).
