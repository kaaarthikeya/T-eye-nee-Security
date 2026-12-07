# On-device ML: non-autoregressive decisions on embedded hardware

ECE 690D project (T-eye-nee Security). A camera watches a room; YOLO11n + ByteTrack turn each 3 s clip
into one line of text; [Laya](https://huggingface.co/convaiinnovations/laya) (a non-autoregressive
ModernBERT decision model) answers three yes/no questions about it in one forward pass. Everything runs
on an **Arduino UNO Q** (4-core ARM64, 3.6 GB RAM, no GPU).

**Results: [`REPORT.md`](REPORT.md)** (slide-ready tables, charts and demo GIFs) · paper:
[`paper/main_V1.pdf`](paper/main_V1.pdf) · demo video how-to: [`docs/youtube_demo_guide.md`](docs/youtube_demo_guide.md)

| | A: FP32 | B: 75% FFN-pruned, INT8 weights |
|---|--:|--:|
| s per decision on the board | 12.8 | **7.1** |
| peak RAM / file | 2,150 / 1,608 MB | **1,228 / 264 MB** |
| test macro-F1 (8,590 states), emergencies missed | 0.9996, 0/424 | **0.9998, 0/424** |
| live answers correct (48 captures) | 106/144 | 106/144 |

Compression cost no accuracy. On live footage both models answer "normal" to 47 of 48 captures, so the
text state is now the limit ([`REPORT.md` §5](REPORT.md#5-accuracy)).

![demo](docs/media/demo_7_scuffle_missed.gif)

## Pipeline

```mermaid
flowchart LR
  cam[C920 camera<br/>3 s clip] --> yolo[YOLO11n + ByteTrack<br/>5 frames]
  yolo --> state["build_state()<br/>one line of text"]
  state --> laya[Laya ONNX<br/>3 yes/no questions]
  laya --> out[emergency · expected activity · needs employee]
```

The serializer is the same frozen code that made the training data, so the model sees on the board
the kind of text it was trained on. Details and the earlier designs: [`docs/architecture.md`](docs/architecture.md).

## Repo layout

| Folder | What it is |
|---|---|
| [`REPORT.md`](REPORT.md) | Final results, one section per slide; charts and GIFs in [`docs/media/`](docs/media/) |
| [`live_bench/`](live_bench/) | Board benchmark: live capture + replay harness (`live_bench.py`), tables (`report.py`), charts (`charts.py`), demo videos (`render_demo.py`), results in `results/`. Steps: [`RUNBOOK.md`](live_bench/RUNBOOK.md); formats: [`FORMATS.md`](live_bench/FORMATS.md) |
| [`state_genetation/`](state_genetation/) | UCF-Crime videos → 195,623 text states; Laya training (`train_tracker.py`); pruning study (`prune/`); compression notes (`compression/`). Details in its [`README.md`](state_genetation/README.md) |
| [`pin_training/`](pin_training/) | The earlier caption-trained ("UCA", V1) Laya and its INT8 export |
| [`docs/`](docs/) | Architecture, tracker model handoff (done), YouTube demo guide, [PowerPoint update instructions](docs/powerpoint_update_instructions.md) for an agent |
| [`paper/`](paper/) | Final paper (`main_V1.tex`/`.pdf`), the pruning + quantization report (`pq report/`), presentations |
| [`prototypes/`](prototypes/) | Method A and B prototypes, MNIST warm-up |

## What lives where (not in git)

| Thing | Location |
|---|---|
| Model A, FP32 ONNX bundle | board `/home/arduino/laya/models/A`; Mac `state_genetation/compression/runs/tracker-dec02/fp32_onnx/` |
| Model B, pruned INT8 ONNX bundle | board `/home/arduino/laya/models/B`; Mac `state_genetation/compression/runs/B_bundle/` |
| Tracker checkpoint (PyTorch, 1.69 GB) | shared Drive `tracker-dec02_checkpoint.zip`; report and splits in git under `state_genetation/tracker_handoff/` |
| Board env | `~/laya-env` (laya 0.4.8, onnxruntime 1.32, opencv 5.1) |
| Live capture clips and demo videos | `live_bench/results/20261206T193845Z_live_A_t4/clips/`, `live_bench/demo/` (back these up) |
| UCF-Crime videos (~60 GB) | `state_genetation/videos/` |
| Labeled training states | `state_genetation/model_training_data/labeled/all_data.zip` (in git) |

Model files, videos and clips are gitignored because of their size.

## Rerun the benchmark

All board commands run from Terminal.app on a Mac on the board's WiFi; see
[`live_bench/RUNBOOK.md`](live_bench/RUNBOOK.md) (setup, framing, live session, replay per model, tables,
demo videos).
