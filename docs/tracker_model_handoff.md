# Tracker-state Laya model: board deployment and team handoff

**Status 2026-12-06: done.** Part A (FP32 ONNX on the board) and part B (teammates' pruned + INT8 model) were
both run on the board; results in [`REPORT.md`](../REPORT.md). Kept as the record of how it was handed over.

Written 2026-12-02. Covers the model trained by `tracker_training/train_tracker.py` (plan in
[`training_plan.md`](../tracker_training/data/training_plan.md)).

## Where to get it

The handoff is already unpacked under `tracker_training/tracker_handoff/tracker-dec02_handoff/`.
The pruning scripts expect the separate weights under `tracker_training/tracker_handoff/tracker-dec02_checkpoint/`.
Each directory contains a `tracker-dec02/` tree. The following notes describe the original delivery.

| Zip | Where | Size | Contents |
|---|---|---:|---|
| `tracker-dec02_handoff.zip` | in git: [`tracker_training/tracker_handoff/`](../tracker_training/tracker_handoff/) | 10 MB | `handoff/` (report, test predictions of all models, board sample + 90 FP32 reference answers, manifest with hashes), `data/` (frozen train/val/test splits, board sample, questions), `base_pin.json`, `manifest.json`, `final/final.json`, `final/checkpoint_fit_spec.json`, and `final/checkpoint/` **without** the weights (config, tokenizer, questions, train report) |
| `tracker-dec02_checkpoint.zip` | **not in git** (too big): `no public download supplied` | 1.69 GB | `final/checkpoint/` with `model.safetensors` |

The original manifest lists the full training run, including pilot and sweep outputs omitted from the handoff. Some text hashes use Windows line endings. Compare those with CRLF restored in memory and leave the checked-in files unchanged.

Check the weights from `tracker_training/tracker_handoff/tracker-dec02_checkpoint/` after unzipping:

```sh
sha256sum tracker-dec02/final/checkpoint/model.safetensors
# 44f48325fa1564450735123a3e7d1f8ac848c57458f12f98d3896053cc8aa58d
```

Not shipped, because it can be rebuilt or is not needed: `base/` (re-downloaded from Hugging Face at
the pinned commit), `pilot/` and `sweep/` (intermediate checkpoints, 3.3 GB), `final/fit_train.jsonl`.

To retrain from scratch instead, start from the included labeled data: `train_tracker.py prepare` unzips
`data/labeled/all_data.zip`, downloads the base model at the commit in
`tracker_pin.json`, and checks that it rebuilds the same split and base byte for byte. See
[`tracker_training/README.md`](../tracker_training/README.md).

## The model in one table

| | |
|---|---|
| Delivered checkpoint | `final/checkpoint/` (named in `handoff/locked_candidate.json`) |
| What it is | Laya (ModernBERT-large encoder + 2-layer head, ~421M weights), full fine-tune, **FP32** |
| Training | final fit on train + val (77,315 distinct states), encoder lr 2.5e-5, 2 epochs, `soft-ce` |
| Weights | `model.safetensors`, 1.69 GB, SHA-256 `44f48325fa1564450735123a3e7d1f8ac848c57458f12f98d3896053cc8aa58d`, all 206 float tensors F32 |
| Base | `convaiinnovations/laya` at commit `f2a2644799bd06e89079b984c1a91fc23f0cb96e` |
| Test result | mean macro-F1 **0.9996** on 8,590 held-out states (base 0.2833, lookup rule 0.9455), 0/424 emergencies missed, 1/8,166 false alarm. Full tables: `handoff/REPORT.md` |
| Measured speed (AMD RX 9070, FP32, PyTorch) | ~42 three-question states/s |

Know these before using it:

1. **Input format.** The model was trained on tracker strings from `build_state()` in
   `tracker_training/video_to_states.py`, e.g.
   `Window: 3s | People: 1 | track1: moving, top-left | Objects: none | Motion: low`, with **no site-policy
   prefix**. The live bench on the board currently writes a prose sentence (`describe()` in
   `benchmark/run_benchmark.py`) and adds a policy prefix. Fed prose, the scores mean nothing.
2. **What the score measures.** The labels come from a rule over the source data, not from people. 0.9996
   says the model learned that rule. The split is random over overlapping 3 s windows, so it says little
   about new recordings.
3. **Probabilities are not calibrated.** The calibration temperatures stayed at 1.0 and almost every
   `P(yes)` is close to 0 or 1. Accuracy alone will hide small changes after compression; compare
   probabilities and count flipped decisions (step B4).
4. **Questions.** Use `final/checkpoint/questions.json` exactly (same keys, text and order). They mention
   "the site policy", but no policy text goes into the input.

---

## A. Put the model on the Arduino UNO Q

Goal: a board-ready ONNX of this model, with proof that the board gives the same 90 answers as a
PC for the 30 frozen states in `handoff/board_sample.jsonl`.

**Why not copy the FP32 checkpoint?** The board has 3.6 GB RAM, no GPU and no PyTorch install. The
FP32 weights alone are 1.7 GB. The UCA model ran there as ONNX with an INT8 encoder in ~700 MB RAM at
7.8 s per decision ([`REPORT.md`](../REPORT.md) §8). So the board gets an ONNX export, and the first board
version uses the same INT8 recipe as the UCA model. That INT8 file is the **deployment baseline**.
The quantization / pruning work (part B) then tries to beat it.

### A1. Check the weights (PC)

```powershell
$run = 'tracker-dec02'   # wherever the two zips were unpacked
(Get-FileHash "$run/final/checkpoint/model.safetensors").Hash   # must be 44F48325...A58D
```

### A2. Export FP32 ONNX (PC)

- Get the `laya-export-tools` clone that built the UCA export (`experiments/caption_training/README.md` lists it as
  an input not in the repo; whoever built `laya.int8.onnx` has it). Put it at
  `experiments/caption_training/laya-export-tools/` (already gitignored).
- Run its `scripts/export_onnx.py` on `$run/final/checkpoint`, output to a new folder, e.g.
  `experiments/caption_training/int8_export_tracker/laya.onnx` (gitignored: `*.onnx`).
- Check the export with the tool's own `verify_batch_dynamic` against the PyTorch checkpoint (the
  same call `quantize_encoder.py` makes at the end).

### A3. Make the INT8 baseline (PC)

`experiments/caption_training/quantize_encoder.py` has the UCA paths hard-coded (`source`, `output`, `checkpoint` at
the top). Point them at the tracker export and `$run/final/checkpoint` (better: make them
command-line arguments), then run it. It quantizes the 112 encoder MatMuls (28 ModernBERT-large layers × 4)
to dynamic INT8 and verifies against PyTorch. The tracker model has the same architecture, so the
112 check still holds.

### A4. Score the exports on a PC before touching the board

For both `laya.onnx` (FP32) and the INT8 file, run `laya.onnx_agent.ONNXAgent(bundle, onnx_path=...)`
on the CPU over:

- the 30 states in `handoff/board_sample.jsonl` (90 decisions). Save these answers: they are the
  reference **for that exact file** on the board.
- the frozen test set `data/test.jsonl` (8,590 states), or a fixed seed-0 subset if CPU time is too
  long. Compare with `handoff/predictions_candidate.jsonl` (FP32 PyTorch answers): flipped decisions,
  macro-F1, emergency misses.

The bundle folder needs `rl_agent_config.json` and `tokenizer/` from `final/checkpoint/`, plus
`questions.json`.

### A5. Copy to the board

```sh
ssh arduino@<board-ip> 'mkdir -p ~/laya/tracker_int8'
scp final/checkpoint/rl_agent_config.json final/checkpoint/questions.json \
    <int8 file> arduino@<board-ip>:laya/tracker_int8/
scp -r final/checkpoint/tokenizer arduino@<board-ip>:laya/tracker_int8/
scp handoff/board_sample.jsonl <PC answers from A4> arduino@<board-ip>:laya/tracker_int8/
ssh arduino@<board-ip> 'sha256sum ~/laya/tracker_int8/*.onnx'   # compare with the PC hash
```

Use the existing env `~/laya-env` (laya 0.4.8, onnxruntime 1.32). Check free disk and RAM first
(`df -h ~`, `free -m`).

### A6. Replay the 30 states on the board

A short script (to write; keep it in the repo, e.g. `benchmark/replay_board_sample.py`):

- load `ONNXAgent(~/laya/tracker_int8, onnx_path=...)` with 4 intra-op threads, the same way
  `run_benchmark.py` sets threads;
- one warm-up call, then predict each of the 30 states with `questions.json`, **no policy prefix**;
- record model SHA-256, load time, peak RAM (`VmHWM`), median seconds per three-question state;
- compare all 90 decisions and probabilities with the PC answers for the same file (A4). Report the
  mismatch count. Expected: 0, apart from probabilities very close to 0.5.

### A7. Live camera (separate step, larger)

The model can only be used live once the board produces the same tracker strings. That means
running ByteTrack and `build_state()` with the frozen settings from `tracker_training/README.md`
(YOLO11n, imgsz 640, conf 0.3, 15 fps, 3 s windows) on the board instead of `describe()`. The current
pipeline takes one frame every few seconds, so this also means a different capture loop. Check that
YOLO + tracking at 15 fps fits on the board's CPU before planning around it. Until then, A6 is the board
result.

---

## B. Quantization / pruning

### B1. Setup

```sh
pip install "laya==0.4.8" onnx onnxruntime scikit-learn
# unzip both zips (see "Where to get it") into the same folder, then:
sha256sum tracker-dec02/final/checkpoint/model.safetensors   # 44f48325...a58d
```

```python
from laya import Agent
import json
agent = Agent("tracker-dec02/final/checkpoint", device="cpu", compile=False)
questions = json.load(open("tracker-dec02/final/checkpoint/questions.json"))
print(agent.predict("Window: 3s | People: 0 | Objects: none | Motion: none", questions))
```

Then run the 30 `handoff/board_sample.jsonl` states and compare with
`handoff/board_reference_scores.jsonl`. If the FP32 answers differ, stop and fix the setup before
compressing anything.

### B2. Rules every variant follows (so results are comparable)

- Start from this exact checkpoint (check the SHA-256). Record the variant's own file hash.
- Same input format: tracker string, no policy prefix, `questions.json` unchanged.
- Score on `data/test.jsonl`, or on one shared seed-0 subset if CPU time is too long. Score the FP32
  reference on the same IDs.
- Do not fit or calibrate anything on `test.jsonl`. Fine-tuning after pruning (or QAT) uses
  `train.jsonl` and `val.jsonl` only.
- Each variant also gets the 30-state board replay (A6) with its own PC answers as reference.

### B3. Optional: host on Hugging Face

A private Hugging Face model repo is an alternative to the checkpoint zip: it keeps file hashes and
lets each person download only `checkpoint/`.

```sh
hf repo create <team>/laya-tracker-fp32 --private
hf upload <team>/laya-tracker-fp32 tracker-dec02/final/checkpoint checkpoint
hf upload <team>/laya-tracker-fp32 tracker-dec02/handoff handoff
hf upload <team>/laya-tracker-fp32 tracker-dec02/data data
```

### B4. What each variant reports

| Measure | From |
|---|---|
| file size, file SHA-256 | the export |
| flipped decisions vs FP32 (of 25,770), mean absolute change in `P(yes)` | test set vs `handoff/predictions_candidate.jsonl` |
| mean macro-F1, emergency misses /424, false alarms /8,166 | test set |
| load time, peak RAM, median s per three-question state (4 threads, after warm-up) | UNO Q, A6 |
| board vs PC mismatches (of 90) for the same file | A6 |

The INT8 baseline from A3 is the row to beat. The old UCA numbers (7.8 s, 701 MB) are only a rough
guide, because that model and its inputs differ.

### B5. Who does what (fill in)

| Person | Method | Notes |
|---|---|---|
| | INT8 dynamic (baseline, A3) | encoder MatMuls only, then try the head too |
| | static / per-channel INT8, INT4 weight-only (`MatMulNBits`) | per-channel needs a calibration set from `train.jsonl` |
| | pruning (structured: heads / FFN width / layers) + short re-fit | re-fit on train + val with the same settings as `final/checkpoint_fit_spec.json` |
| | early exit / shorter `max_len` | tracker strings are ≤ 506 characters, so most of the 512-token budget is unused |
