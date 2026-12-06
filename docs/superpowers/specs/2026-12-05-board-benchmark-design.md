# Board benchmark: tracker-state Laya, FP32 vs teammate's compressed model

Date: 2026-12-05. Status: design approved in conversation, waiting on spec review.

## Goal

Measure, for the report, how the trained tracker-state Laya model (**A**) and the teammate's
pruned/quantized model (**B**) perform on the Arduino UNO Q: inference speed, resource use,
power/energy, accuracy after compression, and the CV stages that feed them (detection, state
extraction). Hands-on time for A: about 2 h. When B arrives: about 30 min on the board, plus a PC
accuracy run.

## Models

| | What | Board file | PC accuracy |
|---|---|---|---|
| A | `tracker-dec02/final/checkpoint` (PyTorch safetensors, FP32, SHA-256 `44f48325…a58d`, Drive `tracker-dec02_checkpoint.zip`) | our own FP32 ONNX export of it | PyTorch numbers in `handoff/REPORT.md`; the export must match them (see Checks) |
| B | teammate's model, pruned first, then compressed | our export of their pruned checkpoint, plus whatever quantization they specify; or their ONNX if it passes the same checks | `score_onnx.py` on all of `data/test.jsonl` |

Dropped: the default Laya and UCA models, the teammate's earlier INT8 encoder
(`laya.int8.encoder.onnx`: quantized without pruning) and the teammate's `laya.fp32.onnx` (made
with `laya-export-tools`, whose source isn't recorded; not trusted).

**Export (`live_bench/export_onnx.py`, Mac):** load a Laya checkpoint folder, export with
`torch.onnx` to the inputs/outputs `laya.onnx_agent.ONNXAgent` expects, copy the bundle files
(`rl_agent_config.json`, `tokenizer/`, `questions.json`) next to it, write the file's SHA-256. The
same script exports A and B's pruned checkpoint, so both go through the same path. Trust comes from
the check against the PyTorch checkpoint, not from who ran the export.

## Metrics

| Stage | Metric | How | Where |
|---|---|---|---|
| Detection | person count accuracy | detected count vs scene `detect.people` | board, live |
| Detection | YOLO+track latency, fps | ms per frame | board |
| State | field accuracy | people, track1 speed word, "close to" present, bag object present vs scene `detect` | board, live |
| State | board vs PC fidelity | same 3 s clip: board state (5 frames) vs PC state (15 fps, `video_to_states.py`): % identical, per-field agreement | clips from board, PC |
| State | time to build a state | 3 s capture + tracking | board |
| Decision | accuracy | mean macro-F1, emergency misses /424, false alarms /8,166, flipped decisions vs FP32 /25,770, mean abs ΔP(yes) | PC CPU, `data/test.jsonl` |
| Decision | board = PC | 30 frozen states × 3 questions, mismatches /90 vs PC answers for the same file | board |
| Decision | live accuracy | correct answers per scene vs scene `expected` | board, live states replayed |
| Decision | speed | median / p90 s per three-question state, 4 threads, after warm-up; load + warm-up s | board |
| Resources | file MB, peak RSS MB, CPU %, max °C | `/proc`, sysfs | board |
| Power | idle W, inference W, J per decision = (W_infer − W_idle) × s per decision | sysfs sensor if present, else USB-C meter | board |
| End to end | camera → decision s | capture + track + model | board |

Probabilities are near 0 or 1 (temperatures stayed 1.0), so flips and ΔP(yes) are the measures that
show compression damage, not accuracy alone.

## Approach: record once, replay per model

A live session is acted out **once** with model A loaded. Every capture saves the 3 s clip and the
exact state string. Each model is then benchmarked by **replaying** those states on the board, so
A and B see identical input, only one model is in RAM at a time (FP32 alone is ~1.7 GB on a 3.6 GB
board), and B never needs the scenes re-acted.

| Phase | What | Runs | Time |
|---|---|---|---|
| 0 | Board setup: power sensor check, Ultralytics/torch install, copy files, YOLO+track speed, FP32 fits? | once | ~30 min |
| 1 | Framing with the live Mac preview | once | ~10 min |
| 2 | Live session, model A: 6 scenes × 4 captures × 2 rounds = 48 | once | ~40 min |
| 3 | Board replay: 30 frozen + 48 live states, with power phases | per model | ~20–30 min |
| 4 | PC fidelity on saved clips | once | ~5 min |
| 5 | PC accuracy on 8,590 test states (≈3 h on teammate's PC CPU) | B only | unattended |

## Live scenes (2 actors)

Truth follows `state_genetation/label.py`: normal → no/yes/no; fighting/assault/robbery →
emergency yes; stealing/shoplifting → no/no/yes. The tracker string has no lying field, so lying
scenes are gone.

| Scene | Do | expected (emergency / expected / employee) | detect |
|---|---|---|---|
| empty | nobody in view | no / yes / no | people 0 |
| walking | one person walks across | no / yes / no | people 1, moving |
| standing | one person stands still | no / yes / no | people 1, stationary |
| running | one person runs through | no / yes / no | people 1, moving fast |
| grab_bag | one person picks up a backpack/handbag (prop needed) and walks off | no / no / yes | people 1, bag object |
| scuffle | two people close together, fast arm motion | yes / no / yes | people 2, "close to" |

## Components

**Board: `live_bench/live_bench.py`** (rewritten in place)

- `frame`: grab → YOLO + ByteTrack → `VIEW` line to the Mac. No Laya.
- `live --model A --scenes scenes.json --repeat 2`: per capture record 3 s at 15 fps → save
  `clips/NNNN.mp4` → track 5 evenly spaced frames → `build_state(frames, fps=5/3, window_s=3)` →
  predict → `ticks.jsonl` row + `VIEW` line.
- `replay --model X --states F.jsonl`: 60 s idle power baseline → load → warm-up → predict each
  state → `replay.jsonl` + `summary.json`.
- Detection and tracking: `ultralytics.YOLO("yolo11n.onnx").track(conf=0.3, imgsz=640,
  tracker="bytetrack.yaml", persist=True)`, the training settings. `build_state()` is imported
  from `state_genetation/video_to_states.py` (frozen serializer), never copied.
- Kept: `SAY:` / `CAPTURE` protocol, thread pinning, `mem_mb`, `temp_c`, `sha12`, crash-safe
  `ticks.jsonl`. Removed: `describe()`, policy prefix, default/UCA models, `ActProbsSession`,
  on-board `annotate()` / `VideoWriter`.
- No policy prefix; `questions.json` from the model bundle, unchanged.

**Mac**

- `run.sh`: speaks `SAY:` lines, clicks on `CAPTURE`, and pipes `VIEW {json}` lines (state,
  boxes, answers, timings, base64 JPEG) to `view.py`.
- `view.py`: stdlib HTTP server, one HTML page, server-sent events. Two modes, as approved in the
  mockups: **framing** (boxes, outline of the acting area, edge warnings, fps/°C/W) and **run**
  (video left; right panel: scene + capture count, state string, one card per question with a
  P(yes) bar per model and a 0.5 tick, ✓/✗ vs truth, four stats: s per decision, running score,
  RAM, °C · W). All drawing happens on the Mac; the board sends data after the timed section.
- `report.py`: rewritten. Reads `ticks.jsonl`, `replay.jsonl`, the fidelity output, prints the
  metric tables. Rebuilds `annotated.mp4` on the Mac if needed.

**PC:** teammate's `score_onnx.py` copied into the repo unchanged.

## Failure handling

- FP32 OOM or heavy swap: `replay` records peak RSS and the failure as the result; the demo uses B.
- Ctrl-C: everything captured so far is saved; `report.py` rebuilds from it.
- Temperature is logged per capture; let the board cool between replays if above ~80 °C.
- No power sensor: the script speaks "read the meter now" at idle / load / inference and the
  readings go into `power.json` by hand.

## Checks

1. Serializer: the new tracker path, run on a UCF clip already in the training CSVs, reproduces
   the training state strings exactly (on the Mac, no board).
2. Export: the ONNX file and the PyTorch checkpoint give the same decisions on the 30 board
   states and a seed-0 subset of 1,000 test states (0 flips; report max |ΔP(yes)|). For A the
   PyTorch reference is `handoff/board_reference_scores.jsonl` / `predictions_candidate.jsonl`.
3. Board = PC: 0 mismatches of 90 on the 30 frozen states for the same ONNX file.
4. Smoke test: `live --camera clip.mp4` runs the whole path with no camera or actors.
5. Viewer: a saved `ticks.jsonl` played through `view.py` shows the approved layout.

## Schedule: who does what, tonight vs tomorrow

**Claude** = runs without you (code, exports, checks, unattended runs). **You** = needs your hands,
your body in front of the camera, or a decision. Times are estimates; Mac CPU scoring speed is
measured on the first 50 states and the estimate updated.

### Tonight

| Who | Task | Needs | Time |
|---|---|---|---|
| ✅ done | Unzip A checkpoint, SHA-256 `44f48325…a58d` verified, weights git-ignored | | |
| Claude | Install `ultralytics`, `onnx`, `onnxruntime` into the repo `.venv` (Mac only) | | ~5 min |
| Claude | Write `export_onnx.py`; export A to FP32 ONNX + bundle folder ready to `scp` | A checkpoint | ~30 min |
| Claude | Check 2 on the Mac: A's ONNX vs PyTorch on 30 board states + 1,000 test states | export | ~20–40 min |
| Claude | Write `live_bench.py` (3 modes), `view.py`, `report.py`, new `scenes.json`, copy `score_onnx.py` | | ~2 h |
| Claude | Check 1 (serializer on a UCF clip), check 4 (smoke test on a clip), check 5 (viewer replay) | code | ~20 min |
| Claude | Write `live_bench/RUNBOOK.md` for tomorrow: exact commands, scene script, what you'll hear | code | ~15 min |
| Claude, **overnight** | Phase 5 for A on the Mac: A's ONNX on all 8,590 test states, so A and B get accuracy from the same runtime | export, check 2 passed | ~2–4 h unattended |
| Claude, **overnight**, only if the board is plugged in | Phase 0: read power sensors, install Ultralytics/torch in `~/laya-env`, copy A bundle + YOLO + code, measure YOLO+track fps, load A once to see if FP32 fits | board on network | ~1 h unattended |
| You | Optional: plug the board in (power + camera + WiFi) and tell Claude, so Phase 0 runs overnight | | 5 min |
| You | Ask the pruning teammate what B will be: pruned checkpoint? quantized by them or by us? ETA? | | 5 min |
| You | Line up the second actor and a backpack/handbag prop | | |

### Tomorrow

| Who | Task | Needs | Time |
|---|---|---|---|
| Claude | Morning summary: overnight results (A accuracy on ONNX, Phase 0 findings), anything that failed | | before you start |
| Claude | Phase 0, if it didn't run overnight | board on network | ~1 h, you can do Phase 1 prep meanwhile |
| You | Phase 1 framing: place camera, mark the acting area, check the live preview, then don't move the camera | board + Phase 0 | ~10 min |
| You (+ 2nd actor) | Phase 2 live session with A: follow the spoken scene script | framing done | ~40 min |
| You, only if no power sensor | Read the USB-C meter when the script says so (idle / load / inference) | meter | a few readings per replay |
| Claude | Phase 3 replay of A on the board (30 frozen + 48 live states) | Phase 2 | ~30 min unattended |
| Claude | Phase 4 fidelity: re-track the saved clips on the Mac at 15 fps, compare with board states | Phase 2 | ~5 min |
| You | Get B from the teammate (files onto this Mac or the Drive) | teammate | |
| Claude | Export B (if it's a checkpoint), check 2 for B, Phase 3 replay of B, Phase 5 for B on the Mac | B files | ~30 min board + ~2–4 h unattended |
| Claude | `report.py` tables for the report: CV, state, accuracy, speed, resources, power, end to end | all phases | ~15 min |
| You | Read the tables, decide what goes in the report | | |

If B arrives late, everything for A is finished and B's rows are filled in whenever its files land:
no scenes to re-act.

## Risks

| Risk | Fallback |
|---|---|
| Board unreachable | power on, find its new IP |
| torch/Ultralytics won't install or costs too much RAM on the board | numpy ByteTrack; the fidelity metric shows the cost |
| Our `torch.onnx` export doesn't match `ONNXAgent`'s expected graph, or fails check 2 | read `onnx_agent.py` for the exact I/O; fall back to asking the teammate for `laya-export-tools` and run check 2 on its output |
| FP32 doesn't fit in RAM | reported as a result |
| No power sensor | USB-C meter + spoken prompts |
| B's format unknown | pruned checkpoint → our exporter; their ONNX accepted only if it passes checks 2–3 |
