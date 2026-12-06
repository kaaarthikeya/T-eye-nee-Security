# Board benchmark implementation plan

> **For agentic workers:** executed inline tonight (superpowers:executing-plans). Steps use `- [ ]`.

**Goal:** the harness in `docs/superpowers/specs/2026-12-05-board-benchmark-design.md`: export A,
check it, build the board script / Mac viewer / report, run what can run unattended overnight.

**Architecture:** one board script (`live_bench/live_bench.py`, modes `frame` / `live` /
`replay`) prints `SAY:` / `CAPTURE` / `VIEW {json}` lines over SSH; `run.sh` on the Mac speaks and
pipes `VIEW` lines to `view.py` (stdlib HTTP + server-sent events). Tracker states come from
Ultralytics `track()` + the frozen `build_state()`; one helper (`live_bench/clipstate.py`) is the
only place that turns frames into a state, used by the board, the Mac checks and the fidelity pass.

**Tech stack:** Python 3.12 (Mac `.venv`), torch 2.15, laya 0.4.8, onnxruntime, ultralytics,
OpenCV; board: `~/laya-env` (laya 0.4.8, onnxruntime 1.32, opencv).

## Global constraints

- Input format: tracker string from `build_state()` in `state_genetation/video_to_states.py`, **no
  policy prefix**, questions from the model bundle's `questions.json`, unchanged.
- Tracker settings = training: YOLO11n, `conf=0.3`, `imgsz=640`, `tracker="bytetrack.yaml"`,
  15 fps (every 2nd frame of 30 fps), 3 s window, fresh tracker per window.
- Never modify `state_genetation/video_to_states.py` or the checkpoint.
- Model A checkpoint: `state_genetation/tracker_handoff/tracker-dec02_checkpoint/tracker-dec02/final/checkpoint`
  (SHA-256 `44f48325fa1564450735123a3e7d1f8ac848c57458f12f98d3896053cc8aa58d`).
- Frozen data: `state_genetation/tracker_handoff/tracker-dec02_handoff/tracker-dec02/` (`data/`, `handoff/`).
- Generated models/exports go under `state_genetation/compression/runs/` (git-ignored).
- ONNX graph I/O (what `laya.onnx_agent.ONNXAgent` feeds/reads): inputs `input_ids` (int64),
  `attention_mask` (int64), `marker_pos` (int64), `marker_mask` (bool), `qtype` (int64);
  outputs `logits`, `act_logits` = `DecisionModel.forward(...)`.

---

### Task 1: Export A and check it (spec check 2), start overnight accuracy run

**Files:** create `live_bench/export_onnx.py`, `live_bench/score_onnx.py` (teammate's scorer, copied
unchanged from the shared Drive).

- [ ] Install `onnx onnxruntime onnxscript ultralytics` into `.venv`.
- [ ] `export_onnx.py <checkpoint_dir> <out_dir>`: `laya.train.load_checkpoint` → `eval()` → build one
      real input batch with `laya.onnx_agent`'s own encode/collate path on a board-sample state →
      `torch.onnx.export` with dynamic batch / sequence / marker axes, names as in Global
      constraints → copy `rl_agent_config.json`, `questions.json`, `tokenizer/` → write `sha256.txt`.
- [ ] Smoke: `ONNXAgent(out_dir, onnx_path=out_dir/laya.onnx).predict(state, questions)` returns
      finite probabilities for a short and the longest board-sample state.
- [ ] Check 2a: score `handoff/board_sample.jsonl` (30 states) with `score_onnx.py`, compare against
      `handoff/board_reference_scores.jsonl`: expect 0 flips, record max |ΔP(yes)|.
- [ ] Check 2b: `score_onnx.py --max-states 1000 --seed 0` on `data/test.jsonl` vs
      `handoff/predictions_candidate.jsonl`: expect 0 flips. Measures Mac s/state → overnight ETA.
- [ ] Start Phase 5 for A in the background: full `data/test.jsonl`, output
      `state_genetation/compression/runs/tracker-dec02/fp32_onnx_test_metrics.json`.
- [ ] Commit the two scripts.

### Task 2: Frames → state helper (spec check 1)

**Files:** create `live_bench/clipstate.py`, `live_bench/check_clipstate.py`.

**Interface:** `clip_state(yolo, frames, fps, window_s=3.0) -> (state: str, per_frame_dets: list)`;
`yolo` is an `ultralytics.YOLO`; the tracker is reset at the start of every call; detections use
`dets_from_result` and the state uses `build_state` imported from `video_to_states.py`.
`subsample(frames, k) -> list` picks `k` evenly spaced frames (board speed path).

- [ ] Check 1 (`check_clipstate.py`): on `prototypes/method_a/clip.mp4`, run the training path
      (`video_to_states.collect_range` on `[0, 3)` with `vid_stride=2`, then `build_state` on all
      frames) and `clip_state` on the same 15 fps frames; assert identical strings. Repeat for two
      more 3 s ranges.
- [ ] Commit.

### Task 3: Board script

**Files:** rewrite `live_bench/live_bench.py`; replace `live_bench/scenes.json`; delete
`live_bench/latency.json`.

- [ ] Modes `frame`, `live`, `replay` as in the spec. Keep `SAY:` / `CAPTURE`, thread pinning,
      `mem_mb`, `temp_c`, `sha12`; `mem_mb` / `temp_c` return `None` off Linux so the Mac smoke test runs.
- [ ] `VIEW {json}` line per frame/capture, printed after the timed section: `mode, tick, scene,
      scene_tick, scene_ticks, title, state, boxes[[x1,y1,x2,y2,id,cls,lying?]], answers{q:p},
      expected, ms{capture,track,model}, rss_mb, temp_c, watts, score{correct,total}, jpeg (base64)`.
- [ ] `power_w()`: sum of any `power*_input` (µW) in `/sys/class/hwmon/*`, else `None`; when
      `None`, `replay` speaks "read the meter now" at idle / loaded / inferring.
- [ ] `scenes.json`: the six scenes from the spec with `expected` and `detect`.
- [ ] Smoke test (spec check 4): `live --camera prototypes/method_a/clip.mp4 --ticks 3 --model
      <A export>` on the Mac, then `replay --states handoff/board_sample.jsonl` on 3 states.
- [ ] Commit.

### Task 4: Mac viewer

**Files:** create `live_bench/view.py`, `live_bench/view.html`; modify `live_bench/run.sh`.

- [ ] `view.py`: reads lines on stdin, keeps the last `VIEW` json, serves `view.html` and
      `/events` (SSE) on `localhost:8000`; echoes other lines to stdout.
- [ ] `view.html`: framing layout and run layout B v2 from the approved mockups.
- [ ] `run.sh`: keep speech/click, tee everything into `view.py`.
- [ ] Check 5: `python view.py --replay results/<smoke run>/ticks.jsonl` shows the run layout.
- [ ] Commit.

### Task 5: Report + fidelity

**Files:** rewrite `live_bench/report.py`; create `live_bench/fidelity.py`.

- [ ] `fidelity.py <run_dir>`: for each `clips/NNNN.mp4`, `clip_state` at 15 fps on the Mac, compare
      with the board state in `ticks.jsonl`: identical %, per field (people, track speed words,
      close-to, objects, motion).
- [ ] `report.py <run_dirs...>`: the metric tables from the spec (CV, state, accuracy, speed,
      resources, power, end to end), reading `ticks.jsonl`, `replay.jsonl`, `fidelity.json`,
      `power.json`, `*_test_metrics.json`.
- [ ] Run on the smoke-test outputs; commit.

### Task 6: Runbook + board Phase 0

**Files:** rewrite `live_bench/RUNBOOK.md`.

- [ ] Runbook: tomorrow's exact commands per phase, scene script, what you'll hear.
- [ ] When the board answers SSH: read sensors, check RAM/disk/Python, install `ultralytics`
      into `~/laya-env` (CPU torch), copy A bundle + code + `yolo11n.pt`-derived ONNX, measure
      YOLO+track fps on 20 frames, `replay` A on the 30 board states (check 3).
- [ ] Commit.
