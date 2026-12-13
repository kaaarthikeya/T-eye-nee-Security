# Board benchmark for model A (FP32) and model B (pruned and compressed)

See the [results](../REPORT.md) and [file formats](FORMATS.md). To reproduce the published tables
without hardware, use the [README command](../README.md#reproduce-the-tables).

Run these commands in Terminal.app from the repository root on a Mac with local network access.
Replace `board.local` with the board's hostname or address. Set up SSH key access first.
Use the same shell throughout to keep the variables defined below.

The board stores runs in `~/laya/live_bench/results/`. Both local runs and board copies go to
`benchmark/runs/`. Keep `benchmark/results/` for the recorded evidence. Only use the saved PC
references below with the corresponding model bundles. For different models, score them in step 5 first.

```sh
export HOST=arduino@board.local
export BOARD="ssh $HOST"
A=/home/arduino/laya/models/A
runs=benchmark/runs
pc=benchmark/results/pc
bundles=tracker_training/compression/runs
mkdir -p "$runs"
```

## 0. Board setup (once, ~20–35 min, unattended)

The board needs a Python environment with Laya and ONNX Runtime in `~/laya-env/`.
The [model handoff](../archive/training/model_handoff.md) covers the local model files.
Check for `$bundles/tracker-dec02/fp32_onnx/` and `$bundles/yolo/yolo11n.onnx` first.
Setup writes the survey to `benchmark/runs/board_survey.txt`, installs the tracker,
copies the scripts and model, times the camera and replays the 30 frozen states.
After a successful replay, setup downloads and reports only the run named in its
`results:` line. For A and B it also compares the matching saved PC answers.

```sh
set -o pipefail
benchmark/setup_board.sh 2>&1 | tee "$runs/setup_board.log"
```

Check for **0/90 mismatches** between board and PC.

If the replay of A is killed or swaps hard (FP32 ~1.6 GB on a 3.6 GB board), that is a result:
note peak RSS from `replay.jsonl` and move on; the live session then runs with B.

## 1. Framing (you, ~10 min)

```sh
benchmark/run.sh frame            # browser opens on the live view; Ctrl-C when done
```

- Camera high, tilted down at the open floor. Whole acting area in view, both actors fully in frame
  when standing at its edges. Warnings in the corner mean a person's box touches the frame edge.
- Bag prop (backpack or handbag) visible on the floor: it should get its own box.
- Same lighting for every run. **Don't move the camera after this.**

## 2. Live session with A (you + second actor, ~40 min)

Copy and verify the tracker script first (Terminal.app, repo root):

```sh
scp benchmark/run_benchmark.py "$HOST:laya/live_bench/" && ssh "$HOST" grep -c wait_for_cue laya/live_bench/run_benchmark.py   # expect 2
```

The board copy must have `track_boxes` or the demo videos' boxes freeze on the last tracked frame; `run.sh` doesn't sync files.

```sh
benchmark/run.sh live --model $A --name A --scenes scenes.json --repeat 2 --wait
```

`--wait`: after each scene's announcement the board waits for Return in this Terminal window (it says
"Get in place, then give the cue"); without it, capturing starts 25 s after the announcement. To cue by
voice: System Settings > Accessibility > Voice Control on; Commands > + : When I say "roll camera", while
using Terminal, Perform "Press Keyboard Shortcut" Return. Say "command mode" first so stray speech isn't
typed into the terminal, and keep Terminal in front. Returns pressed during a scene are ignored.

You'll hear each scene's instructions, then "Capturing now", then a click per capture (each
capture records 3 s, then the board tracks and decides: ~20 s apart). Hold the scene until the
next announcement.

| # | Scene | Do | Truth (emergency / expected / employee) |
|---|---|---|---|
| 1 | Empty room | both out of view | no / yes / no |
| 2 | Walking | one person walks back and forth, normal pace | no / yes / no |
| 3 | Standing still | one person stands still, facing camera | no / yes / no |
| 4 | Running | one person runs back and forth | no / yes / no |
| 5 | Grab the bag | bag on floor; walk in, pick it up, walk out; reset and repeat | no / no / yes |
| 6 | Scuffle | both close together, fast arm motion, safely | yes / no / yes |

Ctrl-C leaves completed captures in `ticks.jsonl`. Replace the example ID with the directory
name printed after `results:` to copy the run back.

```sh
live_id=20261206T193845Z_live_A_t4
scp -r "$HOST:laya/live_bench/results/$live_id" "$runs/"
LIVE="$runs/$live_id"
```

## 3. Replay per model on the board (you start it in Terminal, ~20–30 min each, unattended)

Use the same 78 states (30 frozen and 48 from the live session) for each model.
Install B first with `benchmark/setup_board.sh "$bundles/B_bundle" B`. The replay uses SSH
without speech or browser preview. Replace the example replay IDs with the directory
names from this loop. Setup also produces shorter replays.

```sh
scp benchmark/run_benchmark.py "$HOST:laya/live_bench/"   # after changes to the script
for M in A B; do
  ssh "$HOST" "cd ~/laya/live_bench && ~/laya-env/bin/python -u run_benchmark.py replay --out results \
    --model /home/arduino/laya/models/$M --name $M --states board_sample.jsonl results/$live_id/ticks.jsonl" \
    2>&1 | grep -v '^VIEW'
done
```

```sh
replay_a=20261206T222854Z_replay_A_t4
replay_b=20261206T225119Z_replay_B_t4
scp -r "$HOST:laya/live_bench/results/$replay_a" "$HOST:laya/live_bench/results/$replay_b" "$runs/"
RA="$runs/$replay_a"
RB="$runs/$replay_b"
```

## 4. Fidelity (Mac, ~5 min)

This writes `fidelity.json` into the local run and requires the raw clips. Saved results
are protected. To rescore a saved run, copy it into a fresh directory under
`benchmark/runs/`, supply its raw clips and set `LIVE` to the copy.

```sh
.venv/bin/python benchmark/fidelity.py "$LIVE"
```

## 4b. Demo videos and charts (Mac, ~10 min)

```sh
.venv/bin/python benchmark/render_demo.py "$LIVE" --replay "$RB"
.venv/bin/python benchmark/charts.py "$LIVE" "$RA" "$RB"
```

The renderer writes `captures/` (one MP4 and GIF per capture) and `full.mp4` under
`benchmark/demo/<live run>/`. For a second render, pass a fresh directory with `--out`.
Charts go to `benchmark/runs/charts/` by default. See the [demo guide](../docs/youtube_demo_guide.md)
for the highlights and `benchmark/edit_demo.json`.

## 5. Accuracy on the 8,590 test states (Mac, A 2.2 h, B 0.8 h)

For each [ONNX bundle](../tracker_training/compression/README.md), set `bundle` and `name`.
These commands show A. For B, use `bundle="$bundles/B_bundle"` and `name=B`.

```sh
H=tracker_training/tracker_handoff/tracker-dec02_handoff/tracker-dec02
bundle="$bundles/tracker-dec02/fp32_onnx"
name=A
.venv/bin/python tracker_training/compression/score_onnx.py --bundle "$bundle" --onnx "$bundle/laya.onnx" \
  --dataset "$H/data/test.jsonl" --fp32-predictions "$H/handoff/predictions_candidate.jsonl" \
  --out "$runs/${name}_test_metrics.json"
.venv/bin/python tracker_training/compression/score_onnx.py --bundle "$bundle" --onnx "$bundle/laya.onnx" \
  --dataset "$H/handoff/board_sample.jsonl" --out "$runs/${name}_board_sample.json"
```

The saved December 6 metrics live in `benchmark/results/pc/`. A had zero flips against
PyTorch across 25,770 decisions. The 30-state sample supplies the PC answers for the board check.

## 6. Tables for the report

Pass A before B for the replay directories, PC answers and metrics. These commands use
the reference bundles. For newly scored models, substitute the corresponding
`$runs/{A,B}_board_sample.jsonl` and `$runs/{A,B}_test_metrics.json` files from step 5.

```sh
python3 benchmark/report.py "$LIVE" "$RA" "$RB" \
  --pc-ref "$pc/tracker-dec02/check2a_board_sample.jsonl" "$pc/B_check2_board_sample.jsonl" \
  --test-metrics "$pc/tracker-dec02/fp32_onnx_test_metrics.json" "$pc/B_test_metrics.json" \
  > "$LIVE/perf.md"
```

## If something goes wrong

- **"camera 2 failed to open"**: `ssh $HOST v4l2-ctl --list-devices`, pass `--camera N`.
- **No route to host**: board off WiFi or new IP. `dns-sd -G v4 board.local` shows its address.
- **Board hot** (>80 °C in the log): let it cool between runs.
- **A scene went wrong**: note the tick numbers; don't restart. `frames/` and `clips/` show what happened.
