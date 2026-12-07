# Runbook: board benchmark, model A (FP32) and B (pruned + compressed)

Results: [`REPORT.md`](../REPORT.md).
Formats: [`FORMATS.md`](FORMATS.md). All commands from the repo root on the Mac unless noted.

**Run every board command (setup_board.sh, run.sh, ssh/scp) from Terminal.app**, not from Claude Code:
macOS Local Network privacy blocks Claude Code from reaching the board. Pipe output to a log in the
repo (`... 2>&1 | tee live_bench/<step>.log`) so Claude can read it. Phase 0 is ~20–35 min, not an hour.

```sh
export HOST=arduino@192.168.29.17          # board; `ssh $HOST` must work without a password
export BOARD="ssh $HOST"                   # used by run.sh
A=/home/arduino/laya/models/A                         # paths ON THE BOARD
```

## 0. Board setup (once, ~20–35 min, unattended)

```sh
HOST=$HOST live_bench/setup_board.sh 2>&1 | tee live_bench/setup_board.log   # survey, install, copy, fps, check 3
python3 live_bench/report.py live_bench/results/*_replay_A_* \
  --pc-ref state_genetation/compression/runs/tracker-dec02/check2a_board_sample.jsonl
```

Pass: **Board = PC 0/90 mismatches**.

If the replay of A is killed or swaps hard (FP32 ~1.6 GB on a 3.6 GB board), that is a result:
note peak RSS from `replay.jsonl` and move on; the live session then runs with B.

## 1. Framing (you, ~10 min)

```sh
cd live_bench && ./run.sh frame            # browser opens on the live view; Ctrl-C when done
```

- Camera high, tilted down at the open floor. Whole acting area in view, both actors fully in frame
  when standing at its edges. Warnings in the corner mean a person's box touches the frame edge.
- Bag prop (backpack or handbag) visible on the floor: it should get its own box.
- Same lighting for every run. **Don't move the camera after this.**

## 2. Live session with A (you + second actor, ~40 min)

Copy and verify the tracker script first (Terminal.app, repo root):

```sh
scp live_bench/live_bench.py $HOST:laya/live_bench/ && ssh $HOST grep -c wait_for_cue laya/live_bench/live_bench.py   # expect 2
```

The board copy must have `track_boxes` or the demo videos' boxes freeze on the last tracked frame; `run.sh` doesn't sync files.

```sh
cd live_bench && ./run.sh live --model $A --name A --scenes scenes.json --repeat 2 --wait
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

Ctrl-C is safe: every capture is already in `ticks.jsonl`. Then copy the run back:

```sh
scp -r "$HOST:laya/live_bench/results/*_live_A_*" live_bench/results/
```

## 3. Replay per model on the board (you start it in Terminal, ~20–30 min each, unattended)

The same 78 states (30 frozen + 48 from the live session) through each model. No camera, no
speech, no browser preview: plain ssh from the repo root, `VIEW` lines dropped.

```sh
scp live_bench/live_bench.py $HOST:laya/live_bench/   # once, after any change to it
LIVE=/home/arduino/laya/live_bench/results/20261206T193845Z_live_A_t4
for M in A B; do   # B must be on the board first: HOST=$HOST live_bench/setup_board.sh <B bundle dir> B
  ssh $HOST "cd ~/laya/live_bench && ~/laya-env/bin/python -u live_bench.py replay --model /home/arduino/laya/models/$M \
    --name $M --states board_sample.jsonl $LIVE/ticks.jsonl" 2>&1 | grep -v '^VIEW'
done
scp -r "$HOST:laya/live_bench/results/*_replay_*" live_bench/results/
```

## 4. Fidelity (Claude, Mac, ~5 min)

```sh
.venv/bin/python live_bench/fidelity.py live_bench/results/<live run>
```

## 4b. Demo videos and performance log (Claude, Mac, ~10 min)

```sh
LIVE=live_bench/results/<live run>
.venv/bin/python live_bench/render_demo.py $LIVE --replay live_bench/results/<replay B>
.venv/bin/python live_bench/report.py $LIVE live_bench/results/<replay A> live_bench/results/<replay B> \
  --pc-ref <A PC answers .jsonl> --pc-ref <B PC answers .jsonl> --test-metrics <A metrics> --test-metrics <B metrics> \
  > live_bench/demo/$(basename $LIVE)/perf.md
```

`--pc-ref` files pair with models by position in B vs A: pass A's first, then B's, and replay A before replay B.

Output in `live_bench/demo/<live run>/`: `captures/` (MP4 + GIF per capture, tag in the name), `full.mp4`, `perf.md`.

Slide charts (into `docs/media/`): `.venv/bin/python live_bench/charts.py $LIVE live_bench/results/<replay A> live_bench/results/<replay B>`.
The highlights cut and the YouTube steps are in [`docs/youtube_demo_guide.md`](../docs/youtube_demo_guide.md).

## 5. Accuracy on the 8,590 test states (Claude, Mac, unattended: A 2.2 h, B 0.8 h)

```sh
H=state_genetation/tracker_handoff/tracker-dec02_handoff/tracker-dec02
.venv/bin/python live_bench/score_onnx.py --bundle <bundle> --onnx <bundle>/laya.onnx \
  --dataset $H/data/test.jsonl --fp32-predictions $H/handoff/predictions_candidate.jsonl --out <bundle>/../<name>_test_metrics.json
```

A: `state_genetation/compression/runs/tracker-dec02/fp32_onnx_test_metrics.json` (run 12-06; 0/25,770 flips vs PyTorch).
B: `state_genetation/compression/runs/B_test_metrics.json` (run 12-06).
B: needs its bundle first (`live_bench/export_onnx.py <pruned checkpoint> <out dir>` if it's a PyTorch
checkpoint; any quantization is applied to that export), then check 2 (`score_onnx.py` on
`handoff/board_sample.jsonl`, 30 states) gives the PC answers for B's own Board = PC check.

## 6. Tables for the report

```sh
.venv/bin/python live_bench/report.py live_bench/results/<live run> live_bench/results/<replay A> live_bench/results/<replay B> \
  --pc-ref <A PC answers .jsonl> --pc-ref <B PC answers .jsonl> \
  --test-metrics state_genetation/compression/runs/tracker-dec02/fp32_onnx_test_metrics.json --test-metrics <B metrics>
```

## If something goes wrong

- **"camera 2 failed to open"**: `ssh $HOST v4l2-ctl --list-devices`, pass `--camera N`.
- **No route to host**: board off WiFi or new IP. `dns-sd -G v4 UMassECE.local` shows its address.
- **Board hot** (>80 °C in the log): let it cool between runs.
- **A scene went wrong**: note the tick numbers; don't restart. `frames/` and `clips/` show what happened.
