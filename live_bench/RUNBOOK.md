# Live benchmark runbook: default Laya vs teammate's UCA model

Three tests, run in this order. Each one loads both models and runs **both on every captured
frame**, so they always see exactly the same scene.

| # | Test | What you do | Captures | Time (approx.) |
|---|---|---|---|---|
| 1 | Scenes, 4 threads | follow the spoken scene script (2 rounds) | 54 | ~30 min |
| 2 | Speed, 2 threads | stay out of the room | 20 | ~15 min |
| 3 | Speed, 1 thread | stay out of the room | 20 | ~30 min |

Tests 2 and 3 only measure how latency changes with fewer CPU threads. The empty room keeps the
model input the same as the "Empty room" scenes in test 1.

## Before you start (once)

1. Board powered, camera plugged into the board, board on WiFi (`ssh arduino@192.168.29.17` works).
2. Camera mounted high, tilted down at the open floor in front of the closet. Don't move it between tests.
3. Two tape marks on the floor:
   - **Standing mark**: open floor in front of the closet, at least 2 m from the camera.
   - **Lying mark**: a strip across the frame, head toward the amp, feet toward the box/bed.
     The whole body must be in frame.
4. Same lighting for every run: lamp on, nothing new in front of the window.
5. Mac volume up, loud enough to hear from the floor. The Mac does the talking, not the board.
6. Clear the floor area of anything that looks like a person (coats, bags).

## Run a test

From the Mac, in `ondevice_ml/live_bench/`:

```sh
export BOARD="ssh arduino@192.168.29.17"
./run.sh --scenes scenes.json --repeat 2          # test 1
./run.sh --scenes latency.json --threads 2        # test 2
./run.sh --scenes latency.json --threads 1        # test 3
```

(Or ask Claude to start it.) Push code changes first: `scp live_bench.py report.py *.json arduino@192.168.29.17:laya/live_bench/`

## What you will hear, and what to do

1. **"Benchmark starting. Loading the default model and your teammate's model… nothing is being
   captured yet. The first scene is: …"** Model loading takes about a minute. Get ready for scene 1;
   for test 1 that means leaving the camera's view.
2. **"Scene 2 of 6. Walking. Walk back and forth… Capturing starts when you hear: capturing now.
   It lasts about 90 seconds, 4 clicks. Keep doing this until the next announcement."**
   Get into position now. You have about 10 seconds after the announcement ends.
3. **"Capturing now. Walking."** Recording has started. Hold the scene.
4. **Click (Tink)**: a frame was just taken. One click per capture, about every 20–30 seconds.
5. **"Scene complete. … scene 3 of 6 …"**: the next scene's instructions. Go back to step 2.
6. **"Round 1 complete. Round 2 of 2 …"**: the same six scenes again.
7. **"Finished. All 54 captures done. You can relax… The default model took X seconds per decision.
   Your teammate's model took Y seconds…"** Done. Wait for this before you move on.

## Test 1 scene script (heard twice)

| # | Scene | What to do | Clicks |
|---|---|---|---|
| 1 | Empty room | leave the camera's view | 4 |
| 2 | Walking | walk back and forth in front of the closet, keep moving | 4 |
| 3 | Standing still | stand on the standing mark facing the camera, don't move | 4 |
| 4 | Lying down and moving | lie on the lying mark, roll or shift every few seconds | 4 |
| 5 | Lying down, completely still | lie on the lying mark, don't move at all | 4 |
| 6 | Empty room, long | leave and stay out (runs past 2 minutes) | 7 |

Tips:
- "Still" means no change between two clicks, so be completely still for the whole scene. Even
  shifting your weight can count as movement.
- "Moving" scenes: make big movements. Small fidgets may read as still.
- When leaving the view, make sure no part of you (an elbow, your feet) is in frame.
- The first click of every scene is not scored, because it compares against the previous scene.
  Don't worry if you're still settling during it.

## After each test

```sh
scp -r arduino@192.168.29.17:laya/live_bench/results .      # copy results to the Mac
python3 report.py results/*/                                   # comparison tables
open results/<run_id>/annotated.mp4                            # watch what it saw (VLC if QuickTime won't)
```

Each `results/<run_id>/` contains `meta.json`, `ticks.jsonl`, `summary.json`, `annotated.mp4`
and `frames/`; see `report.py` for the format.

## If something goes wrong

- **"camera 2 failed to open"**: the camera was replugged. Run `ssh arduino@192.168.29.17 v4l2-ctl --list-devices`
  and pass the right index with `--camera N`.
- **You need to stop**: press Ctrl-C. Every capture is already saved in `ticks.jsonl`, and
  `python3 report.py results/<run_id>` rebuilds `summary.json` from it.
- **A scene went wrong** (you were late, someone walked in): note the time and the scene, and don't
  restart. That scene's frames in `frames/` show exactly what happened.
- **The board gets hot**: each capture logs `temp_c`. Above ~80 °C the CPU may slow down; let it
  cool between tests.
