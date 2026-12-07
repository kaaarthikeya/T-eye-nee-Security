# Final report: Laya decisions from a camera on the Arduino UNO Q

ECE 690D · T-eye-nee Security · measured 2026-12-05 to 12-06. One section per slide. Every
number links to the file it comes from (bottom of the page). Charts and GIFs are in
[`docs/media/`](docs/media/).

![One capture on the board: tracker boxes, the text state, and both models' answers](docs/media/pipeline_frame_walking.jpg)

## 1. What we built

A camera on an **Arduino UNO Q** (4-core ARM64, 3.6 GB RAM, no GPU) records 3 s. YOLO11n + ByteTrack
track people and objects in 5 frames of that clip, a frozen serializer turns the tracks into one line of
text, and **Laya** (ModernBERT-large encoder + decision head, non-autoregressive) answers three yes/no
questions in one forward pass:

```
Window: 3s | People: 1 | track1: moving, away from camera, center | Objects: none | Motion: medium
→ emergency: no (0.00) · expected activity: yes (1.00) · needs an employee: no (0.00)
```

Laya was fine-tuned on 77,315 distinct states made the same way from UCF-Crime videos, so it trains on
exactly the kind of text it sees on the board.

| Model | What it is | Board file |
|---|---|---|
| **A** | Laya fine-tuned on tracker states (`tracker-dec02`), 421 M params, FP32 ONNX | 1,608 MB |
| **B** | A with 75% of every FFN pruned (252 M params), retrained, weight-only INT8 ONNX (teammates' [pruning report](paper/pq%20report/report.pdf)) | 264 MB |

## 2. Headline numbers

| | A (FP32) | B (pruned + INT8) | B / A |
|---|--:|--:|--:|
| Median s per decision on the board | 12.8 | **7.1** | 0.55× |
| Peak RAM | 2,150 MB | **1,228 MB** | 0.57× |
| Model file | 1,608 MB | **264 MB** | 0.16× |
| Load + warm-up | 43 s | **21 s** | 0.49× |
| Test-set macro-F1 (8,590 states) | 0.9996 | **0.9998** | |
| Emergencies missed (test set) | 0 / 424 | 0 / 424 | |
| Board answers = PC answers | 90 / 90 | 90 / 90 | |
| Live answers correct (48 captures) | 106 / 144 | 106 / 144 | |
| Camera → decision, live | 16.0 s | ≈ 12 s (estimate, see §3) | |

**Takeaway:** compression made the model 1.8× faster and 6× smaller on the board with no accuracy
loss. But on real footage both models answer "normal" to almost everything (§5).

## 3. Where the time goes (live, model A)

![Camera to decision](docs/media/chart_latency.png)

| Stage (48 live captures) | mean | p50 | p95 |
|---|--:|--:|--:|
| Capture the 3 s clip | 3.02 s | 3.02 s | 3.05 s |
| YOLO11n + ByteTrack + serializer (5 frames) | 3.43 s | 3.23 s | 3.32 s |
| Laya A, 3 questions | 9.96 s | 9.42 s | 13.34 s |
| **Camera → decision** | **16.4 s** | **16.0 s** | **19.8 s** |

- The model is 59% of the time. Tracking runs at ~1.5 frames/s, so the board tracks 5 of the ~45 clip frames.
- B only ran in replay, not live. On the same 48 live states B's model time is 6.1 s median vs 11.3 s for A,
  so a live run with B would be about 3.0 + 3.2 + 6.1 ≈ **12 s** camera → decision. That is an
  estimate, not a measurement.
- Replay medians (12.8 s A, 7.1 s B) are higher than the live-state medians because the replay also
  holds 30 longer states from the test set (A 20.8 s, B 10.8 s median on those).

## 4. A vs B on the board (same 78 states, 4 threads)

![A vs B](docs/media/chart_a_vs_b.png)

| | A | B |
|---|--:|--:|
| median / p90 s per decision | 12.79 / 24.09 | 7.05 / 12.07 |
| file / peak RSS | 1,608 MB / 2,150 MB | 264 MB / 1,228 MB |
| load / warm-up | 26.1 s / 16.9 s | 14.2 s / 6.9 s |
| CPU (process, 4 cores) | 99% | 99% |
| max board temperature | 56.5 °C | 60.9 °C |

No throttling (the board stays under 61 °C). Power was **not** measured: we had no meter, and the
board has no power sensor.

## 5. Accuracy

### Test set (PC, 8,590 held-out states, 25,770 decisions)

| Model | mean macro-F1 | emergency misses | false alarms | decisions flipped vs A |
|---|--:|--:|--:|--:|
| Base Laya (not fine-tuned) | 0.2833 | 330 / 424 | 407 / 8,166 | |
| 4-field lookup rule | 0.9455 | 2 / 424 | 83 / 8,166 | |
| **A** (PyTorch FP32) | 0.9996 | 0 / 424 | 1 / 8,166 | – |
| **A** (the FP32 ONNX file that runs on the board) | 0.9996 | 0 / 424 | 1 / 8,166 | 0 / 25,770 |
| **B** (the ONNX file that runs on the board) | **0.9998** | 0 / 424 | 1 / 8,166 | 2 / 25,770 |

B's 2 flips are both on *expected activity*, which is exactly where A made its 2 errors. B is 100% right on
that question, so the flips fixed A's mistakes. Mean |ΔP(yes)| vs A is 0.00008. A's ONNX export gives the
same answer as PyTorch on all 25,770 decisions (mean |ΔP(yes)| 0.000002), so the board's A is the A that was evaluated.

### Board = PC

30 frozen test states × 3 questions replayed on the board: **0/90 mismatches** for both A and B, with
max |ΔP| ≤ 0.0001. The board runs the same math as the PC.

### Live (48 captures, 6 scenes acted twice)

![Accuracy per scene](docs/media/chart_accuracy_by_scene.png)

| Scene | expected (emergency / expected / employee) | A = B |
|---|---|--:|
| Empty room | no / yes / no | 24/24 |
| Walking | no / yes / no | 24/24 |
| Standing still | no / yes / no | 24/24 |
| Running | no / yes / no | 24/24 |
| Grab the bag | no / no / yes | 8/24 |
| Scuffle | yes / no / yes | 2/24 |
| **All** | | **106/144 (74%)** |

**Read this carefully:** A and B gave the identical answer, *no / yes / no* ("normal"), on 47 of 48
captures. Always answering "normal" would score 104/144. The only exception is the last scuffle capture
(needs an employee: yes). So the 74% comes from the four normal scenes, not from detecting incidents.
The models are not broken: they reproduce their training labels (test F1 0.9998). The live states of
a bag grab or a scuffle look like normal UCF-Crime states, e.g. two people *close to each other for 3 s,
moving*. That is a limit of the text state and the drafted labels, not of compression.

## 6. The perception side (board, live)

| Scene | people count right | first track's speed right |
|---|--:|--:|
| Empty | 8/8 | – |
| Walking | 5/8 | 2/8 |
| Standing | 5/8 | 5/8 |
| Running | 4/8 | 0/8 (never "moving fast") |
| Grab the bag | 3/8 | – |
| Scuffle | 6/8 | – |

Misses are mostly timing: the 3 s capture starts while an actor is out of frame. Running never reads as
"moving fast" at 5 tracked frames.

**Board vs PC state (fidelity):** the same 48 clips run through the PC serializer at all frames:
29% identical strings. Per field: people 92%, close-to 98%, motion 67%, speeds 65%, objects 46%. The board
tracks 5 frames per window to stay near real time. This changes the text the model sees compared with
the 15 fps training data.

## 7. How B was made (teammates' compression study)

| Step | Result |
|---|---|
| FFN pruning sweep, no retraining (300 test states) | keep 25% of FFN neurons: F1 0.94, 0/15 emergencies missed; 15% collapses (10/15 missed) |
| Layer dropping (6 or 12 layers) | far worse per parameter saved (12 layers: F1 0.23) |
| Retrain the 25% variant (L4 GPU, 3 h 45 m) | F1 0.9998 on the full test set, 2 flips |
| ONNX Runtime dynamic INT8 | **failed**: F1 0.43, 20/25 emergencies missed (activation outliers) |
| Weight-only INT8 (per-row scales) | passed, = B |

Their report could not measure speed or memory on the board. §4 is that measurement.

## 8. Where we started (Nov 22)

![Seconds per decision](docs/media/chart_models_over_time.png)

The first live benchmark ran off-the-shelf Laya and a caption-trained Laya ("UCA", V1) on prose
sentences like *"1 person is in the room. A person appears to be lying on the floor."*:

| | Base Laya INT8 | UCA Laya INT8 |
|---|--:|--:|
| s per decision, 4 threads | 16.5 | 7.8 |
| live answers correct (6 lab scenes, 54 captures) | 46% | 62% |
| camera → decision | 17.0 s | 8.4 s |
| RAM per model / model file | 710 / 603 MB | 701 / 571 MB |
| load + warm-up | 29.5 s | 18.8 s |

Other Nov 22 findings: the lying rule (box wider than 1.3× its height) caught someone rolling on the
floor in only 33% of captures; 54 captures gave only 19 distinct sentences; small wording changes
swung UCA a lot ("no one for 18 minutes" → needs an employee 0.99, "20 minutes" → 0.58). Full write-up
before it was folded in here: `git show 6d10ea5~1:live_bench/RESULTS.md`.

![Threads](docs/media/chart_threads.png)

1 → 4 threads gave 3.6× (90% of linear) for both. These Nov models used different input and scenes, so
only their speed compares with A and B. UCA never said "emergency", even for a person lying still,
because its caption labels left that question blank for falls. That failure is what pushed us to train on
tracker states.

## 9. Limitations

- **Labels are drafted from each video's crime class**, not from people looking at each 3 s window. The
  test split is random over overlapping windows of the same videos. Test F1 shows the model learned the
  labelling rule. It does not show the model detects incidents.
- **Live set is small**: 1 session, 1 room, 2 actors, 48 captures.
- **The text state can't see actions**: picking up a bag or hitting someone becomes "moving, close to".
- B was only replayed, not run live; the live B time is an estimate. Energy was not measured.
- No autoregressive (LLM) baseline was run on the board.

## 10. Demo media

| File | What | Use |
|---|---|---|
| [`docs/media/demo_1_empty.gif`](docs/media/demo_1_empty.gif) | empty room, right | slide GIF |
| [`docs/media/demo_2_walking.gif`](docs/media/demo_2_walking.gif) | walking, right | slide GIF |
| [`docs/media/demo_3_standing.gif`](docs/media/demo_3_standing.gif) | standing still, right | slide GIF |
| [`docs/media/demo_4_running.gif`](docs/media/demo_4_running.gif) | running, right (but read as "moving") | slide GIF |
| [`docs/media/demo_5_grab_bag_pickup.gif`](docs/media/demo_5_grab_bag_pickup.gif) | bag picked up → "normal" (wrong) | failure slide |
| [`docs/media/demo_6_grab_bag_carry.gif`](docs/media/demo_6_grab_bag_carry.gif) | bag carried out, YOLO loses the bag | failure slide |
| [`docs/media/demo_7_scuffle_missed.gif`](docs/media/demo_7_scuffle_missed.gif) | grapple → "normal" (wrong) | failure slide |
| [`docs/media/demo_8_scuffle_flagged.gif`](docs/media/demo_8_scuffle_flagged.gif) | the one capture flagged "needs an employee" | failure slide |
| [`docs/media/pipeline_frame_*.jpg`](docs/media/) | still frames with answers | title / pipeline slide |
| `live_bench/demo/20261206T193845Z_live_A_t4/highlights.mp4` (local, 65 s) | these 8 captures with scene cards | YouTube / slide video |
| `live_bench/demo/20261206T193845Z_live_A_t4/full.mp4` (local, 5 m 39 s) | all 48 captures | YouTube |

How to cut and upload the video: [`docs/youtube_demo_guide.md`](docs/youtube_demo_guide.md).

## Sources

| Numbers | File |
|---|---|
| Live session | `live_bench/results/20261206T193845Z_live_A_t4/` (`ticks.jsonl`, `fidelity.json`) |
| Replays | `live_bench/results/20261206T222854Z_replay_A_t4/`, `20261206T225119Z_replay_B_t4/` |
| A test set, baselines | `state_genetation/tracker_handoff/tracker-dec02_handoff/tracker-dec02/handoff/REPORT.md` |
| A ONNX test set | `state_genetation/compression/runs/tracker-dec02/fp32_onnx_test_metrics.json` (+ `.jsonl`, one row per decision) |
| B test set | `state_genetation/compression/runs/B_test_metrics.json` |
| All board tables | `live_bench/demo/20261206T193845Z_live_A_t4/perf.md` (`report.py` output) |
| Compression study | [`paper/pq report/report.tex`](paper/pq%20report/report.tex) |
| Nov 22 benchmark | `live_bench/results/20261122T*_policy_scenes/` |
| All tables in one go | `python3 live_bench/report.py <live> <replay A> <replay B> --pc-ref … --test-metrics …` ([`RUNBOOK.md`](live_bench/RUNBOOK.md) §6) |
| Charts | `.venv/bin/python live_bench/charts.py <live> <replay A> <replay B>` |
