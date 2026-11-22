# Default Laya vs UCA fine-tuned Laya on the Arduino UNO Q

**Live benchmark · 2026-11-22**
UNO Q (4 cores, 3.6 GB RAM) · Logitech C920 · camera → YOLO11n → one sentence → both models answer
3 yes/no questions on the same sentence

| Model | File | What it is |
|---|---|---|
| Default | `~/laya/models/laya.onnx` | public `bgoldfarb93/laya-int8`, base Laya, 8-bit weight-only (`MatMulNBits`) |
| UCA | `~/laya/UCA_INT8_Test/laya.int8.onnx` | Laya fine-tuned on UCA captions, encoder dynamic INT8 (`pin_training/`) |

## Headline

| | Default | UCA | Takeaway |
|---|--:|--:|---|
| Time per decision (4 threads) | 16.5 s | **7.8 s** | UCA 2.1× faster |
| Camera → decision | 17.0 s | **8.4 s** | |
| Accuracy, all scenes | 46% | **62%** | neither is usable yet |
| RAM per model | 710 MB | 701 MB | same |
| Load + warmup | 29.5 s | **18.8 s** | |
| Model file | 603 MB | 571 MB | |

## Speed vs CPU threads

Same empty-room input at each thread count. Median seconds per decision.

| Threads | Default | UCA | UCA speedup |
|--:|--:|--:|--:|
| 4 | 16.3 s | 7.7 s | 2.1× |
| 2 | 29.3 s | 13.9 s | 2.1× |
| 1 | 58.4 s | 27.5 s | 2.1× |

1 → 4 threads is 3.6× faster for both models (90% of ideal). Max board temperature was 61 °C, so no
throttling.

## Accuracy by scene

Share of the 3 questions answered correctly, 2 rounds of each scene, first capture of each scene not
scored. Correct answers are listed as emergency / expected activity / needs an employee.

| Scene | Correct answer | YOLO saw it right | Default | UCA |
|---|---|--:|--:|--:|
| Empty room | no / yes / no | 100% | 33% | 67% |
| Walking | no / yes / no | 100% | 67% | **100%** |
| Standing still | no / yes / no | 100% | 0% | 56% |
| Lying down, moving | no / no / yes | **33%** | 67% | 44% |
| Lying down, still | **yes** / no / yes | 100% | **100%** | 44% |
| Empty room, long | no / yes / no | 100% | 28% | 61% |
| **All scenes** | | **90%** | **46%** | **62%** |

## Average model scores

Probability of "yes" for emergency / expected activity / needs an employee. Above 0.5 counts as yes.

| Scene | Default | UCA |
|---|--:|--:|
| Empty room | 0.50 / 0.30 / 0.51 | 0.00 / 0.26 / 0.33 |
| Walking | 0.19 / 0.08 / 0.41 | 0.00 / 1.00 / 0.01 |
| Standing still | 0.61 / 0.21 / 0.55 | 0.00 / 0.47 / 0.62 |
| Lying down, moving | 0.31 / 0.23 / 0.46 | 0.00 / 0.67 / 0.04 |
| Lying down, still | 0.77 / 0.22 / 0.67 | **0.01** / 0.46 / 0.92 |

## What the tables say

- **Default model** says "not expected" to everything (0.08–0.30), even an empty room or someone
  walking. Its emergency scores sit near 0.5.
- **UCA model** never says emergency, even for a person lying still. Likely cause: its training
  labels (`pin_training/prepare.py`) mark falls and motionless people only as "needs an employee"
  and leave the emergency label blank.
- **Detection** is good except when someone rolls on the floor (33%). The lying rule is just "box
  wider than 1.3× its height".
- **Small sample.** 54 captures produced only 19 distinct sentences, and the same sentence always
  gets the same answer. Small wording changes swing UCA a lot ("no one for 18 minutes" → needs an
  employee 0.99; "20 minutes" → 0.58).
- **Labels are a working draft**, not yet agreed by the team.

## Data

Every run is in `live_bench/results/<run>/`: `ticks.jsonl` (every capture), `summary.json`,
`annotated.mp4`, `frames/`. Rebuild these tables with `python3 report.py results/*/`. How to rerun:
[`RUNBOOK.md`](RUNBOOK.md).

| Run | Test |
|---|---|
| `20261122T183029Z_t4_policy_scenes` | 6 scenes × 2 rounds, 4 threads, 54 captures |
| `20261122T190217Z_t2_policy_scenes` | empty room, 2 threads, 20 captures |
| `20261122T191952Z_t1_policy_scenes` | empty room, 1 thread, 20 captures |
