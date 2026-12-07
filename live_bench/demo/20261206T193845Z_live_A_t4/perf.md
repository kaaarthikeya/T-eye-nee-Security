### Sources

- `live_bench/results/20261206T193845Z_live_A_t4`: live, model A, 48 rows
- `live_bench/results/20261206T222854Z_replay_A_t4`: replay, model A, 78 rows
- `live_bench/results/20261206T225119Z_replay_B_t4`: replay, model B, 78 rows
- `state_genetation/compression/runs/tracker-dec02/check2a_board_sample.jsonl`: PC reference answers, 90 rows
- `state_genetation/compression/runs/B_check2_board_sample.jsonl`: PC reference answers, 90 rows
- `state_genetation/compression/runs/tracker-dec02/fp32_onnx_test_metrics.json`: test-set metrics, 8590 states
- `state_genetation/compression/runs/B_test_metrics.json`: test-set metrics, 8590 states

### B vs A (replay)

| metric | A | B | B / A |
|---|---|---|---|
| median s/state | 12.79 | 7.05 | 0.55× |
| p90 s/state | 24.09 | 12.07 | 0.50× |
| file MB | 1608 | 264 | 0.16× |
| load s | 26.1 | 14.2 | 0.54× |
| peak RSS MB | 2150 | 1228 | 0.57× |
| warmup s | 16.9 | 6.9 | 0.41× |
| CPU % | 99 | 99 | 1.00× |
| max °C | 56.5 | 60.9 | 1.08× |
| live accuracy | 106/144 (74%) | 106/144 (74%) | +0 pp |
| Board = PC mismatches | 0/90 | 0/90 | – |

### Detection (live)

| run | scene | captures | people | track1 speed | close to | bag | median track ms | fps |
|---|---|---|---|---|---|---|---|---|
| 20261206T193845Z_live_A_t4 | empty | 8 | 8/8 (100%) | – | 8/8 (100%) | – | 3240 | 1.54 |
| 20261206T193845Z_live_A_t4 | walking | 8 | 5/8 (62%) | 2/8 (25%) | 7/8 (88%) | – | 3249 | 1.54 |
| 20261206T193845Z_live_A_t4 | standing | 8 | 5/8 (62%) | 5/8 (62%) | 8/8 (100%) | – | 3246 | 1.54 |
| 20261206T193845Z_live_A_t4 | running | 8 | 4/8 (50%) | 0/8 (0%) | 8/8 (100%) | – | 3230 | 1.55 |
| 20261206T193845Z_live_A_t4 | grab_bag | 8 | 3/8 (38%) | – | 7/8 (88%) | 1/8 (12%) | 3230 | 1.55 |
| 20261206T193845Z_live_A_t4 | scuffle | 8 | 6/8 (75%) | – | 6/8 (75%) | – | 3227 | 1.55 |

### State fidelity, board (5 frames) vs PC (all clip frames)

| run | clips | identical | people | speeds | close | objects | motion |
|---|---|---|---|---|---|---|---|
| 20261206T193845Z_live_A_t4 | 48 | 29% | 92% | 65% | 98% | 46% | 67% |

### Decision accuracy, live states

| run | model | kind | scene | is_emergency | is_expected_activity | requires_employee_intervention | all |
|---|---|---|---|---|---|---|---|
| 20261206T193845Z_live_A_t4 | A | live | empty | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T193845Z_live_A_t4 | A | live | walking | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T193845Z_live_A_t4 | A | live | standing | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T193845Z_live_A_t4 | A | live | running | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T193845Z_live_A_t4 | A | live | grab_bag | 8/8 (100%) | 0/8 (0%) | 0/8 (0%) | 8/24 (33%) |
| 20261206T193845Z_live_A_t4 | A | live | scuffle | 0/8 (0%) | 1/8 (12%) | 1/8 (12%) | 2/24 (8%) |
| 20261206T193845Z_live_A_t4 | A | live | ALL | 40/48 (83%) | 33/48 (69%) | 33/48 (69%) | 106/144 (74%) |
| 20261206T222854Z_replay_A_t4 | A | replay | empty | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T222854Z_replay_A_t4 | A | replay | walking | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T222854Z_replay_A_t4 | A | replay | standing | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T222854Z_replay_A_t4 | A | replay | running | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T222854Z_replay_A_t4 | A | replay | grab_bag | 8/8 (100%) | 0/8 (0%) | 0/8 (0%) | 8/24 (33%) |
| 20261206T222854Z_replay_A_t4 | A | replay | scuffle | 0/8 (0%) | 1/8 (12%) | 1/8 (12%) | 2/24 (8%) |
| 20261206T222854Z_replay_A_t4 | A | replay | ALL | 40/48 (83%) | 33/48 (69%) | 33/48 (69%) | 106/144 (74%) |
| 20261206T225119Z_replay_B_t4 | B | replay | empty | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T225119Z_replay_B_t4 | B | replay | walking | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T225119Z_replay_B_t4 | B | replay | standing | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T225119Z_replay_B_t4 | B | replay | running | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) | 24/24 (100%) |
| 20261206T225119Z_replay_B_t4 | B | replay | grab_bag | 8/8 (100%) | 0/8 (0%) | 0/8 (0%) | 8/24 (33%) |
| 20261206T225119Z_replay_B_t4 | B | replay | scuffle | 0/8 (0%) | 1/8 (12%) | 1/8 (12%) | 2/24 (8%) |
| 20261206T225119Z_replay_B_t4 | B | replay | ALL | 40/48 (83%) | 33/48 (69%) | 33/48 (69%) | 106/144 (74%) |

### Board = PC (board_sample states)

| run | model | PC reference | mismatches | max abs dP |
|---|---|---|---|---|
| 20261206T222854Z_replay_A_t4 | A | check2a_board_sample.jsonl | 0/90 | 0 |
| 20261206T225119Z_replay_B_t4 | B | check2a_board_sample.jsonl | 0/90 | 0.0001 |
| 20261206T222854Z_replay_A_t4 | A | B_check2_board_sample.jsonl | 0/90 | 0.0001 |
| 20261206T225119Z_replay_B_t4 | B | B_check2_board_sample.jsonl | 0/90 | 0 |

### Speed and resources (replay)

| run | model | file MB | load s | warmup s | states | median s/state | p90 s/state | peak RSS MB | CPU % | max °C |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261206T222854Z_replay_A_t4 | A | 1608 | 26.15 | 16.89 | 78 | 12.79 | 24.09 | 2150 | 99 | 56.5 |
| 20261206T225119Z_replay_B_t4 | B | 264 | 14.23 | 6.94 | 78 | 7.05 | 12.07 | 1228 | 99 | 60.9 |

### End to end (live), median ms

| run | model | capture | track | model | total |
|---|---|---|---|---|---|
| 20261206T193845Z_live_A_t4 | A | 3024 | 3232 | 9419 | 16010 |

### Accuracy on the test set (PC)

| metrics file | states | mean macro-F1 | emergency misses | false alarms | flips vs FP32 | mean abs dP |
|---|---|---|---|---|---|---|
| fp32_onnx_test_metrics.json | 8590 | 0.9996 | 0/424 | 1/8166 | 0/25770 | 2.1e-06 |
| B_test_metrics.json | 8590 | 0.9998 | 0/424 | 1/8166 | 2/25770 | 7.5e-05 |

