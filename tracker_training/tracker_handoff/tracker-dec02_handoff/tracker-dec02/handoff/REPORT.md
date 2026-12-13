# Tracker-state Laya handoff

Agreement with the recorded labels on the frozen test split. The split is random over deduplicated tracker strings, and overlapping windows from the same video can fall on both sides, so these numbers give limited evidence about new recordings.

- Delivered: **final_fit** (final/checkpoint), encoder lr 2.5e-05, 2 epoch(s); weights SHA-256 `44f48325fa1564450735123a3e7d1f8ac848c57458f12f98d3896053cc8aa58d`; dtype check {'F32': 206}
- Base: `convaiinnovations/laya` at commit `f2a2644799bd06e89079b984c1a91fc23f0cb96e`
- Sweep sample: N = 12331 training states (full_grid)
- Test scoring: FP32, unrounded P(yes) >= 0.5; candidate 42.1 states/s, base 43.0 states/s

## All test states (8590 states)

| Model | Mean macro-F1 | Emergency misses | False alarms | Triple match |
|---|---:|---:|---:|---:|
| candidate | 0.9996 | 0 / 424 | 1 / 8166 | 0.9997 |
| base | 0.2833 | 330 / 424 | 407 / 8166 | 0.1059 |
| lookup | 0.9455 | 2 / 424 | 83 / 8166 | 0.9617 |
| majority | 0.4683 | 424 / 424 | 0 / 8166 | 0.8445 |

Change in mean macro-F1: +0.7164 vs base, +0.0542 vs lookup.

| Model | Question | Macro-F1 | Bal. acc. | Acc. | P/R/F1 yes | P/R/F1 no | TP | FP | TN | FN |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| candidate | is_emergency | 0.9994 | 0.9999 | 0.9999 | 0.998/1.000/0.999 | 1.000/1.000/1.000 | 424 | 1 | 8165 | 0 |
| candidate | is_expected_activity | 0.9996 | 0.9999 | 0.9998 | 1.000/1.000/1.000 | 0.999/1.000/0.999 | 7252 | 0 | 1336 | 2 |
| candidate | requires_employee_intervention | 1.0000 | 1.0000 | 1.0000 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1281 | 0 | 7309 | 0 |
| base | is_emergency | 0.5790 | 0.5859 | 0.9142 | 0.188/0.222/0.203 | 0.959/0.950/0.955 | 94 | 407 | 7759 | 330 |
| base | is_expected_activity | 0.1388 | 0.5003 | 0.1586 | 0.861/0.004/0.009 | 0.156/0.996/0.269 | 31 | 5 | 1331 | 7223 |
| base | requires_employee_intervention | 0.1320 | 0.4993 | 0.1506 | 0.149/0.996/0.259 | 0.783/0.002/0.005 | 1276 | 7291 | 18 | 5 |
| lookup | is_emergency | 0.9516 | 0.9926 | 0.9901 | 0.836/0.995/0.909 | 1.000/0.990/0.995 | 422 | 83 | 8083 | 2 |
| lookup | is_expected_activity | 0.9482 | 0.9717 | 0.9714 | 0.995/0.971/0.983 | 0.861/0.972/0.914 | 7045 | 37 | 1299 | 209 |
| lookup | requires_employee_intervention | 0.9366 | 0.9666 | 0.9657 | 0.830/0.968/0.894 | 0.994/0.965/0.980 | 1240 | 254 | 7055 | 41 |
| majority | is_emergency | 0.4873 | 0.5000 | 0.9506 | 0.000/0.000/0.000 | 0.951/1.000/0.975 | 0 | 0 | 8166 | 424 |
| majority | is_expected_activity | 0.4578 | 0.5000 | 0.8445 | 0.844/1.000/0.916 | 0.000/0.000/0.000 | 7254 | 1336 | 0 | 0 |
| majority | requires_employee_intervention | 0.4597 | 0.5000 | 0.8509 | 0.000/0.000/0.000 | 0.851/1.000/0.919 | 0 | 0 | 7309 | 1281 |

## Test states with no digit-masked match in the train split (6093 states)

| Model | Mean macro-F1 | Emergency misses | False alarms | Triple match |
|---|---:|---:|---:|---:|
| candidate | 0.9998 | 0 / 400 | 1 / 5693 | 0.9998 |
| base | 0.3050 | 312 / 400 | 312 / 5693 | 0.1328 |
| lookup | 0.9443 | 2 / 400 | 83 / 5693 | 0.9526 |
| majority | 0.4585 | 400 / 400 | 0 / 5693 | 0.8014 |

Change in mean macro-F1: +0.6948 vs base, +0.0555 vs lookup.

## Test states with no digit-masked match in the states used to fit or calibrate the delivered model (5964 states)

| Model | Mean macro-F1 | Emergency misses | False alarms | Triple match |
|---|---:|---:|---:|---:|
| candidate | 0.9998 | 0 / 396 | 1 / 5568 | 0.9998 |
| base | 0.3066 | 308 / 396 | 305 / 5568 | 0.1348 |
| lookup | 0.9443 | 2 / 396 | 83 / 5568 | 0.9522 |
| majority | 0.4579 | 396 / 396 | 0 / 5568 | 0.7988 |

Change in mean macro-F1: +0.6932 vs base, +0.0554 vs lookup.

The previously observed 96.3% is an in-sample triple match (motivation only); the tables above are held-out.

## Validation leaderboard

| Trial | Status | Mean macro-F1 | Emergency recall |
|---|---|---:|---:|
| lr1em05_ep1 | complete | 0.9918 | 0.9882 |
| lr1em05_ep2 | complete | 0.9958 | 0.9976 |
| lr2p5em05_ep1 | complete | 0.9940 | 0.9764 |
| lr2p5em05_ep2 | complete | 0.9975 | 0.9976 |
| lr5em05_ep1 | complete | 0.9941 | 0.9953 |
| lr5em05_ep2 | complete | 0.9960 | 0.9929 |

## Pilot timings

43.0 training decisions/s (micro-batch 8 x 8), 41.1 FP32 three-question states/s, reload 5.9s, checkpoint 1.69 GB, fit GPU peak reserved 8.8 GB.

