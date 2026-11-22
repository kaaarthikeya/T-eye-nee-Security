# TODO

## Agree on what gets flagged (whole team)

- [ ] Write down a concrete list of situations and, for each one, whether it should be flagged as
      emergency / unexpected activity / needs an employee. Every benchmark label, the scene script
      (`live_bench/scenes.json`) and any fine-tuning data should follow this list.
      Current working labels (Sasha, 2026-11-22):
      - empty room, person walking, person standing still: not flagged
      - person lying down (moving): unexpected + needs an employee, not an emergency
      - person lying down and not moving: unexpected + emergency + needs an employee
- [ ] Decide whether the camera state should carry more than people/lying/motion (objects, pose,
      time of day). Right now the classifier only sees what `describe()` writes.

## Rewrite the Laya benchmark fixtures (lab cases)

The 10 hand-written lab scenarios in `~/laya/src/bench.py` and `~/laya/src/bench_nopolicy.py`
(on the UNO Q) are placeholders. The source itself says `REPLACE with your real labels`.

- [ ] Replace the 10 lab cases with scenes that match the real deployment (what the camera
      actually sees) and labels the team agrees on.
- [ ] Grow the set well past 30 decisions. Accuracy from 30 decisions is a sanity check, not a score.
- [ ] Decide whether the site policy prefix is part of every input. The teammate's UCA model was
      trained on `{observation, site_policy}`, and the questions say "under the site policy".
- [ ] Move the cases out of the script into a data file (`cases.jsonl`) so both bench scripts share them.
- [ ] Merge `bench.py` and `bench_nopolicy.py`. They differ only in whether the policy prefix is added.
- [ ] Source for new cases: every live run saves `live_bench/results/<run>/frames/*.jpg` plus the
      YOLO-built state in `ticks.jsonl`. Label those and they become the real fixtures.
- [ ] Live runs have no ground truth yet. `report.py` only reports model-vs-model agreement until
      labels exist.
- [x] ONNX Runtime thread sweep (1/2/4): done 2026-11-22. 4 threads gives 3.6× over 1 thread
      (90% of ideal), see `live_bench/RESULTS.md`.

## Follow-ups from the 2026-11-22 live benchmark

- [ ] Fix UCA emergency labels: `pin_training/prepare.py`'s `requires_safe_check` rule leaves
      `is_emergency` blank for falls and motionless people, so the model never learned them. Retrain.
- [ ] Try `yolo11n-pose`: decide lying from torso angle instead of box shape (lying + moving was
      only 33% detected).
- [ ] Move the board's deployed code (`~/laya/src/pipeline.py`, `bench.py`, `test_*.py`,
      `UCA_INT8_Test/test_int8.py` + configs) into this repo.
- [ ] Make `pipeline.py` importable (wrap it in `main()`) so `live_bench.py` can stop copying
      `detect_people()` / `describe()`.
- [ ] Robustness check: same situation, reworded sentence or different number, should give the same
      answer (UCA flips on "18 minutes" vs "20 minutes").
