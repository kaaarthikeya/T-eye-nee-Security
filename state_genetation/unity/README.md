# Running the tracker training on Unity

Same driver, data and base model as the local run (`state_genetation/train_tracker.py`,
plan in `trainingPlanFinal.md`). `prepare` rebuilds everything from the repo and checks it byte
for byte against `state_genetation/tracker_pin.json`.

```bash
git clone <repo-url> && cd <repo>                 # put it on /work or /project storage, not home
bash state_genetation/unity/setup.sh               # login node, ~10 min: venv + prepare (downloads 850 MB)
sbatch -p <gpu-partition> state_genetation/unity/train.sbatch 2026-12-03T12:00
```

- The deadline is the handoff time in **Eastern time**; the job sets `TZ=America/New_York`.
  Keep the same deadline on every resubmission (the driver refuses a different one).
- Watch `state_genetation/runs/slurm-tracker-laya-<jobid>.out`. After the pilot it prints a
  `=== BUDGET` block with the sweep size N and the expected finish time.
- If the job stops for any reason, submit the same `sbatch` line again. Completed work is reused.
- Results: `state_genetation/runs/tracker-unity/handoff/REPORT.md`; the delivered checkpoint is
  named in `handoff/locked_candidate.json`.
- Disk: about 6 GB at peak in the run folder (0.8 GB base, 1.7 GB per FP32 checkpoint) plus
  ~5 GB for the venv.
- If `pip install torch` gives a CUDA build newer than the node driver supports, install a wheel
  for an older CUDA, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu126`.
