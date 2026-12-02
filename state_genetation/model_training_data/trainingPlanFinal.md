# Final training plan for Laya on tracker states

> **Status 2026-12-02:** done. `state_genetation/train_tracker.py` implements this plan, and the run finished
> in `state_genetation/runs/tracker-dec02/` (not `pin_training/runs/`, as written below). Results:
> `handoff/REPORT.md` in that folder. Next steps: [`docs/tracker_model_handoff.md`](../../docs/tracker_model_handoff.md).

**Finish line for Thursday, December 3:** hand the team a reloadable, unquantized FP32 checkpoint, its predictions and three baselines on the same 8,590 test states, and 30 fixed states for replay on the UNO Q. The experiment measures agreement with the recorded labels. Overlapping windows from the same video can cross the split.

This uses 3a’s globally deduplicated 80/10/10 split, six-run tuning grid, and length-spaced board sample. From 3b it keeps the input hashes, tokenizer check, measured scoring budget, restart checks, and deterministic tie-breaks. (Plans 3a and 3b are not in the repo.)

## Wednesday morning checklist

### 1. Get the tracker runner onto the PC

- [ ] **First task if starting from this checkout:** build the tracker-state driver. The existing `pin_training/project.py` expects the older UCA caption files and its own splits. Use its prediction loop as a reference. The tracker runner and its commands below are the implementation target. [Existing trainer](../../pin_training/project.py)
- [ ] If handing this step to a coding assistant, give it this instruction: **“Implement `state_genetation/train_tracker.py` against `state_genetation/model_training_data/trainingPlanFinal.md`. Provide `prepare`, `pilot`, and `run` modes with the arguments shown below. Verify preparation on the archive, FP32 save/reload in the pilot, and resume behavior. Leave the full GPU run for me to start.”** Make the driver available in the RX 9070 checkout before step 3.
- [ ] Confirm the actual Thursday handoff time. While setup runs, ask pinghuang999 for the script or rule that produced the three labels. Training can proceed with the archived answers while that question is open.

### 2. Open a standalone PowerShell on the RX 9070

- [ ] Open the repo root, activate the Python environment used for state generation, plug the PC in and disable sleep while plugged in. Run these commands in that shell. If the repo changes came through Git, update with `git pull --ff-only` first. [PC operating notes](../../state_genetation/README.md)

```powershell
python -c "import sys, torch; print(sys.executable, torch.__version__, torch.version.hip); assert torch.cuda.is_available() and torch.version.hip"
python -m pip install "laya==0.4.8" scikit-learn
$env:MIOPEN_FIND_MODE = 'FAST'
python -c "import torch; assert torch.cuda.is_available() and torch.version.hip; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
Get-PSDrive -PSProvider FileSystem
```

- [ ] Proceed when the second check names the RX 9070. Check free space on both the model-cache and run drives. Start with at least 10 GB free as a planning estimate, then check the actual peak during the pilot. A 421M-weight FP32 copy alone is about 1.7 GB.
- [ ] Extract the input once. The SHA-256 below is for the unpacked JSONL.

```powershell
$data = 'state_genetation/model_training_data/labeled/all_data.jsonl'
if (!(Test-Path $data)) { Expand-Archive 'state_genetation/model_training_data/labeled/all_data.zip' 'state_genetation/model_training_data/labeled' }
if ((Get-FileHash $data).Hash -ne '6317f29edb6414b74d5d268a9a3f45f2dbe424a66317ba2fef4cd376b5687ee0') { throw 'Input hash differs from the planned dataset' }
$driver = 'state_genetation/train_tracker.py'
$run = 'state_genetation/runs/tracker-dec02'
```

### 3. Prepare and freeze the inputs

- [ ] Once the driver exists, run `python $driver prepare --run-dir $run`. Save the exact Hugging Face commit for `convaiinnovations/laya`, its weights’ SHA-256, the tokenizer/config, package versions and input hashes. Reuse that local snapshot for the base comparison and each fresh fit. [English checkpoint](https://huggingface.co/convaiinnovations/laya)
- [ ] Read the original `state` string and the three top-level booleans. Reject conflicting labels for identical text. Write one Laya JSONL row per distinct text with the plain string in `state`, the complete board definitions in `questions`, and the three booleans in `expected`. The keys are `is_emergency`, `is_expected_activity` and `requires_employee_intervention`. Copy only the `questions` object from the metadata, including its criteria. Keep the state free of the policy prefix. [Board questions](../../live_bench/results/20261122T191952Z_t1_policy_scenes/meta.json)
- [ ] Reproduce 3a’s split exactly. Group by the three booleans in the order above. Use one Python `random.Random(0)` throughout. Visit triples in sorted order, sort the distinct strings in each group, then shuffle each group. For a group of size `n`, cut at `round(0.8*n)` and `round(0.9*n)`. Save `train.jsonl`, `val.jsonl`, `test.jsonl` and their hashes. Use stable state IDs (e.g. SHA-256 of the original UTF-8 text) across all outputs.

| Check before spending GPU time | Train | Validation | Test |
|---|---:|---:|---:|
| Distinct states from 195,623 source rows | 68,724 | 8,591 | 8,590 |
| Emergency positives | 3,392 | 424 | 424 |
| Decisions across three questions | 206,172 | 25,773 | 25,770 |

- [ ] Require zero shared exact states between splits. Run Laya’s dry-run loader on the prepared files and match the decision counts above with zero skips. Separately check the actual serialized state and each complete question against the pinned tokenizer’s input budgets, with zero omitted tokens. The longest raw state is 506 characters. [Laya training guide](https://nandhakishorm.github.io/laya/finetune/)
- [ ] Freeze `board_sample.jsonl` before predictions. Sort test states by (character length, state text), and take the 30 zero-based indices `round(i * (8590 - 1) / 29)` for `i = 0…29`. Check for 30 distinct test IDs including both endpoints.

### 4. Prove one fit works before leaving it unattended

- [ ] Run `python $driver pilot --run-dir $run`. Use **300 training states, one epoch**, then save, reload in a fresh process, and score **1,000 validation states**. Draw both samples with seed 0, stratified by the answer triple. Keep pilot outputs separate from the sweep.
- [ ] Pass when the loader accepts 900 training decisions, loss is finite, the optimizer updates the encoder, the reloaded questions match the board definitions, and all 3,000 validation probabilities are finite and in [0, 1]. Record actual post-calibration training decisions/second, three-question states scored/second, startup/save/reload time, and peak memory and disk use.
- [ ] **Check the saved precision.** Laya 0.4.8’s stock `laya.train.save_checkpoint` calls `.half()` on the weights. Have the driver save the live FP32 master weights before this cast for any checkpoint eligible for handoff, including the fallback winner. Keep Laya’s encoder config, tokenizer, calibration and question files. Inspect `model.safetensors` for F32 floating weights and score the reloaded artifact. Converting an already saved FP16 file to FP32 cannot recover the lost precision. [Laya 0.4.8 release](https://pypi.org/project/laya/0.4.8/)
- [ ] If memory runs out, retry the pilot at micro-batch 4 with 16-step accumulation, then 2 × 32 if needed. Keep the effective batch at 64. If ROCm still cannot train, retime the pilot on the M1 Pro or another available GPU and record the smaller budget.

### 5. Launch the sweep and automatic final fit

- [ ] Enter the **local time when the handoff must be ready**. Keep the same run directory and absolute deadline when restarting.

```powershell
$deadline = Read-Host 'Handoff time in PC local time (YYYY-MM-DDTHH:MM)'
python -u $driver run --run-dir $run --deadline $deadline
```

- [ ] Check the printed budget before leaving. Reserve time for the final fit, **two** full neural test passes (candidate and base), the CPU baselines, and packaging. Budget validation as six passes over 8,591 states. The full sweep trains for nine epochs total over one shared sample of `N` training states, or about `27 × N` decisions before calibration. Use the measured rates to choose the largest stratified sample that fits, capped at 68,724. Save its IDs and leave a margin for checkpoint I/O. If the full grid cannot fit, finish the default run first and compare only completed runs.
- [ ] Start each trial from the pinned base. Try encoder LR **2.5e-5, 1e-5, 5e-5**, first at one epoch, then at two. Fix `soft-ce`, head LR `1e-4`, weight decay `0.01`, cosine decay, encoder trainable, seed 0, and the pilot-tested mixed-precision/batch settings. Keep Laya’s calibration slice inside the fitting pool (10% of decisions up to 400). Score all validation states at unrounded `P(yes) >= 0.5`.
- [ ] Select the highest validation **mean macro-F1**. Within each question average the yes and no F1s, then average the three questions equally. Break exact ties by emergency recall, fewer epochs, then the earlier learning rate. Save scores, predictions and settings after each trial. Verify a new winner reloads before retiring the previous one. On restart, reuse completed trials only when the input hashes, settings and artifacts match.
- [ ] The same command starts the final fit from the original base with the winning settings on **train + validation (77,315 states)**. Use the largest seeded stratified subset that fits if necessary. If the final fit fails or time expires, lock the saved validation winner in time for testing. Record the actual fit IDs and whether the delivered artifact is the final fit or the fallback.

### 6. Thursday handoff

- [ ] **Score the locked candidate once on test.** On the same IDs score untouched English Laya, a per-question training majority, and a four-field lookup fitted on the frozen training split only. For the lookup, key by motion level, count of `moving fast` tracks, people count, and presence of `close to`. Predict the most frequent answer triple per key, breaking ties in sorted triple order. Use the training majority triple for unseen keys. The previously observed **96.3%** is an in-sample triple match and belongs in the motivation. Use the held-out scores in the results table.
- [ ] Save predictions by state ID and question. Report both classes’ precision, recall and F1, per-question macro-F1, balanced accuracy, accuracy, and TP/FP/TN/FN. Lead with mean macro-F1 and its change versus base and lookup, emergency misses out of **424**, and false alarms out of **8,166** emergency-negative texts. Report a worse score if that is the result.
- [ ] Repeat those summaries from the saved predictions on test states with no near-copy. Mask integers and decimals with `re.sub(r"\d+(?:\.\d+)?", "#", state)`. Against the frozen train split, about 29% of test states match a training pattern, including 24 of 424 emergencies. Also compute the subset against **all states actually used to fit or calibrate the delivered model**, including validation states in a final refit. Use that same subset for every comparator and print its actual denominator. Explain that a random split of overlapping tracker windows gives limited evidence about new recordings.
- [ ] **Hand over one run folder:** reloadable checkpoint and verified dtype, tokenizer/config/questions, base revision and hashes, split files, actual sample IDs/settings, pilot timings, validation leaderboard, paired test predictions/metrics, and `board_sample.jsonl` with its 90 FP32 reference answers and probabilities.
- [ ] **Team follow-up:** score each compressed ONNX export on the PC CPU on the frozen test set. If CPU time forces sampling, freeze the same seed-0 subset for all variants and score the FP32 reference on those IDs too. On the UNO Q, replay the 30 saved tracker strings using the same questions and order. With fixed threads and warmup, record model hash, load time, RAM and median seconds per three-question state. Compare all 90 decisions with **that exact export’s PC answers** and report the mismatch count. The existing quantizer targets an older UCA checkpoint. Point the export and verification steps at the delivered artifact. [Export code](../../pin_training/quantize_encoder.py) · [Prior board timings](../../live_bench/RESULTS.md)

Tell the team the current live camera bench describes an empty room or a person lying still in prose. Its emergency scenario and inputs differ from the tracker strings used here. The replay measures board cost on matched inputs. Live-camera incident detection needs its own evaluation. [Live input formatter](../../live_bench/live_bench.py)
