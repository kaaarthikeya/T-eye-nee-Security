# How the model was trained, and why

A plain-language walkthrough of how we trained the model that makes decisions on the Arduino UNO Q
(Model A, run `tracker-dec02`), what is unusual about the methods, and why we chose them. Numbers come
from the files listed at the end. All the training steps are run by one script,
`state_genetation/train_tracker.py`.

```mermaid
flowchart TD
  d[Labeled text descriptions, split train / validation / test] --> pi[Pilot: tiny run that tests the whole pipeline]
  pi --> b[Time budget worked out from the pilot's speed]
  b --> sw[Sweep: try 6 settings on a sample, score on validation]
  sw --> f[Final fit: best setting on train + validation = Model A]
  f --> t[Score once on the test set, next to baselines]
```

## Setup in brief (before training)

- **The model.** Laya is a ready-made yes/no decision model: a 421-million-parameter
  **ModernBERT-large** text encoder with a small decision head on top. It is **non-autoregressive**:
  it reads the scene and answers each question in one pass instead of writing an answer word by word, which is what
  makes it usable on a board with no graphics card.
- **The questions.** For each scene it answers three: is this an emergency, is this expected activity,
  does this need an employee.
- **The data.** A tracker turned UCF-Crime videos into one-line text descriptions, one per 3-second
  window:

  ```
  Window: 3s | People: 1 | track1: moving, away from camera, center | Objects: none | Motion: medium
  ```

  The board uses the same frozen code to write these lines, so the model trains on exactly the kind of
  text it later sees.
- **The labels** are drafts. Each window got the answers for its whole video's crime type
  (`state_genetation/label.py`). Nobody checked the windows one by one.
- **The split.** Exact duplicates were removed (85,905 distinct lines left), then the lines were split
  80/10/10, separately for each answer combination so that rare emergencies land evenly in each pile:

  | Pile | Lines | Emergencies | Used for |
  |---|--:|--:|---|
  | Training | 68,724 | 3,392 | learning |
  | Validation | 8,591 | 424 | picking settings |
  | Test | 8,590 | 424 | the final score, used once |

## Step 4: the pilot, a small rehearsal (`train_tracker.py pilot`)

Before spending a night of GPU time, the script runs the whole pipeline on a tiny scale:

1. Train on **300 training lines for one pass** (900 decisions: 300 lines × 3 questions).
2. Save the model.
3. Reload it **in a fresh program** and score **1,000 validation lines**.

The two samples are drawn with a fixed random seed and in the same mix of answers as the full data.

**The pilot passes only if all of these are true:**

| Check | Why it matters |
|---|---|
| Laya's loader accepts all 900 decisions and skips none | A skipped question means the model silently never learns it. |
| The loss is a real number (not "NaN" or infinite) | A broken loss means training is doing nothing useful. |
| The encoder's weights changed | Proves the whole model is training, not only the head on top. |
| The saved weights are FP32 (see below) | Precision lost at saving can't be recovered later. |
| The reloaded model has the same three questions the board uses | A mismatch would mean the board asks a different question than the one trained. |
| All 3,000 validation probabilities are real numbers between 0 and 1 | Proves the saved model reloads and works on its own. |

**Bug it caught: half-precision saving.** Laya's built-in save function (version 0.4.8) stores
weights at **half precision (FP16)**, 16 bits per number instead of 32. That throws away precision for
good, and converting the model for the board works best from **full precision (FP32)**. The script
swaps in its own save function that keeps FP32, and the pilot checks the saved file.

**If the GPU runs out of memory**, the pilot retries with smaller pieces: 8 examples at a time × 8,
then 4 × 16, then 2 × 32. All three behave like a batch of 64 (see Step 5). The first setting, 8 × 8,
fit.

**What the pilot measured** (these numbers drive Step 5's time budget):

| Measurement | Value |
|---|--:|
| Training speed | 43.0 decisions / s |
| Scoring speed (3 questions per line, FP32) | 41.1 lines / s |
| Time to reload a saved model | 5.9 s |
| Size of one saved model | 1.69 GB |
| Peak GPU memory while training | 8.8 GB (of 16 GB) |

## Step 5: choosing settings, then the real training (`train_tracker.py run`)

### What kind of training

**Full fine-tuning**: every part of the model is allowed to change, not just the decision head. The
fixed settings, and why:

- **Two learning rates.** The learning rate is how big a step the model takes when it corrects a
  mistake.
  - The encoder already understands English, so it gets small steps (1e-5 to 5e-5, chosen by the
    sweep). Big steps would erase what it already knows.
  - The decision head is mostly new, so it gets bigger steps (1e-4) to learn faster.
- **Effective batch of 64.** The GPU holds only 8 examples at a time. The model looks at 8, then 8
  more, 8 times, adds up the corrections and applies them once (**gradient accumulation**). This
  behaves like a batch of 64. Bigger batches give steadier corrections than tiny ones.
- **bf16 mixed precision** during training for speed. The weights that get saved stay FP32 (Step 4).
- **Weight decay** (0.01): gently pulls weights toward zero, which reduces overfitting (memorizing
  the training lines instead of learning the pattern).
- **Cosine schedule**: the step size starts at the chosen learning rate and shrinks smoothly toward
  the end, so the model settles instead of bouncing around.
- **Gradient clipping** (1.0): caps any single correction so one odd batch can't throw training off.
- **Loss `soft-ce`**: a cross-entropy loss over the yes/no scores. Cross-entropy punishes a confident
  wrong answer much more than an unsure one.
- **Seed 0** everywhere, so a rerun gives the same result.

### Working out the time budget

The run is given a **deadline** (the team handoff time). Using the pilot's measured speeds, with a 15%
safety margin added to every estimate, the script first sets time aside for everything that must
happen after the sweep:

- the final fit on train + validation (2 passes)
- two full passes over the test set (Model A and the original Laya)
- the simple baselines and packaging the results
- a margin of 15 minutes or 5% of the time left, whichever is larger

With the time left, it finds the largest training sample that lets all 6 sweep trials finish. Here
that was **12,331 lines**, enough for the full set of 6 trials. The sample is drawn once, frozen and
reused by every trial, so the trials differ only in their settings.

### The sweep: trying 6 settings

**Encoder learning rate** {1e-5, 2.5e-5, 5e-5} × **passes over the data** {1, 2}. Only 1 or 2 passes
are needed: the descriptions are short and repetitive, and the pilot timing set the limit.

- **Every trial starts from the original Laya**, not from the previous trial. That makes the trials a
  fair comparison: each one shows only the effect of its own settings.
- Each trial is saved, reloaded in a fresh program and scored on **all 8,591 validation lines**. A yes
  means P(yes) ≥ 0.5, not rounded.

**How "best" is measured: mean macro-F1, not accuracy.** A model that always says "not an emergency"
is 95% accurate on that question and catches nothing. **Macro-F1** scores the "yes" class and the
"no" class separately and averages them, so missing the rare case is penalized heavily. "Mean" is the
average over the three questions. Ties are broken by emergency recall (share of emergencies caught),
then fewer passes, then a fixed learning-rate order.

**Results on validation:**

| Encoder learning rate | Passes | Mean macro-F1 | Emergency recall |
|--:|--:|--:|--:|
| 1e-5 | 1 | 0.9918 | 0.9882 |
| 1e-5 | 2 | 0.9958 | 0.9976 |
| 2.5e-5 | 1 | 0.9940 | 0.9764 |
| **2.5e-5** | **2** | **0.9975** | **0.9976** |
| 5e-5 | 1 | 0.9941 | 0.9953 |
| 5e-5 | 2 | 0.9960 | 0.9929 |

Two passes beat one at every learning rate. The middle learning rate, 2.5e-5, won.

**Safety while running unattended:**

- **The previous best model is deleted only after the new best has been reloaded and scored.** A
  crash mid-save can never leave the run with no working model.
- **On restart, finished trials are reused** only if their data, settings and saved files still
  match their recorded fingerprints (SHA-256 hashes). Anything that doesn't match is redone.
- A trial that won't fit in the time left is skipped and recorded as skipped. None were skipped here.

### The final fit

The winning settings (learning rate 2.5e-5, 2 passes) were trained once more, **again starting from
the original Laya**, on **training + validation together: 77,315 lines**. Validation data is no longer
needed for choosing settings at this point, so it becomes extra training data. Test data is never
used.

- **7,313 update steps, about 2 hours.**
- Laya holds back a small **calibration slice** (10% of decisions, at most 400) from the training
  data to tune how confident the answers are (a single "temperature" number).
- The saved model is checked to be all FP32 (206 of 206 weight tensors) and reloaded in a fresh
  program. That reload also produces its answers on the **30 fixed board lines**, which became the
  reference the board's answers were later compared against.
- **Fallback:** if the final fit had crashed or run out of time, the script would have delivered the
  sweep winner instead and said so in the report. That was not needed: the delivered model is the
  final fit.

## Step 6: the final score on the test set

The test set was scored **once**, after everything was locked, so no choice was tuned to it. Simple
baselines were scored on the same 8,590 lines for comparison:

| Model | Mean macro-F1 | Emergencies missed | False alarms |
|---|--:|--:|--:|
| Original Laya, no training | 0.2833 | 330 / 424 | 407 / 8,166 |
| Always give the most common answer | 0.4683 | 424 / 424 | 0 / 8,166 |
| Lookup table on 4 fields (motion, fast movers, people count, "close to") | 0.9455 | 2 / 424 | 83 / 8,166 |
| **Model A** | **0.9996** | **0 / 424** | **1 / 8,166** |

Per question, Model A made 3 mistakes in 25,770 answers:

- **Emergency:** 1 false alarm, no misses.
- **Expected activity:** 2 lines that were expected activity called "not expected".
- **Needs an employee:** no mistakes.

**Why the baselines matter.**

- Untrained Laya scores 0.28, so the training, not the base model, does the work.
- The lookup table scores 0.9455, so the task, as these labels define it, is mostly simple patterns.
  The model's gain over it is real but small (+0.054).

**Checking for near-copies.** Exact duplicates can't cross the split, but near-copies can. Two lines
that differ only in a number, such as `close to for 0.7s` and `close to for 0.8s`, can land in
training and in test. The script also scored only the test lines with **no match in the training data
once every number is masked**:

| Test lines scored | Count | Model A mean macro-F1 |
|---|--:|--:|
| All | 8,590 | 0.9996 |
| No masked match in the training pile | 6,093 | 0.9998 |
| No masked match in anything used for the final fit | 5,964 | 0.9998 |

The score holds, so the model is not just recalling near-copies.

**Delivered:** the FP32 model (weights fingerprint `44f48325…a58d`), its tokenizer, config and
questions, the splits, every prediction by line and question, and the 30 board lines with their 90
reference answers.

## Side note: why the compressed model (Model B) is faster

Teammates later made a smaller copy of Model A, called Model B, in two steps:

- **Pruning:** removed 75% of the neurons in each layer's feed-forward network, then retrained.
- **8-bit weights:** stored each weight as an 8-bit integer instead of a 32-bit number.

On the board B takes 7.1 s per decision, against 12.8 s for A.

**My inference, not measured separately:** the speed comes mainly from the pruning, not from the 8-bit
weights.

- The pruning is **structured**: whole neurons are cut out, so every weight matrix becomes a smaller
  matrix and the CPU really does less work.
- The teammates' report says ONNX Runtime turns the 8-bit weights back into 32-bit numbers when it runs
  the model. If so, the 8-bit step mostly shrinks the **file** (1 GB → 264 MB), not the work.
- The numbers fit:
  - B takes 0.55× of A's time per decision.
  - B has 0.60× of A's parameters (252 M vs 421 M).
  - B's peak RAM of 1.2 GB is roughly what 252 M parameters take at 32 bits.

Details: `paper/pq report/report.tex` and `REPORT.md` §4.

## What to keep in mind

- **The labels are drafts based on the whole video's crime type.** High test scores mean the model
  learned that rule, not that it can spot real incidents.
- **The test set comes from the same videos as the training data.** The windows overlap and come from
  the same cameras, so the test score says little about new recordings, even with the masked check
  above.
- **On live camera footage, the model said "normal" to 47 of 48 captures**, including a bag grab and a
  scuffle. A one-line text description can't show an action like grabbing or hitting. Those become
  "moving, close to", which also describes plenty of normal scenes. The limit is the text description
  and the labels, not the training.
- **The confidence numbers are not calibrated.** The calibration slice was answered 100% correctly,
  so the temperature had nothing to correct and stayed at 1.0. A "0.99" is not a reliable 99%.
- **Not verified:** the exact formula of Laya's `soft-ce` loss. The saved config also lists
  reinforcement-learning-style settings (`rl_samples`, `sigma_*`, `w_sph`), and it is unclear whether
  they did anything with this loss.

## Sources

| What | File |
|---|---|
| Training plan | `state_genetation/model_training_data/trainingPlanFinal.md` |
| Training code (pilot checks, budget, sweep, final fit) | `state_genetation/train_tracker.py` |
| Labeling rule | `state_genetation/label.py` |
| Results, baselines, sweep, pilot timings | `state_genetation/tracker_handoff/tracker-dec02_handoff/tracker-dec02/handoff/REPORT.md` |
| Final training settings and calibration | `state_genetation/tracker_handoff/tracker-dec02_handoff/tracker-dec02/final/checkpoint/rl_agent_config.json` |
| Live results | `REPORT.md` |
