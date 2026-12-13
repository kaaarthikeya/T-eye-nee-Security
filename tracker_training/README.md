# Tracker training from UCF-Crime videos

Turns UCF-Crime surveillance videos into the same kind of text "state" the board writes live, so the
team can label them (crime / not crime) and fine-tune Laya on them. YOLO11n + ByteTrack runs over
the video, and every 3 s window becomes one line:

```
Window: 3s | People: 3 | track1: stationary, top-left | track2: moving, top-left | track1 close to track2 for 0.7s | Objects: car, no person nearby | Motion: medium
```

The serializer (`build_state()` and the constants at the top of `video_to_states.py`) is **frozen**:
every CSV below was made with the same code and settings, and inference must use it too.

## Status (2026-12-01)

Outputs are in `data/states/`.

| Output | Videos | Video processed | States | Status |
|---|---:|---:|---:|---|
| `states_Anomaly-Videos-Part-4.csv` | 199 | 6.9 h | 23,343 | done 2026-11-29 |
| `states_Anomaly-Videos-Part-1-3.csv` | 745 | 18.5 h | 60,989 | done 2026-11-30 (4 h 20 m, 1 process) |
| `states_Training-Normal-Videos-Part-1.csv` | 430 | 31.3 h (of 45.1 h) | 111,291 | done 2026-12-01 (4 h 12 m, 3 then 2 processes) |
| `states_Shoplifting_Stealing_Vandalism.csv` | 1 | | 14 | small sample for trying things out |

**195,623 states in total**: 84,332 from the 13 UCF-Crime anomaly classes and 111,291 from the
normal training videos. `data/labeled/cleaned_data.csv` holds the anomaly states with draft labels from
`label_states.py`. The normal states have not been through `label_states.py` yet.

### States per class

| Class | States | Videos | Caption intervals | Interval time | Intervals train / val / test |
|---|---:|---:|---:|---:|---|
| abuse | 4,887 | 50 | 252 | 91 min | 152 / 46 / 54 |
| arrest | 7,882 | 50 | 178 | 138 min | 104 / 42 / 32 |
| arson | 3,048 | 50 | 196 | 58 min | 95 / 39 / 62 |
| assault | 2,930 | 48 | 134 | 54 min | 82 / 22 / 30 |
| burglary | 9,670 | 100 | 416 | 177 min | 264 / 57 / 95 |
| explosion | 6,809 | 50 | 102 | 118 min | 32 / 34 / 36 |
| fighting | 6,823 | 50 | 214 | 122 min | 171 / 17 / 26 |
| roadaccidents | 6,625 | 148 | 193 | 118 min | 131 / 11 / 51 |
| robbery | 9,354 | 149 | 555 | 178 min | 317 / 144 / 94 |
| shooting | 2,961 | 50 | 136 | 54 min | 105 / 15 / 16 |
| shoplifting | 8,718 | 50 | 226 | 155 min | 118 / 41 / 67 |
| stealing | 11,044 | 100 | 254 | 194 min | 173 / 28 / 53 |
| vandalism | 3,581 | 49 | 84 | 63 min | 47 / 14 / 23 |
| **anomaly total** | **84,332** | **944** | **2,940** | **25.3 h** | |
| normal | 111,291 | 430 | 675 chunks | 31.3 h | all train |

Roughly 1 state per second of video (3 s window, 1 s stride). The split column comes from UCA
and is per caption interval, so one video can have intervals in several splits.

## How the anomaly videos and the normal videos are processed

The two halves of the data are cut up differently, because only the anomaly videos have timestamps.

### Anomaly videos (13 classes): per caption interval

- Intervals come from `labels.csv`, built from the **UCA (UCF-Crime Annotation) captions**
  (`video, label, start_s, end_s, split`). Each caption has a start and end time, and each one becomes an interval.
- **The captions describe the whole video, not just the crime.** Example: `Abuse001` 0.0–5.3 s is
  "a woman ... picked up a book from the table, and opened it to read". The label column (`abuse`)
  is the **video's** class, taken from the file name. It does **not** say the window shows a crime.
  This is why the team writes its own crime / not crime labels per state.
- `interval_states.py` runs YOLO + tracker on each interval separately (fresh tracker per interval),
  then slides 3 s windows with a 1 s stride inside it. An interval shorter than 3 s (154 of 2,940)
  gives one state covering the whole interval, e.g. `Window: 1.4s`.
- Video outside the captioned intervals is not processed.
- `labels_parts_1-3.csv` and `labels_shoplifting_stealing_vandalism.csv` are `labels.csv` filtered to
  the classes of each download chunk.

### Normal videos: whole videos in 5-minute chunks

- Normal videos have **no captions or timestamps** (`labels.csv` lists 910 of them with empty
  times), so the whole video is processed. Normal clips are also much longer: median 67 s, but 34
  videos are over 10 min and hold 34 of the 45 h.
- `labels_normal_part1_chunks.csv` cuts every video into **5-minute chunks** with 2 s of overlap
  (`[0, 302]`, `[300, 602]`, ...), so the windows run continuously across chunk boundaries with no
  gaps or duplicates. The tracker resets every 5 min, which makes no noticeable difference for 3 s windows.
  Chunking also means states are written every ~2.5 min instead of after a whole hour-long video,
  and the work can be split evenly between processes.
- **Normal_Videos307 (5.8 h) and Normal_Videos308 (9.0 h) are sampled, not processed whole.** Both are
  the same fixed camera, a backstage staging hall at a marching-band event. Processed whole they would
  be a third of all normal states (~53k from one scene). They are kept as **six 5-min chunks each**,
  spread across the video. This keeps the busy-but-normal content (crowds, people close together,
  carrying equipment), which is useful as hard negatives, at 3,576 states (3.2% of the normal states).
- 411 of the 430 videos are in UCF-Crime's train split, and the other 19 are not in `labels.csv`.
  The label column is `normal`. `interval_states.py` writes `normal_videos` (from the file name),
  so it was renamed afterwards to match `labels.csv` and `label_states.py`.
- Only `Training-Normal-Videos-Part-1` is downloaded. The remaining UCF-Crime normal videos (Part 2
  and the test/val normals) have not been processed.

## Things to know before labeling or training

- **Many states are identical text.** Across the anomaly CSVs, 84,332 states contain only 37,317
  distinct strings, and **53% of states have exact text that also appears in another class**. The most common
  ones are empty scenes: `People: 0 | Objects: none | Motion: none` (9.8%) and
  `People: 0 | Objects: car, no person nearby | Motion: none` (7.3%). 22% of anomaly states have no
  people. A text state cannot separate classes that look the same, so expect these to be labeled
  "not crime" and consider de-duplicating before training.
- **The normal states are even emptier.** 30% have no people, only 50,217 of 111,291 strings are
  distinct, and **48% of normal states have exact text that also appears in an anomaly CSV**. Most of these
  are empty scenes: `People: 0 | Objects: none | Motion: none` is 13.8% of the normal states.
- `People: N` is the most people in any single frame, but a person only gets a `trackN` line if
  tracked for at least 0.5 s. So `People: 1 | ... | Motion: none` (3.8%) means someone was detected but never
  tracked long enough.
- Tracker IDs (`track1`, `track2`, ...) are renumbered per window: longest-present first.

## Training Laya on the states (2026-12-02)

`train_tracker.py` implements [`training_plan.md`](data/training_plan.md): `prepare` (dedupe, 80/10/10
split, pinned base model), `pilot` (one small fit, save/reload, timings), `run` (LR × epoch sweep, final fit on
train + val, test scoring, handoff folder) with a deadline. Input is `data/labeled/all_data.zip` →
`all_data.jsonl` (the labeled states). `tracker_pin.json` lets `prepare` on another machine check it rebuilds the same split
and base model byte for byte.

The driver reads [questions.json](questions.json) in board order. From this directory, use
`python train_tracker.py prepare --run-dir runs/my-run` to extract and verify the data, build
the split and download the pinned model. Use the same run directory for `pilot` and `run`.
See the [training plan](data/training_plan.md) for dependencies, settings and deadline syntax.

The frozen [tracker-dec02 handoff](tracker_handoff/tracker-dec02_handoff/tracker-dec02/) includes
the report, splits, predictions and checkpoint config. The 1.69 GB weights are separate.
The [test report](tracker_handoff/tracker-dec02_handoff/tracker-dec02/handoff/REPORT.md) gives
test mean macro-F1 0.9996 vs 0.2833 for base Laya and 0.9455 for the lookup rule. Board deployment and
team handoff are covered in the [handoff guide](../docs/tracker_model_handoff.md).
For ONNX export and the pruning and retraining commands, see [compression](compression/README.md).

## Settings (same for every CSV)

| Setting | Value |
|---|---|
| Model / tracker | `yolo11n.pt`, ByteTrack, imgsz 640, conf 0.3 |
| Frames | every 2nd frame (`--vid-stride 2`): 15 fps for the 30 fps UCF-Crime videos |
| Windows | 3 s long, 1 s stride (`interval_states.py` defaults) |
| Output columns | `video, label, start_s, end_s, state` (times in seconds from the start of the video) |

## Running it

Install PyTorch for your GPU (see the top of `video_to_states.py`), then `pip install ultralytics opencv-python numpy`.
Keep source videos under `videos/` (ignored, about 60 GB for this dataset). The following commands run
from `tracker_training/`. Explicit relative inputs and outputs resolve from your working directory.
Both generators default to the adjacent `yolo11n.pt` and write under `tracker_training/runs/`.
Use `--out` to keep each run separate.

For a single clip, write 3-second windows to `runs/states.jsonl`. For the normal-video shard,
read caption intervals and write `runs/states.csv`.

```sh
python video_to_states.py videos/clip.mp4 --window 3 --stride 1
python interval_states.py data/intervals/labels_normal_part1_chunks.csv \
    videos/Training-Normal-Videos-Part-1 --device cuda:0 --resume
```

The draft labeler expects a CSV with a `source_label` column. On interval output, rename
the `label` header and map `normal_videos` to `normal` before labeling. This example uses
the small checked-in anomaly sample and leaves it intact.

```sh
mkdir -p runs
sed '1s/,label,/,source_label,/' data/states/states_Shoplifting_Stealing_Vandalism.csv > runs/sample.csv
python label_states.py runs/sample.csv runs/draft.csv
```

The labels reflect source categories. Review the clips before treating them as ground truth.

- `--device cuda:0` works on NVIDIA and on AMD (ROCm) GPUs. On AMD, `video_to_states.py` sets
  `MIOPEN_FIND_MODE=FAST`. Without it the RX 9070 re-benchmarks kernels on every run and is slower than the CPU.
- `--resume` appends to `--out` and skips intervals that already have states, so a crashed run can be restarted.

### Speed (RX 9070, Ryzen 5 5600X3D, 16 GB RAM)

One process feeds the GPU one frame at a time and leaves it mostly idle, so **running several
processes on different shards of the interval CSV scales well**:

| Processes | Aggregate speed (× real time) | RAM per process |
|---:|---:|---:|
| 1 | 2.2× (4.2× on the Parts 1-3 run) | ~1.9 GB |
| 2 | 5.1× | |
| 3 | 6.4× | |
| 4 | 7.5×, but free RAM dropped to ~250 MB | |

Measured on a 2 min clip of a 320×240 normal video, so process startup is included. On long runs
it is faster: in the normal run, 2 processes did 22.7 h of video in 3 h 27 m (6.6×).

The normal run used a watchdog over processes that each had a duration-balanced shard of the
chunk list. The watchdog restarted a crashed or stalled process with `--resume`, committed the
per-process part CSVs every 10 min, kept Windows awake, and merged the parts at the end. It started with 3
processes. After 45 min, Claude Code stopped it when the PC ran low on RAM, because the run was a
background job of the Claude Code session. It was resumed with 2 processes as a separate Windows
process, and no states were lost or duplicated. **For long runs, launch the job outside Claude Code
and leave ~2 GB of RAM free per process.**

## Files

```
tracker_training/
├── video_to_states.py      YOLO + tracking (collect, collect_range) and the frozen serializer build_state()
├── interval_states.py      main script: interval CSV → states CSV (used for every output above)
├── label_states.py         draft Laya labels from the source class (not verified)
├── train_tracker.py        Laya training driver: prepare, pilot, run
├── tracker_handoff/        frozen tracker-dec02 report, splits, predictions and checkpoint config
├── questions.json          three ordered board questions used by prepare
├── pruning/                model B pruning, retraining and weight-only INT8 export
├── compression/            FP32 ONNX export, scoring and earlier dynamic INT8 experiment
├── tracker_pin.json        expected hashes of the prepared split and base model, checked by prepare
├── yolo11n.pt              detector weights
├── data/
│   ├── training_plan.md   the training plan train_tracker.py implements
│   ├── intervals/          inputs to interval_states.py
│   ├── states/             outputs of interval_states.py, one CSV per download chunk
│   └── labeled/            labeled states for training
├── runs/                   state outputs and training run folders (gitignored)
└── videos/                 UCF-Crime videos, ~60 GB (gitignored)
```

| File (under `data/`) | What it is |
|---|---|
| `intervals/labels.csv` | UCA caption intervals for all of UCF-Crime (3,850 rows: 2,940 anomaly intervals + 910 normal videos without times) |
| `intervals/labels_*.csv` | Per-run inputs: `labels.csv` filtered by class, and the normal-video chunk list |
| `intervals/labels1.csv` | Two-row test input |
| `states/states_*.csv` | Outputs, see the status table |
| `labeled/cleaned_data.csv` | The 84,332 anomaly states with the `label_states.py` draft labels and split |
| `labeled/all_data.zip` | The labeled states used for training. Unzips to `all_data.jsonl` (gitignored, SHA-256 in `training_plan.md`); `train_tracker.py` unzips it itself if needed |
