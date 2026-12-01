# state_genetation: UCF-Crime videos → text states

Turns UCF-Crime surveillance videos into the same kind of text "state" the board writes live, so the
team can label them (crime / not crime) and fine-tune Laya on them. YOLO11n + ByteTrack runs over
the video, and every 3 s window becomes one line:

```
Window: 3s | People: 3 | track1: stationary, top-left | track2: moving, top-left | track1 close to track2 for 0.7s | Objects: car, no person nearby | Motion: medium
```

The serializer (`build_state()` and the constants at the top of `video_to_states.py`) is **frozen**:
every CSV below was made with the same code and settings, and inference must use it too.

## Status (2026-12-01)

| Output | Videos | Video processed | States | Status |
|---|---:|---:|---:|---|
| `states_Anomaly-Videos-Part-4.csv` | 199 | 6.9 h | 23,343 | done 2026-11-29 |
| `states_Anomaly-Videos-Part-1-3.csv` | 745 | 18.5 h | 60,989 | done 2026-11-30 (4 h 20 m, 1 process) |
| `states_Training-Normal-Videos-Part-1.csv` | 430 | 31.3 h (of 45.1 h) | 111,291 | done 2026-12-01 (4 h 12 m, 3 then 2 processes) |
| `states_Shoplifting_Stealing_Vandalism.csv` | 1 | | 14 | small sample for trying things out |

**195,623 states in total**: 84,332 from the 13 UCF-Crime anomaly classes and 111,291 from the
normal training videos. `cleaned_data.csv` holds the anomaly states with draft labels from
`label.py`. The normal states have not been through `label.py` yet.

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
  so it was renamed afterwards to match `labels.csv` and `label.py`.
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
- `label_format.json` (repo root) is the proposed training format for Laya on these states
  (incident type, severity, needs_alert).

## Settings (same for every CSV)

| Setting | Value |
|---|---|
| Model / tracker | `yolo11n.pt`, ByteTrack, imgsz 640, conf 0.3 |
| Frames | every 2nd frame (`--vid-stride 2`): 15 fps for the 30 fps UCF-Crime videos |
| Windows | 3 s long, 1 s stride (`interval_states.py` defaults) |
| Output columns | `video, label, start_s, end_s, state` (times in seconds from the start of the video) |

## Running it

Install PyTorch for your GPU (see the top of `video_to_states.py`), then `pip install ultralytics opencv-python numpy`.
Videos go in `videos/` (gitignored, about 60 GB in total). Example from the normal run, one process per shard:

```sh
python interval_states.py labels_normal_part1_chunks.csv videos/Training-Normal-Videos-Part-1 \
    --out states_Training-Normal-Videos-Part-1.csv --device cuda:0 --resume
```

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

| File | What it is |
|---|---|
| `video_to_states.py` | YOLO + tracking (`collect`, `collect_range`) and the frozen serializer `build_state()`. Can also run on its own over whole videos (writes JSONL) |
| `interval_states.py` | Main script: CSV of `video, start_s, end_s` intervals → states CSV. Used for every output above |
| `labels.csv` | UCA caption intervals for all of UCF-Crime (3,850 rows: 2,940 anomaly intervals + 910 normal videos without times) |
| `labels_*.csv` | Per-run inputs: `labels.csv` filtered by class, and the normal-video chunk list |
| `labels1.csv` | Two-row test input |
| `label.py` | First-pass Laya labels (`is_emergency`, `is_expected_activity`, `requires_employee_intervention`) from the source class. Drafts, not verified |
| `cleaned_data.csv` | The 84,332 anomaly states with the `label.py` draft labels and split |
| `states_*.csv` | Outputs, see the status table |
| `yolo11n.pt` | Detector weights |
