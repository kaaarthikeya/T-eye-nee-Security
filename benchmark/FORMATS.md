# Benchmark data formats

Questions (always these three keys, this order): `is_emergency`, `is_expected_activity`,
`requires_employee_intervention`. A probability is P(yes); `>= 0.5` counts as yes.

## Board stdout lines (run_benchmark.py → run.sh on the Mac)

- `SAY: <text>`: run.sh speaks it.
- `CAPTURE`: run.sh plays a click.
- `VIEW <json>`: one line, for preview.py. Printed after the timed section of each frame/capture.
- anything else: plain log text.

`VIEW` json:

```json
{
  "mode": "frame" | "live" | "replay",
  "tick": 19, "scene": "lying_still" | null, "title": "Scene title" | null,
  "scene_index": 5, "scenes": 6, "scene_tick": 3, "scene_ticks": 4, "round": 1, "rounds": 2,
  "state": "Window: 3s | People: 1 | ..." | null,
  "boxes": [{"box": [x1, y1, x2, y2], "id": 1, "cls": "person", "label": "1 · person"}],
  "answers": {"is_emergency": 0.91, "is_expected_activity": 0.12, "requires_employee_intervention": 0.88} | null,
  "expected": {"is_emergency": true, "is_expected_activity": false, "requires_employee_intervention": true} | null,
  "model": "A" | null,
  "ms": {"capture": 3000, "track": 4200, "model": 6900, "total": 14100},
  "score": {"correct": 17, "total": 18} | null,
  "fps": 1.4 | null, "rss_mb": 1700.5 | null, "temp_c": 61.2 | null,
  "warnings": ["track1 touches right edge"],
  "jpeg": "<base64 JPEG of the frame, 640x480>" | null
}
```

Frame-mode VIEW also carries `people` (int). Boxes are only people and build_state's object classes.
`cpu_pct` = process CPU time / wall time / cores x 100 during the model call.

`box` coordinates are normalized to 0–1 of the frame (x1, y1 top-left; x2, y2 bottom-right).
`mode: "frame"` has no state/answers/expected/score. `mode: "replay"` has no boxes or jpeg.

## Files in a run

The board writes to `~/laya/live_bench/results/<run_id>/`. Local runs and board copies go to
`benchmark/runs/<run_id>/`. Saved runs live in `benchmark/results/<run_id>/`, with PC reference
answers and test metrics in `benchmark/results/pc/`.

- `meta.json`: `{"run_id", "mode", "started_utc", "threads", "model": {"name", "dir", "onnx", "sha12",
  "size_mb", "load_s", "warmup_s", "rss_delta_mb"} | null, "camera", "scenes", "repeat", "host",
  "versions": {...}, "temp_c_at_start"}`
- `ticks.jsonl` (mode live), one row per capture:
  `{"tick", "t", "scene", "scene_tick", "round", "expected": {q: bool} | null,
  "detect": {"people": int, "speed": "stationary"|"moving"|"moving fast"|null, "close": bool|null,
  "bag": bool|null} | null, "frame": "frames/0001.jpg", "clip": "clips/0001.mp4",
  "clip_fps": 15.0, "track_frames": 5, "ms": {"capture", "track", "model", "total"},
  "people": int, "boxes": [...same as VIEW...], "track_boxes": [[...boxes...] per tracked frame], "state": str, "answers": {q: float},
  "cpu_pct", "rss_mb", "peak_rss_mb", "temp_c"}`
  `track_boxes[i]` are the boxes of the i-th tracked frame (clip frame `int((i + 0.5) * n / k)`, see
  `clipstate.subsample`); `boxes` = `track_boxes[-1]`.
  `detect.bag` means a backpack/handbag/suitcase appears in the state's Objects field.
- `replay.jsonl` (mode replay), one row per state:
  `{"i", "id", "source": "board_sample"|"live", "state", "expected": {q: bool} | null,
  "answers": {q: float}, "ms" (number), "cpu_pct", "rss_mb", "peak_rss_mb", "temp_c"}`
- `fidelity.json` (written by fidelity.py on the Mac).
- `frames/NNNN.jpg`, `clips/NNNN.mp4`.

## State string fields (from build_state)

`Window: 3s | People: N | trackK: <speed>[, <direction>], <position> | ... | trackA close to trackB
for X.Xs | ... | Objects: <none | cls near trackK; cls, no person nearby; ...> | Motion: <none|low|medium|high>`
speed ∈ {stationary, moving, moving fast}.
