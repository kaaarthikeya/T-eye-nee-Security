# Demo videos and performance log from the live session

Date: 2026-12-06. Status: design approved in conversation, waiting on spec review.
Builds on [`2026-12-05-board-benchmark-design.md`](2026-12-05-board-benchmark-design.md).

## Goal

From one live run with model A plus both models' replays, make:

- videos of what happened that are easy to follow, to upload to YouTube and to edit further;
- GIFs to put in PowerPoint;
- a markdown performance log comparing A and B. The user makes their own charts from it.

## Inputs

| Source | Gives |
|---|---|
| `results/<live run>/ticks.jsonl` + `clips/NNNN.mp4` | 48 captures: 3 s clip (640×480, ~15 fps), boxes, text state, A's answers, expected answers, timings |
| `results/<replay A>/replay.jsonl`, `results/<replay B>/replay.jsonl` | each model's answers and s per decision for the same states, matched to captures by id `tick%04d` |
| `results/<live run>/fidelity.json`, test-set metrics json, PC reference answers | the remaining performance tables |

Footage is only the board's 3 s clips. No phone recording, and the board does no continuous recording.

**One change before the live session:** `ticks.jsonl` saves boxes for the last tracked frame only.
`live_bench.py` also writes `track_boxes`: the boxes for each of the 5 tracked frames (`boxes_of(d) for d in
dets`), after the timed section, so timings are unchanged. Copy the edited file to the board before recording.

## Outputs: `live_bench/demo/<live run>/`

Not tracked by git (`*.mp4` is already ignored; add `live_bench/demo/`).

| File | What |
|---|---|
| `captures/NNNN_<scene>_r<round>-<k>__<tag>.mp4` and `.gif` | One per capture, all 48 kept |
| `full.mp4` | YouTube cut |
| `perf.md` | Performance log (markdown tables) |

**Tag** in the filename: `both-right`, `A-only`, `B-only` or `both-wrong`. "Right" means all 3 answers
(P(yes) ≥ 0.5) match the scene's expected answers. While B is missing, the tag is `A-right` or `A-wrong`.

### Capture clip (~6 s, 1920×1080, 30 fps)

1. **0–3 s:** the clip plays, scaled up, with the tracker's boxes (from that tick's detections). A board
   clip runs at ~15 fps; each frame is shown twice.
2. **~1 s:** "thinking" card over the last frame: `A 21.8 s · B x.x s on the board` (that tick's model
   time per model).
3. **~2 s:** answers appear and hold.

Layout, same look as `view.html`'s run mode (dark `#0e1014`, orange boxes, green ✓ / red ✗):

```
+-------------------------------------+------------------+
| clip + boxes                        | Scene 3 · Standing still
|                                     | Round 1 · capture 2/4
|                                     | TEXT STATE (monospace,
|                                     |  wrapped)
| +---------------------------------+ |
| | Emergency  Expected  Employee   | | Expected: no / yes / no
| | A  no ✓     yes ✓    no ✓       | |
| | B  no ✓     no ✗     no ✓       | |
| +---------------------------------+ |
+-------------------------------------+------------------+
```

Each answer shows yes/no, P(yes) to 2 decimals and ✓/✗ against the expected answer.

### GIF

From the capture MP4: 960 px wide, 8 fps, 128-colour palette made with ffmpeg `palettegen`/`paletteuse` so the text
stays sharp. Target ≤ 4 MB.

### `full.mp4`

Title card (models, board, date) → for round 1 then round 2, for each of the 6 scenes: a scene card
(title, what the actors do, expected answers, ~2 s) → its 4 capture clips. No performance slides: the
user adds their own charts. ~48 × 6 s + 13 cards ≈ 5.5 min. Encoded H.264, yuv420p, `+faststart`.

## `perf.md`

`report.py ... > perf.md` (it already prints markdown) writes the tables it already builds, with an A | B | B vs A layout where both
models have a value:

| Section | Rows |
|---|---|
| Speed | s per decision (median, p90), load + warm-up, camera → decision (live, A only) |
| Resources | peak RAM, model file size, CPU %, max °C |
| Power | idle W, inference W, J per decision |
| Accuracy | live per scene and per question; 8,590-state test set; Board = PC agreement |
| CV pipeline | detection accuracy per scene; board vs PC state agreement (fidelity) |

A Sources block at the top lists every input file and its row count. Missing inputs leave a "not run" line
instead of failing.

## Components

- `live_bench/render_demo.py` (new, Mac): `render_demo.py RUN_DIR [--replay DIR ...] [--out DIR]`.
  Pillow draws frames (system SF/Helvetica and Menlo fonts), cv2 reads clips, frames are piped to
  `ffmpeg` (rawvideo → H.264). Model names come from each replay's `meta.json`.
- `live_bench/report.py`: sources list, "not run" stubs, B vs A table, `--selftest`.
- `live_bench/live_bench.py`: add `track_boxes` to each `ticks.jsonl` row; `FORMATS.md` documents it.
- `.gitignore`: add `live_bench/demo/`.

## Edge cases

- B's replay missing, or missing a tick: B's row shows "—", and the tag is based on A alone.
- A capture with no clip file: skipped, with a warning; `full.mp4` goes on without it.
- A clip shorter than 3 s: it plays as it is.
- Boxes exist only for the 5 tracked frames (clip indices `int((i + 0.5) * n / 5)`, as in `subsample`): each
  clip frame shows the boxes from the nearest tracked frame, so they move in steps about every 0.6 s. A row
  without `track_boxes` (older runs) uses `boxes` for every frame.

## Check

`render_demo.py --selftest`: builds a synthetic run (2 captures, a generated clip, A and B replays),
renders it, asserts the frame count of one capture MP4 (~6 s × 30 fps ± 2), that the GIF exists and is
≤ 4 MB, and the filename tags (`both-right` and `B-only`).
