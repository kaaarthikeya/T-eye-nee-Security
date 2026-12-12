# Making the YouTube demo video

Target: a **~3 min** video, 1080p, unlisted link for the course. Everything it needs already exists.
Numbers in the script come from [`REPORT.md`](../REPORT.md).

## What you have

| Asset | Path | Length |
|---|---|---|
| Highlights: title card + 8 picked captures with scene cards | `live_bench/demo/20261206T193845Z_live_A_t4/highlights.mp4` | 65 s |
| Full session: all 48 captures, 2 rounds × 6 scenes | `live_bench/demo/20261206T193845Z_live_A_t4/full.mp4` | 5 m 39 s |
| One clip per capture (MP4 + GIF; tag in the name: `both-right` / `both-wrong`) | `live_bench/demo/20261206T193845Z_live_A_t4/captures/` | ~6.5 s each |
| Charts | `docs/media/chart_*.png` | |
| Stills with answers (thumbnail, pipeline shot) | `docs/media/pipeline_frame_walking.jpg`, `pipeline_frame_scuffle.jpg` | |

`live_bench/demo/` is not in git. If it's gone, rebuild it (Mac, ~10 min):

```sh
L=live_bench/results/20261206T193845Z_live_A_t4
.venv/bin/python live_bench/render_demo.py $L --replay live_bench/results/20261206T225119Z_replay_B_t4
```

The capture clips it reads (`$L/clips/`) are also local only. Back them up with the demo folder.

## Recommended cut (~3 min)

| # | Time | Picture | Narration (say it in your own words) |
|---|---|---|---|
| 1 | 0:00–0:15 | `pipeline_frame_walking.jpg`, or you holding the UNO Q + webcam (phone video) | "This is an Arduino UNO Q with a webcam. It watches a room and answers three questions every few seconds: is this an emergency, is this expected activity, does someone need to step in. Everything runs on the board: no cloud, no GPU." |
| 2 | 0:15–0:40 | `pipeline_frame_walking.jpg` (zoom on the right panel, then the answer bar) | "It records 3 seconds, YOLO and a tracker find people and objects, and our code writes what happened as one line of text. Laya, a non-autoregressive model, answers all three questions in one forward pass. No text generation and nothing to parse." |
| 3 | 0:40–1:25 | `highlights.mp4`, first half (empty → walking → standing → running) | "Normal scenes: empty room, walking, standing, running. Rows A and B are the full model and our compressed one. They agree on every answer." |
| 4 | 1:25–2:00 | `highlights.mp4`, second half (bag, scuffle) | "Now the hard ones. Picking up someone's bag and a scuffle. The model says 'normal'. To the tracker, a scuffle is two people close together and moving, and that looks like many normal training clips. Only this last capture got flagged as needing an employee." |
| 5 | 2:00–2:30 | `chart_a_vs_b.png`, then `chart_latency.png` | "Compression: we pruned 75% of the feed-forward layers and stored weights in 8 bits. 6× smaller file, 1.8× faster, 43% less RAM, and the same answers: 0.9998 F1 on 8,590 test states, and the board matches the PC on 90 of 90 answers. Camera to decision is 16 seconds; the model is 60% of that." |
| 6 | 2:30–2:50 | `chart_accuracy_by_scene.png` | "Live, both models score 74%, but an always-'normal' guess scores 72%. The bottleneck now is what the text state can describe, not the model." |
| 7 | 2:50–3:00 | end card: names, course, repo link | "ECE 690D, UMass Amherst." |

Shorter option (~70 s): upload `highlights.mp4` as is, with a voice-over of rows 2–4 and 6.
Longer option: use `full.mp4` for rows 3–4. It's long but shows that nothing was cherry-picked. Link it in
the description either way.

## Editing in iMovie (Mac)

1. New Movie → import `highlights.mp4`, the two JPGs and the PNG charts.
2. Drag them onto the timeline in the order above. Set stills to the durations in the table (click → clock icon).
3. Stills: Crop → **Fit** (charts are wide; Fit keeps them whole on a black or white band). Ken Burns zoom on
   the pipeline still for row 2.
4. Split `highlights.mp4` after the running clip (⌘B at the playhead) to put the "hard ones" line between halves.
5. Voice-over: Window → Record Voiceover (mic icon below the viewer). Record each row separately, then slide clips to match.
6. Titles: use the "Lower Third" style for the scene names only if the scene cards aren't on screen.
7. Share → File → 1080p, Quality High → `demo.mp4`.

### Or edit the cut as text

`live_bench/cut.json` lists every segment in order (cards with their text, clips with trims and holds, stills).
Edit it, then `.venv/bin/python live_bench/cut.py` rebuilds `yt/demo.mp4` in under a minute. Format: the docstring
of `live_bench/cut.py`.

### Or with ffmpeg only (no voice-over)

Charts to 1920×1080 video clips (white background, 6 s each), then join them after the highlights
(silent video; add music or voice in any editor):

```sh
D=live_bench/demo/20261206T193845Z_live_A_t4; mkdir -p $D/yt
for c in a_vs_b latency accuracy_by_scene; do
  ffmpeg -y -loop 1 -t 6 -i docs/media/chart_$c.png \
    -vf "scale=1800:-2,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:white,fps=30,format=yuv420p" -c:v libx264 $D/yt/$c.mp4
done
printf "file '%s'\n" "$PWD/$D/highlights.mp4" "$PWD/$D/yt/a_vs_b.mp4" "$PWD/$D/yt/latency.mp4" \
  "$PWD/$D/yt/accuracy_by_scene.mp4" > $D/yt/list.txt
ffmpeg -y -f concat -safe 0 -i $D/yt/list.txt -c:v libx264 -pix_fmt yuv420p -movflags +faststart $D/yt/demo.mp4
```

## Upload

- **Visibility: Unlisted.** The footage shows two people in a home. Get both people's OK before
  making it public.
- **Title:** `On-device security decisions with Laya on an Arduino UNO Q (ECE 690D)`
- **Thumbnail:** `docs/media/pipeline_frame_walking.jpg` (1920×1080, already the right size).
- **Description** (edit the chapter times to your cut):

```
A camera on an Arduino UNO Q (4-core ARM, no GPU) tracks people with YOLO11n + ByteTrack, writes what it
sees as one line of text, and a fine-tuned Laya model answers three yes/no questions in one forward pass.
A = full model (FP32, 1.6 GB). B = 75% FFN-pruned, INT8 weights (264 MB): 1.8x faster, same answers.
Footage: 3 s board captures, shown with the tracker boxes, the text state and both models' answers.

0:00 The setup
0:15 How it works
0:40 Normal scenes
1:25 Bag grab and scuffle (where it fails)
2:00 Compression results
2:30 Live accuracy

ECE 690D, UMass Amherst.
```

- Check after upload: 1080p plays (processing takes a few minutes), captions auto-generated, link works
  logged out.
