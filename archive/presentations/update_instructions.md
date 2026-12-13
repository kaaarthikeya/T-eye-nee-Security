# Agent instructions: bring the final presentation up to date

You are updating the team's final presentation with all project progress made since the deck was last
edited (Dec 6, before the board benchmark). **Put in everything relevant, more than fits.** The
person will cut it down. Over-including is the goal; leaving a result out is the failure.

## Files

| | Path |
|---|---|
| Deck to start from (newest, teammates' v1, 28 slides) | `archive/presentations/revision_1.pptx` |
| **Write the result to** | `archive/presentations/revision_2.pptx` (new file; never overwrite v1 or the older `archive/presentations/initial.pptx`) |

## Read these first, in this order

All paths from the repo root. Read them fully before touching the deck. Per `~/AGENTS.md`, read a
PDF/PPTX through `markitdown <file> -o /tmp/<name>.md`, then read the `.md`.

1. [`REPORT.md`](../../REPORT.md): **the main results document.** It has one section per slide, every
   number with its source, and the chart and GIF list.
2. [`README.md`](../../README.md): project summary, repo layout, where models live.
3. [`paper/main_V2.tex`](../../paper/main_V2.tex) (or `main_V2.pdf`): the filled final paper. It has the
   same numbers in paper form, plus ablation tables (compression stages, FFN vs layer pruning, 5 vs all
   tracked frames) and the limitations text.
4. [`paper/main_V2.tex`](../../paper/main_V2.tex): the teammates' pruning + quantization
   study (slides 19–24 come from it).
5. [`docs/architecture.md`](../../docs/architecture.md): current pipeline, the Nov pipeline, method A/B designs.
6. [`tracker_training/README.md`](../../tracker_training/README.md): how the 195,623 training states were
   made, per-class counts, data caveats.
7. [`archive/training/training_plan.md`](../../archive/training/training_plan.md):
   the training plan.
8. `tracker_training/tracker_handoff/tracker-dec02_handoff/tracker-dec02/handoff/REPORT.md`: the
   trained model's test report (per-question tables, baselines, confusion counts).
9. [`tracker_training/compression/README.md`](../../tracker_training/compression/README.md): which code made
   model B; dynamic INT8 failed.
10. [`experiments/caption_training/README.md`](../../experiments/caption_training/README.md): the V1 (UCA caption) model and its known label issue.
11. [`benchmark/RUNBOOK.md`](../../benchmark/RUNBOOK.md) and [`benchmark/FORMATS.md`](../../benchmark/FORMATS.md):
    how the board benchmark was run (scenes, protocol) and what each logged field means.
12. [`archive/training/model_handoff.md`](../training/model_handoff.md): model facts (size, SHA, input format,
    calibration caveat).
13. [`docs/youtube_demo_guide.md`](../../docs/youtube_demo_guide.md): demo video assets and what each shows.

Raw numbers, if you need to recompute or check: `benchmark/results/20261206T193845Z_live_A_t4/`
(live), `benchmark/results/20261206T222854Z_replay_A_t4/` and `20261206T225119Z_replay_B_t4/` (replays),
`benchmark/results/20261122T*_policy_scenes/` (Nov V1 benchmark), and
`benchmark/results/pc/B_test_metrics.json`.
`python3 benchmark/report.py` regenerates every table (RUNBOOK §6).

## Media to place (all in `docs/media/`, all in git)

| File | Content | Suggested slide |
|---|---|---|
| `pipeline_frame_walking.jpg` | one live capture: box, text state, A and B answers, all correct | title / overview / architecture |
| `pipeline_frame_scuffle.jpg` | scuffle capture answered "normal" (wrong) | limitations / demo |
| `chart_a_vs_b.png` | A vs B: s/decision, peak RAM, file MB, load + warm-up | final benchmarks |
| `chart_latency.png` | camera → decision breakdown (capture 3.0 / track 3.2 / model 9.4 s) | final benchmarks |
| `chart_accuracy_by_scene.png` | live accuracy per scene vs always-"normal" | live results |
| `chart_models_over_time.png` | s/decision: base Laya, UCA V1, A, B | V1 → final comparison |
| `chart_threads.png` | Nov thread scaling 1/2/4 | V1 benchmarks |
| `demo_1_empty.gif` … `demo_4_running.gif` | normal scenes, both models right | System Demonstration |
| `demo_5_grab_bag_pickup.gif`, `demo_6_grab_bag_carry.gif`, `demo_7_scuffle_missed.gif`, `demo_8_scuffle_flagged.gif` | failure cases | Demo 2 / limitations |
| `benchmark/demo/20261206T193845Z_live_A_t4/highlights.mp4` (local, 65 s) | the 8 picked captures with scene cards | embed or link on a demo slide |

GIFs are 2–2.8 MB each. Inserted with python-pptx they appear as pictures (PowerPoint animates GIFs in
slideshow mode). If a video is embedded, say so in the final summary: it makes the file ~14 MB bigger.

## Ground rules

- **No invented numbers.** Every number you add must appear in one of the files above. If two sources
  disagree, show both with their sources and flag it in the speaker notes; don't pick one silently.
  If something was not measured (energy, an autoregressive LLM baseline, model B live on the board),
  write "not measured" rather than leaving a blank or guessing.
- **Mark what you add.** Start the speaker notes of every slide you add or change with
  `[UPDATED <date>: <one line on what changed>]` or `[ADDED <date>: cut if not needed]`, then a
  `Sources:` line listing the files the numbers came from. Then write real speaker notes: what to say,
  2–5 sentences.
- **Keep the template's look.** Reuse the deck's existing layouts, fonts, colours, header band
  ("02 • FINAL ARCHITECTURE" style kicker + title) and footer. Copy an existing slide's structure for
  new slides rather than inventing a style. Tables: same style as slides 5 and 20.
- **Overflow is fine; overlap is not.** Too much content for a slide → split it into two slides (mark the
  second ADDED). Don't shrink text below ~12 pt to cram.
- Fix stale speaker notes: slides 6, 7, 8, 18 and 25 carry a copy of the V1 "INITIAL PERFORMANCE" note,
  and slide 5 carries the V1 fine-tuning note. Replace them with notes for the slide's actual content.
- Footer page numbers are out of sync (slide 25 shows "19", 26 shows "20", …). Renumber the footers to
  the real slide order at the end.

## Tooling

```sh
.venv/bin/pip install python-pptx        # not installed yet
markitdown archive/presentations/revision_2.pptx -o /tmp/v2.md   # check text after each pass
```

Check visually: export to PDF with PowerPoint, rasterize, and look at every slide you touched.

```sh
osascript -e 'tell application "Microsoft PowerPoint"
  open POSIX file "'$PWD'/archive/presentations/revision_2.pptx"
  save active presentation in POSIX file "/tmp/v2.pdf" as save as PDF
  close active presentation saving no
end tell'
pdftoppm -r 60 -png /tmp/v2.pdf /tmp/v2
```

If the AppleScript export fails, say so and ask the user to export the PDF; don't skip the visual check.

## Slide-by-slide plan for the v1 deck

Slide numbers are v1's. Facts below are a starting checklist taken from `REPORT.md`; confirm each one
against its source while you work.

| # | Now | Do |
|---|---|---|
| 1 | Title | Optionally add `pipeline_frame_walking.jpg` as the visual. |
| 2 | Project overview. Says "quantized for the 4 GB target", "Evaluated on held-out data"; notes say integrated operation is pending | Update: the integrated camera → YOLO11n + ByteTrack → text state → Laya pipeline **ran live on the board** (Dec 6, 48 captures). Final model = 75% FFN-pruned + weight-only INT8 (B). Add headline numbers: 7.1 s/decision, 1.23 GB peak RAM, 264 MB file, test F1 0.9998, board = PC 90/90. Use case text: the live test was an indoor room with 6 acted scenes; keep "home security" only if the team wants it, and note the test setting. Rewrite the notes (integration is no longer pending). |
| 3 | V1 baseline (Pin's numbers: ~5.29 s/decision, 716 MB) | Keep as is. **Add** (row or new slide) the Nov 22 live board benchmark from `REPORT.md` §8: base Laya INT8 16.5 s vs UCA 7.8 s per decision at 4 threads, live accuracy 46% vs 62%, camera → decision 17.0 / 8.4 s, RAM per model 710 / 701 MB, load + warm-up 29.5 / 18.8 s. Flag in the notes that 5.29 s (slide 3) and 7.8 s (Nov 22) are different runs with different inputs. Both stay, with sources. |
| 4 | Final architecture. Step 6 says "QInt8 exported"; footnote "dynamic QInt8 export was tested on the host; UNO Q validation remains pending" | **Wrong now.** Step 6 → "FFN pruned 75% + retrained + weight-only INT8". Footnote → "Model, steps 5–6: pruned + INT8 model validated on the UNO Q: 0/90 differences from PC; 7.1 s per decision." Subtitle → "Tracker states trained Laya; compressed model runs on the UNO Q." Optionally add the 7th step "Run on UNO Q" or the pipeline frame. |
| 5 | Held-out results for A (correct) | Keep. Add a row for **B** (pruned INT8 ONNX, full 8,590 states, run on a Mac CPU): macro-F1 0.9998, 0/424 emergencies missed, 1/8,166 false alarms, 2/25,770 flips vs A. Fix the garbled footnote ("tracker-state Laya scored 0.2833 for base Laya…" → base Laya 0.2833, lookup 0.9455, ours 0.9996). Replace the notes (currently V1's). |
| 6 | "INT8 Output Comparison", dynamic QInt8, table half empty | Retitle to the **deployed** model: "Compressed model (B) vs FP32 (A), full held-out set". Fill: states 8,590, decisions 25,770; flips per question: emergency 0, expected activity 2, employee 0; mean abs ΔP(yes) per question (in `B_test_metrics.json`). Key point: B's 2 flips are where A was wrong, so B is 100% on expected activity. What is quantized: all large 2-D weight matrices INT8 with per-row scale; scorer + act head FP32 (pq report §Quantization). Note that dynamic QInt8 (what the slide described) **failed**: macro-F1 0.4261, 20/25 emergencies missed on 500 states. |
| 7 | "Ablation Studies", empty | Fill from the paper §Ablation (and split over 2–3 slides if needed): **A. compression stages** (FP32 → prune 25% → retrain → dynamic INT8 fails / weight-only INT8 passes, with F1 and emergency misses, plus board speed/RAM of A vs B); **B. FFN width vs layer dropping** (paper Table, pq report sweep); **C. 5 tracked frames on the board vs all frames on PC** (fidelity: 29% identical strings; people 92%, close 98%, motion 67%, speeds 65%, objects 46%). Also **D. fine-tuning on tracker states vs base Laya** (0.2833 → 0.9996) and **E. 1/2/4 threads** (`chart_threads.png`, 3.6× at 4 threads). |
| 8 | "System Demonstration", empty | Pipeline frame + the four normal-scene GIFs (2×2 grid) + one line per GIF. Explain the overlay: box = tracker, right panel = text state, bottom rows = A and B answers with P(yes), ✓/✗ vs expected. Link/embed `highlights.mp4`. Scenes and expected answers: RUNBOOK §2 table. |
| 9–11 | Section dividers | Keep. |
| 12–15 | V1 detail slides | Keep. On 15, "Still unmeasured: accuracy • calibration • p50/p95 • model file size • peak RAM": add a note or callout that these are now measured for the final model (slide 18). |
| 16 | "V1 Limitations That Shaped the Final Design", body empty | Fill: (1) V1 trained on human captions but the board writes CV text → train on tracker states (C1 in the paper); (2) UCA labels left "emergency" blank for falls, so V1 never said emergency, even for a person lying still (emergency P ≈ 0.00–0.01; `experiments/caption_training/README.md`); (3) wording sensitivity: "no one for 18 minutes" → 0.99 vs "20 minutes" → 0.58; (4) the lying rule (box width > 1.3 × height) caught rolling on the floor in only 33% of captures; (3) and (4) are in `REPORT.md` §8; (5) context diagnostic 8/14 (57.1%) from the existing notes. Each point → the design response. |
| 17 | Section divider | Keep. |
| 18 | "Final Benchmarks", empty | **Main new slide; split into 2–3.** (a) `chart_a_vs_b.png` + the A vs B table from `REPORT.md` §4 (median/p90 s, file, peak RSS, load, warm-up, CPU %, max °C). (b) `chart_latency.png` + the stage table from §3 (mean/p50/p95 for capture, track, model, camera → decision); estimate for B live ≈ 12 s, **marked as an estimate**. (c) Board = PC: 0/90 for A and B, max \|ΔP\| ≤ 0.0001. Energy: not measured (no meter, no sensor on the board). |
| 19–23 | Pruning + quantization (teammates) | Keep. On 23, the last "Why" bullet ("file is smaller but not faster or lighter in memory") is contradicted by the board: B vs A is 0.55× time and 0.57× peak RAM. Add the board result and the caveat that pruned FP32 was never run on the board, so the gain can't be split between pruning and INT8. Mark the change. |
| 24 | "Result, deliverable and caveats" | Replace the placeholders. File size: **264.2 MB** (`benchmark/results/20261206T225119Z_replay_B_t4/meta.json`, `size_mb`; 277,004,018 bytes). Emergency misses: **0/424 on the full 8,590-state test set** (score_onnx run on the real ONNX file, Mac CPU), not just 0/10. Caveat "Latency was not demonstrated … sasha will produce this result. It will be added" → the board numbers (7.05 s median, 12.07 s p90, 1,228 MB peak RSS, 14.2 s load). Caveat "full test set was run on PyTorch FP32 only" → no longer true for B. |
| 25 | "Demo 2", empty | Failure cases: the four failure GIFs + `chart_accuracy_by_scene.png`. **Required message:** both models answered "normal" on 47 of 48 captures. 106/144 correct vs 104/144 for always answering "normal". Only capture 48 (scuffle) got "needs an employee". Reason: the text state turns a scuffle or a bag grab into "people moving, close together", which matches normal training states. Detection per scene (people count right: 8/8, 5/8, 5/8, 4/8, 3/8, 6/8; running never read as "moving fast"). |
| 26 | Timeline: M4 "UNO Q validation" PENDING | M4 → COMPLETE. Fix M3's "Dynamic QInt8 ONNX export" → "FFN pruning + weight-only INT8". M4 items: final-model latency measured, peak RAM logged, live demonstration recorded (Dec 6). "Next evidence" → next steps (§ below). Dates: live session 2026-12-06, replays 2026-12-06, Nov benchmark 2026-11-22, tracker training 2026-12-02. |
| 27 | Scope update | Completed: integrated pipeline live on the UNO Q, A and B on the board, demo video. Pending → the real open items: per-window human labels, a state that can describe actions (pose), B live, energy, an LLM baseline. |
| 28 | Risk register | Fill the "Closure evidence" with what was measured. Latency: camera → decision p50 16.0 s / p95 19.8 s (A live), B model 7.1 s. Memory: A 2.15 GB, B 1.23 GB, full pipeline with A 2.32 GB of 3.6 GB. Integration: board = PC 90/90; board vs PC state fidelity 29% identical. Decision errors: test F1 0.9998, but live = always-normal baseline + 2. Demo: recorded. Say per risk whether it is closed, partly closed or open. Don't call a risk closed beyond what the numbers show. |

## New slides to add (mark each `[ADDED]`)

Place them where they fit the story, and the person will drop what they don't want:

1. **Training data**: 195,623 states from 1,374 UCF-Crime videos (84,332 anomaly / 111,291 normal),
   per-class table, example state string, data caveats (53% of anomaly states share text with another
   class; 30% of normal states have no people). Source: `tracker_training/README.md`.
2. **The board benchmark protocol**: record once with A, replay 78 states per model; the 6 scenes ×
   4 captures × 2 rounds with expected answers (RUNBOOK §2). Why replay: one model in RAM at a time,
   same input for A and B.
3. **Model A vs B in one table**: `REPORT.md` §2 headline table as is.
4. **Speed across all models**: `chart_models_over_time.png` (16.5 → 7.8 → 12.8 → 7.1 s), with the note
   that the Nov models used prose input, so only speed compares.
5. **Live accuracy detail**: the per-scene table from `REPORT.md` §5 and the always-normal comparison.
6. **Perception on the board**: detection per scene + fidelity table (`REPORT.md` §6).
7. **Limitations**: `REPORT.md` §9 / paper Discussion. Drafted labels, random split over overlapping windows,
   one session with two actors, the text state can't see actions, B not run live, no energy, no LLM baseline.
8. **Next steps**: per-window human labels; pose keypoints (YOLO11n-pose) so actions become text
   (`docs/architecture.md` "Candidate changes"); run B live; measure energy with a USB meter; an
   autoregressive baseline on the same states.
9. **Demo video**: link or QR to the YouTube upload once it exists (placeholder text "link TBD" is fine;
   say so in the summary).

## Key numbers (check against the sources, don't copy blindly)

| Item | Value | Source |
|---|---|---|
| A: FP32 ONNX, 421M params | file 1,608 MB, median 12.79 s / p90 24.09 s, peak RSS 2,150 MB, load 26.1 s + warm-up 16.9 s, max 56.5 °C | replay A `meta.json`, `replay.jsonl`; REPORT §4 |
| B: 75% FFN pruned + weight-only INT8, 252M params | 264 MB, median 7.05 s / p90 12.07 s, peak 1,228 MB, load 14.2 s + warm-up 6.9 s, max 60.9 °C | replay B; REPORT §4 |
| Test set (8,590 states) | A 0.9996, B 0.9998 macro-F1; 0/424 missed for both; 1/8,166 false alarm for both; B 2/25,770 flips; A's ONNX file 0/25,770 flips vs PyTorch | handoff REPORT.md, `B_test_metrics.json`, `tracker-dec02/fp32_onnx_test_metrics.json` |
| Baselines | base Laya 0.2833 (330/424 missed), lookup rule 0.9455, majority class 0.4683 | pq report Table 3 |
| Board = PC | 0/90 for A and B | REPORT §5 |
| Live, model A | camera → decision p50 16.0 s, p95 19.8 s; capture 3.0, track 3.2, model 9.4 s (p50) | REPORT §3 |
| Live accuracy | 106/144 for A and B (identical answers); always-normal 104/144 | REPORT §5 |
| Fidelity | 29% identical; people 92, close 98, motion 67, speeds 65, objects 46% | REPORT §6 |
| Nov 22 V1 | base 16.5 s, UCA 7.8 s, 46% / 62% live; 1 → 4 threads 3.6× | REPORT §8 |

## Finish

1. Render every changed or added slide and look at it: no overlap, no text off-slide, tables readable,
   GIFs placed.
2. `markitdown` the v2 deck and grep for leftovers: `pending`, `PENDING`, `QInt8`, `dynamic`,
   `expected 250-300`, `It will be added`, `Not supplied`, `TBD`. Fix each, or keep it with a reason.
3. Report to the user: the output path; a list of changed and added slides, one line each; every
   flagged conflict between sources; everything you couldn't fill and why; file size of the v2 deck.
