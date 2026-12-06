# Demo Videos and Performance Log Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn one live board run plus the A and B replays into per-capture MP4s/GIFs, a YouTube cut and a markdown performance log.

**Architecture:** `live_bench.py` additionally saves per-tracked-frame boxes. A new Mac script, `render_demo.py`, draws 1920×1080 frames with Pillow and pipes them to ffmpeg. `report.py`, which already prints markdown tables, gains a B-vs-A table, source lines and "not run" stubs; `perf.md` is its stdout redirected.

**Tech Stack:** Python 3 in the repo's `.venv` (opencv 5.1, Pillow 13, numpy), ffmpeg 9 with libx264 (Homebrew), macOS system fonts.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-12-06-demo-videos-design.md`. Formats: `live_bench/FORMATS.md`.
- Questions, always this order: `is_emergency`, `is_expected_activity`, `requires_employee_intervention`. P(yes) `>= 0.5` counts as yes.
- Output dir `live_bench/demo/<live run>/`, not tracked by git.
- Capture filename: `NNNN_<scene>_r<round>-<k>__<tag>.mp4` / `.gif`; tag ∈ `both-right`, `A-only`, `B-only`, `both-wrong`; with one model: `<name>-right` / `<name>-wrong`.
- Capture clip: 1920×1080, 30 fps: clip (~3 s) → thinking card 1 s → answers 2 s. GIF: 960 px wide, 10 fps, ≤ 4 MB target.
- Colours (from `view.html`): background `#0e1014`, panel `#171a20`, text `#e6e8eb`, muted `#8a919b`, boxes `#f5a524`, right `#3ecf8e`, wrong `#ff5c5c`.
- No performance slides in `full.mp4`. No PNG charts. No auto-picking of captures.
- Board commands are run by the user in Terminal.app (Claude Code can't reach the board).
- One runnable check per script (`--selftest`), no test framework.

---

### Task 1: Save boxes for every tracked frame (blocks the live session)

**Files:**
- Modify: `live_bench/live_bench.py:300-305` (the `row = {...}` dict in `live_mode`)
- Modify: `live_bench/FORMATS.md` (ticks.jsonl row)
- Modify: `.gitignore`

**Interfaces:**
- Produces: `ticks.jsonl` rows gain `"track_boxes": [[box, ...] × track_frames]`, same box dicts as `"boxes"`, in tracked-frame order. Used by Task 2's `boxes_at`.

- [ ] **Step 1: Add the field.** In `live_mode`, change

```python
                   "ms": ms, "people": sum(b["cls"] == "person" for b in boxes), "boxes": boxes, "state": state,
```

to

```python
                   "ms": ms, "people": sum(b["cls"] == "person" for b in boxes), "boxes": boxes,
                   "track_boxes": [boxes_of(d) for d in dets], "state": state,
```

(`dets` is `clip_state`'s per-frame list, already computed; this runs after `ms` is fixed, so timings don't change.)

- [ ] **Step 2: Document it.** In `FORMATS.md`, after `"people": int, "boxes": [...same as VIEW...],` add `"track_boxes": [[...boxes...] per tracked frame],` and below the block: `` `track_boxes[i]` are the boxes of the i-th tracked frame (clip frame `int((i + 0.5) * n / k)`, see `clipstate.subsample`); `boxes` = `track_boxes[-1]`. ``

- [ ] **Step 3: Ignore demo output.** Append to `.gitignore`, after the live_bench block:

```
live_bench/demo/
```

(The `*.safetensors` lines added earlier this session stay.)

- [ ] **Step 4: Check.** Run: `.venv/bin/python -m py_compile live_bench/live_bench.py && grep -n track_boxes live_bench/live_bench.py live_bench/FORMATS.md`
Expected: no error; one hit in each file.

- [ ] **Step 5: Commit.**

```bash
git add live_bench/live_bench.py live_bench/FORMATS.md .gitignore
git commit -m "live_bench: save boxes of every tracked frame (track_boxes) for demo videos; ignore demo output and checkpoints"
```

- [ ] **Step 6: User copies it to the board** (Terminal.app, repo root):

```sh
scp live_bench/live_bench.py arduino@192.168.29.17:laya/live_bench/
```

---

### Task 2: `render_demo.py`: one MP4 + GIF per capture

**Files:**
- Create: `live_bench/render_demo.py`

**Interfaces:**
- Consumes: `ticks.jsonl` rows (FORMATS.md, plus `track_boxes` from Task 1, optional); live `meta.json` (`model.name`, `scenes`); replay dirs' `meta.json` (`model.name`, `model.size_mb`) and `replay.jsonl` rows with `id == "tick%04d"`, `source == "live"`.
- Produces: `load(run, replays) -> (meta, ticks, models, info)` with `models: {name: {tick:int: (answers:dict, model_ms:float)}}` (live model first) and `info: {name: model meta dict}`; `tag(tick, models) -> str`; `boxes_at(tick, j, n) -> list`; `frame(...) -> np.ndarray (H, W, 3) uint8 RGB`; `encode(frames_iter, path)`; `render_captures(run, ticks, scenes, models, out) -> [(tick, mp4)]`; `render(run: Path, replays: list[Path], out: Path)`. Task 3 extends `render`.

- [ ] **Step 1: Write the file with the self-test first, and `render` as a stub** so the test fails:

```python
"""Demo videos from a live run (Mac): an MP4 + GIF per capture, and full.mp4 for YouTube.

  .venv/bin/python live_bench/render_demo.py RUN_DIR [--replay DIR ...] [--out DIR]
  .venv/bin/python live_bench/render_demo.py --selftest

The live run's own model answers come from ticks.jsonl; each --replay adds another model's answers
for the same states (replay ids tick0001, ...). A replay of the live model itself is ignored.
Spec: docs/superpowers/specs/2026-12-06-demo-videos-design.md. Formats: FORMATS.md.
"""
import argparse, json, shutil, subprocess, sys, tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

QS = ("is_emergency", "is_expected_activity", "requires_employee_intervention")
QLABEL = {"is_emergency": "Emergency", "is_expected_activity": "Expected activity",
          "requires_employee_intervention": "Needs an employee"}
W, H, FPS = 1920, 1080, 30
CW = 1440                                    # clip area: 640x480 scaled 2.25x fills the height
THINK_S, HOLD_S, CARD_S = 1.0, 2.0, 2.5      # ponytail: fixed timings, tune here
BG, PANEL, TEXT, MUTED, BOX, OK, BAD = "#0e1014", "#171a20", "#e6e8eb", "#8a919b", "#f5a524", "#3ecf8e", "#ff5c5c"
HERE = Path(__file__).resolve().parent


def font(size, bold=False, mono=False):
    if mono:
        return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size)
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=1 if bold else 0)


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def render(run, replays, out):
    raise NotImplementedError


def selftest():
    tmp = Path(tempfile.mkdtemp())
    run, rb = tmp / "live", tmp / "replay_B"
    (run / "clips").mkdir(parents=True)
    rb.mkdir()
    vw = cv2.VideoWriter(str(run / "clips/0001.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (640, 480))
    for i in range(45):
        f = np.full((480, 640, 3), 40, np.uint8)
        cv2.rectangle(f, (10 + 10 * i, 100), (110 + 10 * i, 400), (200, 200, 200), -1)
        vw.write(f)
    vw.release()
    shutil.copy(run / "clips/0001.mp4", run / "clips/0002.mp4")
    exp = {q: q == "is_expected_activity" for q in QS}
    good = {q: (0.9 if exp[q] else 0.1) for q in QS}
    bad = dict(good, is_emergency=0.8)
    box = {"box": [.1, .2, .3, .9], "id": 1, "cls": "person", "label": "1 · person"}
    scene = {"name": "walking", "title": "Walking", "do": "One person walks back and forth.", "ticks": 2,
             "expected": exp}
    (run / "meta.json").write_text(json.dumps({"run_id": "live", "started_utc": "20261206T000000Z", "host": "test",
                                               "model": {"name": "A", "size_mb": 1608.0}, "scenes": [scene]}))
    ticks = [{"tick": k, "scene": "walking", "scene_tick": k, "round": 1, "expected": exp,
              "clip": f"clips/{k:04d}.mp4", "clip_fps": 15.0, "track_frames": 5,
              "ms": {"capture": 3000, "track": 3100, "model": 21800, "total": 28000},
              "boxes": [box], "track_boxes": [[box]] * 5, "answers": a,
              "state": "Window: 3s | People: 1 | track1: moving, left, centre | Objects: none | Motion: low"}
             for k, a in ((1, good), (2, bad))]
    (run / "ticks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in ticks))
    (rb / "meta.json").write_text(json.dumps({"model": {"name": "B", "size_mb": 1008.0}}))
    (rb / "replay.jsonl").write_text("".join(json.dumps({"id": f"tick{k:04d}", "source": "live", "answers": good,
                                                         "ms": 9000.0}) + "\n" for k in (1, 2)))
    assert boxes_at({"track_boxes": [[1], [2], [3], [4], [5]]}, 0, 45) == [1]
    assert boxes_at({"track_boxes": [[1], [2], [3], [4], [5]]}, 44, 45) == [5]
    assert boxes_at({"boxes": [9]}, 3, 45) == [9]
    out = tmp / "demo"
    render(run, [rb], out)
    caps = sorted((out / "captures").glob("*.mp4"))
    assert [p.stem for p in caps] == ["0001_walking_r1-1__both-right", "0002_walking_r1-2__B-only"], caps
    n = int(cv2.VideoCapture(str(caps[0])).get(cv2.CAP_PROP_FRAME_COUNT))
    assert abs(n - (45 * 2 + THINK_S * FPS + HOLD_S * FPS)) <= 2, n
    gif = caps[0].with_suffix(".gif")
    assert gif.exists() and gif.stat().st_size <= 4e6, gif
    print("selftest ok:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", type=Path, help="live run dir (ticks.jsonl, clips/)")
    ap.add_argument("--replay", type=Path, action="extend", nargs="+", default=[], help="replay run dirs")
    ap.add_argument("--out", type=Path, help="default: live_bench/demo/<run name>")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.run:
        ap.error("RUN_DIR is required")
    render(a.run, a.replay, a.out or HERE / "demo" / a.run.name)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it, expect failure.** Run: `.venv/bin/python live_bench/render_demo.py --selftest`
Expected: `NameError: name 'boxes_at' is not defined`.

- [ ] **Step 3: Implement.** Replace the `render` stub with:

```python
def load(run, replays):
    meta = json.loads((run / "meta.json").read_text())
    ticks = jsonl(run / "ticks.jsonl")
    live = (meta.get("model") or {}).get("name", "live")
    models = {live: {t["tick"]: (t["answers"], t["ms"]["model"]) for t in ticks}}
    info = {live: meta.get("model") or {}}
    for d in replays:
        m = json.loads((d / "meta.json").read_text()).get("model") or {}
        if m.get("name") in models:
            continue                      # the live model's own replay: its live answers are what happened
        models[m["name"]] = {int(r["id"][4:]): (r["answers"], r["ms"]) for r in jsonl(d / "replay.jsonl")
                             if r.get("source") == "live" and str(r.get("id", "")).startswith("tick")}
        info[m["name"]] = m
    return meta, ticks, models, info


def right(answers, expected):
    return all((answers[q] >= .5) == expected[q] for q in QS)


def tag(tick, models):
    if not tick.get("expected"):
        return "untagged"
    ok = {n: right(m[tick["tick"]][0], tick["expected"]) for n, m in models.items() if tick["tick"] in m}
    if len(ok) == 1:
        (n, v), = ok.items()
        return f"{n}-{'right' if v else 'wrong'}"
    good = [n for n, v in ok.items() if v]
    return "both-right" if len(good) == len(ok) else "both-wrong" if not good else f"{good[0]}-only"


def boxes_at(tick, j, n):
    """Boxes for clip frame j of n: from the nearest tracked frame (clipstate.subsample's indices)."""
    tb = tick.get("track_boxes")
    if not tb:
        return tick.get("boxes") or []
    k = len(tb)
    idx = [min(n - 1, int((i + 0.5) * n / k)) for i in range(k)] if k < n else list(range(k))
    return tb[min(range(k), key=lambda i: abs(idx[i] - j))]


def wrap(d, text, f, width):
    lines, line = [], ""
    for w in text.split():
        t = f"{line} {w}".strip()
        if line and d.textlength(t, font=f) > width:
            lines.append(line)
            t = w
        line = t
    return lines + ([line] if line else [])


def mark(d, x, y, ok, s=22):  # drawn ✓ / ✗: Helvetica Neue has no glyphs for them
    if ok:
        d.line([(x, y + s * .55), (x + s * .38, y + s * .9), (x + s, y + s * .1)], fill=OK, width=4)
    else:
        d.line([(x, y), (x + s, y + s)], fill=BAD, width=4)
        d.line([(x, y + s), (x + s, y)], fill=BAD, width=4)


def yn(v):
    return "yes" if v else "no"


def frame(img, tick, scene, models, boxes, reveal, think=False):
    """One RGB frame: clip + boxes + answer strip on the left, text state panel on the right."""
    im = Image.new("RGB", (W, H), BG)
    im.paste(Image.fromarray(cv2.cvtColor(cv2.resize(img, (CW, H)), cv2.COLOR_BGR2RGB)), (0, 0))
    d = ImageDraw.Draw(im, "RGBA")
    lf = font(26, bold=True)
    for b in boxes:
        x1, y1, x2, y2 = b["box"][0] * CW, b["box"][1] * H, b["box"][2] * CW, b["box"][3] * H
        d.rounded_rectangle((x1, y1, x2, y2), 8, outline=BOX, width=4)
        ly = y1 - 42 if y1 >= 42 else y1 + 4
        d.rounded_rectangle((x1, ly, x1 + d.textlength(b["label"], font=lf) + 20, ly + 38), 6, fill=BOX)
        d.text((x1 + 10, ly + 5), b["label"], font=lf, fill="#111")
    # answer strip along the bottom of the clip
    exp, rows, cw = tick.get("expected") or {}, list(models), (CW - 200) / 3
    top = H - 70 - 58 * len(rows)
    d.rectangle((0, top, CW, H), fill=(14, 16, 20, 225))
    hf, sf, af = font(28, bold=True), font(22), font(32, bold=True)
    for c, q in enumerate(QS):
        x = 200 + c * cw
        d.text((x, top + 14), QLABEL[q], font=hf, fill=TEXT)
        if q in exp:
            d.text((x + d.textlength(QLABEL[q], font=hf) + 12, top + 19), f"expected {yn(exp[q])}", font=sf, fill=MUTED)
    for r, name in enumerate(rows):
        y = top + 62 + r * 58
        d.text((40, y), name, font=af, fill=TEXT)
        got = models[name].get(tick["tick"])
        for c, q in enumerate(QS):
            x = 200 + c * cw
            if not reveal or not got:
                d.text((x, y), "—" if reveal else "…", font=af, fill=MUTED)
                continue
            p = got[0][q]
            d.text((x, y), yn(p >= .5), font=af, fill=TEXT)
            d.text((x + 70, y + 8), f"{p:.2f}", font=sf, fill=MUTED)
            if q in exp:
                mark(d, x + 140, y + 6, (p >= .5) == exp[q])
    # thinking card over the clip
    if think:
        lines = [f"{n}  {m[tick['tick']][1] / 1000:.1f} s" for n, m in models.items() if tick["tick"] in m]
        bf, tf = font(44, bold=True), font(36)
        bw, bh = 640, 110 + 52 * len(lines)
        x0, y0 = (CW - bw) / 2, (top - bh) / 2
        d.rounded_rectangle((x0, y0, x0 + bw, y0 + bh), 16, fill=(23, 26, 32, 240))
        d.text((x0 + 40, y0 + 30), "Deciding on the board…", font=bf, fill=TEXT)
        for i, s in enumerate(lines):
            d.text((x0 + 40, y0 + 100 + i * 52), s, font=tf, fill=BOX)
    # side panel: scene + the text state the tracker produced
    d.rectangle((CW, 0, W, H), fill=PANEL)
    x, pw, y = CW + 36, W - CW - 72, 40
    if scene:
        d.text((x, y), scene["title"], font=font(40, bold=True), fill=TEXT)
        y += 56
    d.text((x, y), f"Round {tick.get('round', 1)} · capture {tick.get('scene_tick', tick['tick'])}"
                   + (f"/{scene['ticks']}" if scene else ""), font=font(26), fill=MUTED)
    y += 70
    d.text((x, y), "Text state from the tracker", font=font(26, bold=True), fill=MUTED)
    y += 46
    mf = font(24, mono=True)
    for part in tick["state"].split(" | "):
        for line in wrap(d, part, mf, pw):
            d.text((x, y), line, font=mf, fill=TEXT)
            y += 34
        y += 10
    ms = tick.get("ms") or {}
    if ms.get("capture") is not None:
        d.text((x, H - 60), f"capture {ms['capture'] / 1000:.1f} s · tracking {ms['track'] / 1000:.1f} s",
               font=font(22), fill=MUTED)
    return np.asarray(im)


def encode(frames, path):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit(f"ffmpeg failed writing {path}")


def gif(mp4):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf",
                    "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", str(mp4.with_suffix(".gif"))],
                   check=True)


def read_clip(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def capture_frames(clip, tick, scene, models):
    rep, n = max(1, round(FPS / (tick.get("clip_fps") or 15))), len(clip)
    for j, img in enumerate(clip):
        fr = frame(img, tick, scene, models, boxes_at(tick, j, n), reveal=False)
        for _ in range(rep):
            yield fr
    last = boxes_at(tick, n - 1, n)
    yield from [frame(clip[-1], tick, scene, models, last, reveal=False, think=True)] * round(THINK_S * FPS)
    yield from [frame(clip[-1], tick, scene, models, last, reveal=True)] * round(HOLD_S * FPS)


def render_captures(run, ticks, scenes, models, out):
    """Write captures/*.mp4 + .gif; return [(tick, mp4 path)] in tick order."""
    shutil.rmtree(out / "captures", ignore_errors=True)   # tags change when a replay is added
    (out / "captures").mkdir(parents=True)
    done = []
    for t in ticks:
        clip = read_clip(run / t["clip"]) if t.get("clip") else []
        if not clip:
            print(f"tick {t['tick']}: no clip, skipped", file=sys.stderr)
            continue
        name = f"{t['tick']:04d}_{t.get('scene') or 'capture'}_r{t.get('round', 1)}-{t.get('scene_tick', 1)}__{tag(t, models)}"
        mp4 = out / "captures" / f"{name}.mp4"
        encode(capture_frames(clip, t, scenes.get(t.get("scene")), models), mp4)
        gif(mp4)
        print(mp4.name, flush=True)
        done.append((t, mp4))
    return done


def render(run, replays, out):
    run, out = Path(run), Path(out)
    meta, ticks, models, info = load(run, [Path(r) for r in replays])
    scenes = {s["name"]: s for s in meta.get("scenes") or []}
    render_captures(run, ticks, scenes, models, out)
```

- [ ] **Step 4: Run the self-test.** Run: `.venv/bin/python live_bench/render_demo.py --selftest`
Expected: two capture names printed, then `selftest ok: /var/.../demo`. Open one MP4 and GIF from that folder (`open <path>`) and look: boxes follow the rectangle, strip shows `…` then answers with ✓/✗, the thinking card shows `A 21.8 s` and `B 9.0 s`, the panel shows the state one field per line.

- [ ] **Step 5: Commit.**

```bash
git add live_bench/render_demo.py
git commit -m "Add render_demo.py: per-capture demo MP4 + GIF with boxes, text state and both models' answers"
```

---

### Task 3: Title and scene cards, `full.mp4`

**Files:**
- Modify: `live_bench/render_demo.py` (add `card`, `still`, `title_card`, `scene_card`; extend `render`; extend `selftest`)

**Interfaces:**
- Consumes: `encode`, `render_captures`, `load`, `info`, `font`, `wrap`, `yn` from Task 2.
- Produces: `out/full.mp4`, `out/cards/*.mp4`.

- [ ] **Step 1: Extend the self-test (failing).** At the end of `selftest()`, before the `print`, add:

```python
    full = out / "full.mp4"
    assert full.exists(), full
    secs = cv2.VideoCapture(str(full)).get(cv2.CAP_PROP_FRAME_COUNT) / FPS
    want = 2 * CARD_S + 2 * (3 + THINK_S + HOLD_S)          # title + 1 scene card + 2 captures
    assert abs(secs - want) < 0.5, (secs, want)
```

Run: `.venv/bin/python live_bench/render_demo.py --selftest`
Expected: `AssertionError: .../full.mp4`.

- [ ] **Step 2: Implement.** Add above `render`:

```python
def card(lines):
    """A text card: lines of (text, size, bold, colour), centred block, left-aligned."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    x, wrapped = 200, []
    for text, size, bold, colour in lines:
        f = font(size, bold)
        wrapped += [(l, f, colour, size) for l in wrap(d, text, f, W - 2 * x)] + [("", f, colour, size // 2)]
    y = (H - sum(int(s * 1.35) for *_, s in wrapped)) / 2
    for text, f, colour, size in wrapped:
        d.text((x, y), text, font=f, fill=colour)
        y += int(size * 1.35)
    return np.asarray(im)


def still(img, seconds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    encode([img] * round(seconds * FPS), path)
    return path


def title_card(meta, info):
    models = " · ".join(f"{n} ({m['size_mb']:.0f} MB)" if m.get("size_mb") else n for n, m in info.items())
    day = meta.get("started_utc", "")[:8]
    return card([("Laya on the Arduino UNO Q", 72, True, TEXT),
                 ("Camera → YOLO11n tracker → one line of text → a language model answers three yes/no "
                  "questions: emergency? expected activity? needs an employee?", 36, False, TEXT),
                 (f"Models: {models}", 32, False, BOX),
                 (f"Live run {day[:4]}-{day[4:6]}-{day[6:]} · board {meta.get('host', '')} · "
                  "everything runs on the board's CPU", 28, False, MUTED)])


def scene_card(scene, rnd, idx, total):
    exp = scene.get("expected") or {}
    return card([(f"Round {rnd} · scene {idx} of {total}", 30, False, MUTED),
                 (scene["title"], 80, True, TEXT),
                 (scene["do"], 36, False, TEXT),
                 ("Expected:  " + "   ".join(f"{QLABEL[q]} {yn(exp[q])}" for q in QS if q in exp), 32, False, BOX)])
```

Replace `render` with:

```python
def render(run, replays, out):
    run, out = Path(run), Path(out)
    meta, ticks, models, info = load(run, [Path(r) for r in replays])
    order = [s["name"] for s in meta.get("scenes") or []]
    scenes = {s["name"]: s for s in meta.get("scenes") or []}
    done = render_captures(run, ticks, scenes, models, out)
    parts = [still(title_card(meta, info), CARD_S, out / "cards" / "title.mp4")]
    for t, mp4 in done:
        s = scenes.get(t.get("scene"))
        if s and t.get("scene_tick") == 1:
            parts.append(still(scene_card(s, t["round"], order.index(s["name"]) + 1, len(order)), CARD_S,
                               out / "cards" / f"r{t['round']}_{s['name']}.mp4"))
        parts.append(mp4)
    (out / "concat.txt").write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(out / "concat.txt"),
                    "-c", "copy", "-movflags", "+faststart", str(out / "full.mp4")], check=True)
    print("full:", out / "full.mp4")
```

(All parts come from the same `encode` settings, so `-c copy` concat is valid. A scene whose first capture has no clip gets no card: acceptable, logged by `render_captures`.)

- [ ] **Step 3: Run the self-test.** Run: `.venv/bin/python live_bench/render_demo.py --selftest`
Expected: `full: …/full.mp4` then `selftest ok`. `open` the full.mp4 and check the title card, scene card, then both captures play in order.

- [ ] **Step 4: Real-data run (after the live session is copied back).** Old runs (Nov 22) use a different
format (no clips, answers nested per model) and are not supported. Once `results/<live run>` exists:

Run: `.venv/bin/python live_bench/render_demo.py live_bench/results/<live run>`
Expected: 48 capture names, then `full: …`. Watch a few captures and the GIF size (`ls -lh live_bench/demo/*/captures/*.gif | sort -k5 -h | tail -3`).
If a GIF is over 4 MB, lower `bayer_scale` to 3 or the GIF fps to 8 in `gif()` and rerun.

- [ ] **Step 5: Commit** (Steps 1–3; Step 4 waits for the live run).

```bash
git add live_bench/render_demo.py
git commit -m "render_demo.py: title and scene cards, full.mp4 YouTube cut"
```

---

### Task 4: `report.py`: sources, "not run" stubs, B vs A table; runbook

**Files:**
- Modify: `live_bench/report.py` (`table`, `power`, `main`; add `joules`, `b_vs_a`, `sources`, `report`, `selftest`)
- Modify: `live_bench/RUNBOOK.md` (new section after step 4)
- Modify: `docs/superpowers/specs/2026-12-06-demo-videos-design.md` (`--md` → stdout redirect)

**Interfaces:**
- Produces: `report(run_dirs: list[str], pc_refs: list[str], test_metrics: list[str]) -> str` (markdown). CLI: `report.py ... > perf.md`, `report.py --selftest`.

- [ ] **Step 1: Write the failing self-test.** Add to `report.py` above `main`:

```python
def selftest():
    import tempfile
    tmp, dirs = Path(tempfile.mkdtemp()), []
    for name, ms, mb in (("A", 20000.0, 1608.0), ("B", 10000.0, 1008.0)):
        d = tmp / f"replay_{name}"
        d.mkdir()
        dirs.append(str(d))
        (d / "meta.json").write_text(json.dumps({"run_id": d.name, "model": {"name": name, "size_mb": mb, "load_s": 10.0}}))
        (d / "replay.jsonl").write_text(json.dumps({"i": 1, "id": "x", "source": "board_sample", "state": "s",
                                                    "expected": None, "answers": {q: 0.0 for q in QS}, "ms": ms,
                                                    "peak_rss_mb": 100.0}) + "\n")
    out = report(dirs, [], [])
    assert "| median s/state | 20.00 | 10.00 | 0.50× |" in out, out
    assert "| file MB | 1608 | 1008 | 0.63× |" in out, out
    assert "not run" in out and "replay_B" in out, out
    print("selftest ok")
```

and in `main`, after `a = ap.parse_args()`, temporarily: `ap.add_argument` must come before parsing, so add `ap.add_argument("--selftest", action="store_true")` with the other arguments and `if a.selftest: return selftest()` right after parsing.

Run: `.venv/bin/python live_bench/report.py --selftest` (from repo root; `report.py` imports `fidelity` from its own folder, which works because Python puts the script's folder on the path)
Expected: `NameError: name 'report' is not defined`.

- [ ] **Step 2: Implement.**

`table`: replace `if not rows: return ""` with

```python
    if not rows:
        return f"### {title}\n\n_not run: no input for this table_\n"
```

Replace `power` with:

```python
def joules(run):
    """(idle W, inference W, J per decision); None where unknown."""
    idle = run["meta"].get("idle_watts") or run["power"].get("idle_w")
    w = [r["watts"] for r in run["rows"] if r.get("watts") is not None]
    infer = statistics.fmean(w) if w else run["power"].get("infer_w")
    s = med([secs(r) for r in run["rows"]])
    return idle, infer, (infer - idle) * s if None not in (idle, infer, s) else None


def power(replays):
    out = [[run["name"], model_name(run)] + [f(v) for v in joules(run)] for run in replays]
    return table("Power (replay)", ["run", "model", "idle W", "inference W", "J per decision"], out)


def b_vs_a(replays):
    """First replay of each of the first two models, side by side, with the ratio second / first."""
    by = {}
    for run in replays:
        by.setdefault(model_name(run), run)
    if len(by) < 2:
        return table("B vs A (replay)", [], [])
    (na, a), (nb, b) = list(by.items())[:2]

    def stats(run):
        m, rows = run["meta"].get("model") or {}, run["rows"]
        s = [secs(r) for r in rows]
        return {"median s/state": (med(s), "{:.2f}"), "p90 s/state": (p90(s), "{:.2f}"),
                "file MB": (m.get("size_mb"), "{:.0f}"), "load s": (m.get("load_s"), "{:.1f}"),
                "peak RSS MB": (max((r["peak_rss_mb"] for r in rows if r.get("peak_rss_mb") is not None),
                                    default=None), "{:.0f}"),
                "J per decision": (joules(run)[2], "{:.1f}")}
    sa, sb = stats(a), stats(b)
    rows = [[k, f(va, fmt), f(sb[k][0], fmt), f"{sb[k][0] / va:.2f}×" if va and sb[k][0] is not None else DASH]
            for k, (va, fmt) in sa.items()]
    return table(f"{nb} vs {na} (replay)", ["metric", na, nb, f"{nb} / {na}"], rows)


def sources(runs, pc_refs, test_metrics):
    lines = [f"- `{r['dir']}`: {'live' if r['live'] else 'replay'}, model {model_name(r)}, {len(r['rows'])} rows"
             for r in runs]
    lines += [f"- `{p}`: PC reference answers" for p in pc_refs] + [f"- `{p}`: test-set metrics" for p in test_metrics]
    return "### Sources\n\n" + "\n".join(lines or ["- none"]) + "\n"


def report(run_dirs, pc_refs, test_metrics):
    runs = [r for r in map(load, run_dirs) if r]
    lives, replays = [r for r in runs if r["live"]], [r for r in runs if not r["live"]]
    parts = [sources(runs, pc_refs, test_metrics), b_vs_a(replays), detection(lives), fidelity_table(lives),
             decisions(lives, replays), board_pc(replays, pc_refs), speed(replays), power(replays),
             end_to_end(lives), test_set(test_metrics)]
    return "\n".join(p for p in parts if p)
```

In `load`, add `"dir": str(d),` to the returned dict. Replace the body of `main` after `a = ap.parse_args()` / selftest check with `print(report(a.runs, a.pc_ref, a.test_metrics))`.

Update the module docstring's usage line to `python live_bench/report.py RUN_DIR [RUN_DIR ...] [--pc-ref ...] [--test-metrics ...] > perf.md`.

- [ ] **Step 3: Run.** Run: `.venv/bin/python live_bench/report.py --selftest && .venv/bin/python live_bench/report.py live_bench/results/20261206T043051Z_replay_A_t4 --pc-ref state_genetation/compression/runs/tracker-dec02/check2a_board_sample.jsonl | head -30`
Expected: `selftest ok`, then Sources, "B vs A (replay)" with `_not run_`, and the Board = PC table still showing `0/90`.

- [ ] **Step 4: Runbook + spec.** In `RUNBOOK.md`, after section 4, add:

````markdown
## 4b. Demo videos and performance log (Claude, Mac, ~10 min)

```sh
LIVE=live_bench/results/<live run>
.venv/bin/python live_bench/render_demo.py $LIVE --replay live_bench/results/<replay B>
.venv/bin/python live_bench/report.py $LIVE live_bench/results/<replay A> live_bench/results/<replay B> \
  --pc-ref <A PC answers .jsonl> --pc-ref <B PC answers .jsonl> --test-metrics <A metrics> --test-metrics <B metrics> \
  > live_bench/demo/$(basename $LIVE)/perf.md
```

Output in `live_bench/demo/<live run>/`: `captures/` (MP4 + GIF per capture, tag in the name), `full.mp4`, `perf.md`.
````

In the spec, replace ``report.py --md perf.md` writes`` with ``report.py ... > perf.md` (it already prints markdown) writes`` and the component line ``- `live_bench/report.py`: add `--md PATH`.`` with ``- `live_bench/report.py`: sources list, "not run" stubs, B vs A table, `--selftest`.``

- [ ] **Step 5: Commit.**

```bash
git add live_bench/report.py live_bench/RUNBOOK.md docs/superpowers/specs/2026-12-06-demo-videos-design.md
git commit -m "report.py: sources, not-run stubs, B vs A table, selftest; runbook step for demo + perf.md"
```
