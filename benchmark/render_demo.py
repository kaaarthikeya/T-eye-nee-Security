"""Demo videos from a live run (Mac): an MP4 + GIF per capture, and full.mp4 for YouTube.

  .venv/bin/python benchmark/render_demo.py RUN_DIR [--replay DIR ...] [--out DIR]
  .venv/bin/python benchmark/render_demo.py --selftest

The live run's own model answers come from ticks.jsonl; each --replay adds another model's answers
for the same states (replay ids tick0001, ...). A replay of the live model itself is ignored.
Formats: FORMATS.md. Steps: RUNBOOK.md section 4b.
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
            if y > H - 134:  # keep clear of the timing line
                d.text((x, y), "…", font=mf, fill=TEXT)
                break
            d.text((x, y), line, font=mf, fill=TEXT)
            y += 34
        else:
            y += 10
            continue
        break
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
                    "fps=8,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", str(mp4.with_suffix(".gif"))],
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
    (out / "captures").mkdir()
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
                 ("Camera > YOLO11n tracker > one line of text > a language model answers three yes/no "
                  "questions: emergency? expected activity? needs an employee?", 36, False, TEXT),
                 (f"Models: {models}", 32, False, BOX),
                 (f"Live run {day[:4]}-{day[4:6]}-{day[6:]} · board {meta.get('host', '')} · "
                  "everything runs on the board's CPU", 28, False, MUTED)])


def scene_card(scene, rnd, idx, total):
    exp = scene.get("expected") or {}
    return card([(f"Round {rnd} · scene {idx} of {total}", 30, False, MUTED),
                 (scene["title"], 80, True, TEXT),
                 (scene["do"], 36, False, TEXT),
                 ("Expected:  " + " · ".join(f"{QLABEL[q]}: {yn(exp[q])}" for q in QS if q in exp), 32, False, BOX)])


def render(run, replays, out):
    run, out = Path(run), Path(out)
    meta, ticks, models, info = load(run, [Path(r) for r in replays])
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        sys.exit(f"{out} already exists. Choose a new directory with --out.")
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


def selftest():
    from unittest import TestCase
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
    with TestCase().assertRaisesRegex(SystemExit, "--out"):
        render(run, [rb], out)
    caps = sorted((out / "captures").glob("*.mp4"))
    assert [p.stem for p in caps] == ["0001_walking_r1-1__both-right", "0002_walking_r1-2__B-only"], caps
    n = int(cv2.VideoCapture(str(caps[0])).get(cv2.CAP_PROP_FRAME_COUNT))
    assert abs(n - (45 * 2 + THINK_S * FPS + HOLD_S * FPS)) <= 2, n
    gif = caps[0].with_suffix(".gif")
    assert gif.exists() and gif.stat().st_size <= 4e6, gif
    full = out / "full.mp4"
    assert full.exists(), full
    secs = cv2.VideoCapture(str(full)).get(cv2.CAP_PROP_FRAME_COUNT) / FPS
    want = 2 * CARD_S + 2 * (3 + THINK_S + HOLD_S)          # title + 1 scene card + 2 captures
    assert abs(secs - want) < 0.5, (secs, want)
    print("selftest ok:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", type=Path, help="live run dir (ticks.jsonl, clips/)")
    ap.add_argument("--replay", type=Path, action="extend", nargs="+", default=[], help="replay run dirs")
    ap.add_argument("--out", type=Path, help="new directory (default: benchmark/demo/<run name>)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.run:
        ap.error("RUN_DIR is required")
    render(a.run, a.replay, a.out or HERE / "demo" / a.run.name)


if __name__ == "__main__":
    main()
