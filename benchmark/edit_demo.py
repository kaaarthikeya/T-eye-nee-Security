"""Edit the demo video from one file: card text, clip trims, holds, stills, order.

  .venv/bin/python benchmark/edit_demo.py [benchmark/edit_demo.json]
  .venv/bin/python benchmark/edit_demo.py --selftest

edit_demo.json: {"out": "...mp4", "segments": [...]}; paths are relative to the repo root. Segments, played in order:
  {"card": [lines], "seconds": 2.5}       text card. Line prefixes: "# " title, "! " amber, "~ " small grey,
                                          none = body text. Or a line as [text, size, bold, "#rrggbb"].
  {"clip": "x.mp4", "start": 0, "end": 4.5, "hold": 1}   trim (seconds; omit for whole clip), then freeze
                                          the last frame for `hold` seconds.
  {"image": "x.png", "seconds": 6, "bg": "white"}       still, fit into 1920x1080 on bg.
A capture clip (captures/*.mp4) is ~6.5 s: footage 0-3 s, "Deciding on the board" card 3-4 s, answers 4-6.5 s.
"""
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
from render_demo import BG, BOX, FPS, H, MUTED, TEXT, W, card, encode

ROOT = Path(__file__).resolve().parent.parent
STYLE = {"# ": (80, True, TEXT), "! ": (32, False, BOX), "~ ": (30, False, MUTED)}


def lines(spec):
    out = []
    for l in spec:
        if isinstance(l, list):
            out.append(tuple(l))
            continue
        size, bold, colour = STYLE.get(l[:2], (36, False, TEXT))
        out.append((l[2:] if l[:2] in STYLE else l, size, bold, colour))
    return out


def run_ff(inp, vf, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inp, "-vf", vf, "-an", "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-video_track_timescale", "15360", str(path)], check=True)


def fit(bg):
    return f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:{bg},fps={FPS},format=yuv420p"


def part(seg, path):
    if "card" in seg:
        encode([np.asarray(card(lines(seg["card"])))] * round(seg.get("seconds", 2.5) * FPS), path)
    elif "clip" in seg:
        src = ROOT / seg["clip"]
        trim = (["-ss", str(seg["start"])] if "start" in seg else []) + (["-to", str(seg["end"])] if "end" in seg else [])
        hold = f",tpad=stop_mode=clone:stop_duration={seg['hold']}" if seg.get("hold") else ""
        run_ff([*trim, "-i", str(src)], fit(BG) + hold, path)
    elif "image" in seg:
        run_ff(["-loop", "1", "-t", str(seg.get("seconds", 6)), "-i", str(ROOT / seg["image"])],
               fit(seg.get("bg", "white")), path)
    else:
        sys.exit(f"unknown segment: {seg}")


def build(cut_file):
    cut = json.loads(Path(cut_file).read_text())
    out = ROOT / cut["out"]
    parts = out.parent / (out.stem + "_parts")
    if out.exists() or parts.exists():
        sys.exit(f"{out} or {parts} already exists. Choose a new 'out' filename in {cut_file}.")
    parts.mkdir(parents=True)
    segs = cut["segments"]
    for i, seg in enumerate(segs, 1):
        part(seg, parts / f"{i:03d}.mp4")
        print(f"{i}/{len(segs)} {next(iter(seg))}: {str(seg.get('clip') or seg.get('image') or seg['card'][0])[:60]}",
              flush=True)
    lst = parts / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in sorted(parts.glob("*.mp4"))))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-n", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-movflags", "+faststart", str(out)], check=True)
    secs = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                 str(out)], capture_output=True, text=True, check=True).stdout)
    print(f"wrote {out} ({int(secs // 60)}:{secs % 60:04.1f})")
    return secs


def selftest():
    from unittest import TestCase
    global ROOT
    ROOT = Path(tempfile.mkdtemp())
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x480:rate=30:duration=4",
                    "-pix_fmt", "yuv420p", str(ROOT / "c.mp4")], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=red:size=800x400", "-frames:v", "1",
                    str(ROOT / "i.png")], check=True)
    assert lines(["# T", "! a", "~ m", "b", ["x", 50, True, "#fff"]]) == [
        ("T", 80, True, TEXT), ("a", 32, False, BOX), ("m", 30, False, MUTED), ("b", 36, False, TEXT),
        ("x", 50, True, "#fff")]
    (ROOT / "edit_demo.json").write_text(json.dumps({"out": "o.mp4", "segments": [
        {"card": ["# Hi", "body"], "seconds": 1},
        {"clip": "c.mp4", "start": 1, "end": 3, "hold": 1},   # 2 s + 1 s hold
        {"clip": "c.mp4"},                                    # 4 s
        {"image": "i.png", "seconds": 2}]}))
    secs = build(ROOT / "edit_demo.json")
    assert abs(secs - 10) < 0.2, secs
    with TestCase().assertRaisesRegex(SystemExit, "already exists"):
        build(ROOT / "edit_demo.json")
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else build(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_suffix(".json"))
