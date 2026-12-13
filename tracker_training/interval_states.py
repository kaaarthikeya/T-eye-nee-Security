#!/usr/bin/env python3
"""
interval_states.py
1. Read a CSV with columns: video, start_s, end_s   (extra columns are ignored)
2. Find each video in the videos folder (matched by name, with or without extension)
3. Run YOLO + tracker on that interval only, and make text states for it
4. The label (abuse, arrest, ...) comes from the video's file name

Needs video_to_states.py in the same folder.

Usage:
  python interval_states.py captions.csv videos/ --out states.csv

Output columns: video, label, start_s, end_s, state
"""
import argparse
import csv
import re
import time
from argparse import Namespace
from pathlib import Path

import video_to_states as v


def label_from_name(name):
    """Abuse037_x264(.mp4) -> abuse"""
    stem = Path(name).stem
    m = re.match(r"^(.*?)_?\d+(?:_x264)?$", stem)
    return (m.group(1) if m else stem).lower()


def states_for(frames, fps, window, stride):
    """Fixed windows inside the interval; an interval shorter than one window gives one state."""
    n = len(frames)
    if n == 0:
        return
    win = max(1, round(window * fps))
    if n < win:
        yield 0.0, n / fps, v.build_state(frames, fps, round(n / fps, 1))
        return
    step = max(1, round(stride * fps))
    for start in range(0, n - win + 1, step):
        yield start / fps, (start + win) / fps, v.build_state(frames[start:start + win], fps, window)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="CSV with video, start_s, end_s")
    ap.add_argument("videos", help="folder with the videos (searched recursively)")
    here = Path(__file__).resolve().parent
    ap.add_argument("--out", type=Path, default=here / "runs/states.csv")
    ap.add_argument("--window", type=float, default=3.0, help="window length in seconds")
    ap.add_argument("--stride", type=float, default=1.0, help="seconds between window starts")
    ap.add_argument("--model", default=str(here / "yolo11n.pt"))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--vid-stride", type=int, default=2, help="process every Nth frame")
    ap.add_argument("--device", default=None,
                    help="cuda:0 (NVIDIA or AMD GPU), cpu, mps ... (default: auto, uses the GPU if available)")
    ap.add_argument("--resume", action="store_true",
                    help="append to --out and skip intervals it already has states for (after a crash)")
    a = ap.parse_args()

    args = Namespace(model=a.model, tracker="bytetrack.yaml", conf=a.conf, imgsz=640, vid_stride=a.vid_stride,
                     device=a.device)
    print(f"Device: {a.device or 'auto'} | Backend: {v.backend_info()}")
    by_stem = {p.stem: p for p in v.find_videos(a.videos)}  # 'Abuse001_x264' -> path

    rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8")))
    # An interval's first window starts exactly at its start_s, and states are flushed per interval
    done = set()
    resume = a.resume and a.out.exists() and a.out.stat().st_size > 0
    if resume:
        done = {(r["video"], float(r["start_s"])) for r in csv.DictReader(open(a.out, newline="", encoding="utf-8"))}
        print(f"Resuming {a.out}: {len(done)} states already there")
    total, missing = 0, 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a" if resume else "w", newline="", encoding="utf-8") as fout:
        w = csv.writer(fout)
        if not resume:
            w.writerow(["video", "label", "start_s", "end_s", "state"])
        for i, r in enumerate(rows, 1):
            name = r["video"].strip()
            if not r.get("start_s") or not r.get("end_s"):
                continue  # no interval -> nothing to analyse
            path = by_stem.get(Path(name).stem)
            if path is None:
                print(f"[{i}/{len(rows)}] {name}: video not found, skipped")
                missing += 1
                continue
            s, e = float(r["start_s"]), float(r["end_s"])
            if (path.name, round(s, 2)) in done:
                continue
            t0 = time.time()
            frames, fps = v.collect_range(path, args, s, e)
            n = 0
            for ws, we, state in states_for(frames, fps, a.window, a.stride):
                w.writerow([path.name, label_from_name(path.name), round(s + ws, 2), round(s + we, 2), state])
                n += 1
            fout.flush()
            total += n
            print(f"[{i}/{len(rows)}] {path.name} {s:.1f}-{e:.1f}s: {n} states ({time.time() - t0:.1f}s)")
    print(f"\nDone. {total} states -> {a.out}  ({missing} intervals skipped: video not found)")


if __name__ == "__main__":
    main()
