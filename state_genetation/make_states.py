#!/usr/bin/env python3
"""
make_states.py
Read labels.csv and write a states CSV: one row per window, each with its label.

For each abuse (anomaly) interval, YOLO runs on the interval plus --pad seconds of context
on each side, cut into fixed windows (--window seconds, starting --stride seconds apart).
Each window is labeled by how much of it falls inside an interval of that video:
    at least half inside  -> the interval's label (e.g. abuse)
    completely outside    -> normal   (context before/after the event)
    only slightly touching-> dropped  (unclear)
Normal videos (blank times) use their first --max-normal seconds; every window is normal.
No train/test split: everything goes into one file.

Needs video_to_states.py and label_windows.py in the same folder.

Usage:
  python make_states.py videos/ labels.csv --out states.csv
  python make_states.py videos/ labels.csv --window 3 --stride 1 --pad 3 --max-normal 30

Output columns: video, label, start_s, end_s, state
Re-running resumes: ranges already processed are skipped.
"""
import argparse
import csv
import os
import time
from argparse import Namespace
from collections import Counter, defaultdict

import label_windows as lw
import video_to_states as v

NORMAL = "normal"


def video_duration(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return n / fps


def states_for(frames, fps, window, stride):
    """Yield (start_s, end_s, state) for fixed windows inside one processed range."""
    n = len(frames)
    if n == 0:
        return
    win = max(1, round(window * fps))
    if n < win:  # range shorter than one window: one state covering it
        yield 0.0, n / fps, v.build_state(frames, fps, round(n / fps, 1))
        return
    step = max(1, round(stride * fps))
    for start in range(0, n - win + 1, step):
        yield start / fps, (start + win) / fps, v.build_state(frames[start:start + win], fps, window)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", help="folder containing the videos (searched recursively)")
    ap.add_argument("labels", help="labels.csv with columns video,label,start_s,end_s")
    ap.add_argument("--out", default="states.csv")
    ap.add_argument("--window", type=float, default=3.0, help="window length in seconds")
    ap.add_argument("--stride", type=float, default=1.0, help="seconds between window starts")
    ap.add_argument("--pad", type=float, default=None,
                    help="seconds of context around each abuse interval (default: one window length, so some windows fall fully outside the event)")
    ap.add_argument("--max-normal", type=float, default=30.0, help="seconds to use from each normal video")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--vid-stride", type=int, default=2, help="process every Nth frame")
    a = ap.parse_args()
    if a.pad is None:
        a.pad = a.window

    args = Namespace(model=a.model, tracker="bytetrack.yaml", conf=a.conf, imgsz=640, vid_stride=a.vid_stride)
    paths = {p.name: p for p in v.find_videos(a.videos)}

    # Gather every interval per video, so overlap labeling sees all of a video's events.
    segs = defaultdict(list)  # video -> [(label, start|None, end|None)]
    for r in csv.DictReader(open(a.labels, newline="")):
        s = float(r["start_s"]) if r.get("start_s") else None
        e = float(r["end_s"]) if r.get("end_s") else None
        segs[r["video"].strip()].append((r["label"].strip().lower(), s, e))

    # Plan which ranges to process: padded event intervals, or the start of normal videos.
    plan, lens, weak = [], [], []
    for name, sg in segs.items():
        timed = [(s, e) for l, s, e in sg if s is not None and e is not None and l != NORMAL]
        if timed:
            lens += [e - s for s, e in timed]
            plan += [(name, rs, re_) for rs, re_ in v.merge_ranges(timed, a.pad)]
        elif all(l == NORMAL for l, _, _ in sg):
            plan.append((name, 0.0, None))
        else:
            weak.append(name)
    if lens:
        short = sum(1 for x in lens if x < a.window / 2)
        print(f"{len(lens)} event intervals, {min(lens):.1f}s to {max(lens):.1f}s. "
              f"{short} shorter than {a.window / 2:g}s (window/2) can't produce abuse windows; lower --window if that is many.")
    if weak:
        print(f"{len(weak)} abnormal videos have no times and are skipped (e.g. {weak[0]}).")

    sidecar = a.out + ".done"
    finished = set(open(sidecar).read().split("\n")) if os.path.exists(sidecar) else set()
    new_file = not os.path.exists(a.out)
    kept, dropped, missing = Counter(), 0, 0
    with open(a.out, "a", newline="", encoding="utf-8") as fout, open(sidecar, "a") as fdone:
        w = csv.writer(fout)
        if new_file:
            w.writerow(["video", "label", "start_s", "end_s", "state"])
        for i, (name, rs, re_) in enumerate(plan, 1):
            if name not in paths:
                print(f"[{i}/{len(plan)}] {name}: not found in {a.videos}, skipped")
                missing += 1
                continue
            if re_ is None:
                re_ = min(video_duration(paths[name]), a.max_normal)
            key = f"{name}|{rs:.2f}|{re_:.2f}"
            if key in finished:
                continue
            t0 = time.time()
            frames, fps = v.collect_range(paths[name], args, rs, re_)
            n = 0
            for ws, we, state in states_for(frames, fps, a.window, a.stride):
                s_abs, e_abs = rs + ws, rs + we
                label, status = lw.label_window(segs[name], s_abs, e_abs)
                if status != "ok":
                    dropped += 1
                    continue
                w.writerow([name, label, round(s_abs, 2), round(e_abs, 2), state])
                kept[label] += 1
                n += 1
            fout.flush()
            fdone.write(key + "\n")
            fdone.flush()
            print(f"[{i}/{len(plan)}] {name} {rs:.1f}-{re_:.1f}s: {n} windows ({time.time() - t0:.1f}s)")
    print(f"\nDone -> {a.out}. Windows kept: {dict(kept)} | dropped as unclear: {dropped} | videos not found: {missing}")


if __name__ == "__main__":
    main()