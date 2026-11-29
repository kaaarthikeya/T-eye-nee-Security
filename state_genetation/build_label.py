#!/usr/bin/env python3
"""
build_labels.py
Convert the UCFCrime_Train / _Val / _Test caption text files into ONE labels.csv with columns:
    video, label, start_s, end_s, split

- label comes from the file name:  Abuse037_x264 -> abuse,  Normal_Videos_001_x264 -> normal
- anomalous videos: one row per timed interval (adjacent intervals < 1s apart are merged)
- normal videos: one row per video with blank start/end (= the whole video is normal)
- captions are ignored; only video name + timestamps are used

Usage:
  python build_labels.py --train UCFCrime_Train.txt --val UCFCrime_Val.txt --test UCFCrime_Test.txt \
         --out labels.csv
  python build_labels.py ... --classes abuse        # keep only abuse (+ normal) videos
  python build_labels.py ... --ext .mp4             # extension of your video files (default .mp4)
"""
import argparse
import csv
import re
from collections import defaultdict


def parse_time(t):
    secs = 0.0
    for part in t.strip().split(":"):
        secs = secs * 60 + float(part)
    return round(secs, 2)


def video_class(name):
    m = re.match(r"^(.*?)_?\d+(?:_x264)?$", name)
    return (m.group(1) if m else name).lower()


def merge(segs, gap=1.0):
    out = []
    for s, e in sorted(segs):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def read_file(path):
    """-> {video: [(start, end), ...]} from lines like 'Abuse001_x264 00:00.0 00:05.3 ##caption'"""
    data, bad = defaultdict(list), 0
    for line in open(path, encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        left = line.split("##", 1)[0].split()
        try:
            data[left[0]].append((parse_time(left[1]), parse_time(left[2])))
        except (IndexError, ValueError):
            bad += 1
    if bad:
        print(f"  {path}: {bad} lines could not be parsed and were skipped")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="labels.csv")
    ap.add_argument("--ext", default=".mp4")
    ap.add_argument("--classes", nargs="*", default=None, help="keep only these anomaly classes (normal is always kept)")
    args = ap.parse_args()
    keep = {c.lower() for c in args.classes} if args.classes else None

    rows, seen = [], {}
    for split, path in (("train", args.train), ("val", args.val), ("test", args.test)):
        for video, segs in sorted(read_file(path).items()):
            cls = video_class(video)
            is_normal = cls.startswith("normal")
            if not is_normal and keep and cls not in keep:
                continue
            if video in seen and seen[video] != split:
                print(f"  WARNING: {video} appears in both {seen[video]} and {split}; keeping the first")
                continue
            seen[video] = split
            if is_normal:
                rows.append([video + args.ext, "normal", "", "", split])
            else:
                for s, e in merge(segs):
                    rows.append([video + args.ext, cls, s, e, split])

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "start_s", "end_s", "split"])
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out}")
    for split in ("train", "val", "test"):
        vids = {r[0] for r in rows if r[4] == split}
        ev = [r for r in rows if r[4] == split and r[1] != "normal"]
        nm = [r for r in rows if r[4] == split and r[1] == "normal"]
        secs = sum(r[3] - r[2] for r in ev)
        print(f"  {split:5s}: {len(vids)} videos | {len(ev)} event intervals ({secs:.0f}s total) | {len(nm)} normal videos")


if __name__ == "__main__":
    main() 