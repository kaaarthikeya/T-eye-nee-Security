#!/usr/bin/env python3
"""
quick_test.py  (temporary helper)
Run the video -> state pipeline on only the first N videos of a folder, to check that
everything works before processing the whole dataset.
Put this file in the same folder as video_to_states.py.

Usage:
  python quick_test.py videos/Abuse --n 5
  python quick_test.py videos/Abuse --n 5 --labels labels.csv     # only the labeled event intervals (faster)
"""
import argparse
import json
import time
from argparse import Namespace

import video_to_states as v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with videos (e.g. the Abuse folder)")
    ap.add_argument("--n", type=int, default=5, help="how many videos to process")
    ap.add_argument("--labels", default=None, help="labels.csv; if given, only event intervals (+pad) are processed")
    ap.add_argument("--out", default="test_states.jsonl")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--window", type=float, default=3.0)
    ap.add_argument("--stride", type=float, default=1.0)
    ap.add_argument("--pad", type=float, default=2.0)
    ap.add_argument("--vid-stride", type=int, default=2)
    a = ap.parse_args()

    args = Namespace(model=a.model, tracker="bytetrack.yaml", conf=a.conf, imgsz=640,
                     vid_stride=a.vid_stride, window=a.window, stride=a.stride,
                     camera=None, whole=False, pad=a.pad)

    videos = v.find_videos(a.folder)[: a.n]
    if not videos:
        print(f"No videos found in {a.folder}")
        return
    segs, listed = (v.load_segments(a.labels) if a.labels else ({}, set()))

    total = 0
    with open(a.out, "w") as f:
        for video in videos:
            t0 = time.time()
            n = 0
            if a.labels and video.name in segs:
                for rs, re_ in v.merge_ranges(segs[video.name], a.pad):
                    frames, fps = v.collect_range(video, args, rs, re_)
                    n += v.emit(f, video, frames, fps, rs, args)
            elif a.labels and video.name not in listed:
                print(f"{video.name}: not in {a.labels}, skipped")
                continue
            else:
                frames, fps = v.collect(video, args)
                n += v.emit(f, video, frames, fps, 0.0, args)
            total += n
            print(f"{video.name}: {n} windows in {time.time() - t0:.1f}s")

    print(f"\nTotal: {total} windows -> {a.out}\n\nSample states:")
    with open(a.out) as f:
        for i, line in enumerate(f):
            if i >= 5:
                break
            r = json.loads(line)
            print(f"[{r['video']} {r['start_s']}-{r['end_s']}s] {r['state']}")


if __name__ == "__main__":
    main()