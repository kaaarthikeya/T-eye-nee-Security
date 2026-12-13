#!/usr/bin/env python3
"""
video_to_states.py
Run YOLO + a tracker over video(s), cut them into time windows, and write one
text "state" per window (the string you will feed to Laya).

Install:   1. PyTorch for your GPU (same code runs on all of them, --device cuda:0 for both GPUs):
              NVIDIA:  the CUDA pip command from https://pytorch.org/get-started/locally/
              AMD RX 9070 (Windows, ROCm), one line:
                       pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1201]==2.15.0+rocm10.2.0" "torchvision[device-gfx1201]==0.29.2+rocm10.2.0"
                       (other AMD cards: swap gfx1201 for your card's gfx id, see rocm.docs.amd.com)
              CPU only: pip install torch torchvision
           2. pip install ultralytics opencv-python numpy
Usage:    python video_to_states.py clip.mp4 --out states.jsonl
           # only the annotated event intervals (+ context), using labels.csv:
           python video_to_states.py videos_dir/ --segments data/intervals/labels.csv --window 3 --stride 1
           python video_to_states.py videos_dir/ --window 4 --stride 2 --camera entrance_2

IMPORTANT: once you start training, never change the serializer (build_state and
the thresholds below). Training and inference must use the exact same format.
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

# AMD (ROCm) only, ignored on NVIDIA/CPU. Must be set before torch loads: by default MIOpen re-benchmarks
# conv kernels on every run, which made the RX 9070 slower than the CPU. FAST uses its lookup table instead.
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_LOG_LEVEL", "1")  # hide MIOpen's harmless metadata warnings

# ---- Tunable constants (freeze these before generating training data) -------
OBJECT_CLASSES = {"backpack", "handbag", "suitcase", "bottle", "knife",
                  "cell phone", "laptop", "bicycle", "motorcycle", "car", "truck"}
SPEED_STILL = 0.03      # normalized frame units per second
SPEED_FAST = 0.12
CLOSE_RATIO = 1.0       # people are "close" if centers are within ~1 body height
OBJ_NEAR_RATIO = 0.8    # object is "near" a person within ~0.8 body height
NET_MOVE = 0.10         # minimum net displacement to report a direction
MAX_GAP = 5             # processed frames; larger gaps are not counted as motion
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".m4v"}


def dev_kwargs(args):
    """Pass --device to Ultralytics only when the user set it (otherwise it auto-selects the GPU if available)."""
    dev = getattr(args, "device", None)
    return {"device": dev} if dev else {}


def backend_info():
    """'NVIDIA CUDA 12.8 (RTX 4070)', 'AMD ROCm 7.2 (AMD Radeon RX 9070)' or 'CPU only'."""
    try:
        import torch
    except ImportError:
        return "torch not installed"
    if not torch.cuda.is_available():
        return "CPU only"
    vendor = f"AMD ROCm {torch.version.hip}" if torch.version.hip else f"NVIDIA CUDA {torch.version.cuda}"
    return f"{vendor} ({torch.cuda.get_device_name(0)})"


# ---------------------------------------------------------------------------
# 1. Detection + tracking
# ---------------------------------------------------------------------------
def collect(video, args):
    """Run YOLO + tracker; return (per-frame detection lists, effective fps)."""
    import cv2
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    eff_fps = fps / args.vid_stride

    model = YOLO(args.model)  # fresh instance per video resets tracker state
    stream = model.track(source=str(video), stream=True, persist=True,
                         tracker=args.tracker, conf=args.conf, imgsz=args.imgsz,
                         vid_stride=args.vid_stride, verbose=False, **dev_kwargs(args))
    frames = [dets_from_result(r, model.names) for r in stream]
    return frames, eff_fps


def dets_from_result(r, names):
    dets = []
    h_img, w_img = r.orig_shape
    if r.boxes is not None and r.boxes.id is not None:
        xyxy = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.int().cpu().tolist()
        cls = r.boxes.cls.int().cpu().tolist()
        conf = r.boxes.conf.cpu().tolist()
        for (x1, y1, x2, y2), i, c, sc in zip(xyxy, ids, cls, conf):
            dets.append({
                "id": i, "cls": names[c], "conf": float(sc),
                "cx": float((x1 + x2) / 2 / w_img),
                "cy": float((y1 + y2) / 2 / h_img),
                "h": float((y2 - y1) / h_img),
            })
    return dets


def collect_range(video, args, start_s, end_s):
    """Run YOLO + tracker on just [start_s, end_s) of a video."""
    import cv2
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    f0, f1 = max(0, int(start_s * fps)), int(end_s * fps)
    if n_total:
        f1 = min(f1, n_total)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    model = YOLO(args.model)  # fresh tracker state for each range
    frames, fi = [], f0
    while fi < f1:
        ok, img = cap.read()
        if not ok:
            break
        if (fi - f0) % args.vid_stride == 0:
            r = model.track(img, persist=True, tracker=args.tracker, conf=args.conf,
                            imgsz=args.imgsz, verbose=False, **dev_kwargs(args))[0]
            frames.append(dets_from_result(r, model.names))
        fi += 1
    cap.release()
    return frames, fps / args.vid_stride


# ---------------------------------------------------------------------------
# 2. Per-window feature extraction + serialization
# ---------------------------------------------------------------------------
def speed_of(track, fps):
    """Smoothed path length per second (normalized units)."""
    f = track["frames"]
    p = np.array([(x, y) for x, y, _ in track["pts"]])
    if len(p) >= 3:
        k = np.ones(3) / 3
        ps = np.stack([np.convolve(p[:, 0], k, mode="valid"),
                       np.convolve(p[:, 1], k, mode="valid")], axis=1)
        fs = f[1:-1]
    else:
        ps, fs = p, f
    dist, t = 0.0, 0.0
    for i in range(1, len(ps)):
        gap = fs[i] - fs[i - 1]
        if gap > MAX_GAP:
            continue
        dist += float(np.linalg.norm(ps[i] - ps[i - 1]))
        t += gap / fps
    return dist / t if t > 0 else 0.0


def speed_word(s):
    if s < SPEED_STILL:
        return "stationary"
    if s < SPEED_FAST:
        return "moving"
    return "moving fast"


def direction_word(track):
    (x0, y0, _), (x1, y1, _) = track["pts"][0], track["pts"][-1]
    dx, dy = x1 - x0, y1 - y0
    if max(abs(dx), abs(dy)) < NET_MOVE:
        return None
    if abs(dx) >= abs(dy):
        return "left to right" if dx > 0 else "right to left"
    return "toward camera" if dy > 0 else "away from camera"  # rough heuristic


def position_word(track):
    cx = float(np.mean([x for x, _, _ in track["pts"]]))
    cy = float(np.mean([y for _, y, _ in track["pts"]]))
    col = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    row = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    return "center" if (row, col) == ("middle", "center") else f"{row}-{col}"


def build_state(window_frames, fps, window_s, camera=None, min_track_s=0.5, max_tracks=5, max_objects=4):
    """Turn a list of per-frame detections into one fixed-format text state."""
    min_frames = max(2, round(min_track_s * fps))
    tracks = defaultdict(lambda: {"cls": None, "frames": [], "pts": []})
    max_people = 0
    for fi, dets in enumerate(window_frames):
        max_people = max(max_people, sum(d["cls"] == "person" for d in dets))
        for d in dets:
            t = tracks[d["id"]]
            t["cls"] = d["cls"]
            t["frames"].append(fi)
            t["pts"].append((d["cx"], d["cy"], d["h"]))

    tracks = {i: t for i, t in tracks.items() if len(t["frames"]) >= min_frames}
    people = {i: t for i, t in tracks.items() if t["cls"] == "person"}
    objects = {i: t for i, t in tracks.items() if t["cls"] in OBJECT_CLASSES}

    # Stable naming: longest-present, then biggest, becomes track1, track2, ...
    ranked = sorted(people, key=lambda i: (-len(people[i]["frames"]),
                                          -float(np.mean([h for _, _, h in people[i]["pts"]]))))
    ranked = ranked[:max_tracks]
    name = {tid: f"track{n + 1}" for n, tid in enumerate(ranked)}
    pos = {tid: {f: p for f, p in zip(people[tid]["frames"], people[tid]["pts"])} for tid in ranked}

    parts = []
    if camera:
        parts.append(f"Camera: {camera}")
    parts.insert(0, f"Window: {window_s:g}s")
    parts.append(f"People: {max_people}")

    speeds = []
    for tid in ranked:
        t = people[tid]
        s = speed_of(t, fps)
        speeds.append(s)
        desc = [speed_word(s)]
        d = direction_word(t)
        if d:
            desc.append(d)
        desc.append(position_word(t))
        parts.append(f"{name[tid]}: " + ", ".join(desc))

    # Proximity between people (time spent within ~1 body height of each other)
    pairs = []
    for a in range(len(ranked)):
        for b in range(a + 1, len(ranked)):
            ta, tb = ranked[a], ranked[b]
            shared = set(pos[ta]) & set(pos[tb])
            close = 0
            for f in shared:
                (xa, ya, ha), (xb, yb, hb) = pos[ta][f], pos[tb][f]
                dist = float(np.hypot(xa - xb, ya - yb))
                if dist / max((ha + hb) / 2, 1e-6) < CLOSE_RATIO:
                    close += 1
            secs = close / fps
            if secs >= 0.5:
                pairs.append((secs, name[ta], name[tb]))
    for secs, a, b in sorted(pairs, reverse=True)[:3]:
        parts.append(f"{a} close to {b} for {secs:.1f}s")

    # Objects (and which person they are near)
    obj_desc = []
    for oid in sorted(objects, key=lambda i: -len(objects[i]["frames"])):
        ot = objects[oid]
        best, best_ratio = None, None
        for tid in ranked:
            ratios = []
            for f, (ox, oy, _) in zip(ot["frames"], ot["pts"]):
                if f in pos[tid]:
                    px, py, ph = pos[tid][f]
                    ratios.append(float(np.hypot(ox - px, oy - py)) / max(ph, 1e-6))
            if ratios:
                r = float(np.mean(ratios))
                if best_ratio is None or r < best_ratio:
                    best, best_ratio = tid, r
        if best is not None and best_ratio < OBJ_NEAR_RATIO:
            obj_desc.append(f"{ot['cls']} near {name[best]}")
        else:
            obj_desc.append(f"{ot['cls']}, no person nearby")
    obj_desc = list(dict.fromkeys(obj_desc))[:max_objects]
    parts.append("Objects: " + ("; ".join(obj_desc) if obj_desc else "none"))

    if speeds:
        m = float(np.mean(speeds))
        motion = "low" if m < SPEED_STILL else "medium" if m < SPEED_FAST else "high"
    else:
        motion = "none"
    parts.append(f"Motion: {motion}")
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# 3. Windowing + CLI
# ---------------------------------------------------------------------------
def windows(frames, fps, window_s, stride_s):
    win = max(1, round(window_s * fps))
    stride = max(1, round(stride_s * fps))
    n = len(frames)
    if n == 0:
        return
    for start in range(0, max(1, n - win + 1), stride):
        end = min(start + win, n)
        if end - start < 0.75 * win:
            continue
        yield start, end, frames[start:end]


def load_segments(path):
    """labels.csv -> ({video: [(start, end), ...]} for timed events, set of all listed videos)."""
    import csv
    segs, listed = defaultdict(list), set()
    for r in csv.DictReader(open(path, newline="")):
        v = r["video"].strip()
        listed.add(v)
        if r.get("start_s") and r.get("end_s") and r["label"].strip().lower() != "normal":
            segs[v].append((float(r["start_s"]), float(r["end_s"])))
    return segs, listed


def merge_ranges(segs, pad):
    rs = sorted((max(0.0, s - pad), e + pad) for s, e in segs)
    out = []
    for s, e in rs:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def find_videos(path):
    p = Path(path)
    if p.is_dir():
        return sorted(v for v in p.rglob("*") if v.suffix.lower() in VIDEO_EXTS)
    return [p]


def emit(f, video, frames, fps, offset, args):
    if args.whole:  # one state covering everything that was processed
        if not frames:
            return 0
        dur = len(frames) / fps
        row = {"video": video.name, "start_s": round(offset, 2), "end_s": round(offset + dur, 2),
               "state": build_state(frames, fps, round(dur, 1), camera=args.camera)}
        f.write(json.dumps(row) + "\n")
        return 1
    n = 0
    for start, end, wf in windows(frames, fps, args.window, args.stride):
        row = {
            "video": video.name,
            "start_s": round(offset + start / fps, 2),
            "end_s": round(offset + end / fps, 2),
            "state": build_state(wf, fps, args.window, camera=args.camera),
        }
        f.write(json.dumps(row) + "\n")
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video file or directory of videos")
    here = Path(__file__).resolve().parent
    ap.add_argument("--out", type=Path, default=here / "runs/states.jsonl")
    ap.add_argument("--model", default=str(here / "yolo11n.pt"), help="any Ultralytics YOLO weights")
    ap.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    ap.add_argument("--conf", type=float, default=0.3, help="detection confidence threshold")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--vid-stride", type=int, default=2, help="process every Nth frame (speed)")
    ap.add_argument("--device", default=None, help="cuda:0, cpu, mps ... (default: auto)")
    ap.add_argument("--window", type=float, default=4.0, help="window length in seconds")
    ap.add_argument("--stride", type=float, default=2.0, help="step between windows in seconds")
    ap.add_argument("--camera", default=None, help="optional camera name to include in the state")
    ap.add_argument("--segments", default=None,
                    help="labels.csv: only process the timed event intervals (plus --pad) of the videos it lists")
    ap.add_argument("--pad", type=float, default=2.0,
                    help="seconds of context before/after each event interval (gives normal windows from the same scene)")
    ap.add_argument("--whole", action="store_true",
                    help="write ONE state per processed range (whole video, or each event interval with --segments; pad is set to 0)")
    args = ap.parse_args()
    if args.whole and args.segments:
        args.pad = 0.0

    n_rows = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        if not args.segments:
            for video in find_videos(args.source):
                print(f"Processing {video} ...")
                frames, fps = collect(video, args)
                n_rows += emit(f, video, frames, fps, 0.0, args)
        else:
            segs, listed = load_segments(args.segments)
            lens = sorted(e - s for v in segs.values() for s, e in v)
            if lens:
                short = sum(1 for x in lens if x < args.window / 2)
                print(f"{len(lens)} event intervals: min {lens[0]:.1f}s, median {lens[len(lens)//2]:.1f}s, max {lens[-1]:.1f}s.")
                print(f"{short} are shorter than window/2 ({args.window/2:g}s) and will yield NO event windows "
                      f"-> lower --window if that is many.")
            vids = {v.name: v for v in find_videos(args.source)}
            for name in sorted(listed):
                if name not in vids:
                    print(f"  (not found in source, skipped: {name})")
                    continue
                video = vids[name]
                if name in segs:
                    for rs, re_ in merge_ranges(segs[name], args.pad):
                        print(f"Processing {name} [{rs:.1f}s - {re_:.1f}s] ...")
                        frames, fps = collect_range(video, args, rs, re_)
                        n_rows += emit(f, video, frames, fps, rs, args)
                else:
                    print(f"Processing {name} (whole video) ...")
                    frames, fps = collect(video, args)
                    n_rows += emit(f, video, frames, fps, 0.0, args)
    print(f"Wrote {n_rows} windows to {args.out}")


if __name__ == "__main__":
    main()
