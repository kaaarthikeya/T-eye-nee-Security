"""Check 1: clipstate.clip_state reproduces the training pipeline's state strings exactly.

  python benchmark/check_clipstate.py [video] [--onnx yolo11n.onnx]

Training path: video_to_states.collect_range (fresh YOLO, vid_stride 2) + build_state on the 3 s window.
Our path: the same frames through clip_state. Same weights -> strings must be identical.
With --onnx, also prints how the board's ONNX detector changes the strings (informational, not asserted).
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
from ultralytics import YOLO

from clipstate import build_state, clip_state, subsample
from video_to_states import collect_range

root = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("video", nargs="?", default=str(root / "experiments/text_pipeline/clip.mp4"))
ap.add_argument("--pt", default=str(root / "tracker_training/yolo11n.pt"))
ap.add_argument("--onnx")
a = ap.parse_args()
train = SimpleNamespace(model=a.pt, tracker="bytetrack.yaml", conf=0.3, imgsz=640, vid_stride=2, device=None)

cap = cv2.VideoCapture(a.video)
src_fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
all_frames = [f for ok, f in iter(cap.read, (False, None))]
starts = [0.0, (n / src_fps - 3) / 2, n / src_fps - 3.2]
pt = YOLO(a.pt)
onnx = YOLO(a.onnx, task="detect") if a.onnx else None
for s in starts:
    dets, fps = collect_range(Path(a.video), train, s, s + 3)
    ref = build_state(dets, fps, 3.0)
    f0 = int(s * src_fps)
    frames = all_frames[f0:int((s + 3) * src_fps)][::2]
    ours, _ = clip_state(pt, frames, fps)
    print(f"[{s:5.1f}s] training: {ref}\n         ours:     {ours}")
    assert ours == ref, "clip_state differs from the training pipeline"
    if onnx:
        print(f"         onnx:     {clip_state(onnx, frames, fps)[0]}")
        print(f"         onnx@5:   {clip_state(onnx, subsample(frames, 5), 5 / 3)[0]}")
print("check 1 passed: identical to the training pipeline on", len(starts), "windows")
