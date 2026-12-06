"""Frames -> one tracker state, exactly the way the training data was made.

Detection/tracking settings are the training ones (state_genetation/README.md); the serializer is
build_state() imported from video_to_states.py (frozen, never copied). Used by live_bench.py on the
board, check_clipstate.py and fidelity.py on the Mac.
"""
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "state_genetation")]   # repo layout, or a copy next to this file
from video_to_states import build_state, dets_from_result  # noqa: E402

TRACK = dict(persist=True, tracker="bytetrack.yaml", conf=0.3, imgsz=640, verbose=False)
TRAIN_FPS = 15.0   # training: vid_stride 2 on ~30 fps video


def clip_state(yolo, frames, fps, window_s=3.0):
    """Track `frames` (BGR images, `fps` apart) with a fresh tracker; return (state, per-frame dets)."""
    for t in getattr(yolo.predictor, "trackers", None) or []:
        t.reset()   # fresh tracker per window (== a fresh YOLO per interval in training) without reloading weights
    dets = [dets_from_result(yolo.track(f, **TRACK)[0], yolo.names) for f in frames]
    return build_state(dets, fps, window_s), dets


def subsample(frames, k):
    """k evenly spaced frames, first and last included (the board-speed path)."""
    if k >= len(frames):
        return list(frames)
    return [frames[round(i * (len(frames) - 1) / (k - 1))] for i in range(k)]
