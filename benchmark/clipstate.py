"""Frames -> one tracker state, exactly the way the training data was made.

Detection/tracking settings are the training ones (tracker_training/README.md); the serializer is
build_state() imported from video_to_states.py (frozen, never copied). Used by run_benchmark.py on the
board, check_clipstate.py and fidelity.py on the Mac.
"""
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "tracker_training")]   # repo layout, or a copy next to this file
from video_to_states import OBJECT_CLASSES, build_state, dets_from_result  # noqa: E402

TRACK = dict(persist=True, tracker="bytetrack.yaml", conf=0.3, imgsz=640, verbose=False)
TRAIN_FPS = 15.0   # training: vid_stride 2 on ~30 fps video


def clip_state(yolo, frames, fps, window_s=3.0):
    """Track `frames` (BGR images, `fps` apart) with a fresh tracker; return (state, per-frame dets)."""
    for t in getattr(yolo.predictor, "trackers", None) or []:
        t.reset()   # fresh tracker per window (== a fresh YOLO per interval in training) without reloading weights
    dets = []
    for f in frames:
        r = yolo.track(f, **TRACK)[0]
        d = dets_from_result(r, yolo.names)
        for det, box in zip(d, r.boxes.xyxyn.tolist() if d else []):
            det["box"] = [round(v, 4) for v in box]   # for drawing only; build_state ignores it
        dets.append(d)
    return build_state(dets, fps, window_s), dets


def subsample(frames, k):
    """k frames at the centres of k equal time slots. Track them with fps = clip_fps * k / len(frames):
    then the frame gap build_state uses for speed is the true gap, and its frame-count durations
    ("close to ... for X s") top out at the window length, as with all 45 frames in training."""
    if k >= len(frames):
        return list(frames)
    n = len(frames)
    return [frames[min(n - 1, int((i + 0.5) * n / k))] for i in range(k)]


if __name__ == "__main__":
    assert [f for f in subsample(list(range(45)), 5)] == [4, 13, 22, 31, 40]   # 9 frames = 0.6 s apart at 15 fps
    assert subsample([1, 2], 5) == [1, 2]
    print("subsample ok")
