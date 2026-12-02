"""
Option A: video -> YOLO tracks -> text state -> Laya -> smoothed JSON.

Setup:  pip install ultralytics opencv-python
Run:    python camera_option_a.py
First run: look at the RAW RESULT print and paste it to me so we can fix to_probs().
"""
import json
import time
import cv2
import laya
from ultralytics import YOLO

SOURCE = "clip.mp4"            # file path, rtsp:// URL, or 0 for a webcam
CAMERA = "front_door"
SAMPLE_EVERY_S = 1.0           # how often to ask Laya
EMA_ALPHA = 0.4                # smoothing: higher = reacts faster, noisier
DOOR_ZONE = (0.55, 0.20, 1.00, 1.00)   # x1, y1, x2, y2 as fractions of the frame
WATCH_CLASSES = {0: "person", 2: "car", 24: "backpack", 26: "handbag", 28: "suitcase"}

# Neutral option names (not yes/no) so the model reads the input, not the label wording.
QUESTIONS = {
    "loitering": {
        "type": "choice",
        "instructions": "Is a person loitering near the door? Consider dwell time and movement.",
        "criteria": ["passing_through", "loitering"],
    },
    "unattended_item": {
        "type": "choice",
        "instructions": "Has a bag or item been left unattended?",
        "criteria": ["no_unattended_item", "unattended_item"],
    },
    "overall_activity": {
        "type": "choice",
        "instructions": "Classify the overall activity level for security review.",
        "criteria": ["normal", "needs_attention", "urgent"],
    },
}


class StateBuilder:
    """Turns raw detections into the short text block Laya reads."""

    def __init__(self):
        self.tracks = {}   # id -> dict(cls, first, last_pos, moved)

    def update(self, ts, frame_w, frame_h, boxes):
        seen = set()
        for tid, cls, (x1, y1, x2, y2) in boxes:
            cx, cy = (x1 + x2) / 2 / frame_w, (y1 + y2) / 2 / frame_h
            t = self.tracks.setdefault(tid, {"cls": cls, "first": ts, "pos": (cx, cy), "moved": 0.0})
            t["moved"] += abs(cx - t["pos"][0]) + abs(cy - t["pos"][1])
            t["pos"], t["last"] = (cx, cy), ts
            seen.add(tid)
        for tid in [k for k, v in self.tracks.items() if ts - v.get("last", ts) > 10]:
            del self.tracks[tid]   # forget tracks not seen for 10s

    def text(self, ts):
        hour = time.strftime("%H:%M", time.localtime(ts))
        lines = [f"camera: {CAMERA} | time: {hour}"]
        if not self.tracks:
            lines.append("tracks: none")
        for tid, t in sorted(self.tracks.items()):
            x1, y1, x2, y2 = DOOR_ZONE
            in_zone = x1 <= t["pos"][0] <= x2 and y1 <= t["pos"][1] <= y2
            dwell = int(t.get("last", ts) - t["first"])
            motion = "moving" if t["moved"] / max(dwell, 1) > 0.02 else "stationary"
            lines.append(f"{t['cls']}#{tid}: dwell {dwell}s, {motion}, "
                         f"{'in door zone' if in_zone else 'outside door zone'}")
        return "\n".join(lines)


def to_probs(result):
    """Pull {question: {option: prob}} out of Laya's result.
    The exact shape is unverified, so this tries common layouts and falls back to raw."""
    answers = result.get("answers", result) if isinstance(result, dict) else result
    out = {}
    for name, ans in answers.items():
        if isinstance(ans, dict):
            for key in ("probs", "probabilities", "scores", "distribution"):
                if isinstance(ans.get(key), dict):
                    out[name] = ans[key]
                    break
            else:
                out[name] = ans
        else:
            out[name] = ans
    return out


def smooth(prev, new):
    """Exponential moving average over {question: {option: prob}}."""
    if not prev:
        return new
    for q, opts in new.items():
        if isinstance(opts, dict) and isinstance(prev.get(q), dict):
            for k, v in opts.items():
                if isinstance(v, (int, float)) and isinstance(prev[q].get(k), (int, float)):
                    opts[k] = EMA_ALPHA * v + (1 - EMA_ALPHA) * prev[q][k]
    return new


def main():
    agent = laya.load("convaiinnovations/laya-typed-decisions", device="cuda")
   # detector = YOLO("yolov8n.pt")
    detector = YOLO("yolo11n.pt")
    cap = cv2.VideoCapture(SOURCE)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    stride = max(int(fps * SAMPLE_EVERY_S), 1)
    state_builder, smoothed, i, first_print = StateBuilder(), None, 0, True

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % stride:
            continue
        ts = time.time() if isinstance(SOURCE, int) or str(SOURCE).startswith("rtsp") else i / fps
        h, w = frame.shape[:2]

        det = detector.track(frame, persist=True, classes=list(WATCH_CLASSES), verbose=False)[0]
        boxes = []
        if det.boxes.id is not None:
            for tid, cls, xyxy in zip(det.boxes.id.int().tolist(),
                                      det.boxes.cls.int().tolist(),
                                      det.boxes.xyxy.tolist()):
                boxes.append((tid, WATCH_CLASSES[cls], xyxy))
        state_builder.update(ts, w, h, boxes)
        state = state_builder.text(ts)

        t0 = time.perf_counter()
        result = agent.predict(state, QUESTIONS)
        latency_ms = (time.perf_counter() - t0) * 1000

        if first_print:
            print("STATE:\n", state, "\nRAW RESULT:\n", result, "\n")
            first_print = False

        smoothed = smooth(smoothed, to_probs(result))
        print(json.dumps({"frame": i, "latency_ms": round(latency_ms, 1),
                          "probabilities": smoothed}, default=str))
    print(type(agent))
    print([a for a in dir(agent) if not a.startswith("_")])
    import inspect
    # print(agent.backend)
    # print([n for n, _ in agent.model.named_children()])
    # print(inspect.getsource(type(agent).predict))
    # print(inspect.getsource(type(agent).decide))
    # enc = agent.model.encoder
    # print(type(enc))
    # print(inspect.signature(enc.forward))
    # print(inspect.signature(agent.model.forward))
    # print(inspect.getsource(type(agent).predict_batch))
    
if __name__ == "__main__":
    main()