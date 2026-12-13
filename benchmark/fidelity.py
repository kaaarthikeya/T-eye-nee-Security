"""Board vs PC state fidelity on the clips a live run saved (runs on the Mac).

  python benchmark/fidelity.py RUN_DIR [--yolo PATH]   # writes RUN_DIR/fidelity.json, prints a table
  python benchmark/fidelity.py --selftest

For each ticks.jsonl row with a clip, rebuild the state from every clip frame (clip_fps, normally the
training 15 fps) and compare it field by field with the board's 5-frame state.
"""
import argparse, json, re, sys
from pathlib import Path

FIELDS = ("people", "speeds", "close", "objects", "motion")
REPO = Path(__file__).resolve().parent.parent


def parse_state(s):
    """State string -> {people: int, speeds: [word per track], close: bool, objects: {cls}, motion: word}."""
    out = {"people": None, "speeds": [], "close": False, "objects": set(), "motion": None}
    for p in s.split(" | "):
        if p.startswith("People: "):
            out["people"] = int(p[8:])
        elif re.match(r"track\d+: ", p):
            out["speeds"].append(p.split(": ", 1)[1].split(", ")[0])
        elif re.match(r"track\d+ close to track\d+", p):
            out["close"] = True
        elif p.startswith("Objects: ") and p != "Objects: none":
            out["objects"] = {re.split(r" near |, ", o)[0] for o in p[9:].split("; ")}
        elif p.startswith("Motion: "):
            out["motion"] = p[8:]
    return out


def read_frames(path):
    import cv2
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return frames
        frames.append(f)


def fidelity(run, yolo_path):
    output = run / "fidelity.json"
    if (REPO / "benchmark/results").resolve() in output.resolve().parents:
        sys.exit("Saved results are read-only. Copy the run to benchmark/runs/ and run fidelity.py on the copy.")
    from ultralytics import YOLO
    from clipstate import clip_state
    yolo = YOLO(str(yolo_path))
    rows = []
    for line in (run / "ticks.jsonl").read_text().splitlines():
        t = json.loads(line) if line.strip() else {}
        if not t.get("clip"):
            continue
        pc, _ = clip_state(yolo, read_frames(run / t["clip"]), fps=t["clip_fps"])
        b, p = parse_state(t["state"]), parse_state(pc)
        rows.append({"tick": t["tick"], "board": t["state"], "pc": pc, "same": {k: b[k] == p[k] for k in FIELDS}})
    out = {"n": len(rows), "identical": sum(r["board"] == r["pc"] for r in rows),
           "fields": {k: sum(r["same"][k] for r in rows) for k in FIELDS}, "rows": rows}
    output.write_text(json.dumps(out, indent=2) + "\n")
    return out


def table(f):
    n = f["n"] or 1
    return "\n".join(["| clips | identical | " + " | ".join(FIELDS) + " |", "|" + "---|" * (2 + len(FIELDS)),
                      f"| {f['n']} | {f['identical'] / n:.0%} | "
                      + " | ".join(f"{f['fields'][k] / n:.0%}" for k in FIELDS) + " |"])


def selftest():
    from unittest import TestCase
    with TestCase().assertRaisesRegex(SystemExit, "benchmark/runs/"):
        fidelity(REPO / "benchmark/results/example", None)
    a = parse_state("Window: 3s | People: 0 | Objects: none | Motion: none")
    assert a == {"people": 0, "speeds": [], "close": False, "objects": set(), "motion": "none"}, a
    b = parse_state("Window: 3s | People: 2 | track1: moving fast, left to right, bottom-left | "
                    "track2: stationary, center | track1 close to track2 for 1.2s | Objects: none | Motion: high")
    assert b == {"people": 2, "speeds": ["moving fast", "stationary"], "close": True, "objects": set(),
                 "motion": "high"}, b
    c = parse_state("Window: 3s | People: 2 | track1: moving, top-right | track2: moving, center | "
                    "Objects: backpack near track2; car, no person nearby | Motion: medium")
    assert c == {"people": 2, "speeds": ["moving", "moving"], "close": False, "objects": {"backpack", "car"},
                 "motion": "medium"}, c
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
        sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--yolo", type=Path, default=REPO / "tracker_training/yolo11n.pt")
    a = ap.parse_args()
    print(table(fidelity(a.run_dir, a.yolo)))
