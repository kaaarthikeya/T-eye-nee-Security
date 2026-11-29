#!/usr/bin/env python3
"""
label_windows.py
Turn states.jsonl (from video_to_states.py) + labels.csv into Laya training files.

labels.csv columns:  video,label,start_s,end_s[,split]
  Abuse037_x264.mp4,abuse,1.2,8.2,train     -> event interval (rest of that video counts as normal)
  Normal_Videos_001_x264.mp4,normal,,,train -> whole video is normal
  Abuse099_x264.mp4,abuse,,,train           -> whole video abnormal, no times (weak, skipped by default)

Splits:
  --use-split   use the `split` column (train/val/test) from labels.csv  (writes train/val/test .jsonl)
  (default)     random split by video: --test-frac of videos go to test.jsonl

Usage:
  python label_windows.py states.jsonl labels.csv --out-dir data --use-split
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

NORMAL = "normal"

# Short descriptions Laya reads as the answer options. Do not edit after training starts.
DESCRIPTIONS = {
    "normal": "routine activity, nothing wrong",
    "abuse": "a person or animal being physically abused or harmed",
    "arrest": "police or security detaining or arresting a person",
    "arson": "a fire being deliberately set",
    "assault": "one person physically attacking another",
    "burglary": "a person breaking in or entering a place in order to steal",
    "explosion": "an explosion or blast",
    "fighting": "two or more people fighting each other",
    "roadaccidents": "a road or traffic accident",
    "robbery": "a person forcibly taking property from another person",
    "shooting": "a person firing a gun",
    "shoplifting": "a person stealing goods from a store",
    "stealing": "a person taking property that is not theirs",
    "vandalism": "a person deliberately damaging property",
}


def build_questions(classes):
    ordered = [NORMAL] + sorted(c for c in classes if c != NORMAL)
    return {
        "incident": {
            "type": "choice",
            "instructions": "What kind of incident, if any, is happening in this window?",
            "criteria": {c: DESCRIPTIONS.get(c, f"{c} incident") for c in ordered},
        },
        "needs_alert": {
            "type": "noul",
            "instructions": "Should an operator be alerted immediately?",
        },
    }


def load_labels(path):
    segs, splits, classes = defaultdict(list), {}, set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            v, label = r["video"].strip(), r["label"].strip().lower()
            s = float(r["start_s"]) if r.get("start_s") else None
            e = float(r["end_s"]) if r.get("end_s") else None
            segs[v].append((label, s, e))
            classes.add(label)
            if r.get("split"):
                splits[v] = r["split"].strip().lower()
    return segs, splits, classes


def label_window(segs, start, end, trust_whole=False):
    """Return (label, status). status: ok | ambiguous | weak | unlabeled"""
    if not segs:
        return None, "unlabeled"
    timed = [(l, s, e) for l, s, e in segs if s is not None and e is not None and l != NORMAL]
    whole = [l for l, s, e in segs if s is None or e is None]
    dur = max(end - start, 1e-6)
    if timed:
        best_label, best_ov, any_ov = None, 0.0, 0.0
        for l, s, e in timed:
            ov = max(0.0, min(end, e) - max(start, s)) / dur
            any_ov = max(any_ov, ov)
            if ov > best_ov:
                best_label, best_ov = l, ov
        if best_ov >= 0.5:
            return best_label, "ok"
        if any_ov > 0:
            return None, "ambiguous"   # window only partly touches an event
        return NORMAL, "ok"            # outside every labeled event interval
    if whole:
        if all(l == NORMAL for l in whole):
            return NORMAL, "ok"
        return whole[0], ("ok" if trust_whole else "weak")
    return None, "unlabeled"


def random_split(video, test_frac):
    h = int(hashlib.md5(video.encode()).hexdigest(), 16) % 1000
    return "test" if h < test_frac * 1000 else "train"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("states")
    ap.add_argument("labels")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--use-split", action="store_true", help="use the split column in labels.csv")
    ap.add_argument("--test-frac", type=float, default=0.2, help="(without --use-split) fraction of VIDEOS for test")
    ap.add_argument("--trust-whole-video", action="store_true",
                    help="treat whole-video abnormal labels as accurate (short clips that are entirely the event)")
    ap.add_argument("--include-weak", action="store_true", help="also use whole-video abnormal windows (noisy)")
    ap.add_argument("--max-normal-per-event", type=float, default=3.0,
                    help="TRAIN only: keep at most this many normal windows per event window (0 = keep all)")
    args = ap.parse_args()

    segs, splits, classes = load_labels(args.labels)
    questions = build_questions(classes)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, weak, stats = defaultdict(list), [], Counter()
    for line in open(args.states):
        r = json.loads(line)
        label, status = label_window(segs.get(r["video"]), r["start_s"], r["end_s"], args.trust_whole_video)
        stats[status] += 1
        if status == "weak":
            weak.append(r)
            if not args.include_weak:
                continue
        elif status != "ok":
            continue
        if args.use_split:
            split = splits.get(r["video"])
            if split not in ("train", "val", "test"):
                stats["no_split"] += 1
                continue
        else:
            split = random_split(r["video"], args.test_frac)
        rows[split].append({
            "state": r["state"],
            "questions": questions,
            "expected": {"incident": label, "needs_alert": label != NORMAL},
            "_video": r["video"], "_label": label,
        })

    # Balance the TRAIN split only. Val/test stay natural so results reflect real conditions.
    if args.max_normal_per_event > 0 and rows["train"]:
        ev = [x for x in rows["train"] if x["_label"] != NORMAL]
        nm = [x for x in rows["train"] if x["_label"] == NORMAL]
        cap = int(len(ev) * args.max_normal_per_event) if ev else len(nm)
        nm.sort(key=lambda x: hashlib.md5((x["state"] + x["_video"]).encode()).hexdigest())
        rows["train"] = ev + nm[:cap]

    for split in ("train", "val", "test"):
        items = rows.get(split, [])
        if not items and split == "val" and not args.use_split:
            continue
        with open(out / f"{split}.jsonl", "w") as f:
            for x in items:
                f.write(json.dumps({k: v for k, v in x.items() if not k.startswith("_")}) + "\n")
        print(f"{split:5s}: {len(items)} windows", dict(Counter(x["_label"] for x in items)),
              "| videos:", len({x["_video"] for x in items}))

    if weak:
        with open(out / "weak_review.jsonl", "w") as f:
            for r in weak:
                f.write(json.dumps(r) + "\n")
    print("status counts:", dict(stats))
    if stats["weak"] and not args.include_weak:
        print(f"{stats['weak']} windows from abnormal videos with no times were skipped -> {out/'weak_review.jsonl'}")


if __name__ == "__main__":
    main()