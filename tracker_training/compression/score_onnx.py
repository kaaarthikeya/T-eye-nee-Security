#!/usr/bin/env python3
"""Score an ONNX export against frozen Laya labels and the FP32 predictions."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from laya.onnx_agent import ONNXAgent

HANDOFF = Path(__file__).resolve().parents[1] / "tracker_handoff/tracker-dec02_handoff/tracker-dec02"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def f1_for_class(y_true, y_pred, positive):
    tp = sum(t == positive and p == positive for t, p in zip(y_true, y_pred))
    fp = sum(t != positive and p == positive for t, p in zip(y_true, y_pred))
    fn = sum(t == positive and p != positive for t, p in zip(y_true, y_pred))
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=HANDOFF / "final/checkpoint")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=HANDOFF / "data/test.jsonl")
    parser.add_argument("--fp32-predictions", type=Path,
                        default=HANDOFF / "handoff/predictions_candidate.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-states", type=int, default=0,
                        help="0 scores all rows; otherwise deterministic random subset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="States per predict_batch call; keep small to limit RAM")
    args = parser.parse_args()

    rows = read_jsonl(args.dataset)
    if args.max_states and args.max_states < len(rows):
        indices = sorted(random.Random(args.seed).sample(range(len(rows)), args.max_states))
        rows = [rows[i] for i in indices]
    fp32 = {(r["id"], r["question"]): r for r in read_jsonl(args.fp32_predictions)}
    questions = json.loads((args.bundle / "questions.json").read_text(encoding="utf-8"))

    started = time.perf_counter()
    agent = ONNXAgent(str(args.bundle), onnx_path=str(args.onnx))
    load_s = time.perf_counter() - started
    decisions = []
    infer_started = time.perf_counter()
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset + args.batch_size]
        results = agent.predict_batch([r["state"] for r in batch], questions)
        for row, result in zip(batch, results):
            for qid, answer in result["answers"].items():
                p_yes = float(answer.get("noul", 0.0))
                baseline = fp32.get((row["id"], qid))
                decisions.append({
                    "id": row["id"], "question": qid,
                    "p_yes": p_yes, "predicted": p_yes >= 0.5,
                    "expected": bool(row["expected"][qid]),
                    "fp32_p_yes": None if baseline is None else baseline["p_yes"],
                    "fp32_predicted": None if baseline is None else baseline["predicted"],
                })
    infer_s = time.perf_counter() - infer_started

    metrics = {}
    for qid in questions:
        subset = [d for d in decisions if d["question"] == qid]
        yt = [d["expected"] for d in subset]
        yp = [d["predicted"] for d in subset]
        fp = [d for d in subset if d["fp32_predicted"] is not None]
        metrics[qid] = {
            "n": len(subset),
            "accuracy": sum(t == p for t, p in zip(yt, yp)) / len(yt) if yt else None,
            "macro_f1": (f1_for_class(yt, yp, False) + f1_for_class(yt, yp, True)) / 2 if yt else None,
            "flips_vs_fp32": sum(d["predicted"] != d["fp32_predicted"] for d in fp),
            "mean_abs_p_yes_delta_vs_fp32": (
                sum(abs(d["p_yes"] - d["fp32_p_yes"]) for d in fp) / len(fp) if fp else None
            ),
        }
    emergency = [d for d in decisions if d["question"] == "is_emergency"]
    summary = {
        "onnx": str(args.onnx), "dataset": str(args.dataset),
        "states": len(rows), "decisions": len(decisions), "seed": args.seed,
        "batch_size": args.batch_size, "load_seconds": load_s,
        "inference_seconds": infer_s,
        "emergency_misses": sum(d["expected"] and not d["predicted"] for d in emergency),
        "emergency_positives": sum(d["expected"] for d in emergency),
        "emergency_false_alarms": sum(not d["expected"] and d["predicted"] for d in emergency),
        "emergency_negatives": sum(not d["expected"] for d in emergency),
        "by_question": metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with args.out.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
        for d in decisions:
            f.write(json.dumps(d) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
