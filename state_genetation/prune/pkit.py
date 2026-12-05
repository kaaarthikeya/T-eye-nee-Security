import sys, time
from pathlib import Path
sys.path.insert(0, r"C:\ondevice_ml\state_genetation")
import train_tracker as tt

HAND = Path(r"C:\ondevice_ml\state_genetation\tracker_handoff\tracker-dec02_handoff\tracker-dec02")
CKPT = Path(r"C:\ondevice_ml\state_genetation\tracker_handoff\tracker-dec02_checkpoint\tracker-dec02\final\checkpoint")
KEYS = tt.KEYS


def load_test(n=0, seed=0):
    rows = tt.read_jsonl(HAND / "data" / "test.jsonl")
    return tt.stratified_sample(rows, n, seed) if n else rows


def reference():
    return {(x["id"], x["question"]): x["p_yes"]
            for x in tt.read_jsonl(HAND / "handoff" / "predictions_candidate.jsonl")}


def score_model(model_dir, rows, device=None, bs=8):
    import torch
    from laya.agent import Agent
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("scoring on", device)
    agent = Agent(str(model_dir), device=device)
    agent.amp_enabled = False                      # FP32, as in the original scoring
    questions = rows[0]["questions"]
    t = time.time()
    res = agent.predict_batch([r["state"] for r in rows], questions, batch_size=bs, sort_by_length=True)
    dt = time.time() - t
    out = {}
    for r, x in zip(rows, res):
        for q in KEYS:
            out[(r["id"], q)] = float(x["answers"][q]["noul"])   # P(yes), rounded to 4 dp by Laya
    return out, {"seconds": dt, "states_per_s": len(rows) / dt}


def evaluate(p, rows, ref=None):
    m = tt.summarize({k: v >= 0.5 for k, v in p.items()}, rows)
    out = {"states": m["states"], "macro_f1": round(m["mean_macro_f1"], 4),
           "emergency_misses": "%d/%d" % (m["emergency_misses"], m["emergency_positives"]),
           "false_alarms": "%d/%d" % (m["emergency_false_alarms"], m["emergency_negatives"]),
           "triple_match": round(m["triple_match"], 4)}
    if ref:
        keys = [(r["id"], q) for r in rows for q in KEYS]
        d = [abs(p[k] - ref[k]) for k in keys]
        out.update(max_abs_diff=round(max(d), 5), mean_abs_diff=round(sum(d) / len(d), 6),
                   decision_flips=sum((p[k] >= .5) != (ref[k] >= .5) for k in keys))
    return out