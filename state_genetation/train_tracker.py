"""Tracker-state training driver for Laya (implements model_training_data/trainingPlanFinal.md).

Modes (run from the repo root):

    python state_genetation/train_tracker.py prepare --run-dir RUN
    python state_genetation/train_tracker.py pilot   --run-dir RUN
    python state_genetation/train_tracker.py run     --run-dir RUN --deadline YYYY-MM-DDTHH:MM

prepare  verifies the input hash, builds the deduplicated 80/10/10 split, freezes the board
         sample, pins the Laya base snapshot (commit + SHA-256), and runs Laya's dry-run loader
         and a tokenizer-budget check. It does not use the GPU. Re-running it re-verifies.
pilot    300 training states x 1 epoch, FP32 save, reload in a fresh process, score 1,000
         validation states; records rates, timings and peak memory/disk for the run budget.
run      six-trial sweep -> automatic final fit on train+val -> locked candidate scored once
         on test, with base, majority and lookup baselines. Restartable with the same run
         directory and deadline: completed work is reused when hashes and settings match.

Every fit runs in its own child process and every score reloads the checkpoint in a fresh
child process. Checkpoints are written in FP32 (Laya 0.4.8's stock saver casts to FP16).
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA_DIR = HERE / "model_training_data" / "labeled"
DEFAULT_DATA = DATA_DIR / "all_data.jsonl"
DEFAULT_ZIP = DATA_DIR / "all_data.zip"
INPUT_SHA256 = "6317f29edb6414b74d5d268a9a3f45f2dbe424a66317ba2fef4cd376b5687ee0"
META = REPO / "live_bench/results/20261122T191952Z_t1_policy_scenes/meta.json"
BASE_REPO = "convaiinnovations/laya"
BASE_FILES = ("rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*")
LAYA_VERSION = "0.4.8"
# Committed record of the first prepare (base commit + file hashes); any machine reproduces it exactly.
TEAM_PIN = HERE / "tracker_pin.json"
KEYS = ("is_emergency", "is_expected_activity", "requires_employee_intervention")

# Counts the plan requires before any GPU time is spent.
EXPECTED = {
    "source_rows": 195623,
    "distinct": {"train": 68724, "val": 8591, "test": 8590},
    "emergency": {"train": 3392, "val": 424, "test": 424},
    "max_state_chars": 506,
}
BOARD_N = 30
PILOT_TRAIN, PILOT_VAL = 300, 1000
LRS = (2.5e-5, 1e-5, 5e-5)
GRID = [(lr, 1) for lr in LRS] + [(lr, 2) for lr in LRS]   # nine epochs in total
BATCH_LADDER = [(8, 8), (4, 16), (2, 32)]                   # effective batch 64 throughout
FIXED = dict(loss="soft-ce", head_lr=1e-4, weight_decay=0.01, freeze_encoder=False, seed=0,
             calib_frac=0.1, calib_max=400)                  # Laya defaults: cosine decay, calibration in pool
MIN_SAMPLE = 2000          # below this the full grid is not attempted (default trial only)
SAFETY = 1.15              # multiplier on every measured-rate estimate
FIXED_TAIL_S = 600         # CPU baselines, metrics, packaging
SMOKE = dict(sample=48, val=60, final=96, test=60)


# ------------------------------------------------------------------------------ utilities

def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dir_size(path):
    path = Path(path)
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def now_local():
    return datetime.now().astimezone()


def fmt_s(seconds):
    seconds = int(max(0, seconds))
    return "%dh%02dm%02ds" % (seconds // 3600, seconds % 3600 // 60, seconds % 60)


def triple(row):
    return tuple(bool(row["expected"][k]) for k in KEYS)


def package_versions():
    from importlib import metadata
    out = {"python": sys.version.split()[0]}
    for name in ("laya", "torch", "transformers", "tokenizers", "safetensors", "huggingface_hub",
                 "numpy", "scikit-learn"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    try:
        import torch
        out["torch_hip"] = getattr(torch.version, "hip", None)
        out["torch_cuda"] = getattr(torch.version, "cuda", None)
    except Exception:
        pass
    return out


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


@contextlib.contextmanager
def logged(run_dir, mode):
    logs = Path(run_dir) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / ("%s-%s.log" % (mode, datetime.now().strftime("%Y%m%dT%H%M%S")))
    with open(path, "w", encoding="utf-8") as f:
        with contextlib.redirect_stdout(Tee(sys.__stdout__, f)), contextlib.redirect_stderr(Tee(sys.__stderr__, f)):
            print("log:", path, flush=True)
            yield path


def stratified_sample(rows, n, seed=0):
    """n rows drawn with Random(seed), allocated across answer triples by largest remainder.

    Deterministic: triples in sorted order, rows in each triple sorted by id, ties in the
    remainder broken by sorted triple order. Returned sorted by id.
    """
    if n >= len(rows):
        return sorted(rows, key=lambda r: r["id"])
    groups = defaultdict(list)
    for r in rows:
        groups[triple(r)].append(r)
    keys = sorted(groups)
    total = len(rows)
    exact = {k: n * len(groups[k]) / total for k in keys}
    quota = {k: int(math.floor(exact[k])) for k in keys}
    left = n - sum(quota.values())
    for k in sorted(keys, key=lambda k: (-(exact[k] - quota[k]), keys.index(k)))[:left]:
        quota[k] += 1
    rng = random.Random(seed)
    out = []
    for k in keys:
        members = sorted(groups[k], key=lambda r: r["id"])
        out.extend(rng.sample(members, quota[k]))
    return sorted(out, key=lambda r: r["id"])


# ---------------------------------------------------------------------------- metrics

def _div(a, b):
    return a / b if b else 0.0


def question_metrics(expected, predicted):
    tp = sum(e and p for e, p in zip(expected, predicted))
    tn = sum((not e) and (not p) for e, p in zip(expected, predicted))
    fp = sum((not e) and p for e, p in zip(expected, predicted))
    fn = sum(e and (not p) for e, p in zip(expected, predicted))
    yes = {"precision": _div(tp, tp + fp), "recall": _div(tp, tp + fn), "f1": _div(2 * tp, 2 * tp + fp + fn)}
    no = {"precision": _div(tn, tn + fn), "recall": _div(tn, tn + fp), "f1": _div(2 * tn, 2 * tn + fn + fp)}
    n = len(expected)
    return {"n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "yes": yes, "no": no,
            "macro_f1": (yes["f1"] + no["f1"]) / 2,
            "balanced_accuracy": (yes["recall"] + no["recall"]) / 2,
            "accuracy": _div(tp + tn, n)}


def summarize(predictions, rows, ids=None):
    """Metrics from {(id, question): bool} against rows' expected answers, optionally on ids only."""
    keep = [r for r in rows if ids is None or r["id"] in ids]
    by_q = {}
    for q in KEYS:
        exp = [bool(r["expected"][q]) for r in keep]
        pred = [bool(predictions[(r["id"], q)]) for r in keep]
        by_q[q] = question_metrics(exp, pred)
    em = by_q["is_emergency"]
    return {"states": len(keep), "mean_macro_f1": sum(m["macro_f1"] for m in by_q.values()) / len(KEYS),
            "emergency_positives": em["tp"] + em["fn"], "emergency_misses": em["fn"],
            "emergency_negatives": em["tn"] + em["fp"], "emergency_false_alarms": em["fp"],
            "emergency_recall": em["yes"]["recall"],
            "triple_match": _div(sum(all(predictions[(r["id"], q)] == bool(r["expected"][q]) for q in KEYS)
                                     for r in keep), len(keep)),
            "by_question": by_q}


def load_predictions(path):
    out = {}
    for row in read_jsonl(path):
        out[(row["id"], row["question"])] = bool(row["predicted"])
    return out


# ------------------------------------------------------------------------ child processes

def run_child(argv, log_path, timeout=None):
    """Run a child Python process, streaming its output to the console and to log_path."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1")
    cmd = [sys.executable, "-u", str(Path(__file__).resolve())] + [str(a) for a in argv]
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", env=env, cwd=str(REPO))

        def pump():
            for line in proc.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write("    | " + line)
                sys.stdout.flush()

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            proc.wait()
        reader.join(timeout=10)
    return {"returncode": proc.returncode, "timed_out": timed_out, "wall_s": time.time() - start}


def gpu_peak(torch, device):
    if device.startswith("cuda") and torch.cuda.is_available():
        return {"gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}
    return {}


def ram_peak():
    try:
        import psutil
        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None) or getattr(info, "rss", None)
        return {"ram_peak_gb": peak / 1e9}
    except Exception:
        return {}


def save_checkpoint_fp32(model, tok, cfg, path):
    """Laya's checkpoint layout with the live FP32 master weights (stock saver casts to FP16).

    Laya's per-epoch `checkpoint_latest` copy is skipped: it is not used for resume and would
    cost another full FP32 copy on disk.
    """
    import torch
    from safetensors.torch import save_file
    if os.path.basename(os.path.normpath(path)) == "checkpoint_latest":
        return
    os.makedirs(path, exist_ok=True)
    weights = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point() and v.dtype != torch.float32:
            raise RuntimeError("live weight %s is %s, not float32; refusing to save" % (k, v.dtype))
        weights[k] = v.detach().to("cpu", copy=True).contiguous()
    save_file(weights, os.path.join(path, "model.safetensors"))
    model.encoder.config.save_pretrained(os.path.join(path, "encoder"))
    tok.save_pretrained(os.path.join(path, "tokenizer"))
    tmp = os.path.join(path, "rl_agent_config.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, os.path.join(path, "rl_agent_config.json"))


def child_fit(spec_path):
    """Hidden mode `_fit`: one Laya fine-tune from the base, saved in FP32."""
    t_proc = time.time()
    spec = load_json(spec_path)
    import torch
    import laya.train as lt
    timings = {}
    orig_train, orig_save = lt.train_model, save_checkpoint_fp32

    def timed_train(*a, **k):
        timings["startup_s"] = time.time() - t_proc
        t = time.time()
        try:
            return orig_train(*a, **k)
        finally:
            timings["train_loop_s"] = time.time() - t

    def timed_save(model, tok, cfg, path):
        t = time.time()
        orig_save(model, tok, cfg, path)
        if os.path.basename(os.path.normpath(path)) != "checkpoint_latest":
            timings["save_s"] = timings.get("save_s", 0.0) + time.time() - t

    lt.train_model, lt.save_checkpoint = timed_train, timed_save
    if spec["device"].startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    result = {"spec": spec, "status": "started"}
    try:
        config = lt.TrainConfig(**spec["config"])
        summary = lt.finetune(data=spec["data"], model_dir=spec["base"], output_dir=spec["out"],
                              config=config, device=spec["device"])
        result.update(status="complete", epoch_loss=summary["epoch_loss"],
                      train_items=summary["train_items"], calibration_items=summary["calibration_items"],
                      skipped=summary["skipped"], temperature=summary["temperature"])
    except Exception as e:  # noqa: BLE001 -- recorded and turned into an exit code
        text = "%s: %s" % (type(e).__name__, e)
        oom = isinstance(e, getattr(torch, "OutOfMemoryError", ())) or "out of memory" in text.lower()
        result.update(status="oom" if oom else "failed", error=text)
        print("FIT FAILED:", text, flush=True)
    result.update(timings=timings, total_s=time.time() - t_proc, **gpu_peak(torch, spec["device"]), **ram_peak())
    save_json(spec["result"], result)
    sys.exit({"complete": 0, "oom": 3}.get(result["status"], 2))


def child_score(spec_path):
    """Hidden mode `_score`: reload a checkpoint in this fresh process and score states.

    Scores in FP32 (no autocast) and keeps P(yes) unrounded; Laya's own output rounds it to
    4 decimals. Fails if any state or question would be truncated.
    """
    t_proc = time.time()
    spec = load_json(spec_path)
    import numpy as np
    import torch
    from laya.agent import Agent, _option_logits
    from laya.common import QTYPES, temp_bucket, unpermute_probs

    class ExactAgent(Agent):
        def _decode_answers(self, logits, act, items, ids, internal, offset, lang=None):
            answers = super()._decode_answers(logits, act, items, ids, internal, offset)
            raw = _option_logits(logits, items, offset)
            for j, qid in enumerate(ids):
                k = len(items[j]["markers"])
                qt = QTYPES[internal[qid]["t"]]
                scale = self.temperature_by_options.get(temp_bucket(qt, k), self.temperature[qt])
                z = np.asarray(raw[j], dtype=np.float64) / scale
                p = np.exp(z - z.max())
                p = unpermute_probs(p / p.sum(), internal[qid].get("option_order"))
                answers[qid]["p_yes_exact"] = float(p[1])
            return answers

    rows = read_jsonl(spec["data"])
    questions = rows[0]["questions"]
    if any(r["questions"] != questions for r in rows):
        raise SystemExit("rows carry different question definitions")
    if spec["device"].startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    agent = ExactAgent(spec["model"], device=spec["device"])
    agent.amp_enabled = False          # FP32 forward passes
    if spec["device"].startswith("cuda"):
        torch.cuda.synchronize()
    load_s = time.time() - t0
    t1 = time.time()
    bs = int(spec["batch_size"])
    results = agent.predict_batch([r["state"] for r in rows], questions, batch_size=bs,
                                  sort_by_length=1 < bs < len(rows))
    if spec["device"].startswith("cuda"):
        torch.cuda.synchronize()
    score_s = time.time() - t1
    bad, out = [], []
    for row, res in zip(rows, results):
        usage = res.get("usage", {})
        if usage.get("truncated") or usage.get("options") or usage.get("state_tokens_dropped", 0):
            bad.append(row["id"])
        for q in KEYS:
            p = res["answers"][q]["p_yes_exact"]
            if not (math.isfinite(p) and 0.0 <= p <= 1.0):
                bad.append(row["id"])
            out.append({"id": row["id"], "question": q, "p_yes": p, "predicted": p >= 0.5,
                        "expected": bool(row["expected"][q]),
                        "answer": {k: v for k, v in res["answers"][q].items() if k != "p_yes_exact"}})
    pred_sha = write_jsonl(spec["out"], out)
    probs = [r["p_yes"] for r in out]
    result = {"status": "complete" if not bad else "failed", "states": len(rows), "probabilities": len(probs),
              "all_finite_in_unit_interval": all(math.isfinite(p) and 0 <= p <= 1 for p in probs),
              "problem_ids": sorted(set(bad))[:20], "load_s": load_s, "score_s": score_s,
              "states_per_s": len(rows) / score_s if score_s else None, "batch_size": bs,
              "precision": "fp32", "predictions_sha256": pred_sha, "total_s": time.time() - t_proc,
              **gpu_peak(torch, spec["device"]), **ram_peak()}
    save_json(spec["result"], result)
    print("scored %d states in %.1fs (%.1f states/s), reload %.1fs%s"
          % (len(rows), score_s, result["states_per_s"] or 0, load_s, "" if not bad else ", PROBLEMS"), flush=True)
    sys.exit(0 if not bad else 2)


def fit(run_dir, base, data, out_dir, config, device, timeout=None):
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    spec = {"base": str(base), "data": str(data), "out": str(out_dir), "config": config, "device": device,
            "result": str(out_dir.parent / (out_dir.name + "_fit.json"))}
    spec_path = out_dir.parent / (out_dir.name + "_fit_spec.json")
    save_json(spec_path, spec)
    proc = run_child(["_fit", spec_path], out_dir.parent / (out_dir.name + "_fit.log"), timeout)
    result = load_json(spec["result"]) if Path(spec["result"]).exists() else {"status": "failed"}
    if proc["timed_out"]:
        result["status"] = "timed_out"
    result["wall_s"] = proc["wall_s"]
    return result


def score(run_dir, model, data, out, device, batch_size, timeout=None):
    out = Path(out)
    spec = {"model": str(model), "data": str(data), "out": str(out), "device": device,
            "batch_size": batch_size, "result": str(out.with_name(out.stem + "_score.json"))}
    spec_path = out.with_name(out.stem + "_score_spec.json")
    save_json(spec_path, spec)
    proc = run_child(["_score", spec_path], out.with_name(out.stem + "_score.log"), timeout)
    result = load_json(spec["result"]) if Path(spec["result"]).exists() else {"status": "failed"}
    if proc["timed_out"]:
        result["status"] = "timed_out"
    result["wall_s"] = proc["wall_s"]
    return result


def checkpoint_dtypes(ckpt):
    from safetensors import safe_open
    counts = Counter()
    with safe_open(str(Path(ckpt) / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            counts[f.get_slice(k).get_dtype()] += 1
    return dict(counts)


def encoder_change(base, ckpt):
    """How many encoder tensors differ from the base (compared in FP32)."""
    from safetensors import safe_open
    changed, total, max_diff = 0, 0, 0.0
    with safe_open(str(Path(base) / "model.safetensors"), framework="pt") as b, \
            safe_open(str(Path(ckpt) / "model.safetensors"), framework="pt") as c:
        for k in c.keys():
            if not k.startswith("encoder."):
                continue
            x, y = b.get_tensor(k), c.get_tensor(k)
            if not y.is_floating_point():
                continue
            total += 1
            d = float((y.float() - x.float()).abs().max())
            max_diff = max(max_diff, d)
            changed += d > 0
    return {"encoder_tensors": total, "encoder_tensors_changed": changed, "encoder_max_abs_diff": max_diff}


def verify_fp32(ckpt):
    dtypes = checkpoint_dtypes(ckpt)
    floats = {k: v for k, v in dtypes.items() if k.startswith(("F", "BF"))}
    return {"dtypes": dtypes, "all_float_f32": set(floats) == {"F32"}}


# ---------------------------------------------------------------------------- prepare

def portable_hashes(data_dir, hashes):
    """File hashes that agree across operating systems.

    JSONL files are written with "
" everywhere, so their bytes are compared. JSON files are
    written in text mode (CRLF on Windows), so they are compared by canonical content.
    """
    return {k: sha256_text(canon(load_json(Path(data_dir) / k))) if k.endswith(".json") else v
            for k, v in hashes.items()}


def ensure_input(data_path):
    data_path = Path(data_path)
    if not data_path.exists():
        if data_path.resolve() != DEFAULT_DATA.resolve() or not DEFAULT_ZIP.exists():
            raise SystemExit("input not found: %s" % data_path)
        import zipfile
        print("extracting", DEFAULT_ZIP, flush=True)
        with zipfile.ZipFile(DEFAULT_ZIP) as z:
            z.extract("all_data.jsonl", DATA_DIR)
    digest = sha256_file(data_path)
    if digest != INPUT_SHA256:
        raise SystemExit("Input hash differs from the planned dataset: %s" % digest)
    return data_path, digest


def board_questions():
    questions = load_json(META)["questions"]
    if tuple(questions) != KEYS:
        raise SystemExit("board questions are %r, expected %r" % (tuple(questions), KEYS))
    return questions


def build_split(source_rows):
    by_text = {}
    conflicts = []
    for r in source_rows:
        if set(KEYS) - set(r) or "state" not in r:
            raise SystemExit("row is missing fields: %r" % (r,))
        t = tuple(r[k] for k in KEYS)
        if any(type(v) is not bool for v in t):
            raise SystemExit("non-boolean label in row: %r" % (r,))
        old = by_text.setdefault(r["state"], t)
        if old != t:
            conflicts.append(r["state"])
    if conflicts:
        raise SystemExit("%d texts have conflicting labels, e.g. %r" % (len(set(conflicts)), conflicts[0]))
    groups = defaultdict(list)
    for text, t in by_text.items():
        groups[t].append(text)
    rng = random.Random(0)
    split = {"train": [], "val": [], "test": []}
    for t in sorted(groups):
        texts = sorted(groups[t])
        rng.shuffle(texts)
        n = len(texts)
        a, b = round(0.8 * n), round(0.9 * n)
        for name, part in (("train", texts[:a]), ("val", texts[a:b]), ("test", texts[b:])):
            split[name].extend((text, t) for text in part)
    return split, by_text


def tokenizer_budget_check(base_dir, rows):
    """Zero omitted tokens: every complete question head and every state fit the budgets."""
    from transformers import AutoTokenizer
    from laya.agent import Agent
    from laya.common import build_head, encode_text, render_options, serialize_state
    cfg = load_json(Path(base_dir) / "rl_agent_config.json")
    max_len, head_max_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    tok = AutoTokenizer.from_pretrained(str(Path(base_dir) / "tokenizer"))
    questions = rows[0]["questions"]
    heads, report = {}, {"max_len": max_len, "head_max_len": head_max_len, "questions": {}}
    for qid, qdef in questions.items():
        Agent._check_question(qid, qdef)
        q = Agent._to_internal(qdef)
        ids, markers, stats = build_head(tok, q, head_max_len)
        m = tok.mask_token
        full = [tok.cls_token_id] + encode_text(tok, "%s question: %s" % (q["t"], str(q["ins"]).replace(m, " ")),
                                                add_special_tokens=False)["input_ids"] + [tok.sep_token_id]
        for opt in render_options(q):
            full += [tok.mask_token_id] + encode_text(tok, " " + opt.replace(m, " "), add_special_tokens=False)["input_ids"]
        full.append(tok.sep_token_id)
        omitted = len(full) - len(ids) if full != ids else 0
        if full != ids and omitted == 0:
            omitted = 1   # same length, different tokens: still a cut
        heads[qid] = len(ids)
        report["questions"][qid] = {"head_tokens": len(ids), "untruncated_head_tokens": len(full),
                                    "omitted_tokens": omitted, "options": stats["options"],
                                    "options_distinct": stats["options_distinct"],
                                    "state_room": max(0, max_len - len(ids) - 1)}
    t0 = time.time()
    worst = {"tokens": 0, "id": None}
    dropped_states = 0
    for r in rows:
        n = len(encode_text(tok, serialize_state(r["state"]).replace(tok.mask_token, " "),
                            add_special_tokens=False)["input_ids"])
        if n > worst["tokens"]:
            worst = {"tokens": n, "id": r["id"]}
        if any(n > max(0, max_len - h - 1) for h in heads.values()):
            dropped_states += 1
    report.update(states_checked=len(rows), states_with_omitted_tokens=dropped_states,
                  longest_state_tokens=worst["tokens"], longest_state_id=worst["id"],
                  tokenize_states_per_s=len(rows) / max(1e-9, time.time() - t0))
    report["ok"] = dropped_states == 0 and all(
        v["omitted_tokens"] == 0 and v["options_distinct"] == v["options"] for v in report["questions"].values())
    return report


def pin_base(run_dir):
    """Download the English Laya checkpoint at an exact commit into RUN/base, once."""
    from huggingface_hub import HfApi, snapshot_download
    base = Path(run_dir) / "base"
    pin_path = Path(run_dir) / "base_pin.json"
    if pin_path.exists() and base.exists():
        pin = load_json(pin_path)
        for rel, digest in pin["files_sha256"].items():
            if sha256_file(base / rel) != digest:
                raise SystemExit("base snapshot file changed since it was pinned: %s" % rel)
        print("base snapshot verified at commit", pin["commit"], flush=True)
        return base, pin
    team = load_json(TEAM_PIN) if TEAM_PIN.exists() else None
    commit = team["base"]["commit"] if team else HfApi().model_info(BASE_REPO).sha
    print("pinning %s at commit %s" % (BASE_REPO, commit), flush=True)
    snapshot_download(BASE_REPO, revision=commit, allow_patterns=list(BASE_FILES), local_dir=str(base))
    downloaded = {p.relative_to(base).as_posix(): sha256_file(p) for p in sorted(base.rglob("*"))
                  if p.is_file() and ".cache" not in p.relative_to(base).parts}
    # Laya patches tokenizer_config.json on first load; do it now so the frozen hashes are stable.
    from laya.agent import _fix_tokenizer_config
    _fix_tokenizer_config(str(base))
    frozen = {p.relative_to(base).as_posix(): sha256_file(p) for p in sorted(base.rglob("*"))
              if p.is_file() and ".cache" not in p.relative_to(base).parts}
    pin = {"repo": BASE_REPO, "commit": commit, "files_sha256": frozen,
           "downloaded_sha256": downloaded,
           "patched_by_laya_tokenizer_fix": sorted(k for k in frozen if frozen[k] != downloaded.get(k)),
           "weights_sha256": frozen["model.safetensors"], "config": load_json(base / "rl_agent_config.json"),
           "weights_dtypes": checkpoint_dtypes(base), "pinned_at": now_local().isoformat()}
    if team and frozen != team["base"]["files_sha256"]:
        bad = sorted(k for k in set(frozen) | set(team["base"]["files_sha256"])
                     if frozen.get(k) != team["base"]["files_sha256"].get(k))
        raise SystemExit("downloaded base differs from %s: %s" % (TEAM_PIN.name, bad))
    save_json(pin_path, pin)
    return base, pin


def cmd_prepare(args):
    run_dir = args.run_dir
    import laya
    if laya.__version__ != LAYA_VERSION:
        raise SystemExit("laya %s is installed; the plan pins %s" % (laya.__version__, LAYA_VERSION))
    data_path, digest = ensure_input(args.data)
    print("input sha256 ok:", digest, flush=True)
    source = read_jsonl(data_path)
    if len(source) != EXPECTED["source_rows"]:
        raise SystemExit("source has %d rows, expected %d" % (len(source), EXPECTED["source_rows"]))
    questions = board_questions()
    split, by_text = build_split(source)
    if any("Site policy" in t or "Observation:" in t for t in by_text):
        raise SystemExit("a state carries the policy prefix")
    max_chars = max(len(t) for t in by_text)

    rows = {name: [{"id": sha256_text(text), "state": text, "questions": questions,
                    "expected": dict(zip(KEYS, t))} for text, t in part] for name, part in split.items()}
    ids = {name: {r["id"] for r in part} for name, part in rows.items()}
    if sum(len(v) for v in ids.values()) != len(by_text):
        raise SystemExit("state id collision")
    shared = {f"{a}/{b}": len(ids[a] & ids[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    counts = {name: {"distinct": len(part), "emergency": sum(r["expected"]["is_emergency"] for r in part),
                     "decisions": len(part) * len(KEYS)} for name, part in rows.items()}
    print("split:", json.dumps(counts), "shared:", shared, "longest state chars:", max_chars, flush=True)
    problems = []
    for name in rows:
        if counts[name]["distinct"] != EXPECTED["distinct"][name]:
            problems.append("%s distinct %d != %d" % (name, counts[name]["distinct"], EXPECTED["distinct"][name]))
        if counts[name]["emergency"] != EXPECTED["emergency"][name]:
            problems.append("%s emergency %d != %d" % (name, counts[name]["emergency"], EXPECTED["emergency"][name]))
    if any(shared.values()):
        problems.append("states shared between splits: %r" % shared)
    if max_chars != EXPECTED["max_state_chars"]:
        problems.append("longest state %d chars != %d" % (max_chars, EXPECTED["max_state_chars"]))
    if problems:
        raise SystemExit("split check failed: " + "; ".join(problems))

    data_dir = run_dir / "data"
    hashes = {}
    for name, part in rows.items():
        hashes[name + ".jsonl"] = write_jsonl(data_dir / (name + ".jsonl"), part)
    save_json(data_dir / "questions.json", questions)
    hashes["questions.json"] = sha256_file(data_dir / "questions.json")

    test_sorted = sorted(rows["test"], key=lambda r: (len(r["state"]), r["state"]))
    n = len(test_sorted)
    board_idx = [round(i * (n - 1) / (BOARD_N - 1)) for i in range(BOARD_N)]
    board = [dict(test_sorted[i], board_index=k, test_sorted_index=i) for k, i in enumerate(board_idx)]
    if len({r["id"] for r in board}) != BOARD_N or board_idx[0] != 0 or board_idx[-1] != n - 1:
        raise SystemExit("board sample is not 30 distinct test states including both endpoints")
    hashes["board_sample.jsonl"] = write_jsonl(data_dir / "board_sample.jsonl", board)
    print("board sample: 30 distinct test states, lengths %d..%d chars"
          % (len(board[0]["state"]), len(board[-1]["state"])), flush=True)

    if TEAM_PIN.exists():
        team = load_json(TEAM_PIN)
        portable = portable_hashes(data_dir, hashes)
        if portable != team["files_sha256"]:
            raise SystemExit("prepared files differ from %s: %s" % (TEAM_PIN.name, sorted(
                k for k in set(portable) | set(team["files_sha256"]) if portable.get(k) != team["files_sha256"].get(k))))
        print("prepared files match %s (JSONL byte for byte, JSON by content)" % TEAM_PIN.name, flush=True)
    base, pin = pin_base(run_dir)

    from laya.train import TrainConfig, dry_run
    loader = {}
    for name in rows:
        s = dry_run(str(data_dir / (name + ".jsonl")), str(base), TrainConfig(loss="soft-ce"))
        loader[name] = {k: s[k] for k in ("rows_read", "valid_items", "train_items", "calibration_items",
                                          "skipped", "max_len", "head_max_len")}
        if s["valid_items"] != counts[name]["decisions"] or s["skipped"]:
            raise SystemExit("Laya loader: %s gave %d valid items (expected %d), skipped %r"
                             % (name, s["valid_items"], counts[name]["decisions"], s["skipped"]))
    budget = tokenizer_budget_check(base, [r for part in rows.values() for r in part])
    print("tokenizer budget:", json.dumps({k: v for k, v in budget.items() if k != "questions"}), flush=True)
    if not budget["ok"]:
        raise SystemExit("tokenizer budget check failed: %s" % json.dumps(budget, indent=2))

    manifest = {"plan": "model_training_data/trainingPlanFinal.md", "input": {"path": str(data_path), "sha256": digest,
                                                         "source_rows": len(source)},
                "distinct_states": len(by_text), "longest_state_chars": max_chars, "counts": counts,
                "shared_states_between_splits": shared, "split_rule": "Random(0); triples sorted; texts sorted then "
                "shuffled per triple; cut at round(0.8n), round(0.9n)", "state_id": "sha256(utf-8 state text)",
                "files_sha256": hashes, "board_sample": {"indices_in_test_sorted_by_length_text": board_idx,
                                                         "ids": [r["id"] for r in board]},
                "base": {"dir": "base", "repo": pin["repo"], "commit": pin["commit"],
                         "weights_sha256": pin["weights_sha256"], "files_sha256": pin["files_sha256"]},
                "laya_dry_run": loader, "tokenizer_budget": budget, "versions": package_versions(),
                "questions_source": str(META.relative_to(REPO).as_posix())}
    mpath = run_dir / "manifest.json"
    if mpath.exists():
        old = load_json(mpath)
        for key in ("input", "counts", "files_sha256", "board_sample"):
            a, b = old[key], manifest[key]
            if key == "input":  # where the file lives may change (e.g. after a folder move); its hash may not
                a, b = {k: v for k, v in a.items() if k != "path"}, {k: v for k, v in b.items() if k != "path"}
            if canon(a) != canon(b):
                raise SystemExit("prepare output differs from the frozen manifest (%s); "
                                 "use a new run directory for a data revision" % key)
        if canon(old["base"]) != canon(manifest["base"]):
            raise SystemExit("base pin differs from the frozen manifest")
        manifest["prepared_at"] = old.get("prepared_at")
        manifest["reverified_at"] = now_local().isoformat()
    else:
        manifest["prepared_at"] = now_local().isoformat()
    save_json(mpath, manifest)
    print("PREPARE PASSED:", mpath, flush=True)


def load_manifest(run_dir):
    mpath = run_dir / "manifest.json"
    if not mpath.exists():
        raise SystemExit("no manifest in %s: run prepare first" % run_dir)
    manifest = load_json(mpath)
    for name, digest in manifest["files_sha256"].items():
        if sha256_file(run_dir / "data" / name) != digest:
            raise SystemExit("prepared file changed: %s" % name)
    base = run_dir / manifest["base"]["dir"]
    if sha256_file(base / "model.safetensors") != manifest["base"]["weights_sha256"]:
        raise SystemExit("base weights changed")
    for rel, digest in manifest["base"]["files_sha256"].items():
        if rel != "model.safetensors" and sha256_file(base / rel) != digest:
            raise SystemExit("base file changed: %s" % rel)
    return manifest, base


def train_config(lr, epochs, micro_batch, grad_accum):
    return dict(FIXED, encoder_lr=lr, epochs=epochs, micro_batch=micro_batch, grad_accum=grad_accum)


# ------------------------------------------------------------------------------ pilot

def cmd_pilot(args):
    run_dir, device = args.run_dir, args.device
    manifest, base = load_manifest(run_dir)
    pdir = run_dir / "pilot"
    rpath = pdir / "result.json"
    if rpath.exists() and not args.force:
        r = load_json(rpath)
        if r.get("passed") and r.get("data_sha256") == manifest["files_sha256"]:
            print("pilot already passed (use --force to redo):", rpath, flush=True)
            print(json.dumps(r["measured"], indent=2), flush=True)
            return
    if pdir.exists():
        shutil.rmtree(pdir)
    pdir.mkdir(parents=True)
    train = read_jsonl(run_dir / "data/train.jsonl")
    val = read_jsonl(run_dir / "data/val.jsonl")
    ptrain = stratified_sample(train, PILOT_TRAIN, seed=0)
    pval = stratified_sample(val, PILOT_VAL, seed=0)
    write_jsonl(pdir / "pilot_train.jsonl", ptrain)
    write_jsonl(pdir / "pilot_val.jsonl", pval)
    save_json(pdir / "sample_ids.json", {"train": [r["id"] for r in ptrain], "val": [r["id"] for r in pval]})

    from laya.train import TrainConfig, dry_run
    s = dry_run(str(pdir / "pilot_train.jsonl"), str(base), TrainConfig(loss="soft-ce"))
    checks = {"loader_valid_decisions": s["valid_items"], "loader_skipped": s["skipped"],
              "loader_ok": s["valid_items"] == PILOT_TRAIN * len(KEYS) and not s["skipped"]}
    free_before = shutil.disk_usage(run_dir).free
    attempts, fit_res, chosen = [], None, None
    for mb, ga in BATCH_LADDER:
        cfg = train_config(LRS[0], 1, mb, ga)
        print("pilot fit: micro-batch %d x accumulation %d" % (mb, ga), flush=True)
        fit_res = fit(run_dir, base, pdir / "pilot_train.jsonl", pdir / "checkpoint", cfg, device)
        attempts.append({"micro_batch": mb, "grad_accum": ga, "status": fit_res["status"],
                         "error": fit_res.get("error")})
        if fit_res["status"] == "complete":
            chosen = (mb, ga)
            break
        if fit_res["status"] != "oom":
            break
    checks["fit_attempts"] = attempts
    if chosen is None:
        save_json(rpath, {"passed": False, "checks": checks, "fit": fit_res})
        raise SystemExit("PILOT FAILED: no batch setting trained (see %s). If ROCm cannot train, retime on "
                         "another GPU as the plan says." % pdir)
    ckpt = pdir / "checkpoint"
    ckpt_bytes = dir_size(ckpt)
    peak_pilot_bytes = dir_size(pdir)
    losses = fit_res.get("epoch_loss") or []
    checks["loss"] = losses
    checks["loss_finite"] = bool(losses) and all(math.isfinite(x) for x in losses)
    checks.update(encoder_change(base, ckpt))
    checks["encoder_updated"] = checks["encoder_tensors_changed"] > 0
    fp = verify_fp32(ckpt)
    checks["saved_dtypes"] = fp["dtypes"]
    checks["saved_fp32"] = fp["all_float_f32"]
    checks["base_dtypes"] = checkpoint_dtypes(base)
    saved_q = load_json(ckpt / "questions.json") if (ckpt / "questions.json").exists() else None
    checks["questions_match_board"] = saved_q == load_json(run_dir / "data/questions.json")
    checks["kept_files"] = sorted(p.relative_to(ckpt).as_posix() for p in ckpt.rglob("*") if p.is_file())

    print("pilot reload in a fresh process and score %d validation states" % len(pval), flush=True)
    sc = score(run_dir, ckpt, pdir / "pilot_val.jsonl", pdir / "pilot_val_predictions.jsonl", device, args.score_batch)
    checks["val_probabilities"] = sc.get("probabilities")
    checks["val_probabilities_ok"] = (sc.get("status") == "complete" and sc.get("probabilities") == PILOT_VAL * 3
                                      and sc.get("all_finite_in_unit_interval"))
    metrics = None
    if sc.get("status") == "complete":
        metrics = summarize(load_predictions(pdir / "pilot_val_predictions.jsonl"), pval)
    t = fit_res.get("timings", {})
    train_items = fit_res.get("train_items") or 0
    measured = {
        "micro_batch": chosen[0], "grad_accum": chosen[1], "effective_batch": chosen[0] * chosen[1],
        "train_items_post_calibration": train_items, "calibration_items": fit_res.get("calibration_items"),
        "train_decisions_per_s": train_items / t["train_loop_s"] if t.get("train_loop_s") else None,
        "fit_startup_s": t.get("startup_s"), "fit_train_loop_s": t.get("train_loop_s"), "fit_save_s": t.get("save_s"),
        "fit_wall_s": fit_res.get("wall_s"),
        "fit_overhead_s": (fit_res.get("wall_s") or 0) - (t.get("train_loop_s") or 0),
        "score_states_per_s": sc.get("states_per_s"), "score_batch_states": args.score_batch,
        "reload_s": sc.get("load_s"), "score_wall_s": sc.get("wall_s"),
        "score_overhead_s": (sc.get("wall_s") or 0) - (sc.get("score_s") or 0),
        "fit_gpu_peak_allocated_gb": fit_res.get("gpu_peak_allocated_gb"),
        "fit_gpu_peak_reserved_gb": fit_res.get("gpu_peak_reserved_gb"),
        "fit_ram_peak_gb": fit_res.get("ram_peak_gb"),
        "score_gpu_peak_reserved_gb": sc.get("gpu_peak_reserved_gb"), "score_ram_peak_gb": sc.get("ram_peak_gb"),
        "checkpoint_gb": ckpt_bytes / 1e9, "pilot_dir_peak_gb": peak_pilot_bytes / 1e9,
        "disk_free_before_gb": free_before / 1e9, "disk_free_after_gb": shutil.disk_usage(run_dir).free / 1e9,
        "tokenize_states_per_s": manifest["tokenizer_budget"]["tokenize_states_per_s"],
    }
    passed = all(checks[k] for k in ("loader_ok", "loss_finite", "encoder_updated", "saved_fp32",
                                     "questions_match_board", "val_probabilities_ok"))
    result = {"passed": passed, "checks": checks, "measured": measured, "pilot_val_metrics": metrics,
              "data_sha256": manifest["files_sha256"], "device": device, "versions": package_versions(),
              "finished_at": now_local().isoformat()}
    save_json(rpath, result)
    print(json.dumps({"checks": {k: v for k, v in checks.items() if k != "kept_files"}, "measured": measured},
                     indent=2), flush=True)
    if metrics:
        print("pilot validation mean macro-F1 (1,000 states, 300-state fit): %.4f" % metrics["mean_macro_f1"], flush=True)
    if not passed:
        raise SystemExit("PILOT FAILED: see %s" % rpath)
    print("PILOT PASSED:", rpath, flush=True)


# -------------------------------------------------------------------------------- run

class Budget:
    """Time estimates from the pilot's measured rates (all multiplied by SAFETY)."""

    def __init__(self, m):
        self.r_train = m["train_decisions_per_s"]
        self.r_score = m["score_states_per_s"]
        self.fit_overhead = m["fit_overhead_s"]
        self.score_overhead = m["score_overhead_s"]
        self.r_tok = m.get("tokenize_states_per_s") or 2000.0

    def fit_s(self, states, epochs):
        decisions = 3 * states
        calib = min(FIXED["calib_max"], int(decisions * FIXED["calib_frac"]))
        # finetune scores the calibration slice three times (base, records, after)
        calib_passes = 3 * calib / 3 / self.r_score
        return SAFETY * (self.fit_overhead + states / self.r_tok + calib_passes
                         + epochs * (decisions - calib) / self.r_train)

    def score_s(self, states):
        return SAFETY * (self.score_overhead + states / self.r_score)

    def trial_s(self, states, epochs, val_states):
        return self.fit_s(states, epochs) + self.score_s(val_states)


def parse_deadline(text):
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M").astimezone()
    except ValueError:
        raise SystemExit("--deadline must be local time YYYY-MM-DDTHH:MM, got %r" % text)


def trial_name(lr, epochs):
    return "lr%s_ep%d" % (("%g" % lr).replace("-", "m").replace(".", "p"), epochs)


def write_leaderboard(path, records, w):
    board = sorted([{"trial": r["name"], "lr": r["lr"], "epochs": r["epochs"], "status": r["status"],
                     "mean_macro_f1": r.get("metrics", {}).get("mean_macro_f1"),
                     "emergency_recall": r.get("metrics", {}).get("emergency_recall"),
                     "checkpoint_kept": r.get("status") == "complete" and not r.get("checkpoint_retired")}
                    for r in records.values()],
                   key=lambda x: (x["mean_macro_f1"] is None, -(x["mean_macro_f1"] or 0)))
    save_json(path, {"winner": w["name"] if w else None, "rule": "max mean macro-F1; ties: emergency recall, "
                     "fewer epochs, earlier lr in (2.5e-5, 1e-5, 5e-5)", "trials": board})
    return board


def select_key(rec):
    m = rec["metrics"]
    return (-m["mean_macro_f1"], -m["emergency_recall"], rec["epochs"], LRS.index(rec["lr"]))


def cmd_run(args):
    run_dir, device = args.run_dir, args.device
    manifest, base = load_manifest(run_dir)
    pilot = run_dir / "pilot/result.json"
    if not pilot.exists() or not load_json(pilot).get("passed"):
        raise SystemExit("pilot has not passed in %s: run pilot first" % run_dir)
    pilot = load_json(pilot)
    if pilot["data_sha256"] != manifest["files_sha256"]:
        raise SystemExit("pilot was run on different prepared data")
    m = pilot["measured"]
    mb, ga = m["micro_batch"], m["grad_accum"]
    budget = Budget(m)

    state_path = run_dir / "run_state.json"
    state = load_json(state_path) if state_path.exists() else {}
    if state.get("smoke", False) != bool(args.smoke):
        if state:
            raise SystemExit("this run directory was started %s --smoke" % ("with" if state.get("smoke") else "without"))
    if args.deadline:
        deadline = parse_deadline(args.deadline)
        if state.get("deadline") and datetime.fromisoformat(state["deadline"]) != deadline:
            raise SystemExit("this run directory has deadline %s; restart with the same deadline"
                             % state["deadline"])
    elif state.get("deadline"):
        deadline = datetime.fromisoformat(state["deadline"])
    else:
        raise SystemExit("--deadline is required on the first run")
    state.update(deadline=deadline.isoformat(), smoke=bool(args.smoke))
    state.setdefault("starts", []).append(now_local().isoformat())
    save_json(state_path, state)

    def remaining():
        return (deadline - now_local()).total_seconds()

    train = read_jsonl(run_dir / "data/train.jsonl")
    val = read_jsonl(run_dir / "data/val.jsonl")
    test = read_jsonl(run_dir / "data/test.jsonl")
    if args.smoke:
        val = stratified_sample(val, SMOKE["val"], 0)
        test = stratified_sample(test, SMOKE["test"], 0)
        board_ids = {r["id"] for r in read_jsonl(run_dir / "data/board_sample.jsonl")}
        test = sorted({r["id"]: r for r in test + [r for r in read_jsonl(run_dir / "data/test.jsonl")
                                                    if r["id"] in board_ids]}.values(), key=lambda r: r["id"])
        print("SMOKE MODE: tiny samples, results are not the handoff", flush=True)
    sweep = run_dir / "sweep"
    sweep.mkdir(exist_ok=True)
    val_path = sweep / "val_scored.jsonl"
    if not val_path.exists():
        write_jsonl(val_path, val)
    elif [r["id"] for r in read_jsonl(val_path)] != [r["id"] for r in val]:
        raise SystemExit("sweep/val_scored.jsonl does not match the validation split")
    val_sha = sha256_file(val_path)

    # ---- reserve and sample size (frozen at first start) ----
    final_states = len(train) + len(val) if not args.smoke else SMOKE["final"]
    reserve = {
        "final_fit_s": budget.fit_s(final_states, 2),
        "test_two_passes_s": 2 * budget.score_s(len(test)) + budget.score_s(BOARD_N),
        "baselines_packaging_s": FIXED_TAIL_S,
    }
    total_left = remaining()
    reserve["margin_s"] = max(900.0, 0.05 * total_left)
    sample_path = sweep / "sample_ids.json"
    if sample_path.exists():
        sample_info = load_json(sample_path)
    else:
        avail = total_left - sum(reserve.values())
        val_cost = 6 * budget.score_s(len(val))

        def grid_cost(n):
            return sum(budget.fit_s(n, e) for _, e in GRID) + val_cost

        n_full = 0
        lo, hi = 1, len(train)
        while lo <= hi:
            mid = (lo + hi) // 2
            if grid_cost(mid) <= avail:
                n_full, lo = mid, mid + 1
            else:
                hi = mid - 1
        mode = "full_grid"
        n = n_full
        if args.smoke:
            n, mode = SMOKE["sample"], "smoke"
        elif n_full < MIN_SAMPLE:
            mode = "default_first"
            lo, hi, n = 1, len(train), 0
            while lo <= hi:
                mid = (lo + hi) // 2
                if budget.trial_s(mid, 1, len(val)) <= avail:
                    n, lo = mid, mid + 1
                else:
                    hi = mid - 1
            if n < 300:
                raise SystemExit("deadline too close: %s left, %s reserved for final fit/test/packaging"
                                 % (fmt_s(total_left), fmt_s(sum(reserve.values()))))
        sample = stratified_sample(train, n, 0)
        sample_info = {"n": len(sample), "mode": mode, "ids": [r["id"] for r in sample],
                       "sha256": write_jsonl(sweep / "sample_train.jsonl", sample),
                       "estimated_grid_s": grid_cost(len(sample)), "available_s": avail, "reserve": reserve}
        save_json(sample_path, sample_info)
    if sha256_file(sweep / "sample_train.jsonl") != sample_info["sha256"]:
        raise SystemExit("sweep/sample_train.jsonl changed since the sample was frozen")
    n = sample_info["n"]
    print("\n=== BUDGET (deadline %s, %s left) ===" % (deadline.strftime("%Y-%m-%d %H:%M %Z"), fmt_s(total_left)))
    print("measured: %.1f train decisions/s (mb %d x %d), %.1f scored states/s, fit overhead %.0fs, "
          "score overhead %.0fs" % (budget.r_train, mb, ga, budget.r_score, budget.fit_overhead, budget.score_overhead))
    for k, v in reserve.items():
        print("  reserve %-22s %s" % (k, fmt_s(v)))
    print("sweep sample: N = %d training states (%s), ~%d decisions before calibration over 9 epochs"
          % (n, sample_info["mode"], 27 * n))
    for lr, e in GRID:
        print("  trial %-12s est. %s" % (trial_name(lr, e), fmt_s(budget.trial_s(n, e, len(val)))))
    sweep_est = sum(budget.trial_s(n, e, len(val)) for _, e in GRID)
    eta = datetime.fromtimestamp(now_local().timestamp() + sweep_est + sum(reserve.values()) - reserve["margin_s"])
    print("estimated sweep %s; final fit on %d states %s; expected finish ~%s (margin %s)\n"
          % (fmt_s(sweep_est), final_states, fmt_s(reserve["final_fit_s"]), eta.strftime("%Y-%m-%d %H:%M"),
             fmt_s(reserve["margin_s"])), flush=True)

    # ---- sweep ----
    inputs = {"data": manifest["files_sha256"], "base_weights": manifest["base"]["weights_sha256"],
              "sample": sample_info["sha256"], "val_scored": val_sha, "device_settings": [mb, ga]}
    records = {}
    lb_path = sweep / "leaderboard.json"

    def winner():
        done = [r for r in records.values() if r.get("status") == "complete"]
        return min(done, key=select_key) if done else None

    def retire(rec):
        ck = sweep / "trials" / rec["name"] / "checkpoint"
        if ck.exists():
            shutil.rmtree(ck)
        rec["checkpoint_retired"] = True
        save_json(sweep / "trials" / rec["name"] / "trial.json", rec)

    for lr, epochs in GRID:
        name = trial_name(lr, epochs)
        tdir = sweep / "trials" / name
        settings = train_config(lr, epochs, mb, ga)
        spec_hash = sha256_text(canon({"settings": settings, "inputs": inputs}))
        rec_path = tdir / "trial.json"
        if rec_path.exists():
            rec = load_json(rec_path)
            ok = rec.get("status") == "complete" and rec.get("spec_hash") == spec_hash
            ok = ok and (tdir / "val_predictions.jsonl").exists() and \
                sha256_file(tdir / "val_predictions.jsonl") == rec.get("predictions_sha256")
            if ok and not rec.get("checkpoint_retired"):
                ck = tdir / "checkpoint/model.safetensors"
                ok = ck.exists() and sha256_file(ck) == rec.get("checkpoint_sha256")
            if ok:
                records[name] = rec
                print("reusing completed trial %s: mean macro-F1 %.4f" % (name, rec["metrics"]["mean_macro_f1"]),
                      flush=True)
                continue
            if rec.get("status") == "skipped" and rec.get("spec_hash") == spec_hash:
                pass   # time may have been freed; try again below
            print("trial %s: previous record does not match; redoing" % name, flush=True)
        if tdir.exists():
            shutil.rmtree(tdir)
        tdir.mkdir(parents=True)
        need = budget.trial_s(n, epochs, len(val))
        left_for_sweep = remaining() - sum(reserve.values())
        if need > left_for_sweep:
            rec = {"name": name, "lr": lr, "epochs": epochs, "status": "skipped", "spec_hash": spec_hash,
                   "reason": "estimated %s > %s left before the reserve" % (fmt_s(need), fmt_s(left_for_sweep))}
            save_json(rec_path, rec)
            records[name] = rec
            print("SKIP trial %s: %s" % (name, rec["reason"]), flush=True)
            continue
        hard = remaining() - reserve["test_two_passes_s"] - reserve["baselines_packaging_s"] - 300
        print("\n--- trial %s: encoder lr %g, %d epoch(s), N=%d (est. %s) ---" % (name, lr, epochs, n, fmt_s(need)),
              flush=True)
        save_json(tdir / "settings.json", {"settings": settings, "inputs": inputs, "spec_hash": spec_hash})
        fr = fit(run_dir, base, sweep / "sample_train.jsonl", tdir / "checkpoint", settings, device,
                 timeout=max(60, hard))
        rec = {"name": name, "lr": lr, "epochs": epochs, "spec_hash": spec_hash, "settings": settings,
               "fit": {k: fr.get(k) for k in ("status", "epoch_loss", "train_items", "calibration_items",
                                              "timings", "wall_s", "gpu_peak_reserved_gb", "error")}}
        if fr["status"] != "complete":
            rec["status"] = "failed"
            save_json(rec_path, rec)
            records[name] = rec
            print("trial %s failed: %s" % (name, fr.get("error") or fr["status"]), flush=True)
            continue
        fp = verify_fp32(tdir / "checkpoint")
        sc = score(run_dir, tdir / "checkpoint", val_path, tdir / "val_predictions.jsonl", device,
                   args.score_batch, timeout=max(60, remaining() - reserve["test_two_passes_s"]))
        if sc.get("status") != "complete" or not fp["all_float_f32"]:
            rec.update(status="failed", score=sc, fp32=fp)
            save_json(rec_path, rec)
            records[name] = rec
            print("trial %s failed at validation/dtype check" % name, flush=True)
            continue
        metrics = summarize(load_predictions(tdir / "val_predictions.jsonl"), val)
        save_json(tdir / "val_metrics.json", metrics)
        rec.update(status="complete", metrics=metrics, fp32=fp, score={k: sc.get(k) for k in (
                   "states_per_s", "load_s", "wall_s")},
                   predictions_sha256=sha256_file(tdir / "val_predictions.jsonl"),
                   checkpoint_sha256=sha256_file(tdir / "checkpoint/model.safetensors"), checkpoint_retired=False)
        save_json(rec_path, rec)
        records[name] = rec
        print("trial %s: validation mean macro-F1 %.4f, emergency recall %.4f"
              % (name, metrics["mean_macro_f1"], metrics["emergency_recall"]), flush=True)
        # The new trial reloaded in a fresh process when it was scored; only now retire the loser.
        w = winner()
        for other in records.values():
            if other.get("status") == "complete" and other is not w and not other.get("checkpoint_retired"):
                retire(other)
        write_leaderboard(lb_path, records, winner())

    w = winner()
    for other in records.values():   # tidy after a restart
        if other.get("status") == "complete" and other is not w and not other.get("checkpoint_retired"):
            retire(other)
    board = write_leaderboard(lb_path, records, w)
    print("\n=== VALIDATION LEADERBOARD ===")
    for b in board:
        print("  %-12s %-9s %s" % (b["trial"], b["status"], "" if b["mean_macro_f1"] is None else
                                     "mean macro-F1 %.4f  emergency recall %.4f" % (b["mean_macro_f1"], b["emergency_recall"])))
    print("winner:", w["name"] if w else None, flush=True)

    # ---- final fit (or fallback) and lock ----
    handoff = run_dir / "handoff"
    handoff.mkdir(exist_ok=True)
    lock_path = handoff / "locked_candidate.json"
    if lock_path.exists():
        lock = load_json(lock_path)
        if sha256_file(run_dir / lock["checkpoint"] / "model.safetensors") != lock["weights_sha256"]:
            raise SystemExit("locked candidate's weights changed: %s" % lock["checkpoint"])
        print("candidate already locked:", lock["kind"], lock["checkpoint"], flush=True)
    else:
        lock = final_fit_and_lock(run_dir, base, train, val, test, w, records, budget, reserve, remaining,
                                  device, args, mb, ga)

    # ---- test, baselines, report ----
    handoff_phase(run_dir, base, train, val, test, lock, device, args, manifest, pilot, sample_info, records,
                  budget, remaining)


def final_fit_and_lock(run_dir, base, train, val, test, w, records, budget, reserve, remaining, device, args, mb, ga):
    fdir = run_dir / "final"
    board_rows = [r for r in read_jsonl(run_dir / "data/board_sample.jsonl")]
    fallback = None
    if w is not None:
        fallback = {"kind": "fallback_validation_winner", "trial": w["name"], "lr": w["lr"], "epochs": w["epochs"],
                    "checkpoint": "sweep/trials/%s/checkpoint" % w["name"],
                    "fit_ids_file": "sweep/sample_ids.json",
                    "settings": w["settings"]}
    lr, epochs = (w["lr"], w["epochs"]) if w else (LRS[0], 1)
    pool = train + val
    if args.smoke:
        pool = stratified_sample(pool, SMOKE["final"], 0)
    avail = remaining() - reserve["test_two_passes_s"] - reserve["baselines_packaging_s"] - reserve["margin_s"] / 2
    n = 0
    lo, hi = 1, len(pool)
    while lo <= hi:
        mid = (lo + hi) // 2
        if budget.fit_s(mid, epochs) <= avail:
            n, lo = mid, mid + 1
        else:
            hi = mid - 1
    final = None
    note = None
    done_path = fdir / "final.json"
    settings = train_config(lr, epochs, mb, ga)
    if done_path.exists():
        rec = load_json(done_path)
        ck = run_dir / rec.get("checkpoint", "missing") / "model.safetensors"
        if rec.get("status") == "complete" and ck.exists() and sha256_file(ck) == rec["weights_sha256"] \
                and rec.get("settings") == settings:
            final = rec
            print("reusing completed final fit", flush=True)
    if final is None and (n >= min(MIN_SAMPLE, len(pool)) or (args.smoke and n > 0)):
        if fdir.exists():
            shutil.rmtree(fdir)
        fdir.mkdir(parents=True)
        fit_rows = stratified_sample(pool, n, 0)
        fit_sha = write_jsonl(fdir / "fit_train.jsonl", fit_rows)
        save_json(fdir / "fit_ids.json", {"n": len(fit_rows), "ids": [r["id"] for r in fit_rows],
                                          "pool": "train+val", "pool_size": len(pool), "sha256": fit_sha})
        print("\n--- final fit: lr %g, %d epoch(s) on %d of %d train+val states (est. %s, hard stop in %s) ---"
              % (lr, epochs, len(fit_rows), len(pool), fmt_s(budget.fit_s(len(fit_rows), epochs)), fmt_s(avail)),
              flush=True)
        fr = fit(run_dir, base, fdir / "fit_train.jsonl", fdir / "checkpoint", settings, device, timeout=max(60, avail))
        if fr["status"] == "complete":
            fp = verify_fp32(fdir / "checkpoint")
            # Reload check in a fresh process; it also gives the 90 FP32 board reference answers.
            sc = score(run_dir, fdir / "checkpoint", run_dir / "data/board_sample.jsonl",
                       fdir / "board_reload_check.jsonl", device, 1,
                       timeout=max(60, remaining() - reserve["test_two_passes_s"]))
            if fp["all_float_f32"] and sc.get("status") == "complete":
                final = {"status": "complete", "checkpoint": "final/checkpoint", "settings": settings,
                         "weights_sha256": sha256_file(fdir / "checkpoint/model.safetensors"), "fp32": fp,
                         "fit": {k: fr.get(k) for k in ("epoch_loss", "train_items", "calibration_items",
                                                        "timings", "wall_s")}, "fit_states": len(fit_rows),
                         "reload_check": {k: sc.get(k) for k in ("status", "load_s", "probabilities")}}
                save_json(done_path, final)
            else:
                note = "final fit saved but failed the FP32/reload check"
        else:
            note = "final fit %s: %s" % (fr["status"], fr.get("error"))
    elif final is None:
        note = "no time for a final fit (%s available)" % fmt_s(avail)
    if final is not None:
        lock = {"kind": "final_fit", "lr": lr, "epochs": epochs, "checkpoint": final["checkpoint"],
                "fit_ids_file": "final/fit_ids.json", "settings": settings,
                "weights_sha256": final["weights_sha256"]}
    elif fallback is not None:
        print("FINAL FIT NOT DELIVERED (%s); locking the validation winner %s" % (note, fallback["trial"]), flush=True)
        lock = dict(fallback, weights_sha256=sha256_file(run_dir / fallback["checkpoint"] / "model.safetensors"),
                    final_fit_note=note)
    else:
        raise SystemExit("no candidate: no sweep trial completed and the final fit failed (%s)" % note)
    lock["fp32"] = verify_fp32(run_dir / lock["checkpoint"])
    if not lock["fp32"]["all_float_f32"]:
        raise SystemExit("locked candidate is not FP32: %r" % lock["fp32"])
    lock["locked_at"] = now_local().isoformat()
    save_json(run_dir / "handoff/locked_candidate.json", lock)
    print("LOCKED:", lock["kind"], lock["checkpoint"], flush=True)
    return lock


# ------------------------------------------------------------------ baselines and report

MOTION = re.compile(r"Motion:\s*([A-Za-z]+)")
PEOPLE = re.compile(r"People:\s*(\d+)")
FAST = re.compile(r"track\d+:\s*moving fast")


def lookup_key(state):
    motion = MOTION.search(state)
    people = PEOPLE.search(state)
    return (motion.group(1) if motion else None, len(FAST.findall(state)),
            int(people.group(1)) if people else None, "close to" in state)


def fit_baselines(train):
    majority_q = {}
    for q in KEYS:
        yes = sum(bool(r["expected"][q]) for r in train)
        majority_q[q] = yes * 2 > len(train)   # an exact half would go to "no"
    triples = Counter(triple(r) for r in train)
    top = max(triples.values())
    majority_triple = sorted(t for t, c in triples.items() if c == top)[0]
    by_key = defaultdict(Counter)
    for r in train:
        by_key[lookup_key(r["state"])][triple(r)] += 1
    table = {}
    for key, cnt in by_key.items():
        best = max(cnt.values())
        table[key] = sorted(t for t, c in cnt.items() if c == best)[0]
    return majority_q, majority_triple, table


def baseline_predictions(rows, majority_q, majority_triple, table):
    maj, look, unseen = [], [], 0
    for r in rows:
        key = lookup_key(r["state"])
        t = table.get(key)
        if t is None:
            unseen += 1
            t = majority_triple
        for i, q in enumerate(KEYS):
            maj.append({"id": r["id"], "question": q, "p_yes": None, "predicted": majority_q[q],
                        "expected": bool(r["expected"][q])})
            look.append({"id": r["id"], "question": q, "p_yes": None, "predicted": t[i],
                         "expected": bool(r["expected"][q]), "lookup_key": list(key), "key_seen": key in table})
    return maj, look, unseen


def mask_digits(state):
    return re.sub(r"\d+(?:\.\d+)?", "#", state)


def handoff_phase(run_dir, base, train, val, test, lock, device, args, manifest, pilot, sample_info, records,
                  budget, remaining):
    h = run_dir / "handoff"
    test_path = h / "test_scored.jsonl"
    if not test_path.exists():
        write_jsonl(test_path, test)
    elif [r["id"] for r in read_jsonl(test_path)] != [r["id"] for r in test]:
        raise SystemExit("handoff/test_scored.jsonl does not match the test split")
    preds = {}

    def scored_once(name, model, label):
        out = h / ("predictions_%s.jsonl" % name)
        rp = h / ("predictions_%s_score.json" % name)
        if out.exists() and rp.exists():
            r = load_json(rp)
            if r.get("status") == "complete" and sha256_file(out) == r.get("predictions_sha256") \
                    and r.get("model") == label:
                print("reusing test predictions for", name, flush=True)
                return r
        print("\n--- test pass: %s (%d states) ---" % (name, len(test)), flush=True)
        r = score(run_dir, model, test_path, out, device, args.score_batch)
        if r.get("status") != "complete":
            raise SystemExit("test scoring failed for %s; see %s" % (name, out.with_name(out.stem + "_score.log")))
        r["model"] = label
        save_json(rp, r)
        return r

    cand = scored_once("candidate", run_dir / lock["checkpoint"], "%s@%s" % (lock["checkpoint"], lock["weights_sha256"]))
    basep = scored_once("base", base, "base@%s" % manifest["base"]["weights_sha256"])

    # 90 FP32 reference answers for the board, one state per forward pass as on the board
    ref = h / "board_reference_scores.jsonl"
    if not ref.exists():
        r = score(run_dir, run_dir / lock["checkpoint"], run_dir / "data/board_sample.jsonl", ref, device, 1)
        if r.get("status") != "complete":
            raise SystemExit("board reference scoring failed")
    board = read_jsonl(run_dir / "data/board_sample.jsonl")
    refs = defaultdict(dict)
    for x in read_jsonl(ref):
        refs[x["id"]][x["question"]] = {"p_yes": x["p_yes"], "answer": bool(x["predicted"])}
    write_jsonl(h / "board_sample.jsonl", [dict(r, reference=refs[r["id"]], reference_model=lock["checkpoint"],
                                                reference_weights_sha256=lock["weights_sha256"],
                                                reference_precision="fp32", reference_batch=1) for r in board])

    majority_q, majority_triple, table = fit_baselines(train)
    maj, look, unseen = baseline_predictions(test, majority_q, majority_triple, table)
    write_jsonl(h / "predictions_majority.jsonl", maj)
    write_jsonl(h / "predictions_lookup.jsonl", look)
    save_json(h / "baselines.json", {"majority_per_question": majority_q, "majority_triple": list(majority_triple),
                                     "lookup_keys": len(table), "test_states_with_unseen_key": unseen,
                                     "lookup_key": ["motion level", "count of 'moving fast' tracks", "people count",
                                                    "has 'close to'"], "fitted_on": "frozen train split"})

    comps = {name: load_predictions(h / ("predictions_%s.jsonl" % name))
             for name in ("candidate", "base", "majority", "lookup")}
    train_masks = {mask_digits(r["state"]) for r in train}
    fit_ids = set(load_json(run_dir / lock["fit_ids_file"])["ids"])
    all_rows = {r["id"]: r for r in train + val}
    fit_masks = {mask_digits(all_rows[i]["state"]) for i in fit_ids if i in all_rows}
    subsets = {"all_test": None,
               "no_near_copy_vs_train": {r["id"] for r in test if mask_digits(r["state"]) not in train_masks},
               "no_near_copy_vs_delivered_fit": {r["id"] for r in test if mask_digits(r["state"]) not in fit_masks}}
    results = {s: {name: summarize(p, test, ids) for name, p in comps.items()} for s, ids in subsets.items()}
    for s in results:
        c = results[s]["candidate"]["mean_macro_f1"]
        results[s]["delta_candidate_vs_base"] = c - results[s]["base"]["mean_macro_f1"]
        results[s]["delta_candidate_vs_lookup"] = c - results[s]["lookup"]["mean_macro_f1"]
    save_json(h / "test_metrics.json", results)
    write_report(run_dir, h, results, subsets, test, lock, manifest, pilot, sample_info, records, cand, basep)
    package(run_dir, h, lock)
    print("\nHANDOFF READY:", h / "REPORT.md", flush=True)


def write_report(run_dir, h, results, subsets, test, lock, manifest, pilot, sample_info, records, cand, basep):
    names = ("candidate", "base", "lookup", "majority")
    lines = ["# Tracker-state Laya handoff", "",
             "Agreement with the recorded labels on the frozen test split. The split is random over "
             "deduplicated tracker strings, and overlapping windows from the same video can fall on both sides, "
             "so these numbers give limited evidence about new recordings.", "",
             "- Delivered: **%s** (%s), encoder lr %g, %d epoch(s); weights SHA-256 `%s`; dtype check %s"
             % (lock["kind"], lock["checkpoint"], lock["lr"], lock["epochs"],
                lock["weights_sha256"], lock["fp32"]["dtypes"]),
             "- Base: `%s` at commit `%s`" % (manifest["base"]["repo"], manifest["base"]["commit"]),
             "- Sweep sample: N = %d training states (%s)" % (sample_info["n"], sample_info["mode"]),
             "- Test scoring: FP32, unrounded P(yes) >= 0.5; candidate %.1f states/s, base %.1f states/s"
             % (cand.get("states_per_s") or 0, basep.get("states_per_s") or 0), ""]
    if lock.get("final_fit_note"):
        lines += ["- Final fit not delivered: %s" % lock["final_fit_note"], ""]
    titles = {"all_test": "All test states",
              "no_near_copy_vs_train": "Test states with no digit-masked match in the train split",
              "no_near_copy_vs_delivered_fit": "Test states with no digit-masked match in the states used to fit or "
                                               "calibrate the delivered model"}
    for s, res in results.items():
        n = res["candidate"]["states"]
        lines += ["## %s (%d states)" % (titles[s], n), "",
                  "| Model | Mean macro-F1 | Emergency misses | False alarms | Triple match |",
                  "|---|---:|---:|---:|---:|"]
        for name in names:
            r = res[name]
            lines.append("| %s | %.4f | %d / %d | %d / %d | %.4f |"
                         % (name, r["mean_macro_f1"], r["emergency_misses"], r["emergency_positives"],
                            r["emergency_false_alarms"], r["emergency_negatives"], r["triple_match"]))
        lines += ["", "Change in mean macro-F1: %+.4f vs base, %+.4f vs lookup." %
                  (res["delta_candidate_vs_base"], res["delta_candidate_vs_lookup"]), ""]
        if s == "all_test":
            lines += ["| Model | Question | Macro-F1 | Bal. acc. | Acc. | P/R/F1 yes | P/R/F1 no | TP | FP | TN | FN |",
                      "|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|"]
            for name in names:
                for q, m in res[name]["by_question"].items():
                    lines.append("| %s | %s | %.4f | %.4f | %.4f | %.3f/%.3f/%.3f | %.3f/%.3f/%.3f | %d | %d | %d | %d |"
                                 % (name, q, m["macro_f1"], m["balanced_accuracy"], m["accuracy"],
                                    m["yes"]["precision"], m["yes"]["recall"], m["yes"]["f1"],
                                    m["no"]["precision"], m["no"]["recall"], m["no"]["f1"],
                                    m["tp"], m["fp"], m["tn"], m["fn"]))
            lines.append("")
    lines += ["The previously observed 96.3% is an in-sample triple match (motivation only); the tables above "
              "are held-out.", "", "## Validation leaderboard", "",
              "| Trial | Status | Mean macro-F1 | Emergency recall |", "|---|---|---:|---:|"]
    for r in sorted(records.values(), key=lambda r: r["name"]):
        m = r.get("metrics") or {}
        lines.append("| %s | %s | %s | %s |" % (r["name"], r["status"],
                                                 "%.4f" % m["mean_macro_f1"] if m else "",
                                                 "%.4f" % m["emergency_recall"] if m else ""))
    pm = pilot["measured"]
    lines += ["", "## Pilot timings", "",
              "%.1f training decisions/s (micro-batch %d x %d), %.1f FP32 three-question states/s, reload %.1fs, "
              "checkpoint %.2f GB, fit GPU peak reserved %.1f GB."
              % (pm["train_decisions_per_s"], pm["micro_batch"], pm["grad_accum"], pm["score_states_per_s"],
                 pm["reload_s"] or 0, pm["checkpoint_gb"], pm.get("fit_gpu_peak_reserved_gb") or 0), ""]
    (h / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def package(run_dir, h, lock):
    files = {}
    for p in sorted(run_dir.rglob("*")):
        if not p.is_file() or p.suffix == ".tmp":
            continue
        rel = p.relative_to(run_dir).as_posix()
        if rel.startswith(("base/", "logs/")) or "/.cache/" in rel or rel == "handoff/MANIFEST.json":
            continue
        if p.stat().st_size > 50e6 and rel != lock["checkpoint"] + "/model.safetensors":
            continue
        files[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    save_json(h / "MANIFEST.json", {"delivered_checkpoint": lock["checkpoint"],
                                    "kind": lock["kind"], "files": files, "written_at": now_local().isoformat()})


# ------------------------------------------------------------------------------- main

def main():
    if len(sys.argv) == 3 and sys.argv[1] in ("_fit", "_score"):
        return (child_fit if sys.argv[1] == "_fit" else child_score)(sys.argv[2])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("prepare", "pilot", "run"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True, type=Path)
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--score-batch", type=int, default=32, help="states per scoring forward pass")
        if name == "prepare":
            p.add_argument("--data", type=Path, default=DEFAULT_DATA)
        if name == "pilot":
            p.add_argument("--force", action="store_true", help="redo a pilot that already passed")
        if name == "run":
            p.add_argument("--deadline", help="handoff time, PC local time YYYY-MM-DDTHH:MM")
            p.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with logged(args.run_dir, args.mode):
        try:
            {"prepare": cmd_prepare, "pilot": cmd_pilot, "run": cmd_run}[args.mode](args)
        except SystemExit as e:
            if e.code not in (None, 0):
                print("STOPPED:", e.code, flush=True)   # also into the log, not only the terminal
            raise
        except BaseException:
            import traceback
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
