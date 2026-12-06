"""Markdown tables for the board benchmark report (stdlib only; formats in FORMATS.md).

  python live_bench/report.py RUN_DIR [RUN_DIR ...] [--pc-ref PC.jsonl ...] [--test-metrics M.json ...] > perf.md

A run dir is a live run (ticks.jsonl) or a replay run (replay.jsonl). Live runs with fidelity.json
(from fidelity.py) also get the fidelity table. --pc-ref is score_onnx.py's .jsonl for the
board_sample states, paired by position in B vs A (first ref -> first model, so give A's ref first and replay A before replay B); --test-metrics is score_onnx.py's .json. A table with no input prints a "not run" stub.
"""
import argparse, json, math, statistics
from pathlib import Path

from fidelity import FIELDS, parse_state

QS = ("is_emergency", "is_expected_activity", "requires_employee_intervention")
DASH = "–"


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def maybe(p):
    return json.loads(p.read_text()) if p.exists() else None


def load(d):
    d = Path(d)
    if not (d / "ticks.jsonl").exists() and not (d / "replay.jsonl").exists():
        print(f"<!-- skipped {d}: no ticks.jsonl or replay.jsonl -->")
        return None
    meta = maybe(d / "meta.json") or {}
    live = (d / "ticks.jsonl").exists()
    rows = jsonl(d / ("ticks.jsonl" if live else "replay.jsonl"))
    return {"name": meta.get("run_id", d.name), "meta": meta, "live": live, "rows": rows,
            "dir": str(d), "fidelity": maybe(d / "fidelity.json"), "power": maybe(d / "power.json") or {}}


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def p90(xs):  # nearest rank
    xs = sorted(x for x in xs if x is not None)
    return xs[max(0, math.ceil(.9 * len(xs)) - 1)] if xs else None


def f(v, fmt="{:.2f}"):
    return DASH if v is None else fmt.format(v)


def frac(hits):
    """List of bools -> 'k/n (p%)', or a dash when empty."""
    return f"{sum(hits)}/{len(hits)} ({sum(hits) / len(hits):.0%})" if hits else DASH


def table(title, header, rows):
    if not rows:
        return f"### {title}\n\n_not run: no input for this table_\n"
    return "\n".join([f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def model_name(run):
    return (run["meta"].get("model") or {}).get("name", DASH)


def secs(r):  # replay rows: s per three-question state; ms is a number or a dict with "model"
    ms = r.get("ms")
    ms = ms.get("model") if isinstance(ms, dict) else ms
    return None if ms is None else ms / 1000


def by_scene(rows):
    out = {}
    for r in rows:
        out.setdefault(r["scene"], []).append(r)
    return out


def detection(lives):
    out = []
    for run in lives:
        for scene, rows in by_scene(run["rows"]).items():
            ok = {k: [] for k in ("people", "speed", "close", "bag")}
            for r in rows:
                d, s = r.get("detect") or {}, parse_state(r["state"])
                if d.get("people") is not None:
                    ok["people"].append(s["people"] == d["people"])
                if d.get("speed") is not None:
                    ok["speed"].append(s["speeds"][:1] == [d["speed"]])
                if d.get("close") is not None:
                    ok["close"].append(s["close"] == d["close"])
                if d.get("bag") is not None:
                    ok["bag"].append(bool(s["objects"] & {"backpack", "handbag", "suitcase"}) == d["bag"])
            fps = med([r["track_frames"] / (r["ms"]["track"] / 1000) for r in rows if r["ms"].get("track")])
            out.append([run["name"], scene, len(rows)] + [frac(v) for v in ok.values()]
                       + [f(med([r["ms"].get("track") for r in rows]), "{:.0f}"), f(fps)])
    return table("Detection (live)", ["run", "scene", "captures", "people", "track1 speed", "close to", "bag",
                                      "median track ms", "fps"], out)


def fidelity_table(lives):
    out = [[run["name"], fi["n"], f"{fi['identical'] / fi['n']:.0%}"]
           + [f"{fi['fields'][k] / fi['n']:.0%}" for k in FIELDS]
           for run in lives if (fi := run["fidelity"]) and fi["n"]]
    return table("State fidelity, board (5 frames) vs PC (all clip frames)",
                 ["run", "clips", "identical"] + list(FIELDS), out)


def correct(r):
    return {q: (r["answers"][q] >= .5) == r["expected"][q] for q in QS}


def decisions(lives, replays):
    # Replay rows are mapped back to scenes by state text, using the first live run given. Identical states (e.g. every empty room) are
    # handed out in tick order, which is right when the replay keeps the live order.
    scene_of = {}
    for run in lives[:1]:
        for r in run["rows"]:
            scene_of.setdefault(r["state"], []).append(r["scene"])
    out = []
    for run in lives + replays:
        rows = [r for r in run["rows"] if r.get("expected") and r.get("answers")
                and (run["live"] or r.get("source") == "live")]
        if not rows:
            continue
        queue = {k: list(v) for k, v in scene_of.items()}
        groups = {} if not run["live"] and not scene_of else by_scene(
            [dict(r, scene=r.get("scene") or (queue.get(r["state"]) or ["?"]).pop(0)) for r in rows])
        for scene, rs in list(groups.items()) + [("ALL", rows)]:
            hits = [correct(r) for r in rs]
            out.append([run["name"], model_name(run), "live" if run["live"] else "replay", scene]
                       + [frac([h[q] for h in hits]) for q in QS] + [frac([h[q] for h in hits for q in QS])])
    return table("Decision accuracy, live states", ["run", "model", "kind", "scene"] + list(QS) + ["all"], out)


def pc_check(run, ref):
    """(mismatches, pairs, max abs dP) of a replay's board_sample rows against a PC .jsonl; pairs is 0 if none match."""
    pc = {(d["id"], d["question"]): d for d in jsonl(ref)}
    pairs = [(r["answers"][q], pc[(r["id"], q)]) for r in run["rows"] if r.get("source") == "board_sample"
             for q in QS if (r["id"], q) in pc]
    return (sum((b >= .5) != d["predicted"] for b, d in pairs), len(pairs),
            max((abs(b - d["p_yes"]) for b, d in pairs), default=0))


def board_pc(replays, refs):
    out = []
    for ref in refs:
        for run in replays:
            miss, n, dp = pc_check(run, ref)
            if n:
                out.append([run["name"], model_name(run), Path(ref).name, f"{miss}/{n}", f"{dp:.2g}"])
    return table("Board = PC (board_sample states)", ["run", "model", "PC reference", "mismatches", "max abs dP"], out)


def peak_rss(rows):
    return max((r["peak_rss_mb"] for r in rows if r.get("peak_rss_mb") is not None), default=None)


def cpu(rows):
    return med([r["cpu_pct"] for r in rows if r.get("cpu_pct") is not None])


def max_temp(rows):
    return max((r["temp_c"] for r in rows if r.get("temp_c") is not None), default=None)


def speed(replays):
    out = []
    for run in replays:
        m, rows = run["meta"].get("model") or {}, run["rows"]
        s = [secs(r) for r in rows]
        out.append([run["name"], model_name(run), f(m.get("size_mb"), "{:.0f}"), f(m.get("load_s")),
                    f(m.get("warmup_s")), len(rows), f(med(s)), f(p90(s)),
                    f(peak_rss(rows), "{:.0f}"), f(cpu(rows), "{:.0f}"), f(max_temp(rows), "{:.1f}")])
    return table("Speed and resources (replay)", ["run", "model", "file MB", "load s", "warmup s", "states",
                                                  "median s/state", "p90 s/state", "peak RSS MB", "CPU %", "max °C"], out)


def joules(run):
    """(idle W, inference W, J per decision); None where unknown."""
    idle = run["meta"].get("idle_watts") or run["power"].get("idle_w")
    w = [r["watts"] for r in run["rows"] if r.get("watts") is not None]
    infer = statistics.fmean(w) if w else run["power"].get("infer_w")
    s = med([secs(r) for r in run["rows"]])
    return idle, infer, (infer - idle) * s if None not in (idle, infer, s) else None


def power(replays):
    out = [[run["name"], model_name(run)] + [f(v) for v in joules(run)] for run in replays]
    return table("Power (replay)", ["run", "model", "idle W", "inference W", "J per decision"], out)


def b_vs_a(replays, pc_refs):
    """First replay of each of the first two models, side by side, with the ratio second / first."""
    by = {}
    for run in replays:
        by.setdefault(model_name(run), run)
    if len(by) < 2:
        return table("B vs A (replay)", [], [])
    (na, a), (nb, b) = list(by.items())[:2]

    def stats(run):
        m, rows = run["meta"].get("model") or {}, run["rows"]
        s = [secs(r) for r in rows]
        idle, infer, j = joules(run)
        return {"median s/state": (med(s), "{:.2f}"), "p90 s/state": (p90(s), "{:.2f}"),
                "file MB": (m.get("size_mb"), "{:.0f}"), "load s": (m.get("load_s"), "{:.1f}"),
                "peak RSS MB": (peak_rss(rows), "{:.0f}"), "J per decision": (j, "{:.1f}"),
                "warmup s": (m.get("warmup_s"), "{:.1f}"), "CPU %": (cpu(rows), "{:.0f}"),
                "max °C": (max_temp(rows), "{:.1f}"), "idle W": (idle, "{:.2f}"), "inference W": (infer, "{:.2f}")}
    sa, sb = stats(a), stats(b)
    rows = [[k, f(va, fmt), f(sb[k][0], fmt), f"{sb[k][0] / va:.2f}×" if va and sb[k][0] is not None else DASH]
            for k, (va, fmt) in sa.items()]
    ha, hb = [[correct(r)[q] for r in run["rows"] if r.get("source") == "live" and r.get("expected") for q in QS]
              for run in (a, b)]
    rows.append(["live accuracy", frac(ha), frac(hb),
                 f"{(sum(hb) / len(hb) - sum(ha) / len(ha)) * 100:+.0f} pp" if ha and hb else DASH])
    if pc_refs:  # ponytail: refs pair with models by position (A's first)
        pc = [(lambda m, n, _: f"{m}/{n}" if n else DASH)(*pc_check(run, ref)) if ref else DASH
              for run, ref in zip((a, b), list(pc_refs) + [None, None])]
        rows.append(["Board = PC mismatches", pc[0], pc[1], DASH])
    return table(f"{nb} vs {na} (replay)", ["metric", na, nb, f"{nb} / {na}"], rows)


def sources(runs, pc_refs, test_metrics, missing=()):
    lines = [f"- `{r['dir']}`: {'live' if r['live'] else 'replay'}, model {model_name(r)}, {len(r['rows'])} rows"
             for r in runs]
    lines += [f"- `{p}`: PC reference answers, {len(jsonl(p))} rows" for p in pc_refs]
    lines += [f"- `{p}`: test-set metrics, {json.loads(Path(p).read_text())['states']} states" for p in test_metrics]
    lines += [f"- `{p}`: missing, not run" for p in missing]
    return "### Sources\n\n" + "\n".join(lines or ["- none"]) + "\n"


def report(run_dirs, pc_refs, test_metrics):
    missing = [p for p in list(pc_refs) + list(test_metrics) if not Path(p).exists()]
    pc_refs, test_metrics = [p for p in pc_refs if Path(p).exists()], [p for p in test_metrics if Path(p).exists()]
    runs = [r for r in map(load, run_dirs) if r]
    lives, replays = [r for r in runs if r["live"]], [r for r in runs if not r["live"]]
    parts = [sources(runs, pc_refs, test_metrics, missing), b_vs_a(replays, pc_refs), detection(lives), fidelity_table(lives),
             decisions(lives, replays), board_pc(replays, pc_refs), speed(replays), power(replays),
             end_to_end(lives), test_set(test_metrics)]
    return "\n".join(p for p in parts if p)


def end_to_end(lives):
    keys = ("capture", "track", "model", "total")
    out = [[run["name"], model_name(run)] + [f(med([r["ms"].get(k) for r in run["rows"]]), "{:.0f}") for k in keys]
           for run in lives]
    return table("End to end (live), median ms", ["run", "model"] + list(keys), out)


def test_set(paths):
    out = []
    for p in paths:
        m = json.loads(Path(p).read_text())
        bq = m["by_question"]
        dp = [bq[q]["mean_abs_p_yes_delta_vs_fp32"] for q in QS if bq[q].get("mean_abs_p_yes_delta_vs_fp32") is not None]
        out.append([Path(p).name, m["states"], f"{statistics.fmean(bq[q]['macro_f1'] for q in QS):.4f}",
                    f"{m['emergency_misses']}/{m['emergency_positives']}",
                    f"{m['emergency_false_alarms']}/{m['emergency_negatives']}",
                    f"{sum(bq[q]['flips_vs_fp32'] for q in QS)}/{m['states'] * len(QS)}",
                    f"{statistics.fmean(dp):.2g}" if dp else DASH])
    return table("Accuracy on the test set (PC)", ["metrics file", "states", "mean macro-F1", "emergency misses",
                                                   "false alarms", "flips vs FP32", "mean abs dP"], out)


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        tmp, dirs, refs = Path(t), [], []
        # A: 2/3 live answers right, B: 3/3; board_sample row matches PC for A, all wrong for B
        for name, ms, mb, cpu_pct, live_ans, pc_pred in (
                ("A", 20000.0, 1608.0, (50, 70), (0.0, 1.0, 1.0), False), ("B", 10000.0, 1008.0, (20, 40), (1.0,) * 3, True)):
            d = tmp / f"replay_{name}"
            d.mkdir()
            dirs.append(str(d))
            (d / "meta.json").write_text(json.dumps({"run_id": d.name, "model": {"name": name, "size_mb": mb, "load_s": 10.0}}))
            base = {"ms": ms, "peak_rss_mb": 100.0}
            (d / "replay.jsonl").write_text("\n".join(json.dumps(r) for r in (
                dict(base, i=1, id="x", source="board_sample", state="s", expected=None, cpu_pct=cpu_pct[0],
                     answers={q: 0.0 for q in QS}),
                dict(base, i=2, id="y", source="live", state="s", expected={q: True for q in QS}, cpu_pct=cpu_pct[1],
                     answers=dict(zip(QS, live_ans))))) + "\n")
            (tmp / f"pc_{name}.jsonl").write_text("\n".join(json.dumps({"id": "x", "question": q, "predicted": pc_pred,
                                                                       "p_yes": 0.0}) for q in QS) + "\n")
            refs.append(str(tmp / f"pc_{name}.jsonl"))
        out = report(dirs, refs, [])
        for want in (f"- `{dirs[0]}`: replay, model A, 2 rows", f"- `{dirs[1]}`: replay, model B, 2 rows",
                     "| median s/state | 20.00 | 10.00 | 0.50× |", "| file MB | 1608 | 1008 | 0.63× |",
                     "| CPU % | 60 | 30 | 0.50× |", "| live accuracy | 2/3 (67%) | 3/3 (100%) | +33 pp |",
                     f"| Board = PC mismatches | 0/3 | 3/3 | {DASH} |"):
            assert want in out, (want, out)
        gone = report(dirs, refs + [str(tmp / "no.jsonl")], [str(tmp / "no.json")])
        assert f"- `{tmp / 'no.jsonl'}`: missing, not run" in gone and f"- `{tmp / 'no.json'}`: missing, not run" in gone
        assert "3 rows" in gone
        one = report(dirs[:1], [], [])
        assert "### B vs A (replay)\n\n_not run" in one
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--pc-ref", action="extend", nargs="+", default=[])
    ap.add_argument("--test-metrics", action="extend", nargs="+", default=[])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    print(report(a.runs, a.pc_ref, a.test_metrics))


if __name__ == "__main__":
    main()
