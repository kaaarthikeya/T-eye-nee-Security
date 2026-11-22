"""Summaries for live_bench runs. Stdlib only, so it runs on the Mac too.

  python report.py RUN_DIR [RUN_DIR ...]   # (re)write each RUN_DIR/summary.json, print a markdown table
  python report.py --selftest

Run dir layout (schema_version 1):
  meta.json     settings, environment, per-model load stats (sha12, size, load_s, warmup_s, rss_delta_mb)
  ticks.jsonl   one line per camera tick: capture/YOLO timing, YOLO-built state, per-model latency +
                probabilities, board temp, RSS. This is the raw record; everything else derives from it.
  summary.json  derived from meta + ticks; safe to delete and regenerate with this script
  frames/       the JPEG each tick's state was built from (label these to build real fixtures)
"""
import collections, json, math, statistics, sys
from pathlib import Path


def pct(xs, q):  # nearest-rank percentile
    xs = sorted(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)]


def stats(xs):
    if not xs:
        return None
    r = lambda v: round(v, 1)
    return {"n": len(xs), "mean": r(statistics.fmean(xs)), "p50": r(pct(xs, .5)), "p95": r(pct(xs, .95)),
            "min": r(min(xs)), "max": r(max(xs))}


def detection_ok(r):
    """Did YOLO + describe() see what the scene script says was happening?"""
    d = r["detect_expected"]
    return ((d.get("people") is None or r["people"] == d["people"])
            and (d.get("lying") is None or r["lying"] == d["lying"])
            and (d.get("still") is None or (r["still_s"] >= 10) == d["still"]))


def accuracy(rows, model, q=None):
    hits = [(r["models"][model]["probs"][k] >= .5) == v
            for r in rows for k, v in r["expected"].items() if q in (None, k)]
    return round(statistics.fmean(hits), 3) if hits else None


def score(rows, names):
    """Accuracy vs the scene script's expected answers. `given_detection_ok` keeps only ticks where
    the camera state was right, so it isolates the classifier from YOLO/describe() misses."""
    ok = [r for r in rows if detection_ok(r)]
    qs = list(rows[0]["expected"])
    return {"ticks": len(rows), "detection_ok_rate": round(len(ok) / len(rows), 3),
            "models": {n: {"accuracy": accuracy(rows, n), "accuracy_given_detection_ok": accuracy(ok, n),
                           "by_question": {q: accuracy(rows, n, q) for q in qs},
                           "laya_ms_p50": stats([r["models"][n]["ms"] for r in rows])["p50"]} for n in names}}


def summarize(rows):
    names = list(rows[0]["models"])
    qs = list(rows[0]["models"][names[0]]["probs"])
    temps = [r["temp_c"] for r in rows]
    out = {"schema_version": 1, "ticks": len(rows),
           "duration_s": round(rows[-1]["t"] - rows[0]["t"], 1),
           "tick_period_s": stats([b["t"] - a["t"] for a, b in zip(rows, rows[1:])]),
           "capture_ms": stats([r["capture_ms"] for r in rows]),
           "yolo_ms": stats([r["yolo_ms"] for r in rows]),
           "people_seen": dict(collections.Counter(str(r["people"]) for r in rows)),
           "states_seen": dict(collections.Counter(r["state"] for r in rows).most_common()),
           "temp_c": {"start": temps[0], "max": max(temps), "end": temps[-1]},
           "peak_rss_mb": max(r["peak_rss_mb"] for r in rows),
           "models": {}, "comparison": None, "scenes": None}
    for n in names:
        lat = [r["models"][n]["ms"] for r in rows]
        out["models"][n] = {
            "laya_ms": stats(lat),
            # as if this model ran alone: capture + YOLO + this model's Laya call
            "end_to_end_ms": stats([r["capture_ms"] + r["yolo_ms"] + r["models"][n]["ms"] for r in rows]),
            "positive_rate": {q: round(statistics.fmean(r["models"][n]["probs"][q] >= .5 for r in rows), 3)
                              for q in qs}}
    if len(names) == 2:
        a, b = names
        pa = lambda r, q: r["models"][a]["probs"][q]
        pb = lambda r, q: r["models"][b]["probs"][q]
        out["comparison"] = {
            "laya_p50_ratio": f"{a}/{b}",
            "laya_p50_speedup": round(out["models"][a]["laya_ms"]["p50"] / out["models"][b]["laya_ms"]["p50"], 3),
            "by_question": {q: {
                "decision_agreement": round(statistics.fmean((pa(r, q) >= .5) == (pb(r, q) >= .5) for r in rows), 3),
                "mean_abs_prob_diff": round(statistics.fmean(abs(pa(r, q) - pb(r, q)) for r in rows), 3)}
                for q in qs}}
    # scored = scene ticks 2+: a scene's first tick measures motion against the previous scene's last frame
    scored = [r for r in rows if r.get("expected") and r.get("scene_tick", 0) >= 2]
    if scored:
        out["scenes"] = {"scoring": "scene ticks 2+ (tick 1 straddles the scene change)",
                         "overall": score(scored, names),
                         "by_scene": {s: score([r for r in scored if r["scene"] == s], names)
                                      for s in dict.fromkeys(r["scene"] for r in scored)}}
    return out


def load(run):
    run = Path(run)
    meta = json.loads((run / "meta.json").read_text())
    rows = [json.loads(l) for l in (run / "ticks.jsonl").read_text().splitlines() if l.strip()]
    s = summarize(rows) if rows else None
    if s:
        (run / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    return meta, s


def table(runs):
    out = ["| run | threads | policy | model | ticks | load s | warmup s | RAM Δ MB | Laya p50 ms | Laya p95 ms "
           "| end-to-end p50 ms | peak RSS MB | max °C |", "|" + "---|" * 13]
    notes = []
    for meta, s in runs:
        if not s:
            notes.append(f"- {meta['run_id']}: no ticks recorded")
            continue
        for n, m in s["models"].items():
            ld = meta["models"][n]
            out.append(f"| {meta['run_id']} | {meta['threads']} | {meta['policy']} | {n} | {s['ticks']} "
                       f"| {ld['load_s']} | {ld['warmup_s']} | {ld['rss_delta_mb']} | {m['laya_ms']['p50']} "
                       f"| {m['laya_ms']['p95']} | {m['end_to_end_ms']['p50']} | {s['peak_rss_mb']} "
                       f"| {s['temp_c']['max']} |")
        if s["comparison"]:
            c = s["comparison"]
            agree = ", ".join(f"{q} {v['decision_agreement']:.0%}" for q, v in c["by_question"].items())
            notes.append(f"- {meta['run_id']}: Laya p50 {c['laya_p50_ratio']} = {c['laya_p50_speedup']}x; "
                         f"decision agreement: {agree}")
        if s.get("scenes"):
            notes += ["", f"Scene scores for {meta['run_id']} ({s['scenes']['scoring']}):", "",
                      "| scene | ticks | detection ok | " + " | ".join(
                          f"{n} acc | {n} acc (det ok) | {n} p50 ms" for n in s["models"]) + " |",
                      "|" + "---|" * (3 + 3 * len(s["models"]))]
            pc = lambda v: "-" if v is None else f"{v:.0%}"
            for name, sc in [("ALL", s["scenes"]["overall"])] + list(s["scenes"]["by_scene"].items()):
                notes.append(f"| {name} | {sc['ticks']} | {pc(sc['detection_ok_rate'])} | " + " | ".join(
                    f"{pc(m['accuracy'])} | {pc(m['accuracy_given_detection_ok'])} | {m['laya_ms_p50']}"
                    for m in sc["models"].values()) + " |")
    return "\n".join(out + [""] + notes)


def selftest():
    assert pct(list(range(1, 21)), .95) == 19 and pct([5], .5) == 5
    tick = lambda t, ms_a, pa, pb: {"t": t, "capture_ms": 10, "yolo_ms": 500, "people": 1, "state": "s",
                                    "temp_c": 40 + t, "peak_rss_mb": 2000 + t,
                                    "models": {"a": {"ms": ms_a, "probs": {"q": pa}},
                                               "b": {"ms": 2000, "probs": {"q": pb}}}}
    s = summarize([tick(0, 1000, .9, .2), tick(10, 3000, .1, .2)])
    assert s["models"]["a"]["laya_ms"]["p50"] == 1000
    assert s["models"]["a"]["end_to_end_ms"]["p50"] == 1510
    assert s["models"]["a"]["positive_rate"]["q"] == .5
    assert s["comparison"]["laya_p50_speedup"] == .5
    assert s["comparison"]["by_question"]["q"] == {"decision_agreement": .5, "mean_abs_prob_diff": .4}
    assert s["temp_c"] == {"start": 40, "max": 50, "end": 50} and s["peak_rss_mb"] == 2010
    assert s["scenes"] is None
    # scene scoring: tick 1 of the scene is skipped; tick 3 has a wrong detection (0 people, expected 1)
    scene = {"scene": "down", "expected": {"q": True}, "detect_expected": {"people": 1, "lying": True, "still": True},
             "lying": True, "still_s": 30}
    rows = [dict(tick(t, 1000, pa, .2), scene_tick=k, **scene) for t, k, pa in ((0, 1, .1), (10, 2, .9), (20, 3, .1))]
    rows[2]["people"] = 0
    sc = summarize(rows)["scenes"]
    assert sc["overall"]["ticks"] == 2 and sc["overall"]["detection_ok_rate"] == .5
    assert sc["overall"]["models"]["a"] == {"accuracy": .5, "accuracy_given_detection_ok": 1.0, "by_question": {"q": .5},
                                            "laya_ms_p50": 1000}
    assert sc["by_scene"]["down"]["models"]["b"]["accuracy"] == 0.0
    table([({"run_id": "x", "threads": 4, "policy": True, "models": {n: {"load_s": 1, "warmup_s": 1, "rss_delta_mb": 1}
                                                                       for n in "ab"}}, summarize(rows))])
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        print(table([load(d) for d in sys.argv[1:]]))
