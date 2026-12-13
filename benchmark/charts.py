"""Slide charts (PNG) for REPORT.md from the board runs.

  .venv/bin/python benchmark/charts.py LIVE_RUN REPLAY_A REPLAY_B [--out benchmark/runs/charts]
"""
import argparse, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from report import QS, by_scene, correct, load, med, peak_rss, secs

A_COL, B_COL = "#257de0", "#f47230"          # dataviz reference palette, slots 1-2 (validated)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.dpi": 200})
NORMAL = {"is_emergency": False, "is_expected_activity": True, "requires_employee_intervention": False}


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def label_bars(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=10)


def a_vs_b(ra, rb, out):
    ma, mb = ra["meta"]["model"], rb["meta"]["model"]
    panels = [("Median s per decision", [med([secs(r) for r in ra["rows"]]), med([secs(r) for r in rb["rows"]])], "{:.1f}"),
              ("Peak RAM (MB)", [peak_rss(ra["rows"]), peak_rss(rb["rows"])], "{:.0f}"),
              ("Model file (MB)", [ma["size_mb"], mb["size_mb"]], "{:.0f}"),
              ("Load + warm-up (s)", [ma["load_s"] + ma["warmup_s"], mb["load_s"] + mb["warmup_s"]], "{:.0f}")]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.6))
    for ax, (title, vals, fmt) in zip(axes, panels):
        bars = ax.bar(["A  FP32", "B  pruned+INT8"], vals, color=[A_COL, B_COL], width=.55)
        label_bars(ax, bars, fmt)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_ylim(0, max(vals) * 1.18)
        clean(ax)
    fig.suptitle("Model A vs B on the Arduino UNO Q (same 78 states, 4 threads)", x=.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "chart_a_vs_b.png")


def accuracy(live, out):
    scenes = list(by_scene(live["rows"]).items())
    got = [sum(sum(correct(r).values()) for r in rows) for _, rows in scenes]
    base = [sum(sum(NORMAL[q] == r["expected"][q] for q in QS) for r in rows) for _, rows in scenes]
    n = [3 * len(rows) for _, rows in scenes]
    x = range(len(scenes))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bars = ax.bar(x, [100 * g / k for g, k in zip(got, n)], color=A_COL, width=.55, label="A and B (identical answers)")
    label_bars(ax, bars, "{:.0f}%")
    ax.scatter(x, [100 * b / k for b, k in zip(base, n)], marker="_", s=900, lw=2.5, color=INK, zorder=3,
               label='Always answer "normal"')
    ax.set_xticks(list(x), [s.replace("_", " ") for s, _ in scenes])
    ax.set_ylim(0, 115)
    ax.set_ylabel("answers correct (%)")
    ax.legend(frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.13))
    ax.set_title(f"Live accuracy per scene: {sum(got)}/{sum(n)} vs {sum(base)}/{sum(n)} for always-normal",
                 loc="left", fontsize=13, pad=26)
    clean(ax)
    fig.tight_layout()
    fig.savefig(out / "chart_accuracy_by_scene.png")


def latency(live, out):
    ks = ("capture", "track", "model")
    vals = [med([r["ms"][k] for r in live["rows"]]) / 1000 for k in ks]
    fig, ax = plt.subplots(figsize=(9, 1.9))
    left = 0
    for k, v, c in zip(ks, vals, ("#9dc8f7", "#519ced", A_COL)):
        ax.barh([0], [v], left=left, color=c, height=.5, edgecolor="white", lw=2)
        ax.text(left + v / 2, 0, f"{k}\n{v:.1f} s", ha="center", va="center", color=INK, fontsize=10)
        left += v
    ax.set_title(f"Camera to decision, live, model A: {med([r['ms']['total'] for r in live['rows']]) / 1000:.1f} s median",
                 loc="left", fontsize=13)
    ax.set_yticks([])
    ax.set_xlabel("seconds")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "chart_latency.png")


def history(ra, rb, out):
    # ponytail: Nov-22 numbers are fixed history (run 20261122T183029Z_t4_policy_scenes, prose input + policy)
    names = ["Base Laya\n(Nov, prose)", "UCA Laya\n(Nov, prose)", "A tracker\nFP32", "B tracker\npruned+INT8"]
    vals = [16.5, 7.8, med([secs(r) for r in ra["rows"]]), med([secs(r) for r in rb["rows"]])]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(names, vals, color=["#b3b3b3", "#b3b3b3", A_COL, B_COL], width=.55)
    label_bars(ax, bars, "{:.1f} s")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("median s per decision")
    ax.set_title("Seconds per 3-question decision on the UNO Q, 4 threads", loc="left", fontsize=13)
    clean(ax)
    fig.tight_layout()
    fig.savefig(out / "chart_models_over_time.png")


def threads(out):
    # ponytail: fixed history, runs 20261122T*_t{1,2,4}_policy_scenes (empty room, median s per decision)
    t = [1, 2, 4]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for name, ys, c in (("Base Laya INT8", [58.4, 29.3, 16.3], "#b3b3b3"), ("UCA Laya INT8", [27.5, 13.9, 7.7], A_COL)):
        ax.plot(t, ys, color=c, lw=2, marker="o", ms=7, label=name)
        for x, y in zip(t, ys):
            ax.annotate(f"{y:.1f}", (x, y), xytext=(6, 4), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xticks(t)
    ax.set_xlabel("ONNX Runtime threads")
    ax.set_ylabel("median s per decision")
    ax.set_ylim(0, 65)
    ax.legend(frameon=False)
    ax.set_title("Thread scaling on the UNO Q (Nov 22 run)", loc="left", fontsize=12)
    clean(ax)
    fig.tight_layout()
    fig.savefig(out / "chart_threads.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("live"), p.add_argument("replay_a"), p.add_argument("replay_b")
    p.add_argument("--out", default=Path(__file__).resolve().parent / "runs/charts")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    live, ra, rb = load(a.live), load(a.replay_a), load(a.replay_b)
    a_vs_b(ra, rb, out), accuracy(live, out), latency(live, out), history(ra, rb, out), threads(out)
    print("charts in", out)
