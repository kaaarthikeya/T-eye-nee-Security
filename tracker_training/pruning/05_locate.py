import os, re
from pathlib import Path
import laya

from paths import TRACKER

SEARCH = [TRACKER.parent]
TARGETS = {"locked_candidate.json", "test.jsonl", "train.jsonl", "val.jsonl",
           "REPORT.md", "predictions_candidate.jsonl", "test_metrics.json", "train_tracker.py"}

print("== locating run-directory files ==")
for root in SEARCH:
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in {".git", "__pycache__", "node_modules", ".venv"}]
        for f in fn:
            if f in TARGETS or f.endswith(".onnx"):
                p = Path(dp) / f
                print(f"  {p}  {p.stat().st_size/1e6:.1f} MB")

pkg = Path(laya.__file__).parent

print("\n== onnx_agent.py: top of file + class/def outline ==")
src = (pkg / "onnx_agent.py").read_text(encoding="utf-8", errors="ignore")
print("\n".join(src.splitlines()[:60]))
print("\n-- outline --")
for i, line in enumerate(src.splitlines(), 1):
    if re.match(r"\s*(class|def)\s+\w+", line):
        print(f"  {i}: {line.strip()}")

print("\n== train.py: finetune signature ==")
t = (pkg / "train.py").read_text(encoding="utf-8", errors="ignore")
m = re.search(r"def finetune\(.*?\):", t, re.S)
print(m.group(0) if m else "not found")

print("\n== cli: export-related commands ==")
c = (pkg / "cli.py").read_text(encoding="utf-8", errors="ignore")
for i, line in enumerate(c.splitlines(), 1):
    if re.search(r"onnx|export", line, re.I):
        print(f"  {i}: {line.strip()}")