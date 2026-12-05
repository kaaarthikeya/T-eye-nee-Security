import json
from pathlib import Path

ROOT = Path(r"C:\ondevice_ml\state_genetation\tracker_handoff\tracker-dec02_checkpoint\tracker-dec02")
CKPT = ROOT / "final" / "checkpoint"

print("== encoder/ ==")
for p in sorted((CKPT / "encoder").rglob("*")):
    print(" ", p.relative_to(CKPT), f"{p.stat().st_size/1e6:.2f} MB" if p.is_file() else "")
cfg = CKPT / "encoder" / "config.json"
if cfg.exists():
    print(json.dumps(json.loads(cfg.read_text()), indent=2))

for name in ["rl_agent_config.json", "train_report.json"]:
    p = CKPT / name
    print(f"\n== {name} ==")
    print(p.read_text()[:4000])

print("\n== questions.json (first 1500 chars) ==")
print((CKPT / "questions.json").read_text()[:1500])

print("\n== tokenizer/ ==")
for p in sorted((CKPT / "tokenizer").iterdir()):
    print(" ", p.name)

print("\n== python files under the handoff folder ==")
for p in sorted(ROOT.parent.rglob("*.py")):
    print(" ", p)

hand = ROOT.parent / "handoff" / "locked_candidate.json"
if hand.exists():
    print("\n== locked_candidate.json ==")
    print(hand.read_text()[:3000])