import ast, re
from pathlib import Path
import laya

ROOT = Path(r"C:\ondevice_ml\state_genetation\tracker_handoff\tracker-dec02_checkpoint\tracker-dec02")

print("== run dir top level ==")
for p in sorted(ROOT.iterdir()):
    print("  ", p.name + ("/" if p.is_dir() else ""))
print("\n== key files ==")
for rel in ["data/train.jsonl", "data/val.jsonl", "data/test.jsonl", "data/questions.json",
            "handoff/REPORT.md", "handoff/test_metrics.json", "handoff/predictions_candidate.jsonl",
            "handoff/predictions_lookup.jsonl", "handoff/locked_candidate.json", "base/model.safetensors"]:
    p = ROOT / rel
    print(f"  {rel:42s}", f"{p.stat().st_size/1e6:.1f} MB" if p.exists() else "MISSING")

rep = ROOT / "handoff" / "REPORT.md"
if rep.exists():
    print("\n== REPORT.md ==")
    print(rep.read_text(encoding="utf-8")[:6000])

pkg = Path(laya.__file__).parent
print("\n== laya", laya.__version__, "at", pkg)
for f in sorted(pkg.rglob("*.py")):
    print(f"  {f.relative_to(pkg)}  {len(f.read_text(encoding='utf-8', errors='ignore').splitlines())} lines")

WANT = {"build_head", "serialize_state", "encode_text", "render_options", "finetune"}
AGENT_METHODS = re.compile(r"__init__|predict_batch|forward|encode|load|_run|_batch", re.I)
out = []
for f in sorted(pkg.rglob("*.py")):
    src = f.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        continue
    for node in tree.body:
        seg = ast.get_source_segment(src, node) or ""
        if isinstance(node, ast.ClassDef):
            if "act_head" in seg:
                out.append(f"# ===== {f.name}: class {node.name} =====\n{seg}\n")
            elif node.name == "Agent":
                names = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                out.append(f"# ===== {f.name}: Agent methods: {names} =====\n")
                for n in node.body:
                    if isinstance(n, ast.FunctionDef) and AGENT_METHODS.search(n.name):
                        out.append(f"# ----- Agent.{n.name} -----\n{ast.get_source_segment(src, n)}\n")
        elif isinstance(node, ast.FunctionDef) and node.name in WANT:
            out.append(f"# ===== {f.name}: def {node.name} =====\n{seg}\n")

dest = Path("laya_excerpt.txt")
dest.write_text("\n".join(out), encoding="utf-8")
print(f"\nwrote {dest.resolve()} ({dest.stat().st_size/1e3:.0f} KB)")