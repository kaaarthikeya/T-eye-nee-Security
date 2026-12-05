import ast, re
from pathlib import Path
import laya

HAND = Path(r"C:\ondevice_ml\state_genetation\tracker_handoff\tracker-dec02_handoff\tracker-dec02")
out = []

def sec(title, body):
    out.append(f"\n########## {title} ##########\n{body}\n")

# versions
import torch, transformers
sec("versions", f"laya {laya.__version__}  torch {torch.__version__}  transformers {transformers.__version__}")

# handoff documents
for rel in ["handoff/REPORT.md", "handoff/locked_candidate.json"]:
    sec(rel, (HAND / rel).read_text(encoding="utf-8"))

# data format: first two lines of a couple of files, truncated
for rel in ["data/train.jsonl", "handoff/predictions_candidate.jsonl"]:
    with open(HAND / rel, encoding="utf-8") as f:
        lines = [next(f)[:1500].rstrip() for _ in range(2)]
    sec(rel + " (first 2 lines, truncated)", "\n".join(lines))

# Laya source
pkg = Path(laya.__file__).parent
hits = []
for f in sorted(pkg.rglob("*.py")):
    for i, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        if re.search(r"onnx\.export|def \w*export\w*|class \w+\(.*Module.*\)", line):
            hits.append(f"{f.relative_to(pkg)}:{i}: {line.strip()}")
sec("export hits and nn.Module classes", "\n".join(hits) or "none")

WANT = {"load_checkpoint", "build_head", "build_sequence", "uses_parallel_layout"}
for f in sorted(pkg.rglob("*.py")):
    src = f.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        continue
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            continue
        seg = ast.get_source_segment(src, node) or ""
        if node.name in WANT or (isinstance(node, ast.ClassDef) and "act_head" in seg):
            sec(f"{f.relative_to(pkg)}: {node.name}", seg)

dest = Path("laya_excerpt.txt")
dest.write_text("".join(out), encoding="utf-8")
print(f"wrote {dest.resolve()}  ({dest.stat().st_size/1e3:.0f} KB)")
for block in "".join(out).split("########## ")[1:]:
    title, _, body = block.partition(" ##########")
    print(f"  {len(body)/1e3:7.1f} KB  {title}")