import argparse, json, re, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
import evalkit as ek

LAYER_RE = re.compile(r"^encoder\.layers\.(\d+)\.(.+)$")
p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--drop", default="", help="comma-separated layer indices to remove (never 0)")
p.add_argument("--ffn-keep", type=float, default=1.0, help="fraction of FFN neurons to keep per layer")
p.add_argument("--analysis", default=None, help="runs/analysis.pt from 08_analyse.py (activation-based scores)")
a = p.parse_args()

src, dst = Path(ek.CKPT), Path(a.out)
if dst.exists():
    p.error(f"choose a new output directory, {dst} already exists")
cfg = json.loads((src / "encoder" / "config.json").read_text())
L, I = cfg["num_hidden_layers"], cfg["intermediate_size"]
drop = sorted(int(x) for x in a.drop.split(",") if x.strip())
if 0 in drop or any(d < 0 or d >= L for d in drop):
    sys.exit("layer 0 cannot be dropped (it has no attn_norm) and indices must be in 0..%d" % (L - 1))
keep = [i for i in range(L) if i not in drop]
k = I if a.ffn_keep >= 1.0 else max(8, int(round(I * a.ffn_keep / 8)) * 8)   # multiple of 8
analysis = torch.load(a.analysis) if a.analysis else None

sd = load_file(str(src / "model.safetensors"))

def scores(i):
    wi = sd["encoder.layers.%d.mlp.Wi.weight" % i].float()
    wo = sd["encoder.layers.%d.mlp.Wo.weight" % i].float()
    out_norm = wo.norm(dim=0)
    if analysis is not None:
        return analysis["ffn_mean_act"][i].float() * out_norm
    return wi[:I].norm(dim=1) * wi[I:].norm(dim=1) * out_norm

new = {}
for key, v in sd.items():
    m = LAYER_RE.match(key)
    if not m:
        new[key] = v
        continue
    i, rest = int(m.group(1)), m.group(2)
    if i not in keep:
        continue
    if k < I and rest in ("mlp.Wi.weight", "mlp.Wo.weight"):
        continue
    new["encoder.layers.%d.%s" % (keep.index(i), rest)] = v

if k < I:
    for j, i in enumerate(keep):
        idx = scores(i).topk(k).indices.sort().values
        wi = sd["encoder.layers.%d.mlp.Wi.weight" % i]
        wo = sd["encoder.layers.%d.mlp.Wo.weight" % i]
        # GLU: rows [0,I) are the activated half, rows [I,2I) the gate; keep the same neurons in both
        new["encoder.layers.%d.mlp.Wi.weight" % j] = torch.cat([wi[idx], wi[I + idx]]).contiguous()
        new["encoder.layers.%d.mlp.Wo.weight" % j] = wo[:, idx].contiguous()

shutil.copytree(src, dst, ignore=shutil.ignore_patterns("model.safetensors"))
cfg2 = dict(cfg, intermediate_size=k, num_hidden_layers=len(keep),
            layer_types=[cfg["layer_types"][i] for i in keep])
(dst / "encoder" / "config.json").write_text(json.dumps(cfg2, indent=2), encoding="utf-8")
save_file({kk: vv.contiguous() for kk, vv in new.items()}, str(dst / "model.safetensors"))
(dst / "prune_info.json").write_text(json.dumps(
    {"source_sha256": "44f48325fa1564450735123a3e7d1f8ac848c57458f12f98d3896053cc8aa58d",
     "dropped_layers": drop, "kept_layers": keep, "ffn_keep_ratio": a.ffn_keep, "intermediate_size": k,
     "importance": "activation" if analysis else "weight_norm"}, indent=2), encoding="utf-8")

# ---- verify: strict load through Laya's own loader
from laya.train import load_checkpoint
model, tok, c = load_checkpoint(str(dst))
n = sum(p.numel() for p in model.parameters())
size = (dst / "model.safetensors").stat().st_size / 1e6
print("loaded OK | layers %d | ffn %d | params %.1fM | file %.0f MB (original 1685 MB)"
      % (len(model.encoder.layers), model.encoder.config.intermediate_size, n / 1e6, size))
if not drop and k == I:
    same = all(torch.equal(new[kk], sd[kk]) for kk in sd)
    print("identity self-test (nothing pruned): tensors identical =", same)
print("layer_types:", model.encoder.config.layer_types)
