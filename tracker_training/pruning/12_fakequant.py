import argparse, json, shutil
from pathlib import Path
from paths import RETRAINED, RUNS
import torch
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument("--src", default=RETRAINED)
p.add_argument("--out", default=RUNS / "q_int8")
p.add_argument("--embeddings", action="store_true", help="also quantize the token embedding table")
a = p.parse_args()

dst = Path(a.out)
if dst.exists():
    p.error(f"choose a new output directory, {dst} already exists")
sd = load_file(str(Path(a.src) / "model.safetensors"))
new, n_q, n_params, worst = {}, 0, 0, 0.0
for k, v in sd.items():
    big = v.ndim == 2 and v.is_floating_point() and v.numel() >= 100_000
    is_emb = "tok_embeddings" in k
    keep_fp = k.startswith(("scorer", "act_head"))        # tiny and sensitive: leave in FP32
    if big and not keep_fp and (a.embeddings or not is_emb):
        w = v.float()
        scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12)
        q = torch.round(w / scale).clamp(-127, 127)       # the int8 values
        dq = (q * scale).contiguous()
        worst = max(worst, float((dq - w).abs().max() / w.abs().max()))
        new[k] = dq
        n_q += 1
        n_params += v.numel()
    else:
        new[k] = v
shutil.copytree(a.src, dst, ignore=shutil.ignore_patterns("model.safetensors"))
save_file(new, str(dst / "model.safetensors"))
total = sum(v.numel() for v in sd.values())
print("quantized %d tensors, %.1fM of %.1fM params; worst relative rounding error %.4f"
      % (n_q, n_params / 1e6, total / 1e6, worst))
print("estimated real INT8 file: ~%.0f MB (int8 weights + FP32 rest)"
      % ((n_params + 4 * (total - n_params)) / 1e6))
