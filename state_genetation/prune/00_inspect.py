import json, hashlib, re
from pathlib import Path
from collections import defaultdict
from safetensors import safe_open

CKPT_DIR = Path(r"C:\ondevice_ml\state_genetation\tracker_handoff\tracker-dec02_checkpoint\tracker-dec02\final\checkpoint")
EXPECTED_SHA = "44f48325fa1564450735123a3e7d1f8ac848c57458f12f98d3896053cc8aa58d"

# 1. What's in the folder
print("Files:")
for p in sorted(CKPT_DIR.iterdir()):
    print(f"  {p.name:40s} {p.stat().st_size/1e6:10.1f} MB")

# 2. Verify the weights file
h = hashlib.sha256()
with open(CKPT_DIR / "model.safetensors", "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
print("\nSHA-256 matches handoff:", h.hexdigest() == EXPECTED_SHA)

# 3. Config
cfg_path = CKPT_DIR / "config.json"
if cfg_path.exists():
    cfg = json.loads(cfg_path.read_text())
    print("\nconfig.json:")
    print(json.dumps(cfg, indent=2))

# 4. Tensor inventory (header only, no weights loaded)
groups = defaultdict(lambda: [0, 0])   # prefix -> [n_tensors, n_params]
layer0 = []
with safe_open(CKPT_DIR / "model.safetensors", "pt") as f:
    for k in f.keys():
        shape = f.get_slice(k).get_shape()
        n = 1
        for s in shape: n *= s
        prefix = re.sub(r"\.\d+\.", ".N.", k)
        prefix = ".".join(prefix.split(".")[:3]) if ".N." in prefix else ".".join(k.split(".")[:2])
        groups[prefix][0] += 1
        groups[prefix][1] += n
        if re.search(r"layers\.0\.", k) or "layers" not in k:
            layer0.append((k, shape))

print("\nParams by group:")
total = 0
for k, (nt, npar) in sorted(groups.items()):
    print(f"  {k:55s} {nt:4d} tensors {npar/1e6:9.2f} M")
    total += npar
print(f"  TOTAL {total/1e6:.2f} M")

print("\nLayer 0 + all non-layer tensors:")
for k, s in layer0:
    print(f"  {k:70s} {tuple(s)}")