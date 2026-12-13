import argparse, json, os
from pathlib import Path

def save_checkpoint_fp32(model, tok, cfg, path):
    import torch
    from safetensors.torch import save_file
    if os.path.basename(os.path.normpath(path)) == "checkpoint_latest":
        return
    os.makedirs(path, exist_ok=True)
    weights = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point() and v.dtype != torch.float32:
            raise RuntimeError("live weight %s is %s, not float32" % (k, v.dtype))
        weights[k] = v.detach().to("cpu", copy=True).contiguous()
    save_file(weights, os.path.join(path, "model.safetensors"))
    model.encoder.config.save_pretrained(os.path.join(path, "encoder"))
    tok.save_pretrained(os.path.join(path, "tokenizer"))
    with open(os.path.join(path, "rl_agent_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True, help="the pruned folder")
p.add_argument("--train", required=True)
p.add_argument("--val", required=True)
p.add_argument("--out", required=True)
p.add_argument("--lr", type=float, default=2.5e-5)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--micro-batch", type=int, default=8)
p.add_argument("--grad-accum", type=int, default=8)
p.add_argument("--device", default="cuda:0")
a = p.parse_args()

import laya.train as lt
assert hasattr(lt, "save_checkpoint"), "this laya version has no save_checkpoint to patch"
lt.save_checkpoint = save_checkpoint_fp32

Path(a.out).mkdir(parents=True, exist_ok=True)
fit_path = Path(a.out) / "fit_data.jsonl"
with open(fit_path, "w", encoding="utf-8", newline="\n") as f:
    for src in (a.train, a.val):               # NOT the test split
        with open(src, encoding="utf-8") as g:
            for line in g:
                if line.strip():
                    f.write(line if line.endswith("\n") else line + "\n")

cfg = lt.TrainConfig(loss="soft-ce", encoder_lr=a.lr, head_lr=1e-4, weight_decay=0.01,
                     freeze_encoder=False, seed=0, calib_frac=0.1, calib_max=400,
                     epochs=a.epochs, micro_batch=a.micro_batch, grad_accum=a.grad_accum)
summary = lt.finetune(data=str(fit_path), model_dir=a.model_dir,
                      output_dir=str(Path(a.out) / "checkpoint"), config=cfg, device=a.device)
print(json.dumps({k: summary[k] for k in ("epoch_loss", "train_items", "calibration_items", "temperature")}, indent=2))

from safetensors import safe_open
with safe_open(str(Path(a.out) / "checkpoint" / "model.safetensors"), framework="pt") as f:
    dt = {str(f.get_slice(k).get_dtype()) for k in f.keys()}
print("saved dtypes:", dt)