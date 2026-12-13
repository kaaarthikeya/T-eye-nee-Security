"""Export a Laya checkpoint folder to an FP32 ONNX bundle that laya.onnx_agent.ONNXAgent can load.

  python tracker_training/compression/export_onnx.py <checkpoint_dir> <out_dir>

out_dir gets laya.onnx (+ laya.onnx.data if large), rl_agent_config.json, questions.json, tokenizer/,
sha256.txt. Graph I/O matches what ONNXAgent feeds and reads: inputs input_ids, attention_mask,
marker_pos, marker_mask, qtype; outputs logits, act_logits (= DecisionModel.forward).
Trust comes from score_onnx.py against the PyTorch predictions, not from this script.
"""
import hashlib, json, shutil, sys
from pathlib import Path

import torch
from laya import Agent
from laya.train import load_checkpoint

ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
questions = json.loads((ckpt / "questions.json").read_text(encoding="utf-8"))

# A real collated batch from laya's own encode path: two states of different lengths, 3 questions each.
agent = Agent(str(ckpt), device="cpu", compile=False)
grabbed, forward = {}, agent._forward
agent._forward = lambda b: (grabbed.setdefault("b", b), forward(b))[1]
agent.predict_batch(["Window: 3s | People: 0 | Objects: none | Motion: none",
                     "Window: 3s | People: 2 | track1: moving fast, left to right, bottom-left | track2: stationary, "
                     "center | track1 close to track2 for 1.2s | Objects: backpack near track2 | Motion: high"], questions)
b = grabbed["b"]
del agent

model, _, _ = load_checkpoint(str(ckpt))   # fp32, cpu
model.eval()
names = ["input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"]
args = tuple(b[n] for n in names)
with torch.no_grad():
    ref = model(*args)

onnx_path = out / "laya.onnx"
torch.onnx.export(
    model, args, str(onnx_path), input_names=names, output_names=["logits", "act_logits"],
    dynamic_axes={"input_ids": {0: "rows", 1: "seq"}, "attention_mask": {0: "rows", 1: "seq"},
                  "marker_pos": {0: "rows", 1: "markers"}, "marker_mask": {0: "rows", 1: "markers"},
                  "qtype": {0: "rows"}, "logits": {0: "rows", 1: "markers"}, "act_logits": {0: "rows"}},
    opset_version=17, dynamo=False)   # legacy tracer: laya's _DynamicMultiheadAttention is written for it

import onnxruntime as ort
sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
feeds = {n: (b[n].numpy().astype(bool) if n == "marker_mask" else b[n].numpy().astype("int64")) for n in names}
got = sess.run(["logits", "act_logits"], feeds)
for name, r, g in zip(["logits", "act_logits"], ref, got):
    print(f"{name}: max |torch - onnx| = {abs(r.numpy() - g).max():.2e}")

for f in ("rl_agent_config.json", "questions.json"):
    shutil.copy2(ckpt / f, out / f)
shutil.copytree(ckpt / "tokenizer", out / "tokenizer", dirs_exist_ok=True)
h = hashlib.sha256()
for f in sorted(out.glob("laya.onnx*")):
    h.update(f.read_bytes())
(out / "sha256.txt").write_text(h.hexdigest() + "\n")
print("wrote", out, "sha256", h.hexdigest()[:12], "size MB",
      round(sum(f.stat().st_size for f in out.glob("laya.onnx*")) / 2**20, 1))
