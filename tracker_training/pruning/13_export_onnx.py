import sys, os
import numpy as np, torch, onnx, onnxruntime as ort
import pkit as ek
from paths import RETRAINED, ONNX
import onnxkit as ok
from laya.train import load_checkpoint
from onnxruntime.quantization import quantize_dynamic, QuantType
import torch
torch.backends.mha.set_fastpath_enabled(False)

SRC = sys.argv[1] if len(sys.argv) > 1 else str(RETRAINED)
OUT = ONNX
os.makedirs(OUT, exist_ok=True)
fp32, int8 = os.path.join(OUT, "model_fp32.onnx"), os.path.join(OUT, "model_int8.onnx")

model, tok, cfg = load_checkpoint(SRC)
model.eval()
rows = ek.load_test(8)
qs = rows[0]["questions"]
ex = ok.make_batch(tok, cfg, [r["state"] for r in rows[:2]], qs)
names = ["input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"]

class W(torch.nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m
    def forward(s, a, b, c, d, e):
        return s.m(a, b, c, d, e)

args = tuple(torch.from_numpy(ex[n]) for n in names)
dyn = {"input_ids": {0: "n", 1: "L"}, "attention_mask": {0: "n", 1: "L"},
       "marker_pos": {0: "n", 1: "k"}, "marker_mask": {0: "n", 1: "k"}, "qtype": {0: "n"},
       "logits": {0: "n", 1: "k"}, "act_logits": {0: "n"}}
print("exporting ...")
with torch.no_grad():
    try:
        torch.onnx.export(W(model), args, fp32, input_names=names, output_names=["logits", "act_logits"],
                          dynamic_axes=dyn, opset_version=17, dynamo=False)
    except TypeError:
        torch.onnx.export(W(model), args, fp32, input_names=names, output_names=["logits", "act_logits"],
                          dynamic_axes=dyn, opset_version=17)
print("fp32 onnx: %.0f MB" % (os.path.getsize(fp32) / 1e6))

# check against PyTorch on a differently shaped batch
chk = ok.make_batch(tok, cfg, [r["state"] for r in rows[2:8]], qs)
with torch.no_grad():
    ref, _ = model(*[torch.from_numpy(chk[n]) for n in names])
sess = ort.InferenceSession(fp32, providers=["CPUExecutionProvider"])
got = sess.run(["logits"], chk)[0]
m = chk["marker_mask"]
print("max |logit diff| torch vs onnx (real options only): %.5f" % np.abs(ref.numpy()[m] - got[m]).max())

# quantize
g = onnx.load(fp32)
skip = [n.name for n in g.graph.node if "scorer" in n.name or "act_head" in n.name]
print("keeping %d scorer/act_head nodes in FP32" % len(skip))
for ops in (["MatMul", "Gemm", "Gather"], ["MatMul", "Gemm"]):
    try:
        quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, per_channel=True,
                         op_types_to_quantize=ops, nodes_to_exclude=skip)
        print("quantized ops:", ops)
        break
    except Exception as e:
        print("quantize failed with", ops, "->", repr(e)[:200])
print("int8 onnx: %.0f MB" % (os.path.getsize(int8) / 1e6))