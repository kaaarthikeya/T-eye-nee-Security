import sys, time
import numpy as np, onnxruntime as ort
import pkit as ek
from paths import RETRAINED, ONNX
import onnxkit as ok
from laya.train import load_checkpoint
tt = ek.tt

n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
_, tok, cfg = load_checkpoint(str(RETRAINED))
rows = ek.load_test(n)
qs = rows[0]["questions"]

def run(path, bs=8):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    preds, t = {}, time.time()
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        lg = sess.run(["logits"], ok.make_batch(tok, cfg, [r["state"] for r in chunk], qs))[0]
        for j, r in enumerate(chunk):
            for qi, q in enumerate(ok.QIDS):
                v = lg[j * 3 + qi]
                preds[(r["id"], q)] = bool(v[1] > v[0])          # option 1 = yes
    return preds, time.time() - t

ref, t0 = run(ONNX / "model_fp32.onnx")
q8, t1 = run(ONNX / "model_int8_wo.onnx")
for name, p, t in (("fp32 onnx", ref, t0), ("int8 onnx", q8, t1)):
    m = tt.summarize(p, rows)
    print("%-10s macro-F1 %.4f  emergency misses %d/%d  false alarms %d/%d  (%.0fs on this PC's CPU)"
          % (name, m["mean_macro_f1"], m["emergency_misses"], m["emergency_positives"],
             m["emergency_false_alarms"], m["emergency_negatives"], t))
print("decision flips int8 vs fp32 onnx: %d of %d" % (sum(ref[k] != q8[k] for k in ref), len(ref)))