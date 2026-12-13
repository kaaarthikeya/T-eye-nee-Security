import numpy as np, onnx
from onnx import numpy_helper, helper, TensorProto
from safetensors.torch import load_file
from paths import RETRAINED, ONNX

SRC, DST = ONNX / "model_fp32.onnx", ONNX / "model_int8_wo.onnx"
m = onnx.load(SRC)
g = m.graph

# scorer / act_head weights stay FP32 (as in the validated fake-quant test); find them by value
sd = load_file(str(RETRAINED / "model.safetensors"))
protect = []
for k, v in sd.items():
    if k.startswith(("scorer", "act_head")) and v.ndim == 2:
        a = v.numpy()
        protect += [a, a.T]

consumers = {}
for n in g.node:
    for idx, name in enumerate(n.input):
        consumers.setdefault(name, []).append((n, idx))

new_nodes, drop, added = [], set(), []
n_q = n_skip = 0
for init in list(g.initializer):
    w = numpy_helper.to_array(init)
    if w.ndim != 2 or w.size < 100_000 or w.dtype != np.float32:
        continue
    users = consumers.get(init.name, [])
    axis = None
    ok = bool(users)
    for node, idx in users:
        if node.op_type == "Gather" and idx == 0:
            a = 0
        elif node.op_type == "MatMul" and idx == 1:
            a = 1
        elif node.op_type == "Gemm" and idx == 1:
            tb = next((at.i for at in node.attribute if at.name == "transB"), 0)
            a = 0 if tb else 1
        else:
            ok = False
            break
        axis = a if axis is None else (axis if axis == a else None)
        if axis is None:
            ok = False
            break
    if not ok or any(p.shape == w.shape and np.array_equal(p, w) for p in protect):
        n_skip += 1
        continue
    red = 1 - axis                                    # reduce over the other dimension
    scale = np.maximum(np.abs(w).max(axis=red) / 127.0, 1e-12).astype(np.float32)
    shape = [1, 1]; shape[axis] = -1
    q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
    added += [numpy_helper.from_array(q, init.name + "_q"),
              numpy_helper.from_array(scale, init.name + "_scale")]
    new_nodes.append(helper.make_node("DequantizeLinear", [init.name + "_q", init.name + "_scale"],
                                      [init.name], axis=axis, name="dq_" + init.name))
    drop.add(init.name)
    n_q += 1

keep = [i for i in g.initializer if i.name not in drop]
del g.initializer[:]
g.initializer.extend(keep + added)
for inp in [i for i in g.input if i.name in drop]:
    g.input.remove(inp)
for i, nd in enumerate(new_nodes):
    g.node.insert(i, nd)
onnx.save(m, DST)
import os
print("quantized %d weight tensors, left %d large ones in FP32" % (n_q, n_skip))
print("file: %.0f MB" % (os.path.getsize(DST) / 1e6))