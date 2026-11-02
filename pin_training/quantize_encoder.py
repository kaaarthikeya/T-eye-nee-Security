import ast
import importlib.util
import json
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from laya import Agent

root = Path(__file__).resolve().parent
source = root / "int8_export/laya.onnx"
output = root / "int8_export/laya.encoder_int8.onnx"
checkpoint = root / "runs/20261028T042242_625704Z/checkpoint"
exporter_path = root / "laya-export-tools/scripts/export_onnx.py"

model = onnx.load(str(source))
weight_names = {w.name for w in model.graph.initializer}
selected = []

for node in model.graph.node:
    metadata = {p.key: p.value for p in node.metadata_props}
    scopes = ast.literal_eval(
        metadata.get("pkg.torch.onnx.name_scopes", "[]")
    )
    if (
        node.op_type == "MatMul"
        and "encoder" in scopes
        and len(node.input) > 1
        and node.input[1] in weight_names
    ):
        selected.append(node.name)

if len(selected) != 112:
    raise RuntimeError(f"Expected 112 encoder nodes; found {len(selected)}")

del model.graph.value_info[:]

print(f"Quantizing {len(selected)} encoder nodes...", flush=True)

quantize_dynamic(
    model_input=model,
    model_output=str(output),
    op_types_to_quantize=["MatMul"],
    nodes_to_quantize=selected,
    weight_type=QuantType.QInt8,
    per_channel=False,
    extra_options={"MatMulConstBOnly": True},
)

del model

spec = importlib.util.spec_from_file_location("laya_export_tool", exporter_path)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)

agent = Agent(str(checkpoint), device="cpu", compile=False)
exporter.verify_batch_dynamic(
    agent.model,
    str(output),
    atol=exporter.INT8_ATOL,
)

print("ENCODER INT8 EXPORT VERIFICATION PASSED")
print("Model:", output)