import argparse
import ast
import hashlib
import importlib.util
from pathlib import Path


EXPECTED_CHECKPOINT_SHA256 = (
    "44f48325fa1564450735123a3e7d1f8ac848c57458f12f98d3896053cc8aa58d"
)
EXPECTED_ENCODER_MATMULS = 112


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as model_file:
        for block in iter(lambda: model_file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encoder_matmul_names(model):
    initializer_names = {weight.name for weight in model.graph.initializer}
    selected = []

    for node in model.graph.node:
        if node.op_type != "MatMul" or len(node.input) < 2:
            continue
        if node.input[1] not in initializer_names:
            continue

        metadata = {prop.key: prop.value for prop in node.metadata_props}
        scopes = ast.literal_eval(metadata.get("pkg.torch.onnx.name_scopes", "[]"))
        if "encoder" in scopes:
            selected.append(node.name)

    if len(selected) != EXPECTED_ENCODER_MATMULS:
        raise RuntimeError(
            "Expected {} encoder MatMul nodes; found {}".format(
                EXPECTED_ENCODER_MATMULS, len(selected)
            )
        )
    return selected


def load_exporter(path):
    spec = importlib.util.spec_from_file_location("tracker_laya_exporter", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load ONNX exporter at {}".format(path))
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    if not hasattr(exporter, "verify_batch_dynamic") or not hasattr(exporter, "INT8_ATOL"):
        raise RuntimeError(
            "Exporter must provide verify_batch_dynamic and INT8_ATOL"
        )
    return exporter


def parse_args():
    parser = argparse.ArgumentParser(
        description="Dynamically quantize the tracker Laya encoder to INT8."
    )
    parser.add_argument("--source", required=True, type=Path, help="FP32 ONNX model")
    parser.add_argument("--output", required=True, type=Path, help="New INT8 ONNX path")
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Tracker checkpoint directory containing model.safetensors",
    )
    parser.add_argument(
        "--exporter",
        required=True,
        type=Path,
        help="laya-export-tools/scripts/export_onnx.py",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    checkpoint = args.checkpoint.resolve()
    exporter_path = args.exporter.resolve()
    weights = checkpoint / "model.safetensors"

    if not source.is_file():
        raise FileNotFoundError("FP32 ONNX model not found: {}".format(source))
    if not weights.is_file():
        raise FileNotFoundError("Checkpoint weights not found: {}".format(weights))
    if not exporter_path.is_file():
        raise FileNotFoundError("ONNX exporter not found: {}".format(exporter_path))
    if source == output:
        raise ValueError("Output must not overwrite the FP32 source model")
    if output.exists():
        raise FileExistsError("Output already exists; choose a new path: {}".format(output))

    actual_hash = sha256_file(weights)
    if actual_hash != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(
            "Unexpected checkpoint SHA-256: {} (expected {})".format(
                actual_hash, EXPECTED_CHECKPOINT_SHA256
            )
        )
    print("Verified checkpoint SHA-256: {}".format(actual_hash), flush=True)

    import onnx
    from laya import Agent
    from onnxruntime.quantization import QuantType, quantize_dynamic

    exporter = load_exporter(exporter_path)
    model = onnx.load(str(source))
    selected = encoder_matmul_names(model)
    del model.graph.value_info[:]

    output.parent.mkdir(parents=True, exist_ok=True)
    print("Quantizing {} encoder MatMul nodes...".format(len(selected)), flush=True)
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

    agent = Agent(str(checkpoint), device="cpu", compile=False)
    exporter.verify_batch_dynamic(
        agent.model,
        str(output),
        atol=exporter.INT8_ATOL,
    )

    print("ENCODER INT8 EXPORT VERIFICATION PASSED")
    print("Model: {}".format(output))
    print("Size bytes: {}".format(output.stat().st_size))
    print("SHA-256: {}".format(sha256_file(output)))


if __name__ == "__main__":
    main()
