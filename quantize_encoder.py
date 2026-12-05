#!/usr/bin/env python3
"""Create the handoff's encoder-only dynamic INT8 ONNX candidate.

Only the 112 constant-weight MatMul nodes exported from the 28 ModernBERT layers
are quantized. Attention score products and Laya's decision heads stay FP32.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic


def encoder_nodes(model_path: Path) -> list[str]:
    model = onnx.load(str(model_path), load_external_data=False)
    initializer_names = {item.name for item in model.graph.initializer}
    nodes = [
        node.name
        for node in model.graph.node
        if node.op_type == "MatMul"
        and node.name.startswith("node_linear")
        and len(node.input) >= 2
        and node.input[1] in initializer_names
    ]
    if len(nodes) != 112:
        raise RuntimeError(
            f"Expected 112 encoder MatMul nodes (28 layers x 4); found {len(nodes)}. "
            "Check exporter version and graph before quantizing."
        )
    return nodes


def clear_intermediate_shape_annotations(model_path: Path) -> None:
    """Drop stale value_info shapes before ORT runs ONNX shape inference.

    Some torch.export ONNX graphs carry intermediate dimensions that conflict
    with the shapes inferred by ONNX Runtime. Inputs/outputs and graph weights
    are left intact; external tensor data is not loaded or rewritten.
    """
    model = onnx.load(str(model_path), load_external_data=False)
    model.graph.ClearField("value_info")
    onnx.save_model(model, str(model_path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="FP32 ONNX file")
    parser.add_argument("--output", type=Path, required=True, help="INT8 ONNX destination")
    parser.add_argument("--chunk-size", type=int, default=16,
                        help="MatMul nodes quantized per pass to limit peak RAM")
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected = encoder_nodes(args.source)
    # ORT's dynamic quantizer re-runs shape inference. Clear stale intermediate
    # shape annotations from this torch.export graph first, without touching the
    # original FP32 ONNX or its external .data file.
    clean_source = args.output.with_name(f".{args.output.name}.shape-clean.onnx")
    source_model = onnx.load(str(args.source), load_external_data=False)
    source_model.graph.ClearField("value_info")
    onnx.save_model(source_model, str(clean_source))
    current = args.source
    stage_paths: list[Path] = []
    try:
        current = clean_source
        chunks = [selected[i:i + args.chunk_size]
                  for i in range(0, len(selected), args.chunk_size)]
        for index, nodes in enumerate(chunks):
            stage = args.output.with_name(f".{args.output.name}.stage-{index:03d}.onnx")
            quantize_dynamic(
                model_input=str(current),
                model_output=str(stage),
                op_types_to_quantize=["MatMul"],
                nodes_to_quantize=nodes,
                weight_type=QuantType.QInt8,
                per_channel=False,
                use_external_data_format=False,
            )
            stage_paths.append(stage)
            if current != clean_source and current.exists():
                current.unlink()
            current = stage
            # Subsequent passes also invoke shape inference on this graph.
            clear_intermediate_shape_annotations(current)
        os.replace(current, args.output)
        stage_paths.clear()
    finally:
        for stage in stage_paths:
            if stage.exists():
                stage.unlink()
        if clean_source.exists():
            clean_source.unlink()
    model = onnx.load(str(args.output), load_external_data=False)
    onnx.checker.check_model(model)
    report = {
        "source": str(args.source),
        "output": str(args.output),
        "method": "ONNX Runtime dynamic QInt8, per-tensor",
        "selected_nodes": len(selected),
        "chunk_size": args.chunk_size,
        "selected_node_names": selected,
        "other_matmul_nodes_left_fp32": sum(
            node.op_type == "MatMul" and node.name not in set(selected)
            for node in onnx.load(str(args.source), load_external_data=False).graph.node
        ),
        "onnx_checker": "passed",
    }
    report_path = args.output.with_suffix(args.output.suffix + ".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "selected_node_names"}, indent=2))


if __name__ == "__main__":
    main()
