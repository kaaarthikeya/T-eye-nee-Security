# Tracker model compression

This folder is for compression experiments on the tracker-state Laya checkpoint. It does not
contain a copy of the original weights. Keep the FP32 checkpoint unchanged and save every
compressed model under `runs/`.

## What is here

- `quantize_encoder.py` creates the dynamic INT8 encoder baseline from an FP32 ONNX export,
  then verifies that export against the original PyTorch checkpoint.
- Structured pruning is a later experiment, not a one-click operation. It must change the model
  structure and be fine-tuned on the frozen training and validation splits. Do not tune on test
  data. Compare every variant with the FP32 reference before considering deployment.

## Inputs currently in this workspace

- Checkpoint: `state_genetation/tracker_handoff/tracker-dec02_checkpoint/tracker-dec02/final/checkpoint/`
- Frozen evaluation data and reference predictions:
  `state_genetation/tracker_handoff/tracker-dec02_handoff/tracker-dec02/`
- Expected checkpoint weights SHA-256:
  `44f48325fa1564450735123a3e7d1f8ac848c57458f12f98d3896053cc8aa58d`

The FP32 ONNX exporter is a separate tool and is not currently present in this repository. The
handoff guide explains how to get `laya-export-tools`; use its own instructions to export
`model.safetensors` to a new FP32 ONNX file. Do not overwrite the checkpoint or any existing
model export.

## INT8 baseline

Run commands from the repository root in the Python environment that has Laya installed. Install
`onnx` and `onnxruntime` into that environment if they are missing. The exporter script must also
be available at `pin_training/laya-export-tools/scripts/export_onnx.py`.

First export the checkpoint to:

```text
state_genetation/compression/runs/tracker-dec02/laya.fp32.onnx
```

Then run this in PowerShell:

```powershell
python state_genetation/compression/quantize_encoder.py `
  --source state_genetation/compression/runs/tracker-dec02/laya.fp32.onnx `
  --output state_genetation/compression/runs/tracker-dec02/laya.encoder-int8.onnx `
  --checkpoint state_genetation/tracker_handoff/tracker-dec02_checkpoint/tracker-dec02/final/checkpoint `
  --exporter pin_training/laya-export-tools/scripts/export_onnx.py
```

The script checks the checkpoint hash, requires exactly 112 encoder MatMul nodes, quantizes only
those nodes to signed INT8, and calls the export tool's `verify_batch_dynamic` against the
checkpoint. It prints the output size and SHA-256 only after verification succeeds.

Next, score FP32 and INT8 on the same frozen test IDs and on the 30-state board sample. Follow
[`docs/tracker_model_handoff.md`](../../docs/tracker_model_handoff.md), especially sections B1-B4.
The test split is for evaluation only; do not use it to fit or calibrate variants.

Generated files under `runs/` are local experiment outputs and are git-ignored.
