# Tracker model compression

The [published PC scores and reference answers](../../benchmark/results/pc/) feed
[`report.py`](../../benchmark/report.py). Local exports and new scores go under
`compression/runs/`. See the [board results](../../REPORT.md) and
[paper, Section VI, Ablation Study](../../paper/main_V2.pdf#page=4).

Run the examples from `tracker_training/` with the [training environment](../../archive/training/training_plan.md),
ONNX and ONNX Runtime. Relative arguments resolve from the directory where you invoke Python.
Both paths need the separate 1.69 GB FP32 checkpoint at
`tracker_handoff/tracker-dec02_checkpoint/tracker-dec02/final/checkpoint/`.
The [frozen handoff](../tracker_handoff/tracker-dec02_handoff/tracker-dec02/) supplies the splits,
questions, config and reference predictions.

## Model A · FP32 ONNX

Export a fresh bundle, then compare its answers against the frozen test labels and
PyTorch predictions. The scoring script writes a JSON summary and a sibling JSONL file
with one row per decision. Override `--dataset` and `--fp32-predictions` for other inputs.

```sh
checkpoint=tracker_handoff/tracker-dec02_checkpoint/tracker-dec02/final/checkpoint
bundle=compression/runs/new_fp32
python compression/export_onnx.py "$checkpoint" "$bundle"
python compression/score_onnx.py --bundle "$bundle" --onnx "$bundle/laya.onnx" \
    --out "$bundle/test_metrics.json"
```

## Model B · pruning and weight-only INT8

The [pruning scripts](../pruning/) keep 25% of each feed-forward layer, retrain on
the combined training and validation sets, then quantize the weights using per-row scales.
Use a fresh `pruning/runs/` directory. Steps 09 and 12 refuse existing output directories.
Choose a new `--out` path for a second variant. The retraining script defaults to
`cuda:0` and accepts `--device`.

```sh
splits=tracker_handoff/tracker-dec02_handoff/tracker-dec02/data
python pruning/08_analyse.py 100
python pruning/09_prune.py --analysis pruning/runs/analysis.pt --ffn-keep 0.25 \
    --out pruning/runs/pruned
python pruning/retrain.py --model-dir pruning/runs/pruned --train "$splits/train.jsonl" \
    --val "$splits/val.jsonl" --out pruning/runs/run_l4
python pruning/13_export_onnx.py
python pruning/15_weight_only_int8.py
python pruning/14_eval_onnx.py 0
```

Step 13 reads `pruning/runs/run_l4/checkpoint/` and writes `model_fp32.onnx` plus a
dynamic INT8 variant under `pruning/runs/onnx_out/`. **Run 15 before 14** to create
`model_int8_wo.onnx`, the 264 MB weight-only graph used on the board. Step 14 compares it
with FP32 on all test states when given `0`, or 500 states by default.

Steps 04 and 06 write separate Laya excerpts under `pruning/runs/`. Step 07 writes
baseline scores there. Optional step 12 simulates quantization and writes to
`pruning/runs/q_int8/` unless you supply `--out`. The files beside the scripts record
the original study.

## Earlier dynamic INT8 experiment

`quantize_dynamic.py` quantizes encoder matrix multiplies and requires the external
`laya-export-tools/scripts/export_onnx.py` verifier. Dynamic INT8 missed 20 of 25
emergencies and scored 0.43 macro-F1 in the pruning study. Use the weight-only export
for deployment. The local board bundles are `compression/runs/tracker-dec02/fp32_onnx/`
for A and `compression/runs/B_bundle/` for B, assembled from `submission_final/`.
See the [benchmark runbook](../../benchmark/RUNBOOK.md) for deployment.
