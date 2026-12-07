# Tracker model compression

Model B (the one on the board) came out of the teammates' pruning study, not from this folder:

- Code: [`../prune/`](../prune/) (`08_analyse.py` → `09_prune.py` → `retrain.py` → `13_export_onnx.py` →
  `15_weight_only_int8.py`).
- Write-up: [`paper/pq report/report.pdf`](../../paper/pq%20report/report.pdf). 75% of every FFN pruned,
  retrained, weight-only INT8 (per-row scales): `model_int8_wo.onnx`, 264 MB.
- Board results: [`REPORT.md`](../../REPORT.md).

`quantize_encoder.py` here is the earlier **dynamic** INT8 path (encoder MatMuls, `quantize_dynamic`). The
pruning study showed dynamic INT8 breaks this model (macro-F1 0.43, 20/25 emergencies missed), so don't
deploy its output. It is kept because it documents that attempt.

`runs/` (gitignored) holds the local exports: `tracker-dec02/fp32_onnx/` (model A), `submission_final/`
(model B as delivered), `B_bundle/` (B with the bundle files, what `setup_board.sh` copies), and the
PC reference answers and test metrics that `report.py` reads.
