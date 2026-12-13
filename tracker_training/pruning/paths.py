"""Shared inputs and scratch paths for the pruning scripts."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACKER = HERE.parent
HAND = TRACKER / "tracker_handoff/tracker-dec02_handoff/tracker-dec02"
CKPT = TRACKER / "tracker_handoff/tracker-dec02_checkpoint/tracker-dec02/final/checkpoint"
RUNS = HERE / "runs"
RETRAINED = RUNS / "run_l4/checkpoint"
ONNX = RUNS / "onnx_out"
