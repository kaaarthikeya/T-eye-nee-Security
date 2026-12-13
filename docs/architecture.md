# Architecture

Two designs were explored (diagrams below). Method A, with a tracker, is what runs on the UNO Q.

## Current pipeline (UNO Q, Dec 2026)

```mermaid
flowchart TD
  cam["Camera (C920)<br/>3 s clip, 640×480, ~15 fps"] --> track
  track["YOLO11n ONNX + ByteTrack (Ultralytics)<br/>5 of ~45 frames, ~3.2 s"] --> state
  state["build_state() (frozen, same code as training)<br/>'Window: 3s | People: 1 | track1: moving, center | Objects: none | Motion: medium'"] --> laya
  laya["Laya ONNX, 4 threads, no policy prefix<br/>A FP32 9.4 s live · B pruned INT8 6.1 s (replay)"] --> answers
  answers["P(yes) for is_emergency · is_expected_activity · requires_employee_intervention"]
```

Code: `benchmark/run_benchmark.py` + `benchmark/clipstate.py` on the board; serializer from
`tracker_training/video_to_states.py`. Numbers: [`REPORT.md`](../REPORT.md).

## First deployed pipeline (UNO Q, Nov 2026, replaced)

```mermaid
flowchart TD
  cam["Camera (C920, /dev/video2)<br/>640×480 MJPEG, 1 frame per decision"] --> yolo
  yolo["YOLO11n ONNX, 4 threads, ~0.5 s<br/>6,300 candidates × (4 box + 80 class scores)<br/>keep person score > 0.5, then NMS"] --> rules
  rules["Team rules (our code)<br/>count = number of boxes<br/>lying = box width / height > 1.3<br/>moving = mean pixel diff vs last frame > 2.0<br/>timers: seconds still, minutes empty"] --> describe
  describe["describe() writes one sentence<br/>'1 person is in the room. A person appears to be lying on the floor.<br/>There has been no movement for 53 seconds.'"] --> laya
  policy["Site policy prefix<br/>'no open flames; … the lab must be empty after hours'"] --> laya
  laya["Laya ONNX (default or UCA), 4 threads<br/>7.8 s (UCA) / 16.5 s (default)"] --> answers
  answers["3 noul (yes/no) answers with probabilities<br/>is_emergency · is_expected_activity · requires_employee_intervention"]
```

| Stage | Code | Provided by |
|---|---|---|
| Person boxes | `yolo11n.onnx` + `detect_people()` | YOLO model, our wrapper |
| Lying / motion / timers | `pipeline.py` / `live_bench.py` (historical) | our code, hand-picked thresholds |
| Sentence | `describe()` | our code |
| Questions | `~/laya/UCA_INT8_Test/questions.json` | ours |
| Decisions | Laya ONNX via `laya.onnx_agent.ONNXAgent` | Laya |

Laya is the bottleneck: 8–17 s per decision vs ~0.5 s for YOLO. Peak RAM with both Laya models
loaded is 1.8 GB of 3.6 GB.

## Method A design: text state → Laya (`architecture/1.png`, prototype in `experiments/text_pipeline/`)

![Method A](architecture/1.png)

What the deployed pipeline has **not** built yet from this design: tracking (ByteTrack) and dwell
time per person, other object classes (vehicles, bags), zones, the optional captioner on keyframes,
temporal smoothing of answers, and alert rules / logging UI. The prototype in `experiments/text_pipeline/video_to_decisions.py`
has tracking, zones and smoothing, but uses `ultralytics` + PyTorch on a GPU.

## Method B design: visual tokens into Laya (`architecture/2.png`, prototype in `experiments/visual_prefix/`)

![Method B](architecture/2.png)

Frames go through a frozen SigLIP encoder and a resampler (32 tokens per frame), and are spliced
into Laya's token stream next to the text state. `experiments/visual_prefix/check_injection.py` shows that the injection is
exact and gradients flow. `visual_prefix.py` builds the full prefix. It has not been trained, and it has
not been run on the board (SigLIP adds a second large model on a 3.6 GB device).

## Candidate changes being discussed

- **YOLO11n-pose instead of YOLO11n**: 17 body keypoints per person, so lying comes from torso angle
  instead of box shape (which failed when a person rolled on the floor). ~+17% FLOPs on the
  ~0.5 s YOLO step, about 1% of a decision.
- **Richer sentences**: posture, objects, zones, time of day. This only means editing `describe()`.
