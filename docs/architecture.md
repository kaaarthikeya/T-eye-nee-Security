# Architecture

Two designs were explored (diagrams below), and a simplified version of method A is what runs on
the UNO Q today.

## Deployed pipeline (UNO Q, Nov 2026)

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
| Lying / motion / timers | `pipeline.py` / `live_bench.py` | our code, hand-picked thresholds |
| Sentence | `describe()` | our code |
| Questions | `~/laya/UCA_INT8_Test/questions.json` | ours |
| Decisions | Laya ONNX via `laya.onnx_agent.ONNXAgent` | Laya |

Laya is the bottleneck: 8–17 s per decision vs ~0.5 s for YOLO. Peak RAM with both Laya models
loaded is 1.8 GB of 3.6 GB.

## Method A design: text state → Laya (`architecture/1.png`, prototype in `prototypes/method_a/`)

![Method A](architecture/1.png)

What the deployed pipeline has **not** built yet from this design: tracking (ByteTrack) and dwell
time per person, other object classes (vehicles, bags), zones, the optional captioner on keyframes,
temporal smoothing of answers, and alert rules / logging UI. The prototype in `prototypes/method_a/test3.py`
has tracking, zones and smoothing, but uses `ultralytics` + PyTorch on a GPU.

## Method B design: visual tokens into Laya (`architecture/2.png`, prototype in `prototypes/method_b/`)

![Method B](architecture/2.png)

Frames go through a frozen SigLIP encoder and a resampler (32 tokens per frame), and are spliced
into Laya's token stream next to the text state. `prototypes/method_b/test4.py` shows that the injection is
exact and gradients flow. `test5.py` builds the full prefix. It has not been trained, and it has
not been run on the board (SigLIP adds a second large model on a 3.6 GB device).

## Candidate changes being discussed

- **YOLO11n-pose instead of YOLO11n**: 17 body keypoints per person, so lying comes from torso angle
  instead of box shape (which failed when a person rolled on the floor). ~+17% FLOPs on the
  ~0.5 s YOLO step, about 1% of a decision.
- **Richer sentences**: posture, objects, zones, time of day. This only means editing `describe()`.
