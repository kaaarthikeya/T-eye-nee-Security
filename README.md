# T-eye-nee Security

**On-device scene understanding on the Arduino UNO Q**

**[Watch the demo](https://youtu.be/uzhIl3M7noE) · [Read the paper](paper/main_V2.pdf) · [Explore the results](REPORT.md) · [Run the benchmark](benchmark/RUNBOOK.md)**

We connected a camera and object tracker to [Laya](https://huggingface.co/convaiinnovations/laya), which answers three yes/no questions in one pass on an Arduino UNO Q.

Pruning and weight-only INT8 reduced median inference time by 45% and model size by 84%. In the staged camera test, both models missed all eight scuffle emergencies. On the offline test, they matched all 424 emergency labels.

![A staged scuffle with tracking boxes, the generated description and both models’ answers](docs/media/demo_7_scuffle_missed.gif)

*One of eight staged scuffles. The tracker describes two people as close together, which gives the model little evidence of a struggle.*

## From camera to decision

1. **Capture** a three-second clip on the [UNO Q](https://docs.arduino.cc/hardware/uno-q/) (four ARM64 cores, 3.6 GB usable RAM).
2. **Track** people and objects in five frames with [YOLO11n](https://docs.ultralytics.com/models/yolo11/) and [ByteTrack](https://github.com/FoundationVision/ByteTrack). The [same code used in training](tracker_training/video_to_states.py) turns those tracks into a single line of text.
3. **Decide** whether there is an emergency, whether the activity is expected and whether an employee should intervene. Laya scores all three questions together on the board.

A person walking across the room produced this description and response.

```text
Window: 3s | People: 1 | track1: moving, away from camera, center | Objects: none | Motion: medium
Emergency? No     Expected activity? Yes     Employee needed? No
```

## What compression changed

Model **A** was fine-tuned on descriptions generated from UCF-Crime videos. For **B**, we pruned 75% of the neurons in each feed-forward layer, retrained the model, and quantized the weights to INT8. Dynamic INT8 performed poorly in a 500-state trial, missing 20 of 25 labeled emergencies.

| Measurement | A · FP32 | B · Pruned, weight-only INT8 |
|:--|--:|--:|
| Model file | 1,608 MiB | **264 MiB** |
| Peak memory during replay | 2,150 MiB | **1,228 MiB** |
| Load and warm-up | 43.0 s | **21.2 s** |
| Median inference per state | 12.79 s | **7.05 s** |
| 90th percentile inference | 24.09 s | **12.07 s** |
| Mean macro-F1 on 8,590 held-out states | 0.9996 | 0.9998 |
| Board answers matching PC answers | 90/90 | 90/90 |
| Correct answers on 48 camera captures | 106/144 | 106/144 |

Both models replayed the same 78 text inputs on four threads: 48 camera captures and 30 held-out examples. Model A also ran through the full camera pipeline, with a median capture-to-decision time of **16.0 seconds**. B’s estimated time is **12.4 seconds**, based on replaying the camera inputs.

## Why the offline score was misleading

Labels came from video categories, and overlapping windows from a video could land in both the training and test sets. A four-field lookup rule reached **0.9455 macro-F1**. These scores measure how well the models reproduced the labels.

Two actors staged six scenes in one room. The models agreed on every capture. On **47 of 48**, they reported normal activity and no need for help. Always giving that response would score **104/144**, two answers fewer than either model.

| Scene | Correct answers | What happened |
|:--|--:|:--|
| [Empty room](docs/media/demo_1_empty.gif), [walking](docs/media/demo_2_walking.gif), [standing](docs/media/demo_3_standing.gif), [running](docs/media/demo_4_running.gif) | 96/96 | All four scenes called for the normal response. |
| [Bag grab](docs/media/demo_5_grab_bag_pickup.gif) | 8/24 | The tracker recorded a bag in only one of eight captures. |
| [Scuffle](docs/media/demo_8_scuffle_flagged.gif) | 2/24 | Both models requested help once and missed the emergency all eight times. |

Processing every saved frame on a PC produced the same text as the board in **14 of 48** cases. Two scuffles were described as empty rooms. This benchmark measures embedded inference. It is not suitable for emergency monitoring.

## Reproduce the tables

From the repository root, run this with Python 3. It reads saved results using the standard library, so no board, camera, model download, or training data is needed.

```sh
runs=benchmark/results
metrics=benchmark/results/pc
python3 benchmark/report.py \
  "$runs/20261206T193845Z_live_A_t4" \
  "$runs/20261206T222854Z_replay_A_t4" \
  "$runs/20261206T225119Z_replay_B_t4" \
  --pc-ref "$metrics/tracker-dec02/check2a_board_sample.jsonl" "$metrics/B_check2_board_sample.jsonl" \
  --test-metrics "$metrics/tracker-dec02/fp32_onnx_test_metrics.json" "$metrics/B_test_metrics.json"
```

The comparison reports **12.79 s** for A and **7.05 s** for B. See the [saved tables](benchmark/results/20261206T193845Z_live_A_t4/perf.md) and [run formats](benchmark/FORMATS.md) for details.

## Datasets and model sources

The [UCF-Crime video archive on Dropbox](https://www.dropbox.com/scl/fo/2aczdnx37hxvcfdo4rq4q/AOjRokSTaiKxXmgUyqdcI6k?rlkey=5bg7mxxbq46t7aujfch46dlvz&e=1&dl=0) is about 103 GB. You can reproduce the tables and retrain from the included labeled states without downloading it. The [UCF project page](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) also lists downloads by part.

| Source | Use in this project | Related files |
|:--|:--|:--|
| [UCF-Crime · UCF Computer Vision](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) | We processed 1,374 videos from the collection to generate 195,623 three-second descriptions. | [Generated states](tracker_training/data/states/) · [Labeled training archive](tracker_training/data/labeled/all_data.zip) |
| [UCA · UCF-Crime Annotation](https://github.com/Xuange923/Surveillance-Video-Understanding) | Caption timestamps identified event intervals. The earlier caption model used the descriptions themselves. | [Interval tables](tracker_training/data/intervals/) · [Caption experiment](experiments/caption_training/) |
| [Laya · base checkpoint](https://huggingface.co/convaiinnovations/laya) | We fine-tuned the pinned revision on tracker descriptions, then pruned and retrained it for model B. | [Revision and hashes](tracker_training/tracker_pin.json) · [Training splits](tracker_training/tracker_handoff/tracker-dec02_handoff/tracker-dec02/data/) |
| [Our staged camera session](benchmark/results/20261206T193845Z_live_A_t4/) | Two actors performed six scenes for the board evaluation. These captures were separate from UCF-Crime. | [Recorded decisions](benchmark/results/20261206T193845Z_live_A_t4/ticks.jsonl) · [PC reference results](benchmark/results/pc/) |

To retrain from the labeled archive, follow the [tracker training guide](tracker_training/README.md). The original videos are only needed to regenerate descriptions. The [MNIST exercise](experiments/mnist/) uses [handwritten digit data](https://www.tensorflow.org/datasets/catalog/mnist) and is separate from the scene benchmark.

## Explore the repository

| Start here | What you'll find |
|:--|:--|
| [Architecture](docs/architecture.md) | How the camera, tracker and decision model fit together |
| [Tracker training](tracker_training/README.md) | Video processing, 195,623 generated states, labeling and [training](tracker_training/train_tracker.py) |
| [Model compression](tracker_training/compression/README.md) | [Pruning experiments](tracker_training/pruning/), ONNX exports and evaluation |
| [Board benchmark](benchmark/RUNBOOK.md) | UNO Q setup, live capture, replay, [recorded runs](benchmark/results/) and [demo production](docs/youtube_demo_guide.md) |
| [Caption training](experiments/caption_training/README.md) and [other experiments](experiments/README.md) | Earlier experiments, including the caption model that preceded tracker training |

For the original slides, training plan and deployment notes, see the [project archive](archive/README.md).

The fine-tuned Laya checkpoint and both ONNX bundles remain private. You can reproduce the published tables from the saved results or train your own model using the included labeled states. The [model handoff](archive/training/model_handoff.md) describes the expected files for deployment.

*ECE 690D · T-eye-nee Security · December 2026*
