# T-eye-nee Security

**On-device scene understanding on the Arduino UNO Q**

**[Watch the demo](https://youtu.be/uzhIl3M7noE) · [Read the paper](paper/main_V2.pdf) · [Explore the results](REPORT.md) · [Run the benchmark](benchmark/RUNBOOK.md)**

Can a CPU-only board look at a room and decide when someone needs help? We paired a camera and an object tracker with [Laya](https://huggingface.co/convaiinnovations/laya), a model that answers three yes/no questions in one pass.

**Compression cut median inference time by 45% and model size by 84%.** The harder problem was recognizing what people were doing. Both models missed every staged emergency, even though they caught all 424 examples labeled as emergencies in the offline test.

![A staged scuffle with tracking boxes, the generated description and both models’ answers](docs/media/demo_7_scuffle_missed.gif)

*One of eight staged scuffles. The tracker can tell that two people are close together. That description alone gives the model little evidence of a struggle.*

## From camera to decision

1. **Capture** a three-second clip on the [UNO Q](https://docs.arduino.cc/hardware/uno-q/) (four ARM64 cores, 3.6 GB usable RAM).
2. **Track** people and objects in five frames with [YOLO11n](https://docs.ultralytics.com/models/yolo11/) and [ByteTrack](https://github.com/FoundationVision/ByteTrack). The [same code used in training](tracker_training/video_to_states.py) turns those tracks into a single line of text.
3. **Decide** whether there is an emergency, whether the activity is expected and whether an employee should intervene. Laya scores all three questions together on the board.

For example, someone walking across the room produced this input and response.

```text
Window: 3s | People: 1 | track1: moving, away from camera, center | Objects: none | Motion: medium
Emergency? No     Expected activity? Yes     Employee needed? No
```

## What compression changed

We fine-tuned **A** on text descriptions from UCF-Crime videos. To make **B**, we removed 75% of the neurons in each feed-forward layer, retrained the model and quantized its weights to INT8. The choice of quantization mattered. Dynamic INT8 missed 20 of 25 labeled emergencies in a 500-state trial.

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

**How we timed it.** Both models replayed the same 78 text inputs on four threads, including 48 camera captures and 30 held-out examples. Only A ran the full camera pipeline. Its median time from capture start to decision was **16.0 seconds**. The corresponding estimate for B is **12.4 seconds**, based on its replay time for the camera inputs.

## Why the offline score was misleading

The training pipeline assigned labels from video categories. Overlapping windows from the same video could appear in both training and test sets. Even a four-field lookup rule scored **0.9455 macro-F1**. The offline scores tell us how closely the models reproduced those labels.

In one room, two actors staged six scenes. Both models gave the same answers on every capture. On **47 of 48** they reported normal activity and no need for help. Always giving that response would have scored **104/144**, just two answers behind either model.

| Scene | Correct answers | What happened |
|:--|--:|:--|
| [Empty room](docs/media/demo_1_empty.gif), [walking](docs/media/demo_2_walking.gif), [standing](docs/media/demo_3_standing.gif), [running](docs/media/demo_4_running.gif) | 96/96 | All four scenes called for the normal response. |
| [Bag grab](docs/media/demo_5_grab_bag_pickup.gif) | 8/24 | The tracker recorded a bag in only one of eight captures. |
| [Scuffle](docs/media/demo_8_scuffle_flagged.gif) | 2/24 | Both models requested help once and missed the emergency all eight times. |

Processing every saved frame on a PC produced the same text as the board in only **14 of 48** cases. Two scuffles produced the description of an empty room. These results make this a research benchmark for embedded inference, unsuitable for emergency monitoring.

## Reproduce the tables

From the repository root, run this with Python 3. It reads the saved results using the standard library. You can check the numbers without a board, camera, model download or training data.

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

The first comparison should show **12.79 s vs 7.05 s**. See the [saved tables](benchmark/results/20261206T193845Z_live_A_t4/perf.md) and [run formats](benchmark/FORMATS.md) for details.

## Datasets and model sources

We used the [UCF-Crime video archive on Dropbox](https://www.dropbox.com/scl/fo/2aczdnx37hxvcfdo4rq4q/AOjRokSTaiKxXmgUyqdcI6k?rlkey=5bg7mxxbq46t7aujfch46dlvz&e=1&dl=0) (about 103 GB for the full ZIP). **You can skip this download** to reproduce the benchmark tables or retrain from the included labeled states. The [dataset project page](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) also lists downloads by part.

| Source | How we used it | Files in this repository |
|:--|:--|:--|
| [UCF-Crime · UCF Computer Vision](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) | We processed 1,374 videos from the collection to generate 195,623 three-second descriptions. | [Generated states](tracker_training/data/states/) · [Labeled training archive](tracker_training/data/labeled/all_data.zip) |
| [UCA · UCF-Crime Annotation](https://github.com/Xuange923/Surveillance-Video-Understanding) | Caption timestamps identified event intervals. The earlier caption model used the descriptions themselves. | [Interval tables](tracker_training/data/intervals/) · [Caption experiment](experiments/caption_training/) |
| [Laya · base checkpoint](https://huggingface.co/convaiinnovations/laya) | We fine-tuned the pinned revision on tracker descriptions, then pruned and retrained it for model B. | [Revision and hashes](tracker_training/tracker_pin.json) · [Training splits](tracker_training/tracker_handoff/tracker-dec02_handoff/tracker-dec02/data/) |
| [Our staged camera session](benchmark/results/20261206T193845Z_live_A_t4/) | Two actors performed six scenes for the board evaluation. These captures were separate from UCF-Crime. | [Recorded decisions](benchmark/results/20261206T193845Z_live_A_t4/ticks.jsonl) · [PC reference results](benchmark/results/pc/) |

To retrain from the labeled archive, follow the [tracker training guide](tracker_training/README.md). The original videos are only needed to regenerate descriptions. The separate [MNIST exercise](experiments/mnist/) uses [handwritten digits](https://www.tensorflow.org/datasets/catalog/mnist) and plays no role in the scene benchmark.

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
