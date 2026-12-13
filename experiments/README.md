# Earlier experiments

The [board benchmark](../benchmark/RUNBOOK.md) uses the [tracker training pipeline](../tracker_training/README.md).
These earlier experiments are separate from the final A and B models.

| Experiment | Goal and status | Inputs and dependencies |
|---|---|---|
| [Caption training](caption_training/README.md) | Fine-tuned Laya on weakly labeled UCA captions for the November board tests. The labels lack human verification. | Local raw captions, curated annotations and synthetic examples. Training needs PyTorch and Laya. INT8 export also needs ONNX, ONNX Runtime, the checkpoint, FP32 export and export tools. |
| [Text pipeline](text_pipeline/) | Early examples of single and batch predictions, then a prototype that converts tracked objects to text and smooths Laya's answers. | Inline prompts and Laya's `convaiinnovations/laya-typed-decisions`. The video script reads the adjacent `clip.mp4` and `yolo11n.pt` with OpenCV and Ultralytics. It and `predict_one.py` request CUDA. |
| [Visual prefix](visual_prefix/) | Tests whether Laya accepts visual embeddings and passes gradients back to the projector. Uses synthetic frames and has no trained visual adapter. | Inline examples, PyTorch and the same Laya model as the text pipeline. The frame test also needs Transformers, Pillow and `google/siglip-base-patch16-224`. |
| [MNIST](mnist/train_cnn.py) | Independent exercise that trains a digit classifier for five epochs. | Four IDX image and label files in `mnist/archive/`, NumPy, Matplotlib, TensorFlow and Keras. |
