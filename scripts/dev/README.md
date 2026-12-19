# scripts/dev — ONNX conversion notes (not part of the runtime)

This folder only documents how the M3 temporal lifter ONNX graphs in
`models/` were produced. Nothing here is imported by the app, the tests, the
build or `scripts/download_models.py`. There is **no PyTorch dependency**
anywhere in the project and no PyTorch virtual environment is kept in this
repository.

## Files

- `export_motionbert.py` — reference conversion of the MotionBERT-Lite H36M
  checkpoint to `models/motionbert_lite_h36m.onnx`: input `motion_2d`
  `[B, 243, 17, 3]` (x, y, conf), output `[B, 243, 17, 3]`, opset 17,
  batch/frames dynamic.
- `export_videopose3d.py` — reference conversion of the VideoPose3D CPN
  checkpoint to `models/videopose3d_h36m.onnx`: input `pose_2d`
  `[B, 485, 17, 2]` (243 output frames + 2 x 121 valid-conv padding), output
  `[B, 243, 17, 3]`.

These two scripts are kept only as a record of the input/output tensors; they
are never executed by the app. The exported `.onnx` files already exist in
`models/` and are what ONNX Runtime / OpenVINO runtime load.

## Weights

Both checkpoints are trained on Human3.6M: **research-only**. See `MODELS.md`.
