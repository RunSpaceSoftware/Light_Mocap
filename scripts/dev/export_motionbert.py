"""Developer-only: export MotionBERT-Lite (H36M 3D pose, global-lite) to ONNX.

Runs in the dev venv (scripts/dev/.venv) with PyTorch CPU; PyTorch is NEVER a
runtime dependency of the app (only scripts/download_models.py and
onnxruntime run at runtime).

  scripts/dev/.venv/Scripts/python.exe scripts/dev/export_motionbert.py \
      --ckpt scripts/dev/models/mb_lite_h36m.bin --out models/motionbert_lite_h36m.onnx

Input:  [1, 243, 17, 3]  float32  (x, y normalised to [-1,1]-ish + confidence)
Output: [1, 243, 17, 3]  float32  (root-relative 3D, metres-ish, H36M-17)

Window is fixed at 243 frames (the model's maxlen); the runtime pads shorter
windows with edge replication and blends windows with 50% overlap.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MB = ROOT / "scripts" / "dev" / "MotionBERT"
sys.path.insert(0, str(MB))

import torch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "scripts/dev/models/mb_lite_h36m.bin"))
    ap.add_argument("--out", default=str(ROOT / "models/motionbert_lite_h36m.onnx"))
    ap.add_argument("--seq", type=int, default=243,
                    help="window length for the ONNX graph (243 to match MotionBERT infer_wild/simple_test)")
    a = ap.parse_args()

    from lib.model.DSTformer import DSTformer

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model_pos"] if "model_pos" in ck else ck
    model = DSTformer(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8,
                      mlp_ratio=4, num_joints=17, maxlen=243, qkv_bias=True, att_fuse=True)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print("missing:", missing[:5], "unexpected:", unexpected[:5])
    model.eval()

    x = torch.randn(1, a.seq, 17, 3)
    with torch.no_grad():
        y = model(x)
    print("torch out", tuple(y.shape), float(y.abs().mean()))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (x,), str(out), input_names=["motion_2d"], output_names=["motion_3d"],
        opset_version=17, do_constant_folding=True, dynamo=False,
        dynamic_axes={"motion_2d": {0: "batch", 1: "frames"}, "motion_3d": {0: "batch", 1: "frames"}},
    )
    print("wrote", out, out.stat().st_size / 1e6, "MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
