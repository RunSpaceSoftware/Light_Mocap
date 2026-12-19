"""Developer-only: export VideoPose3D (H36M, CPN 2D detections, 243-frame
receptive field, 3-3-3-3-3 blocks, 1024 channels) to ONNX.

Runs in the dev venv (scripts/dev/.venv) with PyTorch CPU; PyTorch is NEVER a
runtime dependency of the app.

  scripts/dev/.venv/Scripts/python.exe scripts/dev/export_videopose3d.py \
      --ckpt scripts/dev/models/vp3d_h36m_cpn.bin --out models/videopose3d_h36m.onnx

Input:  [1, 17, 2, T]  float32  (17 joints, 2 coords (x,y normalised), T frames
         padded by +1 frame of context on both sides: for a 243-frame output
         window the T axis is 245 = 243 + 2*pad with pad=1... see the runtime:
         the model with valid convolutions needs the input window to be
         output_window + 2*pad where pad = receptive_field//2 = 121).
Output: [1, 17, 3, T_out] float32  root-relative 3D (H36M-17).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VP = ROOT / "scripts" / "dev" / "VideoPose3D"
sys.path.insert(0, str(VP))

import torch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "scripts/dev/models/vp3d_h36m_cpn.bin"))
    ap.add_argument("--out", default=str(ROOT / "models/videopose3d_h36m.onnx"))
    ap.add_argument("--filters", default="3,3,3,3,3")
    ap.add_argument("--channels", type=int, default=1024)
    ap.add_argument("--frames", type=int, default=243)
    a = ap.parse_args()

    from common.model import TemporalModel

    widths = [int(x) for x in a.filters.split(",")]
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model_pos"]
    model = TemporalModel(17, 2, 17, widths, causal=False, dropout=0.0, channels=a.channels)
    model.load_state_dict(sd)
    model.eval()
    pad = model.pad[0]
    tin = a.frames + 2 * pad
    # layout: [batch, T, joints, 2]
    x = torch.randn(1, tin, 17, 2)
    with torch.no_grad():
        y = model(x)
    print("pad", pad, "in", tuple(x.shape), "torch out", tuple(y.shape), float(y.abs().mean()))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (x,), str(out), input_names=["pose_2d"], output_names=["pose_3d"],
        opset_version=17, do_constant_folding=True, dynamo=False,
        dynamic_axes={"pose_2d": {0: "batch", 1: "frames_in"}, "pose_3d": {0: "batch", 1: "frames_out"}},
    )
    print("wrote", out, out.stat().st_size / 6e5, "MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
