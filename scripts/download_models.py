"""One-time model setup. Downloads the models listed in mocap/config.yaml into models/.

Usage: python scripts/download_models.py [--force] [--only mediapipe|rtmpose|lifter|hands|face]
Runtime never downloads anything; this is the only script that touches the network.

The work is done by `mocap/model_download.py` (shared with the GUI first-run
dialog, so both offer the same models and files).  RTMPose and YOLOX models
are published as zip archives by OpenMMLab; the script downloads the zip,
extracts the single .onnx inside it and writes it to models/ under the name
the config expects (the zip is removed).

The M3 lifter ONNX graphs (MotionBERT-Lite, VideoPose3D) are shipped in
models/ (exported once, outside this repo's runtime; there is no PyTorch
dependency anywhere in the app, tests or this script).  `--only lifter` only
verifies both ONNX files exist and tells you where to get them if not.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mocap.config import load_config  # noqa: E402
from mocap.model_download import GROUPS, download_models  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--only", choices=list(GROUPS), help="download only one backend's models")
    args = ap.parse_args()
    res = download_models(load_config(), only=args.only, force=args.force)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
