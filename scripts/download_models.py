"""One-time model setup. Downloads the models listed in mocap/config.yaml into models/.

Usage: python scripts/download_models.py [--force] [--only mediapipe|rtmpose|lifter|hands|face]
Runtime never downloads anything; this is the only script that touches the network.

RTMPose and YOLOX models are published as zip archives by OpenMMLab; the
script downloads the zip, extracts the single .onnx inside it and writes it
to models/ under the name the config expects (the zip is removed).

The M3 lifter ONNX graphs (MotionBERT-Lite, VideoPose3D) are shipped in
models/ (exported once, outside this repo's runtime; there is no PyTorch
dependency anywhere in the app, tests or this script).  `--only lifter` only
verifies both ONNX files exist and tells you where to get them if not.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mocap.config import load_config, resolve  # noqa: E402


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "light-mocap-setup/0.1"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    print(f"  -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def _download_onnx_from_zip(url: str, dest: Path) -> None:
    """Download a zip, extract the .onnx inside it, write to dest, clean up."""
    with tempfile.TemporaryDirectory(prefix="mocap_dl_") as td:
        zpath = Path(td) / "model.zip"
        _download(url, zpath)
        with zipfile.ZipFile(zpath) as zf:
            members = [m for m in zf.namelist()
                       if m.lower().endswith(".onnx") and not m.endswith("/")]
            if not members:
                raise RuntimeError(f"no .onnx inside {url}")
            # pick the most nested .onnx (the model file, not metadata)
            member = max(members, key=lambda m: (m.count("/"), len(m)))
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with zf.open(member) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(dest)
            print(f"  -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def _lifter_models(cfg: dict, lf: dict, force: bool) -> bool:
    """Check the M3 lifter ONNX models are present (nothing is run here).

    The ONNX graphs are kept in models/ and loaded by ONNX Runtime /
    OpenVINO runtime.  No PyTorch, no checkpoint download, no export step."""
    ok = True
    for name, model_key, url_key in [
        ("MotionBERT-Lite", "model", "model_url"),
        ("VideoPose3D", "videopose3d_model", "videopose3d_model_url"),
    ]:
        onnx_path = resolve(cfg, lf.get(model_key, ""))
        if onnx_path.is_file():
            print(f"{name} lifter: present at {onnx_path} "
                  "(ONNX; ONNX Runtime / OpenVINO runtime only)")
        else:
            print(f"{name} lifter: ONNX missing at {onnx_path}; the lifter falls back to "
                  f"the pinhole lift. Source weights: {lf.get(url_key)}", file=sys.stderr)
            ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--only", choices=["mediapipe", "rtmpose", "lifter", "hands", "face"],
                    help="download only one backend's models")
    args = ap.parse_args()

    cfg = load_config()
    todo: list[tuple[str, str, str, bool]] = []
    mp = cfg["pose2d"]["mediapipe"]
    rb = cfg["pose2d"].get("rtmpose", {})
    lf = cfg["pose2d"].get("lifter", {})
    tr = cfg.get("tracking") or {}
    hd = tr.get("hands") or {}
    fc = tr.get("face") or {}
    if args.only in (None, "mediapipe"):
        todo.append(("mediapipe", mp["model"], mp["model_url"], False))
    if args.only in (None, "hands") and hd.get("model"):
        todo.append(("hand landmarker", hd["model"], hd["model_url"], False))
        # optional RTMPose hand model (only needed for backend: rtmpose)
        if hd.get("rtmpose_model") and hd.get("rtmpose_model_url"):
            todo.append(("rtmpose hand", hd["rtmpose_model"], hd["rtmpose_model_url"], True))
    if args.only in (None, "face") and fc.get("model"):
        todo.append(("face landmarker", fc["model"], fc["model_url"], False))
    if args.only in (None, "rtmpose") and rb:
        todo.append(("rtmpose-det", rb["det_model"], rb["det_model_url"], True))
        todo.append(("rtmpose-m", rb["model"], rb["model_url"], True))
        if rb.get("model_fallback"):
            todo.append(("rtmpose-s", rb["model_fallback"], rb["model_fallback_url"], True))

    ok = True
    if args.only in (None, "lifter") and lf:
        ok = _lifter_models(cfg, lf, args.force) and ok
    for name, rel, url, is_zip in todo:
        dest = resolve(cfg, rel)
        if dest.is_file() and not args.force:
            print(f"{name}: already present at {dest}")
            continue
        print(f"{name}: downloading {url}")
        try:
            if is_zip:
                _download_onnx_from_zip(url, dest)
            else:
                _download(url, dest)
        except Exception as exc:  # noqa: BLE001 - report every model, keep going
            print(f"{name}: FAILED: {exc}", file=sys.stderr)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
