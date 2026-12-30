"""One-time model download/check (the only network code in the app).

Used by `scripts/download_models.py` (CLI) and by the GUI first-run dialog.
Nothing here runs at import time or during a pipeline run: the user asks for
the download explicitly, once.  Everything after that is offline.

Model entries come from `mocap/config.yaml`:
  - `pose2d.mediapipe.model`           required for the default backend
  - `tracking.hands.model`             optional hand landmarker
  - `tracking.face.model`              optional face landmarker
  - `pose2d.rtmpose.*` / `tracking.hands.rtmpose_model`
                                       optional RTMPose backends (larger)
  - `pose2d.lifter.*`                  verified only (ONNX files are not
                                       published by their authors; see MODELS.md)
"""
from __future__ import annotations

import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .config import load_config, resolve

GROUPS = ("mediapipe", "rtmpose", "lifter", "hands", "face", "instanthmr")


def _download(url: str, dest: Path, log=print) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "light-mocap-setup/0.1"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    log(f"  -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def _download_onnx_from_zip(url: str, dest: Path, log=print) -> None:
    """Download a zip, extract the .onnx inside it, write to dest, clean up."""
    with tempfile.TemporaryDirectory(prefix="mocap_dl_") as td:
        zpath = Path(td) / "model.zip"
        _download(url, zpath, log=log)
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
            log(f"  -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def model_entries(cfg: dict | None = None, only: str | None = None) -> list[dict]:
    """Model entries in download order.

    Each entry: name, group (mediapipe|rtmpose|lifter|hands|face), path (Path),
    url, zip (bool: the URL is a zip holding the .onnx), optional (bool: only
    needed by an alternative backend), check_only (bool: verify presence
    only; the ONNX is not distributed by its authors)."""
    cfg = cfg if cfg is not None else load_config()
    mp = cfg["pose2d"]["mediapipe"]
    rb = cfg["pose2d"].get("rtmpose", {})
    rw = cfg["pose2d"].get("rtmw", {})
    lf = cfg["pose2d"].get("lifter", {})
    tr = cfg.get("tracking") or {}
    hd = tr.get("hands") or {}
    fc = tr.get("face") or {}
    out: list[dict] = []

    def add(name: str, group: str, rel: str, url: str, *, zip_: bool = False,
            optional: bool = False, check_only: bool = False,
            fallback_url: str = "") -> None:
        if only not in (None, group):
            return
        if not rel:
            return
        out.append({"name": name, "group": group, "path": resolve(cfg, rel),
                    "url": url, "fallback_url": fallback_url, "zip": zip_,
                    "optional": optional, "check_only": check_only})

    add("mediapipe", "mediapipe", mp["model"], mp["model_url"])
    add("hand landmarker", "hands", hd.get("model", ""), hd.get("model_url", ""))
    if hd.get("rtmpose_model") and hd.get("rtmpose_model_url"):
        add("rtmpose hand", "hands", hd["rtmpose_model"], hd["rtmpose_model_url"],
            zip_=True, optional=True)
    add("face landmarker", "face", fc.get("model", ""), fc.get("model_url", ""))
    if rb:
        add("rtmpose-det", "rtmpose", rb.get("det_model", ""), rb.get("det_model_url", ""),
            zip_=True, optional=True)
        add("rtmpose-m", "rtmpose", rb.get("model", ""), rb.get("model_url", ""),
            zip_=True, optional=True)
        add("rtmpose-s", "rtmpose", rb.get("model_fallback", ""), rb.get("model_fallback_url", ""),
            zip_=True, optional=True)
    if rw:
        # model_fallback_url is a mirror of the SAME model (the OpenMMLab
        # RTMW zip 404s; the Hugging Face mirror in the config works).
        # Note pose2d.rtmpose.model_fallback_url means something else: the
        # smaller RTMPose-s model entry above, not a download mirror.
        add("rtmw-l", "rtmpose", rw.get("model", ""), rw.get("model_url", ""),
            zip_=True, optional=True,
            fallback_url=rw.get("model_fallback_url", ""))
    ih = cfg["pose2d"].get("instanthmr", {})
    if ih:
        add("instanthmr-medium-commercial", "instanthmr", ih.get("model", ""),
            ih.get("model_url", ""), optional=True)
        add("mhr-body", "instanthmr", ih.get("body_model", ""),
            ih.get("body_model_url", ""), optional=True)
    if lf:
        add("MotionBERT-Lite", "lifter", lf.get("model", ""), lf.get("model_url", ""),
            optional=True, check_only=True)
        add("VideoPose3D", "lifter", lf.get("videopose3d_model", ""),
            lf.get("videopose3d_model_url", ""), optional=True, check_only=True)
    return out


def missing_models(cfg: dict | None = None, only: str | None = None) -> list[dict]:
    """Entries whose model file is not on disk (downloadable ones only)."""
    return [e for e in model_entries(cfg, only)
            if not e["check_only"] and not Path(e["path"]).is_file()]


def first_run_models(cfg: dict) -> list[dict]:
    """Models the first-run dialog offers: the MediaPipe pose model plus the
    small hand/face landmarkers (so the Hands/Face toggles work once enabled),
    and the RTMPose models too when the config selects that backend.
    Alternative or research-only models (RTMPose hand, lifters) are NOT
    offered here; they are fetched with --only hands / 
tmpose / lifter."""
    rtmpose = (cfg.get("pose2d") or {}).get("backend") in ("rtmpose", "rtmw")
    groups = {"mediapipe", "hands", "face"} | ({"rtmpose"} if rtmpose else set())
    return [e for e in model_entries(cfg)
            if e["group"] in groups
            and (e["group"] == "rtmpose" or not e["optional"])]


def download_models(cfg: dict | None = None, only: str | None = None,
                    force: bool = False, log=print,
                    entries: list[dict] | None = None) -> dict:
    """Download (or verify, for the lifters) every model entry.

    `entries` (from `model_entries`/`first_run_models`) restricts the work to
    exactly those entries (used by the GUI first-run dialog).
    Returns {"ok": bool, "results": [{"name", "group", "path", "status",
    "message"}]} with status in present | downloaded | missing | failed.
    Never raises for a single model failure: every model is reported."""
    cfg = cfg if cfg is not None else load_config()
    results: list[dict] = []
    ok = True
    entries = list(entries) if entries is not None else model_entries(cfg, only)
    # presence checks (lifter ONNX files) first, then downloads
    entries = [e for e in entries if e["check_only"]] + [e for e in entries if not e["check_only"]]
    for e in entries:
        dest = Path(e["path"])
        if e["check_only"]:
            if dest.is_file():
                msg = f"{e['name']} lifter: present at {dest} (ONNX; ONNX Runtime / OpenVINO runtime only)"
                log(msg)
                results.append({**e, "status": "present", "message": msg})
            else:
                msg = (f"{e['name']} lifter: ONNX missing at {dest}; the lifter falls back to "
                       f"the pinhole lift. Source weights: {e['url']}")
                log(msg)
                results.append({**e, "status": "missing", "message": msg})
                ok = False
            continue
        if dest.is_file() and not force:
            msg = f"{e['name']}: already present at {dest}"
            log(msg)
            results.append({**e, "status": "present", "message": msg})
            continue
        urls = [e["url"]] + ([e["fallback_url"]] if e.get("fallback_url") else [])
        last_exc: Exception | None = None
        for i, url in enumerate(urls):
            log(f"{e['name']}: downloading {url}" + (" (mirror)" if i else ""))
            try:
                if e["zip"]:
                    _download_onnx_from_zip(url, dest, log=log)
                else:
                    _download(url, dest, log=log)
                results.append({**e, "status": "downloaded",
                                "message": f"{e['name']}: downloaded"})
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001 - report every model, keep going
                last_exc = exc
                if i + 1 < len(urls):
                    log(f"{e['name']}: {exc}; trying mirror")
        if last_exc is not None:
            msg = f"{e['name']}: FAILED: {last_exc}"
            log(msg)
            results.append({**e, "status": "failed", "message": msg})
            ok = False
    return {"ok": ok, "results": results}
