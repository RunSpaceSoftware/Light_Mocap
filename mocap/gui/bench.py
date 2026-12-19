"""`mocap gui-bench`: per-frame cost of the GUI preview pipeline.

Measures, with the real GUI classes (offscreen Qt, no window shown), the
cost of one playback frame in single view and in the compare view:

    read        BGR frame from the background stream (proxy reader included)
    overlay     draw the 2D keypoints on the frame (cached per frame)
    ->QImage    BGR -> QImage (Format_RGB888)
    scale       QImage -> QPixmap scaled to the label size (fast while
                playing, smooth while paused)
    3D paint    SkeletonView.render_to_image() for the frame
    total       what one playback tick does end to end

Usage:  mocap gui-bench <clip> [--bvh <file>] [--frames 60] [--size 1366x768]
        [--smooth] [--json out.json]

The BVH is the run output next to the clip (or --bvh); when it is missing the
3D/compare parts are skipped with a note.  The first run builds the preview
proxy (once per clip, ~2-3 s for a 15 s 1080x1920 clip); the build time is
printed separately and is NOT part of the per-frame numbers.
"""
from __future__ import annotations

import os
import statistics
import time
from pathlib import Path

import numpy as np


def _qt():
    from PySide6.QtWidgets import QApplication

    if QApplication.instance() is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        if os.name == "nt":
            fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
            if os.path.isdir(fonts):
                os.environ.setdefault("QT_QPA_FONTDIR", fonts)
        return QApplication([])
    return QApplication.instance()


def _median_ms(fn, n: int) -> tuple[float, float]:
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(ts)), float(max(ts))


def _wait(stream, idx: int, timeout: float = 5.0):
    stream.request(idx)
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        img = stream.take(idx)
        if img is not None:
            return img
        time.sleep(0.0005)
    return None


def run_bench(video: str | Path, bvh: str | Path | None = None, frames: int = 60,
              size: tuple[int, int] = (1366, 768), backends: tuple[str, ...] | None = None,
              smooth: bool = False) -> dict:
    """Measure per-frame costs; returns a dict with the numbers (ms) for
    single view and compare view.  `smooth` selects SmoothTransformation for
    the scale step (the paused state) instead of FastTransformation."""
    from PySide6.QtCore import QSize, Qt
    from PySide6.QtGui import QImage, QPixmap

    import cv2

    from ..config import load_config
    from ..io import video_reader
    from .frames import FrameStream
    from .preview import CompareData, PreviewData
    from .skeleton3d import SkeletonView

    _qt()
    cfg = load_config(None)
    video = str(video)
    max_side = cfg["video"].get("max_side", 960)
    info = video_reader.probe(video, max_side)
    bvh = Path(bvh) if bvh else Path(video).with_suffix(".bvh")

    out: dict = {
        "video": video, "bvh": str(bvh), "frames": int(frames), "size": list(size),
        "source": {"width": info.out_width, "height": info.out_height, "fps": info.fps,
                   "target_fps": cfg["video"].get("constant_fps")},
        "smooth": bool(smooth), "single": {}, "compare": {},
    }
    tmode = (Qt.TransformationMode.SmoothTransformation if smooth
             else Qt.TransformationMode.FastTransformation)

    # the label areas: single view = centre pane split in two (video | 3D);
    # compare view = centre pane split into a 2x2 grid (video top, 3D bottom)
    centre_w = max(size[0] - 286 - 360 - 40, 200)
    centre_h = max(size[1] - 150, 200)
    sw, sh = centre_w // 2, centre_h
    cw, ch = centre_w // 2, centre_h // 2

    if not bvh.is_file():
        out["single"] = {"note": f"no BVH at {bvh} - run the clip first (mocap run / GUI Run)"}
        out["compare"] = {"note": "no BVH - compare view not measured"}
        return out

    # ---- single view ----------------------------------------------------
    prev = PreviewData(video, str(bvh), cfg, None, None)
    kp_path = bvh.with_suffix(".kp2d.npz")
    if kp_path.is_file():
        try:
            z = np.load(kp_path)
            prev.set_keypoints(z["kp"], z["conf"])
        except Exception:  # noqa: BLE001
            pass
    stream = FrameStream(video, max_side, cfg["video"].get("constant_fps"), owner_tag="bench")
    t0 = time.perf_counter()
    stream.wait_open(30.0)
    out["proxy_open_s"] = round(time.perf_counter() - t0, 2)
    if stream.n_frames <= 0:
        out["single"] = {"note": f"stream failed: {stream.error}"}
        stream.stop()
        prev.close()
        return out
    n = max(2, min(int(stream.n_frames), int(frames) + 1))
    idx = [int(round(i * (stream.n_frames - 1) / (n - 1))) for i in range(n)]
    # warm up the cache (drives the read-ahead a little)
    for i in idx[:4]:
        _wait(stream, i)
    pos = {"i": 0}

    def nxt() -> int:
        i = idx[pos["i"] % n]
        pos["i"] += 1
        return i

    # UI-thread take (buffered frame, ~0 ms when the read-ahead is ahead)
    t_read, _ = _median_ms(lambda: stream.take(nxt()), n)
    # worker-side read cost of the proxy reader (what the read-ahead pays)
    from ..io.preview_source import PreviewSource

    psrc = PreviewSource(video, max_side, cfg["video"].get("constant_fps"))
    try:
        psrc.frame(0)
        seq_ms = []
        for i in range(1, 61):
            t1 = time.perf_counter()
            psrc.frame(i)
            seq_ms.append((time.perf_counter() - t1) * 1000)
        t_seq = float(statistics.median(seq_ms))
        seek_ms = []
        for i in (200, 50, 300, 10, 150, 400, 100, 250):
            t1 = time.perf_counter()
            psrc.frame(i)
            seek_ms.append((time.perf_counter() - t1) * 1000)
        out["proxy_read_ms"] = round(t_seq, 2)
        out["proxy_seek_ms"] = round(float(statistics.median(seek_ms)), 2)
    finally:
        psrc.close()
    frame_bgr = _wait(stream, idx[0])
    w, h = (frame_bgr.shape[1], frame_bgr.shape[0]) if frame_bgr is not None else (540, 960)

    # overlay: the first draw of a frame (the GUI caches it after that)
    kp_list = prev.keypoints2d
    conf = prev.confidence
    if kp_list is not None and len(kp_list):
        def _ov():
            from .preview import draw_keypoints

            i = nxt() % len(kp_list)
            cf = conf[i] if conf is not None and i < len(conf) else None
            draw_keypoints(frame_bgr, kp_list[i], cf)

        t_overlay, _ = _median_ms(_ov, min(n, 30))
    else:
        t_overlay = 0.0

    def to_qimage():
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                      QImage.Format.Format_RGB888).copy()

    t_qimg, _ = _median_ms(to_qimage, n)
    qimg = to_qimage()
    t_scale, _ = _median_ms(
        lambda: QPixmap.fromImage(qimg).scaled(QSize(sw, sh), Qt.AspectRatioMode.KeepAspectRatio, tmode), n)
    skel = SkeletonView()
    skel.resize(sw, sh)
    skel.set_skeleton(prev.names, prev.frames, prev.root)
    skel.set_frame(0)
    t_paint, _ = _median_ms(lambda: skel.render_to_image(sw, sh), min(n, 30))
    t_total = t_read + t_overlay + t_qimg + t_scale + t_paint
    out["single"] = {
        "read_ms": round(t_read, 2), "overlay_ms": round(t_overlay, 2),
        "qimage_ms": round(t_qimg, 2), "scale_ms": round(t_scale, 2),
        "paint3d_ms": round(t_paint, 2), "total_ms": round(t_total, 2),
        "frame": [int(w), int(h)], "label": [sw, sh],
    }

    # ---- compare view ---------------------------------------------------
    names = backends or ("mediapipe", "rtmpose_lifter")
    players = []
    for nm in names:
        p = bvh.with_name(f"compare_{nm}.bvh")
        b = p if p.is_file() else bvh
        kp = b.with_suffix(".kp2d.npz")
        players.append(CompareData(nm, video, str(b), cfg,
                                   kp_path=str(kp) if kp.is_file() else None, metrics={}))
    maxf = max(p.n_frames for p in players)
    n2 = max(2, min(maxf, int(frames) + 1))
    idx2 = [int(round(i * (maxf - 1) / (n2 - 1))) for i in range(n2)]
    for i in idx2[:4]:
        _wait(stream, i)
    pos2 = {"i": 0}

    def nxt2() -> int:
        i = idx2[pos2["i"] % n2]
        pos2["i"] += 1
        return i

    t_read2, _ = _median_ms(lambda: stream.take(nxt2()), n2)
    base = _wait(stream, 0)

    def _ov2():
        from .preview import draw_keypoints

        t = nxt2()
        for p in players:
            kp = p.preview.keypoints2d
            if kp is not None and t < len(kp):
                cf = p.preview.confidence
                draw_keypoints(base, kp[t], cf[t] if cf is not None and t < len(cf) else None)

    t_overlay2, _ = _median_ms(_ov2, min(n2, 30)) if any(p.preview.keypoints2d is not None for p in players) else (0.0, 0.0)
    t_qimg2, _ = _median_ms(
        lambda: (cv2.cvtColor(base, cv2.COLOR_BGR2RGB),
                 QImage(base.data, base.shape[1], base.shape[0], base.strides[0],
                        QImage.Format.Format_RGB888).copy()), n2)
    qimg2 = QImage(base.shape[1], base.shape[0], QImage.Format.Format_RGB888)
    t_scale2, _ = _median_ms(
        lambda: [QPixmap.fromImage(qimg2).scaled(QSize(cw, ch), Qt.AspectRatioMode.KeepAspectRatio, tmode)
                 for _ in players], n2)
    views = []
    for p in players[:2]:
        sv = SkeletonView()
        sv._compact = True
        sv.resize(cw, ch)
        nm, fr, rt = p.skeleton()
        sv.set_skeleton(nm, fr, rt)
        sv.set_frame(0)
        views.append(sv)
    t_paint2, _ = _median_ms(lambda: [sv.render_to_image(cw, ch) for sv in views], min(n2, 30))
    out["compare"] = {
        "read_ms": round(t_read2, 2), "overlay_ms": round(t_overlay2, 2),
        "qimage_ms": round(t_qimg2, 2), "scale_ms": round(t_scale2, 2),
        "paint3d_ms": round(t_paint2, 2),
        "total_ms": round(t_read2 + t_overlay2 + t_qimg2 + t_scale2 + t_paint2, 2),
        "label": [cw, ch],
    }
    for p in players:
        p.close()
    stream.stop()
    prev.close()
    return out


def print_bench(r: dict) -> None:
    print(f"gui-bench  {r['video']}  size {r['size'][0]}x{r['size'][1]}  frames {r['frames']}  "
          f"smooth={r['smooth']}")
    src = r["source"]
    print(f"  source {src['width']}x{src['height']} @ {src['fps']:.2f} fps, "
          f"preview timeline {src['target_fps']} fps"
          + (f", proxy build/open {r['proxy_open_s']:.2f} s" if "proxy_open_s" in r else ""))
    if "proxy_read_ms" in r:
        print(f"  worker   proxy sequential read {r['proxy_read_ms']:.2f} ms/frame, "
              f"random seek {r['proxy_seek_ms']:.2f} ms")
    for view in ("single", "compare"):
        d = r[view]
        if "note" in d:
            print(f"  {view:8s} {d['note']}")
            continue
        print(f"  {view:8s} " + "  ".join(f"{k.replace('_ms', '')} {v:6.2f} ms"
                                           for k, v in d.items() if k.endswith("_ms")))
