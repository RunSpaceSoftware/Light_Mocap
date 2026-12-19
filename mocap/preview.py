"""Side-by-side skeleton preview (video frame left, animated skeleton right).

No GUI: renders frames with matplotlib Agg (already a soft dependency of
dev tooling; if matplotlib is missing the function raises with a clear
message).  Output is always an MP4/PNG written to disk.

The skeleton is drawn from the fitted BVH motion (FK positions), so what you
see is what the exported file contains - not the raw detector output.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_BONES = [
    ("pelvis", "spine"), ("spine", "thorax"), ("thorax", "neck"), ("neck", "head"),
    ("pelvis", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_toe"),
    ("pelvis", "r_hip"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("r_ankle", "r_toe"),
    ("thorax", "l_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("thorax", "r_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
]


def _to_front(positions: np.ndarray, camera: tuple[int, int, int]) -> np.ndarray:
    """Rotate world positions into a camera frame where screen-x = right,
    screen-y = up, screen-z = towards the viewer (right-handed, like a image
    the person faces).  Used so the 2D plot reads like the video next to it.
    """
    q = np.asarray(positions, dtype=float).copy()
    q = q[..., [camera[0], camera[1], camera[2]]]
    q[..., 2] = -q[..., 2]  # z away from the viewer in world -> towards viewer
    return q


def render_preview(video_frames: list[np.ndarray], positions: np.ndarray, joints: list[str],
                   parent_list: list[int], out_path: str | Path, fps: float = 30.0,
                   max_frames: int = 240, scale_cm: float = 100.0,
                   camera: tuple[int, int, int] = (1, 0, 2)) -> Path:
    """Write a side-by-side MP4: `video_frames[t]` (BGR uint8) next to the
    skeleton from `positions[t]` (metres, world axes).  `camera` selects which
    world axes are drawn as (screen x, screen y, depth).  The default
    (Y right, X down, Z depth) matches how a person facing the camera with
    world axes x=right, y=up shows up on an upright screen? No: the drawing
    coordinate is (right, up) = (+X, +Y) for an upright figure, so the
    default (0, 1, 2) is a camera looking along +Z - the same view as the
    video when the person faces the camera.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.animation import FFMpegWriter
    except Exception as e:  # pragma: no cover - environment dependent
        raise RuntimeError(f"preview needs matplotlib: {e}") from e

    n = min(len(video_frames), len(positions), max_frames)
    names = list(joints)
    idx = {nm: i for i, nm in enumerate(names)}
    # draw in the viewer's frame: screen x = world X (right), screen y = world
    # Y (up), depth = -world Z (so +Z is towards the viewer, like the video).
    # Positions are already y-up world axes (the pipeline converts once).
    ax0, ax1, depth = 0, 1, 2
    p = np.asarray(positions[:n], dtype=float)
    lo = p[:, :, [ax0, ax1]].min(axis=(0, 1))
    hi = p[:, :, [ax0, ax1]].max(axis=(0, 1))
    span = np.maximum(hi - lo, 0.3)
    pad = 0.12 * span
    xlim = [float(lo[0] - pad[0]), float(hi[0] + pad[0])]
    ylim = [float(lo[1] - pad[1]), float(hi[1] + pad[1])]

    fig, (ax_v, ax_s) = plt.subplots(1, 2, figsize=(10, 4.5), dpi=100,
                                     gridspec_kw={"width_ratios": [1, 1.2]})
    ax_v.axis("off")
    ax_s.set_aspect("equal", adjustable="datalim")
    ax_s.set_xlim(*xlim)
    ax_s.set_ylim(*ylim)
    ax_s.axis("off")
    last_artists = []

    def draw(t: int):
        for a in last_artists:
            a.remove()
        last_artists.clear()
        last_artists.append(ax_v.imshow(video_frames[t][:, :, ::-1], aspect="auto"))
        q = positions[t]
        z = q[:, depth]
        segs = [(a1, a2) for (a1, a2) in _BONES if a1 in idx and a2 in idx]
        segs.sort(key=lambda s: (z[idx[s[0]]] + z[idx[s[1]]]) / 2.0, reverse=True)
        for (a1, a2) in segs:
            i1, i2 = idx[a1], idx[a2]
            ln, = ax_s.plot([q[i1, ax0], q[i2, ax0]], [q[i1, ax1], q[i2, ax1]],
                            "-", lw=2.5, color="#1f77b4", solid_capstyle="round")
            last_artists.append(ln)
        last_artists.append(ax_s.scatter(q[:, ax0], q[:, ax1], s=18, c="#d62728", zorder=5))
        ax_s.set_title(f"fitted skeleton (BVH), frame {t}", fontsize=9)

    try:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.02, wspace=0.04)
        # H.264 yuv420p with even dimensions: the matplotlib default is
        # yuv444p, which many common players (QuickTime, Windows, phones)
        # refuse or show without hardware decode.  faststart moves the moov
        # atom to the front so the file starts playing immediately.
        w, h = fig.canvas.get_width_height()
        pad_scale = ""
        if (w % 2) or (h % 2):
            pad_scale = f"scale={w + (w % 2)}:{h + (h % 2)}"
        extra = ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        if pad_scale:
            extra = ["-vf", pad_scale] + extra
        writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=2500, extra_args=extra)
        with writer.saving(fig, str(out_path), dpi=100):
            for t in range(n):
                draw(t)
                writer.grab_frame()
    finally:
        plt.close(fig)
    return Path(out_path)
