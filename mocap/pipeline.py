"""M1 end-to-end pipeline: streaming video -> pose backend -> root-relative 3D -> BVH.

Memory stays bounded: frames flow through a small bounded queue and only
per-frame keypoint arrays (a few KB each) accumulate.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import resolve
from .errors import NoPersonError, QualityWarning
from .export.bvh import write_bvh
from .io import video_reader
from .pose2d.base import PoseBackend
from .pose2d.mediapipe_backend import MediaPipeBackend
from .runtime.memory_guard import MemoryGuard
from .runtime.providers import resolve_threads
from .skeleton.definition import from_config
from .skeleton.fit import fit_rotations


def make_backend(cfg: dict, backend_name: str | None = None) -> PoseBackend:
    p = cfg["pose2d"]
    backend = backend_name or p.get("backend", "mediapipe")
    if backend == "mediapipe":
        m = p["mediapipe"]
        return MediaPipeBackend(
            resolve(cfg, m["model"]),
            skeleton=cfg["skeleton"],
            min_detection_confidence=m.get("min_detection_confidence", 0.5),
            min_presence_confidence=m.get("min_presence_confidence", 0.5),
            min_tracking_confidence=m.get("min_tracking_confidence", 0.5),
            use_world_landmarks=m.get("use_world_landmarks", True),
            min_visibility=m.get("min_visibility", 0.5),
            num_threads=resolve_threads(cfg["bench"].get("threads", 4)),
        )
    if backend in ("rtmpose", "rtmpose_lifter"):
        from .pose2d.rtmpose_backend import RTMPoseBackend

        m = p["rtmpose"]
        return RTMPoseBackend(
            resolve(cfg, m["model"]),
            resolve(cfg, m["det_model"]),
            joints=list(cfg["skeleton"]["joints"]),
            skeleton=cfg["skeleton"],
            model_input_size=tuple(m.get("model_input_size", (192, 256))),
            det_input_size=tuple(m.get("det_input_size", (416, 416))),
            det_every=m.get("det_every", 10),
            threads=resolve_threads(cfg["bench"].get("threads", 4)),
            keypoint_thr=m.get("keypoint_thr", 0.3),
            fallback_pose_model=resolve(cfg, m["model_fallback"]) if m.get("model_fallback") else None,
            fallback_pose_input_size=tuple(m.get("fallback_input_size", (192, 256))),
            fps_target=float(m.get("fallback_fps_below", 20)),
        )
    raise ValueError(f"unknown pose2d.backend '{backend}' (supported: mediapipe, rtmpose)")


@dataclass
class StageTimes:
    total: float = 0.0          # streaming loop only
    decode_wait: float = 0.0    # consumer blocked waiting for decoded frames
    pose: float = 0.0           # inside backend.detect()
    model_load: float = 0.0     # backend construction
    hands: float = 0.0          # hand crop detection (tracking.hands)
    face: float = 0.0           # face crop detection (tracking.face)

    @property
    def other(self) -> float:
        return max(0.0, self.total - self.decode_wait - self.pose - self.hands - self.face)


@dataclass
class RunResult:
    n_frames: int
    detected_frames: int
    fps: float
    width: int
    height: int
    duration: float
    stage_times: StageTimes
    peak_mb: float
    keypoints2d: np.ndarray    # (T, J, 2) pixels
    confidence: np.ndarray     # (T, J)
    positions3d: np.ndarray    # (T, J, 3) metres, root-centred, MediaPipe camera space
    warnings: list = field(default_factory=list)  # list of QualityWarning
    fit: object | None = None      # skeleton.fit.FitResult of the last export
    detected: np.ndarray | None = None   # (T,) bool, person present per frame
    root_motion: dict = field(default_factory=dict)  # approx root-motion report
    backend: str = ""              # backend that produced the data ("mediapipe", "rtmpose", ...)
    cleanup_stats: object | None = None   # mocap.cleanup.CleanupStats
    raw_keypoints2d: np.ndarray | None = None   # detector 2D before cleanup (for compare)
    raw_confidence: np.ndarray | None = None
    raw_positions3d: np.ndarray | None = None   # 3D before bone-length cleanup (for compare)
    lifter_report: dict = field(default_factory=dict)  # M3: lifter kind/provider/windows/time
    raw_halpe2d: np.ndarray | None = None       # native Halpe-26 2D before cleanup (lifter input)
    raw_halpe_confidence: np.ndarray | None = None
    video: str = ""                              # source clip path
    camera_motion: dict = field(default_factory=dict)  # background flow diagnostic
    m4: dict = field(default_factory=dict)       # M4 report (ground, feet, limits)
    hand_tracks: dict | None = None              # tracked hand arrays (2D/3D, states)
    hand_report: dict = field(default_factory=dict)     # JSON-safe hand summary
    face_tracks: dict | None = None              # face rotation/blendshape arrays
    face_report: dict = field(default_factory=dict)     # JSON-safe face summary
    gltf_report: dict = field(default_factory=dict)     # glTF export info (last export)
    rest_pose_report: dict = field(default_factory=dict)  # BVH rest pose used (tpose | frame0)


def run_pipeline(video: str | Path, cfg: dict, progress=None,
                 backend_name: str | None = None, stage=None) -> RunResult:
    """Process `video` with the configured (or given) backend.
    `progress(done, total)` is optional.  `stage(name, fraction)` is optional
    and reports coarse stage transitions for the GUI (decode, detect, pose,
    cleanup, fit, export); the CLI passes neither."""
    used_fallback = False
    tg = cfg["bench"]
    guard = MemoryGuard(tg.get("memory_limit_mb", 3500))
    max_side = cfg["video"].get("max_side", 960)

    def _stage(name: str, frac: float | None = None) -> None:
        if stage:
            stage(name, frac)

    _stage("decode", 0.01)
    info = video_reader.probe(video, max_side)
    target_fps = cfg["video"].get("constant_fps")
    joints = list(cfg["skeleton"]["joints"])
    n_j = len(joints)
    min_conf = 0.3
    fps = target_fps if target_fps else (info.fps or 30.0)
    tr_cfg = cfg.get("tracking") or {}
    hands_on = bool((tr_cfg.get("hands") or {}).get("enabled", False))
    face_on = bool((tr_cfg.get("face") or {}).get("enabled", False))
    need_full = hands_on or face_on

    def decode(backend: PoseBackend, times: StageTimes, trackers: dict | None = None):
        kp2d, conf, pos3d, raw26, raw26c = [], [], [], [], []
        raw_hands: list = []
        raw_face: list = []
        full_size = None
        out_size = (int(info.out_width), int(info.out_height))
        had_3d = None
        frames = video_reader.stream_video(
            video, max_side=max_side, queue_size=cfg["video"].get("queue_size", 8),
            target_fps=target_fps, keep_full=need_full,
        )
        t0 = time.perf_counter()
        total_est = int(round(info.duration * fps)) or 1
        try:
            it = iter(frames)
            while True:
                t = time.perf_counter()
                try:
                    frame = next(it)
                except StopIteration:
                    break
                times.decode_wait += time.perf_counter() - t
                guard.tick()
                t = time.perf_counter()
                pose = backend.detect(frame.image, frame.timestamp)
                times.pose += time.perf_counter() - t
                if need_full:
                    full = frame.full_image if frame.full_image is not None else frame.image
                    if full_size is None:
                        full_size = (int(full.shape[1]), int(full.shape[0]))
                    fh, fw = frame.image.shape[:2]
                    kp_full = np.asarray(pose.keypoints2d, dtype=np.float64) * np.array(
                        [full.shape[1] / max(fw, 1), full.shape[0] / max(fh, 1)])
                    if trackers and trackers.get("hands") is not None:
                        t = time.perf_counter()
                        raw_hands.append(trackers["hands"].detect(full, kp_full, pose.confidence,
                                                                  frame.timestamp))
                        times.hands += time.perf_counter() - t
                    if trackers and trackers.get("face") is not None:
                        t = time.perf_counter()
                        raw_face.append(trackers["face"].detect(full, kp_full, pose.confidence,
                                                                frame.timestamp))
                        times.face += time.perf_counter() - t
                elif raw_hands or raw_face:
                    raw_hands.append({})
                    raw_face.append(None)
                kp2d.append(pose.keypoints2d)
                conf.append(pose.confidence)
                if getattr(pose, "raw_keypoints2d", None) is not None:
                    raw26.append(pose.raw_keypoints2d)
                    raw26c.append(pose.raw_confidence)
                if pose.keypoints3d is not None:
                    if had_3d is None:
                        had_3d = True
                    pos3d.append(pose.keypoints3d)
                else:
                    if had_3d is None:
                        had_3d = False
                    # 2D-only backend (RTMPose): placeholder; the real lift
                    # runs after the loop on the cleaned 2D keypoints
                    pos3d.append(_unproject(pose.keypoints2d, pose.confidence,
                                            frame.image.shape, info.out_width))
                if progress:
                    progress(len(kp2d), total_est)
                _stage("pose", 0.05 + 0.75 * min(1.0, len(kp2d) / total_est))
        finally:
            backend.close()
            if trackers:
                for trk in trackers.values():
                    if trk is not None:
                        trk.close()
            times.total = time.perf_counter() - t0
        raw_pack = None
        if raw26 and len(raw26) == len(kp2d):
            raw_pack = (np.stack(raw26).astype(np.float32), np.stack(raw26c).astype(np.float32))
        return kp2d, conf, pos3d, had_3d, raw_pack, raw_hands, raw_face, full_size

    # Probe before starting threads: models are loaded after the guard exists.
    times = StageTimes()
    _stage("detect", 0.03)
    t_load = time.perf_counter()
    backend = make_backend(cfg) if backend_name is None else make_backend(cfg, backend_name)
    trackers = {"hands": None, "face": None}
    if hands_on:
        from .tracking.hands import HandTracker

        trackers["hands"] = HandTracker(cfg, threads=resolve_threads(cfg["bench"].get("threads", 4)))
    if face_on:
        from .tracking.face import FaceTracker

        trackers["face"] = FaceTracker(cfg, threads=resolve_threads(cfg["bench"].get("threads", 4)))
    times.model_load = time.perf_counter() - t_load
    backend_is_rtmpose = backend.name == "rtmpose"
    kp2d, conf, pos3d, had_3d, raw_pack, raw_hands, raw_face, full_size = decode(backend, times, trackers)
    n_frames = len(conf)
    if n_frames == 0:
        raise NoPersonError(f"No frames decoded from '{video}'.")
    # RTMPose fallback: when the m model is slower than the target pose FPS
    # (< fallback_fps_below, default 20), rerun with the s model (same
    # detector settings) and keep it if it detects at least as many frames.
    rtm_cfg = cfg["pose2d"].get("rtmpose", {})
    if (backend_is_rtmpose and rtm_cfg.get("model_fallback")
            and n_frames / max(times.pose, 1e-6) < float(rtm_cfg.get("fallback_fps_below", 20))):
        import copy as _copy

        m = rtm_cfg
        cfg_s = _copy.deepcopy(cfg)
        cfg_s["pose2d"]["rtmpose"]["model"] = m["model_fallback"]
        cfg_s["pose2d"]["rtmpose"]["model_input_size"] = m.get("fallback_input_size", m.get("model_input_size"))
        try:
            times_s = StageTimes()
            t_load = time.perf_counter()
            backend_s = make_backend(cfg_s, backend_name="rtmpose")
            times_s.model_load = time.perf_counter() - t_load
            k2_s, c_s, p_s, h_s, raw_s, rh_s, rf_s, fs_s = decode(backend_s, times_s, None)
            if len(c_s) and int((np.max(c_s, axis=1) >= min_conf).sum()) >= int((np.max(conf, axis=1) >= min_conf).sum()):
                kp2d, conf, pos3d, had_3d, raw_pack = k2_s, c_s, p_s, h_s, raw_s
                raw_hands, raw_face, full_size = rh_s, rf_s, fs_s
                times = StageTimes(
                    total=times.total + times_s.total,
                    decode_wait=times.decode_wait + times_s.decode_wait,
                    pose=times_s.pose,
                    model_load=times.model_load + times_s.model_load,
                    hands=0.0,
                    face=0.0,
                )
                used_fallback = True
            else:
                used_fallback = False
        except Exception:
            used_fallback = False
        if used_fallback:
            cfg = cfg_s
    elif backend_is_rtmpose and rtm_cfg.get("model_fallback"):
        used_fallback = False
    kp2d = np.stack(kp2d).astype(np.float32)
    conf = np.stack(conf).astype(np.float32)
    pos3d = np.stack(pos3d).astype(np.float32)
    n_frames = len(conf)
    warnings: list[QualityWarning] = []
    raw_kp2d = kp2d.copy()
    raw_conf = conf.copy()
    raw_pos3d = pos3d.copy()
    need_lift = not bool(had_3d)            # backend produced no 3D of its own

    detected = conf.max(axis=1) >= min_conf
    n_det = int(detected.sum())
    missing = n_frames - n_det
    if n_det == 0:
        raise NoPersonError(
            f"No person detected in '{video}'. Check that the full body is in frame and well lit."
        )
    # M2 cleanup (2D): confidence gate, temporal outliers, cubic gap fill,
    # One Euro.  Applied to the 2D keypoints for every backend; the 3D
    # positions of MediaPipe-like backends are cleaned with the same
    # validity mask (positions of the 2D-only lift come from cleaned 2D).
    from .cleanup import cleanup_positions, cleanup_series

    cl = cfg.get("cleanup", {})
    cleanup_on = cl.get("enabled", True)
    stats_2d = None
    if cleanup_on:
        _stage("cleanup", 0.80)
        kp2d, conf_clean, stats_2d = cleanup_series(
            kp2d, conf, fps,
            conf_gate=float(cl.get("conf_gate", 0.3)),
            gap_frames=int(cl.get("gap_frames", 8)),
            min_cutoff=float(cl.get("min_cutoff", 1.0)),
            beta=float(cl.get("beta", 0.05)),
        )
        for w in stats_2d.warnings:
            warnings.append(QualityWarning(str(w)))
    if need_lift:
        # RTMPose is 2D only: lift 3D from the 2D keypoints.  M3: temporal
        # lifter (MotionBERT-Lite / VideoPose3D, ONNX or OpenVINO runtime)
        # when enabled, else the pinhole approximation (skeleton.lifting).
        _stage("cleanup", 0.84)
        rtm = cfg["pose2d"].get("rtmpose", {})
        skel_cfg = cfg["skeleton"]
        joints_l = list(skel_cfg["joints"])
        parents_l = [joints_l.index(skel_cfg["parents"][j]) if skel_cfg["parents"][j] != -1 else -1
                     for j in joints_l]
        lf_cfg = cfg["pose2d"].get("lifter", {})
        lf_on = bool(lf_cfg.get("enabled", False)) or (backend_name == "rtmpose_lifter")
        lf_kind = str(lf_cfg.get("kind", "motionbert_lite")) if lf_on else "pinhole"
        if lf_kind == "pinhole":
            lf_kind = "motionbert_lite" if lf_on else "pinhole"
        use_lifter = lf_kind in ("motionbert_lite", "videopose3d")
        res_lifter = None
        if use_lifter:
            # use the native Halpe-26 2D when available (mapped to H36M-17
            # exactly like the model was trained), cleaned the same way as
            # the unified 2D stream.
            kp26 = cf26 = None
            if raw_pack is not None:
                kp26, cf26 = raw_pack
                if cleanup_on:
                    kp26, _cf26, _st26 = cleanup_series(
                        kp26, cf26, fps,
                        conf_gate=float(cl.get("conf_gate", 0.3)),
                        gap_frames=int(cl.get("gap_frames", 8)),
                        min_cutoff=float(cl.get("min_cutoff", 1.0)),
                        beta=float(cl.get("beta", 0.05)))
                    cf26 = _cf26
            try:
                from .skeleton.lifter import TemporalLifter

                model_key = "model" if lf_kind == "motionbert_lite" else "videopose3d_model"
                model_path = resolve(cfg, lf_cfg.get(model_key, ""))
                if not model_path.is_file():
                    raise FileNotFoundError(f"lifter model not found: {model_path}")
                lifter = TemporalLifter(
                    str(model_path), kind=lf_kind,
                    threads=resolve_threads(cfg["bench"].get("threads", 4)),
                    provider=str(lf_cfg.get("provider", "auto")),
                    window=int(lf_cfg.get("window", 243)),
                    stride=int(lf_cfg.get("stride", 121)),
                )
                lr = lifter.lift(kp2d, conf, info.out_width, info.out_height,
                                 parents_l, joints_l,
                                 fov_deg=float(rtm.get("fov_deg", 60.0)),
                                 body_height_m=float(rtm.get("body_height_m", 1.6)),
                                 kp26=kp26, conf26=cf26)
                pos3d = lr.positions
                res_lifter = lr.report
            except Exception as exc:  # noqa: BLE001 - fall back, never fail the run
                warnings.append(QualityWarning(
                    f"3D lifter '{lf_kind}' unavailable ({type(exc).__name__}: {exc}); "
                    "used the pinhole lift instead.", missing_frames=0, total_frames=n_frames))
                use_lifter = False
        if not use_lifter:
            from .skeleton.lifting import lift_2d

            # after cleanup every keypoint is present, so validity is all-ones;
            # the cleanup already filled the gaps
            lift_conf = np.where(np.isfinite(kp2d).all(axis=2), 1.0, 0.0)
            pos3d = lift_2d(kp2d, lift_conf, parents_l, info.out_width, info.out_height,
                            width=info.out_width, height=info.out_height,
                            fov_deg=float(rtm.get("fov_deg", 60.0)),
                            body_height_m=float(rtm.get("body_height_m", 1.6)))
        # keep the raw lifted 3D (before 3D cleanup) for compare metrics
        raw_pos3d = pos3d.copy()
        if cleanup_on and stats_2d is not None:
            # same 3D gap fill + One Euro as the 3D backends; validity is
            # all-ones because the 2D cleanup already filled every gap
            valid = np.isfinite(pos3d).all(axis=2)
            pos3d, stats_3d = cleanup_positions(
                pos3d, valid, fps, gap_frames=int(cl.get("gap_frames", 8)),
                min_cutoff=float(cl.get("min_cutoff", 1.0)), beta=float(cl.get("beta", 0.05)))
            stats_2d.filled_joint_frames += stats_3d.filled_joint_frames
    elif cleanup_on and stats_2d is not None:
        # 3D backends: gap fill + One Euro with the same validity mask
        _stage("cleanup", 0.82)
        valid = conf >= float(cl.get("conf_gate", 0.3))
        pos3d, stats_3d = cleanup_positions(
            pos3d, valid, fps, gap_frames=int(cl.get("gap_frames", 8)),
            min_cutoff=float(cl.get("min_cutoff", 1.0)), beta=float(cl.get("beta", 0.05)))
        stats_2d.filled_joint_frames += stats_3d.filled_joint_frames
    # M1 fallback for missing frames: repeat the nearest good pose
    # (forward-fill, then back-fill leading gaps; zeros only if none exist).
    for i in range(n_frames):
        if not detected[i] and i > 0 and detected[i - 1]:
            pos3d[i] = pos3d[i - 1]
    for i in range(n_frames - 1, -1, -1):
        if not detected[i] and i + 1 < n_frames and detected[i + 1]:
            pos3d[i] = pos3d[i + 1]

    pos3d = pos3d - pos3d[:, :1, :]  # root (joint 0) at origin per frame

    # Convert the backend's camera-space axes (MediaPipe: x right, y down, z
    # forward) into the world axes once, here, so that every consumer (fit,
    # preview, reports) sees the same y-up data.  The fitter must then be
    # called with identity axes.
    world_axes = tuple(int(a) for a in cfg["skeleton"].get("world_axes", (0, 1, 2)))
    pos3d = pos3d[:, :, [abs(a) for a in world_axes]]
    for k, a in enumerate(world_axes):
        if a < 0:
            pos3d[:, :, k] *= -1.0

    # ---- optional hand / face tracking post-processing -------------------
    hand_tracks = None
    face_tracks = None
    hand_report: dict = {}
    face_report: dict = {}
    idx_body = {n: i for i, n in enumerate(joints)}
    if hands_on:
        from .tracking.hands import postprocess_hand

        body_wrist = {
            "l": kp2d[:, idx_body["l_wrist"]].astype(np.float64),
            "r": kp2d[:, idx_body["r_wrist"]].astype(np.float64),
        }
        fs = full_size or (info.width, info.height)
        prop_report = {"enabled": False}
        hcfg = (cfg.get("tracking") or {}).get("hands") or {}
        if (hcfg.get("propagation") or {}).get("enabled", False) and len(raw_hands) == n_frames:
            from .tracking.hands import propagate_hands

            t_prop = time.perf_counter()
            raw_hands, prop_report = propagate_hands(video, raw_hands, n_frames, cfg, fs, fps)
            times.hands += time.perf_counter() - t_prop
        hand_tracks = postprocess_hand(raw_hands, n_frames, cfg, fps,
                                       (info.out_width, info.out_height), fs, body_wrist)
        hand_report = dict(hand_tracks["report"])
        hand_report["propagation"] = prop_report
        trk = trackers.get("hands")
        if trk is not None:
            hand_report.update({
                "time_s": float(times.hands),
                "calls": int(trk.calls),
                "ms_per_crop": float(1000.0 * trk.time_s / max(trk.calls, 1)),
                "duplicate_dropped": int(trk.duplicate_dropped),
                "plausibility_rejected": int(trk.rejected),
                "plausibility_flagged": int(trk.flagged),
                "redetects": int(trk.redetects),
                "full_res": [int(fs[0]), int(fs[1])],
            })
        # hand length / forearm length sanity warning (both from 3D tracks)
        wr = hcfg.get("warn_hand_forearm_ratio") or [0.5, 1.0]
        ratios = {}
        for side in ("l", "r"):
            det = hand_tracks[side]["detected"]
            if det.any():
                wr_det = hand_tracks[side]["world_rel"][det]
                # hand length = wrist->middle MCP->PIP->DIP->TIP chain
                hl = float(np.median(
                    np.linalg.norm(wr_det[:, 9] - wr_det[:, 0], axis=1)
                    + np.linalg.norm(wr_det[:, 10] - wr_det[:, 9], axis=1)
                    + np.linalg.norm(wr_det[:, 11] - wr_det[:, 10], axis=1)
                    + np.linalg.norm(wr_det[:, 12] - wr_det[:, 11], axis=1)))
                wi, ei = idx_body[f"{side}_wrist"], idx_body[f"{side}_elbow"]
                fl = float(np.median(np.linalg.norm(pos3d[:, wi] - pos3d[:, ei], axis=1)))
                if fl > 1e-6:
                    ratios[side] = hl / fl
        hand_report["hand_forearm_ratio"] = ratios
        for side, r in ratios.items():
            if r < float(wr[0]) or r > float(wr[1]):
                warnings.append(QualityWarning(
                    f"Hand size looks wrong (hand/forearm ratio {r:.2f} on the {side} hand, "
                    f"expected {wr[0]}-{wr[1]}); finger scale may be off.", category="hands"))
        # warn when hands were requested but almost never found
        if hand_report.get("l_det_rate", 0) < 0.1 and hand_report.get("r_det_rate", 0) < 0.1:
            warnings.append(QualityWarning(
                "Hands enabled but almost never detected (hands too small, blurred or hidden); "
                "fingers fall back to the relaxed pose.", category="hands"))
    if face_on:
        from .tracking.face import postprocess_face

        fs = full_size or (info.width, info.height)
        cfg_f = dict(cfg)
        cfg_f["_out_size"] = (int(info.out_width), int(info.out_height))
        cfg_f["_full_size"] = (int(fs[0]), int(fs[1]))
        face_tracks = postprocess_face(raw_face, n_frames, cfg_f, fps)
        face_report = dict(face_tracks["report"])
        trkf = trackers.get("face")
        if trkf is not None:
            face_report.update({
                "time_s": float(times.face),
                "calls": int(trkf.calls),
            })
        if face_report.get("turned_away_frames", 0) > 0 or face_report.get("hidden_frames", 0) > 0:
            warnings.append(QualityWarning(
                f"Face hidden/aways: {face_report.get('hidden_frames', 0)} frame(s) without a face, "
                f"{face_report.get('turned_away_frames', 0)} turned beyond the yaw/pitch limit; "
                "head rotation / expression were held or faded on those frames.", category="face"))

    # Non-fatal quality report (the caller decides how loudly to show it).
    if missing:
        frac = n_det / n_frames
        if frac < 0.5:
            msg = ("No person in most of the clip: found in only "
                   f"{n_det} of {n_frames} frames. Keep the full body in frame.")
        elif frac < 0.9:
            msg = (f"Low confidence: person missing from {missing} of {n_frames} frames; "
                   "those frames repeat the last good pose.")
        else:
            msg = f"{missing} frames had no confident detection; those frames repeat the last good pose."
        warnings.append(QualityWarning(msg, missing_frames=missing, total_frames=n_frames))
    res = RunResult(
        n_frames=n_frames, detected_frames=n_det, fps=fps,
        width=info.out_width, height=info.out_height,
        duration=n_frames / fps, stage_times=times, peak_mb=guard.peak_mb,
        keypoints2d=kp2d, confidence=conf, positions3d=pos3d, warnings=warnings,
        detected=detected,
    )
    res.backend = "rtmpose-s" if used_fallback else backend.name
    if need_lift and res_lifter is not None:
        res.backend = "rtmpose+" + str(res_lifter.get("lifter", ""))
        res.lifter_report = res_lifter
    res.video = str(video)
    res.cleanup_stats = stats_2d
    res.raw_keypoints2d = raw_kp2d
    res.raw_confidence = raw_conf
    if need_lift:
        # for 2D-only backends the meaningful "raw" 3D target is the lifted
        # 3D before the bone-length outlier rejection / fit (for compare)
        if raw_pack is not None:
            res.raw_halpe2d, res.raw_halpe_confidence = raw_pack
    res.raw_positions3d = raw_pos3d
    res.hand_tracks = hand_tracks
    res.hand_report = hand_report
    res.face_tracks = face_tracks
    res.face_report = face_report
    return res


def run_backend_to_bvh(video: str | Path, cfg: dict, backend_name: str, out_bvh: str | Path,
                       progress=None, stage=None) -> RunResult:
    """Run one backend and export its BVH (used by the GUI worker and by the
    side-by-side preview tooling; the CLI `run` uses run_pipeline+export_bvh
    so it can mix backends, this wrapper keeps the two-step call in one
    place)."""
    res = run_pipeline(video, cfg, progress=progress, backend_name=backend_name, stage=stage)
    Path(out_bvh).parent.mkdir(parents=True, exist_ok=True)
    export_bvh(res, cfg, out_bvh, stage=stage)
    return res


def _unproject(kp2d: np.ndarray, conf: np.ndarray, shape, width: int, fov_deg: float = 50.0) -> np.ndarray:
    """Approximate 3D from 2D when a backend has no world landmarks."""
    h, w = shape[:2]
    f = 0.5 * width / np.tan(np.radians(fov_deg) / 2)
    visible = conf > 0.3
    if not visible.any():
        return np.zeros((len(kp2d), 3), np.float32)
    ys = kp2d[visible, 1]
    span = max(float(np.percentile(ys, 95) - np.percentile(ys, 5)), 1.0)
    z = f * 1.7 / span
    return np.stack(
        [(kp2d[:, 0] - w / 2) * z / f, (kp2d[:, 1] - h / 2) * z / f, np.full(len(kp2d), z)],
        axis=1,
    ).astype(np.float32)


def export_bvh(result: RunResult, cfg: dict, out_path: str | Path, stage=None) -> Path:
    """Fit rotations from the 3D joint positions (M1.5 IK) and write a BVH with
    per-joint Euler channels, fixed rest offsets (median bone lengths) and the
    root translation.  The FitResult is stored on `result.fit` for reports.

    Applies, in order: optional bone-length outlier rejection (cleanup), the
    rotation fit, optional quaternion-space rotation smoothing, and the
    optional approximate root motion estimate (root_motion.mode: approx)."""
    from .rootmotion import estimate_root_motion
    from .skeleton.definition import SkeletonDef

    skel_cfg = cfg["skeleton"]
    skel = from_config(skel_cfg)
    out = cfg.get("output", {})
    fit_cfg = cfg.get("skeleton_fit", {})
    cleanup_cfg = fit_cfg.get("cleanup", {})
    cleanup = cleanup_cfg if cleanup_cfg.get("enabled", bool(cleanup_cfg)) else None
    smooth_cfg = fit_cfg.get("smooth", {})
    smooth = smooth_cfg if smooth_cfg.get("type", "none") not in (None, "none") else None
    # the Euler step budget / default rotation budget lives in the smooth
    # section even when smoothing is disabled: pass it through
    if smooth is None and smooth_cfg.get("rotation_limit_deg") is not None:
        smooth = {"type": "none", "rotation_limit_deg": smooth_cfg.get("rotation_limit_deg"),
                  "default_step_deg": smooth_cfg.get("default_step_deg", 30.0)}

    root_path = None
    rm_cfg = cfg.get("root_motion", {})
    rm_mode = rm_cfg.get("mode", "approx")
    if rm_mode == "approx" and cfg.get("output", {}).get("root_motion", True):
        # 2D hips + apparent body scale -> approximate root X/Z path
        joints = list(skel_cfg["joints"])
        idx = {n: i for i, n in enumerate(joints)}
        rm = estimate_root_motion(
            result.keypoints2d, result.confidence, result.width, result.height,
            result.fps, idx, detected=result.detected,
            fov_deg=float(rm_cfg.get("fov_deg", 60.0)),
            body_height_m=float(rm_cfg.get("body_height_m", 1.7)),
            smooth_min_cutoff=float(rm_cfg.get("smooth_min_cutoff", 0.4)),
            smooth_beta=float(rm_cfg.get("smooth_beta", 0.01)),
            camera_motion_warn=float(rm_cfg.get("camera_motion_warn", 0.12)),
            world_axes=tuple(skel_cfg.get("world_axes", (0, -1, -2))),
        )
        root_path = rm.path
        result.root_motion = rm.report
        w = rm.report.get("warning")
        if w and not any("Camera may be moving" in str(x) for x in result.warnings):
            result.warnings.append(QualityWarning(w))
    elif rm_mode not in ("approx", "off"):
        raise ValueError(f"unknown root_motion.mode '{rm_mode}' (approx | off)")

    # camera-motion diagnostic: background optical flow -> is the camera
    # static or moving?  Resolves the body-size-drift warning (subject motion
    # vs camera zoom) and is stored in result.camera_motion / the metrics.
    cm_cfg = cfg.get("camera_motion") or {}
    if cm_cfg.get("enabled", True) and getattr(result, "video", ""):
        if stage:
            stage("fit", 0.86)
        from .camera_motion import apply_camera_warnings, estimate_camera_motion

        cm = estimate_camera_motion(result.video, cfg, result.keypoints2d, result.confidence,
                                    (result.width, result.height))
        result.camera_motion = cm
        if cm.get("available"):
            apply_camera_warnings(result, cm)

    # M4: foot contact, ground plane, anti-skate and joint limits on the
    # root-relative targets.  The adjusted targets are fitted; the root path
    # gets the M4 root correction (floor Y = 0 and the anti-skate root plan).
    positions_for_fit = result.positions3d
    m4_cfg = cfg.get("m4") or {}
    if m4_cfg.get("enabled", True):
        if stage:
            stage("fit", 0.865)
        from .m4 import apply_m4

        p_m4, m4_rep = apply_m4(result.positions3d, cfg, skel, result.fps)
        result.m4 = m4_rep
        if m4_rep.get("enabled"):
            root_off = p_m4[:, 0].copy()       # M4 root shift (floor + anti-skate plan)
            positions_for_fit = p_m4 - root_off[:, None, :]
            root_path = root_off if root_path is None else root_path + root_off
            u = m4_rep.get("upright", {})
            warn_deg = float(m4_cfg.get("limits", {}).get("spine", {}).get("upright_warn_deg", 45.0))
            if float(u.get("max_tilt_deg", 0.0)) > warn_deg:
                result.warnings.append(QualityWarning(
                    f"Torso lean up to {u['max_tilt_deg']:.0f} deg in the clip "
                    f"(> {warn_deg:.0f} deg): the subject is bent or the depth estimate is off; "
                    f"the upright step limited the lean to m4.limits.spine.max_tilt_deg.",
                    category="upright"))
    else:
        result.m4 = {"enabled": False}

    # positions3d is already in world axes (run_pipeline converts once)
    if stage:
        stage("fit", 0.87)
    sf_cfg = cfg.get("skeleton_fit", {}) or {}
    fit = fit_rotations(positions_for_fit, skel, world_axes=(0, 1, 2),
                        fps=result.fps, cleanup=cleanup, smooth=smooth,
                        root_translation=root_path,
                        twist_plane=(float(sf_cfg.get("twist_plane_lo", 0.1)),
                                     float(sf_cfg.get("twist_plane_hi", 0.4))))
    tr_cfg = cfg.get("tracking") or {}
    face_cfg = tr_cfg.get("face") or {}
    if result.face_tracks is not None and face_cfg.get("enabled", False):
        from .skeleton.head_fit import apply_face

        t_ff = time.perf_counter()
        fit, head_rep = apply_face(fit, result.face_tracks, cfg, skel)
        result.stage_times.face += time.perf_counter() - t_ff
        result.face_report = dict(result.face_report or {})
        result.face_report["head_fit"] = head_rep
        if face_cfg.get("export", True):
            from .tracking.face import write_face_files

            files = write_face_files(out_path, result.face_tracks, out.get("fps") or result.fps)
            result.face_report["files"] = files
    hand_cfg = tr_cfg.get("hands") or {}
    if result.hand_tracks is not None and hand_cfg.get("enabled", False):
        from .skeleton.hand_fit import apply_hands

        t_hf = time.perf_counter()
        fit, hand_rep = apply_hands(fit, result.hand_tracks, cfg, result.fps,
                                    skel_cfg, skel)
        result.stage_times.hands += time.perf_counter() - t_hf
        result.hand_report = dict(result.hand_report or {})
        result.hand_report["fit"] = hand_rep
    result.fit = fit
    out = cfg.get("output", {})
    if stage:
        stage("export", 0.94)
    write_names = skel.joints
    write_parents = skel.parents
    if fit.hand_report.get("fingers") and fit.hand_report.get("joints"):
        write_names = fit.hand_report["joints"]
        write_parents = fit.hand_report["parents"]
    # rest pose: canonical T-pose (default) or the legacy frame-0 bone
    # directions.  The T-pose keeps the posed world positions identical
    # (local rotations are recomputed relative to the new rest).
    rest_pose = str((out.get("bvh") or {}).get("rest_pose", "tpose")).lower()
    w_offsets, w_euler = fit.offsets, fit.euler
    result.rest_pose_report = {"rest_pose": rest_pose}
    if rest_pose == "tpose":
        from .export.rest import rotate_local_to_rest, tpose_offsets
        from .skeleton.hand_model import default_hand_local

        w_offsets = tpose_offsets(fit.offsets, list(write_names), list(write_parents),
                                  hand_fn=lambda side: default_hand_local(side, 0.0))
        w_euler = rotate_local_to_rest(fit.euler, fit.offsets, w_offsets,
                                       list(write_parents), skel.channels)
        result.rest_pose_report["bone_lengths_unchanged"] = bool(
            np.allclose(np.linalg.norm(w_offsets, axis=1), np.linalg.norm(fit.offsets, axis=1),
                        atol=1e-9))
    elif rest_pose != "frame0":
        raise ValueError(f"unknown output.bvh.rest_pose '{rest_pose}' (tpose | frame0)")
    write_bvh(
        str(out_path), w_offsets, w_euler, write_parents, write_names,
        fps=out.get("fps") or result.fps, root_translation=fit.root_translation,
        scale=out.get("scale", 1.0), channels=skel.channels,
        root_motion=out.get("root_motion", True),
        axis_convention=out.get("axis_convention", "Y-up"),
    )
    # zero fit change: the posed world positions of the T-pose export must
    # equal the legacy frame-0 export (same local rotations modulo the
    # constant rest swing)
    if rest_pose == "tpose":
        from .export.bvh import fk_from_parsed, parse_bvh

        d_new = parse_bvh(str(out_path))
        p_new = fk_from_parsed(d_new)
        from .export.rest import tpose_offsets as _tp

        # legacy world positions from the fit's own offsets/euler
        from .skeleton.rotations import euler_to_matrix

        _R = euler_to_matrix(fit.euler, skel.channels)
        _W = np.zeros_like(_R)
        _P = np.zeros((_R.shape[0], len(write_parents), 3))
        _root = fit.root_translation if fit.root_translation is not None else np.zeros((_R.shape[0], 3))
        for _j, _p in enumerate(write_parents):
            _W[:, _j] = _R[:, _j] if _p < 0 else _W[:, _p] @ _R[:, _j]
            _off_w = np.einsum("tij,j->ti", _W[:, _j], fit.offsets[_j])
            _P[:, _j] = _root + _off_w if _p < 0 else _P[:, _p] + _off_w
        _same = p_new.shape == _P.shape
        _err = float(np.abs(p_new - _P).max()) if _same else float("inf")
        result.rest_pose_report["posed_fk_max_abs_m"] = _err
    gcfg = out.get("gltf") or {}
    if gcfg.get("enabled", False):
        from .export.gltf import write_gltf
        from .retarget import write_retarget_maps

        glb_path = Path(out_path).with_suffix(".glb")
        ft = result.face_tracks if gcfg.get("face", True) else None
        ginfo = write_gltf(fit, list(write_names), list(write_parents), glb_path,
                           fps=float(out.get("fps") or result.fps),
                           face_tracks=ft, channels=skel.channels)
        if gcfg.get("retarget_maps", True):
            rp = Path(out_path).with_suffix(".retarget.json")
            write_retarget_maps(rp, list(write_names))
            ginfo["retarget_map"] = str(rp)
        result.gltf_report = ginfo
    if stage:
        stage("export", 1.0)
    return Path(out_path)
