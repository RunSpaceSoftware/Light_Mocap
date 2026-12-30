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
from .errors import MissingModelError, NoPersonError, QualityWarning
from .export.bvh import write_bvh
from .io import video_reader
from .pose2d.base import PoseBackend
from .pose2d.mediapipe_backend import MediaPipeBackend
from .runtime.memory_guard import MemoryGuard
from .runtime.providers import resolve_threads
from .skeleton.definition import from_config
from .skeleton.fit import fit_rotations


def make_backend(cfg: dict, backend_name: str | None = None,
                 person: tuple[float, float] | None = None) -> PoseBackend:
    """Create the pose backend.  `person` = point in analysis-frame pixels of
    the person to track (None = auto: largest person on the first frame)."""
    p = cfg["pose2d"]
    backend = backend_name or p.get("backend", "mediapipe")
    pcfg = dict(cfg.get("person") or {})
    pcfg.pop("select", None)
    if backend == "mediapipe":
        m = p["mediapipe"]
        n_poses = max(1, int(m.get("num_poses", 1)))
        if person is not None:
            n_poses = max(n_poses, int(m.get("num_poses_select", 3)))
        return MediaPipeBackend(
            resolve(cfg, m["model"]),
            skeleton=cfg["skeleton"],
            min_detection_confidence=m.get("min_detection_confidence", 0.5),
            min_presence_confidence=m.get("min_presence_confidence", 0.5),
            min_tracking_confidence=m.get("min_tracking_confidence", 0.5),
            use_world_landmarks=m.get("use_world_landmarks", True),
            min_visibility=m.get("min_visibility", 0.5),
            num_threads=resolve_threads(cfg["bench"].get("threads", 4)),
            num_poses=n_poses,
            person=person,
            person_cfg=pcfg,
            candidate_poses=int(pcfg.get("candidate_poses", 5)),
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
            person=person,
            person_cfg=pcfg,
        )
    if backend in ("rtmw", "rtmw_lifter"):
        from .pose2d.rtmpose_backend import RTMWBackend

        m = p.get("rtmw", {})
        det_rel = m.get("det_model") or p.get("rtmpose", {}).get("det_model", "")
        return RTMWBackend(
            resolve(cfg, m["model"]),
            resolve(cfg, det_rel),
            joints=list(cfg["skeleton"]["joints"]),
            skeleton={"rtmpose_map": cfg["skeleton"]["rtmw_map"]},
            model_input_size=tuple(m.get("model_input_size", (192, 256))),
            det_input_size=tuple(m.get("det_input_size", (416, 416))),
            det_every=m.get("det_every", 10),
            threads=resolve_threads(cfg["bench"].get("threads", 4)),
            keypoint_thr=m.get("keypoint_thr", 0.3),
            person=person,
            person_cfg=pcfg,
        )
    if backend == "instanthmr":
        from .pose2d.instanthmr_backend import InstantHMRBackend

        m = p.get("instanthmr", {})
        det_rel = m.get("det_model") or p.get("rtmpose", {}).get("det_model", "")
        return InstantHMRBackend(
            resolve(cfg, m["model"]), resolve(cfg, m["body_model"]),
            resolve(cfg, det_rel), joints=list(cfg["skeleton"]["joints"]),
            det_input_size=tuple(m.get("det_input_size", (416, 416))),
            det_every=m.get("det_every", 10),
            threads=resolve_threads(cfg["bench"].get("threads", 4)),
            focal_diag=m.get("focal_diag", 1.05), person=person, person_cfg=pcfg)
    raise ValueError(f"unknown pose2d.backend '{backend}' (supported: mediapipe, rtmpose, rtmw, instanthmr)")


def detect_people(cfg: dict, video: str | Path, frame: int = 0,
                  backend_name: str | None = None) -> dict:
    """Detect the people on one frame of `video` (first frame by default).

    Returns {"backend", "frame", "video_size": [w, h], "analysis_size": [w, h],
    "candidates": [{box, center, score}]} with boxes in analysis-frame pixels.
    Used by the GUI to show the people to click and by `mocap people`.
    """
    from .io import video_reader
    from .person import to_display_point

    info = video_reader.probe(video, cfg["video"].get("max_side", 960))
    backend = make_backend(cfg, backend_name)
    try:
        rd = video_reader.FrameReader(video, max_side=cfg["video"].get("max_side", 960),
                                      target_fps=cfg["video"].get("constant_fps"))
        try:
            img = rd.get(int(frame))
        finally:
            rd.close()
        cands = backend.people_candidates(img) if img is not None else []
    finally:
        backend.close()
    for c in cands:
        c["center_display"] = [round(v, 1) for v in to_display_point(c["center"], info)]
        c["box_display"] = [round(v, 1) for v in _scale_box(c["box"], info)]
    return {"backend": getattr(backend, "name", str(backend_name or cfg["pose2d"].get("backend"))),
            "frame": int(frame), "video_size": [int(info.width), int(info.height)],
            "analysis_size": [int(info.out_width), int(info.out_height)],
            "candidates": cands}


def _scale_box(box, info) -> list[float]:
    from .person import to_display_point

    x1, y1 = to_display_point((box[0], box[1]), info)
    x2, y2 = to_display_point((box[2], box[3]), info)
    return [float(x1), float(y1), float(x2), float(y2)]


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
    confidence_cleaned: np.ndarray | None = None  # cleanup-aware confidence (preview overlay only)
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
    export_report: dict = field(default_factory=dict)   # write_export report (files, read-back)
    person_report: dict = field(default_factory=dict)   # person selection + identity continuity
    rotation_report: dict = field(default_factory=dict)  # exported-BVH rotation steps (flip check)
    root_cam: np.ndarray | None = None  # (T, 3) model root translation, camera space, NaN = missing


def run_pipeline(video: str | Path, cfg: dict, progress=None,
                 backend_name: str | None = None, stage=None,
                 person: tuple[float, float] | None = None) -> RunResult:
    """Process `video` with the configured (or given) backend.
    `progress(done, total)` is optional.  `stage(name, fraction)` is optional
    and reports coarse stage transitions for the GUI (decode, detect, pose,
    cleanup, fit, export); the CLI passes neither.  `person` = (x, y) in
    display video pixels of the person to track (None = cfg `person.select`,
    else auto: largest person on the first frame)."""
    used_fallback = False
    tg = cfg["bench"]
    guard = MemoryGuard(tg.get("memory_limit_mb", 3500))
    max_side = cfg["video"].get("max_side", 960)

    def _stage(name: str, frac: float | None = None) -> None:
        if stage:
            stage(name, frac)

    _stage("decode", 0.01)
    info = video_reader.probe(video, max_side)
    # person selection: point in display video pixels -> analysis frame pixels
    from .person import to_analysis_point

    pt_disp = person if person is not None else (cfg.get("person") or {}).get("select")
    if pt_disp is not None and len(pt_disp) >= 2:
        pt_disp = (float(pt_disp[0]), float(pt_disp[1]))
    else:
        pt_disp = None
    pt_ana = to_analysis_point(pt_disp, info) if pt_disp is not None else None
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
        kp2d, conf, pos3d, raw26, raw26c, root_cam = [], [], [], [], [], []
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
                _rc = getattr(pose, "root_cam", None)
                root_cam.append(np.full(3, np.nan, np.float32) if _rc is None
                                else np.asarray(_rc, np.float32).reshape(3))
                if getattr(pose, "raw_keypoints2d", None) is not None:
                    raw26.append(pose.raw_keypoints2d)
                    raw26c.append(pose.raw_confidence)
                if pose.keypoints3d is not None:
                    # any frame with native 3D makes this a 3D backend:
                    # deciding on frame 0 alone discarded the model's 3D
                    # for the whole clip when the person was missing in
                    # the first frame (Annabelle: pinhole lift instead of
                    # InstantHMR/MediaPipe 3D, 2026-12-26).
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
        return kp2d, conf, pos3d, had_3d, raw_pack, raw_hands, raw_face, full_size, root_cam

    # Probe before starting threads: models are loaded after the guard exists.
    times = StageTimes()
    _stage("detect", 0.03)
    t_load = time.perf_counter()
    if backend_name is None:
        backend = make_backend(cfg) if pt_ana is None else make_backend(cfg, person=pt_ana)
    else:
        backend = make_backend(cfg, backend_name) if pt_ana is None else make_backend(cfg, backend_name, person=pt_ana)
    trackers = {"hands": None, "face": None}
    early_warnings: list[QualityWarning] = []
    if hands_on:
        from .tracking.hands import HandTracker

        try:
            trackers["hands"] = HandTracker(cfg, threads=resolve_threads(cfg["bench"].get("threads", 4)))
        except MissingModelError as exc:
            # Hands are on by default; a missing hand model must not break a
            # body-only run.  Skip fingers, say so, keep the 24-joint export.
            hands_on = False
            early_warnings.append(QualityWarning(
                f"Hand tracking skipped: {exc} Fingers are not in this export; "
                "download the model or pass --no-hands to silence this.",
                category="hands"))
    if face_on:
        from .tracking.face import FaceTracker

        trackers["face"] = FaceTracker(cfg, threads=resolve_threads(cfg["bench"].get("threads", 4)))
    times.model_load = time.perf_counter() - t_load
    backend_is_rtmpose = backend.name == "rtmpose"
    kp2d, conf, pos3d, had_3d, raw_pack, raw_hands, raw_face, full_size, root_cam = decode(backend, times, trackers)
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
            backend_s = make_backend(cfg_s, backend_name="rtmpose", person=pt_ana)
            times_s.model_load = time.perf_counter() - t_load
            k2_s, c_s, p_s, h_s, raw_s, rh_s, rf_s, fs_s, rc_s = decode(backend_s, times_s, None)
            if len(c_s) and int((np.max(c_s, axis=1) >= min_conf).sum()) >= int((np.max(conf, axis=1) >= min_conf).sum()):
                backend = backend_s
                kp2d, conf, pos3d, had_3d, raw_pack = k2_s, c_s, p_s, h_s, raw_s
                raw_hands, raw_face, full_size, root_cam = rh_s, rf_s, fs_s, rc_s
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
    warnings: list[QualityWarning] = list(early_warnings)
    person_report = {}
    try:
        person_report = dict(backend.person_report() or {})
    except Exception:  # noqa: BLE001 - the report must never break a run
        person_report = {}
    person_report.update({
        "backend": str(getattr(backend, "name", "") or ""),
        "selected_display": list(pt_disp) if pt_disp is not None else None,
        "selected_analysis": list(pt_ana) if pt_ana is not None else None,
        "video_size": [int(info.width), int(info.height)],
        "analysis_size": [int(info.out_width), int(info.out_height)],
    })
    if pt_disp is not None and int(person_report.get("first_candidates", 0)) == 0:
        warnings.append(QualityWarning(
            "Person selection: no person was detected on the first frame; "
            "the largest person is tracked instead."))
    lost_p = int(person_report.get("frames_lost", 0))
    if lost_p > 0:
        warnings.append(QualityWarning(
            f"Person identity: the tracked person could not be matched in {lost_p} of "
            f"{n_frames} frames; tracking continued on the predicted/nearest candidate "
            "(check the preview)."))
    reacq_p = int(person_report.get("reacquisitions", 0))
    if reacq_p > 0:
        warnings.append(QualityWarning(
            f"Person identity: re-acquired {reacq_p} time(s) after a gap by taking the "
            "nearest candidate (identity not verified)."))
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
    from .cleanup import cleanup_positions, cleanup_series, limb_swap_groups, repair_label_swaps

    cl = cfg.get("cleanup", {})
    cleanup_on = cl.get("enabled", True)
    stats_2d = None
    conf_clean = None
    if cleanup_on:
        _stage("cleanup", 0.80)
        _clean_kw = dict(
            conf_gate=float(cl.get("conf_gate", 0.3)),
            gap_frames=int(cl.get("gap_frames", 8)),
            min_cutoff=float(cl.get("min_cutoff", 1.0)),
            beta=float(cl.get("beta", 0.05)),
            rescue_low_conf=bool(cl.get("rescue_low_conf", True)),
        )
        kp2d, conf_clean, stats_2d = cleanup_series(kp2d, conf, fps, **_clean_kw)
        if cl.get("label_swap_repair", True):
            # Whole-limb l/r label swaps at full confidence (DOOOOM f91-108):
            # the first-pass cleaned track stays on the correct side, so use
            # it as the reference to un-swap the raw track, apply the same
            # exchanges to the backend 3D track, then clean again so the
            # limbs follow their genuine motion instead of freezing.
            _groups = limb_swap_groups(list(cfg["skeleton"]["joints"]))
            _kp_r, _conf_r, _masks, _nswap = repair_label_swaps(
                raw_kp2d, raw_conf, kp2d, _groups,
                conf_gate=float(cl.get("conf_gate", 0.3)),
                ratio=float(cl.get("swap_ratio", 0.5)),
                min_improve_px=float(cl.get("swap_min_improve_px", 20.0)))
            if _nswap > 0:
                if had_3d:
                    for (_lj, _rj), _m in _masks.items():
                        if not _m.any():
                            continue
                        _tmp = pos3d[_m, _lj].copy()
                        pos3d[_m, _lj] = pos3d[_m, _rj]
                        pos3d[_m, _rj] = _tmp
                kp2d, conf_clean, stats_2d = cleanup_series(_kp_r, _conf_r, fps, **_clean_kw)
                stats_2d.label_swaps_repaired = int(_nswap)
                stats_2d.warnings.append(
                    f"cleanup: un-swapped left/right limb labels on {_nswap} frame(s)")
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
        lf_on = bool(lf_cfg.get("enabled", False)) or backend_name in ("rtmpose_lifter", "rtmw_lifter")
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
                        beta=float(cl.get("beta", 0.05)),
                        rescue_low_conf=bool(cl.get("rescue_low_conf", True)))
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
        # 3D backends: gap fill + One Euro.  Validity is the raw confidence
        # gate plus the 2D cleanup's rescued sub-gate points (their detector
        # 3D follows the rescued 2D track, e.g. DOOOOM legs f198-221);
        # label swaps are already un-swapped in pos3d above.  Using the full
        # cleaned mask here was tried and regressed the synthetic walk
        # (cubic-fill overshoot over outlier runs, 105 deg knee step), so
        # outlier/excursion frames keep their raw-gate validity as before.
        _stage("cleanup", 0.82)
        _gate = float(cl.get("conf_gate", 0.3))
        valid = conf >= _gate
        if conf_clean is not None:
            valid = valid | ((conf_clean > 0) & (conf < _gate))  # rescued points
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

    # ---- arm depth fusion (foreshortening + model z + hand size) -------
    df_cfg = (cfg.get("skeleton") or {}).get("depth_fusion") or {}
    if df_cfg.get("enabled", True):
        from .skeleton.depth_fusion import fuse_arm_depth

        pos3d, _df_rep = fuse_arm_depth(
            pos3d, kp2d, conf_clean if conf_clean is not None else conf,
            list(joints),
            bone_lengths=(cfg.get("calibration") or {}).get("bone_lengths_m"),
            weight=float(df_cfg.get("weight", 0.5)),
            max_delta_m=float(df_cfg.get("max_delta_m", 0.30)),
            switch_penalty=float(df_cfg.get("switch_penalty", 1.0)),
            min_conf=float(df_cfg.get("min_conf", 0.3)),
            smooth_win=int(df_cfg.get("smooth_win", 7)))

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
            _bwf_scale = np.array([fs[0] / max(info.out_width, 1), fs[1] / max(info.out_height, 1)])
            body_wrist_full = {s: body_wrist[s] * _bwf_scale for s in ("l", "r")}
            raw_hands, prop_report = propagate_hands(video, raw_hands, n_frames, cfg, fs, fps,
                                                     body_wrist_full)
            times.hands += time.perf_counter() - t_prop
        # orient the relaxed/fist fallback along each forearm (neutral palm)
        from .skeleton.wrist_fit import neutral_palm_normal
        relaxed_frames = {}
        tri_i = idx_body.get("thorax", idx_body.get("pelvis", 0))
        for _side in ("l", "r"):
            _wi, _ei, _si = (idx_body[f"{_side}_wrist"], idx_body[f"{_side}_elbow"],
                             idx_body[f"{_side}_shoulder"])
            _frames = np.tile(np.eye(3), (n_frames, 1, 1))
            for _t in range(n_frames):
                _u = pos3d[_t, _wi] - pos3d[_t, _ei]
                _nu = float(np.linalg.norm(_u))
                if _nu < 1e-9:
                    continue
                _u = _u / _nu
                _z = neutral_palm_normal(_u, _side, pos3d[_t, _ei] - pos3d[_t, _si],
                                         pos3d[_t, _wi], pos3d[_t, tri_i])
                _x = np.cross(_u, _z)
                _x = _x / max(float(np.linalg.norm(_x)), 1e-9)
                _frames[_t] = np.column_stack([_x, _u, _z])
            relaxed_frames[_side] = _frames
        hand_tracks = postprocess_hand(raw_hands, n_frames, cfg, fps,
                                       (info.out_width, info.out_height), fs, body_wrist,
                                       relaxed_frames=relaxed_frames)
        hand_report = dict(hand_tracks["report"])
        hand_report["propagation"] = prop_report
        trk = trackers.get("hands")
        if trk is not None:
            hand_report.update({
                "time_s": float(times.hands),
                "calls": int(trk.calls),
                "ms_per_crop": float(1000.0 * trk.time_s / max(trk.calls, 1)),
                "duplicate_dropped": int(trk.duplicate_dropped),
                "wrong_hand_rejected": int(getattr(trk, "wrong_hand_rejected", 0)),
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
        keypoints2d=kp2d, confidence=conf,
        positions3d=pos3d, warnings=warnings,
        detected=detected,
    )
    res.backend = "rtmpose-s" if used_fallback else backend.name
    if need_lift and res_lifter is not None:
        res.backend = backend.name + "+" + str(res_lifter.get("lifter", ""))
        res.lifter_report = res_lifter
    res.video = str(video)
    res.cleanup_stats = stats_2d
    res.raw_keypoints2d = raw_kp2d
    res.raw_confidence = raw_conf
    res.confidence_cleaned = conf_clean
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
    res.person_report = person_report
    res.root_cam = np.stack(root_cam).astype(np.float64) if root_cam else None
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
    if (rm_mode == "approx" and cfg.get("output", {}).get("root_motion", True)
            and rm_cfg.get("use_model_root", True)
            and getattr(result, "root_cam", None) is not None):
        # Backend regressed the root translation itself (InstantHMR
        # cam_trans): steadier than the 2D-scale approximation, which
        # wandered metres in depth when legs were occluded (Annabelle).
        from .rootmotion import model_root_path
        _mr = model_root_path(
            result.root_cam, result.fps,
            world_axes=tuple(skel_cfg.get("world_axes", (0, -1, -2))),
            max_speed_ms=float(rm_cfg.get("max_speed_ms", 3.0)))
        if _mr is not None:
            root_path = _mr.path
            result.root_motion = _mr.report
    if root_path is None and rm_mode == "approx" and cfg.get("output", {}).get("root_motion", True):
        # 2D hips + apparent body scale -> approximate root X/Z path
        joints = list(skel_cfg["joints"])
        idx = {n: i for i, n in enumerate(joints)}
        _parents = skel_cfg.get("parents", {})
        _bp = [joints.index(_parents[j]) if _parents.get(j) not in (None, -1) else -1
               for j in joints]
        rm = estimate_root_motion(
            result.keypoints2d, result.confidence, result.width, result.height,
            result.fps, idx, detected=result.detected,
            fov_deg=float(rm_cfg.get("fov_deg", 60.0)),
            body_height_m=float(rm_cfg.get("body_height_m", 1.7)),
            smooth_min_cutoff=float(rm_cfg.get("smooth_min_cutoff", 0.4)),
            smooth_beta=float(rm_cfg.get("smooth_beta", 0.01)),
            camera_motion_warn=float(rm_cfg.get("camera_motion_warn", 0.12)),
            world_axes=tuple(skel_cfg.get("world_axes", (0, -1, -2))),
            bone_parents=_bp,
            scale_min_valid_frac=float(rm_cfg.get("scale_min_valid_frac", 0.6)),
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
                                     float(sf_cfg.get("twist_plane_hi", 0.4))),
                        symmetrize=sf_cfg.get("symmetrize"),
                        bone_lengths=(cfg.get("calibration") or {}).get("bone_lengths_m"))
    # M4 refit passes: the rotation fit + smoothing reintroduce foot
    # slide and floor penetration that the target-space anti-skate lock
    # had removed (the lock is exact in target space, the exported BVH
    # is not).  Re-run M4 on the fitted WORLD positions (root motion
    # included, so plants are judged in world space) and refit; the
    # refit targets are already skeleton-consistent, so this mostly
    # re-locks the feet and re-grounds the floor.  Fit fidelity is kept
    # from the first fit: a refit's error against its own input would
    # read ~0 and is not comparable.
    refit_passes = int(m4_cfg.get("refit_passes", 0)) if m4_cfg.get("enabled", True) else 0
    if refit_passes > 0 and len(fit.positions):
        from .m4 import apply_m4

        first_error, first_per_joint = fit.fit_error_cm, fit.per_joint_cm
        first_stretch = fit.stretch_ratio
        first_cleanup, first_smooth = fit.cleanup, fit.smooth
        for _ in range(refit_passes):
            p_refit, rep_refit = apply_m4(fit.positions, cfg, skel, result.fps)
            if not rep_refit.get("enabled"):
                break
            root_refit = p_refit[:, 0].copy()
            fit = fit_rotations(p_refit - root_refit[:, None, :], skel,
                                world_axes=(0, 1, 2), fps=result.fps,
                                cleanup=cleanup, smooth=smooth,
                                root_translation=root_refit,
                                twist_plane=(float(sf_cfg.get("twist_plane_lo", 0.1)),
                                             float(sf_cfg.get("twist_plane_hi", 0.4))),
                                symmetrize=sf_cfg.get("symmetrize"),
                                bone_lengths=(cfg.get("calibration") or {}).get("bone_lengths_m"))
            result.m4 = dict(result.m4 or {})
            result.m4["refit"] = rep_refit
        fit.fit_error_cm = first_error
        fit.per_joint_cm = first_per_joint
        fit.stretch_ratio = first_stretch
        fit.cleanup = first_cleanup
        fit.smooth = first_smooth
    # Final ground shift: the fit + rotation smoothing sink the exported
    # feet 1-3 cm below the M4 floor (InstantHMR systematically lower
    # than MediaPipe: DOOOOM floor p1 -2.1 vs -0.6 cm).  Shift the whole
    # export up so the lowest-foot percentile sits exactly at Y = 0.
    _gs_max = float((m4_cfg.get("ground") or {}).get("final_shift_max_m", 0.0)) \
        if m4_cfg.get("enabled", True) else 0.0
    if _gs_max > 0 and len(fit.positions):
        _joints = list(skel_cfg["joints"])
        _feet = [_joints.index(n) for n in ("l_heel", "l_toe", "r_heel", "r_toe")
                 if n in _joints]
        if _feet:
            _pct = float((m4_cfg.get("ground") or {}).get("floor_percentile", 1.0))
            _low = float(np.percentile(fit.positions[:, _feet, 1].min(axis=1), _pct))
            _shift = float(np.clip(-_low, 0.0, _gs_max))
            if _shift > 0:
                fit.positions = fit.positions.copy()
                fit.positions[:, :, 1] += _shift
                if fit.root_translation is not None:
                    fit.root_translation = fit.root_translation.copy()
                    fit.root_translation[:, 1] += _shift
                result.m4 = dict(result.m4 or {})
                result.m4["final_ground_shift_m"] = _shift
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
    if fit.hand_report.get("joints"):  # hands fit (tracked or relaxed fingers)
        write_names = fit.hand_report["joints"]
        write_parents = fit.hand_report["parents"]
    gcfg = out.get("gltf") or {}
    export_opts = {
        "bvh": True,
        "glb": bool(gcfg.get("enabled", False)),
        "retarget_map": bool(gcfg.get("retarget_maps", True)),
        "rest_pose": str((out.get("bvh") or {}).get("rest_pose", "tpose")).lower(),
        "include_fingers": True,
        "root_motion": bool(out.get("root_motion", True)),
        "scale": float(out.get("scale", 1.0)),
        "axis_convention": str(out.get("axis_convention", "Y-up")),
        "base_name": None,
        "max_step_deg": float(smooth_cfg.get("max_step_deg", 59.0)),
        "cluster_degenerate_frac": float(
            smooth_cfg.get("cluster_degenerate_frac", 0.35)),
        "final_ground_shift_max_m": float(
            (m4_cfg.get("ground") or {}).get("final_shift_max_m", 0.0))
        if m4_cfg.get("enabled", True) else 0.0,
    }
    exp_cfg = cfg.get("export") or {}
    export_opts.update({k: v for k, v in exp_cfg.items()
                        if k in export_opts and k != "glb"})
    # glTF can be requested by the config export block or by output.gltf.enabled
    # (the `run --gltf` flag sets the latter); either one enables it
    export_opts["glb"] = bool(gcfg.get("enabled", False) or exp_cfg.get("glb", False))
    if not (export_opts["bvh"] or export_opts["glb"]):
        export_opts["bvh"] = True
    report = write_export(result, fit, write_names, write_parents, skel.channels,
                          Path(out_path), export_opts,
                          fps=out.get("fps") or result.fps)
    # Surface limb flips in the exported animation: a true local rotation
    # step above the configured limit means the step cap was bypassed
    # downstream (derived ankle/heel joints, M4, hand/head fit) or the
    # tracked person changed.  Measured: clean clips max 8-38 deg/frame,
    # feet-cropped/occluded clips 87-176 deg with NO warning before this.
    bvh_files = [f["path"] for f in (report or {}).get("files", [])
                 if f.get("kind") == "bvh"]
    if bvh_files:
        from .export.bvh import parse_bvh, rotation_steps_per_joint

        d = parse_bvh(str(bvh_files[0]))
        per_joint = rotation_steps_per_joint(d)
        if per_joint.size:
            limit = float(smooth_cfg.get("rotation_limit_deg", 60.0))
            worst_t, worst_j = np.unravel_index(np.argmax(per_joint), per_joint.shape)
            n_over = int((per_joint.max(axis=1) > limit).sum())
            result.rotation_report = {
                "max_step_deg": float(per_joint[worst_t, worst_j]),
                "worst_frame": int(worst_t),
                "worst_joint": d["names"][int(worst_j)],
                "frames_over_limit": n_over,
                "limit_deg": limit,
            }
            if n_over:
                result.warnings.append(QualityWarning(
                    f"Limb flip suspected: {d['names'][int(worst_j)]} rotates "
                    f"{per_joint[worst_t, worst_j]:.0f} deg in one frame "
                    f"(frame {int(worst_t)}; {n_over} frame(s) over the "
                    f"{limit:.0f} deg limit). Check the preview around that "
                    f"frame - feet/legs may be cropped, occluded or swapped.",
                    category="rotation"))
    if stage:
        stage("export", 1.0)
    return Path(out_path)


def write_export(result: RunResult, fit, names: list[str], parents: list[int],
                 channels: str, out_path: str | Path, opts: dict | None = None,
                 fps: float | None = None, verify: bool = True) -> dict:
    """Write the selected export files next to out_path (the BVH path name is
    kept; base_name only changes the stem of the .glb / .retarget.json /
    files when it differs).  opts keys: bvh, glb, retarget_map (bool), rest_pose
    ('tpose' | 'frame0'), include_fingers (bool: False = 24-joint skeleton
    without the finger joints), root_motion (bool), scale (m per unit: 1.0 m,
    0.01 cm), axis_convention ('Y-up' | 'Z-up'), base_name (str | None).

    The fitter's internal own-rotation rotations are converted to the
    STANDARD BVH/glTF convention (a joint's rotation orients its children)
    with `mocap.export.rest.to_standard` for the chosen rest skeleton before
    writing, so the BVH and .glb carry the same standard skeleton that
    Blender imports upright with the correct poses.

    Returns a report: files [{path, kind, bytes, frames}], rest_pose report
    (convention, posed_fk_max_abs_m = parsed-file standard FK round trip,
    standard_vs_fit_mean_m / max_m = standard vs fitter internal positions),
    gltf report, readback {bvh: {...}, glb: {...}} (independent FK check of
    the written BVH, and verify_glb of the written .glb against it).
    result.gltf_report / result.rest_pose_report / result.export_report
    are set."""
    from .export.bvh import fk_from_parsed, fk_standard, parse_bvh, write_bvh
    from .export.rest import internal_positions, to_standard, tpose_offsets
    from .skeleton.hand_model import default_hand_local

    opt = {"bvh": True, "glb": False, "retarget_map": True, "rest_pose": "tpose",
           "include_fingers": True, "root_motion": True, "scale": 1.0,
           "axis_convention": "Y-up", "base_name": None,
           "max_step_deg": 59.0, "cluster_degenerate_frac": 0.35,
           "final_ground_shift_max_m": 0.05}
    opt.update(opts or {})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = [str(n) for n in names]
    parents = [int(p) for p in parents]
    # A hands fit is wider than the 24-joint body skeleton; if the caller
    # passed body names for a finger fit, use the fit's own joint list
    # (hands are on by default, so this is the common GUI export path).
    hr = getattr(fit, "hand_report", None) or {}
    if len(np.asarray(fit.offsets)) != len(names) and hr.get("joints") \
            and len(hr["joints"]) == len(np.asarray(fit.offsets)):
        names = [str(n) for n in hr["joints"]]
        parents = [int(p) for p in hr["parents"]]
    fps_use = float(fps if fps is not None else 30.0)
    if not opt["include_fingers"] and len(names) > 24:
        # drop the 40 finger joints (a finger joint's parent may be another
        # finger joint).  The extended skeleton = 24 body joints + hand_l +
        # hand_r + 40 finger joints (64), so the kept set is 24 + 2 = 26
        # joints; the two hand joints stay.
        _fingers = ("thumb", "index", "middle", "ring", "pinky")
        keep = [i for i, n in enumerate(names)
                if not (len(n.split("_")) == 3 and n.split("_")[0] in ("l", "r")
                        and n.split("_")[1] in _fingers)]
        if len(keep) != len(names):
            remap = {old: new for new, old in enumerate(keep)}
            names2 = [names[i] for i in keep]
            parents2 = [remap.get(parents[i], -1) if parents[i] in remap else -1 for i in keep]
            offsets = np.asarray(fit.offsets, dtype=np.float64)[keep]
            euler = np.asarray(fit.euler, dtype=np.float64)[:, keep]
        else:
            names2, parents2, offsets, euler = names, parents, np.asarray(fit.offsets, float), np.asarray(fit.euler, float)
    else:
        names2, parents2 = names, parents
        offsets = np.asarray(fit.offsets, dtype=np.float64)
        euler = np.asarray(fit.euler, dtype=np.float64)
    J = len(names2)
    T = int(euler.shape[0])
    root_tr = None if fit.root_translation is None else np.asarray(fit.root_translation, dtype=np.float64)
    rest_pose = str(opt["rest_pose"]).lower()
    rest_rep = {"rest_pose": rest_pose, "joints": int(J),
                "convention": "standard_bvh"}
    if rest_pose not in ("tpose", "frame0"):
        raise ValueError(f"unknown output.bvh.rest_pose '{rest_pose}' (tpose | frame0)")
    if rest_pose == "tpose":
        # finger joints: keep the subject's tracked hand geometry (the
        # canonical rest hand from the hand fit) in the T-pose hand frame
        sides = (getattr(fit, "hand_report", None) or {}).get("sides") or {}

        def _hand_fn(side: str):
            rl = (sides.get(side) or {}).get("rest_landmarks_local_m")
            if rl is not None:
                arr = np.asarray(rl, dtype=np.float64)
                if arr.shape == (21, 3) and np.isfinite(arr).all():
                    return arr
            return default_hand_local(side, 0.0)

        w_offsets = tpose_offsets(offsets, names2, parents2, hand_fn=_hand_fn)
        rest_rep["bone_lengths_unchanged"] = bool(
            np.allclose(np.linalg.norm(w_offsets, axis=1), np.linalg.norm(offsets, axis=1), atol=1e-9))
    else:
        # frame0 rest: the fit's own frame-0-direction offsets are the rest
        # skeleton (still re-expressed in the standard convention)
        w_offsets = offsets
        rest_rep["bone_lengths_unchanged"] = True
    # re-express the fitter's internal rotations in the STANDARD BVH / glTF
    # convention (a joint's rotation orients its children) for this rest
    # skeleton; the rigid-skeleton restriction changes the posed positions
    # slightly (see rest.to_standard) - report how much
    w_euler = to_standard(euler, offsets, w_offsets, parents2, names2, channels,
                          max_step_deg=opt.get("max_step_deg", 59.0),
                          cluster_degenerate_frac=float(
                              opt.get("cluster_degenerate_frac", 0.35)))
    if not opt["root_motion"]:
        root_tr = np.zeros((T, 3)) if root_tr is not None else None
    p_internal = internal_positions(euler, offsets, parents2, root_tr, channels)
    p_std = fk_standard(w_offsets, w_euler, parents2, root_tr, channels)
    # Final ground shift on the EXPORTED (standard-FK) positions: the
    # standard conversion sinks feet 1-3 cm below the M4 floor even when
    # fit positions are grounded (DOOOOM InstantHMR floor p1 -2.1 cm).
    _gs = float(opt.get("final_ground_shift_max_m", 0.0) or 0.0)
    if _gs > 0 and opt["root_motion"] and root_tr is not None and len(p_std):
        _feet = [names2.index(n) for n in ("l_heel", "l_toe", "r_heel", "r_toe")
                 if n in names2]
        if _feet:
            _low = float(np.percentile(p_std[:, _feet, 1].min(axis=1), 1.0))
            _shift = float(np.clip(-_low, 0.0, _gs))
            if _shift > 0:
                root_tr = root_tr.copy(); root_tr[:, 1] += _shift
                p_std = p_std.copy(); p_std[:, :, 1] += _shift
                rest_rep["final_ground_shift_m"] = _shift
    if T > 0:
        dev = np.linalg.norm(p_std - p_internal, axis=2)
        rest_rep["standard_vs_fit_mean_m"] = float(dev.mean())
        rest_rep["standard_vs_fit_max_m"] = float(dev.max())
    files: list[dict] = []
    base = Path(opt["base_name"]).name if opt.get("base_name") else out_path.stem
    if base in ("", ".", ".."):
        base = out_path.stem
    stem_dir = out_path.parent

    def _rec(p: Path, kind: str) -> dict:
        rec = {"path": str(p), "kind": kind, "name": p.name,
               "bytes": int(p.stat().st_size) if p.exists() else 0, "frames": T}
        files.append(rec)
        return rec

    bvh_path = out_path
    glb_path = out_path.with_name(base + ".glb")
    rt_path = out_path.with_name(base + ".retarget.json")
    if opt["bvh"]:
        write_bvh(
            str(bvh_path), w_offsets, w_euler, parents2, names2,
            fps=fps_use, root_translation=root_tr,
            scale=float(opt["scale"]), channels=channels,
            root_motion=bool(opt["root_motion"]),
            axis_convention=str(opt["axis_convention"]),
        )
        _rec(bvh_path, "bvh")
        # read the new file back: its standard FK must reproduce the expected
        # standard positions (before the axis rotation / unit scale); the
        # deviation from the internal fit positions is reported above
        d_new = parse_bvh(str(bvh_path))
        p_new = fk_from_parsed(d_new)
        _scale = float(opt["scale"])
        _exp = p_std.copy()
        if str(opt["axis_convention"]).upper() == "Z-UP":
            R_up = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
            _exp = _exp @ R_up.T
        _exp = _exp * _scale
        # the BVH writer emits joints in depth-first order (children before
        # the next sibling), so a parsed file's joint order can differ from
        # the index order of names2; match by joint name
        p_names = list(d_new.get("names", []))
        if p_names and len(p_names) == J and p_new.shape == _exp.shape:
            idx_p = [p_names.index(n) for n in names2]
            p_new = p_new[:, idx_p]
        rest_rep["posed_fk_max_abs_m"] = (float(np.abs(p_new - _exp).max())
                                           if p_new.shape == _exp.shape else float("inf"))
    face_path = None
    if result.face_report and result.face_report.get("files"):
        fj = result.face_report["files"].get("json") if isinstance(result.face_report["files"], dict) else None
        if fj and Path(fj).is_file():
            face_path = Path(fj)
    glb_rep: dict = {}
    if opt["glb"] or opt["retarget_map"]:
        from .retarget import write_retarget_maps
        if opt["retarget_map"]:
            write_retarget_maps(rt_path, names2)
            _rec(rt_path, "retarget_map")
    if opt["glb"]:
        from .export.gltf import verify_glb, write_gltf

        ft = result.face_tracks if (result.face_tracks is not None) else None
        glb_rep = write_gltf(
            fit, names2, parents2, glb_path, fps=fps_use, face_tracks=ft,
            channels=channels, offsets=w_offsets, euler=w_euler,
            root_translation=root_tr, scale=float(opt["scale"]),
            axis_convention=str(opt["axis_convention"]))
        if opt["retarget_map"]:
            glb_rep["retarget_map"] = str(rt_path)
        _rec(glb_path, "gltf")
        result.gltf_report = glb_rep
    readback: dict = {}
    if verify:
        if opt["bvh"]:
            # read the BVH back: a second, self-contained parser + FK, whose
            # posed positions are compared with our own parser's FK
            try:
                from .export.bvh import parse_bvh as _parse_bvh
                from .export.independent_fk import fk_independent_tokens, parse_independent

                d_ind = parse_independent(bvh_path)
                fk_ind = fk_independent_tokens(d_ind)
                pos_ind = fk_ind["positions"]
                d_own = _parse_bvh(str(bvh_path))
                pos_own = fk_from_parsed(d_own)
                ind_names = list(d_ind["names"])
                own_names = list(d_own["names"])
                common = [n for n in ind_names if n in own_names]
                n_cmp = min(pos_ind.shape[0], pos_own.shape[0])
                a = pos_ind[:n_cmp][:, [ind_names.index(c) for c in common]]
                b = pos_own[:n_cmp][:, [own_names.index(c) for c in common]]
                diff = np.abs(a - b).max(axis=2)
                ext = None
                if "l_elbow" in ind_names and "r_elbow" in ind_names:
                    i1 = ind_names.index("l_elbow")
                    i2 = ind_names.index("r_elbow")
                    ext = {"l_elbow_x": round(float(a[0, common.index("l_elbow"), 0] - a[0, common.index("l_shoulder"), 0]), 4)
                           if "l_shoulder" in common else None,
                           "r_elbow_x": round(float(a[0, common.index("r_elbow"), 0] - a[0, common.index("r_shoulder"), 0]), 4)
                           if "r_shoulder" in common else None}
                rest = {}
                if "l_elbow" in ind_names and "r_elbow" in ind_names and "l_shoulder" in ind_names:
                    li, ri = ind_names.index("l_elbow"), ind_names.index("r_elbow")
                    ls, rs = ind_names.index("l_shoulder"), ind_names.index("r_shoulder")
                    # rest offsets accumulated (identity rotations)
                    off = np.asarray(d_ind["offsets"], dtype=np.float64) if "offsets" in d_ind else None
                    if off is not None:
                        par = d_ind["parents"]
                        rp = np.zeros((len(ind_names), 3))
                        for j in range(len(ind_names)):
                            rp[j] = off[j] if par[j] < 0 else rp[par[j]] + off[j]
                        lx = float(rp[li, 0] - rp[ls, 0])
                        rx = float(rp[ri, 0] - rp[rs, 0])
                        rest = {"l_elbow_x": round(lx, 4), "r_elbow_x": round(rx, 4),
                                "mirror_ok": bool(lx > 0 and rx < 0),
                                "arms_horizontal": bool(abs((rp[li, 1] - rp[ls, 1])) < 1e-3 * 1.0
                                                          and abs(rp[ri, 1] - rp[rs, 1]) < 1e-3),
                                "scale_from_root_offset": None}
                readback["bvh"] = {
                    "ok": bool(len(common) == len(ind_names) == len(own_names) and float(diff.max()) < 1e-5),
                    "joints": len(ind_names), "frames": int(d_ind["n_frames"]),
                    "rot_order": "".join(c[0].upper() for c in d_ind["channels"][0] if c.endswith("rotation")),
                    "independent_vs_own_fk_max_m": float(diff.max()),
                    "joints_compared": len(common), "frames_compared": int(n_cmp),
                    "rest_state": rest, "frame0_elbow_x": ext,
                    "own_parser_frames": int(d_own["n_frames"]),
                }
            except Exception as exc:  # noqa: BLE001
                readback["bvh"] = {"ok": False, "error": str(exc)}
        if opt["glb"]:
            try:
                vr = verify_glb(glb_path, bvh_path if opt["bvh"] else None,
                                face_path if face_path is not None else None)
                pe = vr.get("position_error_mm")
                # without a BVH there is nothing to compare against: a
                # glTF-only export is 'ok' when the file parses and has the
                # expected joint/frame count
                # (the .glb may carry the placeholder head node, so J + 1 nodes)
                rb_ok = (bool(pe) and float(pe.get("max", 0.0)) < 0.05) if opt["bvh"] \
                    else bool(vr.get("n_nodes") in (J, J + 1) and vr.get("n_frames") == T)
                readback["glb"] = {
                    "ok": rb_ok,
                    "fps": vr.get("fps"), "n_nodes": vr.get("n_nodes"),
                    "n_frames": vr.get("n_frames"),
                    "n_animation_channels": vr.get("n_animation_channels"),
                    "n_morph_targets": vr.get("n_morph_targets"),
                    "bvh_joints": vr.get("bvh_joints"),
                    "frames_compared": vr.get("frames_compared"),
                    "position_error_mm": pe,
                    "rotation_error_deg": vr.get("rotation_error_deg"),
                    "compared_with_bvh": bool(opt["bvh"]),
                    "face_weight_error": vr.get("face_weight_error"),
                }
            except Exception as exc:  # noqa: BLE001
                readback["glb"] = {"ok": False, "error": str(exc)}
    rep = {"files": files, "rest_pose": rest_rep, "gltf": glb_rep,
           "readback": readback, "options": dict(opt), "joints": int(J), "frames": int(T)}
    result.rest_pose_report = rest_rep
    result.export_report = rep
    return rep

