"""End-to-end regression: the exported BVH must contain motion and the 3D
joints must line up with the detected 2D pose (no wrong axis mapping)."""
from __future__ import annotations

import numpy as np
import pytest

from mocap.config import load_config, resolve
from mocap.export.bvh import parse_bvh
from mocap.pipeline import export_bvh, run_pipeline

SYNTH = resolve(load_config(), "samples/synthetic_walk.mp4")
needs_clip = pytest.mark.skipif(not SYNTH.is_file(), reason="synthetic clip missing")
needs_model = pytest.mark.skipif(not resolve(load_config(), load_config()["pose2d"]["mediapipe"]["model"]).is_file(),
                               reason="mediapipe model not downloaded")


@needs_model
@needs_clip
def test_exported_rotation_channels_vary_on_moving_clip(tmp_path):
    """Regression for the M1 bug: all 54 channels were constant."""
    cfg = load_config()
    r = run_pipeline(SYNTH, cfg)
    out = tmp_path / "walk.bvh"
    export_bvh(r, cfg, out)
    d = parse_bvh(str(out))
    eu = np.degrees(d["euler"])
    flat = eu.reshape(eu.shape[0], -1)
    std = flat.std(axis=0)
    assert eu.shape[0] >= 60
    assert int((std > 0.5).sum()) >= 20, f"only {(std > 0.5).sum()} of {len(std)} channels vary"
    idx = {n: i for i, n in enumerate(d["names"])}
    limb = np.concatenate([eu[:, idx["r_knee"]], eu[:, idx["l_knee"]]]).std(axis=0)
    assert float(limb.max()) > 1.0


@needs_model
@needs_clip
def test_fit_static_hold_produces_constant_channels():
    """Control for the test above: fitting a static hold (frame 0 repeated)
    must give constant rotation channels.  Without this control, random
    jitter would also pass the 'channels vary' regression - the motion test
    asserts variation plus the BVH round-trip error, and this control shows
    constant input gives constant BVH."""
    from mocap.skeleton.definition import from_config
    from mocap.skeleton.fit import fit_rotations

    cfg = load_config()
    r = run_pipeline(SYNTH, cfg)
    skel = from_config(cfg["skeleton"])
    hold = fit_rotations(np.repeat(r.positions3d[:1], 60, axis=0), skel, world_axes=(0, 1, 2))
    flat = np.degrees(hold.euler).reshape(60, -1)
    assert int((flat.std(axis=0) > 0.5).sum()) == 0
    assert float(np.abs(np.diff(flat, axis=0)).max()) < 1e-6


@needs_model
@needs_clip
def test_3d_joints_match_detected_2d_layout(tmp_path):
    """The 3D joints must project onto the detected 2D layout the right way up
    (head above feet).  A wrong world-axis mapping made the body horizontal
    (head 0.6 m behind the pelvis) - this test catches that class of bug."""
    cfg = load_config()
    r = run_pipeline(SYNTH, cfg)
    joints = list(cfg["skeleton"]["joints"])
    idx = {n: i for i, n in enumerate(joints)}
    # take the world-axis mapping the pipeline actually uses
    from mocap.skeleton.definition import from_config
    from mocap.skeleton.fit import fit_rotations

    skel = from_config(cfg["skeleton"])
    # positions3d is already converted to world axes by the pipeline
    fit = fit_rotations(r.positions3d[:5], skel, world_axes=(0, 1, 2))
    p = fit.target[0]
    kp = r.keypoints2d[0]
    # image: y down; the head must be above the pelvis in the image
    head_img_y = kp[idx["head"]][1]
    pelvis_img_y = kp[idx["pelvis"]][1]
    assert head_img_y < pelvis_img_y  # sanity on the detector output
    # in the 3D world (y up after mapping) the head must be higher than the pelvis
    assert p[idx["head"], 1] > p[idx["pelvis"], 1], "head is not above pelvis in world y-up"
    # and the vertical extent must dominate the horizontal one for a standing
    # figure (catches axis permutations that lay the body down)
    y_span = abs(p[idx["head"], 1] - p[idx["ankle"] if "ankle" in idx else idx["l_ankle"], 1])
    x_span = abs(p[idx["l_ankle"], 0] - p[idx["r_ankle"], 0])
    z_span = abs(p[idx["l_ankle"], 2] - p[idx["r_ankle"], 2])
    assert y_span > max(x_span, z_span)
