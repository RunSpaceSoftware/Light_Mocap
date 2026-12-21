"""Round-trip: fitted motion -> standard BVH on disk -> parse -> standard FK."""
from __future__ import annotations

import numpy as np
import pytest

from mocap.config import load_config
from mocap.export.bvh import fk_from_parsed, fk_standard, parse_bvh, write_bvh
from mocap.export.rest import internal_positions, to_standard
from mocap.skeleton.definition import from_config
from mocap.skeleton.fit import fit_rotations
from mocap.skeleton.rotations import euler_to_matrix
from tests.test_fit import _animated


def _fk_from_parse(d: dict) -> np.ndarray:
    """Independent standard-BVH FK from a parsed BVH: a joint's rotation
    orients its children, pos[j] = pos[par] + rot[par] @ offset[j]."""
    eu = d["euler"]
    rot_order = d["rot_order"]
    off = d["offsets"]
    parents = d["parents"]
    n = len(parents)
    T = eu.shape[0]
    out = np.zeros((T, n, 3))
    for t in range(T):
        rot = np.zeros((n, 3, 3))
        for j in range(n):
            par = parents[j]
            local = euler_to_matrix(eu[t, j], rot_order)
            if par < 0:
                rot[j] = local
                out[t, j] = d["root"][t] + off[j]
            else:
                rot[j] = rot[par] @ local
                out[t, j] = out[t, par] + rot[par] @ off[j]
    return out


def test_bvh_roundtrip_error_is_measured_in_cm(tmp_path):
    skel = from_config(load_config()["skeleton"])
    tgt = _animated(skel)
    fit = fit_rotations(tgt, skel)
    F = np.asarray(fit.offsets, dtype=np.float64)
    eu = to_standard(fit.euler, F, F, list(skel.parents), list(skel.joints), skel.channels)
    path = tmp_path / "motion.bvh"
    write_bvh(str(path), F, eu, skel.parents, skel.joints, 30.0,
              root_translation=fit.root_translation, channels=skel.channels)
    d = parse_bvh(str(path))
    # BVH writes the hierarchy depth-first, so the order differs from the flat
    # joint list; compare through that order.
    assert set(d["names"]) == set(skel.joints)
    assert d["rot_order"] == skel.channels
    # map parsed joints back to skeleton indices
    idx = {n: i for i, n in enumerate(skel.joints)}
    perm = [idx[n] for n in d["names"]]
    fk = _fk_from_parse(d)
    # the file's standard FK equals fk_from_parsed and fk_standard
    assert np.abs(fk - fk_from_parsed(d)).max() < 1e-6
    assert np.abs(fk - fk_standard(d["offsets"], d["euler"], list(d["parents"]),
                                   d["root"], d["rot_order"])).max() < 1e-6
    # frame0 rest export stays close to the fitter's own positions (measured
    # on this synthetic test motion: mean 1.03 cm, max 1.92 cm; the standard
    # rig's multi-child joints - root and thorax - take the best rigid
    # compromise between the fitter's independent sibling rotations)
    p_int = internal_positions(fit.euler, fit.offsets, list(skel.parents),
                               fit.root_translation, skel.channels)
    err_cm = np.linalg.norm(fk - p_int[:, perm], axis=2) * 100.0
    assert float(err_cm.mean()) < 1.5, f"mean FK deviation {err_cm.mean():.4f} cm"
    assert float(err_cm.max()) < 2.5, f"max FK deviation {err_cm.max():.4f} cm"
    # rest offsets in the file equal the fitted rest offsets (no stretch)
    assert np.allclose(d["offsets"], fit.offsets[perm], atol=1e-6)


def test_bvh_roundtrip_with_root_motion_false(tmp_path):
    """Without root translation the FK matches the fit root-centred."""
    skel = from_config(load_config()["skeleton"])
    root0 = _animated(skel)[:, :1, :]
    tgt = _animated(skel) - root0
    fit = fit_rotations(tgt, skel)
    F = np.asarray(fit.offsets, dtype=np.float64)
    eu = to_standard(fit.euler, F, F, list(skel.parents), list(skel.joints), skel.channels)
    path = tmp_path / "m.bvh"
    write_bvh(str(path), F, eu, skel.parents, skel.joints, 30.0,
              root_translation=fit.root_translation, channels=skel.channels, root_motion=False)
    d = parse_bvh(str(path))
    assert np.allclose(d["root"], 0.0)
    idx = {n: i for i, n in enumerate(skel.joints)}
    perm = [idx[n] for n in d["names"]]
    fk = _fk_from_parse(d)
    p_int = internal_positions(fit.euler, fit.offsets, list(skel.parents),
                               np.zeros_like(fit.root_translation), skel.channels)
    err_cm = np.linalg.norm(fk - p_int[:, perm], axis=2) * 100.0
    assert float(err_cm.mean()) < 1.5
    assert float(err_cm.max()) < 2.5


def test_standard_fk_matches_blender_formula():
    """Standard BVH FK: a joint's rotation orients its children's offsets,
    not its own incoming offset (the Blender BVH importer formula)."""
    names = ["root", "a", "b"]
    parents = [-1, 0, 1]
    offsets = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    # rotate the root +90 deg about X: its children (all descendants via a's
    # zero local rotation) swing from +Y to +Z
    eu = np.zeros((1, 3, 3))
    from mocap.skeleton.rotations import matrix_to_euler
    from mocap.calibrate import _rot

    eu[0, 0] = matrix_to_euler(_rot("X", 90.0), "ZXY")
    P = fk_standard(offsets, eu, parents, np.zeros((1, 3)), "ZXY")
    assert np.allclose(P[0, 0], [0, 0, 0], atol=1e-12)
    assert np.allclose(P[0, 1], [0, 0, 1], atol=1e-12)
    assert np.allclose(P[0, 2], [0, 0, 2], atol=1e-12)
    # a local rotation of the leaf b does NOT move b itself (only its own
    # children would move); a local rotation of a orients the a->b bone
    eu2 = eu.copy()
    eu2[0, 2] = matrix_to_euler(_rot("X", 90.0), "ZXY")
    P2 = fk_standard(offsets, eu2, parents, np.zeros((1, 3)), "ZXY")
    assert np.abs(P2 - P).max() < 1e-12
    eu3 = eu.copy()
    eu3[0, 1] = matrix_to_euler(_rot("Z", 90.0), "ZXY")
    P3 = fk_standard(offsets, eu3, parents, np.zeros((1, 3)), "ZXY")
    # root X(90): a at (0,0,1); a Z(90) local rotates +Y by 90 about the
    # root-rotated Z (world -Y) -> b at a + (-1, 0, 0)
    assert np.allclose(P3[0, 1], [0, 0, 1], atol=1e-12)
    assert np.allclose(P3[0, 2], [-1, 0, 1], atol=1e-12)
