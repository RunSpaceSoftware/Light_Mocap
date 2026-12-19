"""Round-trip: fitted BVH on disk -> parse -> own FK -> compare to source."""
from __future__ import annotations

import numpy as np
import pytest

from mocap.config import load_config
from mocap.export.bvh import parse_bvh, write_bvh
from mocap.skeleton.definition import from_config
from mocap.skeleton.fit import fit_rotations
from mocap.skeleton.rotations import euler_to_matrix
from tests.test_fit import _animated


def _fk_from_parse(d: dict) -> np.ndarray:
    """FK from a parsed BVH (convention of this project's writer/reader): a
    joint's own world rotation carries its children's offsets,
    pos[j] = pos[par] + rot[j] @ offset[j]."""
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
                out[t, j] = d["root"][t]
            else:
                rot[j] = rot[par] @ local
                out[t, j] = out[t, par] + rot[j] @ off[j]
    return out


def test_bvh_roundtrip_error_is_measured_in_cm(tmp_path):
    skel = from_config(load_config()["skeleton"])
    tgt = _animated(skel)
    fit = fit_rotations(tgt, skel)
    path = tmp_path / "motion.bvh"
    write_bvh(str(path), fit.offsets, fit.euler, skel.parents, skel.joints, 30.0,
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
    tgt_ordered = tgt[:, perm, :]
    # the exported root translation is the measured root path, so FK should
    # match the source targets in world coordinates
    err_cm = np.linalg.norm(fk - tgt_ordered, axis=2) * 100.0
    mean_cm = float(err_cm.mean())
    assert mean_cm < 1e-3, f"mean FK round-trip error {mean_cm:.4f} cm"
    # rest offsets in the file equal the fitted rest offsets (no stretch)
    assert np.allclose(d["offsets"], fit.offsets[perm], atol=1e-6)


def test_bvh_roundtrip_with_root_motion_false(tmp_path):
    """Without root translation the FK matches the targets root-centred."""
    skel = from_config(load_config()["skeleton"])
    tgt = _animated(skel) - _animated(skel)[:, :1, :]
    fit = fit_rotations(tgt, skel)
    path = tmp_path / "m.bvh"
    write_bvh(str(path), fit.offsets, fit.euler, skel.parents, skel.joints, 30.0,
              root_translation=fit.root_translation, channels=skel.channels, root_motion=False)
    d = parse_bvh(str(path))
    assert np.allclose(d["root"], 0.0)
    idx = {n: i for i, n in enumerate(skel.joints)}
    perm = [idx[n] for n in d["names"]]
    fk = _fk_from_parse(d)
    err_cm = np.linalg.norm(fk - tgt[:, perm, :], axis=2) * 100.0
    assert float(err_cm.mean()) < 1e-3
