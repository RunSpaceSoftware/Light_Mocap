from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from mocap.config import load_config
from mocap.errors import MocapError
from mocap.export.bvh import write_bvh


def _skel():
    cfg = load_config()
    s = cfg["skeleton"]
    joints = s["joints"]
    parents = [joints.index(s["parents"][j]) if s["parents"][j] != -1 else -1 for j in joints]
    return joints, parents


def _offsets(joints, parents):
    off = np.zeros((len(joints), 3))
    for j in range(1, len(joints)):
        off[j] = [0.1, -0.2, 0.05]
    return off


def _parse(path):
    text = open(path, encoding="utf-8").read().splitlines()
    i = text.index("MOTION")
    hierarchy = text[:i]
    joints = [re.match(r"\s*(?:ROOT|JOINT)\s+(\S+)", l).group(1)
              for l in hierarchy if re.match(r"\s*(?:ROOT|JOINT)\s+", l)]
    channels = [int(l.split()[1]) for l in hierarchy if l.strip().startswith("CHANNELS")]
    n_frames = int(text[i + 1].split(":", 1)[1])
    rows = [[float(v) for v in l.split()] for l in text[i + 3 : i + 3 + n_frames]]
    return hierarchy, joints, channels, rows


def _root_xyz(rows, channels, t):
    return rows[t][:3]


def test_hierarchy_layout_and_frame_count(tmp_path):
    joints, parents = _skel()
    t = 5
    off = _offsets(joints, parents)
    eu = np.zeros((t, len(joints), 3))
    root = np.zeros((t, 3))
    root[:, 0] = np.arange(t) * 0.1
    out = tmp_path / "a.bvh"
    write_bvh(str(out), off, eu, parents, joints, fps=30, root_translation=root)
    hierarchy, names, channels, rows = _parse(out)
    assert set(names) == set(joints)              # written depth-first
    assert channels[0] == 6 and set(channels[1:]) == {3}
    assert len(rows) == t and all(len(r) == sum(channels) for r in rows)
    assert hierarchy[1].strip() == "ROOT pelvis"
    assert sum(1 for l in hierarchy if l.strip().startswith("JOINT ")) == len(joints) - 1
    # one End Site per leaf joint (pelvis has children)
    n_leaves = sum(1 for j in range(len(joints)) if j not in parents)
    assert sum(1 for l in hierarchy if l.strip() == "End Site") == n_leaves
    assert _root_xyz(rows, channels, 0) == pytest.approx([0, 0, 0])
    assert _root_xyz(rows, channels, 1) == pytest.approx([0.1, 0, 0])
    assert all(v == 0 for r in rows for v in r[3:])  # zero rotations stay zero


def test_rotation_channels_are_written_in_degrees(tmp_path):
    joints, parents = _skel()
    off = _offsets(joints, parents)
    eu = np.zeros((2, len(joints), 3))
    eu[1, 1] = [np.pi / 2, 0.0, 0.0]  # 90 degrees on the first channel (Z)
    out = tmp_path / "r.bvh"
    write_bvh(str(out), off, eu, parents, joints, fps=30)
    _, names, ch, rows = _parse(out)
    k = names.index(joints[1])
    start = 3 + 3 * k
    assert rows[1][start] == pytest.approx(90.0, abs=1e-4)
    assert rows[1][start + 1] == pytest.approx(0.0, abs=1e-4)


def test_scale_and_root_motion_off(tmp_path):
    joints, parents = _skel()
    off = _offsets(joints, parents)
    eu = np.zeros((3, len(joints), 3))
    root = np.zeros((3, 3))
    root[:, 0] = [0, 1, 2]
    out = tmp_path / "b.bvh"
    write_bvh(str(out), off, eu, parents, joints, fps=30, root_translation=root, scale=100, root_motion=False)
    _, _, ch, rows = _parse(out)
    assert _root_xyz(rows, ch, 2) == pytest.approx([0, 0, 0])
    out2 = tmp_path / "c.bvh"
    write_bvh(str(out2), off, eu, parents, joints, fps=30, root_translation=root, scale=100, root_motion=True)
    _, _, ch2, rows2 = _parse(out2)
    assert _root_xyz(rows2, ch2, 2) == pytest.approx([200, 0, 0])


def test_leaf_end_sites_have_nonzero_offsets(tmp_path):
    """Blender's BVH importer warns 'zero length node found' (and invents a
    tiny tail) when a leaf joint's End Site offset is zero; every written End
    Site must have a real offset."""
    joints, parents = _skel()
    off = _offsets(joints, parents)
    # zero incoming offsets on some leaves (e.g. a root-only skeleton)
    off[1:] = 0.0
    eu = np.zeros((2, len(joints), 3))
    out = tmp_path / "e.bvh"
    write_bvh(str(out), off, eu, parents, joints, fps=30)
    lines = Path(out).read_text(encoding="utf-8").splitlines()
    n_end = 0
    for i, line in enumerate(lines):
        if line.strip() == "End Site":
            n_end += 1
            off_line = next(l for l in lines[i:i + 5] if "OFFSET" in l)
            v = [float(x) for x in off_line.split()[1:]]
            assert float(np.linalg.norm(v)) > 0.01, v
    assert n_end > 0


def test_rejects_nan_and_bad_shapes(tmp_path):
    joints, parents = _skel()
    off = _offsets(joints, parents)
    eu = np.zeros((3, len(joints), 3))
    eu[1, 2, 0] = np.nan
    with pytest.raises(MocapError):
        write_bvh(str(tmp_path / "x.bvh"), off, eu, parents, joints, fps=30)
    with pytest.raises(MocapError):
        write_bvh(str(tmp_path / "y.bvh"), np.zeros((len(joints), 4)), np.zeros((3, len(joints), 3)),
                  parents, joints, fps=30)
    with pytest.raises(MocapError):
        write_bvh(str(tmp_path / "z.bvh"), off, np.zeros((3, len(joints), 2)), parents, joints, fps=30)


def test_rejects_parent_after_child(tmp_path):
    with pytest.raises(MocapError):
        write_bvh(str(tmp_path / "z.bvh"), np.zeros((3, 3)), np.zeros((2, 3, 3)),
                  [-1, 2, 1], ["a", "b", "c"], fps=30)
