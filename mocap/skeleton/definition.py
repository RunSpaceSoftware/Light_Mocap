"""Joint hierarchy model shared by fitting, BVH export and preview."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SkeletonDef:
    name: str
    joints: tuple[str, ...]
    parents: tuple[int, ...]     # joint -> parent index, -1 for root
    channels: str = "ZXY"        # Euler order declared in the BVH header

    def __post_init__(self):
        if self.parents[0] != -1 or any(p >= j for j, p in enumerate(self.parents)):
            raise ValueError("joints must be listed before their parents, root first")
        if sorted(self.channels) != ["X", "Y", "Z"]:
            raise ValueError(f"channels must be a permutation of XYZ, got {self.channels!r}")

    @property
    def n(self) -> int:
        return len(self.joints)

    def index(self, name: str) -> int:
        return self.joints.index(name)

    def children(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in self.joints]
        for j, p in enumerate(self.parents):
            if p >= 0:
                out[p].append(j)
        return out

    def parents_array(self) -> np.ndarray:
        return np.asarray(self.parents, dtype=np.int64)


def from_config(skeleton: dict) -> SkeletonDef:
    joints = tuple(skeleton["joints"])
    parents = tuple(joints.index(skeleton["parents"][j]) if skeleton["parents"][j] != -1 else -1
                    for j in joints)
    return SkeletonDef(skeleton.get("name", "skeleton"), joints, parents,
                       skeleton.get("channels", "ZXY"))
