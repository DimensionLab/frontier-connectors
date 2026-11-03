# SPDX-License-Identifier: Apache-2.0
"""Continuous roof deformation with fixed floor, hinge and mesh connectivity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoofDeformation:
    points: np.ndarray
    minimum_area_ratio: float
    minimum_normal_cosine: float
    maximum_displacement: float


def deform_hinged_roof(
    points: np.ndarray,
    faces: np.ndarray,
    *,
    hinge_x: float,
    rear_x: float,
    floor_z: float,
    roof_z: float,
    source_drop: float,
    target_drop: float,
    minimum_area_ratio: float = 0.05,
) -> RoofDeformation:
    """Scale height above a fixed floor under a linearly sloping roof.

    The undeformed roof is ``roof_z - source_drop * t``, where ``t`` grows from
    zero at the hinge to one at the rear. Replace its drop with ``target_drop``.
    X, Y, the floor and points before the hinge stay fixed. All lengths must use
    the same units. The caller owns the source profile and applicability evidence.

    Reject collapsed or locally reversed triangles. These checks do not certify
    global absence of self-intersections or suitability for a particular model.
    Input arrays are never modified; connectivity and field values are not resampled.
    """
    xyz = np.asarray(points, dtype=np.float64)
    tri = np.asarray(faces)
    values = [hinge_x, rear_x, floor_z, roof_z, source_drop, target_drop, minimum_area_ratio]
    if not np.isfinite(values).all() or not np.isfinite(xyz).all():
        raise ValueError("Geometry and deformation parameters must be finite")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError("points must be a nonempty (N, 3) array")
    if tri.ndim != 2 or tri.shape[1] != 3 or not len(tri) or tri.dtype.kind not in "iu":
        raise ValueError("faces must be a nonempty integer (N, 3) array")
    if tri.min() < 0 or tri.max() >= len(xyz):
        raise ValueError("Triangle indices are outside the point array")
    height = roof_z - floor_z
    if rear_x <= hinge_x or height <= 0 or not 0 < minimum_area_ratio <= 1:
        raise ValueError("Require rear > hinge, roof > floor and area ratio in (0, 1]")
    if not (0 <= source_drop < height and 0 <= target_drop < height):
        raise ValueError("Roof drops must be nonnegative and less than the roof height")
    t = np.clip((xyz[:, 0] - hinge_x) / (rear_x - hinge_x), 0, 1)
    scale = (height - target_drop * t) / (height - source_drop * t)
    moved = xyz.copy()
    moved[:, 2] = floor_z + (xyz[:, 2] - floor_z) * scale
    moved[t == 0] = xyz[t == 0]

    def cross(vertices: np.ndarray) -> np.ndarray:
        p = vertices[tri]
        return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])

    before, after = cross(xyz), cross(moved)
    old_area = np.linalg.norm(before, axis=1)
    new_area = np.linalg.norm(after, axis=1)
    if np.any(old_area == 0):
        raise ValueError("Source mesh contains collapsed triangles")
    ratio = new_area / old_area
    if np.any(ratio < minimum_area_ratio):
        raise ValueError("Deformation exceeds the triangle area-ratio limit")
    cosine = np.einsum("ij,ij->i", before, after) / (old_area * new_area)
    if not np.isfinite(cosine).all() or np.any(cosine <= 0):
        raise ValueError("Deformation reverses a triangle's local orientation")
    return RoofDeformation(
        moved,
        float(ratio.min()),
        float(cosine.min()),
        float(np.linalg.norm(moved - xyz, axis=1).max()),
    )
