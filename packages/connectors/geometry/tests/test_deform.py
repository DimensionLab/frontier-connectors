# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from frontier_connector_geometry.deform import deform_hinged_roof


def deform(points, faces, **kwargs):
    return deform_hinged_roof(
        points,
        faces,
        hinge_x=0,
        rear_x=2,
        floor_z=1,
        roof_z=3,
        source_drop=0.5,
        target_drop=1,
        **kwargs,
    )


def test_roof_floor_hinge_and_input_arrays():
    points = np.array([[-1.0, 0, 3], [0, 0, 3], [2, 0, 2.5], [2, 0, 1]])
    faces = np.array([[0, 1, 3], [1, 2, 3]])
    old = points.copy()
    result = deform(points, faces)
    np.testing.assert_array_equal(points, old)
    np.testing.assert_array_equal(result.points[:, :2], points[:, :2])
    np.testing.assert_allclose(result.points[:, 2], [3, 3, 2, 1])
    assert result.minimum_area_ratio > 0.5
    assert result.minimum_normal_cosine > 0.99


def test_inverse_recovers_source_coordinates():
    points = np.array([[0.0, 0, 3], [1, 0, 2.75], [2, 1, 2.5]])
    faces = np.array([[0, 1, 2]])
    moved = deform(points, faces).points
    restored = deform_hinged_roof(
        moved,
        faces,
        hinge_x=0,
        rear_x=2,
        floor_z=1,
        roof_z=3,
        source_drop=1,
        target_drop=0.5,
    ).points
    np.testing.assert_allclose(restored, points, atol=1e-14)


@pytest.mark.parametrize("kind", ["nan", "index", "collapsed", "area"])
def test_invalid_geometry_fails(kind):
    points = np.array([[0.0, 0, 3], [2, 0, 2.5], [2, 0, 1]])
    faces = np.array([[0, 1, 2]])
    kwargs = {}
    if kind == "nan":
        points[0, 0] = np.nan
    elif kind == "index":
        faces[0, 0] = 3
    elif kind == "collapsed":
        points[1] = points[0]
    else:
        kwargs["minimum_area_ratio"] = 0.99
    with pytest.raises(ValueError):
        deform(points, faces, **kwargs)
