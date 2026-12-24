# SPDX-License-Identifier: Apache-2.0
"""Datasets written by the connector conversion read the same with every read engine.

Every connector writes through ``to_frontier_dataset``. It has two paths: the streaming
Zarr writer of this package and the ``frontier_data`` writers. Both are checked.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import frontier_connectors as fc
from frontier_connectors import meshutil
from frontier_connectors.convert import frontier_data_available
from frontier_connectors.testing import analytic_fields, hex_grid, quad_grid

pytest.importorskip("zarrista")
pytest.importorskip("tensorstore")
engine_check = pytest.importorskip("arrayroute.engine_check")

BACKENDS = ["zarr"] + (["auto"] if frontier_data_available() else [])


def _transient_mesh(n_steps: int = 4) -> Iterator[fc.RawSample]:
    points, cells = hex_grid(3, 2, 2)
    types = np.full(len(cells), meshutil.VTK_HEXAHEDRON, dtype=np.uint8)
    for i in range(n_steps):
        f = analytic_fields(points, 0.1 * i)
        yield fc.RawSample(
            id="case",
            kind="mesh",
            points=points + 0.01 * i,
            cells=cells if i == 0 else None,
            cell_types=types if i == 0 else None,
            fields={
                "p": fc.as_field(f["p"], "point", units="Pa"),
                "U": fc.as_field(f["U"], "point", units="m/s"),
                "p_cell": fc.as_field(f["p"][cells].mean(axis=1), "cell"),
            },
            static={"wall_distance": fc.as_field(points[:, 1], "point")} if i == 0 else {},
            time=0.1 * i,
            time_index=i,
        )


def _steady_kinds() -> list[fc.RawSample]:
    points, quads = quad_grid(3, 2)
    faces, parent = meshutil.triangulate(quads)
    surface = fc.RawSample(
        id="wall", kind="surface", points=points, faces=faces,
        fields={"p": fc.as_field(points[:, 0], "point"),
                "wss": fc.as_field(np.ones((len(quads), 3))[parent], "cell")},
    )
    data = np.random.default_rng(0).normal(size=(3, 6, 5, 2)).astype(np.float32)
    grid = fc.RawSample(
        id="grid", kind="grid",
        coords={"x": np.linspace(0, 1, 6), "y": np.linspace(0, 2, 5)},
        times=np.array([0.0, 0.5, 1.0]),
        fields={"u": fc.FieldData(data, ["time", "x", "y", "component"], "grid", units="m/s")},
        static={"mask": fc.FieldData(
            np.ones((6, 5, 1), np.float32), ["x", "y", "component"], "grid")},
    )
    cloud = fc.RawSample(
        id="probes", kind="point_cloud", points=points[:5],
        fields={"T": fc.as_field(np.arange(5.0), "point", units="K")},
    )
    return [surface, grid, cloud]


def _assert_engines_agree(root: Path, minimum: int) -> None:
    report = engine_check.check_tree(root, engines=("zarrista", "auto", "tensorstore"))
    assert report["arrays"] >= minimum
    for array in report["results"]:
        for engine, entry in array["engines"].items():
            assert entry["status"] == "same", (array["path"], engine, entry)
        assert array["engines"]["auto"]["used"] == "zarrista", array["path"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_converted_transient_mesh_reads_the_same(tmp_path: Path, backend: str) -> None:
    fc.to_frontier_dataset(_transient_mesh(), tmp_path / "ds", backend=backend, domain="cfd")
    _assert_engines_agree(tmp_path / "ds", minimum=7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_converted_surface_grid_and_points_read_the_same(tmp_path: Path, backend: str) -> None:
    fc.to_frontier_dataset(_steady_kinds(), tmp_path / "ds", backend=backend)
    _assert_engines_agree(tmp_path / "ds", minimum=10)
