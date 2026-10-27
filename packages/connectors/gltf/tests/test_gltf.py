# SPDX-License-Identifier: Apache-2.0
"""Synthetic glTF 2.0 (.glb, .gltf + .bin, data URIs) and Ansys-style glTF 1.0 (.avz)."""

from __future__ import annotations

import base64
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from frontier_connector_gltf import gltf
from frontier_connector_gltf.connector import GltfConnector

from frontier_connectors import registry
from frontier_connectors.errors import ConnectorError, UnsupportedSourceError
from frontier_connectors.testing import check_connector

# -- fixtures --------------------------------------------------------------------------------

QUAD_POINTS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
QUAD_TRIS = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)


def _parts() -> list[gltf.MeshPart]:
    surface = gltf.MeshPart(
        name="plate",
        node_name="plate",
        mode="triangles",
        points=QUAD_POINTS,
        indices=QUAD_TRIS,
        normals=np.tile(np.array([[0, 0, 1]], dtype=np.float32), (4, 1)),
        colors=np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.float32),
        scalars={"pressure": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)},
    )
    lines = gltf.MeshPart(
        name="streamlines",
        node_name="streamlines",
        mode="lines",
        points=np.array([[0, 0, 1], [1, 0, 1], [2, 0, 1], [0, 1, 1], [1, 1, 1]], np.float32),
        indices=np.array([[0, 1], [1, 2], [3, 4]], dtype=np.int32),
    )
    points = gltf.MeshPart(
        name="probes",
        node_name="probes",
        mode="points",
        points=np.array([[5, 5, 5], [6, 6, 6]], dtype=np.float32),
        indices=None,
    )
    return [surface, lines, points]


@pytest.fixture
def glb(tmp_path: Path) -> Path:
    p = tmp_path / "scene.glb"
    gltf.write_glb(p, _parts())
    return p


def _ansys_avz(path: Path, *, with_2d: bool = True) -> None:
    """A glTF 1.0 document shaped like CFD-Post's Ansys Viewer export: dict-keyed objects,
    ``attributes`` / ``indices`` instead of accessors, a one-component TEXCOORD0 holding
    the colour variable, ``texture0min/max`` on the material, a 2-D legend technique and
    a ``_Cartesian_`` node-name suffix."""
    pos = (QUAD_POINTS + np.array([10, 20, 30], np.float32)).astype("<f4")
    tex = np.array([0.0, 0.5, 1.0, 1.5], dtype="<f4")  # water.Velocity in m/s
    idx = QUAD_TRIS.astype("<u2").reshape(-1)
    seg_pos = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], dtype="<f4")
    seg_idx = np.array([0, 1, 1, 2], dtype="<u2")
    buffers = {
        "B_pos": pos.tobytes(),
        "B_tex": tex.tobytes(),
        "B_idx": idx.tobytes(),
        "B_spos": seg_pos.tobytes(),
        "B_sidx": seg_idx.tobytes(),
        "B_2d": np.zeros((3, 3), "<f4").tobytes(),
        "B_2didx": np.array([0, 1, 2], "<u2").tobytes(),
    }
    doc = {
        "profile": "WebGL 1.0.2",
        "asset": {"generator": "Ansys Viewer", "version": "1.0"},
        "scene": "Scene0",
        "scenes": {
            "Scene0": {
                "name": "Viewport1",
                "ruler": {"units": "m", "scale": 1},
                "nodes": ["NodeCam", "NodeSurf", "NodeLines", "NodeWire"]
                + (["NodeLegend"] if with_2d else []),
            }
        },
        "cameras": {"Cam": {"type": "orthographic", "orthographic": {"xmag": 1, "ymag": 1}}},
        "nodes": {
            "NodeCam": {"name": "Camera0", "camera": "Cam", "matrix": list(np.eye(4).ravel())},
            "NodeSurf": {
                "name": "hladina_Cartesian_Case C_projekt_3_Default Domain Modified",
                "mesh": "MeshSurf",
                "matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 5, 1],
            },
            "NodeLines": {
                "name": "Streamline volume_Cartesian_Default Domain",
                "mesh": "MeshLines",
            },
            "NodeWire": {"name": "Wireframe_Cartesian_Default Domain", "mesh": "MeshLines"},
            "NodeLegend": {"name": "Default Legend View 1_Cartesian", "mesh": "Mesh2D"},
        },
        "meshes": {
            "MeshSurf": {
                "primitives": [
                    {
                        "material": "MatSurf",
                        "indices": "I_idx",
                        "attributes": {"POSITION": "A_pos", "TEXCOORD0": "A_tex"},
                        "primitive": 4,
                    }
                ]
            },
            "MeshLines": {
                "primitives": [
                    {
                        "material": "MatLine",
                        "indices": "I_sidx",
                        "attributes": {"POSITION": "A_spos"},
                        "primitive": 1,
                    }
                ]
            },
            "Mesh2D": {
                "primitives": [
                    {
                        "material": "Mat2D",
                        "indices": "I_2didx",
                        "attributes": {"POSITION": "A_2d"},
                        "primitive": 4,
                    }
                ]
            },
        },
        "attributes": {
            "A_pos": {
                "bufferView": "V_pos",
                "byteOffset": 0,
                "byteStride": 12,
                "count": 4,
                "type": 35665,
            },
            "A_tex": {
                "bufferView": "V_tex",
                "byteOffset": 0,
                "byteStride": 4,
                "count": 4,
                "type": 5126,
                "min": 0,
                "max": 1.5,
            },
            "A_spos": {
                "bufferView": "V_spos",
                "byteOffset": 0,
                "byteStride": 12,
                "count": 3,
                "type": 35665,
            },
            "A_2d": {
                "bufferView": "V_2d",
                "byteOffset": 0,
                "byteStride": 12,
                "count": 3,
                "type": 35665,
            },
        },  # fmt: skip
        "indices": {
            "I_idx": {"bufferView": "V_idx", "byteOffset": 0, "count": 6, "type": 5123},
            "I_sidx": {"bufferView": "V_sidx", "byteOffset": 0, "count": 4, "type": 5123},
            "I_2didx": {"bufferView": "V_2didx", "byteOffset": 0, "count": 3, "type": 5123},
        },
        "bufferViews": {
            f"V_{k[2:]}": {"buffer": k, "byteOffset": 0, "byteLength": len(v)}
            for k, v in buffers.items()
        },
        "buffers": {
            k: {"byteLength": len(v), "path": f"scene.{k}.bin"} for k, v in buffers.items()
        },
        "materials": {
            "MatSurf": {
                "instanceTechnique": {
                    "technique": "Tech3D",
                    "values": {"texture0": "Tex", "texture0min": 0, "texture0max": 1.5},
                }
            },
            "MatLine": {
                "instanceTechnique": {"technique": "Tech3D", "values": {"diffuse": [0, 0, 0, 1]}}
            },
            "Mat2D": {"instanceTechnique": {"technique": "Tech2D", "values": {}}},
        },
        "techniques": {"Tech3D": {"is2D": 0}, "Tech2D": {"is2D": 1}},
        "textures": {"Tex": {"source": "Img"}},
        "images": {"Img": {"path": "scene.Image.png"}},
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("scene.gltf", json.dumps(doc))
        for k, v in buffers.items():
            zf.writestr(f"scene.{k}.bin", v)
        zf.writestr("scene.Image.png", b"\x89PNG\r\n\x1a\n")


@pytest.fixture
def avz(tmp_path: Path) -> Path:
    p = tmp_path / "C_proj_surface.avz"
    _ansys_avz(p)
    return p


# -- parser ---------------------------------------------------------------------------------


def test_glb_round_trip(glb: Path) -> None:
    doc = gltf.load(glb)
    assert doc.version == "2.0" and doc.format == "glb"
    assert [p.mode for p in doc.parts] == ["triangles", "lines", "points"]
    plate = doc.parts[0]
    np.testing.assert_array_equal(plate.points, QUAD_POINTS)
    np.testing.assert_array_equal(plate.indices, QUAD_TRIS)
    assert plate.colors is not None and plate.colors.shape == (4, 3)
    np.testing.assert_allclose(plate.scalars["pressure"], [1, 2, 3, 4])
    assert doc.parts[1].indices is not None and doc.parts[1].indices.shape == (3, 2)
    assert doc.parts[2].indices is None and doc.parts[2].n_points == 2


def test_gltf_with_external_and_data_uri_buffers(tmp_path: Path) -> None:
    pos = QUAD_POINTS.astype("<f4").tobytes()
    idx = QUAD_TRIS.astype("<u2").reshape(-1).tobytes()
    (tmp_path / "pos.bin").write_bytes(pos)
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": "root", "children": [1], "translation": [0, 0, 2]},
            {"mesh": 0, "name": "quad", "scale": [2, 2, 2]},
        ],  # fmt: skip
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
            {"buffer": 1, "byteOffset": 0, "byteLength": len(idx)},
        ],
        "buffers": [
            {"byteLength": len(pos), "uri": "pos.bin"},
            {
                "byteLength": len(idx),
                "uri": "data:application/octet-stream;base64," + base64.b64encode(idx).decode(),
            },
        ],
    }
    p = tmp_path / "scene.gltf"
    p.write_text(json.dumps(doc))
    loaded = gltf.load(p)
    (part,) = loaded.parts
    # scale 2 from the child, translation (0, 0, 2) from the parent
    np.testing.assert_allclose(part.points, QUAD_POINTS * 2 + np.array([0, 0, 2]))
    np.testing.assert_array_equal(part.indices, QUAD_TRIS)


def test_buffer_outside_case_is_refused(tmp_path: Path) -> None:
    case = tmp_path / "case"
    case.mkdir()
    (tmp_path / "secret.bin").write_bytes(b"\0" * 48)
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"}],
        "bufferViews": [{"buffer": 0, "byteLength": 48}],
        "buffers": [{"byteLength": 48, "uri": "../secret.bin"}],
    }
    p = case / "scene.gltf"
    p.write_text(json.dumps(doc))
    with pytest.raises(ConnectorError):
        gltf.load(p)


def test_strips_fans_and_strided_accessors(tmp_path: Path) -> None:
    # interleaved position (12 B) + padding (4 B): stride 16
    inter = np.zeros((4, 4), dtype="<f4")
    inter[:, :3] = QUAD_POINTS
    blob = inter.tobytes()
    strip = np.array([0, 1, 3, 2], dtype="<u2").tobytes()
    fan = np.array([0, 1, 2, 3], dtype="<u2").tobytes()
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"mesh": 0, "name": "strip"}, {"mesh": 1, "name": "fan"}],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 5}]},
            {"primitives": [{"attributes": {"POSITION": 0}, "indices": 2, "mode": 6}]},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 4, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5123, "count": 4, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(blob), "byteStride": 16},
            {"buffer": 0, "byteOffset": len(blob), "byteLength": len(strip)},
            {"buffer": 0, "byteOffset": len(blob) + len(strip), "byteLength": len(fan)},
        ],
        "buffers": [{"byteLength": len(blob) + len(strip) + len(fan), "uri": "b.bin"}],
    }
    (tmp_path / "b.bin").write_bytes(blob + strip + fan)
    p = tmp_path / "s.gltf"
    p.write_text(json.dumps(doc))
    loaded = gltf.load(p)
    strip_part, fan_part = loaded.parts
    np.testing.assert_array_equal(strip_part.points, QUAD_POINTS)
    assert strip_part.indices is not None and strip_part.indices.shape == (2, 3)
    assert fan_part.indices is not None and fan_part.indices.shape == (2, 3)
    # both cover the unit square
    for part in (strip_part, fan_part):
        assert part.indices is not None
        a = part.points[part.indices]
        area = 0.5 * np.abs(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])[:, 2]).sum()
        assert area == pytest.approx(1.0)


def test_ansys_avz_values_and_overlays(avz: Path) -> None:
    doc = gltf.load(avz)
    assert doc.version == "1.0" and doc.format == "avz" and doc.units == "m"
    names = [p.name for p in doc.parts]
    assert names == ["hladina", "Streamline volume", "Wireframe", "Default Legend View 1"]
    surf = doc.parts[0]
    # node matrix translates by +5 in z on top of the +30 of the data
    np.testing.assert_allclose(surf.points[:, 2], 35.0)
    np.testing.assert_allclose(surf.scalars["legend"], [0, 0.5, 1.0, 1.5])
    assert surf.scalar_range == (0.0, 1.5)
    assert doc.parts[3].is_2d and not surf.is_2d
    assert len(doc.cameras) == 1 and doc.cameras[0]["type"] == "orthographic"


def test_sniff_and_bad_files(tmp_path: Path) -> None:
    (tmp_path / "x.glb").write_bytes(b"glTF" + struct.pack("<II", 3, 12))
    with pytest.raises(UnsupportedSourceError):
        gltf.load(tmp_path / "x.glb")
    (tmp_path / "x.avz").write_bytes(b"PK\x03\x04garbage")
    assert gltf.sniff(tmp_path / "x.avz") is None
    (tmp_path / "x.gltf").write_text("{not json")
    assert gltf.sniff(tmp_path / "x.gltf") is None
    assert gltf.sniff(tmp_path / "missing.gltf") is None


def test_polyline_ids() -> None:
    segs = np.array([[0, 1], [1, 2], [5, 6], [3, 4], [2, 3]])
    ids = gltf.polyline_ids(segs, 7)
    assert ids[0] == ids[1] == ids[3] == ids[4]
    assert ids[2] != ids[0]


# -- connector -------------------------------------------------------------------------------


def test_connector_describe_and_read_glb(glb: Path, tmp_path: Path) -> None:
    c = GltfConnector()
    det = c.detect(glb)
    assert det is not None and det.confidence == 1.0 and det.format == "glb"
    d = c.describe(glb)
    assert [z.kind for z in d.zones] == ["surface", "mesh", "point_cloud"]
    assert {f.name for f in d.fields} == {"color", "pressure"}
    samples = list(c.read(glb))
    assert [s.kind for s in samples] == ["surface", "mesh", "point_cloud"]
    plate = samples[0]
    assert plate.faces is not None and plate.faces.shape == (2, 3)
    assert plate.fields["color"].data.shape == (4, 3)
    np.testing.assert_allclose(plate.fields["pressure"].data[:, 0], [1, 2, 3, 4])
    lines = samples[1]
    assert lines.cells is not None and lines.cells.shape == (3, 2)
    assert lines.cell_types is not None and set(lines.cell_types.tolist()) == {3}
    ids = lines.static["line_id"].data[:, 0]
    assert ids[0] == ids[1] != ids[2]
    report = check_connector(c, glb, tmp_path / "ds")
    assert len(report.samples) == 3


def test_connector_avz_options(avz: Path) -> None:
    c = GltfConnector()
    det = c.detect(avz)
    assert det is not None and det.format == "avz"
    d = c.describe(avz)
    assert [z.name for z in d.zones] == ["hladina", "Streamline volume"]
    assert d.zone("hladina").role == "part" and d.zone("Streamline volume").role == "probes"
    assert d.metadata["legend_ranges"]["hladina"] == [0.0, 1.5]
    assert d.warnings  # overlays skipped
    opts = {"variables": {"hladina*": "water.Velocity"}, "units": {"water.Velocity": "m s^-1"}}
    samples = list(c.read(avz, zones=["hladina"], options=opts))
    assert len(samples) == 1
    s = samples[0]
    assert "water.Velocity" in s.fields and s.fields["water.Velocity"].units == "m s^-1"
    assert s.metadata["legend_range"] == [0.0, 1.5]
    assert s.metadata["solver"] == "Ansys (Viewer export)"
    everything = list(c.read(avz, options={"include_2d": True, "include_wireframe": True}))
    assert len(everything) == 4
    scaled = next(iter(c.read(avz, zones=["hladina"], options={"scale": 0.001})))
    assert scaled.points is not None
    np.testing.assert_allclose(scaled.points[:, 2], 0.035, rtol=1e-5)
    with pytest.raises(UnsupportedSourceError):
        list(c.read(avz, zones=["nope"]))


def test_registry_lists_gltf() -> None:
    assert "gltf" in registry.connectors()
    info = registry.info(registry.get("gltf"))
    assert ".avz" in info.extensions
