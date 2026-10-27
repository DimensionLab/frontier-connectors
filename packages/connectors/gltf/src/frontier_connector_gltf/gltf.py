# SPDX-License-Identifier: Apache-2.0
"""glTF parsing with numpy only: glTF 2.0 (``.gltf`` + buffers, ``.glb``) and the glTF 1.0
dialect that Ansys CFD-Post / Mechanical / Workbench write into ``.avz`` (Ansys Viewer) zips.

Everything is read into :class:`Document`, a flat list of :class:`MeshPart` in world space.
Scalar fields come from two places:

* glTF 2.0 ``COLOR_0`` (vertex colours) and any ``_<NAME>`` custom attribute with one
  component (the convention of ``trimesh``, Blender and ParaView's glTF exporter).
* glTF 1.0 Ansys exports: the colour variable is written as a one-component
  ``TEXCOORD0`` attribute holding the *physical values*; the material carries
  ``texture0min`` / ``texture0max`` (the legend range) and the 1-D legend texture. The
  values are kept as they are and the range is reported as ``MeshPart.scalar_range``.

Nothing is executed and nothing is extracted from a zip: members are read in memory and
external buffer files must lie inside the case root (see ``frontier_connectors.paths``).
"""

from __future__ import annotations

import base64
import io
import json
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from frontier_connectors.errors import ConnectorError, UnsupportedSourceError
from frontier_connectors.paths import case_root_of, resolve_in_case

GLB_MAGIC = b"glTF"
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942

#: GL component types -> numpy dtype
_COMPONENT_DTYPES: dict[int, np.dtype[Any]] = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5124: np.dtype("<i4"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_TYPE_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
#: glTF 1.0 accessor ``type`` GL enums -> (dtype, components)
_GL1_TYPES: dict[int, tuple[np.dtype[Any], int]] = {
    **{k: (v, 1) for k, v in _COMPONENT_DTYPES.items()},
    35664: (np.dtype("<f4"), 2),
    35665: (np.dtype("<f4"), 3),
    35666: (np.dtype("<f4"), 4),
    35667: (np.dtype("<i4"), 2),
    35668: (np.dtype("<i4"), 3),
    35669: (np.dtype("<i4"), 4),
    35674: (np.dtype("<f4"), 4),
    35675: (np.dtype("<f4"), 9),
    35676: (np.dtype("<f4"), 16),
}
#: primitive modes
POINTS, LINES, LINE_LOOP, LINE_STRIP, TRIANGLES, TRIANGLE_STRIP, TRIANGLE_FAN = range(7)
_MODE_NAMES = {
    POINTS: "points",
    LINES: "lines",
    LINE_LOOP: "lines",
    LINE_STRIP: "lines",
    TRIANGLES: "triangles",
    TRIANGLE_STRIP: "triangles",
    TRIANGLE_FAN: "triangles",
}
#: a buffer larger than this is refused before it is read (a glTF scene, not a dataset dump)
MAX_BUFFER_BYTES = 4 << 30


@dataclass
class MeshPart:
    """One primitive of one node, in world coordinates."""

    name: str  # zone name (node name without the Ansys ``_Cartesian_...`` suffix)
    node_name: str
    mode: str  # "triangles" | "lines" | "points"
    points: np.ndarray  # (N, 3) float32
    indices: np.ndarray | None  # (M, 3) triangles, (M, 2) segments, or None for points
    normals: np.ndarray | None = None
    colors: np.ndarray | None = None  # (N, 3) float32 in 0..1
    texcoords: np.ndarray | None = None  # (N, 2)
    #: one-component attributes: name -> (N,) float32 (``legend`` for Ansys TEXCOORD0 values)
    scalars: dict[str, np.ndarray] = field(default_factory=dict)
    #: legend range of ``scalars["legend"]`` when the material declares one
    scalar_range: tuple[float, float] | None = None
    material: dict[str, Any] = field(default_factory=dict)
    is_2d: bool = False  # screen-space overlay (legend, text) in Ansys exports
    mesh_index: int | str = 0
    primitive_index: int = 0

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_cells(self) -> int:
        return 0 if self.indices is None else int(self.indices.shape[0])


@dataclass
class Document:
    version: str  # "1.0" | "2.0"
    format: str  # "gltf" | "glb" | "avz"
    parts: list[MeshPart]
    asset: dict[str, Any] = field(default_factory=dict)
    cameras: list[dict[str, Any]] = field(default_factory=list)
    extensions_used: list[str] = field(default_factory=list)
    scene_name: str = ""
    units: str = ""  # Ansys ruler units when present


# -- buffers -------------------------------------------------------------------------------


class _Buffers:
    """Loads buffer bytes by index/name from a file set, a GLB BIN chunk or a zip."""

    def __init__(
        self,
        doc: dict[str, Any],
        *,
        path: Path,
        zf: zipfile.ZipFile | None = None,
        bin_chunk: bytes | None = None,
    ) -> None:
        self.doc = doc
        self.path = path
        self.zf = zf
        self.bin_chunk = bin_chunk
        self._cache: dict[Any, bytes] = {}
        self.case_root = case_root_of(path)

    def _zip_member(self, name: str) -> bytes:
        assert self.zf is not None
        pure = PurePosixPath(name.replace("\\", "/"))
        if pure.is_absolute() or ".." in pure.parts:
            raise ConnectorError(f"{self.path}: zip member reference {name!r} leaves the archive")
        try:
            info = self.zf.getinfo(str(pure))
        except KeyError:
            # Ansys writes bare file names; tolerate a directory prefix inside the zip
            matches = [i for i in self.zf.infolist() if PurePosixPath(i.filename).name == pure.name]
            if len(matches) != 1:
                raise ConnectorError(f"{self.path}: zip has no member {name!r}") from None
            info = matches[0]
        if info.file_size > MAX_BUFFER_BYTES:
            raise ConnectorError(f"{self.path}: buffer {name!r} is larger than {MAX_BUFFER_BYTES}")
        return self.zf.read(info)

    def _external(self, uri: str) -> bytes:
        if uri.startswith("data:"):
            head, _, payload = uri.partition(",")
            if ";base64" not in head:
                raise ConnectorError(f"{self.path}: only base64 data URIs are supported")
            return base64.b64decode(payload)
        if self.zf is not None:
            return self._zip_member(uri)
        target = resolve_in_case(self.case_root, uri, what="glTF buffer uri", referrer=self.path)
        if not target.is_file():
            raise ConnectorError(f"{self.path}: buffer file {uri!r} is missing")
        if target.stat().st_size > MAX_BUFFER_BYTES:
            raise ConnectorError(f"{self.path}: buffer {uri!r} is larger than {MAX_BUFFER_BYTES}")
        return target.read_bytes()

    def get(self, key: Any) -> bytes:
        if key in self._cache:
            return self._cache[key]
        buffers = self.doc.get("buffers")
        entry: dict[str, Any]
        if isinstance(buffers, list):
            entry = buffers[int(key)]
        elif isinstance(buffers, dict):
            entry = buffers[str(key)]
        else:
            raise ConnectorError(f"{self.path}: glTF has no buffers")
        uri = entry.get("uri") or entry.get("path")
        if uri is None:
            if self.bin_chunk is None:
                raise ConnectorError(f"{self.path}: buffer {key} has no uri and no GLB chunk")
            data = self.bin_chunk
        else:
            data = self._external(str(uri))
        want = entry.get("byteLength")
        if want is not None and len(data) < int(want):
            raise ConnectorError(
                f"{self.path}: buffer {key} holds {len(data)} bytes, {want} declared"
            )
        self._cache[key] = data
        return data


def _lookup(container: Any, key: Any) -> dict[str, Any]:
    if isinstance(container, list):
        return container[int(key)]
    if isinstance(container, dict):
        return container[str(key)]
    raise KeyError(key)


class _Reader:
    """Accessor decoding shared by both glTF generations."""

    def __init__(self, doc: dict[str, Any], buffers: _Buffers, version: str) -> None:
        self.doc = doc
        self.buffers = buffers
        self.version = version
        self._acc_cache: dict[Any, np.ndarray] = {}

    def accessor_entry(self, key: Any) -> dict[str, Any]:
        for name in ("accessors", "attributes", "indices"):
            cont = self.doc.get(name)
            try:
                if cont is not None:
                    return _lookup(cont, key)
            except (KeyError, IndexError, ValueError):
                continue
        raise ConnectorError(f"{self.buffers.path}: unknown accessor {key!r}")

    def accessor(self, key: Any) -> np.ndarray:
        if key in self._acc_cache:
            return self._acc_cache[key]
        acc = self.accessor_entry(key)
        if "sparse" in acc:
            raise UnsupportedSourceError(
                f"{self.buffers.path}: sparse accessors are not supported",
            )
        if self.version == "1.0" and isinstance(acc.get("type"), int):
            dtype, ncomp = _GL1_TYPES[int(acc["type"])]
        else:
            dtype = _COMPONENT_DTYPES[int(acc["componentType"])]
            ncomp = _TYPE_COUNTS[str(acc["type"])]
        count = int(acc["count"])
        if "bufferView" not in acc:
            out = np.zeros((count, ncomp), dtype=dtype)
        else:
            view = _lookup(self.doc["bufferViews"], acc["bufferView"])
            data = self.buffers.get(view["buffer"])
            start = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            stride = int(view.get("byteStride") or acc.get("byteStride") or 0)
            item = dtype.itemsize * ncomp
            if stride and stride != item:
                need = start + stride * (count - 1) + item
                if need > len(data):
                    raise ConnectorError(f"{self.buffers.path}: accessor {key!r} overruns buffer")
                raw = np.frombuffer(data, dtype=np.uint8, count=stride * (count - 1) + item,
                                    offset=start)  # fmt: skip
                strided = np.lib.stride_tricks.as_strided(
                    raw, shape=(count, item), strides=(stride, 1)
                )
                out = np.ascontiguousarray(strided).view(dtype).reshape(count, ncomp)
            else:
                if start + item * count > len(data):
                    raise ConnectorError(f"{self.buffers.path}: accessor {key!r} overruns buffer")
                out = np.frombuffer(data, dtype=dtype, count=count * ncomp, offset=start)
                out = out.reshape(count, ncomp)
        if acc.get("normalized") and dtype.kind in "iu":
            info = np.iinfo(dtype)
            out = out.astype(np.float32) / float(info.max)
        self._acc_cache[key] = out
        return out


# -- transforms ------------------------------------------------------------------------------


def _quat_to_mat(q: list[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def node_matrix(node: dict[str, Any]) -> np.ndarray:
    """4x4 row-major local transform of a node (glTF stores column-major)."""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    if "scale" in node:
        m = np.diag([*(float(s) for s in node["scale"]), 1.0]) @ m
    if "rotation" in node:
        r = np.eye(4)
        r[:3, :3] = _quat_to_mat(node["rotation"])
        m = r @ m
    if "translation" in node:
        t = np.eye(4)
        t[:3, 3] = [float(v) for v in node["translation"]]
        m = t @ m
    return m


def _apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    if np.allclose(m, np.eye(4)):
        return pts.astype(np.float32, copy=False)
    p = pts.astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    return p.astype(np.float32)


def _apply_normals(m: np.ndarray, n: np.ndarray) -> np.ndarray:
    if np.allclose(m, np.eye(4)):
        return n.astype(np.float32, copy=False)
    lin = np.linalg.inv(m[:3, :3]).T
    out = n.astype(np.float64) @ lin.T
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return (out / norm).astype(np.float32)


# -- primitives ------------------------------------------------------------------------------


def _triangles(idx: np.ndarray, mode: int) -> np.ndarray:
    idx = idx.reshape(-1).astype(np.int64)
    if mode == TRIANGLES:
        return idx[: len(idx) - len(idx) % 3].reshape(-1, 3)
    if mode == TRIANGLE_STRIP:
        if len(idx) < 3:
            return np.zeros((0, 3), dtype=np.int64)
        a, b, c = idx[:-2], idx[1:-1], idx[2:]
        tri = np.stack([a, b, c], axis=1)
        odd = np.arange(len(tri)) % 2 == 1
        tri[odd] = tri[odd][:, [1, 0, 2]]
        return tri
    if mode == TRIANGLE_FAN:
        if len(idx) < 3:
            return np.zeros((0, 3), dtype=np.int64)
        return np.stack([np.full(len(idx) - 2, idx[0]), idx[1:-1], idx[2:]], axis=1)
    raise ValueError(mode)


def _segments(idx: np.ndarray, mode: int) -> np.ndarray:
    idx = idx.reshape(-1).astype(np.int64)
    if mode == LINES:
        return idx[: len(idx) - len(idx) % 2].reshape(-1, 2)
    if mode == LINE_STRIP:
        return np.stack([idx[:-1], idx[1:]], axis=1) if len(idx) > 1 else np.zeros((0, 2), np.int64)
    if mode == LINE_LOOP:
        if len(idx) < 2:
            return np.zeros((0, 2), dtype=np.int64)
        return np.stack([idx, np.roll(idx, -1)], axis=1)
    raise ValueError(mode)


def zone_name(node_name: str) -> str:
    """Ansys names a node ``<object>_Cartesian_<case>...``; keep the object name."""
    name = node_name
    for marker in ("_Cartesian_", "_Cartesian"):
        if marker in name:
            name = name.split(marker, 1)[0]
            break
    return name.strip() or node_name


def _primitive_mode(prim: dict[str, Any]) -> int:
    if "mode" in prim:
        return int(prim["mode"])
    if "primitive" in prim:
        return int(prim["primitive"])
    return TRIANGLES


def _material_of(doc: dict[str, Any], prim: dict[str, Any]) -> dict[str, Any]:
    key = prim.get("material")
    if key is None:
        return {}
    try:
        return dict(_lookup(doc.get("materials", {}), key))
    except (KeyError, IndexError, ValueError):
        return {}


def _material_summary(doc: dict[str, Any], mat: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """(summary, is_2d) for a glTF 1.0 or 2.0 material."""
    out: dict[str, Any] = {}
    is_2d = False
    inst = mat.get("instanceTechnique")
    if isinstance(inst, dict):  # glTF 1.0
        values = dict(inst.get("values") or {})
        for k in ("diffuse", "texture0min", "texture0max", "texture0"):
            if k in values:
                out[k] = values[k]
        tech_key = inst.get("technique")
        if tech_key is not None:
            try:
                tech = _lookup(doc.get("techniques", {}), tech_key)
                is_2d = bool(tech.get("is2D", 0))
            except (KeyError, IndexError, ValueError):
                pass
    else:  # glTF 2.0
        pbr = mat.get("pbrMetallicRoughness") or {}
        if "baseColorFactor" in pbr:
            out["diffuse"] = pbr["baseColorFactor"]
        if "name" in mat:
            out["name"] = mat["name"]
        if mat.get("doubleSided"):
            out["double_sided"] = True
    return out, is_2d


def _scene_root_nodes(doc: dict[str, Any], version: str) -> list[Any]:
    scenes = doc.get("scenes")
    if version == "1.0":
        if isinstance(scenes, dict):
            key = doc.get("scene")
            scene = scenes.get(str(key)) if key is not None else None
            if scene is None and scenes:
                scene = next(iter(scenes.values()))
            return list((scene or {}).get("nodes", []))
        return list(doc.get("nodes", {}).keys()) if isinstance(doc.get("nodes"), dict) else []
    if isinstance(scenes, list) and scenes:
        idx = int(doc.get("scene", 0))
        idx = idx if 0 <= idx < len(scenes) else 0
        return list(scenes[idx].get("nodes", []))
    return list(range(len(doc.get("nodes", []))))


def _scene_name(doc: dict[str, Any], version: str) -> str:
    scenes = doc.get("scenes")
    if isinstance(scenes, dict):
        key = doc.get("scene")
        scene = scenes.get(str(key)) if key is not None else None
        return str((scene or {}).get("name", key or ""))
    if isinstance(scenes, list) and scenes:
        idx = int(doc.get("scene", 0))
        return str(scenes[min(max(idx, 0), len(scenes) - 1)].get("name", ""))
    return ""


def _ruler_units(doc: dict[str, Any]) -> str:
    scenes = doc.get("scenes")
    if isinstance(scenes, dict):
        for scene in scenes.values():
            ruler = scene.get("ruler") if isinstance(scene, dict) else None
            if isinstance(ruler, dict) and ruler.get("units"):
                return str(ruler["units"])
    return ""


def _mesh_keys(node: dict[str, Any]) -> list[Any]:
    if "mesh" in node:
        return [node["mesh"]]
    meshes = node.get("meshes")
    return list(meshes) if isinstance(meshes, list) else []


class _Walker:
    def __init__(self, doc: dict[str, Any], reader: _Reader, version: str) -> None:
        self.doc = doc
        self.reader = reader
        self.version = version
        self.parts: list[MeshPart] = []
        self.cameras: list[dict[str, Any]] = []
        self._seen: set[Any] = set()

    def walk(self, key: Any, parent: np.ndarray, depth: int = 0) -> None:
        if depth > 64:
            raise ConnectorError("glTF node hierarchy deeper than 64 levels")
        try:
            node = _lookup(self.doc.get("nodes", {}), key)
        except (KeyError, IndexError, ValueError):
            return
        world = parent @ node_matrix(node)
        name = str(node.get("name", key))
        if "camera" in node:
            cam: dict[str, Any] = {"name": name, "matrix": world.tolist()}
            try:
                cam.update(_lookup(self.doc.get("cameras", {}), node["camera"]))
            except (KeyError, IndexError, ValueError):
                pass
            self.cameras.append(cam)
        for mkey in _mesh_keys(node):
            self._mesh(mkey, name, world)
        for child in node.get("children", []) or []:
            if (key, child) in self._seen:
                continue
            self._seen.add((key, child))
            self.walk(child, world, depth + 1)

    def _mesh(self, mkey: Any, node_name: str, world: np.ndarray) -> None:
        try:
            mesh = _lookup(self.doc.get("meshes", {}), mkey)
        except (KeyError, IndexError, ValueError):
            return
        for pi, prim in enumerate(mesh.get("primitives", [])):
            attrs = dict(prim.get("attributes") or {})
            if "POSITION" not in attrs:
                continue
            mode = _primitive_mode(prim)
            if mode not in _MODE_NAMES:
                continue
            pos = self.reader.accessor(attrs.pop("POSITION"))
            if pos.shape[1] < 3:
                pos = np.concatenate([pos, np.zeros((len(pos), 3 - pos.shape[1]))], axis=1)
            pos = _apply(world, pos[:, :3])
            idx_key = prim.get("indices")
            raw_idx = (
                self.reader.accessor(idx_key).reshape(-1)
                if idx_key is not None
                else np.arange(len(pos), dtype=np.int64)
            )
            kind = _MODE_NAMES[mode]
            indices: np.ndarray | None
            if kind == "triangles":
                indices = _triangles(raw_idx, mode)
            elif kind == "lines":
                indices = _segments(raw_idx, mode)
            else:
                indices = None
            if indices is not None and len(indices) and int(indices.max()) >= len(pos):
                raise ConnectorError(
                    f"glTF mesh {mesh.get('name', mkey)!r}: index {int(indices.max())} out of "
                    f"range for {len(pos)} vertices"
                )
            mat_raw = _material_of(self.doc, prim)
            material, is_2d = _material_summary(self.doc, mat_raw)
            part = MeshPart(
                name=zone_name(node_name),
                node_name=node_name,
                mode=kind,
                points=pos,
                indices=None if indices is None else indices.astype(np.int32),
                material=material,
                is_2d=is_2d,
                mesh_index=mkey,
                primitive_index=pi,
            )
            for aname, akey in attrs.items():
                arr = self.reader.accessor(akey)
                if aname == "NORMAL" and arr.shape[1] == 3:
                    part.normals = _apply_normals(world, arr)
                elif aname == "COLOR_0":
                    col = arr.astype(np.float32)
                    if col.dtype.kind in "iu":  # not normalized flag but integer colours
                        col = col / float(np.iinfo(arr.dtype).max)
                    if col.shape[1] >= 3:
                        part.colors = np.ascontiguousarray(col[:, :3])
                elif aname.startswith("TEXCOORD") and arr.shape[1] == 1:
                    part.scalars["legend"] = np.ascontiguousarray(arr[:, 0].astype(np.float32))
                    lo, hi = material.get("texture0min"), material.get("texture0max")
                    if lo is not None and hi is not None:
                        part.scalar_range = (float(lo), float(hi))
                elif aname.startswith("TEXCOORD") and arr.shape[1] == 2:
                    part.texcoords = arr.astype(np.float32)
                elif aname.startswith("_") and arr.shape[1] == 1:
                    part.scalars[aname[1:].lower()] = np.ascontiguousarray(
                        arr[:, 0].astype(np.float32)
                    )
            self.parts.append(part)


# -- entry points ----------------------------------------------------------------------------


def _parse_glb(data: bytes, path: Path) -> tuple[dict[str, Any], bytes | None]:
    if len(data) < 12 or data[:4] != GLB_MAGIC:
        raise UnsupportedSourceError(f"{path} is not a GLB file")
    version, length = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise UnsupportedSourceError(f"{path}: GLB version {version} is not supported")
    offset = 12
    doc: dict[str, Any] | None = None
    bin_chunk: bytes | None = None
    while offset + 8 <= min(length, len(data)):
        clen, ctype = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8 : offset + 8 + clen]
        if ctype == _JSON_CHUNK:
            doc = json.loads(chunk.decode("utf-8"))
        elif ctype == _BIN_CHUNK and bin_chunk is None:
            bin_chunk = bytes(chunk)
        offset += 8 + clen
    if doc is None:
        raise ConnectorError(f"{path}: GLB has no JSON chunk")
    return doc, bin_chunk


def gltf_version(doc: dict[str, Any]) -> str:
    asset = doc.get("asset") or {}
    v = str(asset.get("version", ""))
    if v.startswith("2"):
        return "2.0"
    if v.startswith("1") or "profile" in doc or isinstance(doc.get("nodes"), dict):
        return "1.0"
    return "2.0" if isinstance(doc.get("nodes"), list) else "1.0"


def avz_gltf_member(zf: zipfile.ZipFile) -> zipfile.ZipInfo | None:
    found = [i for i in zf.infolist() if i.filename.lower().endswith(".gltf")]
    if not found:
        return None
    found.sort(key=lambda i: (i.filename.count("/"), i.filename))
    return found[0]


def sniff(path: Path) -> str | None:
    """``"glb"``, ``"gltf"``, ``"avz"`` or ``None`` from the first bytes of ``path``."""
    try:
        with open(path, "rb") as f:
            head = f.read(512)
    except OSError:
        return None
    if head[:4] == GLB_MAGIC:
        return "glb"
    if head[:2] == b"PK":
        try:
            with zipfile.ZipFile(path) as zf:
                return "avz" if avz_gltf_member(zf) is not None else None
        except zipfile.BadZipFile:
            return None
    stripped = head.lstrip()
    if stripped[:1] == b"{" and (b'"asset"' in head or b'"scenes"' in head or b'"nodes"' in head):
        return "gltf"
    return None


def load(path: str | Path) -> Document:
    """Parse a ``.gltf``, ``.glb`` or ``.avz`` file into a :class:`Document`."""
    path = Path(path)
    if not path.is_file():
        raise UnsupportedSourceError(f"{path} does not exist")
    fmt = sniff(path)
    if fmt is None:
        raise UnsupportedSourceError(
            f"{path} is not a glTF, GLB or Ansys AVZ file",
        )
    zf: zipfile.ZipFile | None = None
    bin_chunk: bytes | None = None
    try:
        if fmt == "glb":
            doc, bin_chunk = _parse_glb(path.read_bytes(), path)
        elif fmt == "avz":
            zf = zipfile.ZipFile(path)
            member = avz_gltf_member(zf)
            assert member is not None
            if member.file_size > 1 << 30:
                raise ConnectorError(f"{path}: glTF index larger than 1 GiB")
            doc = json.loads(zf.read(member).decode("utf-8"))
        else:
            doc = json.loads(path.read_text(encoding="utf-8"))
        version = gltf_version(doc)
        buffers = _Buffers(doc, path=path, zf=zf, bin_chunk=bin_chunk)
        reader = _Reader(doc, buffers, version)
        walker = _Walker(doc, reader, version)
        identity = np.eye(4)
        for root in _scene_root_nodes(doc, version):
            walker.walk(root, identity)
        if not walker.parts and isinstance(doc.get("nodes"), dict):
            # a 1.0 file without scenes: visit every node
            for key in doc["nodes"]:
                walker.walk(key, identity)
        return Document(
            version=version,
            format=fmt,
            parts=walker.parts,
            asset=dict(doc.get("asset") or {}),
            cameras=walker.cameras,
            extensions_used=[str(e) for e in doc.get("extensionsUsed", []) or []],
            scene_name=_scene_name(doc, version),
            units=_ruler_units(doc),
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ConnectorError(f"{path} is not valid glTF JSON: {e}") from e
    except (KeyError, IndexError, ValueError, struct.error) as e:
        raise ConnectorError(f"{path}: malformed glTF ({type(e).__name__}: {e})") from e
    finally:
        if zf is not None:
            zf.close()


def polyline_ids(segments: np.ndarray, n_points: int) -> np.ndarray:
    """Label connected line segments: ``(M,)`` int32 id per segment, one id per polyline
    (connected component of the segment graph)."""
    parent = np.arange(n_points, dtype=np.int64)

    def find(i: int) -> int:
        root = i
        while parent[root] != root:
            root = int(parent[root])
        while parent[i] != root:
            parent[i], i = root, int(parent[i])
        return root

    for a, b in segments.astype(np.int64):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    roots = np.array([find(int(a)) for a in segments[:, 0]], dtype=np.int64)
    _, ids = np.unique(roots, return_inverse=True)
    return np.asarray(ids, dtype=np.int32).reshape(-1)


def write_glb(path: str | Path, parts: list[MeshPart], *, generator: str = "frontier") -> None:
    """Write ``parts`` as a GLB (used by the tests and by the USD exporter's round trips)."""
    buffers = io.BytesIO()
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    def add(arr: np.ndarray, target: int | None, kind: str) -> int:
        a = np.ascontiguousarray(arr)
        pad = (-buffers.tell()) % 4
        buffers.write(b"\0" * pad)
        off = buffers.tell()
        buffers.write(a.tobytes())
        views.append({"buffer": 0, "byteOffset": off, "byteLength": a.nbytes}
                     | ({"target": target} if target else {}))  # fmt: skip
        ctype = {np.dtype("<f4"): 5126, np.dtype("<u4"): 5125, np.dtype("<u2"): 5123}[a.dtype]
        acc: dict[str, Any] = {
            "bufferView": len(views) - 1,
            "componentType": ctype,
            "count": int(a.shape[0]),
            "type": kind,
        }
        if kind == "VEC3" and a.dtype == np.float32:
            acc["min"] = [float(v) for v in a.min(axis=0)]
            acc["max"] = [float(v) for v in a.max(axis=0)]
        accessors.append(acc)
        return len(accessors) - 1

    for part in parts:
        attrs = {"POSITION": add(part.points.astype("<f4"), 34962, "VEC3")}
        if part.normals is not None:
            attrs["NORMAL"] = add(part.normals.astype("<f4"), 34962, "VEC3")
        if part.colors is not None:
            attrs["COLOR_0"] = add(part.colors.astype("<f4"), 34962, "VEC3")
        for name, values in part.scalars.items():
            attrs["_" + name.upper()] = add(values.astype("<f4").reshape(-1, 1), 34962, "SCALAR")
        prim: dict[str, Any] = {"attributes": attrs}
        mode = {"triangles": TRIANGLES, "lines": LINES, "points": POINTS}[part.mode]
        prim["mode"] = mode
        if part.indices is not None:
            prim["indices"] = add(part.indices.astype("<u4").reshape(-1, 1), 34963, "SCALAR")
        meshes.append({"name": part.name, "primitives": [prim]})
        nodes.append({"name": part.node_name or part.name, "mesh": len(meshes) - 1})
    pad = (-buffers.tell()) % 4
    buffers.write(b"\0" * pad)
    blob = buffers.getvalue()
    doc = {
        "asset": {"version": "2.0", "generator": generator},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as f:
        f.write(GLB_MAGIC + struct.pack("<II", 2, total))
        f.write(struct.pack("<II", len(js), _JSON_CHUNK) + js)
        f.write(struct.pack("<II", len(blob), _BIN_CHUNK) + blob)
