# SPDX-License-Identifier: Apache-2.0
"""glTF 2.0 (``.gltf`` / ``.glb``) and Ansys Viewer (``.avz``) scenes as Frontier samples.

Every node primitive becomes one zone: triangles are a ``surface`` sample, line segments
(streamlines, wireframes, vectors) a ``mesh`` sample of ``VTK_LINE`` cells with a
``line_id`` static field that labels each polyline, and points a ``point_cloud``.

Fields: ``color`` (vertex colours, 3 components) when present, and the colour variable
of Ansys exports as a physical scalar (``legend`` by default; name it per zone with
``options={"variables": {"hladina*": "water.Velocity"}}``, units with
``options={"units": {"water.Velocity": "m s^-1"}}``). Screen-space overlays (legends,
text) and ``Wireframe`` nodes are skipped unless ``options={"include_2d": True}`` /
``{"include_wireframe": True}``; ``options={"scale": 0.001}`` converts millimetre scenes.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from frontier_connector_gltf import gltf
from frontier_connectors import meshutil
from frontier_connectors.errors import UnsupportedSourceError
from frontier_connectors.model import (
    BaseConnector,
    Detection,
    FieldInfo,
    RawSample,
    SourceDescription,
    TimeInfo,
    TimeSelection,
    ZoneInfo,
    as_field,
)
from frontier_connectors.select import select_time_indices

EXTENSIONS = [".gltf", ".glb", ".avz"]
#: node name prefixes that mark Ansys boundary objects
_BOUNDARY_PREFIXES = ("wall", "inlet", "outlet", "opening", "symmetry", "boundary", "interface")
_WIREFRAME = ("wireframe",)


def _role(part: gltf.MeshPart) -> str:
    low = part.name.lower()
    if part.is_2d:
        return "geometry"
    if low.startswith(_BOUNDARY_PREFIXES):
        return "boundary"
    if part.mode == "lines":
        return "probes"
    return "part"


def _kind(part: gltf.MeshPart) -> str:
    return {"triangles": "surface", "lines": "mesh", "points": "point_cloud"}[part.mode]


def _unique_names(parts: list[gltf.MeshPart]) -> list[str]:
    seen: dict[str, int] = {}
    names: list[str] = []
    for p in parts:
        base = p.name
        n = seen.get(base, 0)
        seen[base] = n + 1
        names.append(base if n == 0 else f"{base} ({n + 1})")
    return names


def _variable_name(zone: str, variables: Mapping[str, str] | None, default: str) -> str:
    if variables:
        for pattern, name in variables.items():
            if fnmatch.fnmatchcase(zone, pattern) or fnmatch.fnmatchcase(
                zone.lower(), pattern.lower()
            ):
                return str(name)
    return default


def _selected(doc: gltf.Document, opts: Mapping[str, Any]) -> list[tuple[str, gltf.MeshPart]]:
    names = _unique_names(doc.parts)
    out: list[tuple[str, gltf.MeshPart]] = []
    for name, part in zip(names, doc.parts, strict=True):
        if part.is_2d and not opts.get("include_2d"):
            continue
        if part.name.lower().startswith(_WIREFRAME) and not opts.get("include_wireframe"):
            continue
        if part.n_points == 0:
            continue
        out.append((name, part))
    return out


class GltfConnector(BaseConnector):
    id = "gltf"
    name = "glTF / Ansys Viewer (AVZ)"
    formats = ["gltf", "glb", "avz"]
    vendor = "Khronos (open format); Ansys Viewer export"
    license = "Apache-2.0"
    extensions = EXTENSIONS
    maturity = "verified-synthetic"
    temporal = ["steady"]
    kinds = ["surface", "mesh", "point_cloud"]
    export_help = (
        "CFD-Post / Mechanical: File > Export > Ansys Viewer File (.avz) keeps the coloured "
        "surfaces, streamlines and vectors of the current view with their physical values. "
        "Any tool that writes glTF 2.0 (ParaView, Blender, trimesh) works too."
    )
    status_note = (
        "glTF 2.0 and the glTF 1.0 dialect inside .avz; vertex colours and one-component "
        "custom attributes become fields. Animations and textures are not read."
    )

    def detect(self, path: Path) -> Detection | None:
        path = Path(path)
        if not path.is_file():
            return None
        fmt = gltf.sniff(path)
        ext = gltf.Path(path).suffix.lower()
        if fmt is None:
            return None
        confidence = 1.0 if fmt in ("glb", "avz") else (0.9 if ext == ".gltf" else 0.6)
        notes = [f"{fmt} ({'Ansys Viewer' if fmt == 'avz' else 'glTF'})"]
        return Detection(self.id, path, confidence, format=fmt, notes=notes)

    def describe(
        self, path: Path, *, options: Mapping[str, Any] | None = None
    ) -> SourceDescription:
        opts = dict(options or {})
        path = Path(path)
        doc = gltf.load(path)
        scale = float(opts.get("scale") or 1.0)
        variables = opts.get("variables")
        units = dict(opts.get("units") or {})
        default_var = str(opts.get("scalar_name") or "legend")
        d = SourceDescription(
            connector_id=self.id,
            path=path,
            format=doc.format,
            solver=_solver_of(doc),
            domain="cfd" if doc.format == "avz" else "other",
            time=TimeInfo(values=[], units="s"),
        )
        d.units = {"length": doc.units or ("m" if scale == 1.0 else "scaled")}
        d.metadata.update(
            gltf_version=doc.version,
            asset=doc.asset,
            scene=doc.scene_name,
            cameras=doc.cameras,
            extensions_used=doc.extensions_used,
            n_parts=len(doc.parts),
        )
        fields: dict[str, FieldInfo] = {}
        for name, part in _selected(doc, opts):
            pts = part.points * scale if scale != 1.0 else part.points
            kind = _kind(part)
            zone = ZoneInfo(
                name=name,
                kind=kind,
                role=_role(part),
                n_points=part.n_points,
                n_cells=part.n_cells,
                dim=3,
                cell_types=(
                    {"triangle": part.n_cells}
                    if kind == "surface"
                    else {"line": part.n_cells}
                    if kind == "mesh"
                    else {}
                ),
                bounds=meshutil.bounds(pts),
                default=True,
            )
            d.zones.append(zone)
            if part.colors is not None:
                fields.setdefault(
                    "color",
                    FieldInfo("color", "point", 3, "", ["r", "g", "b"], time_dependent=False),
                )
                if fields["color"].zones is not None:
                    fields["color"].zones.append(name)
            for sname in part.scalars:
                vname = _variable_name(name, variables, default_var if sname == "legend" else sname)
                info = fields.setdefault(
                    vname,
                    FieldInfo(
                        vname,
                        "point",
                        1,
                        str(units.get(vname, "")),
                        time_dependent=False,
                        description=(
                            "colour variable of the Ansys export (physical values; legend "
                            f"range {part.scalar_range})"
                            if sname == "legend"
                            else f"custom attribute _{sname.upper()}"
                        ),
                        zones=[],
                    ),  # fmt: skip
                )
                if info.zones is not None and name not in info.zones:
                    info.zones.append(name)
            if part.scalar_range is not None:
                d.metadata.setdefault("legend_ranges", {})[name] = list(part.scalar_range)
        d.fields = list(fields.values())
        skipped = len(doc.parts) - len(_selected(doc, opts))
        if skipped:
            d.warnings.append(
                f"{skipped} overlay/wireframe node(s) skipped (options include_2d / "
                "include_wireframe read them)"
            )
        return d

    def read(
        self,
        path: Path,
        *,
        zones: Sequence[str] | None = None,
        fields: Sequence[str] | None = None,
        times: TimeSelection = None,
        options: Mapping[str, Any] | None = None,
    ) -> Iterator[RawSample]:
        opts = dict(options or {})
        path = Path(path)
        select_time_indices([], times)  # steady: validates the selection only
        doc = gltf.load(path)
        selected = _selected(doc, opts)
        if zones is not None:
            wanted = set(zones)
            selected = [(n, p) for n, p in selected if n in wanted or p.name in wanted]
            if not selected:
                raise UnsupportedSourceError(f"{path}: none of the zones {list(zones)} found")
        scale = float(opts.get("scale") or 1.0)
        variables = opts.get("variables")
        units = dict(opts.get("units") or {})
        default_var = str(opts.get("scalar_name") or "legend")
        base_id = meshutil.default_sample_id(path)
        n_zones = len(selected)
        for name, part in selected:
            pts = (part.points * scale).astype(np.float32) if scale != 1.0 else part.points
            kind = _kind(part)
            sample = RawSample(
                id=meshutil.zone_sample_id(base_id, name, n_zones),
                kind=kind,
                zone=name,
                points=np.ascontiguousarray(pts, dtype=np.float32),
            )
            if kind == "surface":
                sample.faces = np.ascontiguousarray(part.indices, dtype=np.int32)
            elif kind == "mesh":
                segs = np.ascontiguousarray(part.indices, dtype=np.int32)
                sample.cells = segs
                sample.cell_types = np.full(len(segs), meshutil.VTK_LINE, dtype=np.uint8)
                sample.static["line_id"] = as_field(
                    gltf.polyline_ids(segs, part.n_points), "cell", description="polyline id"
                )
            want = set(fields) if fields is not None else None
            if part.colors is not None and (want is None or "color" in want):
                sample.fields["color"] = as_field(
                    part.colors, "point", component_names=["r", "g", "b"]
                )
            if part.normals is not None and (want is not None and "normal" in want):
                sample.fields["normal"] = as_field(
                    part.normals, "point", component_names=["x", "y", "z"]
                )
            for sname, values in part.scalars.items():
                vname = _variable_name(name, variables, default_var if sname == "legend" else sname)
                if want is not None and vname not in want and sname not in want:
                    continue
                sample.fields[vname] = as_field(values, "point", units=str(units.get(vname, "")))
            sample.metadata = {
                "solver": _solver_of(doc),
                "source": {"format": doc.format, "gltf_version": doc.version, "file": path.name},
                "zone_role": _role(part),
                "node_name": part.node_name,
                "primitive": part.mode,
                "material": part.material,
                "units": {"length": doc.units or "m"},
            }
            if part.scalar_range is not None:
                sample.metadata["legend_range"] = list(part.scalar_range)
            yield sample


def _solver_of(doc: gltf.Document) -> str:
    gen = str(doc.asset.get("generator", ""))
    if doc.format == "avz":
        return "Ansys (Viewer export)"
    return gen or "unknown"
