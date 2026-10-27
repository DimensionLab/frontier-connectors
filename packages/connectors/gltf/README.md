# frontier-connector-gltf

Reads glTF 2.0 / GLB scenes and the glTF 1.0 scenes inside Ansys Viewer `.avz` files
(CFD-Post, Mechanical, Workbench). Every node primitive becomes one zone: triangles are a
`surface` sample, line segments (streamlines, vectors, wireframes) a `mesh` sample of line
cells with a `line_id` static field, points a `point_cloud`.

## Install

```bash
python -m frontier_connectors plugins install gltf
python -m frontier_connectors plugins info gltf
```

## Status

**`gltf`** (`verified-synthetic`): glTF 2.0 (`.gltf` with external or data-URI buffers, `.glb`)
and the Ansys glTF 1.0 dialect in `.avz` zips. Vertex colours (`COLOR_0`) become the field
`color`; one-component custom attributes (`_PRESSURE`) become scalar fields; the Ansys colour
variable, written as a one-component texture coordinate holding the physical values, becomes
a scalar (`legend` unless named) with its legend range in the sample metadata. Node
transforms are applied. Animations, textures, morph targets, skins and sparse accessors are
not read. Verified on synthetic files and on exports from CFD-Post.

## Getting the data out

CFD-Post or Mechanical: File > Export > Ansys Viewer File (.avz). The export keeps the
coloured surfaces, isosurfaces, planes, streamlines and vectors of the current view with their
values and legend ranges, without a licence on the reading side. ParaView: File > Export
Scene (.gltf / .glb). Blender and trimesh write glTF 2.0 directly.

## Options

| option              | meaning                                                                |
| ------------------- | ---------------------------------------------------------------------- |
| `variables`         | `{"zone glob": "field name"}` names the Ansys colour variable per zone |
| `units`             | `{"field name": "m s^-1"}` units recorded for the fields               |
| `scalar_name`       | default name of the Ansys colour variable (`legend`)                   |
| `scale`             | multiply coordinates (0.001 for a millimetre scene)                    |
| `include_2d`        | also read screen-space overlays (legends, text)                        |
| `include_wireframe` | also read `Wireframe` nodes                                            |

## Requirements and licence

Licence: Apache-2.0. No optional packages: numpy only.
