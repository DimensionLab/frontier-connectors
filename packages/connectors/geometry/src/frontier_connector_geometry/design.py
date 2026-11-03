# SPDX-License-Identifier: Apache-2.0
"""CAD design studies. Solver recipes are installed by administrators, never by uploads.

Each solver receives candidate.step and request.json and writes result.json. The result
contains SI metrics and explicit quality checks. A failed simulation cannot win a study.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .connector import read_geometry


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    faces: list[int] = Field(min_length=1, max_length=10000)
    axis: int = Field(ge=0, le=2)
    maximum_m: float = Field(gt=0)
    protected_below_z_m: float | None = None
    evaluations: int = Field(default=8, ge=3, le=100)
    recipe: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")

    @model_validator(mode="after")
    def unique_faces(self) -> Selection:
        if min(self.faces) < 0 or len(set(self.faces)) != len(self.faces):
            raise ValueError("Select distinct CAD faces")
        return self


def write_json(path: Path, value: Any) -> None:
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def study_path(root: Path, ident: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", ident):
        raise ValueError("Invalid design study identifier")
    path = root / ident
    if not (path / "study.json").is_file():
        raise ValueError("Design study not found")
    return path


@contextlib.contextmanager
def locked(folder: Path):
    with (folder / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise ValueError("This study already has an operation running") from e
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def import_cad(root: Path, name: str, data: bytes) -> dict:
    ext = Path(name).suffix.lower()
    if ext not in (".step", ".stp", ".iges", ".igs"):
        raise ValueError("Choose STEP or IGES CAD with declared units")
    if not data or len(data) > 32 * 1024 * 1024:
        raise ValueError("CAD upload must be between 1 byte and 32 MiB")
    ident = uuid.uuid4().hex
    folder = root / ident
    folder.mkdir(parents=True)
    source = folder / ("source" + ext)
    source.write_bytes(data)
    try:
        parts = read_geometry(source, {"tessellator": "ocp"})
        part = parts[0]
        # OCCT STEP/IGES readers convert declared source units to millimetres.
        points = np.asarray(part.points, dtype=float) * 0.001
        if not np.isfinite(points).all() or len(part.faces) > 1_000_000:
            raise ValueError("CAD preview exceeds one million triangles or has invalid coordinates")
        ids = np.asarray(part.cell_fields["cad_face"].data).reshape(-1).astype(int)
        faces = []
        identical: dict[str, list[int]] = {}
        order = np.argsort(ids, kind="stable")
        unique, starts = np.unique(ids[order], return_index=True)
        for face_id, indices in zip(unique, np.split(order, starts[1:]), strict=True):
            face = int(face_id)
            vertices = points[np.unique(part.faces[indices])]
            triangles = np.round(points[part.faces[indices]], 8)
            canonical = sorted(tuple(sorted(tuple(p) for p in tri)) for tri in triangles)
            fingerprint = hashlib.sha256(np.asarray(canonical).tobytes()).hexdigest()
            identical.setdefault(fingerprint, []).append(face)
            faces.append(
                {
                    "id": face,
                    "name": f"Face {face + 1}",
                    "bounds_m": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
                }
            )
        groups = {face: group for group in identical.values() for face in group}
        for face in faces:
            face["coincident_faces"] = groups[face["id"]]
        mesh = {
            "points": points.tolist(),
            "faces": part.faces.tolist(),
            "fields": {},
            "face_ids": ids.tolist(),
            "coincident_faces": {str(face): group for face, group in groups.items()},
        }
        write_json(folder / "preview.json", mesh)
        study = {
            "id": ident,
            "name": Path(name).name[:200],
            "status": "draft",
            "source": source.name,
            "source_sha256": digest(source),
            "units": "m",
            "faces": faces,
            "selection": None,
            "candidates": [],
            "best": None,
            "operation": "Trim selected CAD surfaces from their maximum coordinate",
            "created_at": time.time(),
        }
        write_json(folder / "study.json", study)
        return study
    except Exception:
        # A failed import is not a usable study; the original caller retains their file.
        import shutil

        shutil.rmtree(folder)
        raise


def recipe(root: Path, ident: str) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", ident):
        raise ValueError("Invalid solver recipe")
    value = read_json(root / (ident + ".json"))
    if not isinstance(value.get("command"), list) or not value["command"]:
        raise ValueError("Solver recipe has no command")
    if any(not isinstance(arg, str) or not arg or "\0" in arg for arg in value["command"]):
        raise ValueError("Solver command must contain nonempty string arguments")
    objective = value["objective"]
    if objective["direction"] not in ("minimize", "maximize") or not objective.get("unit"):
        raise ValueError("Solver objective must declare direction and SI units")
    checks = value.get("quality_checks")
    if not isinstance(checks, list) or not checks or any(
        not isinstance(check, str) or not check for check in checks
    ):
        raise ValueError("Solver recipe must require explicit quality checks")
    for constraint in value.get("constraints", []):
        bounds = [constraint[k] for k in ("min", "max") if k in constraint]
        if not bounds or any(
            isinstance(bound, bool) or not isinstance(bound, (int, float))
            or not math.isfinite(bound) for bound in bounds
        ) or constraint.get("min", -math.inf) > constraint.get("max", math.inf):
            raise ValueError("Constraint bounds must be finite and ordered")
        if not constraint.get("key") or not constraint.get("unit"):
            raise ValueError("Constraints must declare a metric and SI units")
    return value


def configure(folder: Path, settings: dict, recipes: Path) -> dict:
    selection = Selection.model_validate(settings)
    definition = recipe(recipes, selection.recipe)
    with locked(folder):
        study = read_json(folder / "study.json")
        if study["candidates"] or (folder / "submitted").exists():
            raise ValueError(
                "Start a new study to change the geometry or objective after submission"
            )
        known = {face["id"]: face for face in study["faces"]}
        if not set(selection.faces).issubset(known):
            raise ValueError("Selection contains a face outside this CAD import")
        for face in selection.faces:
            if not set(known[face].get("coincident_faces", [face])).issubset(selection.faces):
                raise ValueError("Select all coincident copies of an editable CAD surface")
        axis = selection.axis
        lo = min(known[i]["bounds_m"][0][axis] for i in selection.faces)
        hi = max(known[i]["bounds_m"][1][axis] for i in selection.faces)
        if selection.maximum_m >= hi - lo:
            raise ValueError("Maximum trim must be smaller than the selected extent")
        study.update(
            selection=selection.model_dump(),
            status="ready",
            objective=definition["objective"],
            recipe_sha256=digest(recipes / (selection.recipe + ".json")),
        )
        write_json(folder / "study.json", study)
        return study


def cad_candidate(folder: Path, study: dict, amount_m: float, destination: Path) -> None:
    """Cut only selected faces; original BREP surfaces are reused for protected faces.

    Output is a CAD surface compound. It is intentionally not labelled a watertight solid:
    a solver recipe must validate/sew its domain before evaluating it.
    """
    import importlib

    brep_builder = importlib.import_module("OCP.BRep").BRep_Builder
    brepalgoapi_cut = importlib.import_module("OCP.BRepAlgoAPI").BRepAlgoAPI_Cut
    brepprimapi_makebox = importlib.import_module("OCP.BRepPrimAPI").BRepPrimAPI_MakeBox
    gp_pnt = importlib.import_module("OCP.gp").gp_Pnt
    ifselect_retdone = importlib.import_module("OCP.IFSelect").IFSelect_RetDone
    igescontrol_reader = importlib.import_module("OCP.IGESControl").IGESControl_Reader
    stepcontrol_asis = importlib.import_module("OCP.STEPControl").STEPControl_AsIs
    stepcontrol_reader = importlib.import_module("OCP.STEPControl").STEPControl_Reader
    stepcontrol_writer = importlib.import_module("OCP.STEPControl").STEPControl_Writer
    topabs_face = importlib.import_module("OCP.TopAbs").TopAbs_FACE
    topexp_explorer = importlib.import_module("OCP.TopExp").TopExp_Explorer
    topods_compound = importlib.import_module("OCP.TopoDS").TopoDS_Compound

    source = folder / study["source"]
    if digest(source) != study["source_sha256"]:
        raise ValueError("The immutable CAD source has changed")
    selection = Selection.model_validate(study["selection"])
    if not math.isfinite(amount_m) or not 0 <= amount_m <= selection.maximum_m:
        raise ValueError("Candidate exceeds the selected design bounds")
    reader = stepcontrol_reader() if source.suffix in (".step", ".stp") else igescontrol_reader()
    if reader.ReadFile(str(source)) != ifselect_retdone:
        raise ValueError("Could not reopen the original CAD")
    reader.TransferRoots()
    shape = reader.OneShape()
    if amount_m > 0:
        selected = [face for face in study["faces"] if face["id"] in selection.faces]
        lo = np.min([f["bounds_m"][0] for f in selected], axis=0) * 1000
        hi = np.max([f["bounds_m"][1] for f in selected], axis=0) * 1000
        lo[selection.axis] = hi[selection.axis] - amount_m * 1000
        if selection.protected_below_z_m is not None:
            lo[2] = max(lo[2], selection.protected_below_z_m * 1000)
            if lo[2] >= hi[2]:
                raise ValueError("Selected surfaces are entirely below the protected elevation")
        # Extend the cutter only in the transverse directions to cover entire surface edges.
        for axis in range(3):
            if axis != selection.axis and not (
                axis == 2 and selection.protected_below_z_m is not None
            ):
                lo[axis] -= 1
            hi[axis] += 1
        cutter = brepprimapi_makebox(gp_pnt(*lo), gp_pnt(*hi)).Shape()
        builder = brep_builder()
        compound = topods_compound()
        builder.MakeCompound(compound)
        explorer = topexp_explorer(shape, topabs_face)
        index = 0
        while explorer.More():
            face = explorer.Current()
            if index in selection.faces:
                cut = brepalgoapi_cut(face, cutter)
                cut.Build()
                if not cut.IsDone():
                    raise ValueError(f"Boolean trim failed on face {index + 1}")
                face = cut.Shape()
            builder.Add(compound, face)
            index += 1
            explorer.Next()
        shape = compound
    writer = stepcontrol_writer()
    if writer.Transfer(shape, stepcontrol_asis) != ifselect_retdone:
        raise ValueError("Could not transfer the CAD candidate")
    if writer.Write(str(destination)) != ifselect_retdone:
        raise ValueError("Could not save the CAD candidate")


def result_score(result: dict, definition: dict) -> float:
    checks = result.get("checks", {})
    if any(checks.get(key) is not True for key in definition["quality_checks"]):
        raise ValueError("Simulation did not pass all required quality checks")
    objective = definition["objective"]
    metric = result["metrics"][objective["key"]]
    value = float(metric["value"])
    if not math.isfinite(value) or metric["unit"] != objective["unit"]:
        raise ValueError("Simulation returned a non-finite value or incompatible units")
    for constraint in definition.get("constraints", []):
        item = result["metrics"][constraint["key"]]
        actual = float(item["value"])
        if (
            item["unit"] != constraint["unit"]
            or not math.isfinite(actual)
            or actual < constraint.get("min", -math.inf)
            or actual > constraint.get("max", math.inf)
        ):
            raise ValueError(f"Constraint failed: {constraint['key']}")
    return value if objective["direction"] == "minimize" else -value


def propose(candidates: list[dict], maximum: float) -> float:
    """Deterministic adaptive interval refinement, retaining exploration after failures."""
    if not candidates:
        return 0.0
    xs = sorted({c["trim_m"] for c in candidates})
    if maximum not in xs:
        return maximum
    valid = [c for c in candidates if c["status"] == "passed"]
    if valid:
        best = min(valid, key=lambda c: c["score"])["trim_m"]
        adjacent = [(a, b) for a, b in zip(xs, xs[1:], strict=False) if a <= best <= b]
    else:
        adjacent = []
    intervals = adjacent or list(zip(xs, xs[1:], strict=False))
    a, b = max(intervals, key=lambda pair: pair[1] - pair[0])
    return (a + b) / 2


def run_solver(definition: dict, candidate: Path, cancel: Path) -> dict:
    args = [str(arg).replace("{candidate}", str(candidate)) for arg in definition["command"]]
    timeout = min(86400, max(1, int(definition.get("timeout_s", 1800))))
    with (candidate / "solver.log").open("wb") as log:
        process = subprocess.Popen(
            args, cwd=candidate, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                if cancel.exists():
                    raise InterruptedError("Optimization cancelled")
                if time.monotonic() > deadline:
                    raise TimeoutError("Simulation exceeded the recipe time limit")
                time.sleep(0.2)
            if process.returncode:
                raise ValueError(
                    f"Simulation exited with code {process.returncode}; inspect solver.log"
                )
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    return read_json(candidate / "result.json")


def run(folder: Path, recipes: Path) -> dict:
    with locked(folder):
        study = read_json(folder / "study.json")
        selection = Selection.model_validate(study["selection"])
        definition = recipe(recipes, selection.recipe)
        if digest(recipes / (selection.recipe + ".json")) != study["recipe_sha256"]:
            raise ValueError("Solver recipe changed; create a new study to keep results comparable")
        cancel = folder / "cancel"
        study["status"] = "running"
        write_json(folder / "study.json", study)
        try:
            # Interrupted evaluations are not comparable results and must not be skipped.
            if any(c["status"] == "running" for c in study["candidates"]):
                raise ValueError(
                    "Interrupted candidate requires review before starting another study"
                )
            for index in range(len(study["candidates"]), selection.evaluations):
                if cancel.exists():
                    raise InterruptedError("Optimization cancelled")
                amount = propose(study["candidates"], selection.maximum_m)
                candidate = folder / f"candidate-{index:03d}"
                candidate.mkdir()
                entry = {
                    "id": candidate.name,
                    "trim_m": amount,
                    "status": "running",
                    "started_at": time.time(),
                }
                study["candidates"].append(entry)
                write_json(folder / "study.json", study)
                try:
                    cad_candidate(folder, study, amount, candidate / "candidate.step")
                    write_json(
                        candidate / "request.json",
                        {
                            "schema": 1,
                            "length_unit": "m",
                            "trim_m": amount,
                            "selection": selection.model_dump(),
                            "source_sha256": study["source_sha256"],
                            "candidate_sha256": digest(candidate / "candidate.step"),
                            "representation": "CAD surfaces; solver must validate its fluid domain",
                        },
                    )
                    result = run_solver(definition, candidate, cancel)
                    entry.update(
                        score=result_score(result, definition), result=result, status="passed"
                    )
                except InterruptedError:
                    entry.update(status="cancelled", finished_at=time.time())
                    raise
                except (ValueError, OSError, KeyError, TimeoutError) as error:
                    entry.update(status="failed", error=str(error))
                entry["finished_at"] = time.time()
                valid = [c for c in study["candidates"] if c["status"] == "passed"]
                study["best"] = min(valid, key=lambda c: c["score"])["id"] if valid else None
                write_json(folder / "study.json", study)
                if index == 0 and entry["status"] != "passed":
                    study["error"] = (
                        "The baseline failed acceptance checks; review it before optimizing"
                    )
                    break
                if len(study["candidates"]) >= 2 and all(
                    c["status"] == "failed" for c in study["candidates"][-2:]
                ):
                    study["error"] = (
                        "Two consecutive candidates failed; "
                        "stopped to avoid repeated invalid simulations"
                    )
                    break
            study["status"] = "completed" if study["best"] and not study.get("error") else "failed"
        except InterruptedError:
            study["status"] = "cancelled"
        except Exception as error:
            study.update(status="failed", error=str(error))
            raise
        finally:
            write_json(folder / "study.json", study)
        return study


def main() -> None:
    def cancelled(_signum, _frame):
        raise InterruptedError("Optimization cancelled")

    signal.signal(signal.SIGTERM, cancelled)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["import", "configure", "run", "preview"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--id", default="")
    parser.add_argument("--recipes", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "import":
            body = json.load(sys.stdin)
            result = import_cad(
                args.root, body["name"], base64.b64decode(body["content_base64"], validate=True)
            )
        else:
            folder = study_path(args.root, args.id)
            if args.action == "configure":
                result = configure(folder, json.load(sys.stdin), args.recipes)
            elif args.action == "preview":
                amount = float(json.load(sys.stdin)["trim_m"])
                with locked(folder):
                    cad_candidate(
                        folder, read_json(folder / "study.json"), amount, folder / "preview.step"
                    )
                    parts = read_geometry(folder / "preview.step")
                    result = {
                        "points": (parts[0].points * 0.001).tolist(),
                        "faces": parts[0].faces.tolist(),
                        "fields": {},
                    }
            else:
                result = run(folder, args.recipes)
        print(json.dumps(result, allow_nan=False))
        if result.get("status") == "cancelled":
            sys.exit(130)
        if result.get("status") == "failed":
            sys.exit(2)
    except Exception as error:
        print(json.dumps({"error": str(error)}))
        sys.exit(2)


if __name__ == "__main__":
    main()
