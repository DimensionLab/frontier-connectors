# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sys

import numpy as np
import pytest
from frontier_connector_geometry import design
from frontier_connector_geometry.connector import read_geometry


def definition():
    return {
        "command": [sys.executable],
        "objective": {"key": "head_loss", "direction": "minimize", "unit": "m"},
        "quality_checks": ["mass_balance", "finite_fields"],
        "constraints": [{"key": "speed", "unit": "m/s", "max": 8}],
    }


def result(value=2, unit="m"):
    return {
        "metrics": {
            "head_loss": {"value": value, "unit": unit},
            "speed": {"value": 3, "unit": "m/s"},
        },
        "checks": {"mass_balance": True, "finite_fields": True},
    }


@pytest.mark.parametrize("value,unit", [(float("nan"), "m"), (2, "mm")])
def test_units_and_finite_objectives(value, unit):
    with pytest.raises(ValueError):
        design.result_score(result(value, unit), definition())


def test_failed_physics_and_constraints_never_win():
    data = result(-999)
    data["checks"]["mass_balance"] = False
    with pytest.raises(ValueError):
        design.result_score(data, definition())
    data = result(-999)
    data["metrics"]["speed"]["value"] = 9
    with pytest.raises(ValueError):
        design.result_score(data, definition())


def test_maximization_and_adaptive_refinement():
    recipe = definition()
    recipe["objective"]["direction"] = "maximize"
    assert design.result_score(result(4), recipe) == -4
    assert design.propose([], 8) == 0
    history = [{"trim_m": 0, "score": 5, "status": "passed"}]
    assert design.propose(history, 8) == 8
    history.append({"trim_m": 8, "score": 1, "status": "passed"})
    assert design.propose(history, 8) == 4
    history.append({"trim_m": 4, "score": 0, "status": "passed"})
    assert design.propose(history, 8) in (2, 6)


def test_identifiers_and_lock(tmp_path):
    with pytest.raises(ValueError):
        design.study_path(tmp_path, "../../private")
    with design.locked(tmp_path), pytest.raises(ValueError), design.locked(tmp_path):
        pass


@pytest.mark.parametrize("bounds", [{"max": float("nan")}, {"min": 5, "max": 2}, {}])
def test_invalid_constraint_cannot_disable_acceptance_gate(tmp_path, bounds):
    recipe = definition()
    recipe["constraints"] = [{"key": "speed", "unit": "m/s", **bounds}]
    (tmp_path / "solver.json").write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="bounds"):
        design.recipe(tmp_path, "solver")


def test_coincident_selection_must_be_complete(tmp_path):
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    design.write_json(recipes / "solver.json", definition())
    folder = tmp_path / "study"
    folder.mkdir()
    faces = [
        {"id": index, "bounds_m": [[0, 0, 0], [1, 10, 2]], "coincident_faces": [0, 1]}
        for index in (0, 1)
    ]
    design.write_json(folder / "study.json", {"faces": faces, "candidates": []})
    with pytest.raises(ValueError, match="coincident"):
        design.configure(
            folder,
            {"faces": [0], "axis": 1, "maximum_m": 8, "evaluations": 3, "recipe": "solver"},
            recipes,
        )


def test_cancel_stops_solver_before_completion(tmp_path):
    cancel = tmp_path / "cancel"
    cancel.touch()
    with pytest.raises(InterruptedError):
        design.run_solver(
            {"command": [sys.executable, "-c", "import time; time.sleep(30)"]}, tmp_path, cancel
        )


def make_cad(path):
    pytest.importorskip("OCP")
    import importlib

    brep_builder = importlib.import_module("OCP.BRep").BRep_Builder
    brepbuilderapi_makeface = importlib.import_module("OCP.BRepBuilderAPI").BRepBuilderAPI_MakeFace
    gp_dir = importlib.import_module("OCP.gp").gp_Dir
    gp_pln = importlib.import_module("OCP.gp").gp_Pln
    gp_pnt = importlib.import_module("OCP.gp").gp_Pnt
    ifselect_retdone = importlib.import_module("OCP.IFSelect").IFSelect_RetDone
    stepcontrol_asis = importlib.import_module("OCP.STEPControl").STEPControl_AsIs
    stepcontrol_writer = importlib.import_module("OCP.STEPControl").STEPControl_Writer
    topods_compound = importlib.import_module("OCP.TopoDS").TopoDS_Compound

    shape = topods_compound()
    builder = brep_builder()
    builder.MakeCompound(shape)
    for z in (0, 1000):
        face = brepbuilderapi_makeface(
            gp_pln(gp_pnt(0, 0, z), gp_dir(0, 0, 1)), 0, 2000, 0, 10000
        ).Face()
        builder.Add(shape, face)
    writer = stepcontrol_writer()
    writer.Transfer(shape, stepcontrol_asis)
    assert writer.Write(str(path)) == ifselect_retdone


def test_native_cad_units_selection_and_protected_faces(tmp_path):
    path = tmp_path / "two-parts.step"
    make_cad(path)
    study = design.import_cad(tmp_path / "studies", path.name, path.read_bytes())
    folder = tmp_path / "studies" / study["id"]
    assert len(study["faces"]) == 2
    np.testing.assert_allclose(study["faces"][0]["bounds_m"], [[0, 0, 0], [2, 10, 0]])
    study["selection"] = {
        "faces": [0],
        "axis": 1,
        "maximum_m": 8,
        "evaluations": 3,
        "recipe": "solver",
    }
    target = folder / "trim.step"
    design.cad_candidate(folder, study, 4, target)
    part = read_geometry(target)[0]
    ids = part.cell_fields["cad_face"].data.reshape(-1)
    changed = part.points[np.unique(part.faces[ids == 0])] * 0.001
    protected = part.points[np.unique(part.faces[ids == 1])] * 0.001
    assert changed[:, 1].max() == pytest.approx(6)
    assert protected[:, 1].max() == pytest.approx(10)
    assert design.digest(folder / study["source"]) == study["source_sha256"]
    with pytest.raises(ValueError):
        design.cad_candidate(folder, study, 9, target)


def test_complete_loop_is_measured_and_durable(tmp_path, monkeypatch):
    path = tmp_path / "two-parts.step"
    make_cad(path)
    study = design.import_cad(tmp_path / "studies", path.name, path.read_bytes())
    folder = tmp_path / "studies" / study["id"]
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    design.write_json(recipes / "solver.json", definition())
    design.configure(
        folder,
        {"faces": [0], "axis": 1, "maximum_m": 8, "evaluations": 5, "recipe": "solver"},
        recipes,
    )

    def simulation(_definition, candidate, _cancel):
        request = json.loads((candidate / "request.json").read_text())
        assert request["candidate_sha256"] == design.digest(candidate / "candidate.step")
        return result((request["trim_m"] - 4) ** 2)

    monkeypatch.setattr(design, "run_solver", simulation)
    finished = design.run(folder, recipes)
    assert finished["status"] == "completed"
    assert finished["best"] == "candidate-002"
    assert len(finished["candidates"]) == 5
    assert design.read_json(folder / "study.json") == finished
    with pytest.raises(ValueError):
        design.configure(folder, finished["selection"], recipes)


def test_recipe_change_is_rejected_before_any_simulation(tmp_path):
    path = tmp_path / "two-parts.step"
    make_cad(path)
    study = design.import_cad(tmp_path / "studies", path.name, path.read_bytes())
    folder = tmp_path / "studies" / study["id"]
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    design.write_json(recipes / "solver.json", definition())
    design.configure(
        folder,
        {"faces": [0], "axis": 1, "maximum_m": 8, "evaluations": 3, "recipe": "solver"},
        recipes,
    )
    changed = definition()
    changed["objective"]["direction"] = "maximize"
    design.write_json(recipes / "solver.json", changed)
    with pytest.raises(ValueError, match="recipe changed"):
        design.run(folder, recipes)

    design.write_json(recipes / "solver.json", definition())
    (folder / "submitted").touch()
    with pytest.raises(ValueError, match="submission"):
        design.configure(folder, design.read_json(folder / "study.json")["selection"], recipes)


def test_height_protection_preserves_selected_lower_surface(tmp_path):
    path = tmp_path / "two-parts.step"
    make_cad(path)
    study = design.import_cad(tmp_path / "studies", path.name, path.read_bytes())
    folder = tmp_path / "studies" / study["id"]
    study["selection"] = {
        "faces": [0, 1], "axis": 1, "maximum_m": 8,
        "protected_below_z_m": 0.5, "evaluations": 3, "recipe": "solver",
    }
    target = folder / "trim.step"
    design.cad_candidate(folder, study, 4, target)
    part = read_geometry(target)[0]
    points = part.points * 0.001
    assert points[points[:, 2] < 0.5, 1].max() == pytest.approx(10)
    assert points[points[:, 2] > 0.5, 1].max() == pytest.approx(6)


def test_failed_baseline_stops_before_paid_candidates(tmp_path, monkeypatch):
    path = tmp_path / "two-parts.step"
    make_cad(path)
    study = design.import_cad(tmp_path / "studies", path.name, path.read_bytes())
    folder = tmp_path / "studies" / study["id"]
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    design.write_json(recipes / "solver.json", definition())
    design.configure(
        folder,
        {"faces": [0], "axis": 1, "maximum_m": 8, "evaluations": 5, "recipe": "solver"},
        recipes,
    )
    invalid = result()
    invalid["checks"]["mass_balance"] = False
    monkeypatch.setattr(design, "run_solver", lambda *_: invalid)
    finished = design.run(folder, recipes)
    assert finished["status"] == "failed"
    assert finished["best"] is None
    assert len(finished["candidates"]) == 1
