# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual SDK signatures and VTK reader without a paid account."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import allsolve
import h5py
import numpy as np
import pytest
from frontier_connector_allsolve.importer import AllsolveImporter

from frontier_connectors.cloud import SIDECAR
from frontier_connectors.errors import ConnectorError
from frontier_connectors.importers import run_import


def test_plan_and_cache(tmp_path, monkeypatch):
    imp = AllsolveImporter()
    source = tmp_path / "example.allsolve.json"
    source.write_text('{"project_id":"p","simulation_id":"s","field":"T","step":-1}')
    monkeypatch.delenv("ALLSOLVE_HOST", raising=False)
    assert imp.plan(str(source))[-1].params == {"name": "T", "sweep_index": 0, "step_index": -1}
    with pytest.raises(ConnectorError):
        imp.plan("p/s")
    for sweep in [-1, "1.5", True]:
        with pytest.raises(ConnectorError):
            imp.plan("p/s", options={"field": "T", "sweep": sweep})
    c = imp.connector
    ref = c.reference(str(source))
    assert c._download_dir(source, ref) != c._download_dir(source, dict(ref, step=0))
    source.write_text('{"api_url":"https://untrusted.invalid","field":"T"}')
    with pytest.raises(ConnectorError):
        imp.plan(str(source))


def write_partition(path: Path, offset: int) -> None:
    with h5py.File(path, "w") as f:
        group = f.create_group("VTKHDF")
        group.attrs["Type"] = np.bytes_("UnstructuredGrid")
        group.attrs["Version"] = [1, 0]
        group["NumberOfPoints"] = [3]
        group["NumberOfCells"] = [1]
        group["NumberOfConnectivityIds"] = [3]
        group["Points"] = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) + offset
        group["Offsets"] = [0, 3]
        group["Connectivity"] = [0, 1, 2]
        group["Types"] = np.array([5], dtype=np.uint8)
        group.create_group("PointData")["Temperature"] = np.array([300.0, 301.0, 302.0]) + offset


def test_download_and_read_offline(tmp_path, monkeypatch):
    imp = AllsolveImporter()
    keys = {"ALLSOLVE_ACCESS_KEY": "fake-access-key", "ALLSOLVE_SECRET_KEY": "fake-secret-key"}
    monkeypatch.setattr("frontier_connectors.cloud.secret", keys.get)
    monkeypatch.setattr("frontier_connectors.credentials.secret", keys.get)

    def save(name, output_dir, sweep_index, step_index):
        assert (name, sweep_index, step_index) == ("Temperature", 2, -1)
        files = [Path(output_dir) / f"T_{i}.hdf" for i in range(2)]
        for i, path in enumerate(files):
            write_partition(path, i)
        return list(map(str, files))

    with patch("allsolve.Client", autospec=True) as factory:
        client = factory.return_value.__enter__.return_value
        project = create_autospec(allsolve.Project, instance=True)
        client.get_projects.return_value = [SimpleNamespace(id="p", name="demo")]
        assert imp.list_remote("projects")[0]["id"] == "p"
        client.get_projects.assert_called_once_with(
            page=1, project_type_filter=allsolve.ProjectTypeFilter.ALL, demo=None
        )
        client.get_project.return_value = project
        simulation = create_autospec(allsolve.Simulation, instance=True)
        project.get_simulation.return_value = simulation
        simulation.get_output_data.return_value.get_simulation_job_id.return_value = "job-1"
        simulation.get_output_data.return_value.get_step_label.return_value = "0.5 s"
        simulation.save_output_field.side_effect = save
        result = run_import(
            "allsolve",
            "p/s",
            tmp_path / "dataset",
            download_dir=tmp_path / "raw",
            options={"field": "Temperature", "sweep": 2, "step": -1},
        )
        dest = Path(result["downloaded"])
        assert (tmp_path / "dataset" / "manifest.json").is_file()
        assert factory.call_args.kwargs["dotenv_file"] is None
        assert factory.call_args.kwargs["api_secret"] == keys["ALLSOLVE_SECRET_KEY"]
        simulation.run.assert_not_called()
        factory.side_effect = RuntimeError("fake-secret-key signed-url")
        with pytest.raises(ConnectorError) as err:
            imp.list_remote("projects")
        assert "signed-url" not in str(err.value)
    assert all(v not in (dest / SIDECAR).read_text() for v in keys.values())
    assert imp.connector.detect(dest)
    desc = imp.connector.describe(dest)
    assert len(desc.zones) == 2
    assert desc.metadata["cloud"]["job_id"] == "job-1"
    assert desc.metadata["cloud"]["selection"]["step_index"] == -1
    assert "Temperature" in [f.name for f in desc.fields]
    samples = list(imp.connector.read(dest))
    assert samples[0].metadata["cloud"]["selection"]["step_label"] == "0.5 s"
    assert len(samples) == 2
    assert len({s.id for s in samples}) == 2
    for i, sample in enumerate(samples):
        np.testing.assert_array_equal(
            sample.fields["Temperature"].data.ravel(), np.array([300.0, 301.0, 302.0]) + i
        )


def test_missing_secret_prevents_network(monkeypatch, tmp_path):
    monkeypatch.setattr("frontier_connectors.cloud.secret", {"ALLSOLVE_ACCESS_KEY": "access"}.get)
    with (
        patch("allsolve.Client") as client,
        pytest.raises(ConnectorError, match="ALLSOLVE_SECRET_KEY"),
    ):
        AllsolveImporter().fetch("p/s", tmp_path, options={"field": "T"})
    client.assert_not_called()
    assert not (tmp_path / SIDECAR).exists()
