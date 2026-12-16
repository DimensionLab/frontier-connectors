# SPDX-License-Identifier: Apache-2.0
"""Read existing Allsolve outputs. Each MPI partition is a separate spatial zone."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

from frontier_connectors import credentials, registry
from frontier_connectors.cloud import Entry, _CloudConnector, api_base_url, cache_root, safe_id
from frontier_connectors.errors import ConnectorError
from frontier_connectors.importers import PlannedCall


def _index(value: Any, minimum: int, name: str) -> int:
    if not re.fullmatch(r"-?\d{1,10}", str(value)) or int(value) < minimum:
        raise ConnectorError(f"{name} must be an integer of at least {minimum}")
    return int(value)


def _selection(ref: Mapping[str, Any]) -> dict[str, Any]:
    field = ref.get("field")
    if not isinstance(field, str) or not field.strip():
        raise ConnectorError(
            "Choose a field output", hint="Use --option field=Temperature or list:outputs."
        )
    step = ref.get("step")
    return {
        "name": field,
        "sweep_index": _index(ref.get("sweep", 0), 0, "sweep"),
        "step_index": None if step is None else _index(step, -1, "step"),
    }


def _host(ref: Mapping[str, Any]) -> str:
    host = api_base_url(
        "allsolve",
        ref,
        "https://allsolve.quanscient.com",
        service="Allsolve",
        configured=credentials.secret("ALLSOLVE_HOST"),
        configured_from="ALLSOLVE_HOST",
    )
    parts = urlsplit(host)
    if parts.username is not None or parts.query or parts.fragment or not parts.hostname:
        raise ConnectorError("Use an HTTPS Allsolve host without credentials, query or fragment")
    return host


@contextmanager
def _client(host: str, keys: Mapping[str, str]) -> Iterator[Any]:
    try:
        import allsolve
    except ImportError:
        raise ConnectorError("Install the allsolve Python SDK with the Allsolve plugin") from None

    try:
        with (
            TemporaryDirectory() as cache,
            allsolve.Client(
                api_key=keys["ALLSOLVE_ACCESS_KEY"],
                api_secret=keys["ALLSOLVE_SECRET_KEY"],
                host=host,
                dotenv_file=None,
                cache_base_dir=cache,
                _set_as_default=False,
            ) as client,
        ):
            yield client
    except ConnectorError:
        raise
    except Exception as exc:  # noqa: BLE001 - SDK errors can include signed URLs and tokens
        raise ConnectorError(
            f"Allsolve request failed ({type(exc).__name__})",
            hint="Check the key pair, host, project access and available simulation outputs.",
        ) from None


class AllsolveConnector(_CloudConnector):
    id = "allsolve"
    name = solver_name = "Quanscient Allsolve"
    vendor = "Quanscient"
    license = "Apache-2.0"
    formats = ["allsolve-reference", "allsolve-download"]
    extensions = [".allsolve.json", ".allsolve.toml"]
    requires: list[str] = []
    env_vars = ("ALLSOLVE_ACCESS_KEY", "ALLSOLVE_SECRET_KEY")
    id_key = "simulation_id"
    list_kinds = ("projects", "simulations", "outputs")
    api_reference = "https://github.com/Quanscient-Public/allsolve-sdk-python/tree/v0.5.4"
    source_help = "<project>/<simulation> --option field=NAME [--option sweep=0] [--option step=-1]"
    key_help = "Create an organization API key in Allsolve Settings and save both keys in Frontier."
    reference_help = "Use project_id, simulation_id and field in a .allsolve.json file."
    export_help = "Use python -m frontier_connectors import allsolve " + source_help + " --out ds"
    status_note = "Experimental. Reads existing VTKHDF field outputs. Live validation pending."

    def parse_source(self, source: str) -> dict[str, Any]:
        parts = source.split("/")
        if len(parts) != 2:
            raise ConnectorError(
                "Expected an Allsolve project and simulation", hint=self.source_help
            )
        return {
            "project_id": safe_id(parts[0], "project_id"),
            "simulation_id": safe_id(parts[1], "simulation_id"),
        }

    def _plan(self, ref: Mapping[str, Any], listing: str | None) -> list[PlannedCall]:
        if listing == "projects":
            page = _index(ref.get("page", 1), 1, "page")
            return [
                PlannedCall(
                    "SDK",
                    "Client.get_projects",
                    "List projects",
                    {"page": page, "project_type_filter": "ALL", "demo": None},
                )
            ]
        project = safe_id(ref.get("project_id"), "project_id", self.source_help)
        calls = [PlannedCall("SDK", "Client.get_project", params={"project_id": project})]
        if listing == "simulations":
            return [*calls, PlannedCall("SDK", "Project.get_simulations")]
        calls.append(
            PlannedCall(
                "SDK", "Project.get_simulation", params={"simulation_id": self._run_id(ref)}
            )
        )
        if listing == "outputs":
            return [*calls, PlannedCall("SDK", "Simulation.get_outputs")]
        return [
            *calls,
            PlannedCall("SDK", "Simulation.get_output_data"),
            PlannedCall("SDK", "Simulation.save_output_field", params=_selection(ref)),
        ]

    def _list(
        self, what: str, ref: Mapping[str, Any], creds: Mapping[str, str]
    ) -> list[dict[str, Any]]:
        plan = self._plan(ref, what)
        with _client(_host(ref), creds) as client:
            if what == "projects":
                from allsolve import ProjectTypeFilter

                items = client.get_projects(
                    page=plan[0].params["page"],
                    project_type_filter=ProjectTypeFilter.ALL,
                    demo=None,
                )
            else:
                project = client.get_project(ref["project_id"])
                if what == "simulations":
                    items = project.get_simulations()
                else:
                    items = project.get_simulation(self._run_id(ref)).get_outputs()
            return [
                {"id": item.id, "name": item.name, "type": type(item).__name__} for item in items
            ]

    def _download_dir(
        self, ref_path: Path, ref: Mapping[str, Any], options: Mapping[str, Any] | None = None
    ) -> Path:
        root = (
            Path(str(options["download_dir"])).expanduser()
            if options and options.get("download_dir")
            else cache_root() / self.id
        )
        key = [_host(ref), ref.get("project_id"), self._run_id(ref), _selection(ref)]
        return root / hashlib.sha256(json.dumps(key).encode()).hexdigest()

    def _download(
        self,
        ref: Mapping[str, Any],
        dest: Path,
        creds: Mapping[str, str],
        options: Mapping[str, Any],
    ) -> dict[str, Any]:
        project = safe_id(ref.get("project_id"), "project_id")
        selection = _selection(ref)
        host = _host(ref)
        with TemporaryDirectory(dir=dest) as tmp, _client(host, creds) as client:
            sim = client.get_project(project).get_simulation(self._run_id(ref))
            data = sim.get_output_data()
            paths = sim.save_output_field(output_dir=tmp, **selection)
            if not paths:
                raise ConnectorError(
                    "No field files at this sweep and step",
                    hint="Omit step for static fields or try step=-1 for transient fields.",
                )
            job = data.get_simulation_job_id(selection["sweep_index"])
            if selection["step_index"] is not None:
                selection["step_label"] = data.get_step_label(selection["step_index"])
            # Publish only a complete set. Never interpret rank numbers as time steps.
            files = []
            for index, raw in enumerate(paths):
                path = Path(raw)
                if (
                    path.is_symlink()
                    or path.resolve().parent != Path(tmp).resolve()
                    or not path.is_file()
                    or path.suffix.lower() not in {".hdf", ".vtkhdf"}
                ):
                    raise ConnectorError("Unexpected Allsolve field file")
                filename = f"partition-{index}.vtkhdf"
                path.rename(Path(tmp) / filename)
                files.append(filename)
            for filename in files:
                (Path(tmp) / filename).replace(dest / filename)
        return {
            "project_id": project,
            "api_url": host,
            "job_id": job,
            "selection": selection,
            "files": files,
        }

    def _entries(self, directory: Path, side: Mapping[str, Any]) -> list[Entry]:
        files = side.get("files")
        if not isinstance(files, list) or not files:
            raise ConnectorError("No Allsolve field partitions in the download")
        vtk = registry.get("vtk")
        entries = []
        for index, filename in enumerate(files):
            if (
                filename != f"partition-{index}.vtkhdf"
                or (directory / filename).is_symlink()
                or not (directory / filename).is_file()
            ):
                raise ConnectorError("Missing or invalid Allsolve field partition")
            entries.append(Entry(f"partition-{index}", directory / filename, vtk))
        return entries

    def _metadata(self, side: Mapping[str, Any]) -> dict[str, Any]:
        meta = super()._metadata(side)
        meta["cloud"]["selection"] = side.get("selection")
        return meta
