# SPDX-License-Identifier: Apache-2.0
"""``convert --compression-level`` and ``convert --layout``: the settings of the writers on
the command line, for both conversion paths."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from frontier_connectors.cli import main
from frontier_connectors.convert import COMPRESSION_LEVEL_ENV, frontier_data_available

pytestmark = pytest.mark.skipif(not frontier_data_available(), reason="needs frontier-data")


@pytest.fixture(autouse=True)
def _clean_settings(monkeypatch):
    monkeypatch.delenv(COMPRESSION_LEVEL_ENV, raising=False)
    monkeypatch.delenv("FRONTIER_DATASET_LAYOUT", raising=False)


@pytest.fixture
def source(tmp_path) -> Path:
    from frontier_data.synthetic import write_synthetic_dataset

    write_synthetic_dataset(tmp_path / "source", "mesh", n_samples=2, n_steps=3, size=40)
    return tmp_path / "source"


def levels(root: Path) -> set[int]:
    found = set()
    for path in root.rglob("zarr.json"):
        document = json.loads(path.read_text())
        nodes = [document, *((document.get("consolidated_metadata") or {})
                             .get("metadata", {}).values())]
        for node in nodes:
            for codec in node.get("codecs", []):
                if codec["name"] == "blosc":
                    found.add(codec["configuration"]["clevel"])
    return found


def arrays(root: Path) -> dict[str, bytes]:
    from arrayroute.engine_check import zarr_arrays
    from arrayroute.session import LocalReadSession

    session = LocalReadSession(buffer_bytes=1 << 30)
    out = {}
    for store in sorted(root.glob("samples/*/*.zarr")):
        for path, _ in zarr_arrays(store):
            key = path.relative_to(store).as_posix()
            reader = session.open(store, key)
            whole = tuple(slice(None) for _ in reader.backend.spec.shape)
            out[f"{store.parent.name}/{key}"] = np.asarray(reader.read(whole)).tobytes()
    return out


@pytest.mark.parametrize("backend", ["auto", "zarr"])
def test_the_options_set_the_level_and_the_layout(source, tmp_path, backend, capsys):
    plain = tmp_path / "plain"
    assert main(["convert", str(source), "--out", str(plain), "--backend", backend]) == 0
    assert levels(plain) == {5}
    assert json.loads((plain / "manifest.json").read_text())["version"] == 1
    expected = arrays(plain)
    assert expected

    chosen = tmp_path / "chosen"
    assert main(["convert", str(source), "--out", str(chosen), "--backend", backend,
                 "--compression-level", "2", "--layout", "compact"]) == 0
    assert levels(chosen) == {2}
    assert COMPRESSION_LEVEL_ENV not in os.environ, "the option does not outlive the command"
    manifest = json.loads((chosen / "manifest.json").read_text())
    assert manifest["version"] == 2
    metadata = sorted(p.relative_to(chosen).as_posix() for p in chosen.rglob("zarr.json"))
    assert len(metadata) == len(manifest["samples"])  # one file per sample store
    assert arrays(chosen) == expected
    assert sum(1 for p in chosen.rglob("*") if p.is_file()) < sum(
        1 for p in plain.rglob("*") if p.is_file())
    capsys.readouterr()


def test_the_environment_is_the_default_of_the_options(source, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(COMPRESSION_LEVEL_ENV, "7")
    monkeypatch.setenv("FRONTIER_DATASET_LAYOUT", "compact")
    out = tmp_path / "out"
    assert main(["convert", str(source), "--out", str(out), "--backend", "zarr"]) == 0
    assert levels(out) == {7}
    assert json.loads((out / "manifest.json").read_text())["version"] == 2
    # the option wins over the environment
    other = tmp_path / "other"
    assert main(["convert", str(source), "--out", str(other), "--layout", "expanded",
                 "--compression-level", "1"]) == 0
    assert levels(other) == {1}
    assert json.loads((other / "manifest.json").read_text())["version"] == 1
    assert os.environ[COMPRESSION_LEVEL_ENV] == "7"
    monkeypatch.setenv("FRONTIER_DATASET_LAYOUT", "zip")
    assert main(["convert", str(source), "--out", str(tmp_path / "bad")]) != 0
    with pytest.raises(SystemExit):
        main(["convert", str(source), "--out", str(tmp_path / "bad"),
              "--compression-level", "12"])
    capsys.readouterr()


@pytest.mark.parametrize("kind", ["mesh", "surface", "grid"])
def test_the_zarr_connector_reads_a_compact_dataset(tmp_path, kind, capsys):
    """A dataset in the compact layout is a source like any other: the conversion of the
    compacted dataset gives the arrays of the conversion of the expanded one."""
    from frontier_data.layout import compact_dataset, dataset_layout
    from frontier_data.synthetic import write_synthetic_dataset

    source = tmp_path / "source"
    write_synthetic_dataset(source, kind, n_samples=2, n_steps=3,
                            size=6 if kind == "surface" else 12 if kind == "grid" else 40)
    assert main(["convert", str(source), "--out", str(tmp_path / "from-expanded")]) == 0
    expected = arrays(tmp_path / "from-expanded")
    assert expected
    compact_dataset(source)
    assert dataset_layout(source)["layout"] == "compact"
    assert main(["describe", str(source)]) == 0
    assert main(["convert", str(source), "--out", str(tmp_path / "from-compact")]) == 0
    assert arrays(tmp_path / "from-compact") == expected
    capsys.readouterr()
