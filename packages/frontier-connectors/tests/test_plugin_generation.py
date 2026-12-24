# SPDX-License-Identifier: Apache-2.0
"""Generated dependency metadata must preserve independently versioned plugins."""

import importlib.util
import tomllib
from pathlib import Path

import pytest


def test_generator_uses_plugin_and_dependency_versions():
    path = Path(__file__).parents[1] / "tools/sync_plugins.py"
    spec = importlib.util.spec_from_file_location("sync_plugins", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = {
        "id": "custom",
        "kind": "connector",
        "version": "17.3.0",
        "name": "Custom",
        "plugins": ["arrays"],
    }
    text = module.pyproject(
        "custom",
        manifest,
        {"arrays": "frontier-connector-arrays"},
        {"frontier-connector-arrays": "2.4.0"},
    )
    project = tomllib.loads(text)["project"]
    assert project["version"] == "17.3.0"
    assert "frontier-connector-arrays>=2.4.0" in project["dependencies"]
    assert "frontier-plugins>=1,<2" in project["dependencies"]
    assert "frontier-connectors>=0.9.0" in project["dependencies"]


def test_marketplace_excludes_exporter_python_cache(tmp_path, monkeypatch):
    import json

    path = Path(__file__).parents[1] / "tools/sync_plugins.py"
    spec = importlib.util.spec_from_file_location("sync_plugins", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = tmp_path / "src" / "example_exporter" / "files"
    (files / "__pycache__").mkdir(parents=True)
    (files / "export.py").write_text("print('export')\n")
    (files / "__pycache__" / "export.cpython-312.pyc").write_bytes(b"bytecode")
    (files / "export.pyc").write_bytes(b"bytecode")
    monkeypatch.setattr(module, "_registry_rows", lambda _: [])
    monkeypatch.setattr(module, "last_changed", lambda _: "")
    manifest = {
        "id": "example",
        "kind": "exporter",
        "name": "Example",
        "version": "1.0.0",
        "data_model_version": "1.1",
        "exporter": {"vendor": "example", "files": "files"},
    }
    doc = json.loads(module.marketplace([(tmp_path, "example_exporter", manifest)]))
    assert doc["plugins"][0]["exporter"]["files"] == ["export.py"]


def test_optional_extensions_are_discoverable_without_joining_connector_bundle():
    import json

    path = Path(__file__).parents[1] / "tools/sync_plugins.py"
    spec = importlib.util.spec_from_file_location("sync_plugins", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    optional = module.optional_manifests()
    if "frontier-optimize-geometry" not in {m["id"] for *_, m in optional}:
        pytest.skip("the optional extensions are not part of this repository")
    rows = {row["id"]: row for row in json.loads(module.catalog(optional))["plugins"]}
    assert rows["frontier-optimize-geometry"]["dist"] == "frontier-optimize-geometry"
    assert rows["frontier-optimize-geometry"]["version"] == "0.1.0"
    assert rows["frontier-optimize-geometry"]["plugins"] == ["geometry"]
    assert rows["dashboards"]["dist"] == "frontier-dashboards"
    assert rows["dashboards"]["kind"] == "dashboard"
    assert "prep" not in rows, "SDK entry points alone must not opt packages into distribution"
    assert "frontier-optimize-geometry" not in {
        manifest["id"] for _, _, manifest in module.load_manifests()
    }


def test_only_what_core_packages_need_applies_without_an_install():
    """The extensions everybody has. Adding one here gives it to every installation: do that
    for what Frontier cannot start without, and say why in the document on extension scopes."""
    import json

    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("sync_plugins", root / "tools/sync_plugins.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not (root.parent / "frontier-prep").is_dir():
        pytest.skip("the packages everybody has are not part of this repository")
    core = ["frontier-data", "frontier-prep"]
    assert [r["id"] for r in module.runtime_components(set()) if r.get("core")] == core
    for name in ("catalog.json", "marketplace.json"):
        doc = json.loads((root / "src/frontier_connectors/plugins" / name).read_text())
        assert [r["id"] for r in doc["runtime"] if r.get("core")] == core
