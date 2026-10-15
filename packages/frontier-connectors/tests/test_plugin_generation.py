# SPDX-License-Identifier: Apache-2.0
"""Generated dependency metadata must preserve independently versioned plugins."""

import importlib.util
import tomllib
from pathlib import Path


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
