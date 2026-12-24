# SPDX-License-Identifier: Apache-2.0
"""Installing extensions from a repository link, and community catalog entries."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from frontier_connectors.errors import ConnectorError
from frontier_connectors.plugins import discovery, installer


@pytest.mark.parametrize(
    "spec,requirement",
    [
        (
            "https://github.com/DimensionLab/frontier-nedo",
            "git+https://github.com/DimensionLab/frontier-nedo.git",
        ),
        (
            "https://github.com/acme/ext.git@v1.2#subdirectory=python",
            "git+https://github.com/acme/ext.git@v1.2#subdirectory=python",
        ),
        (
            "git+https://gitlab.example.com/group/sub/ext@main",
            "git+https://gitlab.example.com/group/sub/ext.git@main",
        ),
    ],
)
def test_repository_links_become_git_requirements(spec: str, requirement: str) -> None:
    git = installer.git_requirement(spec)
    assert git is not None and git["requirement"] == requirement


@pytest.mark.parametrize(
    "spec,why",
    [
        ("git+http://github.com/a/b", "https://"),
        ("git@github.com:a/b.git", "https://"),
        ("https://token@github.com/a/b", "token"),
        ("https://github.com:444/a/b", "port"),
        ("https://github.com/a/b@-rf", "branch"),
        ("https://github.com/a/b#subdirectory=../etc", "inside the repository"),
        ("https://github.com/a/b#egg=x", "subdirectory="),
    ],
)
def test_unsafe_repository_links_are_refused(spec: str, why: str) -> None:
    with pytest.raises(ConnectorError, match=why):
        installer.git_requirement(spec)


def test_ids_packages_and_archives_are_not_repositories() -> None:
    for spec in (
        "frontier-nedo",
        "acme-ext>=1",
        "https://files.example.com/acme_ext-1.0-py3-none-any.whl",
        "https://github.com/a/b/archive/main.zip",
    ):
        assert installer.git_requirement(spec) is None, spec


def _ls_remote(stdout: str = "", stderr: str = "", code: int = 0) -> Any:
    def run(cmd: list[str], **kwargs: Any) -> Any:
        assert cmd[1] == "ls-remote" and kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"
        return SimpleNamespace(returncode=code, stdout=stdout, stderr=stderr)

    return run


def test_resolving_a_repository_reports_the_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installer.shutil, "which", lambda name: "/usr/bin/git")
    git = installer.git_requirement("https://github.com/acme/ext@v1")
    assert git is not None
    monkeypatch.setattr(
        installer.subprocess,
        "run",
        _ls_remote("1111111\trefs/tags/v1\n2222222\trefs/tags/v1^{}\n"),
    )
    # an annotated tag: the commit it points at, not the tag object
    assert installer.resolve_git(git)["commit"] == "2222222"
    pinned = installer.git_requirement("https://github.com/acme/ext@0123abcd")
    assert pinned is not None and installer.resolve_git(pinned)["commit"] == "0123abcd"


@pytest.mark.parametrize(
    "stderr", ["remote: Repository not found.", "fatal: could not read Username for 'https://'"]
)
def test_a_missing_or_private_repository_is_named(
    monkeypatch: pytest.MonkeyPatch, stderr: str
) -> None:
    monkeypatch.setattr(installer.shutil, "which", lambda name: "/usr/bin/git")
    monkeypatch.setattr(installer.subprocess, "run", _ls_remote(stderr=stderr, code=128))
    git = installer.git_requirement("https://github.com/acme/missing")
    assert git is not None
    with pytest.raises(ConnectorError, match="acme/missing was not found") as e:
        installer.resolve_git(git)
    assert "private" in str(e.value)


def test_an_unknown_ref_and_a_missing_git_are_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    git = installer.git_requirement("https://github.com/acme/ext@nope")
    assert git is not None
    monkeypatch.setattr(installer.shutil, "which", lambda name: None)
    with pytest.raises(ConnectorError, match="needs git"):
        installer.resolve_git(git)
    monkeypatch.setattr(installer.shutil, "which", lambda name: "/usr/bin/git")
    monkeypatch.setattr(installer.subprocess, "run", _ls_remote(stdout=""))
    with pytest.raises(ConnectorError, match="no branch or tag 'nope'"):
        installer.resolve_git(git)


def test_community_entries_install_from_their_source(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = {e["id"]: e for e in discovery.catalog()}
    if "frontier-nedo" not in rows:
        pytest.skip("this catalogue lists only the connectors of this repository")
    nedo = rows["frontier-nedo"]
    assert nedo["channel"] == "community" and nedo["kind"] == "solver"
    assert nedo["source"] == "https://github.com/DimensionLab/frontier-nedo"
    req, pid = installer._requirement("frontier-nedo", rows)
    assert (req, pid) == ("git+https://github.com/DimensionLab/frontier-nedo.git", "frontier-nedo")
    # official rows still resolve to their distribution
    assert installer._requirement("catalyst", rows)[0] == "frontier-connector-catalyst"


def test_dry_run_install_of_a_link_hands_git_plus_https_to_the_installer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(installer, "installer_command", lambda: ["/usr/bin/python", "-m", "pip"])
    result = installer.install(["https://github.com/acme/ext@v2"], dry_run=True)
    assert result["command"][-1] == "git+https://github.com/acme/ext.git@v2"
    assert result["repositories"][0]["repository"] == "https://github.com/acme/ext"
    assert "git+https://github.com/acme/ext.git@v2" in result["sources"]


def test_an_extra_of_a_community_extension_installs_from_its_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if "frontier-nedo" not in {e["id"] for e in discovery.catalog()}:
        pytest.skip("this catalogue lists only the connectors of this repository")
    monkeypatch.setattr(installer, "installer_command", lambda: ["/usr/bin/python", "-m", "pip"])
    result = installer.install(["frontier-nedo[articulated]"], dry_run=True)
    assert result["command"][-1] == (
        "frontier-nedo[articulated] @ git+https://github.com/DimensionLab/frontier-nedo.git"
    )
    assert installer._extras("frontier-nedo[ a , b ]") == "[a,b]"
    assert installer._extras("frontier-nedo") == ""
    with pytest.raises(ConnectorError, match="not an extra name"):
        installer._extras("frontier-nedo[$(x)]")


def test_provenance_comes_from_direct_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = tmp_path / "acme_ext-2.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: acme-ext\nVersion: 2.0\n")
    (info / "direct_url.json").write_text(
        json.dumps(
            {
                "url": "https://github.com/acme/ext.git",
                "vcs_info": {"vcs": "git", "requested_revision": "v2", "commit_id": "abc123"},
            }
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    rows = installer.vcs_provenance("https://github.com/acme/ext")
    assert rows == [
        {
            "dist": "acme-ext",
            "version": "2.0",
            "url": "https://github.com/acme/ext.git",
            "vcs": "git",
            "requested_revision": "v2",
            "commit": "abc123",
            "subdirectory": "",
        }
    ]


def test_cli_refuses_a_link_with_a_token() -> None:
    import sys

    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "frontier_connectors",
            "plugins",
            "install",
            "https://ghp_secret@github.com/acme/ext",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode != 0 and "token" in out.stderr


def test_the_default_policy_allows_github_and_refuses_other_hosts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from frontier_connectors.errors import PolicyError

    system = tmp_path / "system.toml"
    system.write_text('[policy]\nplugin_sources = ["pypi", "git"]\n', encoding="utf-8")
    monkeypatch.setenv("FRONTIER_SYSTEM_CONFIG", str(system))
    monkeypatch.setattr(installer, "installer_command", lambda: ["/usr/bin/python", "-m", "pip"])
    installer.install(["https://github.com/acme/ext"], dry_run=True)
    with pytest.raises(PolicyError, match="allowed git hosts: github.com"):
        installer.install(["https://git.example.org/acme/ext"], dry_run=True)


def test_upgrading_never_upgrades_the_runtime_packages() -> None:
    """An extension that depends on frontier-plugins takes the runtime's copy."""
    reqs = ["frontier-nedo @ git+https://github.com/owner/repo", "git+https://github.com/o/r"]
    pip = installer._upgrade_args(["python", "-m", "pip"], reqs, git=True)
    assert pip == ["--upgrade", "--upgrade-strategy", "only-if-needed"]
    uv = installer._upgrade_args(["/usr/bin/uv", "pip"], reqs, git=True)
    assert "--upgrade" not in uv
    assert uv == ["--upgrade-package", "frontier-nedo", "--refresh"]


def test_a_problems_entry_point_may_name_a_collection() -> None:
    """`frontier.problems` targets may be a mapping of problems, not only a class."""
    from importlib.metadata import EntryPoint

    from frontier_plugins import load_entry_point

    ep = EntryPoint("nedo", "os:environ", "frontier.problems")
    loaded = load_entry_point(ep)
    assert hasattr(loaded, "keys")


def test_the_runtime_components_are_first_party() -> None:
    """Extensions shipped inside the runtime are named by the catalog, not by themselves."""
    assert {"frontier-data", "frontier-prep"} <= discovery.runtime_dists()


def test_a_community_extension_installs_with_the_extensions_it_requires(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import json

    def row(pid: str, requires: list[str]) -> dict:
        return {
            "id": pid,
            "dist": pid,
            "kind": "solver",
            "channel": "community",
            "bundle": "community",
            "source": f"https://github.com/acme/{pid}",
            "requires": requires,
        }

    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "schema": 1,
                "plugins": [row("acme-base", []), row("acme-domain", ["acme-base"])],
                "runtime": [],
            }
        )
    )
    monkeypatch.setattr(installer, "installer_command", lambda: ["/usr/bin/python", "-m", "pip"])
    result = installer.install(["acme-domain"], dry_run=True, catalog=str(catalog))
    assert result["command"][-2:] == [
        "git+https://github.com/acme/acme-base.git",
        "git+https://github.com/acme/acme-domain.git",
    ]
    # an id the caller names keeps its extras, and is installed once
    result = installer.install(
        ["acme-domain", "acme-base[gpu]"], dry_run=True, catalog=str(catalog)
    )
    assert result["command"][-2:] == [
        "acme-base[gpu] @ git+https://github.com/acme/acme-base.git",
        "git+https://github.com/acme/acme-domain.git",
    ]


def test_files_uploaded_to_the_server_are_the_upload_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FRONTIER_HOME", str(tmp_path / "home"))
    kept = tmp_path / "home" / "plugins" / "uploads" / "ab12" / "acme-0.1.0-py3-none-any.whl"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"")
    elsewhere = tmp_path / "acme-0.1.0-py3-none-any.whl"
    elsewhere.write_bytes(b"")
    assert installer._uploaded(str(kept))
    assert not installer._uploaded(str(elsewhere))
    assert not installer._uploaded("acme")
