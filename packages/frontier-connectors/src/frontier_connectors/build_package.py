# SPDX-License-Identifier: Apache-2.0
"""Build an extension into a wheel for the store of a Frontier server.

Building runs the author's build script, so a server does it in a job of the person who
installs, never in its own process::

    python -m frontier_connectors.build_package --json <request>

The request names what to build and what the server knows about the extensions it may need::

    {"job": "<job id>",
     "requirement": "acme-solver",               # or git+https://host/owner/repo.git[@ref]
     "archive": "acme-1.0.tar.gz",               # an uploaded source archive instead
     "wheel_dir": "", "index_url": "",
     "known": {"frontier-connector-arrays": "frontier-connector-arrays",
               "acme-base": "git+https://github.com/acme/base.git"},
     "have": ["frontier-data"]}

The wheel is built without its dependencies and handed to the server with the job's own
token. Required extensions the server knows and the person does not have are built after it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from email.parser import HeaderParser
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import InvalidWheelFilename, parse_wheel_filename

from frontier_connectors.errors import ConnectorError
from frontier_connectors.plugins.installer import GIT_ENV, git_requirement, resolve_git

#: how deep required extensions are followed
MAX_DEPTH = 6


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def say(text: str) -> None:
    print(text, flush=True)


def run(command: list[str], **options: Any) -> None:
    """Run a tool with its output in the job's log."""
    say("$ " + " ".join(command))
    done = subprocess.run(command, check=False, **options)  # noqa: S603 - fixed programs
    if done.returncode != 0:
        raise ConnectorError(f"{Path(command[0]).name} ended with exit code {done.returncode}")


def _uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        raise ConnectorError(
            "building an extension needs uv, which is not on PATH",
            hint="install uv on the machine that runs the worker, or upload a built wheel "
            "(frontier plugins pack)",
        )
    return uv


def _the_wheel(folder: Path) -> Path:
    found = sorted(folder.glob("*.whl"))
    if len(found) != 1:
        raise ConnectorError(f"the build wrote {len(found)} wheels, expected one")
    return found[0]


def build_folder(source: Path, out: Path, index_url: str = "") -> Path:
    """The wheel of a source folder or source archive."""
    command = [_uv(), "build", "--wheel", "--out-dir", str(out), "--python", sys.executable]
    if index_url:
        command += ["--default-index", index_url]
    run([*command, str(source)])
    return _the_wheel(out)


def from_git(spec: str, work: Path, index_url: str = "") -> tuple[Path, str]:
    """The wheel of a repository link and its source with the commit that was built."""
    source = git_requirement(spec)
    if source is None:
        raise ConnectorError(f"{spec} is not a repository link")
    commit = resolve_git(source)["commit"]
    checkout = work / "source"
    env = {**os.environ, **GIT_ENV}
    git = shutil.which("git") or "git"
    run([git, "init", "-q", str(checkout)], env=env)
    run(
        [git, "-C", str(checkout), "remote", "add", "origin", source["repository"] + ".git"],
        env=env,
    )
    run([git, "-C", str(checkout), "fetch", "-q", "--depth", "1", "origin", commit], env=env)
    run([git, "-C", str(checkout), "checkout", "-q", "FETCH_HEAD"], env=env)
    folder = checkout / source["subdirectory"] if source["subdirectory"] else checkout
    if not folder.resolve().is_relative_to(checkout.resolve()):
        raise ConnectorError("the subdirectory leaves the repository")
    stated = f"git+{source['repository']}.git@{commit}"
    if source["subdirectory"]:
        stated += f"#subdirectory={source['subdirectory']}"
    return build_folder(folder, work / "out", index_url), stated


def from_archive(archive: Path, work: Path, index_url: str = "") -> Path:
    """The wheel of an uploaded source archive."""
    if archive.name.endswith(".zip"):
        folder = work / "source"
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
        roots = [
            p.parent for p in sorted(folder.rglob("pyproject.toml"), key=lambda p: len(p.parts))
        ]
        if not roots:
            raise ConnectorError(f"{archive.name} has no pyproject.toml")
        return build_folder(roots[0], work / "out", index_url)
    with tarfile.open(archive) as tar:
        if not any(name.endswith("pyproject.toml") for name in tar.getnames()):
            raise ConnectorError(f"{archive.name} has no pyproject.toml")
    if archive.name.endswith(".tgz"):  # uv reads source archives named .tar.gz
        archive = shutil.copyfile(archive, archive.with_name(archive.name[:-4] + ".tar.gz"))
    return build_folder(archive, work / "out", index_url)


def from_wheel_dir(requirement: str, folder: Path) -> Path:
    """The newest wheel of a distribution in a directory that this Python can install."""
    from packaging.tags import sys_tags

    wanted, tags = Requirement(requirement), set(sys_tags())
    found = []
    for path in folder.glob("*.whl"):
        try:
            name, version, _, wheel_tags = parse_wheel_filename(path.name)
        except InvalidWheelFilename:
            continue
        if name == norm(wanted.name) and version in wanted.specifier and tags & wheel_tags:
            found.append((version, path))
    if not found:
        raise ConnectorError(f"{folder} has no wheel of {requirement} for this Python")
    return max(found)[1]


def from_index(requirement: str, work: Path, index_url: str = "") -> Path:
    """The wheel of a distribution from a package index."""
    Requirement(requirement)
    out = work / "out"
    pip = [_uv(), "tool", "run", "--python", sys.executable, "pip", "download"]
    if index_url:
        pip += [f"--index-url={index_url}"]
    run([*pip, "--no-deps", "--only-binary=:all:", "--dest", str(out), "--", requirement])
    return _the_wheel(out)


def requires(wheel: Path) -> list[str]:
    """Names of the distributions a wheel requires, without optional ones."""
    with zipfile.ZipFile(wheel) as z:
        name = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        headers = HeaderParser().parsestr(z.read(name).decode())
    out = []
    for text in headers.get_all("Requires-Dist") or []:
        requirement = Requirement(text)
        if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
            out.append(norm(requirement.name))
    return out


def build(request: dict[str, Any], hand_over: Any, fetch: Any = None) -> list[str]:
    """Build what the request names and the known extensions it needs. ``hand_over(wheel,
    source, main)`` gives each wheel to the server; ``fetch(path)`` gets the uploaded
    archive. Returns the names of the wheels."""
    known = {norm(k): str(v) for k, v in (request.get("known") or {}).items()}
    have = {norm(d) for d in request.get("have") or []}
    wheel_dir, index_url = str(request.get("wheel_dir") or ""), str(request.get("index_url") or "")
    first = str(request.get("archive") or request["requirement"])
    waiting: list[tuple[str, int]] = [(first, 0)]
    done: list[str] = []
    while waiting:
        spec, depth = waiting.pop(0)
        with tempfile.TemporaryDirectory(prefix="frontier-build-") as temporary:
            work = Path(temporary)
            (work / "out").mkdir()
            if depth == 0 and request.get("archive"):
                archive = work / Path(spec).name
                fetch(archive)
                wheel, source = from_archive(archive, work, index_url), "upload"
            elif spec.startswith(("git+", "https://")):
                wheel, source = from_git(spec, work, index_url)
            elif wheel_dir:
                wheel, source = from_wheel_dir(spec, Path(wheel_dir)), "wheel_dir"
            else:
                wheel = from_index(spec, work, index_url)
                source = "index" if index_url else "pypi"
            say(f"built {wheel.name}")
            hand_over(wheel, source, depth == 0)
            done.append(wheel.name)
            have.add(norm(wheel.name.split("-")[0]))
            for name in requires(wheel):
                if name in known and name not in have and depth < MAX_DEPTH:
                    say(f"{wheel.name} needs the extension {name}")
                    have.add(name)
                    waiting.append((known[name], depth + 1))
    return done


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True)
    request = json.loads(parser.parse_args().json)
    base = f"{os.environ['FRONTIER_SERVER'].rstrip('/')}/api/v1/plugins/builds/{request['job']}"

    def call(path: str, data: bytes | None = None) -> bytes:
        token = os.environ.get("FRONTIER_TOKEN", "")
        headers = {"Content-Type": "application/octet-stream"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        asked = urllib.request.Request(base + path, data=data, headers=headers)  # noqa: S310
        try:
            with urllib.request.urlopen(asked, timeout=1800) as response:  # noqa: S310
                return response.read()
        except urllib.error.HTTPError as exc:
            text = exc.read().decode(errors="replace")
            try:
                text = str(json.loads(text)["error"])
            except (ValueError, KeyError, TypeError):
                pass
            raise ConnectorError(text[:600] or f"the server answered {exc.code}") from exc

    def hand_over(wheel: Path, source: str, main_package: bool) -> None:
        query = {"filename": wheel.name, "source": source, "main": str(main_package).lower()}
        answer = call("/package?" + urllib.parse.urlencode(query), wheel.read_bytes())
        for line in json.loads(answer).get("installed", []):
            say(line)

    try:
        build(request, hand_over, lambda path: path.write_bytes(call("/archive")))
    except (ConnectorError, OSError, ValueError) as exc:
        print(f"The extension could not be installed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
