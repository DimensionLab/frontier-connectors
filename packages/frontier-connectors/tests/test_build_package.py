# SPDX-License-Identifier: Apache-2.0
"""Building an extension for the store of a server, in a job."""

import json
import subprocess
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from frontier_connectors import build_package
from frontier_connectors.errors import ConnectorError


def wheel(folder: Path, name: str, version: str, requires: tuple[str, ...] = ()) -> Path:
    module = name.replace("-", "_")
    path = folder / f"{module}-{version}-py3-none-any.whl"
    needs = "".join(f"Requires-Dist: {r}\n" for r in requires)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{module}/__init__.py", "")
        z.writestr(
            f"{module}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{needs}",
        )
    return path


def test_the_newest_matching_wheel_of_a_directory_and_the_extensions_it_needs(tmp_path):
    for version in ("1.0", "1.10", "2.0"):
        wheel(tmp_path, "acme-solver", version, ("Acme_Base>=1", "numpy", "x; extra == 'dev'"))
    wheel(tmp_path, "acme-base", "1.0", ("acme-here",))
    (tmp_path / "broken.whl").write_text("")
    request = {
        "requirement": "acme-solver<2",
        "wheel_dir": str(tmp_path),
        "known": {"acme-base": "acme-base", "acme-here": "acme-here"},
        "have": ["acme-here"],
    }
    handed = []
    built = build_package.build(
        request, lambda w, source, main: handed.append((w.name, source, main))
    )
    assert handed == [
        ("acme_solver-1.10-py3-none-any.whl", "wheel_dir", True),
        ("acme_base-1.0-py3-none-any.whl", "wheel_dir", False),
    ]
    assert built == [name for name, _, _ in handed]
    with pytest.raises(ConnectorError, match="no wheel of acme-other"):
        build_package.build(request | {"requirement": "acme-other"}, lambda *_: None)


def test_an_index_and_a_repository_state_where_the_wheel_came_from(tmp_path, monkeypatch):
    commands = []

    def run(command, **_):
        commands.append(command)
        if "download" in command:
            wheel(Path(command[command.index("--dest") + 1]), "acme", "1.0")
        if "build" in command:
            wheel(Path(command[command.index("--out-dir") + 1]), "acme", "1.1")

    monkeypatch.setattr(build_package, "run", run)
    monkeypatch.setattr(build_package, "_uv", lambda: "uv")
    commit = "0" * 40
    monkeypatch.setattr(build_package, "resolve_git", lambda source: {"commit": commit})
    seen = []
    keep = lambda w, source, main: seen.append((w.name, source))  # noqa: E731
    build_package.build({"requirement": "acme"}, keep)
    build_package.build({"requirement": "acme", "index_url": "https://index.example"}, keep)
    link = "git+https://github.com/acme/acme.git@v1#subdirectory=python"
    build_package.build({"requirement": link}, keep)
    assert seen == [
        ("acme-1.0-py3-none-any.whl", "pypi"),
        ("acme-1.0-py3-none-any.whl", "index"),
        (
            "acme-1.1-py3-none-any.whl",
            f"git+https://github.com/acme/acme.git@{commit}#subdirectory=python",
        ),
    ]
    assert "--index-url=https://index.example" in commands[1]
    assert commands[-1][-1].endswith("source/python")


def test_the_job_hands_the_wheel_to_the_server_and_says_why_it_was_refused(tmp_path):
    wheel(tmp_path, "acme", "1.0")
    calls = []

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            url = urlparse(self.path)
            body = self.rfile.read(int(self.headers["Content-Length"]))
            calls.append((url.path, parse_qs(url.query), self.headers["Authorization"], len(body)))
            refused = len(calls) > 1
            answer = (
                {"error": "forbidden: ask ada"} if refused else {"installed": ["acme 1.0 for you"]}
            )
            self.send_response(403 if refused else 200)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    request = {"job": "job-1", "requirement": "acme", "wheel_dir": str(tmp_path)}
    command = [
        sys.executable,
        "-m",
        "frontier_connectors.build_package",
        "--json",
        json.dumps(request),
    ]
    env = {
        "FRONTIER_SERVER": f"http://127.0.0.1:{server.server_port}",
        "FRONTIER_TOKEN": "job-token",
        "PATH": "/usr/bin:/bin",
    }
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr
        assert "acme 1.0 for you" in done.stdout
        path, query, authorization, size = calls[0]
        assert path == "/api/v1/plugins/builds/job-1/package"
        assert query["main"] == ["true"] and query["source"] == ["wheel_dir"]
        assert authorization == "Bearer job-token" and size > 0
        done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
        assert done.returncode == 1 and "ask ada" in done.stderr
    finally:
        server.shutdown()
