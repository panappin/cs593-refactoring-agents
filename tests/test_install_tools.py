"""Offline bootstrap checks: no real downloads, package installs or containers."""

import ast
import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_eval.agents import install_tools as bootstrap


@pytest.fixture(autouse=True)
def isolated_shared_python(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "SHARED_PYTHON_ROOT", tmp_path / "shared-python")


@pytest.mark.parametrize(
    "version",
    [
        (3, 8, 20),
        (3, 9, 21),
        (3, 10, 16),
        (3, 11, 4),
        (3, 11, 5),
        (3, 12, 12),
        (3, 15, 0),
    ],
)
@pytest.mark.parametrize("mode", ["runtime", "graphify"])
def test_bootstrap_selects_compatible_python_without_changing_task_environment(
    tmp_path, monkeypatch, version, mode
):
    minimum = (3, 10, 0) if mode == "runtime" else (3, 11, 5)
    fallback = not minimum <= version < (3, 15, 0)
    package = "swe-rex" if mode == "runtime" else "graphifyy"
    expected_version = "1.4.0" if mode == "runtime" else "0.9.127"
    monkeypatch.setattr(
        bootstrap,
        "sys",
        SimpleNamespace(
            version_info=version,
            version=".".join(map(str, version)),
            executable="/task/bin/python",
        ),
    )
    monkeypatch.setattr(
        bootstrap,
        "os",
        SimpleNamespace(
            environ={
                "PATH": "/task/bin:/usr/bin",
                "PYTHONPATH": "/task/src",
                "PYTHONHOME": "/task",
                "VIRTUAL_ENV": "/task/venv",
                "OPENAI_API_KEY": "do-not-forward",
                "LANG": "C.UTF-8",
            }
        ),
    )
    before = dict(bootstrap.os.environ)
    download = Mock(return_value=tmp_path / "runtime/python/bin/python3")
    monkeypatch.setattr(bootstrap, "install_python", download)
    chosen = (3, 12, 12) if fallback else version

    def fake_run(command, **kwargs):
        assert kwargs["cwd"] == tmp_path
        assert kwargs["env"] == {"PATH": "/task/bin:/usr/bin", "LANG": "C.UTF-8"}
        assert "-I" in command
        stdout = ""
        if "-c" in command:
            stdout = expected_version if "importlib.metadata" in command[-1] else json.dumps(chosen)
        elif command[-1] == "freeze":
            stdout = f"{package}=={expected_version}\n"
        return SimpleNamespace(stdout=stdout)

    runner = Mock(side_effect=fake_run)
    monkeypatch.setattr(bootstrap.subprocess, "run", runner)
    metadata = bootstrap.install(tmp_path, mode, "pinned-revision", "0.9.127")
    assert download.call_count == int(fallback)
    assert metadata["python_source"] == ("standalone" if fallback else "image")
    assert metadata["python_version"] == ".".join(map(str, chosen))
    assert metadata["status"] == "installed"
    assert json.loads((tmp_path / "state/bootstrap.json").read_text()) == metadata
    assert (tmp_path / "state/requirements.txt").read_text() == f"{package}=={expected_version}\n"
    assert bootstrap.os.environ == before
    commands = [c.args[0] for c in runner.call_args_list]
    venv_command = next(c for c in commands if "venv" in c)
    assert venv_command[-1] == str(tmp_path / "venv")
    pip_command = next(c for c in commands if "install" in c)
    assert pip_command[0] == str(tmp_path / "venv/bin/python")
    assert "--isolated" in pip_command
    if mode == "runtime":
        assert pip_command[-1] == "swe-rex==1.4.0"
    else:
        assert pip_command[-1].endswith("/pinned-revision.tar.gz")


@pytest.mark.parametrize("mode", ["runtime", "graphify"])
def test_bootstrap_preserves_failure_metadata_before_package_install(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(
        bootstrap,
        "sys",
        SimpleNamespace(
            version_info=(3, 9, 21),
            version="3.9.21",
            executable="/task/bin/python",
        ),
    )
    monkeypatch.setattr(
        bootstrap, "install_python", Mock(side_effect=RuntimeError("download failed"))
    )
    runner = Mock()
    monkeypatch.setattr(bootstrap.subprocess, "run", runner)
    with pytest.raises(RuntimeError, match="download failed"):
        bootstrap.install(tmp_path, mode, "pinned-revision", "0.9.127")
    runner.assert_not_called()
    metadata = json.loads((tmp_path / "state/bootstrap.json").read_text())
    assert metadata["status"] == "error"
    assert metadata["error"] == "download failed"
    assert metadata["python_sha256"] == bootstrap.PYTHON_SHA256


def test_graphify_reuses_runtime_python_but_has_separate_packages(tmp_path, monkeypatch):
    monkeypatch.setattr(
        bootstrap,
        "sys",
        SimpleNamespace(version_info=(3, 9, 21), version="3.9.21", executable="/task/python"),
    )

    def fake_download(root):
        python = root / "runtime/python/bin/python3"
        python.parent.mkdir(parents=True)
        python.write_text("fake Python")
        (root / "state").mkdir()
        bootstrap.write_json(root / "state/python.json", bootstrap.python_pin())
        return python

    download = Mock(side_effect=fake_download)
    monkeypatch.setattr(bootstrap, "install_python", download)

    def fake_run(command, **kwargs):
        stdout = ""
        if "-c" in command:
            if "importlib.metadata" in command[-1]:
                stdout = "1.4.0" if "swe-rex" in command[-1] else "0.9.127"
            else:
                stdout = "[3, 12, 12]"
        return SimpleNamespace(stdout=stdout)

    runner = Mock(side_effect=fake_run)
    monkeypatch.setattr(bootstrap.subprocess, "run", runner)
    runtime = bootstrap.install(tmp_path / "runtime", "runtime")
    graph = bootstrap.install(tmp_path / "graph", "graphify", "pinned-revision", "0.9.127")
    download.assert_called_once_with(bootstrap.SHARED_PYTHON_ROOT)
    assert runtime["python_reused"] is False
    assert graph["python_reused"] is True
    assert runtime["python_executable"] == graph["python_executable"]
    assert runtime["package_version"] == "1.4.0"
    assert graph["graphify_version"] == "0.9.127"
    installs = [c.args[0] for c in runner.call_args_list if "install" in c.args[0]]
    assert installs[0][0] == str(tmp_path / "runtime/venv/bin/python")
    assert installs[1][0] == str(tmp_path / "graph/venv/bin/python")


def test_pip_failure_preserves_runtime_manifest_and_log(tmp_path, monkeypatch, capsys):
    def fake_run(command, **kwargs):
        if "install" in command:
            raise bootstrap.subprocess.CalledProcessError(1, command)
        return SimpleNamespace(stdout="[3, 12, 12]")

    monkeypatch.setattr(
        bootstrap,
        "sys",
        SimpleNamespace(version_info=(3, 12, 12), version="3.12.12", executable="/task/python"),
    )
    monkeypatch.setattr(bootstrap.subprocess, "run", fake_run)
    with pytest.raises(bootstrap.subprocess.CalledProcessError):
        bootstrap.install(tmp_path, "runtime")
    metadata = json.loads((tmp_path / "state/bootstrap.json").read_text())
    assert metadata["status"] == "error"
    assert metadata["error_type"] == "CalledProcessError"
    assert metadata["package"] == "swe-rex"
    assert '"status": "error"' in capsys.readouterr().out


def test_bootstrap_syntax_is_compatible_with_python_38():
    ast.parse(Path(bootstrap.__file__).read_text("utf-8"), feature_version=(3, 8))


@pytest.mark.parametrize("checksum_ok,unsafe", [(True, False), (False, False), (True, True)])
@pytest.mark.parametrize("legacy_tarfile", [False, True])
def test_standalone_python_is_verified_before_extracting(
    tmp_path, monkeypatch, checksum_ok, unsafe, legacy_tarfile
):
    if legacy_tarfile:
        monkeypatch.delattr(bootstrap.tarfile, "data_filter")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        member = tarfile.TarInfo("../outside" if unsafe else "python/bin/python3")
        member.size = 4
        member.mode = 0o755
        archive.addfile(member, io.BytesIO(b"fake"))
    data = buffer.getvalue()
    monkeypatch.setattr(bootstrap.platform, "system", lambda: "Linux")
    monkeypatch.setattr(bootstrap.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(bootstrap.urllib.request, "urlopen", Mock(return_value=io.BytesIO(data)))
    monkeypatch.setattr(
        bootstrap, "PYTHON_SHA256", hashlib.sha256(data).hexdigest() if checksum_ok else "bad"
    )
    (tmp_path / "state").mkdir()
    if checksum_ok and not unsafe:
        python = bootstrap.install_python(tmp_path)
        assert python.read_bytes() == b"fake"
        assert not (tmp_path / "state/python.tar.gz").exists()
        assert json.loads((tmp_path / "state/python.json").read_text()) == bootstrap.python_pin()
    else:
        with pytest.raises(RuntimeError, match="path" if checksum_ok else "checksum"):
            bootstrap.install_python(tmp_path)
        assert not (tmp_path / "runtime/python/bin/python3").exists()
        assert not (tmp_path / "outside").exists()
