import builtins
import importlib
import subprocess
import sys
from unittest.mock import Mock

import pytest

docker_module = importlib.import_module("agent_eval.docker")


def local_pull(monkeypatch, code):
    """Substitute a tiny local process; never contact Docker or the network."""
    popen = subprocess.Popen
    processes = []

    def start(command, **kwargs):
        assert command == ["docker", "pull", "--platform", "linux/amd64", "fake:image"]
        process = popen([sys.executable, "-u", "-c", code], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(docker_module.subprocess, "Popen", start)
    return processes


def test_progress_is_displayed_and_saved_before_process_finishes(tmp_path, monkeypatch, capsys):
    acknowledgement = tmp_path / "progress-seen"
    code = (
        "import pathlib, time, sys\n"
        f"ack = pathlib.Path({str(acknowledgement)!r})\n"
        "print('layer: Downloading 1/2', flush=True)\n"
        "deadline = time.monotonic() + 5\n"
        "while not ack.exists() and time.monotonic() < deadline: time.sleep(0.01)\n"
        "if not ack.exists(): sys.exit(9)\n"
        "print('layer: Pull complete', flush=True)\n"
    )
    processes = local_pull(monkeypatch, code)
    log = tmp_path / "image-pull.log"

    def display(*args, **kwargs):
        if any("Downloading 1/2" in str(arg) for arg in args):
            assert processes[0].poll() is None
            assert "Downloading 1/2" in log.read_text()
            acknowledgement.touch()
        builtins.print(*args, **kwargs)

    monkeypatch.setattr(docker_module, "print", display, raising=False)
    docker_module._pull_image("fake:image", log)
    assert "Pull complete" in capsys.readouterr().out
    assert log.read_text().splitlines() == ["layer: Downloading 1/2", "layer: Pull complete"]
    assert processes[0].returncode == 0


def test_pull_failure_preserves_stderr_and_reports_failure(tmp_path, monkeypatch):
    local_pull(monkeypatch, "import sys; print('registry unavailable', file=sys.stderr); sys.exit(2)")
    log = tmp_path / "image-pull.log"
    with pytest.raises(RuntimeError, match="Docker pull failed.*2"):
        docker_module._pull_image("fake:image", log)
    assert "registry unavailable" in log.read_text()


def test_pull_timeout_stops_client_and_preserves_log(tmp_path, monkeypatch):
    processes = local_pull(monkeypatch, "import time; print('downloading', flush=True); time.sleep(30)")
    log = tmp_path / "image-pull.log"
    with pytest.raises(subprocess.TimeoutExpired):
        docker_module._pull_image("fake:image", log, timeout=1)
    assert processes[0].poll() is not None
    assert log.exists()


def test_keyboard_interrupt_stops_pull_client(tmp_path, monkeypatch):
    processes = local_pull(monkeypatch, "import time; time.sleep(30)")

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(docker_module.time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        docker_module._pull_image("fake:image", tmp_path / "image-pull.log")
    assert processes[0].poll() is not None


def test_quiet_pull_reports_waiting_without_aborting(tmp_path, monkeypatch, capsys):
    process = Mock()
    process.poll.side_effect = [None, None, None, 0, 0]
    monkeypatch.setattr(docker_module.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(docker_module.time, "monotonic", Mock(side_effect=[0, 0, 31, 61]))
    monkeypatch.setattr(docker_module.time, "sleep", Mock())
    docker_module._pull_image("fake:image", tmp_path / "image-pull.log")
    output = capsys.readouterr().out
    assert "31s elapsed; last Docker output 31s ago" in output
    assert "61s elapsed; last Docker output 61s ago" in output
    process.kill.assert_not_called()


def test_cached_image_does_not_start_a_pull(tmp_path, monkeypatch):
    calls = Mock(side_effect=[Mock(stdout="linux\n"), Mock(returncode=0)])
    pull = Mock()
    monkeypatch.setattr(docker_module, "docker", calls)
    monkeypatch.setattr(docker_module, "_pull_image", pull)
    log = tmp_path / "image-pull.log"
    docker_module.ensure_image("fake:image", log_path=log)
    pull.assert_not_called()
    assert not log.exists()
