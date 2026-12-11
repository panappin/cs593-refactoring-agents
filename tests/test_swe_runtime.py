"""Exercise the installed SWE-ReX wrapper with no Docker, network or model calls."""

import asyncio
import base64
import inspect
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

runtime_module = pytest.importorskip("agent_eval.agents.swe_runtime")


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    deployment = runtime_module.LoggedDockerDeployment(
        image="task:image",
        pull="never",
        port=54321,
        platform="linux/amd64",
        docker_args=["--memory", "12g", "--entrypoint", ""],
        log_path=tmp_path / "runtime.log",
    )
    process = Mock()
    process.poll.return_value = None
    process.wait.return_value = 0
    remote = Mock()
    remote.is_alive = AsyncMock(return_value=True)
    remote.close = AsyncMock()
    factory = Mock(return_value=remote)
    monkeypatch.setattr(runtime_module.RemoteRuntime, "from_config", factory)

    def launch(command, *, stdout, stderr):
        # The child writes to a real file, not a PIPE that can stall bootstrap.
        assert stderr == subprocess.STDOUT
        stdout.write(b"Bootstrap output\n")
        stdout.flush()
        return process

    popen = Mock(side_effect=launch)
    kill_container = Mock()
    monkeypatch.setattr(runtime_module.subprocess, "Popen", popen)
    monkeypatch.setattr(runtime_module.subprocess, "check_call", kill_container)
    return SimpleNamespace(
        deployment=deployment,
        process=process,
        remote=remote,
        popen=popen,
        kill_container=kill_container,
    )


def test_start_uses_isolated_pinned_runtime_and_persists_output(runtime):
    deployment = runtime.deployment
    asyncio.run(deployment.start())
    command = runtime.popen.call_args.args[0]
    assert command[:5] == ["docker", "run", "--rm", "-p", "127.0.0.1:54321:8000"]
    assert "task:image" in command
    script = command[-1]
    # The source, including its checksum and quotes, survives shell encoding.
    arguments = shlex.split(script)
    installer = arguments[arguments.index("python3") + 3]
    assert installer == Path(runtime_module.__file__).with_name("install_ripgrep.py").read_text(
        "utf-8"
    )
    runtime_command = arguments.index("python3", arguments.index("python3") + 1)
    assert arguments[runtime_command + 1 : runtime_command + 3] == ["-I", "-c"]
    assert arguments[runtime_command + 3] == Path(runtime_module.__file__).with_name(
        "install_tools.py"
    ).read_text("utf-8")
    assert arguments[runtime_command + 4 : runtime_command + 6] == ["runtime", "$runtime_dir"]
    assert 'exec "$runtime_dir/venv/bin/python" -I "$runtime_dir/venv/bin/swerex-remote"' in script
    assert 'python3 -m venv "$runtime_dir"' not in script
    assert script.index("Installing pinned ripgrep") < script.index("Starting SWE-ReX server")
    assert "python3 -m pip install" not in script
    assert deployment.log_path.read_text() == "Bootstrap output\n"
    asyncio.run(deployment.stop())
    runtime.remote.close.assert_awaited_once()
    runtime.kill_container.assert_called_once()


def test_early_exit_reports_bootstrap_output_and_skips_http_cleanup(runtime):
    runtime.process.poll.return_value = 1
    with pytest.raises(RuntimeError, match="container exited with code 1") as error:
        asyncio.run(runtime.deployment.start())
    assert "Bootstrap output" in str(error.value)
    assert "runtime.log" in str(error.value)
    runtime.remote.is_alive.assert_not_awaited()
    asyncio.run(runtime.deployment.stop())
    runtime.remote.close.assert_not_awaited()
    runtime.kill_container.assert_called_once()


def test_patch_collection_checks_liveness_and_preserves_full_diff(runtime):
    asyncio.run(runtime.deployment.start())
    runtime.remote.execute = AsyncMock()
    raw = b"diff --git a/file b/file\n@@ -1 +1 @@\n-old\r\n+new\n"
    runtime.remote.read_file = AsyncMock(
        return_value=SimpleNamespace(content=base64.b64encode(raw).decode())
    )
    patch = asyncio.run(runtime.deployment.collect_patch("/repo path", "base-commit"))
    assert patch.encode() == raw
    command = runtime.remote.execute.call_args.args[0]
    assert command.cwd == "/repo path" and command.timeout == 60 and command.check
    assert command.shell is True  # SWE-ReX must interpret && and the patch-file redirection.
    assert (
        "git add -A && git diff --cached --binary --full-index --no-ext-diff base-commit --"
        in command.command
    )
    assert "base64 -w0 /tmp/agent-eval-collected.patch" in command.command
    assert runtime.remote.read_file.call_args.args[0].path == "/tmp/agent-eval-collected.b64"
    asyncio.run(runtime.deployment.stop())


def test_unresponsive_runtime_skips_patch_requests_and_still_shuts_down(runtime):
    asyncio.run(runtime.deployment.start())
    runtime.remote.is_alive.return_value = False
    runtime.remote.execute = AsyncMock()
    runtime.remote.read_file = AsyncMock()
    with pytest.raises(RuntimeError, match="runtime is unavailable"):
        asyncio.run(runtime.deployment.collect_patch("/repo", "base"))
    runtime.remote.execute.assert_not_called()
    runtime.remote.read_file.assert_not_called()
    asyncio.run(runtime.deployment.stop())
    runtime.kill_container.assert_called_once()


@pytest.mark.parametrize("timeout_at", [1, 2, 3])
def test_patch_collection_deadline_stops_further_requests(runtime, monkeypatch, timeout_at):
    asyncio.run(runtime.deployment.start())
    runtime.remote.execute = AsyncMock()
    runtime.remote.read_file = AsyncMock(return_value=SimpleNamespace(content="patch"))
    deadlines = []

    async def wait_for(request, *, timeout):
        deadlines.append(timeout)
        if len(deadlines) == timeout_at:
            request.close()
            raise TimeoutError
        return await request

    with monkeypatch.context() as patch:
        patch.setattr(runtime_module.asyncio, "wait_for", wait_for)
        with pytest.raises(RuntimeError, match="timed out while collecting"):
            asyncio.run(runtime.deployment.collect_patch("/repo", "base"))
    assert deadlines == [3.0, 70.0, 30.0][:timeout_at]
    if timeout_at < 3:
        runtime.remote.read_file.assert_not_called()
    asyncio.run(runtime.deployment.stop())
    runtime.kill_container.assert_called_once()


@pytest.mark.parametrize(
    "endpoint,payload,deadline",
    [
        ("read_file", None, 30.0),
        ("write_file", None, 30.0),
        ("run_in_session", SimpleNamespace(timeout=120), 130.0),
        ("run_in_session", SimpleNamespace(timeout=900), 910.0),
        ("execute", SimpleNamespace(timeout=None), 300.0),
    ],
)
def test_transport_bounds_reads_and_respects_requested_command_time(
    monkeypatch, endpoint, payload, deadline
):
    request = AsyncMock(return_value="response")
    monkeypatch.setattr(runtime_module.RemoteRuntime, "_request", request)
    timeouts = []

    async def wait_for(coroutine, *, timeout):
        timeouts.append(timeout)
        return await coroutine

    monkeypatch.setattr(runtime_module.asyncio, "wait_for", wait_for)
    remote = runtime_module.BoundedRemoteRuntime(port=1234, auth_token="test-token")
    assert asyncio.run(remote._request(endpoint, payload, dict)) == "response"
    request.assert_awaited_once_with(endpoint, payload, dict, 0)
    assert timeouts == [deadline]


def test_transport_timeout_is_explicit_and_does_not_retry(monkeypatch):
    request = AsyncMock()
    monkeypatch.setattr(runtime_module.RemoteRuntime, "_request", request)

    async def wait_for(coroutine, *, timeout):
        coroutine.close()
        raise TimeoutError

    monkeypatch.setattr(runtime_module.asyncio, "wait_for", wait_for)
    remote = runtime_module.BoundedRemoteRuntime(port=1234, auth_token="test-token")
    with pytest.raises(TimeoutError, match="read_file timed out.*30s"):
        asyncio.run(remote._request("read_file", None, dict))
    assert request.call_count == 1


def test_start_retries_until_server_is_ready(runtime, monkeypatch):
    runtime.remote.is_alive.side_effect = [False, False, True]
    monkeypatch.setattr(runtime_module.asyncio, "sleep", AsyncMock())
    asyncio.run(runtime.deployment.start())
    assert runtime.remote.is_alive.await_count == 3
    assert runtime.deployment._ready is True
    asyncio.run(runtime.deployment.stop())


def test_start_timeout_reports_log_without_reading_open_pipes(runtime, monkeypatch):
    runtime.deployment._config.startup_timeout = 1
    runtime.remote.is_alive.return_value = False
    monkeypatch.setattr(
        runtime_module, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 0, 2]))
    )
    monkeypatch.setattr(runtime_module.asyncio, "sleep", AsyncMock())
    with pytest.raises(RuntimeError, match="within 1 seconds") as error:
        asyncio.run(runtime.deployment.start())
    assert "Bootstrap output" in str(error.value)
    asyncio.run(runtime.deployment.stop())
    runtime.remote.close.assert_not_awaited()
    runtime.kill_container.assert_called_once()


def test_refused_shutdown_still_kills_container_and_is_idempotent(runtime):
    asyncio.run(runtime.deployment.start())
    runtime.remote.close.side_effect = ConnectionRefusedError("server died")
    asyncio.run(runtime.deployment.stop())
    asyncio.run(runtime.deployment.stop())
    runtime.remote.close.assert_awaited_once()
    runtime.kill_container.assert_called_once()
    runtime.process.kill.assert_called_once()
    assert runtime.deployment._runtime is None
    assert runtime.deployment.container_name is None


def test_shutdown_request_has_deadline_and_cannot_block_cleanup(runtime, monkeypatch):
    asyncio.run(runtime.deployment.start())

    async def timed_out(request, *, timeout):
        assert timeout == 3.0
        request.close()
        raise TimeoutError("server stalled")

    monkeypatch.setattr(runtime_module.asyncio, "wait_for", timed_out)
    asyncio.run(runtime.deployment.stop())
    runtime.kill_container.assert_called_once()
    runtime.process.kill.assert_called_once()


def test_destructor_after_normal_shutdown_does_not_create_a_coroutine(runtime, monkeypatch):
    asyncio.run(runtime.deployment.start())
    asyncio.run(runtime.deployment.stop())
    stop = AsyncMock()
    runtime.deployment.stop = stop
    monkeypatch.setattr(
        runtime_module.asyncio, "get_running_loop", Mock(side_effect=AssertionError)
    )
    runtime.deployment.__del__()
    stop.assert_not_called()
    runtime.kill_container.assert_called_once()


def test_destructor_with_closed_default_loop_awaits_cleanup(runtime):
    asyncio.run(runtime.deployment.start())
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    asyncio.set_event_loop(closed_loop)
    try:
        runtime.deployment.__del__()
    finally:
        asyncio.set_event_loop(None)
    runtime.remote.close.assert_awaited_once()
    runtime.kill_container.assert_called_once()
    assert runtime.deployment._container_process is None


def test_destructor_schedules_cleanup_on_a_running_loop(runtime):
    async def run():
        await runtime.deployment.start()
        runtime.deployment.__del__()
        # Wait for the scheduled stop, without starting an extra cleanup.
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        await asyncio.gather(*pending)

    asyncio.run(run())
    runtime.remote.close.assert_awaited_once()
    runtime.kill_container.assert_called_once()


def test_destructor_closes_coroutine_when_scheduling_is_unavailable(runtime, monkeypatch):
    runtime.deployment._container_process = runtime.process
    attempts = []

    def cannot_schedule(coroutine):
        attempts.append(coroutine)
        raise RuntimeError("event loop shutting down")

    monkeypatch.setattr(
        runtime_module.asyncio,
        "get_running_loop",
        lambda: SimpleNamespace(create_task=cannot_schedule),
    )
    runtime.deployment.__del__()
    assert len(attempts) == 1
    assert inspect.getcoroutinestate(attempts[0]) == inspect.CORO_CLOSED
    # No container was actually started in this test.
    runtime.deployment._container_process = None
