"""SWE-ReX 1.4.0 Docker startup with isolated dependencies and persistent logs.

Keep this optional, adapter-specific compatibility code out of the benchmark.
Upstream bootstrap uses the checkout's pip; its cleanup can mask startup errors.
"""

import asyncio
import base64
import shlex
import subprocess
import time
from pathlib import Path

from aiohttp import ClientError
from swerex.deployment.docker import DockerDeployment
from swerex.runtime.abstract import Command, ReadFileRequest
from swerex.runtime.config import RemoteRuntimeConfig
from swerex.runtime.remote import RemoteRuntime
from swerex.utils.free_port import find_free_port


class BoundedRemoteRuntime(RemoteRuntime):
    async def _request(self, endpoint, payload, output_class, num_retries=0):
        # SWE-ReX 1.4.0 does not apply its configured timeout to POST requests.
        # Metadata reads otherwise wait for aiohttp's five-minute default, even
        # after the agent has already established that the runtime is unavailable.
        requested = getattr(payload, "timeout", None)
        if requested is not None:
            timeout = max(10.0, float(requested) + 10.0)
        elif endpoint == "create_session":
            timeout = max(30.0, float(payload.startup_timeout) + 10.0)
        elif endpoint in {"read_file", "write_file", "close", "close_session"}:
            timeout = 30.0
        else:
            timeout = 300.0  # Preserve upstream's default for unbounded setup commands.
        try:
            return await asyncio.wait_for(
                super()._request(endpoint, payload, output_class, num_retries), timeout=timeout
            )
        except TimeoutError as exc:
            raise TimeoutError(
                f"SWE-ReX {endpoint} timed out (transport deadline: {timeout:g}s)."
            ) from exc


class LoggedDockerDeployment(DockerDeployment):
    def __init__(self, *, log_path: Path, offline: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.log_path = log_path
        self.offline = offline
        self._ready = False

    def __del__(self):
        # Normal shutdown has already released these. In particular, do not
        # create a stop() coroutine on the closed loop left by asyncio.run().
        if (
            getattr(self, "_container_process", None) is None
            and getattr(self, "_runtime", None) is None
        ):
            return
        coroutine = None
        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            coroutine = self.stop()
            if loop is None:
                asyncio.run(coroutine)
            else:
                loop.create_task(coroutine)
        except Exception:  # noqa: BLE001 - destructors cannot surface cleanup failures
            # Scheduling can fail during interpreter shutdown. Dispose of an
            # unstarted coroutine rather than emit "was never awaited".
            if coroutine is not None:
                coroutine.close()

    def _get_swerex_start_cmd(self, token: str) -> list[str]:
        if self.offline:
            return ["/opt/agent-eval-swerex/venv/bin/swerex-remote", "--auth-token", token]
        # A separate venv keeps packages out of the project. On older images,
        # the installer also supplies Python compatible with SWE-ReX.
        ripgrep = Path(__file__).with_name("install_ripgrep.py").read_text("utf-8")
        bootstrap = Path(__file__).with_name("install_tools.py").read_text("utf-8")
        command = "\n".join(
            [
                "set -eu",
                "echo 'Installing pinned ripgrep for repository search...'",
                f"python3 -I -c {shlex.quote(ripgrep)}",
                "rg --version",
                "runtime_dir=/opt/agent-eval-swerex",
                "echo 'Creating isolated SWE-ReX environment...'",
                f'python3 -I -c {shlex.quote(bootstrap)} runtime "$runtime_dir"',
                "echo 'Starting SWE-ReX server...'",
                (
                    'exec "$runtime_dir/venv/bin/python" -I '
                    f'"$runtime_dir/venv/bin/swerex-remote" --auth-token {shlex.quote(token)}'
                ),
            ]
        )
        return ["/bin/sh", "-c", command]

    async def start(self):
        # Same deployment protocol as the pinned upstream start(), but write
        # directly to a file: unread PIPEs can fill up during package installs.
        self._pull_image()
        image = self._build_image() if self._config.python_standalone_dir else self._config.image
        if not self.offline and self._config.port is None:
            self._config.port = find_free_port()
        assert self._container_name is None
        self._container_name = self._get_container_name()
        self._ready = False
        token = self._get_token()
        command = [
            self._config.container_runtime,
            "run",
            *(["--rm"] if self._config.remove_container else []),
            *(
                ["--network", "none"]
                if self.offline
                else ["-p", f"127.0.0.1:{self._config.port}:8000"]
            ),
            *(["--platform", self._config.platform] if self._config.platform else []),
            *self._config.docker_args,
            "--name",
            self._container_name,
            image,
            *self._get_swerex_start_cmd(token),
        ]
        self.logger.info("Starting runtime; container output: %s", self.log_path.resolve())
        with self.log_path.open("wb") as log:
            # Upstream stop() requires a Popen handle; only spawning is synchronous.
            self._container_process = subprocess.Popen(  # noqa: ASYNC220
                command, stdout=log, stderr=subprocess.STDOUT
            )
        self._hooks.on_custom_step("Starting runtime")
        if self.offline:
            from agent_eval.agents.offline_runtime import OfflineRuntime

            self._runtime = OfflineRuntime(self._container_name, token)
        else:
            self._runtime = BoundedRemoteRuntime.from_config(
                RemoteRuntimeConfig(port=self._config.port, timeout=1.0, auth_token=token)
            )
        await self._wait_until_alive(timeout=self._config.startup_timeout)
        self.logger.info("Runtime ready")

    async def collect_patch(self, root: str, base_commit: str) -> str:
        """Collect the final diff only from a responsive runtime, with bounded I/O."""
        try:
            alive = await asyncio.wait_for(self.is_alive(timeout=2.0), timeout=3.0)
            if not alive:
                raise RuntimeError(
                    "SWE-ReX runtime is unavailable; cannot collect the final patch."
                )
            # Same patch scope as before: include new files and agent commits.
            await asyncio.wait_for(
                self.runtime.execute(
                    Command(
                        command=(
                            "git add -A && git diff --cached --binary --full-index --no-ext-diff "
                            f"{shlex.quote(base_commit)} -- > /tmp/agent-eval-collected.patch && "
                            "base64 -w0 /tmp/agent-eval-collected.patch > /tmp/agent-eval-collected.b64"
                        ),
                        cwd=root,
                        shell=True,  # Command defaults to False; this uses && and redirection.
                        check=True,
                        timeout=60,
                    )
                ),
                timeout=70.0,
            )
            result = await asyncio.wait_for(
                self.runtime.read_file(
                    ReadFileRequest(path="/tmp/agent-eval-collected.b64", encoding="ascii")
                ),
                timeout=30.0,
            )
            return base64.b64decode(result.content, validate=True).decode("utf-8")
        except TimeoutError as exc:
            raise RuntimeError("SWE-ReX timed out while collecting the final patch.") from exc

    def _startup_error(self, message: str) -> RuntimeError:
        with self.log_path.open("rb") as log:
            log.seek(0, 2)
            log.seek(max(0, log.tell() - 6000))
            tail = log.read().decode("utf-8", errors="replace").strip()
        return RuntimeError(f"{message}\nSee {self.log_path.resolve()}\n{tail}")

    async def is_alive(self, *, timeout: float | None = None):
        if self._container_process is None or self._runtime is None:
            raise RuntimeError("SWE-ReX runtime has not started.")
        code = self._container_process.poll()
        if code is not None:
            raise self._startup_error(f"SWE-ReX container exited with code {code}.")
        return await self._runtime.is_alive(timeout=timeout)

    async def _wait_until_alive(self, timeout: float = 10.0):
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            if await self.is_alive(timeout=min(1.0, remaining)):
                self._ready = True
                return
            await asyncio.sleep(min(0.25, remaining))
        raise self._startup_error(f"SWE-ReX did not become ready within {timeout:g} seconds.")

    async def stop(self):
        try:
            # There is no server to close if bootstrap failed. Even a previously
            # healthy server may have died; it must not prevent Docker cleanup.
            if self._ready and self._runtime is not None:
                try:
                    await asyncio.wait_for(self._runtime.close(), timeout=3.0)
                except (ClientError, OSError) as exc:
                    self.logger.warning("SWE-ReX shutdown request failed: %s", exc)
        finally:
            self._runtime = None
            self._ready = False
            await super().stop()
