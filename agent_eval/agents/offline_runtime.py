"""Talk to the local SWE-ReX HTTP API over docker exec in a network-none container."""

import asyncio
import json
import subprocess
from pathlib import Path, PurePosixPath

from swerex.runtime.abstract import IsAliveResponse, UploadResponse, _ExceptionTransfer
from swerex.runtime.remote import RemoteRuntime


class OfflineRuntime(RemoteRuntime):
    def __init__(self, container: str, token: str):
        super().__init__(auth_token=token)
        self.container = container

    async def _http(self, endpoint, payload, timeout):
        command = [
            "docker",
            "exec",
            "-i",
            self.container,
            "curl",
            "--silent",
            "--show-error",
            "--noproxy",
            "*",
            "--max-time",
            str(timeout),
            "--write-out",
            "\\n%{http_code}",
            "-H",
            f"X-API-Key: {self._config.auth_token}",
        ]
        if endpoint != "is_alive":
            command.extend(["-H", "Content-Type: application/json", "--data-binary", "@-"])
        command.append(f"http://127.0.0.1:8000/{endpoint}")
        response = await asyncio.to_thread(
            subprocess.run, command, input=payload, capture_output=True, timeout=timeout + 5
        )
        if response.returncode:
            raise OSError(f"SWE-ReX {endpoint} transport exited {response.returncode}")
        body, _, status = response.stdout.rpartition(b"\n")
        if status == b"511":
            self._handle_transfer_exception(_ExceptionTransfer(**json.loads(body)["swerexception"]))
        if status != b"200":
            raise OSError(f"SWE-ReX {endpoint} returned HTTP {status.decode()}")
        return json.loads(body)

    async def is_alive(self, *, timeout=None):
        try:
            return IsAliveResponse(**await self._http("is_alive", b"", timeout or 2))
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return IsAliveResponse(is_alive=False)

    async def _request(self, endpoint, payload, output_class, num_retries=0):
        timeout = getattr(payload, "timeout", None) or getattr(payload, "startup_timeout", None)
        body = payload.model_dump_json().encode() if payload is not None else b"null"
        seconds = {"close": 2, "read_file": 25, "write_file": 25}.get(
            endpoint, (timeout or 120) + 10
        )
        return output_class(**await self._http(endpoint, body, seconds))

    async def upload(self, request):
        # Directory uploads copy the contents to the requested path, just like SWE-ReX.
        from agent_eval.docker import docker

        source = Path(request.source_path).resolve()
        target = request.target_path
        parent = target if source.is_dir() else str(PurePosixPath(target).parent)
        await asyncio.to_thread(docker, "exec", self.container, "mkdir", "-p", parent)
        src = str(source) + ("/." if source.is_dir() else "")
        await asyncio.to_thread(docker, "cp", src, f"{self.container}:{target}")
        return UploadResponse()
