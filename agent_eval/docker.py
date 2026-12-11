"""A disposable shell environment, independent of any benchmark or agent."""

import base64
import codecs
import os
import shlex
import subprocess
import tempfile
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

from agent_eval.contracts import CommandResult


def docker(*args: str, timeout: int = 60, check: bool = True) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            ["docker", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=check,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Docker is required; install/start Docker Desktop with Linux containers."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Docker command failed: {exc.stderr.strip() or exc.stdout.strip()}"
        ) from exc


def _pull_image(image: str, log_path: Path | None, *, timeout: int = 900) -> None:
    """Keep Docker's output on disk and show it while the pull is running."""
    command = ["docker", "pull", "--platform", "linux/amd64", image]
    with ExitStack() as stack:
        if log_path is None:
            temporary = stack.enter_context(tempfile.TemporaryDirectory(prefix="agent-eval-pull-"))
            log_path = Path(temporary) / "image-pull.log"
        # Separate handles: reading must not move the child's write position.
        output = stack.enter_context(log_path.open("wb"))
        reader = stack.enter_context(log_path.open("rb"))
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        started = last_output = time.monotonic()
        next_heartbeat = started + 30
        try:
            while True:
                chunk = reader.read(65536)
                if chunk:
                    print(decoder.decode(chunk), end="", flush=True)
                    last_output = time.monotonic()
                returncode = process.poll()
                if returncode is not None:
                    # Include output written between our last read and process exit.
                    while chunk := reader.read(65536):
                        print(decoder.decode(chunk), end="", flush=True)
                    print(decoder.decode(b"", final=True), end="", flush=True)
                    if returncode:
                        reader.seek(max(0, reader.tell() - 4096))
                        detail = reader.read().decode("utf-8", errors="replace").strip()
                        raise RuntimeError(f"Docker pull failed ({returncode}):\n{detail}")
                    return
                now = time.monotonic()
                if now - started >= timeout:
                    raise subprocess.TimeoutExpired(command, timeout)
                if now >= next_heartbeat:
                    print(
                        f"\nImage pull still running: {now - started:.0f}s elapsed; "
                        f"last Docker output {now - last_output:.0f}s ago. "
                        "Silence alone does not establish a stall.",
                        flush=True,
                    )
                    next_heartbeat = now + 30
                time.sleep(0.2)
        finally:
            if process.poll() is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            process.wait(timeout=5)


def ensure_image(image: str, *, log_path: Path | None = None, pull_timeout: int = 900) -> None:
    info = docker("info", "--format", "{{.OSType}}")
    if info.stdout.strip() != "linux":
        raise RuntimeError("Switch Docker Desktop to Linux containers.")
    if docker("image", "inspect", image, check=False).returncode:
        print(f"Pulling {image} (the first download may take several minutes)...", flush=True)
        if log_path is not None:
            print(f"Image pull log: {log_path.resolve()}", flush=True)
        _pull_image(image, log_path, timeout=pull_timeout)


class DockerEnvironment:
    offline_solver = False

    def __init__(self, image: str, cwd: str, *, offline_solver=False, graph_image=None):
        self.image = image
        self.cwd = cwd
        self.offline_solver = offline_solver
        self.graph_image = graph_image
        self.name = f"agent-eval-{uuid.uuid4().hex[:12]}"

    def __enter__(self):
        memory = os.environ.get("PROMAX_DOCKER_MEMORY", "12g")
        cpus = os.environ.get("PROMAX_DOCKER_CPUS", "4")
        try:
            docker(
                "run",
                "-d",
                "--rm",
                "--name",
                self.name,
                "--hostname",
                self.name,
                "--add-host",
                f"{self.name}:127.0.0.1",
                "--platform",
                "linux/amd64",
                "--network",
                "none",
                "--memory",
                memory,
                "--memory-swap",
                memory,
                "--cpus",
                cpus,
                "--user",
                "root",
                "--workdir",
                self.cwd,
                "--entrypoint",
                "/bin/bash",
                self.image,
                "-c",
                "exec sleep infinity",
            )
        except BaseException:
            self.close()
            raise
        return self

    def execute(self, command: str, *, timeout: int = 120) -> CommandResult:
        # The in-container timeout also kills the command, not just the docker client.
        try:
            result = docker(
                "exec",
                "-w",
                self.cwd,
                self.name,
                "timeout",
                "--signal=KILL",
                str(timeout),
                "bash",
                "-lc",
                command,
                timeout=timeout + 15,
                check=False,
            )
            return CommandResult(result.stdout + result.stderr, result.returncode)
        except subprocess.TimeoutExpired as exc:
            raw = exc.stdout or b""
            output = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
            return CommandResult(output + "\nDocker command timed out.", 124)

    def checked(self, command: str, *, timeout: int = 120) -> str:
        result = self.execute(command, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f"Container command failed ({result.returncode}):\n{result.output}")
        return result.output

    def copy_in(self, source: Path, destination: str) -> None:
        docker("cp", str(source.resolve()), f"{self.name}:{destination}")

    def prepare(self, base_commit: str) -> None:
        self.checked(f"git reset --hard {shlex.quote(base_commit)}")

    def patch(self, base_commit: str) -> str:
        # The shell transport normalizes newlines. Cross it as ASCII so a carriage
        # return in a diff hunk remains part of the candidate's Git blob.
        self.checked(
            "git add -A && git diff --cached --binary --full-index "
            f"--no-ext-diff {shlex.quote(base_commit)} -- > /tmp/agent-eval-collected.patch"
        )
        encoded = self.checked("base64 -w0 /tmp/agent-eval-collected.patch")
        return base64.b64decode(encoded.strip(), validate=True).decode("utf-8")

    def close(self) -> None:
        docker("rm", "-f", self.name, check=False)

    def __exit__(self, *_):
        self.close()
