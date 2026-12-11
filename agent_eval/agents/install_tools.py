"""Container-only SWE-ReX/Graphify bootstrap, runnable with task Python 3.8+."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

MAX_PYTHON = (3, 15, 0)
RUNTIME_VERSION = "1.4.0"
SHARED_PYTHON_ROOT = Path("/opt/agent-eval-python")
FALLBACK_VERSION = "3.12.12"
PYTHON_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20251014/"
    "cpython-3.12.12%2B20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
)
# Official GitHub release asset digest. Only the Linux/amd64 solving image uses this.
PYTHON_SHA256 = "c74addcd1b033a6e4d60ead3ab47fcc995569027e01d3061c4a934f363c4a0cf"


def python_pin() -> dict:
    return {"version": FALLBACK_VERSION, "url": PYTHON_URL, "sha256": PYTHON_SHA256}


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def clean_env() -> dict:
    return {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}
        and not key.startswith("GRAPHIFY_")
        and not key.endswith(("API_KEY", "API_TOKEN"))
    }


def within(path: Path, root: Path) -> bool:
    # Path.is_relative_to was only added in Python 3.9.
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def install_python(remote: Path) -> Path:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("The bundled tools Python requires the Linux/amd64 solving image.")
    (remote / "state").mkdir(parents=True, exist_ok=True)
    archive = remote / "state" / "python.tar.gz"
    digest = hashlib.sha256()
    print(f"Downloading isolated Python {FALLBACK_VERSION}...", flush=True)
    with urllib.request.urlopen(PYTHON_URL, timeout=120) as response, archive.open("wb") as out:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != PYTHON_SHA256:
        raise RuntimeError("Tools Python archive checksum mismatch.")
    destination = remote / "runtime"
    destination.mkdir()
    with tarfile.open(archive, "r:gz") as bundle:
        # Support older Python without tarfile's newer data filter. Validate
        # each member/link as it is extracted; the archive is also checksum-pinned.
        for member in bundle:
            target = destination / member.name
            if not within(target, destination / "python"):
                raise RuntimeError("Python archive contains an unexpected path.")
            if member.issym() or member.islnk():
                link = (target.parent if member.issym() else destination) / member.linkname
                if not within(link, destination / "python"):
                    raise RuntimeError("Python archive contains an external link.")
            if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                raise RuntimeError("Python archive contains an unsupported entry.")
            if hasattr(tarfile, "data_filter"):
                bundle.extract(member, destination, filter="data")
            else:
                bundle.extract(member, destination)
    executable = destination / "python" / "bin" / "python3"
    if not executable.exists():
        raise RuntimeError("Python archive is missing python/bin/python3.")
    archive.unlink()
    write_json(remote / "state" / "python.json", python_pin())
    return executable


def install(remote: Path, mode: str, revision: str = "", expected_version: str = "") -> dict:
    # Two fixed tooling environments; neither changes the task's interpreter.
    if mode == "runtime":
        minimum, package, expected_version = (3, 10, 0), "swe-rex", RUNTIME_VERSION
        requirement = f"swe-rex=={RUNTIME_VERSION}"
        label = "SWE-ReX"
    elif mode == "graphify":
        minimum, package = (3, 11, 5), "graphifyy"
        requirement = f"https://github.com/Graphify-Labs/graphify/archive/{revision}.tar.gz"
        label = "Graphify"
    else:
        raise ValueError(f"Unknown tooling environment: {mode}")
    state = remote / "state"
    state.mkdir(parents=True, exist_ok=True)
    environment = clean_env()
    fallback = not minimum <= sys.version_info[:3] < MAX_PYTHON
    metadata = {
        "bootstrap_revision": 3,
        "tool": mode,
        "original_python": sys.version.split()[0],
        "python_source": "standalone" if fallback else "image",
        "python_reused": False,
        "python_url": PYTHON_URL if fallback else None,
        "python_sha256": PYTHON_SHA256 if fallback else None,
        "package": package,
        "status": "starting",
    }
    if mode == "graphify":
        metadata["graphify_revision"] = revision
    manifest = state / "bootstrap.json"
    write_json(manifest, metadata)

    def run(command, *, timeout=120, capture_output=False):
        return subprocess.run(
            command,
            cwd=remote,
            env=environment,
            check=True,
            timeout=timeout,
            capture_output=capture_output,
            text=True,
        )

    try:
        python = Path(sys.executable)
        if fallback:
            python = SHARED_PYTHON_ROOT / "runtime" / "python" / "bin" / "python3"
            pin = SHARED_PYTHON_ROOT / "state" / "python.json"
            reused = (
                python.exists()
                and pin.exists()
                and json.loads(pin.read_text(encoding="utf-8")) == python_pin()
            )
            metadata["python_reused"] = reused
            if reused:
                print(f"Reusing isolated Python {FALLBACK_VERSION}...", flush=True)
            else:
                python = install_python(SHARED_PYTHON_ROOT)
        probe = run(
            [
                str(python),
                "-I",
                "-c",
                "import json,sys; print(json.dumps(list(sys.version_info[:3])))",
            ],
            capture_output=True,
        )
        version = tuple(json.loads(probe.stdout))
        if not minimum <= version < MAX_PYTHON or (
            fallback and version != tuple(map(int, FALLBACK_VERSION.split(".")))
        ):
            raise RuntimeError(f"Unexpected {label} Python version: {version}")
        metadata.update(python_version=".".join(map(str, version)), python_executable=str(python))
        write_json(manifest, metadata)
        print(
            f"Creating {label} venv with Python {metadata['python_version']} "
            f"(task Python: {metadata['original_python']})",
            flush=True,
        )
        venv = remote / "venv"
        run([str(python), "-I", "-m", "venv", str(venv)])
        tool_python = str(venv / "bin" / "python")
        lock = Path("/opt/bootstrap") / ("container-graph.txt" if mode == "graphify" else "container-task.txt")
        pip = [tool_python, "-I", "-m", "pip", "--isolated"]
        run(
            [
                *pip,
                "install",
                "--disable-pip-version-check",
                "--no-input",
                *(["--constraint", str(lock)] if lock.is_file() else []),
                requirement,
            ],
            timeout=600,
        )
        installed = run(
            [
                tool_python,
                "-I",
                "-c",
                f"from importlib.metadata import version; print(version({package!r}))",
            ],
            capture_output=True,
        ).stdout.strip()
        if installed != expected_version:
            raise RuntimeError(f"Expected {package} {expected_version}, installed {installed}.")
        frozen = run([*pip, "freeze"], capture_output=True)
        (state / "requirements.txt").write_text(frozen.stdout, encoding="utf-8")
        metadata.update(status="installed", package_version=installed)
        if mode == "graphify":
            metadata["graphify_version"] = installed
        return metadata
    except Exception as exc:
        metadata.update(status="error", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        write_json(manifest, metadata)
        # Runtime startup may fail before artifacts can be copied out. Docker's
        # stdout is saved on the host, so preserve this small manifest there too.
        print("Tool bootstrap: " + json.dumps(metadata, sort_keys=True), flush=True)


if __name__ == "__main__":
    install(Path(sys.argv[2]), sys.argv[1], *sys.argv[3:])
