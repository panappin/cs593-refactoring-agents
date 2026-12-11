"""Graphify setup for SWE-agent. No benchmark knowledge or model calls."""

import json
import shlex
import time
from pathlib import Path

from agent_eval.agents.graphify_tools.graph_tools import REVISION, VERSION
from agent_eval.docker import docker

BUNDLE = Path(__file__).with_name("graphify_tools")
REMOTE = "/opt/agent-eval-graphify"
PYTHON = f"{REMOTE}/venv/bin/python"


def configure(settings: dict) -> None:
    settings["tools"].setdefault("bundles", []).append({"path": str(BUNDLE.resolve())})
    skill = (BUNDLE / "SKILL.md").read_text(encoding="utf-8")
    settings["templates"]["system_template"] += "\n\n" + skill


def _run_setup(env, command: str, *, stage: str, log: str, timeout: int) -> None:
    # communicate(check="raise") closes/removes the container before our finally
    # block can collect diagnostics. Preserve the status ourselves and raise here.
    status = f"{REMOTE}/state/{stage}.exit_code"
    wrapped = (
        f"(\nset +e\n{command} > {shlex.quote(log)} 2>&1\n"
        f"graphify_setup_status=$?\nprintf '%s\\n' \"$graphify_setup_status\" > {shlex.quote(status)}\n)"
    )
    env.communicate(wrapped, check="ignore", timeout=timeout)
    code = int(env.read_file(status, encoding="utf-8").strip())
    if code:
        try:
            tail = env.read_file(log, encoding="utf-8")[-4000:]
        except Exception:  # noqa: BLE001 - diagnostics must not mask the setup failure
            tail = f"Could not read {log}; inspect the collected setup artifacts."
        raise RuntimeError(f"Graphify {stage} failed (exit {code}).\n{tail}")


def prepare(env, root: str) -> dict:
    started = time.perf_counter()
    env.execute_command(f"mkdir -p {REMOTE}/state", check=True)
    env.write_file(f"{REMOTE}/graph_tools.py", (BUNDLE / "graph_tools.py").read_text("utf-8"))
    env.write_file(
        f"{REMOTE}/install_tools.py",
        Path(__file__).with_name("install_tools.py").read_text("utf-8"),
    )
    install = f"python3 -I {REMOTE}/install_tools.py graphify {REMOTE} {REVISION} {VERSION}"
    if getattr(getattr(env, "deployment", None), "offline", False) is True:
        print("Checking preinstalled Graphify...", flush=True)
        install = f"test -x {PYTHON} && {PYTHON} -c \"from importlib.metadata import version; assert version('graphifyy') == '{VERSION}'\""
    else:
        print("Installing pinned Graphify in its isolated container environment...", flush=True)
    _run_setup(
        env,
        install,
        stage="install",
        log=f"{REMOTE}/state/install.log",
        timeout=900,
    )
    installation_seconds = time.perf_counter() - started
    bootstrap = json.loads(env.read_file(f"{REMOTE}/state/bootstrap.json", encoding="utf-8"))
    print("Building Graphify code graph from the task checkout...", flush=True)
    _run_setup(
        env,
        f"{PYTHON} {REMOTE}/graph_tools.py build {shlex.quote(root)}",
        stage="build",
        log=f"{REMOTE}/state/build.log",
        timeout=660,
    )
    manifest = json.loads(env.read_file(f"{REMOTE}/state/manifest.json", encoding="utf-8"))
    return {"installation_seconds": installation_seconds, "bootstrap": bootstrap, **manifest}


def collect(env, directory: Path) -> dict:
    # Read artifacts back before the solving container is removed. docker cp
    # avoids stuffing a potentially large graph into a model/tool observation.
    target = directory / "graphify"
    target.mkdir(exist_ok=True)
    docker("cp", f"{env.deployment.container_name}:{REMOTE}/state/.", str(target), timeout=120)
    log_path = target / "queries.jsonl"
    records = (
        [json.loads(line) for line in log_path.read_text("utf-8").splitlines()]
        if (log_path.exists())
        else []
    )
    queries = [r for r in records if r["command"] not in {"build", "graph_refresh"}]
    refreshes = [r for r in records if r["command"] == "graph_refresh"]
    return {
        "query_calls": len(queries),
        "refresh_calls": len(refreshes),
        "failed_commands": sum(r["returncode"] != 0 for r in records),
        "query_seconds": sum(r["seconds"] for r in queries),
        "refresh_seconds": sum(r["seconds"] for r in refreshes),
        "used": bool(queries),
    }
