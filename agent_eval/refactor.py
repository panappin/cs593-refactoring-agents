"""Offline source-task evaluation. Controls and grading tools enter fresh grading containers only."""

import hashlib
import json
import re
import time
import tempfile
from pathlib import Path, PurePosixPath

from agent_eval.metrics import save as _json
from agent_eval.docker import DockerEnvironment
ASSETS = Path(__file__).with_name("refactor_assets")
from agent_eval.test_counts import counts

GRADER = "/opt/refactor-grader"
PROTOCOL = "private-refactor-v1"
PYTHON_TASKS = {2, 3, 8}
PRIMARY = {
    1: "src/worker/openai-transport.ts",
    2: "src/detectors",
    3: "core/interfaces/iBroker.py",
    4: "packages/engine/src/lifecycle.ts",
    5: "packages/engine/src/betting.ts",
    6: "packages/engine/src/settlement.ts",
    7: "apps/server/src/index.ts",
    8: "poker_starter/engine.py",
}


def number(task):
    return int(task["instance_id"].rsplit("-task", 1)[1])


def signature(task, image):
    digest = hashlib.sha256(json.dumps([task, image, PROTOCOL], sort_keys=True).encode())
    for f in [Path(__file__), *sorted(ASSETS.glob("*.py")), *sorted(ASSETS.glob("*.cjs"))]:
        digest.update(f.read_bytes())
    return digest.hexdigest()


def native(task):
    index = number(task)
    if index == 2:
        return ["PYTHONPATH=. python tests/interfaces/IDetectorTest.py -v"]
    if index == 3:
        return [f"python -I {GRADER}/check_python.py 3-behavior"]
    if index == 8:
        return [
            "python -m unittest discover -s tests -v",
            "python -m poker_starter.engine test",
            "node --test --test-reporter=tap tests/ui.test.mjs",
        ]
    return task["existing_test_commands"]


def scope(index, name, status):
    p = PurePosixPath(name)
    if status not in {"A", "M"} or p.is_absolute() or ".." in p.parts:
        return False
    if index == 1:
        return name in {
            PRIMARY[1],
            *(f"src/worker/{k}-openai.ts" for k in ("metadata", "summary", "question")),
        }
    if index == 2:
        return status == "M" and p.parent.as_posix() == PRIMARY[2] and p.suffix == ".py"
    if index == 3:
        return name in {
            PRIMARY[3],
            *(f"core/execution/{k}.py" for k in ("fill_policy", "order_book", "__init__")),
        }
    if name == PRIMARY[index]:
        return True
    root = PurePosixPath(PRIMARY[index]).parent
    if not p.is_relative_to(root) or p.suffix != (".py" if index == 8 else ".ts"):
        return False
    return status == "A" or index in {4, 5, 7} and name != PRIMARY[4]


def run_checks(task, images, logdir, *, mode, patch=None, timeout=900):
    index = number(task)
    logdir.mkdir(parents=True, exist_ok=True)
    checks = []
    if mode == "positive":
        # Exercise the exact submission round trip during calibration. Staging the
        # edits directly in the grading container misses transfer and index errors.
        control = "control_python.py" if index in PYTHON_TASKS else "control_ts.cjs"
        runner = "python -I" if index in PYTHON_TASKS else "node"
        with DockerEnvironment(images["task"], "/testbed") as builder:
            builder.copy_in(ASSETS / control, f"/tmp/{control}")
            builder.checked(f"{runner} /tmp/{control} {index}")
            patch = logdir / "control.patch"
            patch.write_bytes(builder.patch("HEAD").encode("utf-8"))
    with DockerEnvironment(images["task"], "/testbed") as env:
        env.checked(f"mkdir -p {GRADER}")
        checker = "check_python.py" if index in PYTHON_TASKS else "check_ts.cjs"
        executable = "python -I" if index in PYTHON_TASKS else "node"
        env.copy_in(ASSETS / checker, f"{GRADER}/{checker}")
        if patch is not None and patch.stat().st_size:
            env.copy_in(patch, "/tmp/submitted.patch")
            # Image layers can retain stale Git index stat entries even when the
            # file contents match HEAD. Refresh before asking apply to compare both.
            env.checked("git update-index --refresh")
            applied = env.execute("git apply --index --binary /tmp/submitted.patch")
            (logdir / "apply.log").write_text(applied.output, encoding="utf-8")
            if applied.returncode:
                return {"status": "apply_failed", "checks": []}
        diff = env.checked("git diff --cached --name-status --no-renames -z HEAD").split("\0")
        changed = list(zip(diff[::2], diff[1::2]))
        raw = env.checked("git diff --cached --raw -z HEAD")
        # Reject symlinks, gitlinks and mode changes in submissions.
        ordinary = all(
            m[1] == "100644" and m[0] in {"000000", "100644"}
            for m in re.findall(r"(?:^|\x00):(\d{6}) (\d{6}) ", raw)
        )
        allowed = all(scope(index, name, status) for status, name in changed) and ordinary
        checks.append({"name": "scope", "passed": allowed, "files": changed})
        if not allowed:
            return {"status": "failed", "checks": checks}
        commands = [("behavior", cmd) for cmd in native(task)]
        commands.append(("structure", f"{executable} {GRADER}/{checker} {index}"))
        for i, (kind, cmd) in enumerate(commands, 1):
            print(f"  [{mode} {i}/{len(commands)}] {cmd}", flush=True)
            start = time.perf_counter()
            response = env.execute(cmd, timeout=timeout)
            log = f"{i:02d}-{kind}.log"
            (logdir / log).write_text(response.output, encoding="utf-8")
            checks.append(
                {
                    "name": kind,
                    "command": cmd,
                    "returncode": response.returncode,
                    "passed": response.returncode == 0,
                    "seconds": time.perf_counter() - start,
                    "tests": counts(response.output),
                    "log": log,
                }
            )
    if any(c.get("returncode") in (124, 137) for c in checks):
        status = "timeout"
    else:
        status = "passed" if all(c["passed"] for c in checks) else "failed"
    return {"status": status, "checks": checks}


def calibrate(task, images, root):
    fingerprint = signature(task, images["task"])
    directory = root / (task["instance_id"] + "-" + fingerprint[:16])
    record = directory / "calibration.json"
    if record.is_file():
        old = json.loads(record.read_text("utf-8"))
        if old.get("signature") == fingerprint and old.get("status") == "calibrated":
            return record
    print(f"Calibrating {task['instance_id']} on base and positive control", flush=True)
    start = time.monotonic()
    directory.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="checks-", dir=directory))
    base = run_checks(task, images, attempt / "base", mode="base")
    positive = run_checks(task, images, attempt / "positive", mode="positive")
    rejected = [c for c in base["checks"] if not c["passed"]]
    ok = (
        base["status"] == "failed"
        and len(rejected) == 1
        and rejected[0]["name"] == "structure"
        and positive["status"] == "passed"
    )
    _json(
        record,
        {
            "signature": fingerprint,
            "checks_dir": attempt.name,
            "image_id": images["task"],
            "instance_id": task["instance_id"],
            "status": "calibrated" if ok else "invalid_control",
            "seconds": time.monotonic() - start,
            "base": base,
            "positive": positive,
        },
    )
    if not ok:
        raise ValueError(f"Calibration did not pass for {task['instance_id']}. Inspect {record}")
    return record
