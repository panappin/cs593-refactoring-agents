"""Published ProMax grading in a clean, isolated container."""

import re
from pathlib import Path

from agent_eval.contracts import CommandResult
from agent_eval.docker import DockerEnvironment


def grade_output(result: CommandResult) -> str:
    # These markers are part of the upstream ProMax grading scripts. A zero
    # docker exit code alone is insufficient: scripts may run cleanup last.
    if result.returncode in (124, 137):
        return "timeout"
    if "OMNIGRIL_TEST_PATCH_APPLY_FAILED=1" in result.output:
        return "test_patch_apply_failed"
    codes = re.findall(r"^OMNIGRIL_EXIT_CODE=(\d+)\s*$", result.output, re.MULTILINE)
    if result.returncode != 0 or any(int(code) != 0 for code in codes):
        return "failed"
    return "passed"


def grade_patch(task: dict, patch: str, script: str, directory: Path, *, timeout: int) -> dict:
    directory.mkdir()
    if not patch.strip():
        return {"status": "empty_patch", "returncode": None}
    patch_path = directory / "patch.diff"
    script_path = directory / "evaluate.sh"
    patch_path.write_text(patch, encoding="utf-8", newline="\n")
    script_path.write_text(script, encoding="utf-8", newline="\n")
    with DockerEnvironment(task["image_name"], task["working_dir"]) as env:
        env.prepare(task["base_commit"])
        env.copy_in(patch_path, "/tmp/agent-eval.patch")
        applied = env.execute(
            'cd "$(git rev-parse --show-toplevel)" && '
            "(git apply -v /tmp/agent-eval.patch || patch -p1 < /tmp/agent-eval.patch)"
        )
        (directory / "apply.log").write_text(applied.output, encoding="utf-8")
        if applied.returncode:
            return {"status": "apply_failed", "returncode": applied.returncode}
        env.copy_in(script_path, "/tmp/agent-evaluate.sh")
        result = env.execute("bash /tmp/agent-evaluate.sh", timeout=timeout)
        (directory / "test.log").write_text(result.output, encoding="utf-8")
        return {"status": grade_output(result), "returncode": result.returncode}
