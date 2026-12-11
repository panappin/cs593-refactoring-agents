"""Small local Bash regressions; no Docker, packages or model calls."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("bashlex")
pytest.importorskip("sweagent")
from agent_eval.agents.swe_shell import PersistentShellParser, isolate_exit


@pytest.mark.parametrize(
    "command",
    [
        "pwd",
        "cd /tmp; export TASK_VALUE=kept",
        "printf '%s' 'exit 1'",
        "rg 'exit' source.py",
        "python - <<'PY'\nprint('exit')\nPY",
    ],
)
def test_ordinary_commands_keep_persistent_shell_semantics(command):
    assert isolate_exit(command) == command


@pytest.mark.parametrize(
    "command",
    [
        "exit 0",
        "false; status=$?; printf 'result'; exit $status",
        "if true; then exit 7; fi",
        "builtin exit 2",
        "command -- exit 2",
        "f() { exit 3; }; f",
        "case x in x) exit 4 ;; esac",
        "python - <<'PY'\nprint('done')\nPY\nexit 2",
    ],
)
def test_explicit_exit_actions_are_isolated_without_rewriting_their_commands(command):
    assert isolate_exit(command) == f"(\n{command}\n)"


@pytest.fixture
def bash():
    if os.name == "nt":
        git = shutil.which("git")
        binary = Path(git).resolve().parents[1] / "bin/bash.exe" if git else None
        if binary and binary.is_file():
            return str(binary)
        pytest.skip("Local Git Bash unavailable; do not start WSL or Docker")
    binary = shutil.which("bash")
    if not binary:
        pytest.skip("Local Bash unavailable")
    return binary


@pytest.mark.parametrize("test_command, expected_status", [("true", 0), ("false", 1)])
def test_shell_survives_test_exit_and_preserves_output_status_and_file_edits(
    bash, tmp_path, test_command, expected_status
):
    command = (
        "printf 'changed' > artifact.txt; export TASK_VALUE=child; "
        f"{test_command}; status=$?; printf 'tests-finished\\n'; exit $status"
    )
    script = (
        "export TASK_VALUE=parent\n"
        + isolate_exit(command)
        + '\nstatus=$?\nprintf "PARENT:%s:%s\\n" "$status" "$TASK_VALUE"\n'
        + "test -f artifact.txt\n"
    )
    result = subprocess.run(
        [bash, "--noprofile", "--norc", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert "tests-finished" in result.stdout
    assert f"PARENT:{expected_status}:parent" in result.stdout
    assert (tmp_path / "artifact.txt").read_text() == "changed"


def test_ordinary_cd_and_exports_persist_between_commands(bash, tmp_path):
    (tmp_path / "child").mkdir()
    script = (
        isolate_exit("cd child; export TASK_VALUE=kept")
        + '\nprintf "%s:%s" "${PWD##*/}" "$TASK_VALUE"'
    )
    result = subprocess.run(
        [bash, "--noprofile", "--norc", "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout == "child:kept"


@pytest.mark.skipif(os.name == "nt", reason="SWE-ReX local PTY requires POSIX; Bash tested above")
def test_swerex_keeps_the_protected_action_as_one_subshell():
    local = pytest.importorskip("swerex.runtime.local")
    action = isolate_exit("false; status=$?; printf 'result'; exit $status")
    assert local._split_bash_command(action) == [action]


@pytest.mark.parametrize("graphify", [False, True])
def test_native_parser_and_config_copies_keep_exit_protection(graphify, monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from sweagent.exceptions import FunctionCallingFormatError
    from sweagent.tools.tools import ToolHandler

    from agent_eval.agents.swe_agent import _load_swe, _settings
    from agent_eval.contracts import AgentConfig

    settings = _settings(AgentConfig("openai/gpt-5.6-luna"), _load_swe(), graphify=graphify)
    copied = ToolHandler(settings.tools).config
    assert isinstance(copied.parse_function, PersistentShellParser)
    output = {
        "message": "",
        "tool_calls": [
            {
                "function": {
                    "name": "bash",
                    "arguments": json.dumps({"command": "false; status=$?; exit $status"}),
                }
            }
        ],
    }
    _, action = copied.parse_function(output, copied.commands)
    assert action == "(\nfalse; status=$?; exit $status\n)"
    output["tool_calls"][0]["function"]["arguments"] = '{"command":"pwd","timeout":2}'
    with pytest.raises(FunctionCallingFormatError, match="Unexpected argument"):
        copied.parse_function(output, copied.commands)
    output["tool_calls"][0]["function"] = {"name": "submit", "arguments": "{}"}
    assert copied.parse_function(output, copied.commands)[1] == "submit"
