import json
from unittest.mock import patch

import pytest

from agent_eval.agents.mini import MiniAgent, MiniEnvironment, create_agent
from agent_eval.contracts import AgentConfig, CommandResult


class Shell:
    cwd = "/testbed"

    def __init__(self, result):
        self.result = result

    def execute(self, command):
        self.command = command
        return self.result


def test_mini_completion_marker_and_failed_commands():
    from minisweagent.exceptions import Submitted

    shell = Shell(CommandResult("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\ndone", 0))
    with pytest.raises(Submitted):
        MiniEnvironment(shell).execute({"command": "echo finish"})
    assert shell.command == "echo finish"
    shell.result = CommandResult("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", 1)
    assert MiniEnvironment(shell).execute({"command": "bad"})["returncode"] == 1


def test_mini_agent_runs_with_real_mini_control_loop_and_mocked_model(tmp_path):
    # Exercise the installed mini-SWE-agent API without credentials or a paid request.
    from minisweagent.models.litellm_model import LitellmModel

    message = {
        "role": "assistant",
        "content": "Done.",
        "extra": {
            "actions": [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}],
            "cost": 0.01,
        },
    }
    shell = Shell(CommandResult("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", 0))
    with patch.object(LitellmModel, "query", return_value=message):
        result = MiniAgent(AgentConfig("openai/gpt-5-mini")).run("Fix it", shell, tmp_path)
    assert result.exit_status == "Submitted"
    assert result.steps == 1
    assert result.cost == 0.01
    assert (tmp_path / "trajectory.json").exists()


def test_missing_key_fails_before_docker_or_api_calls(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="terminal"):
        create_agent(AgentConfig("openai/gpt-5-mini"))


def test_native_mini_call_records_step_and_cost(tmp_path, monkeypatch):
    from litellm import ModelResponse
    from minisweagent.models.litellm_model import LitellmModel

    response = ModelResponse(
        id="local-fixture",
        model="mock",
        choices=[
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "a",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps(
                                    {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}
                                ),
                            },
                        }
                    ],
                }
            }
        ],
        usage={
            "prompt_tokens": 17,
            "completion_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 3},
        },
    )
    monkeypatch.setattr(LitellmModel, "_query", lambda *args, **kwargs: response)
    monkeypatch.setattr(LitellmModel, "_calculate_cost", lambda *args: {"cost": 0.01})
    result = MiniAgent(AgentConfig("mock", max_steps=1)).run(
        "Use the shell",
        Shell(CommandResult("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", 0)),
        tmp_path,
    )
    metrics = json.loads((tmp_path / "agent_metrics.json").read_text())
    assert result.exit_status == "Submitted" and metrics["accounting_complete"]
    assert metrics["usage"]["input_tokens"] == 17 and metrics["model_attempts"] == 1
    for file in ("steps.jsonl", "model_calls.jsonl"):
        data = json.loads((tmp_path / "mini" / file).read_text())
        assert (
            data["step"],
            data["output_tokens"],
            data["cached_input_tokens"],
            data["cost_usd"],
        ) == (1, 4, 3, 0.01)
