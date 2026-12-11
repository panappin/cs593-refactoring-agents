import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

from agent_eval.agents import swe_agent
from agent_eval.experiment import load_agent
from agent_eval.contracts import AgentConfig, AgentResult
from agent_eval.docker import DockerEnvironment


@pytest.fixture
def api(tmp_path):
    # Optional SWE-agent is deliberately not imported/installed by these tests.
    settings = Mock()
    settings.model_dump.return_value = {"tools": {"bundles": []}}
    settings.tools.use_function_calling = True
    settings.tools.tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    ]
    original = {
        "agent": {
            "templates": {"system_template": "Original prompt"},
            "tools": {"bundles": [{"path": "tools/edit_anthropic"}]},
            "history_processors": [{"type": "cache_control", "last_n_messages": 2}],
        },
    }
    (tmp_path / "default.yaml").write_text(yaml.safe_dump(original), encoding="utf-8")
    swe_env = Mock()
    swe_env.read_file.return_value = "diff --git a/source.py b/source.py\n"
    agent = Mock()
    agent.model.stats.model_dump.return_value = {
        "api_calls": 7,
        "instance_cost": 0.04,
    }

    @contextmanager
    def observe(agent, path, metrics, *, plan=None):
        metrics["coding_seconds"] = 1.25
        usage = Mock()
        usage.summary.return_value = {
            "source": "provider",
            "complete": True,
            "input_tokens": 123,
            "output_tokens": 45,
        }
        yield usage

    def run(**kwargs):
        (kwargs["output_dir"] / "agent.traj").write_text(
            json.dumps({"history": [{"content": "visible output"}]}),
            encoding="utf-8",
        )
        return SimpleNamespace(
            info={
                "exit_status": "submitted",
                "model_stats": {"api_calls": 7, "instance_cost": 0.04},
            },
            trajectory=[{}] * 6,
        )

    agent.run.side_effect = run
    return SimpleNamespace(
        CONFIG_DIR=tmp_path,
        safe_load=yaml.safe_load,
        DefaultAgentConfig=SimpleNamespace(model_validate=Mock(return_value=settings)),
        DefaultAgent=SimpleNamespace(from_config=Mock(return_value=agent)),
        SWEEnv=Mock(return_value=swe_env),
        DockerDeployment=Mock(
            return_value=SimpleNamespace(
                collect_patch=AsyncMock(return_value="diff --git a/source.py b/source.py\n")
            )
        ),
        PreExistingRepoConfig=Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs)),
        TextProblemStatement=Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs)),
        get_agent_commit_hash=Mock(return_value="source-commit"),
        add_file_handler=Mock(return_value="log-handler"),
        remove_file_handler=Mock(),
        observe=observe,
        protect_shell=Mock(),
    )


@pytest.fixture
def agent(api, monkeypatch):
    monkeypatch.setattr(swe_agent, "_load_swe", lambda: api)
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    return load_agent("standard", AgentConfig("openai/gpt-5-mini", max_steps=12, max_cost=0.5))


def test_alias_keeps_upstream_tools_and_history_and_applies_cli_limits(agent, api):
    settings = api.DefaultAgentConfig.model_validate.call_args.args[0]
    assert settings["tools"]["bundles"] == [{"path": "tools/edit_anthropic"}]
    assert settings["history_processors"] == [{"type": "cache_control", "last_n_messages": 2}]
    assert settings["model"]["name"] == "openai/gpt-5-mini"
    assert settings["model"]["per_instance_call_limit"] == 12
    assert settings["model"]["per_instance_cost_limit"] == 0.5
    assert settings["model"]["completion_kwargs"]["drop_params"] is True
    assert settings["model"]["completion_kwargs"]["reasoning_effort"] == "medium"
    assert settings["model"]["completion_kwargs"]["parallel_tool_calls"] is False
    assert "Do not create generated tests" in settings["templates"]["instance_template"]
    assert settings["tools"]["propagate_env_variables"] == []
    assert "test-placeholder" not in json.dumps(settings)


def test_custom_yaml_and_cli_model_override(api, tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "tools": {"bundles": [{"path": "tools/windowed"}]},
                    "history_processors": [],
                    "model": {"name": "old-model", "per_instance_cost_limit": 100},
                }
            }
        ),
        encoding="utf-8",
    )
    swe_agent._settings(AgentConfig("new-model", max_cost=0.25, config_file=str(path)), api)
    settings = api.DefaultAgentConfig.model_validate.call_args.args[0]
    assert settings["tools"]["bundles"] == [{"path": "tools/windowed"}]
    assert settings["history_processors"] == []
    assert settings["model"]["name"] == "new-model"
    assert settings["model"]["per_instance_cost_limit"] == 0.25


def docker_env():
    env = Mock(spec=DockerEnvironment)
    env.image = "task:image"
    env.cwd = "/testbed/subdir"
    env.checked.side_effect = ["/testbed\n", "base-commit\n", ""]
    return env


def test_full_agent_transfers_patch_without_gold_and_preserves_logs(agent, api, tmp_path):
    env = docker_env()
    result = agent.run("Fix the reported issue", env, tmp_path)
    assert result == AgentResult("submitted", 7, 0.04)
    deployment = api.DockerDeployment.call_args.kwargs
    assert deployment["image"] == "task:image"
    assert deployment["python_standalone_dir"] is None  # no compiling a new Python image
    assert deployment["log_path"] == tmp_path / "swe-agent" / "runtime.log"
    assert "test-placeholder" not in str(deployment)
    repo = api.PreExistingRepoConfig.call_args.kwargs
    assert repo == {"repo_name": "testbed", "base_commit": "base-commit", "reset": False}
    assert api.TextProblemStatement.call_args.kwargs == {
        "text": "Fix the reported issue",
        "id": "agent",
    }
    swe_env = api.SWEEnv.return_value
    api.DockerDeployment.return_value.collect_patch.assert_awaited_once_with(
        "/testbed", "base-commit"
    )
    assert env.copy_in.call_args.args[1] == "/tmp/swe-agent.patch"
    assert "git apply --binary" in env.checked.call_args.args[0]
    assert (tmp_path / "trajectory.json").is_file()
    schemas = json.loads((tmp_path / "swe-agent" / "tool_schemas.json").read_text())
    assert schemas[0]["function"]["strict"] is True
    swe_env.close.assert_called_once()
    api.remove_file_handler.assert_called_once_with("log-handler")
    metrics = json.loads((tmp_path / "agent_metrics.json").read_text())
    assert metrics["usage"]["output_tokens"] == 45
    assert metrics["planning_seconds"] == 0
    assert metrics["budget_overshoot_usd"] == 0


def test_empty_solution_is_left_for_existing_grader(agent, api, tmp_path):
    env = docker_env()
    api.DockerDeployment.return_value.collect_patch.return_value = ""
    agent.run("Fix it", env, tmp_path)
    env.copy_in.assert_not_called()
    assert (tmp_path / "swe-agent" / "model.patch").read_text() == ""


def test_dead_runtime_preserves_trajectory_and_usage_without_extra_shell_requests(
    agent, api, tmp_path
):
    api.DockerDeployment.return_value.collect_patch.side_effect = RuntimeError(
        "runtime unavailable"
    )
    env = docker_env()
    with pytest.raises(RuntimeError, match="runtime unavailable"):
        agent.run("Fix it", env, tmp_path)
    api.SWEEnv.return_value.execute_command.assert_not_called()
    api.SWEEnv.return_value.read_file.assert_not_called()
    api.SWEEnv.return_value.close.assert_called_once()
    env.copy_in.assert_not_called()
    assert (tmp_path / "trajectory.json").exists()
    metrics = json.loads((tmp_path / "agent_metrics.json").read_text())
    assert metrics["stage"] == "patch_transfer"
    assert metrics["api_calls"] == 7 and metrics["cost_usd"] == 0.04


@pytest.mark.parametrize("failure", ["startup", "agent", "transfer"])
def test_failures_close_swe_runtime_and_remove_log_handler(agent, api, tmp_path, failure):
    env = docker_env()
    swe_env = api.SWEEnv.return_value
    if failure == "startup":
        swe_env.start.side_effect = RuntimeError("startup failed")
    elif failure == "agent":
        api.DefaultAgent.from_config.return_value.run.side_effect = RuntimeError("agent failed")
    else:
        env.copy_in.side_effect = RuntimeError("transfer failed")
    with pytest.raises(RuntimeError, match="failed"):
        agent.run("Fix it", env, tmp_path)
    swe_env.close.assert_called_once()
    api.remove_file_handler.assert_called_once()


def test_cleanup_error_cannot_hide_original_startup_error(agent, api, tmp_path, capsys):
    swe_env = api.SWEEnv.return_value
    swe_env.start.side_effect = RuntimeError("original bootstrap failure")
    swe_env.close.side_effect = ConnectionRefusedError("server was never listening")
    with pytest.raises(RuntimeError, match="original bootstrap failure"):
        agent.run("Fix it", docker_env(), tmp_path)
    api.DefaultAgent.from_config.assert_not_called()
    api.remove_file_handler.assert_called_once()
    assert "cleanup also failed" in capsys.readouterr().out


def test_cleanup_error_after_success_is_still_reported(agent, api, tmp_path):
    api.SWEEnv.return_value.close.side_effect = OSError("container cleanup failed")
    with pytest.raises(OSError, match="container cleanup failed"):
        agent.run("Fix it", docker_env(), tmp_path)
    api.remove_file_handler.assert_called_once()
    assert (tmp_path / "trajectory.json").is_file()


def test_missing_credentials_fail_before_runtime_start(api, monkeypatch):
    monkeypatch.setattr(swe_agent, "_load_swe", lambda: api)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        swe_agent.create_agent(AgentConfig("openai/gpt-5-mini"))
    api.SWEEnv.assert_not_called()


def test_non_docker_environment_is_rejected(agent, tmp_path):
    with pytest.raises(TypeError, match="DockerEnvironment"):
        agent.run("Fix it", SimpleNamespace(cwd="/testbed"), tmp_path)


@pytest.mark.parametrize("contents", ["", "agent: null", "agent: []"])
def test_invalid_yaml_fails_before_runtime_start(api, tmp_path, contents):
    path = tmp_path / "invalid.yaml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(TypeError, match="configuration mapping"):
        swe_agent._settings(AgentConfig("test", config_file=str(path)), api)
    api.SWEEnv.assert_not_called()


def test_mini_does_not_silently_ignore_full_agent_config():
    from agent_eval.agents.mini import create_agent

    with pytest.raises(ValueError, match="--agent swe-agent"):
        create_agent(AgentConfig("test", config_file="custom.yaml"))


@pytest.mark.parametrize("graphify", [False, True])
def test_provider_schema_rejects_unsupported_bash_arguments(graphify, monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    pytest.importorskip("sweagent")
    jsonschema = pytest.importorskip("jsonschema")
    from sweagent.tools.tools import ToolHandler

    settings = swe_agent._settings(
        AgentConfig("openai/gpt-5.6-luna"), swe_agent._load_swe(), graphify=graphify
    )
    # Both the model and tool handler receive copies of this configuration.
    copied = ToolHandler(settings.tools).config
    assert copied.tools == settings.tools.tools
    functions = {tool["function"]["name"]: tool["function"] for tool in copied.tools}
    function = functions["bash"]
    assert function["strict"] is True
    jsonschema.validate({"command": "pwd"}, function["parameters"])
    for extra in ("yield_time_ms", "timeout"):
        with pytest.raises(jsonschema.ValidationError, match="Additional properties"):
            jsonschema.validate({"command": "pwd", extra: 1000}, function["parameters"])
    _, action = copied.parse_function(
        {
            "message": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "bash",
                        "arguments": '{"command":"pwd"}',
                    }
                }
            ],
        },
        copied.commands,
    )
    assert action == "pwd"
    # Do not turn the native editor's omitted optional arguments into nulls.
    assert "strict" not in functions["str_replace_editor"]
    assert "file_text" not in functions["str_replace_editor"]["parameters"]["required"]
    if graphify:
        for name in ("graph_lookup", "graph_query", "graph_path", "graph_refresh"):
            graph_function = functions[name]
            assert graph_function["strict"] is True
            schema = graph_function["parameters"]
            jsonschema.Draft202012Validator.check_schema(schema)
            assert set(schema["required"]) == set(schema["properties"])
            assert schema["additionalProperties"] is False
        jsonschema.validate({}, functions["graph_refresh"]["parameters"])
    jsonschema.validate({}, functions["submit"]["parameters"])


def test_graph_arm_only_adds_skill_and_tools_to_shared_config(api):
    from copy import deepcopy

    config = AgentConfig("openai/gpt-5.6-luna", reasoning_effort="high")
    swe_agent._settings(config, api)
    baseline = deepcopy(api.DefaultAgentConfig.model_validate.call_args.args[0])
    swe_agent._settings(config, api, graphify=True)
    enhanced = api.DefaultAgentConfig.model_validate.call_args.args[0]
    assert enhanced["model"] == baseline["model"]
    assert enhanced["model"]["per_instance_cost_limit"] == 3.0
    assert enhanced["templates"]["instance_template"] == baseline["templates"]["instance_template"]
    assert enhanced["history_processors"] == baseline["history_processors"]
    assert enhanced["tools"]["bundles"][:-1] == baseline["tools"]["bundles"]
    assert enhanced["tools"]["bundles"][-1]["path"].endswith("graphify_tools")
    assert "No memory" not in baseline["templates"]["system_template"]
    assert "no memory across runs" in enhanced["templates"]["system_template"]


def test_graph_setup_precedes_agent_and_artifacts_are_collected(agent, api, tmp_path, monkeypatch):
    from agent_eval.agents import graphify

    events = []
    agent.graphify = True
    monkeypatch.setattr(graphify, "prepare", lambda *args: events.append("graph") or {"nodes": 2})
    monkeypatch.setattr(
        graphify, "collect", lambda *args: events.append("collect") or {"used": True}
    )
    run = api.DefaultAgent.from_config.return_value.run.side_effect

    def tracked_run(**kwargs):
        events.append("agent")
        return run(**kwargs)

    api.DefaultAgent.from_config.return_value.run.side_effect = tracked_run
    agent.run("Issue only", docker_env(), tmp_path)
    assert events == ["graph", "agent", "collect"]
    assert api.TextProblemStatement.call_args.kwargs["text"] == "Issue only"
    metrics = json.loads((tmp_path / "agent_metrics.json").read_text())
    assert metrics["graph"]["nodes"] == 2
    assert metrics["graph_activity"]["used"] is True


def test_graph_failure_stops_before_model_and_preserves_diagnostics(
    agent, api, tmp_path, monkeypatch
):
    from agent_eval.agents import graphify

    agent.graphify = True
    env = api.SWEEnv.return_value
    files = {
        f"{graphify.REMOTE}/state/install.exit_code": "1",
        f"{graphify.REMOTE}/state/install.log": "installer failed with a useful diagnostic",
    }
    env.read_file.side_effect = lambda path, **kwargs: files[path]

    def collect_before_close(*args):
        env.close.assert_not_called()
        (tmp_path / "saved-install.log").write_text(files[f"{graphify.REMOTE}/state/install.log"])
        return {"used": False}

    collect = Mock(side_effect=collect_before_close)
    monkeypatch.setattr(graphify, "collect", collect)
    with pytest.raises(RuntimeError, match="useful diagnostic"):
        agent.run("Issue", docker_env(), tmp_path)
    api.DefaultAgent.from_config.assert_not_called()
    collect.assert_called_once()
    api.SWEEnv.return_value.close.assert_called_once()
    assert "useful diagnostic" in (tmp_path / "saved-install.log").read_text()
    metrics = json.loads((tmp_path / "agent_metrics.json").read_text())
    assert metrics["stage"] == "graph_setup"
    assert metrics["coding_seconds"] == 0


def test_planning_keeps_model_budget_and_tools_and_uses_external_artifact(agent, api, tmp_path):
    from copy import deepcopy
    from dataclasses import replace

    from agent_eval.agents.swe_plan import INITIAL_PLAN, PLAN_PATH

    config = replace(agent.config, planning=True)
    swe_agent._settings(agent.config, api)
    plain = deepcopy(api.DefaultAgentConfig.model_validate.call_args.args[0])
    swe_agent._settings(config, api)
    planned = api.DefaultAgentConfig.model_validate.call_args.args[0]
    assert planned["model"] == plain["model"]
    assert planned["tools"] == plain["tools"]
    assert planned["templates"]["system_template"].startswith(plain["templates"]["system_template"])
    agent.config = config
    agent.run("Original issue", docker_env(), tmp_path)
    api.SWEEnv.return_value.write_file.assert_any_call(PLAN_PATH, INITIAL_PLAN)
    assert (tmp_path / "swe-agent" / "plan" / "issue.txt").read_text() == "Original issue"
    assert (tmp_path / "swe-agent" / "plan" / "plan.md").read_text() == INITIAL_PLAN
    assert "plan.md" not in (tmp_path / "swe-agent" / "model.patch").read_text()
    assert json.loads((tmp_path / "agent_metrics.json").read_text())["planning_enabled"] is True
