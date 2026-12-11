import json
import shlex
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from agent_eval.agents import swe_workflow as workflow
from agent_eval.agents import workflow_tools
from agent_eval.agents.swe_observe import Accounting, Usage
from agent_eval.contracts import AgentConfig
from agent_eval.docker import DockerEnvironment


@pytest.fixture(scope="module")
def native_api():
    pytest.importorskip("sweagent")
    return workflow._load_swe()


def test_native_role_tools_and_planner_arguments_are_restricted(tmp_path, native_api):
    settings = {
        role: workflow.role_settings(
            AgentConfig("openai/gpt-5.6-luna"), native_api, role, tmp_path / role
        )
        for role in workflow.PHASES
    }
    names = {role: {t["function"]["name"] for t in s.tools.tools} for role, s in settings.items()}
    assert "bash" not in names["planner"]
    assert "str_replace_editor" not in names["planner"]
    assert "graph_lookup" in names["planner"]
    assert names["coder"] == {"bash", "str_replace_editor", "submit"}
    assert names["reviewer"] == {"bash", "submit"}
    for role_config in settings.values():
        for tool in role_config.tools.tools:
            if tool["function"]["name"] != "str_replace_editor":
                assert tool["function"]["strict"] is True
    from sweagent.exceptions import FunctionCallingFormatError

    planner = settings["planner"].tools

    def parse(name, values):
        call = {"function": {"name": name, "arguments": json.dumps(values)}}
        return planner.parse_function._parse_tool_call(call, planner.commands)

    with pytest.raises(FunctionCallingFormatError):
        parse("bash", {"command": "touch source.py"})
    with pytest.raises(FunctionCallingFormatError):
        parse("read_source", {"path": ".", "start": ["; touch source.py"], "end": "10"})
    dangerous = "$(touch /tmp/should-not-exist); ' ; echo bad"
    command = parse("write_plan", {"text": dangerous})
    assert shlex.split(command) == ["write_plan", dangerous]
    assert all(s.model.per_instance_cost_limit == 0 for s in settings.values())
    reviewer_script = (tmp_path / "reviewer/tools/bin/submit").read_text()
    assert 'tools.py review_submit "$@"' in reviewer_script


def test_read_tools_reject_outside_paths_and_never_change_source(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "source.py"
    source.write_text("first\nsecond\n", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("outside", encoding="utf-8")
    for path in ("../secret.txt", str(secret), ".git/config"):
        with pytest.raises(ValueError):
            workflow_tools.source_path(root, path)
    # Simulate a resolved symlink without requiring Windows symlink privileges.
    original = Path.resolve

    def resolve(path, *args, **kwargs):
        return secret if path.name == "link" else original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    with pytest.raises(ValueError):
        workflow_tools.source_path(root, "link")
    assert workflow_tools.read_source(root, "source.py", "1", "500") == "1: first\n2: second"
    remote = tmp_path / "artifacts"
    remote.mkdir()
    (remote / "context.json").write_text(json.dumps({"root": str(root), "role": "planner"}))
    monkeypatch.setattr(workflow_tools, "REMOTE", remote)
    workflow_tools.main(["write_plan", "Inspect source.py; preserve second line."])
    assert (remote / "plan.md").read_text().startswith("Inspect")
    assert source.read_text() == "first\nsecond\n"


def fake_model(cost=0.1, fail=False):
    stats = SimpleNamespace(instance_cost=0.0, api_calls=0)
    stats.model_dump = lambda: {"instance_cost": stats.instance_cost, "api_calls": stats.api_calls}

    def query():
        if fail:
            raise RuntimeError("provider timeout")
        stats.instance_cost += cost
        stats.api_calls += 1

    return SimpleNamespace(stats=stats, _single_query=query)


def test_one_budget_spans_roles_and_counts_failed_attempts(native_api):
    from sweagent.exceptions import CostLimitExceededError

    budget = workflow.Budget(3, 3)
    first, second, failed = fake_model(), fake_model(), fake_model(fail=True)
    for model in (first, second):
        with budget.track(model):
            model._single_query()
    with budget.track(failed), pytest.raises(RuntimeError, match="timeout"):
        failed._single_query()
    with budget.track(second), pytest.raises(CostLimitExceededError):
        second._single_query()
    assert budget.attempts == 3
    assert budget.cost == pytest.approx(0.2)
    assert second.stats.api_calls == 1
    cost_budget = workflow.Budget(0.15, 50)
    with cost_budget.track(first):
        first._single_query()
        first._single_query()  # cost is known only after a response
        with pytest.raises(CostLimitExceededError):
            first._single_query()
    assert cost_budget.cost == pytest.approx(0.2)


def test_accounting_uses_actual_role_not_plan_labels(tmp_path):
    model = fake_model()
    usage = Usage(tmp_path / "usage.jsonl")
    accounting = Accounting(model, usage, role="planner", iteration=2)
    accounting.begin_step()
    accounting.before_query([], "agent")
    assert usage.context["role"] == "planner"
    assert usage.context["phase"] == "planning"
    assert usage.context["iteration"] == 2


def test_feedback_loop_and_only_coder_patch_transfers(tmp_path, monkeypatch):
    env = Mock(spec=DockerEnvironment)
    env.checked.side_effect = ["/repo", "base", ""]
    api = SimpleNamespace(get_agent_commit_hash=lambda: "pinned")
    agent = workflow.Workflow(AgentConfig("test/model", max_steps=7), api)
    observed = []

    def stage(role, iteration, problem, env, directory, root, base, patch, plan, feedback):
        observed.append((role, iteration, patch, plan, list(feedback)))
        agent.budget.attempts += 1
        agent.budget.cost += 0.1
        if role == "planner":
            plan = f"plan {iteration}; notes: {feedback}"
        if role == "coder":
            patch = f"coder patch {iteration}"
        review = None
        if role == "reviewer":
            review = {
                "decision": "revise" if iteration == 1 else "ready",
                "feedback": "Exact failure output",
            }
        return {"patch": patch, "plan": plan, "review": review}

    monkeypatch.setattr(agent, "run_stage", stage)
    result = agent.run("original issue", env, tmp_path)
    assert [o[0] for o in observed] == ["planner", "coder", "reviewer"] * 2
    assert observed[3][2] == "coder patch 1"
    assert observed[3][4][0]["feedback"] == "Exact failure output"
    assert "Exact failure output" in observed[4][3]
    assert result.steps == 6
    assert result.cost == pytest.approx(0.6)
    assert result.exit_status == "submitted (review_ready)"
    patch = env.copy_in.call_args.args[0]
    assert patch.read_text() == "coder patch 2"
    assert len((tmp_path / "swe-agent/feedback.jsonl").read_text().splitlines()) == 2


def test_shared_limit_stops_before_launching_another_container(tmp_path, monkeypatch):
    env = Mock(spec=DockerEnvironment)
    env.checked.side_effect = ["/repo", "base", ""]
    agent = workflow.Workflow(
        AgentConfig("test/model", max_steps=2),
        SimpleNamespace(get_agent_commit_hash=lambda: "pinned"),
    )
    roles = []

    def stage(role, iteration, problem, env, directory, root, base, patch, plan, feedback):
        roles.append(role)
        agent.budget.attempts += 1
        return {"patch": "candidate" if role == "coder" else patch, "plan": plan, "review": None}

    monkeypatch.setattr(agent, "run_stage", stage)
    result = agent.run("issue", env, tmp_path)
    assert roles == ["planner", "coder"]
    assert result.exit_status == "submitted (shared_budget)"
    assert env.copy_in.call_args.args[0].read_text() == "candidate"


def test_role_containers_apply_candidate_and_discard_review_edits(
    tmp_path, monkeypatch, native_api
):
    containers = []
    model = fake_model()
    agent = SimpleNamespace(model=model)

    def run(**kwargs):
        model._single_query()
        remote = kwargs["env"].files
        role = json.loads(remote[f"{workflow.REMOTE}/context.json"])["role"]
        if role == "planner":
            remote[f"{workflow.REMOTE}/plan.md"] = "new plan"
        if role == "reviewer":
            remote[f"{workflow.REMOTE}/review.json"] = json.dumps(
                {"decision": "ready", "feedback": "tests passed"}
            )
        return SimpleNamespace(info={"exit_status": "submitted"}, trajectory=[])

    agent.run = run

    @contextmanager
    def observe(*args, **kwargs):
        yield SimpleNamespace(summary=lambda count: {})

    api = SimpleNamespace(**vars(native_api))
    api.DefaultAgent = SimpleNamespace(from_config=lambda settings: agent)
    api.observe = observe
    api.add_file_handler = lambda *a, **k: "log"
    api.remove_file_handler = lambda *a: None

    def create(*args):
        if containers:
            containers[-1].close.assert_called_once()
        env = Mock()
        env.files = {}
        env.write_file.side_effect = lambda path, text: env.files.update({path: text})
        env.read_file.side_effect = lambda path, **kwargs: env.files[path]
        env.deployment.collect_patch = AsyncMock(return_value="review mutation")
        containers.append(env)
        return env

    monkeypatch.setattr(workflow, "create_environment", create)
    prepare = Mock(return_value={})
    monkeypatch.setattr(workflow.graphify, "prepare", prepare)
    monkeypatch.setattr(workflow.graphify, "collect", lambda *a: {})
    runner = workflow.Workflow(AgentConfig("test/model"), api)
    for role in ("planner", "reviewer"):
        outcome = runner.run_stage(
            role, 1, "original", Mock(), tmp_path / role, "/repo", "base", "coder patch", "plan", []
        )
        assert outcome["patch"] == "coder patch"
        assert containers[-1].files[f"{workflow.REMOTE}/candidate.patch"] == "coder patch"
        assert any(
            "git apply --binary" in c.args[0] for c in containers[-1].execute_command.call_args_list
        )
        containers[-1].close.assert_called_once()
    prepare.assert_called_once()
    assert outcome["review"]["checkout_changed"] is True
    assert "Runner note" in outcome["review"]["feedback"]
    assert runner.budget.attempts == 2
