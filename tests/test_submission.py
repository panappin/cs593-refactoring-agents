import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_eval import cli, experiment, images
from agent_eval.contracts import AgentResult
from agent_eval.manifest import GRAPH, METHODS, ROOT, tasks, verify
from agent_eval.metrics import save


def test_reported_matrix():
    rows = verify()
    saved = json.loads((ROOT / "results/per-task.json").read_bytes())
    summary = json.loads((ROOT / "results/aggregate.json").read_bytes())
    assert summary["overall"] == {"graded": 80, "passed": 54}
    assert {m: sum(c["method"] == m and c["status"] == "passed" for c in saved)
            for m in METHODS} == {"mini": 8, "standard": 11, "graphify": 10,
                                   "graphify-plan": 14, "role-split": 11}
    assert {m: g["passed"] for m, g in summary["by_method"].items()} == {
        m: sum(c["method"] == m and c["status"] == "passed" for c in saved) for m in METHODS}
    assert cli.main(["list-tasks"]) == 0
    assert len(rows) == 16


def test_live_flag_and_key_precede_setup(monkeypatch):
    trap = Mock(side_effect=AssertionError("Started setup"))
    monkeypatch.setattr(images, "prepare", trap)
    cmd = ["run", "--task", next(iter(tasks())), "--method", "mini"]
    monkeypatch.setenv("OPENAI_API_KEY", "offline-fixture")
    with pytest.raises(SystemExit):
        cli.main(cmd)
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(SystemExit):
        cli.main([*cmd, "--live"])
    trap.assert_not_called()


def test_prepare_context_excludes_grading_assets(monkeypatch):
    rows = tasks()
    built = []
    monkeypatch.setattr(images, "ensure_image", lambda image: None)
    monkeypatch.setattr(images, "docker", lambda *a, **kw: SimpleNamespace(
        returncode=1 if kw.get("check") is False else 0, stdout="fake-id"))
    def build(command, **kwargs):
        files = {p.name for p in Path(command[-1]).iterdir()}
        expected = {"Dockerfile", "install_tools.py", "install_ripgrep.py",
                    "container-task.txt", "container-graph.txt"}
        private = "--build-arg" in command and "PROJECT_KIND=python" in command
        if private:
            expected.add("source.tar")
        assert files == expected
        built.append(command[command.index("--target") + 1])
    monkeypatch.setattr(images.subprocess, "run", build)
    for task in [next(iter(rows.values())), next(t for t in rows.values()
                 if t["instance_id"].endswith("-task2"))]:
        prepared = images.prepare(task, "role-split")
        assert set(prepared) == {"task", "grader", "graph"}
    assert built == ["runtime", "graph", "task", "graph"]


@pytest.mark.parametrize("task", tasks().values(), ids=lambda t: t["instance_id"])
def test_all_methods_solve_then_grade_and_regrade_offline(task, tmp_path, monkeypatch):
    # The only fake boundaries are model work, Docker, and execution of grading scripts.
    model_calls = []
    checked = []
    candidate = "diff --git a/code b/code\n@@ -1 +1 @@\n-old\r\n+new\r\n"
    def prepare(t, method=None):
        assert t["instance_id"] == task["instance_id"]
        d = {"task": "checkout", "grader": "grade"}
        if method in GRAPH:
            d["graph"] = "graph-tools"
        return d
    def factory(method, config):
        assert (config.model, config.reasoning_effort, config.max_cost, config.max_steps) == (
            "openai/gpt-5.6-luna", "medium", 3.0, 50)
        assert config.planning == (method == "graphify-plan")
        def solve(issue, env, output):
            assert issue == task["problem_statement"]
            assert env.graph_image == ("graph-tools" if method in GRAPH else None)
            assert not (output / "grading").exists()
            assert not hasattr(env, "grading")
            model_calls.append(method)
            save(output / "agent_metrics.json", {"api_calls": 1, "step_count": 1, "cost_usd": 0.001,
                 "usage": {"input_tokens": 11, "output_tokens": 2}})
            return AgentResult("submitted", 1, 0.001)
        return SimpleNamespace(run=solve)
    class Shell:
        def __init__(self, image, cwd, *, offline_solver, graph_image):
            assert (image, cwd, offline_solver) == ("checkout", "/testbed", True)
            self.graph_image = graph_image
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def checked(self, command):
            assert command == "git rev-parse HEAD"
            return task["base_commit"]
        def patch(self, base):
            return candidate
    def public_grade(t, patch, script, directory, timeout):
        assert t["image_name"] == "grade" and script.strip()
        directory.mkdir()
        is_candidate = directory.name == "candidate"
        assert (patch == candidate) == is_candidate
        if is_candidate:
            checked.append("candidate")
        return {"status": "passed"}
    def private_grade(t, prepared, directory, *, mode, patch, timeout):
        assert mode == "candidate" and prepared == {"task": "grade"}
        assert patch.read_bytes() == candidate.encode()
        checked.append("candidate")
        return {"status": "passed", "checks": []}
    monkeypatch.setenv("OPENAI_API_KEY", "offline-fixture")
    monkeypatch.setattr(images, "prepare", prepare)
    monkeypatch.setattr(experiment, "DockerEnvironment", Shell)
    monkeypatch.setattr(experiment, "load_agent", factory)
    monkeypatch.setattr(experiment.promax, "grade_patch", public_grade)
    monkeypatch.setattr(experiment.refactor, "run_checks", private_grade)
    monkeypatch.setattr(experiment.refactor, "calibrate", lambda *args: None)
    out = tmp_path / "comparison"
    assert cli.main(["run", "--task", task["instance_id"], "--methods", "all", "--live",
                     "--output", str(out)]) == 0
    assert model_calls == list(METHODS) and len(checked) == 5
    monkeypatch.delenv("OPENAI_API_KEY")
    assert cli.main(["evaluate", "--run", str(out)]) == 0
    assert model_calls == list(METHODS) and len(checked) == 10
    assert cli.main(["report", str(out)]) == 0
    records = cli.summarize(cli.run_dirs(out))["runs"]
    assert all((r["input_tokens"], r["output_tokens"], r["api_calls"], r["cost_usd"])
               == (11, 2, 1, 0.001) for r in records)
    assert all(r["status"] == "passed" and r["total_seconds"] >= 0 for r in records)


def test_invalid_reference_skips_candidate(tmp_path, monkeypatch):
    t = next(t for t in tasks().values() if t["suite"] == "promax")
    grade = Mock(return_value={"status": "failed"})
    monkeypatch.setattr(experiment.promax, "grade_patch", grade)
    result = experiment.grade(t, tmp_path, {"grader": "grade"}, {}, tmp_path)
    assert result["status"] == "invalid_reference" and result["candidate"] is None
    assert grade.call_count == 1


def test_batch_finishes_other_methods_after_runtime_failure(tmp_path, monkeypatch):
    seen = []
    def simulate(task, method, config, path):
        seen.append(method)
        if method == "standard":
            raise ArithmeticError("simulated framework failure")
        return {"status": "passed"}
    monkeypatch.setenv("OPENAI_API_KEY", "offline-fixture")
    monkeypatch.setattr(experiment, "run", simulate)
    assert cli.main(["run", "--task", next(iter(tasks())), "--methods", "all", "--live",
                     "--output", str(tmp_path / "all")]) == 1
    assert seen == list(METHODS)
