import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_eval.agents import graphify
from agent_eval.agents.graphify_tools import graph_tools


@pytest.fixture
def graph(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "source.py").write_text("def helper(): return 1\n")
    state = tmp_path / "artifacts"
    state.mkdir()
    monkeypatch.setattr(graph_tools, "STATE", state)
    monkeypatch.setattr(graph_tools, "snapshot", lambda root: "clean")
    monkeypatch.setattr("importlib.metadata.version", lambda name: graph_tools.VERSION)
    monkeypatch.setattr(graph_tools, "ripgrep_version", lambda: "ripgrep 15.1.0")

    def fake_build(command, **kwargs):
        assert command[1:4] == ["-m", "graphify", "extract"]
        assert "--code-only" in command
        assert "--dedup-llm" not in command
        assert kwargs["env"]["GRAPHIFY_BACKEND"] == "none"
        assert Path(kwargs["cwd"]) == state
        build_dir = Path(command[command.index("--out") + 1])
        assert not build_dir.is_relative_to(root)
        graph_dir = build_dir / "graphify-out"
        graph_dir.mkdir()
        graph_tools.write_json(
            graph_dir / "graph.json",
            {
                "nodes": [{"id": "a", "label": "HistorySerializer", "source_file": "source.py"}],
                "links": [],
                "graph": {"schema_version": 1},
            },
        )
        return SimpleNamespace(returncode=0)

    runner = Mock(side_effect=fake_build)
    monkeypatch.setattr(graph_tools.subprocess, "run", runner)
    return SimpleNamespace(root=root, state=state, runner=runner)


def test_build_has_no_model_backend_and_keeps_artifacts_outside_checkout(graph, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-forward")
    monkeypatch.setenv("GRAPHIFY_BACKEND", "openai")
    monkeypatch.setenv("GRAPHIFY_GLOBAL", "old-state")
    before = (graph.root / "source.py").read_bytes()
    manifest = graph_tools.build(graph.root, timeout=600)
    assert manifest["nodes"] == 1
    assert manifest["model_cost_usd"] == 0
    assert manifest["graphify_revision"] == graphify.REVISION
    assert manifest["ripgrep_version"] == "ripgrep 15.1.0"
    assert (graph.root / "source.py").read_bytes() == before
    assert list(graph.root.iterdir()) == [graph.root / "source.py"]
    env = graph.runner.call_args.kwargs["env"]
    assert "OPENAI_API_KEY" not in env
    assert "GRAPHIFY_GLOBAL" not in env
    assert Path(env["HOME"]).is_relative_to(graph.state)


def test_queries_pin_graph_and_report_staleness_after_edits(graph, monkeypatch):
    manifest = graph_tools.build(graph.root, timeout=600)
    graph.runner.side_effect = None
    graph.runner.return_value = SimpleNamespace(
        returncode=0, stdout="source.py:1 helper", stderr=""
    )
    code, output, context = graph_tools.query("graph_lookup", ["callers", "helper"])
    assert code == 0 and "source.py:1" in output
    assert context["stale"] is False
    args = graph.runner.call_args.args[0]
    assert args[-2:] == ["--graph", manifest["graph_path"]]
    monkeypatch.setattr(graph_tools, "snapshot", lambda root: "edited")
    assert graph_tools.query("graph_lookup", ["callers", "helper"])[2]["stale"] is True


def test_broad_queries_require_graph_vocabulary(graph):
    graph_tools.build(graph.root, timeout=600)
    count = graph.runner.call_count
    code, output, _ = graph_tools.query("graph_lookup", ["vocabulary", "history"])
    assert code == 0 and json.loads(output) == ["history"]
    with pytest.raises(ValueError, match="exact tokens"):
        graph_tools.query("graph_query", ["inventedword"])
    assert graph.runner.call_count == count


def test_build_stops_if_caller_cross_check_dependency_fails(graph, monkeypatch):
    monkeypatch.setattr(
        graph_tools, "ripgrep_version", Mock(side_effect=RuntimeError("Ripgrep unavailable"))
    )
    with pytest.raises(RuntimeError, match="Ripgrep"):
        graph_tools.build(graph.root, timeout=600)
    graph.runner.assert_not_called()
    assert not (graph.state / "manifest.json").exists()


def test_missing_ripgrep_fails_preflight(monkeypatch):
    monkeypatch.setattr(graph_tools.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="required"):
        graph_tools.ripgrep_version()


def test_ripgrep_preflight_runs_binary(monkeypatch):
    monkeypatch.setattr(graph_tools.shutil, "which", lambda name: "/usr/local/bin/rg")
    runner = Mock(return_value=SimpleNamespace(stdout="ripgrep 15.1.0\nfeatures\n"))
    monkeypatch.setattr(graph_tools.subprocess, "run", runner)
    assert graph_tools.ripgrep_version() == "ripgrep 15.1.0"
    assert runner.call_args.args[0] == ["/usr/local/bin/rg", "--version"]
    assert runner.call_args.kwargs["check"] is True


def test_skipped_caller_cross_check_is_logged_as_failure(graph):
    graph_tools.build(graph.root, timeout=600)
    graph.runner.side_effect = None
    graph.runner.return_value = SimpleNamespace(
        returncode=0, stdout="note: rg cross-check skipped (ripgrep not installed)", stderr=""
    )
    assert graph_tools.main(["graph_lookup", "callers", "helper"]) == 1
    row = json.loads((graph.state / "queries.jsonl").read_text())
    assert row["returncode"] == 1
    assert "inspect source directly" in row["output"]


def test_failed_refresh_preserves_previous_graph_and_records_failure(graph):
    original = graph_tools.build(graph.root, timeout=600)
    graph.runner.side_effect = subprocess.TimeoutExpired(["graphify"], 100)
    assert graph_tools.main(["graph_refresh"]) == 1
    assert json.loads((graph.state / "manifest.json").read_text()) == original
    row = json.loads((graph.state / "queries.jsonl").read_text())
    assert row["returncode"] == 1
    assert row["command"] == "graph_refresh"


def test_tool_output_is_bounded_and_logged(graph, capsys):
    graph_tools.build(graph.root, timeout=600)
    graph.runner.side_effect = None
    graph.runner.return_value = SimpleNamespace(returncode=0, stdout="x" * 20000, stderr="")
    assert graph_tools.main(["graph_path", "History", "Serializer"]) == 0
    assert "Truncated" in capsys.readouterr().out
    row = json.loads((graph.state / "queries.jsonl").read_text())
    assert row["truncated"] is True
    assert len(row["output"]) < 10100
    assert row["graph_revision"]
    assert graph.runner.call_args.args[0][3] == "chain"


def test_checkout_change_during_build_is_not_accepted(graph, monkeypatch):
    monkeypatch.setattr(graph_tools, "snapshot", Mock(side_effect=["before", "after"]))
    with pytest.raises(RuntimeError, match="Checkout changed"):
        graph_tools.build(graph.root, timeout=600)
    assert not (graph.state / "manifest.json").exists()


def test_graph_artifacts_cannot_be_written_inside_checkout(graph, monkeypatch):
    monkeypatch.setattr(graph_tools, "STATE", graph.root / "graphify-out")
    with pytest.raises(ValueError, match="outside"):
        graph_tools.build(graph.root, timeout=600)
    graph.runner.assert_not_called()


def test_snapshot_tracks_modified_added_deleted_and_ignored_files(tmp_path, monkeypatch):
    (tmp_path / "source.py").write_text("old")
    monkeypatch.setattr(
        graph_tools.subprocess, "run", Mock(return_value=SimpleNamespace(stdout=b"source.py\0"))
    )
    before = graph_tools.snapshot(tmp_path)
    (tmp_path / "source.py").write_text("new")
    after = graph_tools.snapshot(tmp_path)
    assert before != after
    (tmp_path / "ignored.cache").write_text("not indexed")
    assert graph_tools.snapshot(tmp_path) == after
    (tmp_path / "source.py").unlink()
    assert graph_tools.snapshot(tmp_path) not in (before, after)


def test_runtime_setup_uses_isolated_pinned_install_and_no_task_metadata():
    env = Mock()
    bootstrap = {"bootstrap_revision": 3, "python_version": "3.12.12"}
    files = {
        f"{graphify.REMOTE}/state/install.exit_code": "0",
        f"{graphify.REMOTE}/state/build.exit_code": "0",
        f"{graphify.REMOTE}/state/bootstrap.json": json.dumps(bootstrap),
        f"{graphify.REMOTE}/state/manifest.json": json.dumps({"nodes": 2}),
    }
    env.read_file.side_effect = lambda path, **kwargs: files[path]
    metrics = graphify.prepare(env, "/testbed")
    commands = [call.args[0] for call in env.communicate.call_args_list]
    assert graphify.REVISION in commands[0]
    assert "python3 -I /opt/agent-eval-graphify/install_tools.py graphify" in commands[0]
    assert "build /testbed" in commands[1]
    assert metrics["nodes"] == 2
    assert metrics["bootstrap"] == bootstrap
    assert all(call.kwargs["check"] == "ignore" for call in env.communicate.call_args_list)
    env.close.assert_not_called()
    assert "patch" not in " ".join(commands)


@pytest.mark.parametrize("stage", ["install", "build"])
def test_setup_error_keeps_container_alive_and_surfaces_log(stage):
    env = Mock()
    files = {
        f"{graphify.REMOTE}/state/install.exit_code": "1" if stage == "install" else "0",
        f"{graphify.REMOTE}/state/build.exit_code": "1",
        f"{graphify.REMOTE}/state/bootstrap.json": "{}",
        f"{graphify.REMOTE}/state/{stage}.log": "real setup diagnostic",
    }
    env.read_file.side_effect = lambda path, **kwargs: files[path]

    def communicate(command, *, check, timeout):
        if check == "raise":  # emulate upstream's destructive failure handling
            env.close()
            raise RuntimeError("container removed before logs were collected")
        return ""

    env.communicate.side_effect = communicate
    with pytest.raises(RuntimeError, match="real setup diagnostic"):
        graphify.prepare(env, "/testbed")
    env.close.assert_not_called()
    assert env.communicate.call_count == (1 if stage == "install" else 2)


@pytest.mark.parametrize("exit_code", [0, 7])
def test_setup_wrapper_records_real_exit_code_without_terminating_shell(
    tmp_path, monkeypatch, exit_code
):
    import shutil

    git = shutil.which("git")
    git_bash = Path(git).resolve().parents[1] / "bin/bash.exe" if git else None
    bash = str(git_bash) if git_bash and git_bash.is_file() else shutil.which("bash")
    if not bash:
        pytest.skip("Bash unavailable")
    (tmp_path / "state").mkdir()
    monkeypatch.setattr(graphify, "REMOTE", tmp_path.as_posix())
    env = Mock()
    env.read_file.side_effect = lambda path, **kwargs: Path(path).read_text()

    def communicate(command, *, check, timeout):
        result = subprocess.run(
            [bash, "-c", "set -e\n" + command + "\nprintf 'SESSION_ALIVE\\n'"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "SESSION_ALIVE" in result.stdout
        return result.stdout

    env.communicate.side_effect = communicate
    log = (tmp_path / "state/install.log").as_posix()
    command = f"bash -c 'echo installer-diagnostic; exit {exit_code}'"
    if exit_code:
        with pytest.raises(RuntimeError, match="installer-diagnostic"):
            graphify._run_setup(env, command, stage="install", log=log, timeout=10)
    else:
        graphify._run_setup(env, command, stage="install", log=log, timeout=10)
    assert (tmp_path / "state/install.exit_code").read_text().strip() == str(exit_code)


def test_installed_swe_agent_accepts_graph_bundle_and_shared_settings(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    pytest.importorskip("sweagent")
    from agent_eval.agents.swe_agent import _load_swe, _settings
    from agent_eval.contracts import AgentConfig

    api = _load_swe()
    settings = _settings(AgentConfig("openai/gpt-5.6-luna"), api, graphify=True)
    commands = {command.name for command in settings.tools.commands}
    assert {"graph_lookup", "graph_query", "graph_path", "graph_refresh"} <= commands
    assert settings.model.completion_kwargs["reasoning_effort"] == "medium"
    for path in (graphify.BUNDLE / "bin").iterdir():
        assert b"\r\n" not in path.read_bytes(), "Linux tool scripts must have LF endings"
