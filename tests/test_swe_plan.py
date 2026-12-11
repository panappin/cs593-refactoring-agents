import json
from types import SimpleNamespace
from unittest.mock import Mock

from agent_eval.agents.swe_plan import INITIAL_PLAN, PLAN_PATH, Plan


def test_latest_plan_replaces_context_without_changing_tool_pairs(tmp_path):
    env = Mock()
    env.read_file.return_value = INITIAL_PLAN
    plan = Plan(env, tmp_path, "Original issue, independent of the plan")
    plan.prepare()
    env.write_file.assert_any_call(PLAN_PATH, INITIAL_PLAN)
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "one"}]},
        {"role": "tool", "tool_call_ids": ["one"], "content": "observed source"},
    ]
    original = list(messages)
    plan.inject(messages, "main")
    assert messages[:2] == original
    assert plan.issue in messages[-1]["content"]
    assert plan.phase == "planning"

    revised = "Phase: coding\nCurrent step: Update both consumers\n\nA working plan with unknowns."
    env.read_file.return_value = revised
    plan.inject(messages, "main")
    plan.inject(messages, "main")  # a format retry must not duplicate context/revisions
    assert len(messages) == 3
    assert revised in messages[-1]["content"]
    assert INITIAL_PLAN not in messages[-1]["content"]
    assert plan.phase == "coding"
    assert plan.current_step == "Update both consumers"
    assert plan.revision == 2
    assert (tmp_path / "plan" / "initial_plan.md").read_text() == revised
    assert (tmp_path / "plan" / "plan.md").read_text() == revised
    assert len((tmp_path / "plan" / "revisions.jsonl").read_text().splitlines()) == 2
    assert (
        json.loads((tmp_path / "plan" / "revisions.jsonl").read_text().splitlines()[-1])["phase"]
        == "coding"
    )


def test_missing_or_unstructured_plan_does_not_block_coding(tmp_path):
    env = Mock()
    plan = Plan(env, tmp_path, "Fix the issue")
    plan.prepare()
    env.read_file.side_effect = FileNotFoundError("agent removed plan")
    messages = []
    plan.inject(messages, "main")
    assert plan.phase == "unclassified"
    assert "Continue working" in messages[-1]["content"]
    assert "Fix the issue" in messages[-1]["content"]
    env.read_file.side_effect = None
    env.read_file.return_value = "Incomplete plan: inspect source next."
    plan.inject(messages, "main")
    assert plan.phase == "unclassified"
    assert plan.read_error is None
    assert "Incomplete plan" in messages[-1]["content"]


def test_initial_plan_is_first_written_draft_before_coding(tmp_path):
    env = Mock()
    plan = Plan(env, tmp_path, "Issue")
    plan.prepare()
    draft = "Phase: planning\nCurrent step: Inspect consumers\nInitial working plan."
    env.read_file.return_value = draft
    plan.refresh()
    env.read_file.return_value = "Phase: coding\nCurrent step: Run tests\nImplementation completed."
    plan.refresh()
    assert (tmp_path / "plan" / "initial_plan.md").read_text() == draft
    assert "Implementation completed" in (tmp_path / "plan" / "plan.md").read_text()


def test_live_plan_survives_native_model_message_conversion(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    pytest.importorskip("sweagent")
    from sweagent.agent.models import LiteLLMModel

    env = Mock()
    env.read_file.return_value = (
        "Phase: review\nCurrent step: Inspect the diff\nRelevant test skipped."
    )
    plan = Plan(env, tmp_path, "Original task")
    plan.prepare()
    messages = [{"role": "user", "content": "Prior observation"}]
    plan.inject(messages, "main")
    fake_model = SimpleNamespace(
        config=SimpleNamespace(convert_system_to_user=False), logger=Mock()
    )
    wire = LiteLLMModel._history_to_messages(fake_model, messages)
    assert len(wire) == 2
    assert "Original task" in wire[-1]["content"]
    assert "Relevant test skipped" in wire[-1]["content"]
    assert wire[-1]["role"] == "user"
