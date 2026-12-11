import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_eval.agents import swe_observe
from agent_eval.agents.swe_observe import Accounting, Usage


def test_provider_usage_counts_tool_and_reasoning_tokens_without_logging_content(tmp_path):
    usage = Usage(tmp_path / "usage.jsonl")
    response = {
        "id": "test-response",
        "choices": [{"message": {"content": "PRIVATE_CONTENT"}}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 200,
            "completion_tokens_details": {"reasoning_tokens": 150},
            "prompt_tokens_details": {"cached_tokens": 80},
        },
    }
    usage.record(json.dumps(response))
    usage.record(response)  # a provider can log the same response twice
    assert usage.summary(1)["output_tokens"] == 200
    assert usage.summary(1)["input_tokens"] == 100
    assert usage.rows[0]["reasoning_tokens"] == 150
    assert "PRIVATE_CONTENT" not in usage.path.read_text()
    assert len(usage.path.read_text().splitlines()) == 1


def test_partial_usage_is_reported_as_unknown_not_a_misleading_total(tmp_path):
    usage = Usage(tmp_path / "usage.jsonl")
    usage.record({"id": "one", "usage": {"prompt_tokens": 10, "completion_tokens": 15}})
    assert usage.summary(2)["complete"] is False
    assert usage.summary(2)["input_tokens"] is None
    usage.record("not a successful response")
    assert len(usage.rows) == 1


def test_real_litellm_post_call_hook_captures_usage_and_restores_callbacks(tmp_path, monkeypatch):
    from datetime import UTC, datetime
    from unittest.mock import Mock

    import pytest

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm = pytest.importorskip("litellm")
    pytest.importorskip("sweagent")
    from litellm.litellm_core_utils.litellm_logging import Logging

    from agent_eval.agents.swe_observe import observe

    original = list(litellm.input_callback)
    agent = Mock()
    metrics = {}
    with (
        pytest.raises(RuntimeError, match="interrupt"),
        observe(agent, tmp_path / "usage.jsonl", metrics) as usage,
    ):
        hook = agent.add_hook.call_args.args[0]
        hook.on_run_start()
        logging = Logging(
            model="gpt-5-mini",
            messages=[],
            stream=False,
            call_type="completion",
            start_time=datetime.now(UTC),
            litellm_call_id="fixture",
            function_id="fixture",
        )
        logging.post_call(
            original_response={
                "id": "one",
                "usage": {"prompt_tokens": 12, "completion_tokens": 34},
            }
        )
        assert usage.summary(1)["output_tokens"] == 34
        raise RuntimeError("interrupt")
    assert litellm.input_callback == original
    assert metrics["coding_seconds"] >= 0


def test_step_and_phase_accounting_includes_failed_attempts_and_retry_wait(tmp_path, monkeypatch):
    now = [10.0]
    monkeypatch.setattr(swe_observe, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    stats = SimpleNamespace(api_calls=0, instance_cost=0.0)
    usage = Usage(tmp_path / "usage.jsonl")
    plan = SimpleNamespace(
        phase="planning", current_step="Explore and plan", revision=1, inject=Mock()
    )
    accounting = Accounting(SimpleNamespace(stats=stats), usage, plan)
    accounting.started = now[0]

    def returned(tokens, cost, seconds):
        def provider():
            now[0] += seconds
            stats.api_calls += 1
            stats.instance_cost += cost
            usage.record(
                {
                    "id": f"response-{stats.api_calls}",
                    "usage": {"prompt_tokens": tokens, "completion_tokens": tokens // 10},
                }
            )

        return provider

    def action(seconds):
        accounting.start_action()
        now[0] += seconds
        accounting.finish_action()
        accounting.finish_step(
            SimpleNamespace(action="bash action", exit_status=None, tool_calls=[])
        )

    accounting.begin_step()
    accounting.before_query([], "main")
    accounting.call(returned(100, 0.1, 2))
    action(1)
    plan.phase, plan.current_step, plan.revision = "coding", "Update implementation", 2
    accounting.begin_step()
    accounting.before_query([], "main")

    def timed_out():
        now[0] += 4
        raise TimeoutError("no usage returned")

    with pytest.raises(TimeoutError):
        accounting.call(timed_out)
    now[0] += 1  # native retry backoff: part of the step, not provider-call duration
    accounting.call(returned(200, 0.2, 2))
    action(3)
    plan.phase, plan.current_step, plan.revision = "review", "Run existing checks", 3
    accounting.begin_step()
    accounting.before_query([], "main")
    accounting.call(returned(50, 0.05, 1))
    action(2)
    accounting.finished = now[0]
    metrics = {}
    accounting.finalize(metrics, now[0])
    phases = metrics["phase_metrics"]
    assert [phases[p]["seconds"] for p in ("planning", "coding", "review")] == [3, 10, 3]
    assert metrics["agent_loop_seconds"] == 16
    assert metrics["agent_overhead_seconds"] == 0
    assert phases["coding"]["model_seconds"] == 6
    assert phases["coding"]["other_seconds"] == 1
    assert phases["planning"]["input_tokens"] == 100
    assert phases["review"]["output_tokens"] == 5
    assert phases["planning"]["cost_usd"] == pytest.approx(0.1)
    assert phases["coding"]["cost_usd"] is None
    assert phases["coding"]["recorded_cost_usd"] == pytest.approx(0.2)
    assert metrics["unpriced_model_attempts"] == 1
    assert metrics["accounting_complete"] is False
    assert sum(p["recorded_cost_usd"] for p in phases.values()) == pytest.approx(
        stats.instance_cost
    )
    assert usage.summary(3)["input_tokens"] is None
    assert usage.summary(3)["reported_input_tokens"] == 350
    calls = [json.loads(line) for line in (tmp_path / "model_calls.jsonl").read_text().splitlines()]
    assert [c["step"] for c in calls] == [1, 2, 2, 3]
    assert calls[1]["error_type"] == "TimeoutError"
    assert calls[1]["cost_usd"] is None
    assert calls[1]["input_tokens"] is None
    assert len((tmp_path / "steps.jsonl").read_text().splitlines()) == 3


def test_observe_keeps_same_session_and_restores_instrumentation_on_interrupt(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm = pytest.importorskip("litellm")
    pytest.importorskip("sweagent")
    from agent_eval.agents.swe_plan import INITIAL_PLAN, Plan

    env = Mock()
    env.read_file.return_value = INITIAL_PLAN
    plan = Plan(env, tmp_path, "Original issue")
    plan.prepare()
    stats = SimpleNamespace(api_calls=0, instance_cost=0.0)
    model = SimpleNamespace(stats=stats)
    agent = SimpleNamespace(model=model, add_hook=Mock())
    metrics = {}
    callbacks = list(litellm.input_callback)

    def provider(messages):
        assert "Original issue" in messages[-1]["content"]
        usage.record({"id": "one", "usage": {"prompt_tokens": 10, "completion_tokens": 3}})
        stats.api_calls += 1
        stats.instance_cost += 0.1

    model._single_query = provider
    with (
        pytest.raises(KeyboardInterrupt),
        swe_observe.observe(agent, tmp_path / "usage.jsonl", metrics, plan=plan) as usage,
    ):
        hook = agent.add_hook.call_args.args[0]
        hook.on_run_start()
        hook.on_step_start()
        messages = []
        hook.on_model_query(messages=messages, agent="main")
        model._single_query(messages)
        raise KeyboardInterrupt()
    assert agent.model is model
    assert model._single_query is provider
    assert litellm.input_callback == callbacks
    assert metrics["phase_metrics"]["planning"]["cost_usd"] == pytest.approx(0.1)
    assert metrics["phase_metrics"]["planning"]["input_tokens"] == 10
    assert json.loads((tmp_path / "steps.jsonl").read_text())["status"] == "interrupted"


def test_returned_response_with_missing_usage_is_not_reported_as_zero(tmp_path):
    stats = SimpleNamespace(api_calls=0, instance_cost=0.0)
    usage = Usage(tmp_path / "usage.jsonl")
    accounting = Accounting(SimpleNamespace(stats=stats), usage)
    accounting.begin_step()
    accounting.before_query([], "main")

    def provider():
        stats.api_calls += 1
        stats.instance_cost += 0.1

    accounting.call(provider)
    accounting.finish_step()
    assert accounting.steps[0]["input_tokens"] is None
    assert accounting.steps[0]["cost_usd"] is None
    assert accounting.steps[0]["recorded_cost_usd"] == pytest.approx(0.1)


def test_error_autosubmission_keeps_the_failed_action_in_step_log(tmp_path):
    accounting = Accounting(SimpleNamespace(), Usage(tmp_path / "usage.jsonl"))
    accounting.begin_step()
    accounting.start_action(
        SimpleNamespace(
            action="pytest; status=$?; exit $status",
            tool_calls=[{"function": {"name": "bash"}}],
        )
    )
    # The native error handler replaces the original StepOutput with this.
    accounting.finish_step(
        SimpleNamespace(
            action="",
            tool_calls=None,
            exit_status="submitted (exit_error)",
        )
    )
    row = json.loads((tmp_path / "steps.jsonl").read_text())
    assert row["action"] == "pytest; status=$?; exit $status"
    assert row["tools"] == ["bash"]
    assert row["exit_status"] == "submitted (exit_error)"


@pytest.mark.parametrize("budget", [3.0, 0.01])
def test_native_model_cost_and_budget_survive_observation(tmp_path, monkeypatch, budget):
    from datetime import UTC, datetime

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    litellm = pytest.importorskip("litellm")
    pytest.importorskip("sweagent")
    from litellm.litellm_core_utils.litellm_logging import Logging
    from sweagent.agent.models import LiteLLMModel
    from sweagent.exceptions import InstanceCostLimitExceededError

    from agent_eval.agents.swe_agent import _load_swe, _settings
    from agent_eval.contracts import AgentConfig

    settings = _settings(AgentConfig("openai/gpt-5.6-luna", max_cost=budget), _load_swe())
    model = LiteLLMModel(settings.model, settings.tools)
    agent = SimpleNamespace(model=model, add_hook=Mock())
    response = litellm.ModelResponse(
        id="offline-response",
        model="gpt-5.6-luna",
        choices=[
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": "one",
                            "function": {"name": "bash", "arguments": '{"command":"pwd"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        usage={"prompt_tokens": 123, "completion_tokens": 45},
    )

    def completion(**kwargs):
        assert kwargs["tools"][0]["function"]["strict"] is True
        logging = Logging(
            model="gpt-5.6-luna",
            messages=[],
            stream=False,
            call_type="completion",
            start_time=datetime.now(UTC),
            litellm_call_id="offline",
            function_id="offline",
        )
        logging.post_call(original_response=response.model_dump_json())
        return response

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm.utils, "token_counter", lambda **kwargs: 1)
    monkeypatch.setattr(litellm.cost_calculator, "completion_cost", lambda *a, **kw: 0.02)
    metrics = {}
    with swe_observe.observe(agent, tmp_path / "usage.jsonl", metrics) as usage:
        hook = agent.add_hook.call_args.args[0]
        hook.on_run_start()
        hook.on_step_start()
        messages = [{"role": "user", "content": "Original issue"}]
        hook.on_model_query(messages=messages, agent="main")
        if budget < 0.02:
            with pytest.raises(InstanceCostLimitExceededError):
                model.query(messages)
        else:
            result = model.query(messages)
            assert result["tool_calls"][0]["function"]["name"] == "bash"
        hook.on_step_done(step=SimpleNamespace(action="pwd", exit_status=None, tool_calls=[]))
        hook.on_run_done()
    assert usage.summary(1)["input_tokens"] == 123  # provider usage, not native estimate of 1
    assert usage.summary(1)["output_tokens"] == 45
    assert metrics["phase_metrics"]["coding"]["cost_usd"] == pytest.approx(0.02)
    assert model.stats.instance_cost == pytest.approx(0.02)
    assert metrics["accounting_complete"] is True
