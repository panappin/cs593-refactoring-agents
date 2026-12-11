"""Observe a single SWE-agent run without changing its control loop."""

import json
import time
from contextlib import contextmanager

from agent_eval.agents.swe_plan import PHASES


def usage_summary(rows, expected_calls):
    complete = len(rows) == expected_calls and all(
        isinstance(row["input_tokens"], int) and isinstance(row["output_tokens"], int)
        for row in rows
    )
    result = {"source": "provider", "complete": complete, "responses_with_usage": len(rows)}
    for field in ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens"):
        result[field] = (
            sum(row[field] for row in rows)
            if complete and all(isinstance(row.get(field), int) for row in rows)
            else None
        )
    return result


class Usage:
    def __init__(self, path):
        self.path = path
        self.rows = []
        self.seen = set()
        self.context = {}
        self.incomplete_attempts = 0

    def record(self, response):
        if isinstance(response, str):
            try:
                response = json.loads(response)
            except ValueError:
                return
        elif hasattr(response, "model_dump"):
            response = response.model_dump()
        if not isinstance(response, dict) or not isinstance(response.get("usage"), dict):
            return
        response_id = response.get("id")
        if response_id and response_id in self.seen:
            return
        self.seen.add(response_id)
        raw = response["usage"]
        row = {
            **self.context,
            "response_id": response_id,
            "input_tokens": raw.get("prompt_tokens", raw.get("input_tokens")),
            "output_tokens": raw.get("completion_tokens", raw.get("output_tokens")),
            "cached_input_tokens": (raw.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "reasoning_tokens": (raw.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"
            ),
        }
        self.rows.append(row)
        # Usage, response ID and step labels; no credentials, prompts or reasoning text.
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")

    def summary(self, expected_calls):
        result = usage_summary(self.rows, expected_calls)
        result["unreported_attempts"] = self.incomplete_attempts
        if self.incomplete_attempts:
            result["complete"] = False
            for field in (
                "input_tokens",
                "output_tokens",
                "cached_input_tokens",
                "reasoning_tokens",
            ):
                result[f"reported_{field}"] = result[field]
                result[field] = None
        return result


def append_json(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value) + "\n")


def total(rows, key):
    values = [row.get(key) for row in rows]
    return sum(values) if all(isinstance(value, (int, float)) for value in values) else None


class Accounting:
    """Record native steps and provider attempts; never decide what runs next."""

    def __init__(self, model, usage, plan=None, *, role=None, iteration=None):
        self.model = model
        self.usage = usage
        self.plan = plan
        self.role = role
        self.iteration = iteration
        self.directory = usage.path.parent
        self.steps = []
        self.calls = []
        self.current = None
        self.started = None
        self.finished = None
        self.step_started = None
        self.action_started = None

    def begin_step(self):
        self.step_started = time.perf_counter()
        self.current = {
            "step": len(self.steps) + 1,
            "phase": "coding" if self.plan is None else "unclassified",
            "current_step": "Solve the issue",
            "plan_revision": None,
            "tool_seconds": 0.0,
        }
        if self.role:
            self.current.update(
                role=self.role,
                iteration=self.iteration,
                phase={"planner": "planning", "coder": "coding", "reviewer": "review"}[self.role],
                current_step=f"{self.role}, iteration {self.iteration}",
            )

    def before_query(self, messages, agent):
        if self.plan is not None:
            self.plan.inject(messages, agent)
            if self.current is not None:
                self.current.update(
                    phase=self.plan.phase,
                    current_step=self.plan.current_step,
                    plan_revision=self.plan.revision,
                )
        if self.current is not None:
            self.usage.context = {
                k: self.current[k] for k in ("step", "phase", "current_step", "plan_revision")
            }
            if self.role:
                self.usage.context.update(role=self.role, iteration=self.iteration)

    def call(self, original, *args, **kwargs):
        # Pin to SWE-agent 1.1.0's provider-attempt boundary. Wrapping query()
        # instead would hide failed attempts that its retry loop later recovers.
        before_calls = self.model.stats.api_calls
        before_cost = self.model.stats.instance_cost
        offset = len(self.usage.rows)
        started = time.perf_counter()
        error = None
        call_number = len(self.calls) + 1
        self.usage.context["model_call"] = call_number
        try:
            return original(*args, **kwargs)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            count = int(self.model.stats.api_calls - before_calls)
            usage = usage_summary(self.usage.rows[offset:], count)
            # A timeout may have been billed even though no usage was returned.
            complete = usage["complete"] and (error is None or count > 0)
            if not complete:
                self.usage.incomplete_attempts += 1
            recorded_cost = self.model.stats.instance_cost - before_cost
            row = {
                **self.usage.context,
                "model_call": call_number,
                "seconds": time.perf_counter() - started,
                "status": "error" if error else "returned",
                "error_type": error,
                "accounting_complete": complete,
                "recorded_cost_usd": recorded_cost,
                "cost_usd": recorded_cost if complete else None,
                "responses_with_usage": usage["responses_with_usage"],
                **{
                    k: usage[k] if complete else None
                    for k in (
                        "input_tokens",
                        "output_tokens",
                        "cached_input_tokens",
                        "reasoning_tokens",
                    )
                },
            }
            self.calls.append(row)
            append_json(self.directory / "model_calls.jsonl", row)

    def start_action(self, step=None):
        self.action_started = time.perf_counter()
        if step is not None and self.current is not None:
            # Upstream replaces StepOutput during error autosubmission, losing
            # the command that caused the failure. Keep it at execution time.
            self.current["action"] = step.action[:300]
            self.current["tools"] = [c["function"]["name"] for c in (step.tool_calls or [])]

    def finish_action(self):
        if self.action_started is not None and self.current is not None:
            self.current["tool_seconds"] += time.perf_counter() - self.action_started
        self.action_started = None

    def finish_step(self, step=None, *, interrupted=False):
        if self.current is None:
            return
        self.finish_action()
        row = self.current
        calls = [c for c in self.calls if c.get("step") == row["step"]]
        row.update(
            seconds=time.perf_counter() - self.step_started,
            model_seconds=sum(c["seconds"] for c in calls),
            model_attempts=len(calls),
            model_calls=[c["model_call"] for c in calls],
            accounting_complete=all(c["accounting_complete"] for c in calls),
            status="interrupted" if interrupted else "completed",
            exit_status=getattr(step, "exit_status", None),
            action=getattr(step, "action", "")[:300] or row.get("action", ""),
            tools=[c["function"]["name"] for c in (getattr(step, "tool_calls", None) or [])]
            or row.get("tools", []),
        )
        for key in (
            "input_tokens",
            "output_tokens",
            "cached_input_tokens",
            "reasoning_tokens",
            "cost_usd",
            "recorded_cost_usd",
        ):
            row[key] = total(calls, key)
        row["other_seconds"] = max(0, row["seconds"] - row["model_seconds"] - row["tool_seconds"])
        self.steps.append(row)
        append_json(self.directory / "steps.jsonl", row)
        self.current = None

    def finalize(self, metrics, ended):
        self.finish_step(interrupted=True)
        finished = self.finished if self.finished is not None else ended
        duration = finished - self.started if self.started is not None else 0.0
        phases = {}
        for phase in PHASES:
            rows = [r for r in self.steps if r["phase"] == phase]
            phases[phase] = {
                "steps": len(rows),
                "model_attempts": sum(r["model_attempts"] for r in rows),
                "accounting_complete": all(r["accounting_complete"] for r in rows),
                **{
                    k: total(rows, k)
                    for k in (
                        "seconds",
                        "model_seconds",
                        "tool_seconds",
                        "other_seconds",
                        "input_tokens",
                        "output_tokens",
                        "cached_input_tokens",
                        "reasoning_tokens",
                        "cost_usd",
                        "recorded_cost_usd",
                    )
                },
            }
        metrics.update(
            phase_metrics=phases,
            phase_source="agent_plan_labels" if self.plan else "coding_default",
            agent_loop_seconds=duration,
            agent_overhead_seconds=max(0, duration - sum(r["seconds"] for r in self.steps)),
            planning_seconds=phases["planning"]["seconds"],
            coding_seconds=phases["coding"]["seconds"],
            review_seconds=phases["review"]["seconds"],
            unclassified_seconds=phases["unclassified"]["seconds"],
            accounting_complete=all(c["accounting_complete"] for c in self.calls),
            model_attempts=len(self.calls),
            unpriced_model_attempts=sum(c["cost_usd"] is None for c in self.calls),
        )


@contextmanager
def observe(agent, path, metrics, *, plan=None, role=None, iteration=None):
    import litellm
    from litellm.integrations.custom_logger import CustomLogger
    from sweagent.agent.hooks.abstract import AbstractAgentHook

    usage = Usage(path)
    accounting = Accounting(agent.model, usage, plan, role=role, iteration=iteration)

    class TokenLogger(CustomLogger):
        # LiteLLM invokes this hook synchronously when the provider responds.
        reads_original_response = True

        def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
            usage.record(kwargs.get("original_response", response_obj))

    class TimingHook(AbstractAgentHook):
        def on_run_start(self):
            accounting.started = time.perf_counter()

        def on_run_done(self, **kwargs):
            accounting.finished = time.perf_counter()

        def on_step_start(self):
            accounting.begin_step()

        def on_model_query(self, *, messages, agent):
            accounting.before_query(messages, agent)

        def on_action_started(self, *, step, **kwargs):
            accounting.start_action(step)

        def on_action_executed(self, **kwargs):
            accounting.finish_action()

        def on_step_done(self, *, step, **kwargs):
            accounting.finish_step(step)

    hook = TimingHook()
    agent.add_hook(hook)
    logger = TokenLogger()
    # This CLI runs one agent at a time. Restore callbacks even on interruption.
    method = "_single_query" if hasattr(agent.model, "_single_query") else "query"
    original = getattr(agent.model, method)
    setattr(agent.model, method, lambda *args, **kwargs: accounting.call(original, *args, **kwargs))
    litellm.input_callback.append(logger)
    started = time.perf_counter()
    try:
        yield usage
    finally:
        litellm.input_callback.remove(logger)
        setattr(agent.model, method, original)
        ended = time.perf_counter()
        loop_started = accounting.started if accounting.started is not None else ended
        metrics["tool_setup_seconds"] = loop_started - started
        accounting.finalize(metrics, ended)
        if role:
            metrics["phase_source"] = "executing_agent_role"
        if plan is not None:
            plan.refresh()
            metrics["plan"] = {
                "revisions": plan.revision,
                "final_phase": plan.phase,
                "read_error": plan.read_error,
                "phase_labels_are_self_reported": True,
            }
