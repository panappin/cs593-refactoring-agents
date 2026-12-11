"""mini-SWE-agent adapter. No ProMax imports or dataset knowledge belong here."""

import os
import time
from pathlib import Path

from agent_eval.agents.swe_observe import Usage, append_json, usage_summary
from agent_eval.contracts import AgentConfig, AgentResult, Environment
from agent_eval.metrics import save


class MiniEnvironment:
    """Translate the small shell contract to mini-SWE-agent's environment API."""

    def __init__(self, env: Environment):
        self.env = env

    def execute(self, action: dict) -> dict:
        from minisweagent.exceptions import Submitted

        result = self.env.execute(action["command"])
        lines = result.output.lstrip().splitlines(keepends=True)
        if (
            result.returncode == 0
            and lines
            and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        ):
            raise Submitted(
                {
                    "role": "exit",
                    "content": "".join(lines[1:]),
                    "extra": {"exit_status": "Submitted", "submission": "".join(lines[1:])},
                }
            )
        return {"output": result.output, "returncode": result.returncode, "exception_info": ""}

    def get_template_vars(self) -> dict:
        return {"cwd": self.env.cwd}

    def serialize(self) -> dict:
        return {"info": {"environment": {"cwd": self.env.cwd}}}


class MiniAgent:
    def __init__(self, config: AgentConfig):
        self.config = config

    def run(self, problem: str, env: Environment, output_dir: Path) -> AgentResult:
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.exceptions import LimitsExceeded
        from minisweagent.models.litellm_model import LitellmModel

        directory = output_dir / "mini"
        directory.mkdir()
        usage = Usage(directory / "usage.jsonl")
        calls = []
        limit = self.config.max_steps

        class ObservedModel(LitellmModel):
            abort_exceptions = (*LitellmModel.abort_exceptions, LimitsExceeded)

            def _query(self, messages, **kwargs):
                if len(calls) >= limit:
                    raise LimitsExceeded(
                        {"role": "exit", "extra": {"exit_status": "LimitsExceeded"}}
                    )
                call = {"attempt": len(calls) + 1, "step": agent.n_calls, "phase": "coding"}
                calls.append(call)
                start = time.perf_counter()
                try:
                    response = super()._query(messages, **kwargs)
                    usage.context = dict(call)
                    before = len(usage.rows)
                    usage.record(response)
                    if len(usage.rows) > before:
                        call.update(usage.rows[-1])
                    call["response_id"] = getattr(response, "id", None)
                    return response
                except BaseException as exc:
                    call["error_type"] = type(exc).__name__
                    raise
                finally:
                    call["seconds"] = time.perf_counter() - start

            def _calculate_cost(self, response):
                pricing = super()._calculate_cost(response)
                calls[-1]["cost_usd"] = pricing["cost"]
                return pricing

        class ObservedAgent(DefaultAgent):
            def step(self):
                if len(calls) >= limit:
                    raise LimitsExceeded(
                        {
                            "role": "exit",
                            "content": "LimitsExceeded",
                            "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                        }
                    )
                offset, first_row = len(calls), len(usage.rows)
                start = time.perf_counter()
                try:
                    return super().step()
                finally:
                    step_calls = calls[offset:]
                    if step_calls:
                        for call in step_calls:
                            append_json(directory / "model_calls.jsonl", call)
                        tokens = usage_summary(usage.rows[first_row:], len(step_calls))
                        priced = all(c.get("cost_usd") is not None for c in step_calls)
                        append_json(
                            directory / "steps.jsonl",
                            {
                                "step": self.n_calls,
                                "phase": "coding",
                                "model_attempts": len(step_calls),
                                "seconds": time.perf_counter() - start,
                                **tokens,
                                "cost_usd": sum(c["cost_usd"] for c in step_calls)
                                if priced
                                else None,
                            },
                        )

        model = ObservedModel(
            model_name=self.config.model,
            model_kwargs={
                "timeout": 120,
                "reasoning_effort": self.config.reasoning_effort,
                "num_retries": 0,
            },
            observation_template=(
                "<returncode>{{output.returncode}}</returncode>\n"
                "{{output.output[:12000]}}"
                "{% if output.output|length > 12000 %}\n[Output truncated; narrow your command.]{% endif %}"
            ),
        )
        agent = ObservedAgent(
            model,
            MiniEnvironment(env),
            system_template=(
                "You are a software engineer. Use the bash tool to inspect and edit the repository "
                "and test your changes. Each response must include a bash tool call. "
                "When finished, run exactly: echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
            ),
            instance_template=(
                "Solve the following task in {{cwd}}:\n\n{{task}}\n\n"
                "Implement the requested source changes. Use the existing tests. Do not add or modify tests. "
                "Commands run in separate shells, with the repository as the working directory. "
                "Dependencies are preinstalled and the shell has no network access."
            ),
            step_limit=self.config.max_steps,
            cost_limit=self.config.max_cost,
            output_path=output_dir / "trajectory.json",
        )
        start = time.perf_counter()
        status = "interrupted"
        try:
            result = agent.run(problem)
            status = result.get("exit_status", "unknown")
            return AgentResult(status, agent.n_calls, agent.cost)
        finally:
            elapsed = time.perf_counter() - start
            billed = [m["extra"] for m in agent.messages if "cost" in m.get("extra", {})]
            totals = usage.summary(len(calls))
            complete = len(calls) == len(billed) and totals["complete"]
            save(
                output_dir / "agent_metrics.json",
                {
                    "stage": "agent" if status == "interrupted" else "completed",
                    "exit_status": status,
                    "api_calls": agent.n_calls,
                    "model_attempts": len(calls),
                    "step_count": agent.n_calls,
                    "accounting_complete": complete,
                    "usage": totals,
                    "cost_usd": agent.cost,
                    "budget_usd": self.config.max_cost,
                    "budget_overshoot_usd": max(0, agent.cost - self.config.max_cost),
                    "agent_loop_seconds": elapsed,
                    "coding_seconds": elapsed,
                    "planning_seconds": 0,
                    "review_seconds": 0,
                    "phase_metrics": {
                        "coding": {
                            "steps": agent.n_calls,
                            "model_attempts": len(calls),
                            "seconds": elapsed,
                            "input_tokens": totals["input_tokens"],
                            "output_tokens": totals["output_tokens"],
                            "cost_usd": agent.cost if complete else None,
                        }
                    },
                },
            )


def create_agent(config: AgentConfig) -> MiniAgent:
    if config.planning:
        raise ValueError("--planning requires --agent swe-agent or swe-agent-graphify.")
    if config.config_file:
        raise ValueError(
            "--agent-config is supported by --agent swe-agent; mini uses its built-in config."
        )
    if config.model.startswith("openai/") and not os.environ.get("OPENAI_API_KEY", "").strip():
        raise ValueError("Set OPENAI_API_KEY in the terminal where you run the evaluator.")
    try:
        import minisweagent  # noqa: F401
    except ImportError as exc:
        raise RuntimeError('Install the mini adapter with: pip install -e ".[mini]"') from exc
    return MiniAgent(config)
