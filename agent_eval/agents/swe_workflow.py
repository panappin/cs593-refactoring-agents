"""A fixed planner -> coder -> reviewer arm, with one shared budget.

Roles run sequentially in separate disposable SWE-ReX containers. Only the
coder's diff crosses into the evaluation checkout. No benchmark data lives here.
"""

import asyncio
import json
import os
import shlex
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from agent_eval.agents import graphify
from agent_eval.agents.swe_agent import _load_swe, _settings
from agent_eval.agents.swe_observe import append_json, total, usage_summary
from agent_eval.contracts import AgentConfig, AgentResult
from agent_eval.docker import DockerEnvironment
from agent_eval.metrics import elapsed, save

REMOTE = "/opt/agent-eval-workflow"
PHASES = {"planner": "planning", "coder": "coding", "reviewer": "review"}


@dataclass
class Budget:
    max_cost: float
    max_calls: int
    cost: float = 0.0
    attempts: int = 0

    @property
    def exhausted(self):
        return self.cost >= self.max_cost or self.attempts >= self.max_calls

    @contextmanager
    def track(self, model):
        from sweagent.exceptions import CostLimitExceededError

        # Wrap the provider-attempt boundary, including native retries and format
        # requeries. Check BEFORE accounting so a denied call is not a paid call.
        method = "_single_query" if hasattr(model, "_single_query") else "query"
        original = getattr(model, method)

        def query(*args, **kwargs):
            if self.exhausted:
                raise CostLimitExceededError("Shared workflow budget exhausted")
            self.attempts += 1
            before = model.stats.instance_cost
            try:
                return original(*args, **kwargs)
            finally:
                self.cost += max(0.0, model.stats.instance_cost - before)

        setattr(model, method, query)
        try:
            yield
        finally:
            setattr(model, method, original)


def role_bundle(directory, role):
    """Generate two tiny native SWE-agent bundles, not a general tool framework."""
    bundle = directory / "tools"
    (bundle / "bin").mkdir(parents=True)
    specs = (
        {
            "read_source": ("Read up to 200 source lines.", ["path", "start", "end"]),
            "list_source": ("List a source directory; use . for the root.", ["path"]),
            "search_source": (
                "Find a literal string in source or filenames, case insensitive.",
                ["pattern", "path"],
            ),
            "write_plan": (
                "Save the full working plan and feedback notes outside source.",
                ["text"],
            ),
            "submit": (
                "Finish planning using the current saved plan, including uncertainties.",
                [],
            ),
        }
        if role == "planner"
        else {
            "submit": (
                "Finish independent review with a recommendation and full feedback.",
                ["decision", "feedback"],
            ),
        }
    )
    document = {"tools": {}, "state_command": f"python3 -I {REMOTE}/tools.py state"}
    for name, (description, arguments) in specs.items():
        document["tools"][name] = {
            "signature": " ".join([name, *[f"<{a}>" for a in arguments]]),
            "docstring": description,
            "arguments": [
                {
                    "name": a,
                    "type": "string",
                    "description": a,
                    "required": True,
                    **({"enum": ["ready", "revise"]} if a == "decision" else {}),
                }
                for a in arguments
            ],
        }
        action = (
            {"planner": "planner_submit", "reviewer": "review_submit"}[role]
            if name == "submit"
            else name
        )
        (bundle / "bin" / name).write_text(
            f'#!/bin/sh\nexec python3 -I {REMOTE}/tools.py {action} "$@"\n',
            encoding="utf-8",
            newline="\n",
        )
    # JSON is valid YAML, so no new serialization dependency is needed here.
    save(bundle / "config.yaml", document)
    return bundle


def role_settings(config, api, role, directory):
    from sweagent.exceptions import FunctionCallingFormatError
    from sweagent.tools.parsing import FunctionCallingParser

    settings = _settings(config, api).model_dump(mode="json")
    # Native budgets reset with each agent; the shared provider wrapper owns these.
    settings["model"].update(per_instance_call_limit=0, per_instance_cost_limit=0)
    prompt = (Path(__file__).with_name("prompts") / f"workflow-{role}.txt").read_text("utf-8")
    settings["templates"]["system_template"] = prompt
    settings["templates"]["instance_template"] = (
        "Repository: {{working_dir}}\n\n{{problem_statement}}"
    )
    if role != "coder":
        settings["tools"] = {
            "bundles": [{"path": str(role_bundle(directory, role).resolve())}],
            "enable_bash_tool": role == "reviewer",
            "parse_function": {"type": "function_calling"},
            "propagate_env_variables": [],
            "execution_timeout": 120,
        }
    if role == "planner":
        graphify.configure(settings)
        settings["templates"]["system_template"] += (
            "\nYour planner role remains read-only. Ordinary source tools here mean "
            "read_source, list_source and search_source. The coder/reviewer execute tests. "
            "The graph is already current; there is no need to refresh it during this turn."
        )
    validated = api.DefaultAgentConfig.model_validate(settings)
    api.protect_shell(validated.tools)
    if role == "planner":

        class PlannerParser(FunctionCallingParser):
            def _parse_tool_call(self, tool_call, commands):
                function = tool_call["function"]
                values = function["arguments"]
                if isinstance(values, str):
                    try:
                        values = json.loads(values)
                    except ValueError as exc:
                        raise FunctionCallingFormatError(
                            "Arguments must be JSON", "invalid_json"
                        ) from exc
                # All planner arguments are strings. Reject composite values
                # before the native shell formatter can interpolate them raw.
                if not isinstance(values, dict) or not all(
                    isinstance(v, str) for v in values.values()
                ):
                    raise FunctionCallingFormatError(
                        "Planner arguments must be strings", "invalid_arg"
                    )
                return super()._parse_tool_call(tool_call, commands)

        validated.tools.parse_function = PlannerParser()
    if config.model.startswith("openai/"):
        # Revalidating the role configuration discards cached provider schemas
        # from _settings. Restore strict schemas for flat, fully required tools.
        for tool in validated.tools.tools:
            function = tool["function"]
            parameters = function["parameters"]
            properties = parameters.setdefault("properties", {})
            if set(parameters.get("required", [])) == set(properties):
                parameters["additionalProperties"] = False
                function["strict"] = True
    return validated


def create_environment(api, env, directory, root, base, role):
    memory = os.environ.get("PROMAX_DOCKER_MEMORY", "12g")
    deployment = api.DockerDeployment(
        log_path=directory / "runtime.log",
        image=env.graph_image if role == "planner" and env.offline_solver is True else env.image,
        offline=env.offline_solver is True,
        platform="linux/amd64",
        pull="never",
        python_standalone_dir=None,
        startup_timeout=600,
        docker_args=[
            "--memory",
            memory,
            "--memory-swap",
            memory,
            "--cpus",
            os.environ.get("PROMAX_DOCKER_CPUS", "4"),
            "--user",
            "root",
            "--entrypoint",
            "",
        ],
    )
    return api.SWEEnv(
        deployment=deployment,
        repo=api.PreExistingRepoConfig(repo_name=root.lstrip("/"), base_commit=base, reset=False),
        post_startup_commands=[
            f"cd {shlex.quote(root)} && git reset --hard {shlex.quote(base)}",
            f"cd {shlex.quote(env.cwd)}",
        ],
    )


class Workflow:
    def __init__(self, config, api):
        self.config, self.api = config, api
        self.budget = Budget(config.max_cost, config.max_steps)
        self.stages = []

    def run_stage(
        self, role, iteration, problem, env, directory, root, base, patch, plan, feedback
    ):
        api = self.api
        directory.mkdir(parents=True)
        settings = role_settings(self.config, api, role, directory)
        save(directory / "config.json", settings.model_dump(mode="json"))
        save(directory / "tool_schemas.json", settings.tools.tools)
        swe_env = create_environment(api, env, directory, root, base, role)
        metrics = {"role": role, "iteration": iteration, "stage": "runtime_setup"}
        self.stages.append(metrics)
        agent = usage = None
        graph_started = started = False
        log_id = api.add_file_handler(directory / "run.log", level="INFO")
        outcome = {"patch": patch, "plan": plan, "review": None}
        began = time.perf_counter()
        try:
            print(
                f"Workflow round {iteration}: {role}; shared calls {self.budget.attempts}/"
                f"{self.budget.max_calls}, cost ${self.budget.cost:.5f}/${self.budget.max_cost:g}",
                flush=True,
            )
            with elapsed(metrics, "runtime_setup_seconds"):
                swe_env.start()
                started = True
                swe_env.execute_command(f"mkdir -p {REMOTE}", check=True)
                swe_env.write_file(
                    f"{REMOTE}/tools.py",
                    Path(__file__).with_name("workflow_tools.py").read_text("utf-8"),
                )
                swe_env.write_file(
                    f"{REMOTE}/context.json", json.dumps({"root": root, "role": role})
                )
                swe_env.write_file(f"{REMOTE}/candidate.patch", patch)
                if patch.strip():
                    swe_env.execute_command(
                        f"cd {shlex.quote(root)} && git apply --binary {REMOTE}/candidate.patch",
                        check=True,
                    )
                swe_env.write_file(f"{REMOTE}/plan.md", plan)
                swe_env.write_file(f"{REMOTE}/feedback.json", json.dumps(feedback))
                swe_env.write_file(f"{REMOTE}/issue.txt", problem)
                if role == "reviewer":
                    swe_env.write_file(
                        f"{REMOTE}/review.json",
                        json.dumps(
                            {
                                "decision": "revise",
                                "incomplete": True,
                                "feedback": "Reviewer ended without a recommendation.",
                            }
                        ),
                    )
            if role == "planner":
                metrics["stage"] = "graph_setup"
                graph_started = True
                with elapsed(metrics, "graph_setup_seconds"):
                    metrics["graph"] = graphify.prepare(swe_env, root)
            context = (
                f"Original issue:\n<issue>\n{problem}\n</issue>\n\n"
                f"Current plan and notes:\n<plan>\n{plan}\n</plan>\n\n"
                f"Complete review history:\n{json.dumps(feedback, ensure_ascii=False)}\n\n"
                f"Iteration {iteration}. Shared budget remaining: "
                f"{self.budget.max_calls - self.budget.attempts} provider attempts and "
                f"${max(0, self.budget.max_cost - self.budget.cost):.5f}. "
                "Leave room for the other roles. No per-role quota is imposed."
            )
            (directory / "context.txt").write_text(context, encoding="utf-8")
            metrics["stage"] = "agent"
            agent = api.DefaultAgent.from_config(settings)
            with (
                api.observe(
                    agent, directory / "usage.jsonl", metrics, role=role, iteration=iteration
                ) as usage,
                self.budget.track(agent.model),
            ):
                result = agent.run(
                    env=swe_env,
                    problem_statement=api.TextProblemStatement(text=context, id="agent"),
                    output_dir=directory,
                )
            metrics["exit_status"] = result.info.get("exit_status", "unknown")
            metrics["stage"] = "handoff"
            if role == "planner":
                outcome["plan"] = swe_env.read_file(f"{REMOTE}/plan.md", encoding="utf-8")
                (directory / "plan.md").write_text(outcome["plan"], encoding="utf-8")
            elif role == "coder":
                outcome["patch"] = asyncio.run(swe_env.deployment.collect_patch(root, base))
                (directory / "model.patch").write_text(
                    outcome["patch"], encoding="utf-8", newline="\n"
                )
            else:
                outcome["review"] = json.loads(
                    swe_env.read_file(f"{REMOTE}/review.json", encoding="utf-8")
                )
                if outcome["review"].get("incomplete"):
                    # Budget/error autosubmission is not a positive review.
                    observations = "\n\n".join(
                        f"Action: {s.get('action', '')}\nObservation: {s.get('observation', '')}"
                        for s in result.trajectory
                    )
                    outcome["review"]["feedback"] += (
                        "\nObserved actions/results (last 30000 characters):\n"
                        + observations[-30000:]
                    )
                reviewed = asyncio.run(swe_env.deployment.collect_patch(root, base))
                (directory / "review-checkout.patch").write_text(
                    reviewed, encoding="utf-8", newline="\n"
                )
                # Includes untracked files/build artifacts: flag conservatively,
                # without mistaking this for a benchmark failure or an edit gate.
                outcome["review"]["checkout_changed"] = reviewed != patch
                if reviewed != patch:
                    outcome["review"]["feedback"] += (
                        "\nRunner note: review checkout changed during validation; inspect "
                        "review-checkout.patch for source changes versus generated artifacts. "
                        "Only the original coder patch is eligible for grading."
                    )
                save(directory / "review.json", outcome["review"])
            metrics["stage"] = "completed"
            return outcome
        except BaseException as exc:
            metrics["error_type"] = type(exc).__name__
            raise
        finally:
            if agent is not None:
                stats = agent.model.stats.model_dump()
                metrics.update(
                    api_calls=stats.get("api_calls", 0), cost_usd=stats.get("instance_cost", 0)
                )
                if usage is not None:
                    metrics["usage"] = usage.summary(metrics["api_calls"])
            try:
                if graph_started:
                    try:
                        metrics["graph_activity"] = graphify.collect(swe_env, directory)
                    except (OSError, RuntimeError, ValueError) as exc:
                        metrics["graph_artifact_error"] = str(exc)
                # close even if startup partially failed; never start the next
                # role until the previous container has been stopped.
                try:
                    with elapsed(metrics, "cleanup_seconds"):
                        swe_env.close()
                except Exception as exc:
                    metrics["cleanup_error_type"] = type(exc).__name__
                    if "error_type" not in metrics:
                        metrics.update(stage="cleanup", error_type=type(exc).__name__)
                        raise
            finally:
                metrics["container_started"] = started
                metrics["total_seconds"] = time.perf_counter() - began
                api.remove_file_handler(log_id)
                save(directory / "metrics.json", metrics)

    def save_metrics(self, output, exit_status):
        directory = output / "swe-agent"
        steps, calls, usage = [], [], []
        for stage_dir in sorted(directory.glob("round-*")):
            for name, rows in (("steps", steps), ("model_calls", calls), ("usage", usage)):
                path = stage_dir / f"{name}.jsonl"
                if path.exists():
                    for line in path.read_text("utf-8").splitlines():
                        if line.strip():
                            rows.append({"stage": stage_dir.name, **json.loads(line)})
        for name, rows in (("steps", steps), ("model_calls", calls), ("usage", usage)):
            (directory / f"{name}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
        complete = all(s.get("accounting_complete", True) for s in self.stages)
        api_calls = sum(s.get("api_calls", 0) for s in self.stages)
        summary = usage_summary(usage, api_calls)
        if not complete:
            summary["complete"] = False
            for key in ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens"):
                summary[f"reported_{key}"] = summary[key]
                summary[key] = None
        phase_metrics = {}
        for role, phase in PHASES.items():
            role_steps = [r for r in steps if r.get("role") == role]
            role_stages = [s for s in self.stages if s["role"] == role]
            phase_metrics[phase] = {
                "role": role,
                "steps": len(role_steps),
                "turns": len(role_stages),
                "model_attempts": sum(r.get("model_attempts", 0) for r in role_steps),
                "accounting_complete": all(r.get("accounting_complete", True) for r in role_steps),
                **{
                    k: total(role_steps, k)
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
        metrics = {
            "stage": "completed"
            if exit_status != "error"
            else next(
                (s.get("stage") for s in reversed(self.stages) if s.get("error_type")), "workflow"
            ),
            "workflow": "planner-coder-reviewer-v1",
            "phase_source": "executing_agent_role",
            "exit_status": exit_status,
            "roles": self.stages,
            "phase_metrics": phase_metrics,
            "planning_enabled": True,
            "graph_enabled": True,
            "api_calls": api_calls,
            "model_attempts": self.budget.attempts,
            "usage": summary,
            "accounting_complete": complete,
            "cost_usd": self.budget.cost,
            "budget_usd": self.config.max_cost,
            "budget_overshoot_usd": max(0, self.budget.cost - self.config.max_cost),
            "model": self.config.model,
            "reasoning_effort": self.config.reasoning_effort,
            "graph_activity": {
                k: sum(s.get("graph_activity", {}).get(k, 0) for s in self.stages)
                for k in (
                    "query_calls",
                    "refresh_calls",
                    "failed_commands",
                    "query_seconds",
                    "refresh_seconds",
                )
            },
            **{
                k: sum(s.get(k, 0) for s in self.stages)
                for k in (
                    "runtime_setup_seconds",
                    "tool_setup_seconds",
                    "graph_setup_seconds",
                    "cleanup_seconds",
                    "agent_loop_seconds",
                    "agent_overhead_seconds",
                    "unpriced_model_attempts",
                )
            },
            **{f"{phase}_seconds": phase_metrics[phase]["seconds"] for phase in PHASES.values()},
        }
        save(output / "agent_metrics.json", metrics)

    def run(self, problem, env, output_dir, *, reviewer_start=None):
        if not isinstance(env, DockerEnvironment):
            raise TypeError("The workflow requires a DockerEnvironment.")
        directory = output_dir / "swe-agent"
        directory.mkdir(exist_ok=reviewer_start is not None)
        root = env.checked("git rev-parse --show-toplevel").strip()
        base = env.checked("git rev-parse HEAD").strip()
        (directory / "version.txt").write_text(
            self.api.get_agent_commit_hash() + "\n", encoding="utf-8"
        )
        patch, plan, feedback = "", "Investigate the original issue and make a working plan.", []
        if reviewer_start is not None:
            patch, plan, stages, attempts, cost = reviewer_start
            self.stages = list(stages)
            self.budget.attempts, self.budget.cost = attempts, cost
            (directory / "model.patch").write_bytes(patch.encode("utf-8"))
            (directory / "plan.md").write_text(plan, encoding="utf-8")
        iteration, exit_status = 0, "error"
        try:
            while not self.budget.exhausted:
                iteration += 1
                for role in PHASES:
                    if reviewer_start is not None and iteration == 1 and role != "reviewer":
                        continue
                    if self.budget.exhausted:
                        break
                    stage_dir = (
                        directory / f"round-{iteration:03d}-{list(PHASES).index(role) + 1}-{role}"
                    )
                    outcome = self.run_stage(
                        role, iteration, problem, env, stage_dir, root, base, patch, plan, feedback
                    )
                    patch, plan = outcome["patch"], outcome["plan"]
                    if role == "reviewer":
                        feedback.append({"iteration": iteration, **outcome["review"]})
                        append_json(directory / "feedback.jsonl", feedback[-1])
                    (directory / "plan.md").write_text(plan, encoding="utf-8")
                    (directory / "model.patch").write_text(patch, encoding="utf-8", newline="\n")
                    self.save_metrics(output_dir, "running")
                if feedback and feedback[-1]["decision"] == "ready":
                    exit_status = "submitted (review_ready)"
                    break
            else:
                exit_status = "submitted (shared_budget)"
            if exit_status == "error":
                exit_status = "submitted (shared_budget)"
            # Transfer only the coder snapshot, even if the reviewer changed its copy.
            if patch.strip():
                env.copy_in(directory / "model.patch", "/tmp/workflow-candidate.patch")
                env.checked(
                    f"cd {shlex.quote(root)} && git apply --binary /tmp/workflow-candidate.patch"
                )
            return AgentResult(exit_status, self.budget.attempts, self.budget.cost)
        except BaseException:
            exit_status = "error"
            raise
        finally:
            self.save_metrics(output_dir, exit_status)


def create_agent(config: AgentConfig):
    if config.planning or config.config_file:
        raise ValueError(
            "This fixed workflow has its own role prompts; omit --planning and --agent-config."
        )
    if config.model.startswith("openai/") and not os.environ.get("OPENAI_API_KEY", "").strip():
        raise ValueError("Set OPENAI_API_KEY in the terminal where you run the evaluator.")
    return Workflow(config, _load_swe())
