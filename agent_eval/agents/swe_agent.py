"""Full SWE-agent adapter, using its own SWE-ReX deployment and upstream tools.

There is deliberately no ProMax knowledge here. Read the image and checked-out
commit from the supplied Docker environment, solve in SWE-agent's environment,
and transfer the resulting patch back for the caller to collect and grade.
"""

import asyncio
import json
import os
import shlex
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

from agent_eval.contracts import AgentConfig, AgentResult, Environment
from agent_eval.docker import DockerEnvironment
from agent_eval.metrics import elapsed, save

INSTALL_COMMAND = "python scripts/install.py"


def _load_swe() -> SimpleNamespace:
    # Optional imports: mini and dry runs must work without full SWE-agent.
    os.environ.setdefault("SWE_AGENT_LOG_STREAM_LEVEL", "INFO")
    try:
        import yaml
        from sweagent import CONFIG_DIR, get_agent_commit_hash
        from sweagent.agent.agents import DefaultAgent, DefaultAgentConfig
        from sweagent.agent.problem_statement import TextProblemStatement
        from sweagent.environment.repo import PreExistingRepoConfig
        from sweagent.environment.swe_env import SWEEnv
        from sweagent.utils.log import add_file_handler, remove_file_handler

        from agent_eval.agents.swe_observe import observe
        from agent_eval.agents.swe_runtime import LoggedDockerDeployment
        from agent_eval.agents.swe_shell import protect_shell
    except (ImportError, AssertionError) as exc:
        raise RuntimeError(
            f"Full SWE-agent is not installed with its tool/config files. Run {INSTALL_COMMAND} first."
        ) from exc
    return SimpleNamespace(
        CONFIG_DIR=CONFIG_DIR,
        DefaultAgent=DefaultAgent,
        DefaultAgentConfig=DefaultAgentConfig,
        TextProblemStatement=TextProblemStatement,
        PreExistingRepoConfig=PreExistingRepoConfig,
        SWEEnv=SWEEnv,
        DockerDeployment=LoggedDockerDeployment,
        safe_load=yaml.safe_load,
        add_file_handler=add_file_handler,
        remove_file_handler=remove_file_handler,
        get_agent_commit_hash=get_agent_commit_hash,
        observe=observe,
        protect_shell=protect_shell,
    )


def _settings(config: AgentConfig, api: SimpleNamespace, *, graphify: bool = False):
    path = Path(config.config_file) if config.config_file else api.CONFIG_DIR / "default.yaml"
    document = api.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("agent"), dict):
        raise TypeError(f"{path} must contain an 'agent' configuration mapping.")
    settings = document["agent"]
    if settings.get("type", "default") != "default":
        raise ValueError("This adapter supports SWE-agent's default agent, not retry/shell agents.")
    # Keep custom templates; the default comparison uses identical existing-test
    # instructions for both arms. Record custom configs as a separate experiment.
    if not config.config_file:
        prompts = Path(__file__).with_name("prompts")
        settings.setdefault("templates", {})["instance_template"] = (
            prompts / "coding.txt"
        ).read_text(encoding="utf-8")
        settings.setdefault("tools", {}).setdefault("registry_variables", {})[
            "SUBMIT_REVIEW_MESSAGES"
        ] = [(prompts / "review.txt").read_text(encoding="utf-8")]
    # Keep tools and history processors from upstream/custom YAML.
    # The evaluation CLI always controls model and budget, for fair comparisons.
    model = settings.setdefault("model", {})
    model.setdefault("temperature", 1.0)
    model.setdefault("top_p", None)
    model.setdefault("completion_kwargs", {}).setdefault("drop_params", True)
    model["completion_kwargs"].setdefault("timeout", 120)
    model["completion_kwargs"]["reasoning_effort"] = config.reasoning_effort
    # The upstream parser accepts exactly one tool call per response.
    if config.model.startswith("openai/"):
        model["completion_kwargs"]["parallel_tool_calls"] = False
    model.update(
        name=config.model,
        per_instance_call_limit=config.max_steps,
        per_instance_cost_limit=config.max_cost,
        total_cost_limit=0.0,
    )
    settings.setdefault("tools", {})["propagate_env_variables"] = []
    settings["tools"].setdefault("execution_timeout", 120)
    if graphify:
        from agent_eval.agents.graphify import configure

        configure(settings)
    if config.planning:
        from agent_eval.agents.swe_plan import configure

        configure(settings)
    validated = api.DefaultAgentConfig.model_validate(settings)
    api.protect_shell(validated.tools)
    if config.model.startswith("openai/") and validated.tools.use_function_calling:
        # ToolConfig.tools is cached; SWE-agent's deep copies preserve these
        # provider schemas. Keep the native parser and tool execution unchanged.
        # Only these tools have entirely required, flat arguments. The editor
        # has optional arguments whose null handling differs from omission.
        strict_names = {
            "bash",
            "submit",
            "graph_lookup",
            "graph_query",
            "graph_path",
            "graph_refresh",
        }
        for tool in validated.tools.tools:
            function = tool["function"]
            if function["name"] not in strict_names:
                continue
            parameters = function["parameters"]
            properties = parameters.setdefault("properties", {})
            required = parameters.setdefault("required", [])
            if set(required) != set(properties):
                raise ValueError(f"Strict tool {function['name']} must have required arguments.")
            parameters["additionalProperties"] = False
            function["strict"] = True
    return validated


class SWEAgent:
    def __init__(self, config: AgentConfig, api: SimpleNamespace, settings, *, graphify=False):
        self.config = config
        self.api = api
        self.settings = settings
        self.graphify = graphify

    def run(self, problem: str, env: Environment, output_dir: Path) -> AgentResult:
        if not isinstance(env, DockerEnvironment):
            raise TypeError("The full SWE-agent adapter requires a DockerEnvironment.")
        api = self.api
        root = env.checked("git rev-parse --show-toplevel").strip()
        base_commit = env.checked("git rev-parse HEAD").strip()
        memory = os.environ.get("PROMAX_DOCKER_MEMORY", "12g")
        cpus = os.environ.get("PROMAX_DOCKER_CPUS", "4")
        directory = output_dir / "swe-agent"
        directory.mkdir()
        deployment = api.DockerDeployment(
            log_path=directory / "runtime.log",
            image=(env.graph_image if self.graphify and env.offline_solver is True else env.image),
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
                cpus,
                "--user",
                "root",
                "--entrypoint",
                "",
            ],
        )
        # reset=False avoids upstream's git fetch/clean: use the exact local base
        # commit and preserve dependency caches baked into the benchmark image.
        swe_env = api.SWEEnv(
            deployment=deployment,
            repo=api.PreExistingRepoConfig(
                repo_name=root.lstrip("/"), base_commit=base_commit, reset=False
            ),
            post_startup_commands=[
                f"cd {shlex.quote(root)} && git reset --hard {shlex.quote(base_commit)}",
                f"cd {shlex.quote(env.cwd)}",
            ],
        )
        (directory / "config.json").write_text(
            json.dumps(self.settings.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        (directory / "tool_schemas.json").write_text(
            json.dumps(self.settings.tools.tools, indent=2), encoding="utf-8"
        )
        (directory / "version.txt").write_text(api.get_agent_commit_hash() + "\n", encoding="utf-8")
        # INFO includes actions/observations. DEBUG may include runtime auth data.
        log_id = api.add_file_handler(directory / "run.log", level="INFO")
        metrics = {
            "planning_seconds": 0.0,
            "coding_seconds": 0.0,
            "graph_enabled": self.graphify,
            "planning_enabled": self.config.planning,
            "stage": "runtime_setup",
            "model": self.config.model,
            "reasoning_effort": self.config.reasoning_effort,
            "budget_usd": self.config.max_cost,
            "api_calls": 0,
            "cost_usd": 0.0,
            "budget_overshoot_usd": 0.0,
        }
        graph_started = False
        usage = None
        agent = None
        plan = None
        try:
            print(
                "Starting full SWE-agent / SWE-ReX (first startup may install runtime tools)...",
                flush=True,
            )
            with elapsed(metrics, "runtime_setup_seconds"):
                swe_env.start()
            if self.graphify:
                from agent_eval.agents import graphify

                graph_started = True
                metrics["stage"] = "graph_setup"
                with elapsed(metrics, "graph_setup_seconds"):
                    try:
                        metrics["graph"] = graphify.prepare(swe_env, root)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Graphify setup failed: {exc}. See {directory / 'graphify'} for logs."
                        ) from exc
            metrics["stage"] = "agent"
            if self.config.planning:
                from agent_eval.agents.swe_plan import Plan

                plan = Plan(swe_env, directory, problem)
                with elapsed(metrics, "plan_setup_seconds"):
                    plan.prepare()
            agent = api.DefaultAgent.from_config(self.settings)
            options = {"plan": plan} if plan is not None else {}
            with api.observe(agent, directory / "usage.jsonl", metrics, **options) as usage:
                result = agent.run(
                    env=swe_env,
                    problem_statement=api.TextProblemStatement(text=problem, id="agent"),
                    output_dir=directory,
                )
            stats = result.info.get("model_stats", {})
            metrics.update(
                exit_status=result.info.get("exit_status", "unknown"),
                api_calls=stats.get("api_calls", 0),
                cost_usd=stats.get("instance_cost", 0),
                usage=usage.summary(stats.get("api_calls", 0)),
                budget_overshoot_usd=max(0, stats.get("instance_cost", 0) - self.config.max_cost),
            )
            metrics["stage"] = "patch_transfer"
            save(output_dir / "agent_metrics.json", metrics)
            patch = asyncio.run(deployment.collect_patch(root, base_commit))
            patch_path = directory / "model.patch"
            patch_path.write_text(patch, encoding="utf-8", newline="\n")
            if patch.strip():
                env.copy_in(patch_path, "/tmp/swe-agent.patch")
                env.checked(f"cd {shlex.quote(root)} && git apply --binary /tmp/swe-agent.patch")
            metrics["stage"] = "completed"
            return AgentResult(
                result.info.get("exit_status", "unknown"),
                stats.get("api_calls", len(result.trajectory)),
                stats.get("instance_cost", 0.0),
            )
        finally:
            failed = sys.exc_info()[0] is not None
            if failed:
                metrics["error_type"] = sys.exc_info()[0].__name__
                if agent is not None:
                    stats = agent.model.stats.model_dump()
                    metrics.update(
                        api_calls=stats.get("api_calls", 0),
                        cost_usd=stats.get("instance_cost", 0),
                        budget_overshoot_usd=max(
                            0, stats.get("instance_cost", 0) - self.config.max_cost
                        ),
                    )
                    if usage is not None:
                        metrics["usage"] = usage.summary(stats.get("api_calls", 0))
            # Preserve native trajectory on success, model errors and interruption.
            try:
                trajectory = directory / "agent.traj"
                if trajectory.exists():
                    shutil.copyfile(trajectory, output_dir / "trajectory.json")
            except OSError as exc:
                if not failed:
                    failed = True
                    raise
                print(f"Could not copy SWE-agent trajectory: {exc}", flush=True)
            finally:
                try:
                    if graph_started:
                        try:
                            metrics["graph_activity"] = graphify.collect(swe_env, directory)
                        except (OSError, RuntimeError, ValueError) as exc:
                            metrics["graph_artifact_error"] = str(exc)
                            print(f"Could not collect Graphify artifacts: {exc}", flush=True)
                    with elapsed(metrics, "cleanup_seconds"):
                        swe_env.close()
                except Exception as exc:
                    if not failed:
                        metrics.update(stage="cleanup", error_type=type(exc).__name__)
                        raise
                    metrics["cleanup_error_type"] = type(exc).__name__
                    print(f"SWE-agent cleanup also failed: {exc}", flush=True)
                finally:
                    api.remove_file_handler(log_id)
                    save(output_dir / "agent_metrics.json", metrics)


def create_agent(config: AgentConfig) -> SWEAgent:
    return _create(config, graphify=False)


def create_graphify_agent(config: AgentConfig) -> SWEAgent:
    return _create(config, graphify=True)


def _create(config: AgentConfig, *, graphify: bool) -> SWEAgent:
    api = _load_swe()
    if config.model.startswith("openai/") and not os.environ.get("OPENAI_API_KEY", "").strip():
        raise ValueError("Set OPENAI_API_KEY in the terminal where you run the evaluator.")
    return SWEAgent(config, api, _settings(config, api, graphify=graphify), graphify=graphify)
