"""Summarize existing run artifacts; never start a model, Docker, or grading."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def legacy_mini_usage(path, expected):
    from agent_eval.agents.swe_observe import usage_summary

    rows = []
    for message in read(path / "trajectory.json").get("messages", []):
        response = message.get("extra", {}).get("response")
        if not isinstance(response, dict) or not isinstance(response.get("usage"), dict):
            continue
        usage = response["usage"]
        rows.append(
            {
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "cached_input_tokens": (usage.get("prompt_tokens_details") or {}).get(
                    "cached_tokens"
                ),
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens"
                ),
            }
        )
    return usage_summary(rows, expected)


def summarize(paths: list[Path], *, include_steps: bool = False) -> dict:
    runs = []
    groups = defaultdict(list)
    for path in dict.fromkeys(p.resolve() for p in paths):
        selection = read(path / "selection.json")
        result = read(path / "result.json")
        if not selection or not result:
            raise ValueError(f"{path} is not a completed evaluation (selection/result missing).")
        config = selection["config"]
        metrics = read(path / "metrics.json")
        agent = metrics.get("agent", read(path / "agent_metrics.json"))
        legacy = read(path / "agent.json")
        usage = agent.get("usage", {})
        if selection["agent"] == "mini" and not usage and legacy.get("steps"):
            usage = legacy_mini_usage(path, legacy["steps"])
        phases = agent.get("phase_metrics") or {}
        steps_count = (
            sum(v["steps"] for v in phases.values())
            if phases and all("steps" in v for v in phases.values())
            else agent.get("step_count")
        )
        is_private = selection.get("dataset") == "private-refactor-8"
        row = {
            "run": str(path),
            "dataset": selection.get("dataset"),
            "revision": selection.get("revision"),
            "base_commit": selection.get("base_commit"),
            "task_sha256": selection.get("task_sha256"),
            "calibration": selection.get("calibration"),
            "recovered_from": selection.get("recovered_from"),
            "recovery_action": selection.get("recovery_action"),
            "source_run_seconds": metrics.get("source_run_seconds"),
            "recovery_seconds": metrics.get("recovery_seconds"),
            "instance_id": selection["instance_id"],
            "agent": selection["agent"],
            "model": config["model"],
            "reasoning_effort": config.get("reasoning_effort", "unspecified"),
            "protocol": selection.get("protocol", "legacy"),
            "planning_enabled": config.get("planning", False)
            or selection["agent"] == "swe-agent-workflow",
            "workflow": agent.get("workflow"),
            "roles": agent.get("roles"),
            "api_calls": agent.get("api_calls", legacy.get("steps")),
            "step_count": steps_count,
            "model_attempts": agent.get("model_attempts"),
            "status": result["status"],
            "exit_status": agent.get("exit_status", legacy.get("exit_status")),
            "error_stage": (result.get("stage") or metrics.get("stage") or agent.get("stage"))
            if result["status"] == "error"
            else None,
            "planning_seconds": agent.get("planning_seconds"),
            "coding_seconds": agent.get("coding_seconds"),
            "review_seconds": agent.get("review_seconds"),
            "agent_loop_seconds": agent.get("agent_loop_seconds"),
            "agent_overhead_seconds": agent.get("agent_overhead_seconds"),
            "phase_metrics": agent.get("phase_metrics"),
            "phase_source": agent.get("phase_source"),
            "accounting_complete": agent.get("accounting_complete"),
            "unpriced_model_attempts": agent.get("unpriced_model_attempts"),
            "runtime_setup_seconds": agent.get("runtime_setup_seconds"),
            "tool_setup_seconds": agent.get("tool_setup_seconds"),
            "plan_setup_seconds": agent.get("plan_setup_seconds", 0 if agent else None),
            "graph_setup_seconds": agent.get("graph_setup_seconds", 0 if agent else None),
            "reference_grading_seconds": metrics.get("reference_grading_seconds"),
            "candidate_grading_seconds": metrics.get("candidate_grading_seconds"),
            "total_seconds": metrics.get("total_seconds"),
            "image_setup_seconds": metrics.get("image_setup_seconds"),
            "solving_seconds": metrics.get("solving_seconds"),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "cached_input_tokens": usage.get("cached_input_tokens"),
            "reasoning_tokens": usage.get("reasoning_tokens"),
            "cost_usd": agent.get("cost_usd", legacy.get("cost")),
            "recorded_cost_usd": agent.get("cost_usd", legacy.get("cost")),
            "budget_overshoot_usd": agent.get("budget_overshoot_usd"),
            "graph_query_calls": agent.get("graph_activity", {}).get("query_calls"),
            "graph_refresh_calls": agent.get("graph_activity", {}).get("refresh_calls"),
            "graph_command_errors": agent.get("graph_activity", {}).get("failed_commands"),
            "reference_status": (result.get("reference") or {}).get("status"),
            "candidate_status": (result.get("candidate") or {}).get("status"),
            "test_counts": (result.get("candidate") or {}).get("tests"),
            "checks": (result.get("candidate") or {}).get("checks") if is_private else None,
        }
        if agent.get("accounting_complete") is False:
            row["cost_usd"] = None
        if include_steps:
            steps = path / ("mini" if selection["agent"] == "mini" else "swe-agent") / "steps.jsonl"
            row["steps"] = (
                [json.loads(line) for line in steps.read_text("utf-8").splitlines() if line.strip()]
                if steps.exists()
                else None
            )
        runs.append(row)
        key = (row["agent"], row["protocol"], json.dumps(config, sort_keys=True))
        groups[key].append(row)
    summary = []
    for (arm, protocol, config), rows in groups.items():
        counts = {
            status: sum(r["status"] == status for r in rows)
            for status in ("passed", "failed", "error", "invalid_reference")
        }
        valid_attempts = counts["passed"] + counts["failed"] + counts["error"]
        graded = counts["passed"] + counts["failed"]
        summary.append(
            {
                "agent": arm,
                "protocol": protocol,
                "config": json.loads(config),
                "runs": len(rows),
                "tasks": sorted({r["instance_id"] for r in rows}),
                **counts,
                "resolved_rate_all_valid_attempts": counts["passed"] / valid_attempts
                if valid_attempts
                else None,
                "pass_rate_graded_only": counts["passed"] / graded if graded else None,
            }
        )
    private = any(r["dataset"] == "private-refactor-8" for r in runs)
    return {
        "grading": (
            "Private task controls, native checks and structural acceptance probes; "
            "ProMax runs use published grading scripts."
            if private
            else "Published ProMax scripts via this runner; not a leaderboard submission."
        ),
        "cost_basis": "SWE-agent/LiteLLM estimates, not a provider invoice. Unknown usage/cost is null.",
        "matched_task_sets": len({tuple(s["tasks"]) for s in summary}) <= 1,
        "groups": summary,
        "runs": runs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Completed run directories")
    parser.add_argument(
        "--steps", action="store_true", help="Include per-step time, usage and cost."
    )
    args = parser.parse_args(argv)
    try:
        print(json.dumps(summarize(args.runs, include_steps=args.steps), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
