"""Course experiment CLI. Only an explicit live run constructs a model."""
import argparse
import json
import math
import os
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from agent_eval import experiment, images
from agent_eval.contracts import AgentConfig
from agent_eval.manifest import METHODS, ROOT, tasks, verify
from agent_eval.report import summarize


def run_dirs(path):
    if (path / "selection.json").is_file():
        return [path]
    found = [path / m for m in METHODS if (path / m / "selection.json").is_file()]
    if not found:
        raise ValueError(f"No experiment runs in {path}")
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list-tasks")
    sub.add_parser("verify", help="Validate the packaged assets and matched results offline")
    table = tasks()
    prep = sub.add_parser("prepare", help="Prepare one task's cached images without inference")
    prep.add_argument("--task", choices=table, required=True)
    prep.add_argument("--method", choices=METHODS, default="standard")
    run = sub.add_parser("run")
    run.add_argument("--task", choices=table, required=True)
    arms = run.add_mutually_exclusive_group(required=True)
    arms.add_argument("--method", choices=METHODS)
    arms.add_argument("--methods", choices=["all"])
    run.add_argument("--live", action="store_true")
    run.add_argument("--model", default="openai/gpt-5.6-luna")
    run.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="medium")
    run.add_argument("--max-cost", type=float, default=3.0)
    run.add_argument("--max-steps", type=int, default=50)
    run.add_argument("--output", type=Path, help="New output directory")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--run", required=True, type=Path)
    report = sub.add_parser("report")
    report.add_argument("directory", type=Path)
    report.add_argument("--steps", action="store_true", help="Include saved per-step usage and timing")
    args = parser.parse_args(argv)
    if args.command == "list-tasks":
        for task in table.values():
            print(task["instance_id"], task["suite"], task["repo"], sep="\t")
        return 0
    if args.command == "verify":
        print(f"Verified {len(verify())} tasks, five methods and 80 recorded grades.")
        return 0
    if args.command == "report":
        print(json.dumps(summarize(run_dirs(args.directory), include_steps=args.steps), indent=2))
        return 0
    if args.command == "evaluate":
        results = [experiment.regrade(p, table) for p in run_dirs(args.run)]
        print(json.dumps(results, indent=2))
        return 0 if all(r["status"] == "passed" for r in results) else 1
    task = table[args.task]
    if args.command == "prepare":
        print(json.dumps(images.prepare(task, args.method), indent=2))
        return 0
    if not args.live:
        parser.error("A run requires --live to authorize model calls.")
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        parser.error("Set OPENAI_API_KEY in this terminal before a live run.")
    if args.max_steps <= 0 or not math.isfinite(args.max_cost) or args.max_cost <= 0:
        parser.error("The cost and step limits must be positive and finite.")
    output = args.output or ROOT / "runs" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S-%fZ")
    if output.exists():
        parser.error("Choose a new output directory to preserve previous runs.")
    if args.methods:
        output.mkdir(parents=True)
    config = AgentConfig(model=args.model, max_steps=args.max_steps, max_cost=args.max_cost,
                         reasoning_effort=args.reasoning_effort)
    statuses = {}
    for method in METHODS if args.methods else (args.method,):
        directory = output / method if args.methods else output
        print(f"{method} artifacts: {directory}", flush=True)
        try:
            result = experiment.run(task, method, replace(config, planning=method == "graphify-plan"),
                                    directory)
            statuses[method] = result["status"]
        except Exception as exc:
            # Frameworks define their own exception types. Keep independent methods running.
            print(f"{method} error: {exc}", file=sys.stderr)
            statuses[method] = "error"
    print(json.dumps(statuses, indent=2))
    return 0 if all(s == "passed" for s in statuses.values()) else 1
