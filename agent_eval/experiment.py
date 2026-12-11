"""Run a solver with the original issue, then grade its saved patch in fresh containers."""
import importlib
import json
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from agent_eval import images, promax, refactor
from agent_eval.docker import DockerEnvironment
from agent_eval.manifest import ROOT, asset
from agent_eval.metrics import elapsed, save
from agent_eval.test_counts import counts

FACTORIES = {
    "mini": ("mini", "mini", "create_agent"),
    "standard": ("swe-agent", "swe_agent", "create_agent"),
    "graphify": ("swe-agent-graphify", "swe_agent", "create_graphify_agent"),
    "graphify-plan": ("swe-agent-graphify", "swe_agent", "create_graphify_agent"),
    "role-split": ("swe-agent-workflow", "swe_workflow", "create_agent"),
}


def load_agent(method, config):
    _, module, factory = FACTORIES[method]
    return getattr(importlib.import_module("agent_eval.agents." + module), factory)(config)


def patch_bytes(path):
    # Blob content can include CRLF inside a diff hunk.
    return path.read_bytes().decode("utf-8")


def grade(task, path, prepared, metrics, grade_dir):
    image = prepared["grader"]
    if task["suite"] == "promax":
        refs = task["grading"]["assets"]
        script = patch_bytes(asset(refs["evaluate.sh"]))
        row = {"image_name": image, "working_dir": task["environment"]["working_dir"],
               "base_commit": task["base_commit"]}
        def check(patch, name):
            return promax.grade_patch(row, patch, script, grade_dir / name,
                                      timeout=task["grading"]["timeout_seconds"])
        with elapsed(metrics, "reference_grading_seconds"):
            reference = check(patch_bytes(asset(refs["reference.patch"])), "reference")
        if reference["status"] != "passed":
            return {"status": "invalid_reference", "passed": None, "reference": reference, "candidate": None}
        with elapsed(metrics, "candidate_grading_seconds"):
            candidate = check(patch_bytes(path / "model.patch"), "candidate")
        log = grade_dir / "candidate/test.log"
        candidate["tests"] = counts(log.read_text(encoding="utf-8")) if log.is_file() else None
    else:
        if "reference_grading_seconds" not in metrics:
            with elapsed(metrics, "reference_grading_seconds"):
                refactor.calibrate(task, {"task": image}, ROOT / ".cache/calibration")
        reference = {"status": "calibrated"}
        with elapsed(metrics, "candidate_grading_seconds"):
            candidate = refactor.run_checks(task, {"task": image}, grade_dir / "candidate",
                                            mode="candidate", patch=path / "model.patch",
                                            timeout=task["grading"]["timeout_seconds"])
        reported = [c["tests"] for c in candidate["checks"] if c.get("tests")]
        candidate["tests"] = ({k: sum(c.get(k, 0) for c in reported) for k in reported[0]}
                              if reported else None)
        if candidate["status"] in {"timeout", "apply_failed"}:
            return {"status": "error", "passed": None, "reference": reference, "candidate": candidate}
    passed = candidate["status"] == "passed"
    return {"status": "passed" if passed else "failed", "passed": passed,
            "reference": reference, "candidate": candidate}


def grade_attempt(task, path, prepared, metrics):
    # Keep each regrade's logs and the previous completed result on an interruption.
    base = path / "grading"
    base.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="attempt-", dir=base))
    result = grade(task, path, prepared, metrics, directory)
    result.update(instance_id=task["instance_id"], grading_dir=directory.relative_to(path).as_posix())
    save(directory / "result.json", result)
    save(path / "result.json", result)
    return result


def run(task, method, config, path):
    path.mkdir(parents=True, exist_ok=False)
    selected = {k: task[k] for k in ("instance_id", "repo", "base_commit", "dataset", "revision")}
    selected.update(method=method, agent=FACTORIES[method][0], config=asdict(config),
                    protocol=task["grading"]["protocol"])
    save(path / "selection.json", selected)
    (path / "problem.txt").write_bytes(task["problem_statement"].encode())
    metrics = {"stage": "image_setup"}
    started = time.perf_counter()
    try:
        with elapsed(metrics, "image_setup_seconds"):
            prepared = images.prepare(task, method)
        if task["suite"] == "private":
            metrics["stage"] = "calibration"
            with elapsed(metrics, "reference_grading_seconds"):
                refactor.calibrate(task, {"task": prepared["grader"]}, ROOT / ".cache/calibration")
        metrics["stage"] = "solving"
        agent = load_agent(method, config)
        with elapsed(metrics, "solving_seconds"), DockerEnvironment(
            prepared["task"], task["environment"]["working_dir"], offline_solver=True,
            graph_image=prepared.get("graph"),
        ) as env:
            base = env.checked("git rev-parse HEAD").strip()
            if task["suite"] == "promax" and base != task["base_commit"]:
                raise ValueError("Solver checkout does not match the task base")
            selected["checkout_commit"] = base
            save(path / "selection.json", selected)
            try:
                outcome = agent.run(task["problem_statement"], env, path)
            finally:
                (path / "model.patch").write_bytes(env.patch(base).encode())
        save(path / "agent.json", asdict(outcome))
        metrics["stage"] = "grading"
        result = grade_attempt(task, path, prepared, metrics)
        metrics["stage"] = "completed"
        return result
    except Exception as exc:
        save(path / "result.json", {"instance_id": task["instance_id"], "status": "error",
             "passed": None, "stage": metrics["stage"], "error_type": type(exc).__name__})
        raise
    finally:
        metrics["total_seconds"] = time.perf_counter() - started
        save(path / "metrics.json", metrics)


def regrade(path, tasks):
    selection = json.loads((path / "selection.json").read_bytes())
    task = tasks[selection["instance_id"]]
    if selection["base_commit"] != task["base_commit"] or selection["revision"] != task["revision"]:
        raise ValueError("Stored run and manifest revisions differ")
    if not (path / "model.patch").is_file():
        raise ValueError("Run has no saved model.patch")
    metrics = {}
    prepared = images.prepare(task)
    result = grade_attempt(task, path, prepared, metrics)
    save(path / result["grading_dir"] / "metrics.json", metrics)
    return result
