"""Frozen experiment tasks and content integrity checks. Loading uses only the standard library."""
import hashlib
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tasks" / "manifest.json"
METHODS = ("mini", "standard", "graphify", "graphify-plan", "role-split")
GRAPH = frozenset(("graphify", "graphify-plan", "role-split"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset(ref):
    path = (ROOT / ref["path"]).resolve()
    if not path.is_relative_to(ROOT) or sha256(path) != ref["sha256"]:
        raise ValueError(f"Task asset failed integrity check: {ref['path']}")
    return path


def tasks():
    rows = json.loads(MANIFEST.read_bytes())
    result = {r["instance_id"]: r for r in rows}
    if len(result) != 16 or len(rows) != 16 or sum(r["suite"] == "promax" for r in rows) != 8:
        raise ValueError("Expected the 16 distinct report tasks.")
    return result


def safe_member(member):
    name = PurePosixPath(member.name)
    return (member.isfile() and not name.is_absolute() and ".." not in name.parts
            and ".git" not in name.parts and "\\" not in member.name and ":" not in member.name)


def verify():
    from agent_eval.refactor import native
    rows = tasks()
    checked = set()
    for task in rows.values():
        env, grading = task["environment"], task["grading"]
        if not (task["problem_statement"].strip() and re.fullmatch(r"[0-9a-f]{40}", task["base_commit"])
                and env["platform"] == "linux/amd64" and env["working_dir"] == "/testbed"):
            raise ValueError(f"Invalid task metadata for {task['instance_id']}")
        if task["suite"] == "promax":
            if not re.fullmatch(r"key4127/refactor-dockerhub@sha256:[0-9a-f]{64}", env["image"]):
                raise ValueError("Expected a pinned ProMax image")
            for ref in grading["assets"].values():
                asset(ref)
        else:
            snapshot = asset(env["snapshot"])
            if snapshot not in checked:
                with tarfile.open(snapshot) as archive:
                    members = archive.getmembers()
                    if not members or not all(safe_member(m) for m in members):
                        raise ValueError(f"Unsafe snapshot: {snapshot.name}")
                checked.add(snapshot)
            for field in ("structural_check", "control"):
                if not (ROOT / grading[field]).is_file():
                    raise ValueError(f"Missing {grading[field]}")
            if grading["regressions"] != native(task):
                raise ValueError(f"Grading commands differ for {task['instance_id']}")
    cells = json.loads((ROOT / "results" / "per-task.json").read_bytes())
    expected = {(i, m) for i in rows for m in METHODS}
    if len(cells) != len(expected) or {(r["instance_id"], r["method"]) for r in cells} != expected:
        raise ValueError("Saved comparison differs from task manifest")
    return rows
