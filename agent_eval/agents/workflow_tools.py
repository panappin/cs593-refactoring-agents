"""Small, fixed planner/reviewer tools, copied into their disposable containers.

Compatible with the task's Python 3.8+. Planner tools never execute source code
or accept a shell command. Resolved paths must stay inside the source checkout.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

REMOTE = Path("/opt/agent-eval-workflow")


def source_path(root, value):
    root = root.resolve()
    candidate = (root / value).resolve()
    if os.path.commonpath([str(root), str(candidate)]) != str(root):
        raise ValueError("Path must stay inside the repository (including symlink targets).")
    if ".git" in candidate.relative_to(root).parts:
        raise ValueError("Read the current source, not repository internals.")
    return candidate


def read_source(root, path, start, end):
    target = source_path(root, path)
    first = max(1, int(start))
    last = min(int(end), first + 199)
    if not target.is_file() or target.stat().st_size > 2_000_000:
        raise ValueError("Choose a regular source file under 2 MB.")
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(
        f"{i}: {lines[i - 1][:2000]}" for i in range(first, min(last, len(lines)) + 1)
    )[:30000]


def list_source(root, path):
    target = source_path(root, path)
    return "\n".join(
        sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir() if p.name != ".git")[
            :200
        ]
    )


def search_source(root, pattern, path):
    target = source_path(root, path)
    if not pattern:
        raise ValueError("Supply a literal search string.")
    # Argument vector, fixed git operation; source paths never become shell code.
    names = (
        subprocess.check_output(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ],
            timeout=30,
        )
        .decode("utf-8", errors="replace")
        .split("\0")
    )
    matches = []
    for name in dict.fromkeys(names):
        if not name:
            continue
        try:
            candidate = source_path(root, name)
            if candidate != target and target not in candidate.parents:
                continue
            if not candidate.is_file() or candidate.stat().st_size > 2_000_000:
                continue
            content = candidate.read_text(encoding="utf-8")
        except (ValueError, OSError):
            continue
        for number, line in enumerate(content.splitlines(), 1):
            if pattern.lower() in line.lower() or pattern.lower() in name.lower():
                matches.append(f"{name}:{number}: {line[:500]}")
                if len(matches) >= 100:
                    return "\n".join(matches) + "\n[100 matches; narrow the search]"
                if pattern.lower() in name.lower():
                    break
    return "\n".join(matches) or "No matches."


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    config = json.loads((REMOTE / "context.json").read_text(encoding="utf-8"))
    root = Path(config["root"]).resolve()
    action = args.pop(0)
    if action == "state":
        Path("/root/state.json").write_text(
            json.dumps({"working_dir": str(root)}), encoding="utf-8"
        )
    elif action in ("read_source", "list_source", "search_source"):
        print(globals()[action](root, *args))
    elif action == "write_plan" and config["role"] == "planner":
        (REMOTE / "plan.md").write_text(args[0], encoding="utf-8")
        print("Working plan saved outside the repository.")
    elif action == "planner_submit" and config["role"] == "planner":
        # No completeness gate: an incomplete plan can still help the coder.
        Path("/root/model.patch").write_text("", encoding="utf-8")
        print("<<SWE_AGENT_SUBMISSION>>")
    elif action == "review_submit" and config["role"] == "reviewer":
        decision, feedback = args
        if decision not in ("ready", "revise"):
            raise ValueError("decision must be ready or revise")
        (REMOTE / "review.json").write_text(
            json.dumps(
                {
                    "decision": decision,
                    "feedback": feedback,
                }
            ),
            encoding="utf-8",
        )
        Path("/root/model.patch").write_text("", encoding="utf-8")
        print("<<SWE_AGENT_SUBMISSION>>")
    else:
        raise ValueError("Tool unavailable for this role.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        print(f"Tool error: {exc}")
        sys.exit(1)
