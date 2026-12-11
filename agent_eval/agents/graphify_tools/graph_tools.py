"""Container-side Graphify commands. Standalone: no evaluator or task metadata imports."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

STATE = Path("/opt/agent-eval-graphify/state")
REVISION = "0d369afe6710eb9dd22366fcca1ee28024083235"
VERSION = "0.9.127"
LOOKUPS = ("def", "callers", "callees", "importers", "tests", "outline", "vocabulary")
MAX_OUTPUT = 10000


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def local_env() -> dict:
    # No model backend, cross-run config, or credentials in child processes.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("GRAPHIFY_") and not k.endswith(("API_KEY", "API_TOKEN"))
    }
    env.update(
        GRAPHIFY_BACKEND="none",
        HOME=str(STATE / "home"),
        XDG_CONFIG_HOME=str(STATE / "home" / ".config"),
    )
    return env


def snapshot(root: Path) -> str:
    """Hash tracked files and non-ignored new files, including uncommitted edits."""
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        check=True,
        timeout=30,
    )
    digest = hashlib.sha256()
    for raw in sorted(set(result.stdout.split(b"\0")) - {b""}):
        path = root / os.fsdecode(raw)
        digest.update(raw + b"\0")
        if path.is_symlink():
            digest.update(os.fsencode(os.readlink(path)))
        elif path.is_file():
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        elif not path.exists():
            digest.update(b"<deleted>")
    return digest.hexdigest()


def vocabulary(graph: dict) -> list[str]:
    words = set()
    for node in graph.get("nodes", []):
        for word in re.findall(r"[^\W\d_]+", node.get("label", "") or "", re.UNICODE):
            parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+", word) or [word]
            words.update(p.lower() for p in parts if 3 <= len(p) <= 30)
    return sorted(words)


def ripgrep_version() -> str:
    executable = shutil.which("rg")
    if executable is None:
        raise RuntimeError("Ripgrep (rg) is required for Graphify caller cross-checks.")
    result = subprocess.run(
        [executable, "--version"], capture_output=True, text=True, check=True, timeout=10
    )
    lines = result.stdout.splitlines()
    if not lines or not lines[0].startswith("ripgrep "):
        raise RuntimeError("Ripgrep preflight returned an unexpected version response.")
    return lines[0]


def build(root: Path, *, timeout: int) -> dict:
    from importlib.metadata import version

    if version("graphifyy") != VERSION:
        raise RuntimeError(f"Expected graphifyy {VERSION} from {REVISION}.")
    root = root.resolve()
    if STATE.resolve().is_relative_to(root):
        raise ValueError("Graph artifacts must be outside the checkout.")
    rg_version = ripgrep_version()
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "home").mkdir(exist_ok=True)
    before = snapshot(root)
    build_dir = STATE / f"build-{time.time_ns()}"
    build_dir.mkdir()
    command = [
        sys.executable,
        "-m",
        "graphify",
        "extract",
        str(root),
        "--code-only",
        "--out",
        str(build_dir),
        "--exclude",
        ".git",
        "--exclude",
        ".venv",
        "--exclude",
        "venv",
        "--exclude",
        "node_modules",
        "--exclude",
        "graphify-out",
    ]
    started = time.perf_counter()
    with (build_dir / "build.log").open("wb") as log:
        completed = subprocess.run(
            command,
            cwd=STATE,
            env=local_env(),
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    if completed.returncode:
        raise RuntimeError(f"Graph build failed; see {build_dir / 'build.log'}.")
    graph_path = build_dir / "graphify-out" / "graph.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    if not graph.get("nodes"):
        raise RuntimeError("Graphify produced an empty graph.")
    if snapshot(root) != before:
        raise RuntimeError("Checkout changed during graph building; graph was not activated.")
    write_json(build_dir / "vocabulary.json", vocabulary(graph))
    manifest = {
        "source_root": str(root),
        "source_digest": before,
        "graph_path": str(graph_path),
        "graph_revision": hashlib.sha256(graph_path.read_bytes()).hexdigest(),
        "graphify_revision": REVISION,
        "graphify_version": VERSION,
        "ripgrep_version": rg_version,
        "schema_version": graph.get("graph", {}).get("schema_version"),
        "nodes": len(graph["nodes"]),
        "edges": len(graph.get("links", graph.get("edges", []))),
        "build_seconds": time.perf_counter() - started,
        "input_tokens": 0,
        "output_tokens": 0,
        "model_cost_usd": 0,
    }
    write_json(build_dir / "manifest.json", manifest)
    write_json(STATE / "manifest.json", manifest)
    return manifest


def query(command: str, arguments: list[str]) -> tuple[int, str, dict]:
    manifest = json.loads((STATE / "manifest.json").read_text(encoding="utf-8"))
    root = Path(manifest["source_root"])
    current = snapshot(root)
    context = {
        "graph_revision": manifest["graph_revision"],
        "source_digest": manifest["source_digest"],
        "stale": current != manifest["source_digest"],
    }
    if command == "graph_refresh":
        updated = build(root, timeout=100)
        context.update(
            graph_revision=updated["graph_revision"],
            source_digest=updated["source_digest"],
            stale=False,
        )
        return 0, json.dumps(updated), context
    graph_path = Path(manifest["graph_path"])
    if any(value.startswith("-") for value in arguments):
        raise ValueError("Graph targets must be names, not command-line flags.")
    words = json.loads((graph_path.parent.parent / "vocabulary.json").read_text())
    if command == "graph_lookup" and arguments[0] == "vocabulary":
        candidates = arguments[1].lower().split()
        matches = [
            word for word in words if any(term in word or word in term for term in candidates)
        ]
        return 0, json.dumps(matches[:150]), context
    if command == "graph_lookup":
        cli_args = arguments
    elif command == "graph_path":
        cli_args = ["chain", *arguments]
    else:
        terms = arguments[0].lower().split()
        if not 1 <= len(terms) <= 12 or not set(terms).issubset(words):
            raise ValueError("Select 1-12 exact tokens returned by graph_lookup vocabulary.")
        cli_args = ["query", " ".join(terms), "--budget", "1800", "--depth", "2"]
    completed = subprocess.run(
        [sys.executable, "-m", "graphify", *cli_args, "--graph", str(graph_path)],
        cwd=STATE,
        env=local_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    output = completed.stdout + completed.stderr
    # Upstream returns success even when its mandatory text cross-check fails.
    # Surface that as a tool failure, not evidence of no callers.
    if (
        command == "graph_lookup"
        and arguments[0] == "callers"
        and "rg cross-check skipped" in output
    ):
        return 1, output + "\nCaller cross-check unavailable; inspect source directly.", context
    return completed.returncode, output, context


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("build")
    init.add_argument("root", type=Path)
    lookup = sub.add_parser("graph_lookup")
    lookup.add_argument("operation", choices=LOOKUPS)
    lookup.add_argument("target")
    sub.add_parser("graph_query").add_argument("terms")
    path = sub.add_parser("graph_path")
    path.add_argument("source")
    path.add_argument("target")
    sub.add_parser("graph_refresh")
    args = parser.parse_args(argv)
    values = [str(v) for k, v in vars(args).items() if k != "command"]
    started = time.perf_counter()
    context = {}
    try:
        if args.command == "build":
            context = build(args.root, timeout=600)
            code, output = 0, json.dumps(context)
        else:
            code, output, context = query(args.command, values)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        code, output = 1, f"{type(exc).__name__}: {exc}"
    truncated = len(output) > MAX_OUTPUT
    displayed = output[:MAX_OUTPUT] + ("\n[Truncated: narrow the query.]" if truncated else "")
    record = {
        "command": args.command,
        "arguments": values,
        **context,
        "seconds": time.perf_counter() - started,
        "returncode": code,
        "output": displayed,
        "truncated": truncated,
    }
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "queries.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")
    print(json.dumps({k: v for k, v in context.items() if k != "graph_path"}))
    print(displayed)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
