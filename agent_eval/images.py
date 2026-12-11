"""Prepare only the selected task's images. Build contexts are explicit allowlists."""
import hashlib
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from agent_eval.agents.graphify_tools.graph_tools import REVISION, VERSION
from agent_eval.docker import docker, ensure_image
from agent_eval.manifest import GRAPH, ROOT, asset, safe_member, sha256

SUPPORT = Path(__file__).with_name("agents")


def card_pack(ref, cache):
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / ref["sha256"]
    if target.is_file() and sha256(target) == ref["sha256"]:
        return target
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        print("Downloading the pinned Poker Squares card assets from the private course repository.", flush=True)
        subprocess.run(["gh", "release", "download", ref["release"], "-R", ref["repo"],
                        "--pattern", ref["name"], "--dir", tmp], check=True, timeout=300)
        incoming = Path(tmp) / ref["name"]
        if incoming.stat().st_size != ref["bytes"] or sha256(incoming) != ref["sha256"]:
            raise ValueError("Card asset digest mismatch")
        incoming.replace(target)
    return target


def source_tar(archives, target):
    names = set()
    with tarfile.open(target, "w") as out:
        for path in archives:
            with tarfile.open(path) as src:
                for member in src:
                    if not safe_member(member) or member.name in names:
                        raise ValueError(f"Unexpected snapshot entry: {member.name}")
                    names.add(member.name)
                    out.addfile(member, src.extractfile(member))


def prepare(task, method=None, *, cache=None):
    """method=None prepares the unmodified grading environment, without solver-only tools."""
    cache = Path(cache or ROOT / ".cache")
    env = task["environment"]
    public = task["suite"] == "promax"
    stages = {}
    if public:
        ensure_image(env["image"])
        stages["grader"] = env["image"]
        if method is None:
            return stages
    context_files = {
        "Dockerfile": ROOT / "images" / ("public.Dockerfile" if public else "private.Dockerfile"),
        "install_tools.py": SUPPORT / "install_tools.py",
        "install_ripgrep.py": SUPPORT / "install_ripgrep.py",
        "container-task.txt": ROOT / "requirements/container-task.txt",
        "container-graph.txt": ROOT / "requirements/container-graph.txt",
    }
    args = {"GRAPH_REV": REVISION, "GRAPH_VERSION": VERSION}
    archives = []
    if public:
        args.update(BASE_IMAGE=env["image"], BASE_COMMIT=task["base_commit"])
        target = "checkout" if method == "mini" else "runtime"
    else:
        target = "task"
        args.update(PROJECT_KIND=env["project_kind"])
        archives.append(asset(env["snapshot"]))
    fingerprint = hashlib.sha256()
    for value in [*sorted(args.items()), env.get("snapshot"), env.get("card_art")]:
        fingerprint.update(str(value).encode())
    for file in context_files.values():
        fingerprint.update(file.read_bytes())
    tag = "cs593/refactor:" + fingerprint.hexdigest()[:24]
    wanted = {"task": target}
    if method in GRAPH:
        wanted["graph"] = "graph"
    with tempfile.TemporaryDirectory(prefix="cs593-image-") as tmp:
        context = Path(tmp)
        for role, stage in wanted.items():
            image = tag + "-" + stage
            if docker("image", "inspect", image, check=False).returncode:
                if not (context / "Dockerfile").exists():
                    for filename, path in context_files.items():
                        shutil.copyfile(path, context / filename)
                    if not public:
                        if "card_art" in env:
                            archives.append(card_pack(env["card_art"], cache / "assets"))
                        source_tar(archives, context / "source.tar")
                print(f"Building {task['instance_id']} image ({stage})", flush=True)
                command = ["docker", "build", "--platform", "linux/amd64", "--progress=plain",
                           "--target", stage, "--tag", image]
                for key, value in args.items():
                    command.extend(["--build-arg", f"{key}={value}"])
                subprocess.run([*command, str(context)], check=True, timeout=2400)
            stages[role] = docker("image", "inspect", "--format", "{{.Id}}", image).stdout.strip()
    if not public:
        stages["grader"] = stages["task"]
    return stages
