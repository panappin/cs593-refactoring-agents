"""Install the evaluated host dependencies into this checkout's active virtual environment."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWE = ROOT / ".vendor" / "SWE-agent"
REV = "3ea751c087f32b16e039a2233dd6eefecef325d5"
URL = "https://github.com/SWE-agent/SWE-agent.git"


def main():
    if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise SystemExit("Activate a CPython 3.12 virtual environment first.")
    if not (SWE / ".git").exists():
        SWE.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "init", str(SWE)], check=True)
    git = ["git", "-C", str(SWE), "-c", "core.autocrlf=false"]
    subprocess.run([*git, "config", "core.longpaths", "true"], check=True)
    # The evaluated configuration needs its source, tools and config directories.
    # Omit the upstream example trajectories, which have exceptionally long paths.
    subprocess.run([*git, "sparse-checkout", "set", "--cone", "sweagent", "config", "tools"], check=True)
    head = subprocess.run([*git, "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    if head.stdout.strip() != REV:
        subprocess.run([*git, "fetch", "--depth=1", URL, REV], check=True)
        subprocess.run([*git, "checkout", "--detach", REV], check=True)
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REV:
        raise SystemExit("SWE-agent checkout did not match the pinned revision.")
    (SWE / "trajectories").mkdir(exist_ok=True)
    if subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"]):
        raise SystemExit("The pinned SWE-agent checkout has local changes.")
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.run([*pip, "setuptools==80.9.0", "wheel==0.45.1"], check=True)
    subprocess.run([*pip, "--no-build-isolation", "-c", str(ROOT / "requirements/constraints.txt"),
                    "mini-swe-agent==2.4.6", "swe-rex==1.4.0", "pytest==9.2.0",
                    "-e", str(SWE), "-e", str(ROOT)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main()
