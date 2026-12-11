# CS593 refactoring-agent experiment

Run five coding-agent configurations on the 16 tasks in the course report. The matched comparison contains eight SWE-Bench ProMax tasks and eight course refactoring tasks. Each of the 80 recorded runs used `openai/gpt-5.6-luna`, medium reasoning effort, a $3 budget and a 50-call limit per method and task. The split workflow shares those limits across its roles.

| Method | What the solver receives | Resolved |
| --- | --- | ---: |
| `mini` | Mini-SWE-agent 2.4.6 with its shell loop | 8/16 |
| `standard` | SWE-agent 1.1.0 with its normal edit, navigation and submission tools | 11/16 |
| `graphify` | The standard agent plus a repository graph, lookups, paths, queries and explicit refresh | 10/16 |
| `graphify-plan` | The graph agent and a persistent, revisable refactoring plan in the same conversation | 14/16 |
| `role-split` | A read-only Graphify planner, a fresh coding agent and a reviewer that runs ordinary tests and returns feedback | 11/16 |

The single-session planning skill specifies design, invariants, affected consumers, ordered changes and validation. The plan lives outside the submitted checkout. The split planner receives the issue, current plan and accumulated review notes. The coder can edit and run tests with the normal tools. The reviewer can request another round, and only the coder's patch advances. The runner records setup, planning, coding, review and grading times when available. See the [prompts](agent_eval/agents/prompts), [planning skill](agent_eval/agents/skills/issue-plan/SKILL.md) and [Graphify integration](agent_eval/agents/graphify_tools).

## Install from the private repository

You need 64-bit CPython **3.12**, Git, GitHub CLI (`gh`) signed in to an account with read access to this private repository, and Docker configured to run **Linux/amd64** containers. On Windows, use Docker Desktop with its Linux backend. On Linux, you can use Docker Engine. On Apple Silicon, enable amd64 emulation in Docker Desktop. You need internet access to install dependencies and download uncached images or assets.

Each container defaults to 4 CPUs and 12 GiB. Leave headroom for Docker and overlapping containers. On smaller hosts, set `PROMAX_DOCKER_CPUS` and `PROMAX_DOCKER_MEMORY` in your shell. Pull and build one selected task at a time. You only need your OpenAI API key for live inference.

```shell
gh auth login
gh repo clone panappin/cs593-refactoring-agents
cd cs593-refactoring-agents
```

**Windows PowerShell**. Use the virtual environment interpreter directly. These commands also work when PowerShell blocks activation scripts.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe scripts/install.py
.\.venv\Scripts\python.exe -m agent_eval verify
.\.venv\Scripts\python.exe -m agent_eval list-tasks
.\.venv\Scripts\python.exe -m pytest -q
```

**Linux and macOS**. Activate the virtual environment before the remaining commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python scripts/install.py
python -m agent_eval verify
python -m agent_eval list-tasks
python -m pytest -q
```

The installer checks out the exact upstream SWE-agent commit under `.vendor/` so its configuration, tool bundles and history processor are available. It installs the host runtime and tests with the versions in [the constraints file](requirements/constraints.txt). Run from this editable checkout. The manifest, sources, grading assets and recorded results live alongside the package.

## Run one task

Before you start a live run, enter your OpenAI API key in the terminal where you'll run the agent. In PowerShell, use this hidden prompt.

```powershell
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'OpenAI API key' -AsSecureString)).Password
```

In Bash, use this hidden prompt.

```bash
read -rsp 'OpenAI API key: ' OPENAI_API_KEY
echo
export OPENAI_API_KEY
```

The examples below use `python` from the activated environment. In PowerShell substitute `.\.venv\Scripts\python.exe` for `python`.

```shell
python -m agent_eval prepare --task stanfordnlp__dspy-9047 --method graphify-plan
python -m agent_eval run --task stanfordnlp__dspy-9047 --method graphify-plan --output runs/dspy-plan --live
python -m agent_eval report runs/dspy-plan
```

`prepare` is optional. A live run automatically prepares and caches the required images, runs the solver, saves the patch, and grades it in separate containers. Select any ID printed by `list-tasks`. Use a new output directory for each attempt.

**All five methods on one task** run sequentially, each with its own budget.

```shell
python -m agent_eval run --task stanfordnlp__dspy-9047 --methods all --output runs/dspy-all --live
python -m agent_eval report runs/dspy-all
```

Override settings with `--model openai/<model-id>`, `--reasoning-effort low|medium|high`, `--max-cost <USD>` and `--max-steps <count>`. Choose a model your API key can access. The runner checks your budget between model calls, so the final call can overshoot. When you run all five methods, you authorize a separate budget for each one.

**Regrade a saved submission** with Docker, using the same task revision. You can pass a single run directory or the parent directory of a five-method run.

```shell
python -m agent_eval evaluate --run runs/dspy-plan
python -m agent_eval report runs/dspy-plan
```

Regrading uses the saved `model.patch` without model calls or an API key. Each grading attempt keeps its own logs. `result.json` points to the latest completed grading attempt. `metrics.json` retains the original run timings and regrades record their own grading times. `report` reads saved files and needs neither Docker nor a key. For per-step model usage, add `--steps` to `report`. A graded failure returns exit code 1. Setup or solver errors are recorded separately from graded patch failures.

## Tasks, images and grading

The [task manifest](tasks/manifest.json) contains each issue or specification, repository, base revision, working directory, image or snapshot identity, and grading configuration. All solver containers have networking disabled and receive a checkout and tool bundles. The host does not mount the submission repository, pass the provider key into Docker, or supply the coding agent with grading outputs. Each grade uses a fresh container.

- **ProMax.** The eight published issues and grading scripts are frozen at dataset revision `b6f4fd65a18c0875ee410b1dcc32246c099ec03b`. Docker pulls the Linux/amd64 image by registry digest. A solver-only layer retains the pinned base as a one-commit shallow checkout and removes benchmark logs and Git remotes. Runtime and Graphify tools are installed at build time so the solver can operate offline. The grader uses the original benchmark image, applies the reference patch and runs the published script. If it passes, an independent container evaluates the candidate. An invalid reference is recorded separately. [Pinned dataset](https://huggingface.co/datasets/swe-bench-promax/SWE-Bench-ProMax/tree/b6f4fd65a18c0875ee410b1dcc32246c099ec03b)
- **Course refactoring tasks.** Five source snapshots cover eight tasks. They were exported from the previously prepared experiment images. The trading tasks contain only the sanitized detector and broker subsets. The other snapshots retain the code, dependency inputs and ordinary tests needed for their tasks. Deployment evidence, hosting configuration and unrelated historical artifacts were omitted. All 52 original Poker Squares card images are required by its UI tests. Their source-only archive downloads on first use from this private repository's `task-assets-v1` release and is SHA-256 checked. No live upstream student repository is needed.
- **Private grading.** A clean base must pass its behavior checks and fail only the structural check. A positive control must pass after going through the same binary patch transfer as a candidate. Calibration is cached by image and grader signature. The candidate is then checked for permitted scope, regression behavior and structural acceptance. A private grader timeout or patch-application error is recorded separately. The run directory holds the checks and logs. [Scope and calibration](agent_eval/refactor.py) · [Grading-only checkers and controls](agent_eval/refactor_assets)
- **Rebuild inputs.** The public and private Dockerfiles use explicit contexts assembled from source and tool installers. The private recipe pins Python and Node base images by digest, uses the project's dependency lockfile where present, and installs SWE-ReX 1.4.0. Graphify is pinned to revision `0d369afe6710eb9dd22366fcca1ee28024083235` (0.9.127). The original installed tool dependency versions are constrained for the task Python. First use needs access to Docker Hub, GitHub and the package registries. Later runs reuse the images. [Docker recipes](images) · [Container constraints](requirements)

## Read the original results

The [per-task records](results/per-task.json) cover all 80 graded submissions and the [aggregate results](results/aggregate.json) include cohort totals and data coverage. Costs are recorded model-side estimates. Missing counters are JSON `null`. Published scripts vary in which test summaries they emit. Some private submissions were regraded, or resumed from saved coder output, after patch-transfer fixes. Their recovery fields are retained. Repeat runs can produce different patches, scores, token counts, costs and timings.
