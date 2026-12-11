"""One mutable plan, outside the repository; no gates, extra agents or model calls."""

import hashlib
import json
import re
import time
from pathlib import Path

REMOTE = "/opt/agent-eval-plan"
PLAN_PATH = f"{REMOTE}/plan.md"
SKILL = Path(__file__).with_name("skills") / "issue-plan" / "SKILL.md"
PHASES = ("planning", "coding", "review", "unclassified")
INITIAL_PLAN = """Phase: planning
Current step: Explore the original issue and relevant repository behavior

## Current design
Trace the issue's production workflow toward the reported symptom. Note inspected
files/symbols and assumptions, including where the path uses or bypasses helpers.

## Target design
To establish from the original issue.

## Invariants
To identify.

## Impact analysis
Definitions, callers, indirect consumers and independent behavior paths to inspect.

## Ordered changes
To determine after initial exploration.

## Validation
Discover relevant existing tests, their normal invocation and reasons for skips.
Run the selected scope without fail-fast options; collect all failures/errors.
Record blocked tests and run other relevant collectable tests before drawing conclusions.

## Updates and completion review
Record changes to the approach, actual checks and remaining gaps here.
"""


def configure(settings: dict) -> None:
    settings["templates"]["system_template"] += "\n\n" + SKILL.read_text("utf-8")


class Plan:
    def __init__(self, env, directory: Path, issue: str):
        self.env = env
        self.directory = directory / "plan"
        self.issue = issue
        self.text = INITIAL_PLAN
        self.phase = "planning"
        self.current_step = "Explore the original issue and relevant repository behavior"
        self.revision = 0
        self.digest = None
        self.read_error = None
        self.started = time.perf_counter()

    def prepare(self):
        self.directory.mkdir()
        (self.directory / "revisions").mkdir()
        self.env.execute_command(f"mkdir -p {REMOTE}", check=True)
        self.env.write_file(PLAN_PATH, INITIAL_PLAN)
        self.env.write_file(f"{REMOTE}/issue.txt", self.issue)
        (self.directory / "issue.txt").write_text(self.issue, encoding="utf-8")
        self._save()

    def _save(self):
        digest = hashlib.sha256(self.text.encode()).hexdigest()
        if digest == self.digest:
            return
        self.digest = digest
        self.revision += 1
        (self.directory / "revisions" / f"{self.revision:03d}.md").write_text(
            self.text, encoding="utf-8"
        )
        (self.directory / "plan.md").write_text(self.text, encoding="utf-8")
        # Save the first agent-written draft, even while still exploring. Waiting
        # for a coding label can accidentally capture an already-edited plan.
        initial = self.directory / "initial_plan.md"
        if self.revision > 1 and not initial.exists():
            initial.write_text(self.text, encoding="utf-8")
        with (self.directory / "revisions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "revision": self.revision,
                        "sha256": digest,
                        "phase": self.phase,
                        "current_step": self.current_step,
                        "elapsed_seconds": time.perf_counter() - self.started,
                    }
                )
                + "\n"
            )

    def refresh(self):
        try:
            content = self.env.read_file(PLAN_PATH, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - optional context must survive runtime read errors
            # Plan readability must not become a new early-exit condition.
            self.read_error = type(exc).__name__
            self.phase = "unclassified"
            return
        self.read_error = None
        self.text = content
        phase = re.search(r"^Phase:\s*(\w+)\s*$", content, re.MULTILINE | re.IGNORECASE)
        label = re.search(r"^Current step:[ \t]*(.*)$", content, re.MULTILINE | re.IGNORECASE)
        value = phase.group(1).lower() if phase else "unclassified"
        self.phase = value if value in PHASES else "unclassified"
        self.current_step = label.group(1).strip() if label else "Unspecified"
        self._save()

    def inject(self, messages: list[dict], agent: str):
        self.refresh()
        # Retry histories may already contain the previous injected snapshot.
        # Replace only our own message, preserving normal tool-call/result pairs.
        messages[:] = [m for m in messages if m.get("message_type") != "plan_context"]
        note = (
            f"Plan read failed ({self.read_error}); last saved text follows. Continue working "
            f"and restore {PLAN_PATH} when practical.\n"
            if self.read_error
            else ""
        )
        messages.append(
            {
                "role": "user",
                "agent": agent,
                "message_type": "plan_context",
                "content": (
                    f"Original issue (unchanged):\n<original_issue>\n{self.issue}\n</original_issue>\n\n"
                    f"{note}Current working plan at {PLAN_PATH} (revision {self.revision}):\n"
                    f"<working_plan>\n{self.text}\n</working_plan>\n"
                    "Use the plan as working context; revise it when the evidence changes."
                ),
            }
        )
