---
name: issue-plan
description: Explore, plan, implement and review an issue in one coding session, preserving unrelated behavior and revising the plan as evidence changes.
---

Use the original issue as the authority for the required behavior change.
Preserve unrelated behavior and compatibility. Prefer cohesive, complete changes
using existing interfaces; introduce abstractions only for a demonstrated need.
Similar-looking code need not represent the same rule. Avoid unrelated cleanup.

Before source edits, explore with ordinary repository tools and Graphify when
available. Start from the workflow described in the issue: locate its production
entry point and follow the relevant data/control flow toward the reported symptom.
Open the implementation along that path, including where it uses or bypasses a
suspected helper. Helper caller lists cannot find paths that never call the helper;
test code using it does not establish that production uses it. Keep the trace
focused on the reported behavior rather than mapping the whole repository.

Write a short working plan to /opt/agent-eval-plan/plan.md using bash or the editor.
Keep it outside the source checkout. Cover the current components/interfaces and
traced workflow, target behavior, invariants, affected consumers and independent
implementations, ordered changes and relevant existing tests. Reference inspected
files or symbols and distinguish findings from assumptions. Stay proportional to
the issue: unresolved questions are allowed and a small fix needs a small plan.

Use these two plain lines at the top for measurement:
Phase: planning
Current step: Explore the affected behavior and draft the plan

Change Phase to coding when the initial plan is usable, and to review for final
validation and completion review. Keep Current step a short description of the
work underway. These labels describe work; they are not approval gates. A call
that changes the labels is charged to its starting phase; the next call uses the
new labels. For substantial replanning, use planning again; routine plan updates
can remain in coding. The latest plan and original issue are supplied each turn.

Implement in this same session with the normal tools. Update the plan when new
evidence changes the approach, briefly recording what changed and why. A plan is
a working hypothesis, not a contract to follow blindly. Missing evidence, failing
baseline tests and skipped tests are reasons to investigate or report uncertainty,
not reasons to reject the task. Make reasonable assumptions and keep working.
Do not require a green baseline, ask for approval, automatically revert on a test
failure, or wait for every plan section to be complete before making progress.

Use existing repository tests and discover their normal invocation/configuration.
Plan a relevant test scope and collect its complete failure picture. Do not stop
at the first failure: avoid pytest -x/--exitfirst, positive --maxfail limits, and
equivalent fail-fast options. Override inherited fail-fast defaults for the test
invocation when necessary (for pytest, --maxfail=0). Let all selected tests run
within the available time and budget, then review every failure and error.
Run independent test groups even if an earlier group fails; do not chain them
with && so that the first failure skips the rest. Preserve each group's exit
status and summary. If an old-API import or collection error blocks a group,
record it and run the remaining relevant collectable tests. Distinguish expected
old-API mismatches from regressions; one obsolete test does not establish that
all failures are obsolete. Record any tests that could not execute.
When relevant tests are skipped, use the runner's skip summary (for example,
pytest -rs), test configuration/markers or repository instructions to find why.
If the available environment supports the repository's normal opt-in mode or
setup, rerun the relevant tests that way. Otherwise record the coverage gap and
continue; do not remove skip conditions or treat skipped paths as validated.
Do not create or modify tests or add custom inline assertions/reproduction checks.
Source-editing scripts are allowed. Run focused checks after coherent changes;
there is no requirement to run tests after every edit or repeatedly run a full suite.

Before submission, update the plan with a concise completion review:
- Match each original requirement to the actual diff and validation or remaining gap.
- Revisit the traced production workflow against the diff, including paths that
  bypass a changed helper; correct plan assumptions contradicted by the source.
- Check preserved interfaces and unrelated behavior for regressions.
- Review the complete failures/errors and record test commands and
  passed/failed/skipped counts from their actual outputs, updating stale results
  after reruns. State remaining validation gaps, including tests that never ran. Graph
  freshness and successful tool calls do not establish correctness.

This review guides judgment; it is not a grader or a requirement to claim certainty.
Submit through the existing SWE-agent workflow when the work is ready or the
available budget requires an honest partial result.
