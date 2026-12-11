"""Read explicit test-runner summaries. Keep unavailable counts unknown."""

import re


def counts(text):
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
    tap = dict(re.findall(r"^# (pass|fail|skipped|todo|cancelled) (\d+)\s*$", text, re.MULTILINE))
    if "pass" in tap and "fail" in tap:
        return {
            "passed": int(tap["pass"]),
            "failed": int(tap["fail"]),
            "skipped": int(tap.get("skipped", 0)) + int(tap.get("todo", 0)),
            "errors": int(tap.get("cancelled", 0)),
            "deselected": 0,
        }
    # pnpm/vitest prints one Tests line per workspace package.
    vitest = re.findall(
        r"^(?:[^\n]*?\btest[$:] )?\s*Tests\s+(\d+\s+(?:passed|failed|skipped|todo).*)$",
        text,
        re.MULTILINE,
    )
    lines = (
        vitest
        or [
            line
            for line in text.splitlines()
            if re.search(r"\b\d+ (?:passed|failed|skipped|errors?)\b", line)
            and re.search(r"\bin [\d.]+s\b", line)
        ][-1:]
    )
    if lines:
        result = {k: 0 for k in ["passed", "failed", "skipped", "deselected", "errors"]}
        for line in lines:
            for n, field in re.findall(
                r"\b(\d+) (passed|failed|skipped|deselected|errors?|todo)\b", line
            ):
                key = {"error": "errors", "todo": "skipped"}.get(field, field)
                result[key] += int(n)
        return result
    summaries = list(
        re.finditer(r"Ran (\d+) tests? in [^\n]+\n\s*(OK|FAILED)(?: \(([^)]*)\))?", text)
    )
    if summaries:
        match = summaries[-1]
        more = dict(re.findall(r"(\w+)=(\d+)", match[3] or ""))
        skipped, failed, errors = (int(more.get(k, 0)) for k in ("skipped", "failures", "errors"))
        return {
            "passed": int(match[1]) - failed - skipped - errors,
            "failed": failed,
            "skipped": skipped,
            "errors": errors,
            "deselected": 0,
        }
    return None
