#!/usr/bin/env python3
"""Static gate-integrity validator for `.github/workflows/*.yml` (stdlib-only).

Checks each workflow file for patterns that silently turn validation failures into green checks:
- ``paths-single-star``: ``paths:`` / ``paths-ignore:`` item using `*` without `**`.
- ``continue-on-error-validation``: ``continue-on-error: true`` on a validation/test/lint step.
- ``or-true-validation``: ``|| true`` on a validation/test/lint command line.
- ``skip-exit-zero``: shell line printing skip/skipping and exiting 0.
- ``pipe-exit-mask``: pipeline into `tee` or `true` without `pipefail` enabled.
- ``always-validation``: ``if: always()`` on a validation/test/lint step.
- ``uses-floating-branch``: external `uses:` pinned to `@main`/`@master` or missing `@ref`.
- ``duplicate-test-run``: repeated `pytest` invocation in the same job.

Exit codes: 0 pass, 1 violation, 2 tool error.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from tools.validators._git import repo_root
from tools.validators.failure_format import Failure, ToolError, emit, zero_scan_failure

CHECK = "workflow-gates"

VALIDATION_HINT = re.compile(r"valid|check|gate|guard|lint|verify|audit|test|conformance|clippy|ruff|reuse", re.IGNORECASE)
FILTER_KEY = re.compile(r"^(\s*)(paths|paths-ignore):\s*(&[\w-]+\s*)?$")
PATTERN_ITEM = re.compile(r"""^\s*-\s*['"]?(?P<pat>[^'"\s#]+)['"]?\s*$""")
CONTINUE_TRUE = re.compile(r"continue-on-error:\s*true\b")
OR_TRUE = re.compile(r"\|\|\s*true\b")
SKIP_EXIT_ZERO = re.compile(r"(skip|skipping).*exit\s+0\b", re.IGNORECASE)
PIPE_MASK = re.compile(r"(?<!\|)\|(?!\|)\s*(tee|true)(\s|$)")
ALWAYS_IF = re.compile(r"if:\s*(?:\$\{\{\s*)?always\(\)")
JOB_KEY = re.compile(r"^  ([A-Za-z0-9_][\w-]*):\s*$")
STEP_NAME = re.compile(r"^\s*-?\s*name:\s*(.*)$")
USES_LINE = re.compile(r"^\s*(?:-\s*)?uses:\s*['\"]?(?P<ref>[^\s'\"#]+)")
FLOATING_REF = re.compile(r"^(?:main|master|head|latest)$", re.IGNORECASE)
PYTEST_CALL = re.compile(r"(?:\bpython3?\s+-m\s+pytest|\bpytest)\b.*$")
PYTEST_OUTPUT_ARG = re.compile(r"--(?:basetemp|junitxml)(?:=|\s+)(?:\"[^\"]*\"|'[^']*'|\S+)")

REMEDY = {
    "paths-single-star": "use ** in path filters (e.g. src/** instead of src/*) so nested edits trigger the gate",
    "continue-on-error-validation": "remove continue-on-error: true from validation steps so failures fail the job",
    "or-true-validation": "remove '|| true' so the validation command's exit status fails the step",
    "skip-exit-zero": "fail when a prerequisite is missing instead of printing skip and exiting 0",
    "pipe-exit-mask": "enable 'set -o pipefail' before piping validation output to tee/true",
    "always-validation": "drop if: always() from validation steps so upstream failures are not masked",
    "uses-floating-branch": "pin external GitHub Actions to a version tag (e.g. @v7) or full 40-hex commit SHA",
    "duplicate-test-run": "remove the duplicate pytest invocation or scope it to a distinct test target/marker",
}


@dataclass(frozen=True)
class Finding:
    rule_id: str
    path: str
    line: int
    text: str


def _window_name(lines: list[str], index: int) -> str:
    for back in range(index, max(-1, index - 7), -1):
        match = STEP_NAME.match(lines[back])
        if match:
            return match.group(1)
    return ""


def _count_jobs(lines: list[str]) -> int:
    count = 0
    in_jobs = False
    for line in lines:
        if line.startswith("jobs:"):
            in_jobs = True
        elif line.strip() and not line.startswith(" "):
            in_jobs = False
        elif in_jobs and JOB_KEY.match(line):
            count += 1
    return count


def _duplicate_pytest_lines(lines: list[str]) -> list[int]:
    seen: set[tuple[str, str]] = set()
    repeats: list[int] = []
    job = ""
    in_jobs = False
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith("jobs:"):
            in_jobs = True
        elif line.strip() and not line.startswith(" "):
            in_jobs = False
        elif in_jobs and (m := JOB_KEY.match(line)):
            job = m.group(1)
        call = PYTEST_CALL.search(line) if in_jobs and not line.lstrip().startswith("#") else None
        if not call:
            idx += 1
            continue
        pieces = [call.group(0)]
        last = idx
        while pieces[-1].rstrip().endswith("\\") and last + 1 < len(lines):
            pieces[-1] = pieces[-1].rstrip()[:-1]
            last += 1
            pieces.append(lines[last].strip())
        raw_cmd = re.sub(r"\s*\|.*$", "", " ".join(pieces))
        normalized = " ".join(PYTEST_OUTPUT_ARG.sub(" ", raw_cmd).split())
        if (job, normalized) in seen:
            repeats.append(idx)
        seen.add((job, normalized))
        idx = last + 1
    return repeats


def scan_workflow(text: str, rel_path: str) -> tuple[int, list[Finding]]:
    lines = text.splitlines()
    jobs = _count_jobs(lines)
    has_pipefail = "pipefail" in text
    findings: list[Finding] = []

    def add(rule_id: str, index: int) -> None:
        findings.append(Finding(rule_id=rule_id, path=rel_path, line=index + 1, text=lines[index].strip()))

    filter_indent: int | None = None
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        if filter_indent is not None:
            if not line.strip():
                pass
            elif len(line) - len(stripped) > filter_indent and (pm := PATTERN_ITEM.match(line)):
                pat = pm.group("pat")
                if "*" in pat and "**" not in pat:
                    add("paths-single-star", index)
            elif len(line) - len(stripped) <= filter_indent:
                filter_indent = None
        if fm := FILTER_KEY.match(line):
            filter_indent = len(fm.group(1))

        name = _window_name(lines, index)
        is_validation = bool(VALIDATION_HINT.search(name)) or bool(VALIDATION_HINT.search(line))
        if CONTINUE_TRUE.search(line) and is_validation:
            add("continue-on-error-validation", index)
        if OR_TRUE.search(line) and is_validation:
            add("or-true-validation", index)
        if SKIP_EXIT_ZERO.search(line):
            add("skip-exit-zero", index)
        if PIPE_MASK.search(line) and not has_pipefail:
            add("pipe-exit-mask", index)
        if ALWAYS_IF.search(line) and is_validation:
            add("always-validation", index)

        if um := USES_LINE.match(line):
            ref = um.group("ref")
            if not ref.startswith("./"):
                if "@" not in ref or FLOATING_REF.match(ref.rsplit("@", 1)[-1]):
                    add("uses-floating-branch", index)

    for dup_idx in _duplicate_pytest_lines(lines):
        add("duplicate-test-run", dup_idx)

    return jobs, findings


def run(workflows_dir: Path) -> int:
    if not workflows_dir.is_dir():
        return emit(CHECK, 0, [zero_scan_failure(CHECK, ".github/workflows", "restore .github/workflows directory")])
    files = sorted([*workflows_dir.glob("*.yml"), *workflows_dir.glob("*.yaml")])
    total_jobs = 0
    failures: list[Failure] = []
    for wf in files:
        rel_path = f".github/workflows/{wf.name}"
        jobs, found = scan_workflow(wf.read_text(encoding="utf-8"), rel_path)
        total_jobs += jobs
        for item in found:
            failures.append(
                Failure(
                    check_id=CHECK,
                    path=item.path,
                    line=item.line,
                    message=f"{item.rule_id}: {item.text}",
                    remedy=REMEDY[item.rule_id],
                )
            )
    if total_jobs == 0:
        failures.append(zero_scan_failure(CHECK, ".github/workflows", "restore CI workflow jobs; zero jobs scanned"))
    return emit(CHECK, total_jobs, failures)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workflows", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        wf_dir = args.workflows or (repo_root() / ".github" / "workflows")
        return run(wf_dir)
    except (ToolError, OSError) as exc:
        print(f"ERROR {CHECK}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
