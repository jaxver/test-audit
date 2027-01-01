#!/usr/bin/env python3
"""Pre-push / diff guard: detect weakened test assertions and loosened timeouts.

Inspects diffs touching Python or Rust test files and reports:
- ``W1``: an assertion replaced in the same hunk by a strictly weaker assertion
  (exact equality > ordering/membership > truthiness/existence).
- ``W2``: net assertion lines deleted in a surviving test file (assertions inside a test
  function deleted whole in the same hunk do not count).
- ``W3``: a timeout/budget/deadline/delay/tolerance/threshold constant raised in the same hunk.

A commit trailer ``Assert-Weakened: <non-empty reason>`` exempts that commit.
Exit codes: 0 pass, 1 violation, 2 tool error.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from tools.validators._git import HUNK_RE, default_base_ref, repo_root, run_git
from tools.validators.failure_format import Failure, ToolError

CHECK = "assert-weakening"
TRAILER_RE = re.compile(r"^Assert-Weakened:\s*(\S.*)$", re.MULTILINE)
TIMEOUT_NAME_RE = re.compile(r"\w*(?:timeout|budget|deadline|delay|tolerance|threshold|max\w*ms)\w*", re.IGNORECASE)
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

PY_ASSERT_RE = re.compile(
    r"^\s*(?:assert\b|self\.assert\w*\(|pytest\.raises\()"
)
RS_ASSERT_RE = re.compile(
    r"^\s*(?:assert_eq!|assert_ne!|assert!|debug_assert_eq!|debug_assert!)\s*\("
)
TEST_HEADER_RE = re.compile(
    r"^\s*(?:async\s+)?def\s+(test_\w+)\s*\(|^\s*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)\s*\("
)

PY_SCORES = (
    (re.compile(r"\bnot hasattr\("), 3),
    (re.compile(r"==|\bassertEqual\b|\bassertAlmostEqual\b|\bis None\b"), 3),
    (re.compile(r"!=|>=|<=|(?<![-=!<>])[<>](?!=)|\bin\b|\bapprox\b|\bassert(?:In|NotIn|NotEqual|Greater|Less|GreaterEqual|LessEqual)\b"), 2),
)
RS_SCORES = (
    (re.compile(r"\bassert_eq!\b|=="), 3),
    (re.compile(r"\bassert_ne!\b|!=|>=|<=|\.contains\("), 2),
    (re.compile(r"\bassert!\b"), 1),
)
REMEDY = "restore the stronger assertion/threshold, or document `Assert-Weakened: <reason>` in the commit trailer"


@dataclass
class Hunk:
    new_start: int = 0
    removed: list[tuple[int, str]] = field(default_factory=list)
    added: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class FileChange:
    path: str
    deleted: bool
    hunks: list[Hunk] = field(default_factory=list)


def is_test_path(path: str) -> bool:
    parts = path.split("/")
    name = parts[-1]
    if path.startswith("conformance/cases/"):
        return False
    if name.endswith(".py"):
        return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py" or "tests" in parts[:-1]
    if name.endswith(".rs"):
        return "tests" in parts[:-1]
    return False


def _is_assertion(path: str, line: str) -> bool:
    if path.endswith(".py"):
        return bool(PY_ASSERT_RE.match(line))
    if path.endswith(".rs"):
        return bool(RS_ASSERT_RE.match(line))
    return False


def _strictness(path: str, line: str) -> int:
    table, default = (PY_SCORES, 1) if path.endswith(".py") else (RS_SCORES, 1)
    for pattern, score in table:
        if pattern.search(line):
            return score
    return default


def parse_diff(diff_text: str) -> list[FileChange]:
    changes: list[FileChange] = []
    current: FileChange | None = None
    hunk: Hunk | None = None
    old_path = ""
    old_line = new_line = 0
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            current, hunk = None, None
        elif hunk is None and line.startswith("--- "):
            old_path = line[4:].strip()
        elif hunk is None and line.startswith("+++ "):
            target = line[4:].strip()
            path = old_path[2:] if target == "/dev/null" else target[2:]
            current = FileChange(path=path, deleted=(target == "/dev/null"))
            changes.append(current)
        elif line.startswith("@@") and current is not None:
            match = HUNK_RE.match(line)
            if match:
                old_line, new_line = int(match.group(1)), int(match.group(3))
                hunk = Hunk(new_start=new_line)
                current.hunks.append(hunk)
        elif hunk is not None and line.startswith("-"):
            hunk.removed.append((old_line, line[1:]))
            old_line += 1
        elif hunk is not None and line.startswith("+"):
            hunk.added.append((new_line, line[1:]))
            new_line += 1
    return changes


def _header_name(text: str) -> str | None:
    match = TEST_HEADER_RE.match(text)
    return (match.group(1) or match.group(2)) if match else None


def _surviving_removals(hunk: Hunk, path: str) -> list[tuple[int, str]]:
    added_names = {name for _, text in hunk.added if (name := _header_name(text))}
    owner_deleted = False
    survivors: list[tuple[int, str]] = []
    for _, text in hunk.removed:
        name = _header_name(text)
        if name is not None:
            owner_deleted = name not in added_names
        if _is_assertion(path, text) and not owner_deleted:
            survivors.append((hunk.new_start, text))
    return survivors


def analyze_changes(changes: list[FileChange], where: str) -> list[Failure]:
    failures: list[Failure] = []
    for change in changes:
        if not is_test_path(change.path):
            continue
        # W1: weakened assertion in same hunk
        for hunk in change.hunks:
            removed = [text for _, text in hunk.removed if _is_assertion(change.path, text)]
            added = [(line_no, text) for line_no, text in hunk.added if _is_assertion(change.path, text)]
            for old_text, (line_no, new_text) in zip(removed, added):
                old_s, new_s = _strictness(change.path, old_text), _strictness(change.path, new_text)
                if new_s < old_s:
                    failures.append(
                        Failure(
                            CHECK,
                            change.path,
                            f"W1: assertion weakened ({old_s} -> {new_s}) ({where}): {new_text.strip()}",
                            REMEDY,
                            line=line_no,
                        )
                    )

            # W3: raised timeout/threshold constant
            for _, old_text in hunk.removed:
                old_names = {m.lower() for m in TIMEOUT_NAME_RE.findall(old_text)}
                old_num = NUMBER_RE.search(old_text)
                if not old_names or not old_num:
                    continue
                old_val = float(old_num.group())
                for line_no, new_text in hunk.added:
                    new_num = NUMBER_RE.search(new_text)
                    new_names = {m.lower() for m in TIMEOUT_NAME_RE.findall(new_text)}
                    if new_num and float(new_num.group()) > old_val and (old_names & new_names):
                        failures.append(
                            Failure(
                                CHECK,
                                change.path,
                                f"W3: timeout/threshold raised ({old_val:g} -> {float(new_num.group()):g}) ({where}): {new_text.strip()}",
                                REMEDY,
                                line=line_no,
                            )
                        )

        # W2: net assertion deletions in surviving test file
        if not change.deleted:
            removed_surv = [item for hunk in change.hunks for item in _surviving_removals(hunk, change.path)]
            added_all = [text for hunk in change.hunks for _, text in hunk.added if _is_assertion(change.path, text)]
            if len(removed_surv) > len(added_all):
                failures.append(
                    Failure(
                        CHECK,
                        change.path,
                        f"W2: removed {len(removed_surv)} assertion(s) and added {len(added_all)} ({where})",
                        REMEDY,
                        line=removed_surv[0][0],
                    )
                )
    return failures


def check_range(root: Path, revision_range: str) -> list[Failure]:
    failures: list[Failure] = []
    shas = run_git(root, "rev-list", "--no-merges", "--reverse", revision_range).split()
    for sha in shas:
        body = run_git(root, "log", "-1", "--format=%b", sha)
        if TRAILER_RE.search(body):
            continue
        parent = run_git(root, "rev-parse", "--verify", "--quiet", f"{sha}^", check=False).strip()
        if not parent:
            continue
        diff = run_git(root, "diff", "-U0", "--no-color", parent, sha)
        failures.extend(analyze_changes(parse_diff(diff), sha[:9]))
    return failures


def check_staged(root: Path) -> list[Failure]:
    diff = run_git(root, "diff", "--cached", "-U0", "--no-color")
    return analyze_changes(parse_diff(diff), "staged")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--range", dest="revision_range", metavar="BASE..HEAD")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve() if args.root else repo_root()
        if args.staged:
            failures = check_staged(root)
        else:
            rev_range = args.revision_range or f"{default_base_ref(root)}..HEAD"
            failures = check_range(root, rev_range)
    except ToolError as exc:
        print(f"ERROR {CHECK}: {exc}", file=sys.stderr)
        return 2
    for failure in failures:
        print(failure.render())
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
