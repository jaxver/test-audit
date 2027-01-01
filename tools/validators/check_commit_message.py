#!/usr/bin/env python3
"""Commit-msg hook: enforce Conventional Commits subject lines.

Exempts git-generated Merge and Revert subjects.
Exit codes: 0 pass, 1 violation, 2 usage/IO error.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ALLOWED_TYPES = "build|chore|ci|docs|feat|fix|perf|refactor|revert|style|test"
SUBJECT_RE = re.compile(rf"^(?P<type>{ALLOWED_TYPES})(?:\((?P<scope>[a-z0-9./_-]+)\))?(?P<bang>!)?: .+")
MAX_SUBJECT_LEN = 100


def validate_subject(subject: str) -> str | None:
    line = subject.strip()
    if line.startswith(("Merge ", "Revert ")):
        return None
    if not SUBJECT_RE.match(line):
        return (
            f"commit subject not Conventional Commits: {line!r}; "
            f"expected <type>(<scope>)?: <summary> with type in ({ALLOWED_TYPES.replace('|', ', ')})"
        )
    if len(line) > MAX_SUBJECT_LEN:
        return f"commit subject longer than {MAX_SUBJECT_LEN} chars ({len(line)}): {line!r}"
    return None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: check_commit_message.py <commit-msg-file>", file=sys.stderr)
        return 2
    try:
        lines = Path(args[0]).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        print(f"ERROR commit-msg: {exc}", file=sys.stderr)
        return 2
    subject = lines[0] if lines else ""
    problem = validate_subject(subject)
    if problem:
        print(f"FAIL commit-msg - {problem}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
