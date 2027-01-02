#!/usr/bin/env python3
"""Pre-push guard: every `fix:` / `fix(...)` commit touching product code ships with a test.

A test touch is either:
- a changed test path (`tests/`, `ml/**/tests/`, `tools/**/tests/`, `conformance/`, `test_*.py`, `*_test.py`), OR
- a Rust diff in `src/**/*.rs` that adds a `#[test]` attribute (for inline `#[cfg(test)]` unit tests).

A commit trailer ``Test-Exempt: <non-empty reason>`` exempts the commit/range.
Exit codes: 0 pass, 1 violation, 2 tool error.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from tools.validators._git import (
    CommitInfo,
    default_base_ref,
    load_commits,
    repo_root,
    run_git,
)
from tools.validators.failure_format import Failure, ToolError

CHECK = "fix-has-test"
TRAILER_RE = re.compile(r"^Test-Exempt:\s*(\S.*)$", re.MULTILINE)
FIX_PREFIX_RE = re.compile(r"^fix(?:\([^)]*\))?!?:", re.IGNORECASE)
PRODUCT_PREFIXES = ("src/", "ml/", "tools/", ".github/")
PRODUCT_EXACT = frozenset({"testaudit.py"})
NON_CODE_RE = re.compile(r"\.(?:md|json|lock|txt|toml|csv)$|(^|/)(?:README|LICENSE|CONTRIBUTING|SECURITY|PARITY)")
TEST_NAME_RE = re.compile(r"(^|/)(?:test_[^/]*\.py|[^/]*_test\.py)$")
TEST_SEG_RE = re.compile(r"(^|/)(?:tests|conformance)/")
REMEDY = (
    "add a regression test (tests/, ml/**/tests/, tools/**/tests/, conformance/, or an inline Rust #[test]), "
    "or add `Test-Exempt: <reason>` to the commit trailer"
)


def is_test_path(path: str) -> bool:
    return bool(TEST_NAME_RE.search(path) or TEST_SEG_RE.search(path))


def is_product_path(path: str) -> bool:
    if is_test_path(path) or NON_CODE_RE.search(path):
        return False
    return path in PRODUCT_EXACT or path.startswith(PRODUCT_PREFIXES)


def _adds_inline_rust_test(root: Path, sha: str, files: tuple[str, ...]) -> bool:
    rust_src = [f for f in files if f.startswith("src/") and f.endswith(".rs")]
    if not rust_src:
        return False
    parent = run_git(root, "rev-parse", "--verify", "--quiet", f"{sha}^", check=False).strip()
    if not parent:
        return False
    diff = run_git(root, "diff", "-U0", "--no-color", parent, sha, "--", *rust_src)
    return any(line.startswith("+") and not line.startswith("+++") and "#[test]" in line for line in diff.splitlines())


def find_failures(
    commits: list[CommitInfo],
    *,
    root: Path | None = None,
    per_commit: bool = False,
) -> list[Failure]:
    failures: list[Failure] = []
    if per_commit:
        for commit in commits:
            if not FIX_PREFIX_RE.match(commit.subject) or TRAILER_RE.search(commit.body):
                continue
            product = sorted(p for p in commit.files if is_product_path(p))
            if not product:
                continue
            has_test = any(is_test_path(p) for p in commit.files) or (
                root is not None and _adds_inline_rust_test(root, commit.sha, commit.files)
            )
            if not has_test:
                failures.append(
                    Failure(
                        CHECK,
                        product[0],
                        f"{commit.sha[:9]} `{commit.subject}` touches {len(product)} product file(s) with no test",
                        REMEDY,
                    )
                )
        return failures

    if any(TRAILER_RE.search(c.body) for c in commits):
        return []
    union = {p for c in commits for p in c.files}
    product = sorted(p for p in union if is_product_path(p))
    if not product:
        return []
    has_test = any(is_test_path(p) for p in union) or (
        root is not None and any(_adds_inline_rust_test(root, c.sha, c.files) for c in commits)
    )
    if has_test:
        return []
    for commit in commits:
        if FIX_PREFIX_RE.match(commit.subject):
            failures.append(
                Failure(
                    CHECK,
                    product[0],
                    f"{commit.sha[:9]} `{commit.subject}` ships without any test change in the pushed range",
                    REMEDY,
                )
            )
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--range", dest="revision_range", metavar="BASE..HEAD")
    parser.add_argument("--per-commit", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve() if args.root else repo_root()
        rev_range = args.revision_range or f"{default_base_ref(root)}..HEAD"
        commits = load_commits(root, rev_range)
        failures = find_failures(commits, root=root, per_commit=args.per_commit)
    except ToolError as exc:
        print(f"ERROR {CHECK}: {exc}", file=sys.stderr)
        return 2
    for failure in failures:
        print(failure.render())
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
