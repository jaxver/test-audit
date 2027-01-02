"""Shared git subprocess helpers for static validators (stdlib-only)."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from tools.validators.failure_format import ToolError

GIT_TIMEOUT_S = 60
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def run_git(root: Path, *args: str, check: bool = True) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToolError(f"git {' '.join(args)} failed: {exc}") from exc
    if check and proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise ToolError(f"git {' '.join(args)} failed: {detail}")
    return proc.stdout


def git_ok(root: Path, *args: str) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToolError(f"git {' '.join(args)} failed: {exc}") from exc
    return proc.returncode == 0


def repo_root(start: Path | None = None) -> Path:
    anchor = start or Path(__file__).resolve().parents[2]
    out = run_git(anchor, "rev-parse", "--show-toplevel").strip()
    if not out:
        raise ToolError(f"cannot determine git top-level from {anchor}")
    return Path(out)


def tracked_files(root: Path, *pathspecs: str) -> list[str]:
    args = ["ls-files", "-z"]
    if pathspecs:
        args.extend(["--", *pathspecs])
    out = run_git(root, *args)
    return [entry for entry in out.split("\0") if entry]


def default_base_ref(root: Path) -> str:
    for candidate in ("origin/main", "main"):
        if git_ok(root, "rev-parse", "-q", "--verify", f"{candidate}^{{commit}}"):
            head = "MERGE_HEAD" if git_ok(root, "rev-parse", "-q", "--verify", "MERGE_HEAD") else "HEAD"
            base = run_git(root, "merge-base", head, candidate, check=False).strip()
            if base:
                return base
    raise ToolError("cannot resolve default base ref (tried origin/main and main); pass --base or --range")


def changed_lines(root: Path, path: Path, base: str) -> set[int]:
    rel = path.relative_to(root).as_posix() if path.is_absolute() else path.as_posix()
    out = run_git(root, "diff", "-U0", "--no-color", base, "--", rel)
    lines: set[int] = set()
    for match in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", out, re.MULTILINE):
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        lines.update(range(start, start + count))
    return lines


@dataclass(frozen=True)
class CommitInfo:
    sha: str
    subject: str
    body: str
    files: tuple[str, ...]


def load_commits(root: Path, revision_range: str) -> list[CommitInfo]:
    shas = run_git(root, "rev-list", "--no-merges", "--reverse", revision_range).split()
    commits: list[CommitInfo] = []
    for sha in shas:
        raw = run_git(root, "log", "-1", "--format=%s%x00%b", sha)
        subject, _, body = raw.partition("\x00")
        files = tuple(
            line
            for line in run_git(root, "diff-tree", "--root", "--no-commit-id", "--name-only", "-r", "--no-renames", sha).splitlines()
            if line.strip()
        )
        commits.append(CommitInfo(sha=sha, subject=subject.strip(), body=body, files=files))
    return commits
