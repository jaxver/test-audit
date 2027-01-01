#!/usr/bin/env python3
"""Open-source hygiene, hardcoded `/tmp/` default, and secret scanner.

Checks tracked (or `--staged`) text files for:
- ``oss-local-path`` (strict): hardcoded local POSIX, macOS, or Windows user home directory paths
  that break portability or leak operator usernames.
- ``oss-tmp-default`` (ratchet, non-test `.py`/`.rs`): hardcoded `"/tmp/..."` literals in
  production code (use `tempfile.gettempdir()` or explicit CLI/env paths, or mark
  `# tmp-path: exempt <reason>`).
- ``oss-secret`` (strict): hardcoded API keys/secrets/tokens/passwords and PEM private keys
  (placeholder values such as `test`, `fake`, `dummy`, `example`, `fixture` are ignored).
- ``oss-local-denylist`` (strict, opt-in via local untracked file): if
  `TEST_AUDIT_FORBIDDEN_TERMS_FILE` or `.git/info/forbidden-terms.txt` exists, flags any
  tracked file matching a regex line in that local file without ever storing private terms
  inside tracked source code.

Exit codes: 0 pass, 1 violation or stale baseline, 2 tool error.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
from pathlib import Path

from tools.validators._baseline import (
    Key,
    SampleHit,
    compare_baseline,
    load_baseline,
    write_baseline,
)
from tools.validators._git import repo_root, run_git, tracked_files
from tools.validators.failure_format import Failure, ToolError, emit, zero_scan_failure

CHECK = "oss-hygiene"
DEFAULT_BASELINE_REL = "tools/validators/oss_hygiene_baseline.json"
LOCK_IN_CMD = "python3 -m tools.validators.check_oss_hygiene --write-baseline"

_POSIX_HOME = "/" + "home" + "/"
_MACOS_HOME = "/" + "Users" + "/"
LOCAL_PATH_RE = re.compile(
    rf"(?:{_POSIX_HOME}[A-Za-z0-9._-]+/|{_MACOS_HOME}[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\)"
)
TMP_LITERAL_RE = re.compile(r"""(?P<q>["'])/tmp/[^"'\n]+(?P=q)""")
SECRET_NAMES = r"(?:api[_-]?key|secret|password|passwd|credential|token)"
QUOTED_SECRET_RE = re.compile(rf"(?i){SECRET_NAMES}[\"']?\s*[:=]\s*[\"']([A-Za-z0-9_/-]{{16,}})")
UNQUOTED_SECRET_RE = re.compile(r"\b[A-Z][A-Z0-9_]*(?:KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL|TOKEN)=([A-Za-z0-9_/+=-]{16,})")
PEM_HEADER_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
PLACEHOLDER_RE = re.compile(r"(?i)(test|fake|dummy|sample|example|placeholder|redact|changeme|smoke|dev-only|fixture)")

EXEMPT_OSS_RE = re.compile(r"oss-hygiene:\s*exempt\b(?P<reason>.*)")
EXEMPT_TMP_RE = re.compile(r"tmp-path:\s*exempt\b(?P<reason>.*)")

SKIP_PREFIXES = ("conformance/cases/", "models/", "LICENSES/")
SKIP_SUFFIXES = (".lock", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".whl", ".safetensors", ".pt", ".npz")


def _is_test_path(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    name = parts[-1] if parts else ""
    return name.startswith("test_") or name.endswith("_test.py") or "tests" in parts


def _marker_ok(lines: list[str], line_no: int, pattern: re.Pattern[str]) -> str | None:
    for idx in (line_no, line_no - 1):
        if 1 <= idx <= len(lines):
            m = pattern.search(lines[idx - 1])
            if m:
                return "ok" if m.group("reason").strip() else "empty"
    return None


def _is_real_secret(line: str) -> bool:
    if PEM_HEADER_RE.search(line):
        return True
    values = [m.group(1) for pat in (QUOTED_SECRET_RE, UNQUOTED_SECRET_RE) for m in pat.finditer(line)]
    return any(not PLACEHOLDER_RE.search(val) for val in values)


def _load_local_denylist(root: Path) -> list[re.Pattern[str]]:
    candidates: list[Path] = []
    env_path = os.environ.get("TEST_AUDIT_FORBIDDEN_TERMS_FILE")
    if env_path:
        candidates.append(Path(env_path))
    common_dir = run_git(root, "rev-parse", "--git-common-dir", check=False).strip()
    if common_dir:
        cpath = Path(common_dir)
        if not cpath.is_absolute():
            cpath = (root / cpath).resolve()
        candidates.append(cpath / "info" / "forbidden-terms.txt")

    patterns: list[re.Pattern[str]] = []
    for path in candidates:
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            term = raw.strip()
            if not term or term.startswith("#"):
                continue
            try:
                patterns.append(re.compile(term, re.IGNORECASE))
            except re.error as exc:
                raise ToolError(f"invalid regex in {path}: {term!r} ({exc})") from exc
        break
    return patterns


def scan_text(
    text: str,
    rel_path: str,
    *,
    denylist: list[re.Pattern[str]] | None = None,
) -> tuple[list[Failure], list[tuple[str, int, str, str]]]:
    """Return (strict_failures, ratchet_hits[(rule_id, line, message, remedy)])."""
    lines = text.splitlines()
    strict: list[Failure] = []
    ratchet: list[tuple[str, int, str, str]] = []
    check_tmp = rel_path.endswith((".py", ".rs")) and not _is_test_path(rel_path) and rel_path != "tools/validators/check_oss_hygiene.py"
    self_checker = rel_path == "tools/validators/check_oss_hygiene.py"

    in_rust_cfg_test = False
    for line_no, line in enumerate(lines, start=1):
        if rel_path.endswith(".rs") and line.strip() == "#[cfg(test)]":
            in_rust_cfg_test = True
        if not self_checker:
            if LOCAL_PATH_RE.search(line):
                status = _marker_ok(lines, line_no, EXEMPT_OSS_RE)
                if status == "empty":
                    strict.append(
                        Failure(CHECK, rel_path, "oss-empty-exempt-reason: oss-hygiene: exempt has empty reason", "add a reason or remove the hardcoded path", line=line_no)
                    )
                elif status is None:
                    strict.append(
                        Failure(
                            CHECK,
                            rel_path,
                            "oss-local-path: hardcoded machine-specific home directory path",
                            "replace with a relative path, env var, or tempfile.gettempdir()",
                            line=line_no,
                        )
                    )

            if _is_real_secret(line):
                status = _marker_ok(lines, line_no, EXEMPT_OSS_RE)
                if status != "ok":
                    strict.append(
                        Failure(
                            CHECK,
                            rel_path,
                            "oss-secret: possible hardcoded credential or private key",
                            "move secrets outside the repo or replace test fixtures with obvious placeholder values",
                            line=line_no,
                        )
                    )

            for pattern in denylist or ():
                if pattern.search(line):
                    strict.append(
                        Failure(
                            CHECK,
                            rel_path,
                            "oss-local-denylist: matched local forbidden-terms pattern",
                            "scrub private/internal identifiers before committing to the open-source repository",
                            line=line_no,
                        )
                    )
                    break

        if check_tmp and not in_rust_cfg_test and TMP_LITERAL_RE.search(line):
            stripped = line.lstrip()
            if stripped.startswith(("#", "//")):
                continue
            status = _marker_ok(lines, line_no, EXEMPT_TMP_RE)
            if status == "empty":
                strict.append(
                    Failure(CHECK, rel_path, "oss-empty-exempt-reason: tmp-path: exempt has empty reason", "add a reason or use tempfile.gettempdir()", line=line_no)
                )
            elif status is None:
                ratchet.append(
                    (
                        "oss-tmp-default",
                        line_no,
                        f"hardcoded /tmp/ path literal: {stripped[:90]}",
                        "use tempfile.gettempdir() / CLI flags or document `# tmp-path: exempt <reason>`",
                    )
                )

    return strict, ratchet


def _iter_targets(root: Path, files: list[str] | None, staged: bool) -> list[tuple[str, str]]:
    if staged:
        names = [
            f
            for f in run_git(root, "diff", "--cached", "--name-only", "--diff-filter=ACM", "-z").split("\0")
            if f
        ]
    elif files:
        names = [Path(f).as_posix() for f in files]
    else:
        names = tracked_files(root)

    items: list[tuple[str, str]] = []
    for rel_path in sorted(set(names)):
        if rel_path.startswith(SKIP_PREFIXES) or rel_path.endswith(SKIP_SUFFIXES):
            continue
        if staged:
            content = run_git(root, "show", f":{rel_path}", check=False)
            if "\0" in content:
                continue
            items.append((rel_path, content))
        else:
            full = root / rel_path
            if not full.is_file():
                continue
            raw = full.read_bytes()
            if b"\0" in raw:
                continue
            items.append((rel_path, raw.decode("utf-8", errors="replace")))
    return items


def run(
    root: Path,
    baseline_path: Path,
    *,
    files: list[str] | None = None,
    staged: bool = False,
    write: bool = False,
    allow_growth: bool = False,
) -> int:
    items = _iter_targets(root, files, staged)
    if not items:
        if staged or files:
            print(f"{CHECK}: scanned 0, violations 0")
            return 0
        return emit(CHECK, 0, [zero_scan_failure(CHECK, ".", "run from a checkout with tracked text files")])

    denylist = _load_local_denylist(root)
    strict_failures: list[Failure] = []
    ratchet_counts: Counter[Key] = Counter()
    first_hit: dict[Key, SampleHit] = {}

    for rel_path, text in items:
        s_fail, r_hits = scan_text(text, rel_path, denylist=denylist)
        strict_failures.extend(s_fail)
        for rule_id, line_no, message, remedy in r_hits:
            key = (rule_id, rel_path)
            ratchet_counts[key] += 1
            hit = SampleHit(line=line_no, message=message, remedy=remedy)
            if key not in first_hit or hit.line < first_hit[key].line:
                first_hit[key] = hit

    if write:
        if staged or files:
            raise ToolError("--write-baseline requires a full-repo scan")
        write_baseline(baseline_path, ratchet_counts, allow_growth=allow_growth)
        print(f"{CHECK}: wrote baseline ({sum(ratchet_counts.values())} findings across {len(ratchet_counts)} rule/file pairs)")
        return 0

    baseline = load_baseline(baseline_path)
    if staged or files:
        scoped_paths = {p for p, _ in items}
        scoped_baseline = {k: v for k, v in baseline.items() if k[1] in scoped_paths}
        ratchet_failures = compare_baseline(
            CHECK,
            ratchet_counts,
            first_hit,
            scoped_baseline,
            baseline_rel=DEFAULT_BASELINE_REL,
            lock_in_cmd=LOCK_IN_CMD,
        )
    else:
        ratchet_failures = compare_baseline(
            CHECK,
            ratchet_counts,
            first_hit,
            baseline,
            baseline_rel=DEFAULT_BASELINE_REL,
            lock_in_cmd=LOCK_IN_CMD,
        )

    return emit(CHECK, len(items), [*strict_failures, *ratchet_failures])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="optional files to scan")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--staged", action="store_true", help="scan staged git index blobs")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--allow-growth", action="store_true")
    args = parser.parse_args(argv)
    if args.allow_growth and not args.write_baseline:
        parser.error("--allow-growth requires --write-baseline")
    try:
        root = args.root.resolve() if args.root else repo_root()
        baseline_path = args.baseline or (root / DEFAULT_BASELINE_REL)
        return run(
            root,
            baseline_path,
            files=args.files or None,
            staged=args.staged,
            write=args.write_baseline,
            allow_growth=args.allow_growth,
        )
    except (ToolError, OSError) as exc:
        print(f"ERROR {CHECK}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
