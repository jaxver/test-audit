#!/usr/bin/env python3
"""Offline file hygiene check (JSON/TOML syntax, merge conflicts, CRLF, large files).

Zero external dependencies: runs locally without fetching remote hook repositories.
Exit codes: 0 pass, 1 violation, 2 tool error.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from tools.validators._git import repo_root, tracked_files
from tools.validators.failure_format import Failure, ToolError, emit, zero_scan_failure

CHECK = "file-hygiene"
MAX_FILE_BYTES = 4 * 1024 * 1024
LARGE_FILE_EXEMPT_PREFIXES = ("models/",)
CONFLICT_MARKERS = (b"<<<<<<< ", b">>>>>>> ")
SKIP_PREFIXES = ("conformance/cases/",)


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {token}")


def scan_file(full: Path, rel_path: str) -> list[Failure]:
    failures: list[Failure] = []
    raw = full.read_bytes()

    if len(raw) > MAX_FILE_BYTES and not rel_path.startswith(LARGE_FILE_EXEMPT_PREFIXES):
        failures.append(
            Failure(
                CHECK,
                rel_path,
                f"large-file: {len(raw) // 1024} KiB exceeds {MAX_FILE_BYTES // 1024} KiB limit",
                "keep large binary/dataset artifacts outside git (or in .gitignore)",
            )
        )

    if b"\0" in raw:
        return failures

    if b"\r\n" in raw:
        failures.append(
            Failure(
                CHECK,
                rel_path,
                "mixed-line-ending: file contains CRLF (\\r\\n) line endings",
                "normalize line endings to LF",
            )
        )

    if rel_path != "tools/validators/check_file_hygiene.py":
        for line_no, raw_line in enumerate(raw.splitlines(), start=1):
            if any(raw_line.startswith(marker) for marker in CONFLICT_MARKERS):
                failures.append(
                    Failure(
                        CHECK,
                        rel_path,
                        "merge-conflict: unresolved conflict marker found",
                        "resolve the merge conflict markers before committing",
                        line=line_no,
                    )
                )
                break

    if rel_path.endswith(".json"):
        try:
            json.loads(raw.decode("utf-8"), parse_constant=_reject_non_finite)
        except (UnicodeDecodeError, ValueError) as exc:
            failures.append(Failure(CHECK, rel_path, f"invalid-json: {exc}", "fix JSON syntax or non-finite constants"))
    elif rel_path.endswith(".toml"):
        try:
            tomllib.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            failures.append(Failure(CHECK, rel_path, f"invalid-toml: {exc}", "fix TOML syntax"))

    return failures


def run(root: Path, files: list[str] | None = None) -> int:
    if files:
        targets = [Path(f).as_posix() for f in files]
    else:
        targets = tracked_files(root)

    targets = [p for p in sorted(set(targets)) if not p.startswith(SKIP_PREFIXES)]
    if not targets:
        if files:
            print(f"{CHECK}: scanned 0, violations 0")
            return 0
        return emit(CHECK, 0, [zero_scan_failure(CHECK, ".", "run from a repository checkout with tracked files")])

    failures: list[Failure] = []
    scanned = 0
    for rel_path in targets:
        full = root / rel_path
        if not full.is_file():
            continue
        scanned += 1
        failures.extend(scan_file(full, rel_path))
    return emit(CHECK, scanned, failures)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="optional files to scan")
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve() if args.root else repo_root()
        return run(root, args.files or None)
    except (ToolError, OSError) as exc:
        print(f"ERROR {CHECK}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
