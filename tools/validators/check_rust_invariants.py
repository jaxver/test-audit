#!/usr/bin/env python3
"""Static Rust invariant checker for test-audit (`src/**/*.rs`).

Encodes historical Rust bug classes that clippy alone does not catch:
- ``rs-unsafe-str-slice``: byte-offset arithmetic slicing (`&s[... .min(s.len())]` or
  `&s[... + <N>..]`) that panics on multi-byte UTF-8 boundaries.
- ``rs-line-index-rescan``: O(N^2) byte-counting `line_index` newline rescans inside `src/dump/`
  instead of O(1) tree-sitter `node.start_position().row`.
- ``rs-raw-model-bundle-alias``: reading raw `args.model_bundle` in `src/main.rs` after
  `resolved_model_bundle` is initialized (breaks `--model-bundle auto`).
- ``rs-silent-read-skip``: silently swallowing `read_to_string(...)` errors with
  `.unwrap_or_default()` or `.ok()` in core scanner files instead of returning `ToolError`.
- ``rs-cycle-guard-missing``: ensures recursive variable-mutation walkers in `src/dump/fields.rs`
  keep an active-set cycle guard against cyclic variable references.

Exemption: ``// rs-invariant: exempt <non-empty reason>`` on the flagged line or line above.
Exit codes: 0 pass, 1 violation, 2 tool error.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from tools.validators._git import repo_root, tracked_files
from tools.validators.failure_format import Failure, ToolError, emit, zero_scan_failure

CHECK = "rust-invariants"
EXEMPT_RE = re.compile(r"//\s*rs-invariant:\s*exempt\b(?P<reason>.*)")

UNSAFE_MIN_SLICE_RE = re.compile(r"&[A-Za-z_]\w*\[[^\]]*\.min\([A-Za-z_]\w*\.len\(\)\)[^\]]*\]")
UNSAFE_FIXED_WINDOW_SLICE_RE = re.compile(r"&[A-Za-z_]\w*\[[^\]]*\.\.[^\]]*\+\s*(?:[2-9]|\d{2,})\b[^\]]*\]")
LINE_INDEX_FN_RE = re.compile(r"\bfn\s+line_index\s*\(")
LINE_INDEX_SCAN_RE = re.compile(r"\.as_bytes\(\)\[\.\.[^\]]+\]\.iter\(\)\.filter\([^)]*b'\\n'\)")
SILENT_READ_RE = re.compile(r"read_to_string\([^)]*\)\s*\.(?:unwrap_or_default|ok)\(\)")

CORE_SCANNER_RUST = frozenset({
    "src/discover.rs",
    "src/lib.rs",
    "src/rules.rs",
    "src/csharp.rs",
    "src/pyast.rs",
})


def _strip_cfg_test_tail(lines: list[str]) -> list[tuple[int, str]]:
    """Return (1-based line_no, line) up to the start of a top-level `#[cfg(test)]` block."""
    out: list[tuple[int, str]] = []
    for idx, line in enumerate(lines, start=1):
        if line.strip() == "#[cfg(test)]":
            break
        out.append((idx, line))
    return out


def _exempt_status(lines: list[str], line_no: int) -> str | None:
    for idx in (line_no, line_no - 1):
        if 1 <= idx <= len(lines):
            match = EXEMPT_RE.search(lines[idx - 1])
            if match:
                return "ok" if match.group("reason").strip() else "empty"
    return None


def scan_rust_file(source: str, rel_path: str) -> list[Failure]:
    lines = source.splitlines()
    prod_lines = _strip_cfg_test_tail(lines)
    failures: list[Failure] = []

    def report(rule_id: str, line_no: int, message: str, remedy: str) -> None:
        status = _exempt_status(lines, line_no)
        if status == "ok":
            return
        if status == "empty":
            failures.append(
                Failure(
                    CHECK,
                    rel_path,
                    "rs-empty-exempt-reason: rs-invariant: exempt marker has an empty reason",
                    "add a concrete reason after `// rs-invariant: exempt` or fix the violation",
                    line=line_no,
                )
            )
            return
        failures.append(Failure(CHECK, rel_path, f"{rule_id}: {message}", remedy, line=line_no))

    for line_no, line in prod_lines:
        stripped = line.lstrip()
        if stripped.startswith("//"):
            continue
        if UNSAFE_MIN_SLICE_RE.search(line) or UNSAFE_FIXED_WINDOW_SLICE_RE.search(line):
            report(
                "rs-unsafe-str-slice",
                line_no,
                f"byte-offset string slicing risks UTF-8 char-boundary panic: {stripped[:100]}",
                "use .get(offset..).unwrap_or(\"\").chars().take(N) or check is_char_boundary()",
            )
        if rel_path.startswith("src/dump/") and (LINE_INDEX_FN_RE.search(line) or LINE_INDEX_SCAN_RE.search(line)):
            report(
                "rs-line-index-rescan",
                line_no,
                "O(N^2) byte-counting newline scan inside src/dump/",
                "use O(1) tree-sitter node.start_position().row instead of rescanning bytes for newlines",
            )
        if rel_path in CORE_SCANNER_RUST and SILENT_READ_RE.search(line):
            report(
                "rs-silent-read-skip",
                line_no,
                "core scanner silently swallows read_to_string error",
                "propagate file I/O errors as ToolError (exit 2) instead of silently skipping unreadable files",
            )

    if rel_path == "src/main.rs":
        resolved_decl_line: int | None = None
        for line_no, line in prod_lines:
            if "let mut resolved_model_bundle" in line:
                resolved_decl_line = line_no
                continue
            if resolved_decl_line is None:
                continue
            # Allow the single resolution match right after declaration (within 25 lines).
            if line_no <= resolved_decl_line + 25 and "match (&args.model_bundle" in line:
                continue
            if "args.model_bundle" in line and not line.lstrip().startswith("//"):
                report(
                    "rs-raw-model-bundle-alias",
                    line_no,
                    "reads raw `args.model_bundle` after `resolved_model_bundle` was resolved",
                    "use `resolved_model_bundle` so `--model-bundle auto` resolves to the packaged bundle path",
                )

    if rel_path == "src/dump/fields.rs":
        fn_start = next((ln for ln, text in prod_lines if "fn mutated_fields_for_var(" in text), None)
        if fn_start is not None:
            window = "\n".join(text for ln, text in prod_lines if fn_start <= ln <= fn_start + 45)
            if "ACTIVE_VARS" not in window and "visited" not in window.lower():
                report(
                    "rs-cycle-guard-missing",
                    fn_start,
                    "mutated_fields_for_var lacks a visited/active-set cycle guard",
                    "guard recursive variable-mutation traversal with a thread-local or passed active set to prevent stack overflow",
                )

    return failures


def run(root: Path, files: list[str] | None = None) -> int:
    if files:
        targets = sorted({Path(f).as_posix() for f in files if f.startswith("src/") and f.endswith(".rs")})
    else:
        targets = [p for p in tracked_files(root, "src/*.rs", "src/**/*.rs") if p.endswith(".rs")]
        if not targets:
            targets = sorted(p.relative_to(root).as_posix() for p in (root / "src").rglob("*.rs"))
    if not targets:
        return emit(CHECK, 0, [zero_scan_failure(CHECK, "src/**/*.rs", "run from a repository checkout containing Rust sources under src/")])

    failures: list[Failure] = []
    scanned = 0
    for rel_path in targets:
        full = root / rel_path
        if not full.is_file():
            raise ToolError(f"Rust source file missing on disk: {rel_path}")
        scanned += 1
        failures.extend(scan_rust_file(full.read_text(encoding="utf-8"), rel_path))
    return emit(CHECK, scanned, failures)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="optional src/**/*.rs files to scan")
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
