#!/usr/bin/env python3
"""Generic single-compile Rust mutant schemata engine with (S, A, C) classification.

Wraps covered `cargo mutants --list --json` candidates into per-function `match`
blocks gated by `TESTAUDIT_MUTANT_ID`, compiles once with `RUSTFLAGS="-C debuginfo=0"`,
prunes unviable arms using compiler JSON error spans, and executes all slots in a
single offline container (or host) run of the compiled test binary.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HELPER_FN_NAME = "__testaudit_mutant_id"
COV_HELPER_FN_NAME = "__testaudit_cov_hit"
MUTANT_ENV_VAR = "TESTAUDIT_MUTANT_ID"
COV_FILE_ENV_VAR = "TESTAUDIT_COV_FILE"
DEFAULT_MAX_ARMS_PER_CHUNK = 48
MAX_COMPILE_PRUNE_ROUNDS = 6

KILL_MATRIX_SURVIVED = "SURVIVED"
KILL_MATRIX_ASSERT_KILL = "ASSERT_KILL"
KILL_MATRIX_CRASH_OR_TIMEOUT = "CRASH_OR_TIMEOUT"
KILL_MATRIX_OUTCOMES = (
    KILL_MATRIX_SURVIVED,
    KILL_MATRIX_ASSERT_KILL,
    KILL_MATRIX_CRASH_OR_TIMEOUT,
)

SCHEMATA_ALLOW = (
    "#[allow(unreachable_code, unreachable_patterns, unused_variables, unused_mut, "
    "unused_assignments, dead_code, unused_imports, clippy::all)]"
)
HELPER_RUST = (
    "\n#[doc(hidden)]\n"
    "#[allow(dead_code)]\n"
    f"pub(crate) fn {HELPER_FN_NAME}() -> usize {{\n"
    "    static SLOT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();\n"
    "    *SLOT.get_or_init(|| {\n"
    f'        std::env::var("{MUTANT_ENV_VAR}")\n'
    "            .ok()\n"
    "            .and_then(|value| value.parse::<usize>().ok())\n"
    "            .unwrap_or(0)\n"
    "    })\n"
    "}\n"
    "#[doc(hidden)]\n"
    "#[allow(dead_code)]\n"
    f"pub(crate) fn {COV_HELPER_FN_NAME}(site_id: usize) {{\n"
    f"    if {HELPER_FN_NAME}() != 0 {{\n"
    "        return;\n"
    "    }\n"
    f'    if let Ok(path) = std::env::var("{COV_FILE_ENV_VAR}") {{\n'
    "        if path.is_empty() {\n"
    "            return;\n"
    "        }\n"
    "        static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<usize>>> = std::sync::OnceLock::new();\n"
    "        let set = SEEN.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));\n"
    "        let mut guard = match set.lock() {\n"
    "            Ok(g) => g,\n"
    "            Err(e) => e.into_inner(),\n"
    "        };\n"
    "        if guard.insert(site_id) {\n"
    "            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {\n"
    "                use std::io::Write;\n"
    '                let _ = writeln!(f, "{site_id}");\n'
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
)

_RUST_CAPACITY_RE = re.compile(
    r"\b(?:Vec|HashMap|String)::with_capacity\s*\(",
)
_RUST_LOG_MACRO_RE = re.compile(
    r"\b(?:tracing|log)::(?:debug|trace|info)!\s*\(",
)
_RUST_STDIO_MACRO_RE = re.compile(
    r"\b(?:eprintln|println)!\s*\(",
)


def classify_benign_rust_mutant(
    mutant_or_before: dict[str, Any] | str,
    after: str = "",
    *,
    line_text: str = "",
) -> str | None:
    """Return a benign tag if a Rust mutant only affects capacity hints or logging/stdio."""
    if isinstance(mutant_or_before, dict):
        before = str(mutant_or_before.get("before") or "")
        repl = str(
            after
            or mutant_or_before.get("after")
            or mutant_or_before.get("replacement")
            or ""
        )
        ctx = str(line_text or mutant_or_before.get("line_text") or "")
    else:
        before = str(mutant_or_before or "")
        repl = str(after or "")
        ctx = str(line_text or "")

    pair_blob = f"{before}\n{repl}"
    if _RUST_CAPACITY_RE.search(pair_blob):
        return "capacity_hint"
    if _RUST_LOG_MACRO_RE.search(pair_blob):
        return "logging_stmt"
    if _RUST_STDIO_MACRO_RE.search(pair_blob):
        return "stdio_print"

    # When cargo-mutants omits `before`, inspect the target source line only if replacement
    # is empty/unit/no-op or matches a capacity/log/stdio call itself.
    if not before.strip() and ctx.strip():
        repl_s = repl.strip()
        is_noop_like = repl_s in ("", "()", "Default::default()", "Vec::new()", "HashMap::new()", "String::new()")
        if _RUST_CAPACITY_RE.search(ctx) and (is_noop_like or "with_capacity" in ctx):
            return "capacity_hint"
        if _RUST_LOG_MACRO_RE.search(ctx) and is_noop_like:
            return "logging_stmt"
        if _RUST_STDIO_MACRO_RE.search(ctx) and is_noop_like:
            return "stdio_print"
    return None


def build_cargo_no_run_cmd(
    *,
    package_name: str | None = None,
    lib_only: bool = False,
) -> list[str]:
    """Build compile-once cargo command emitting compiler-artifact JSON."""
    cmd = ["cargo", "test"]
    if lib_only:
        cmd.append("--lib")
    if package_name:
        cmd += ["-p", package_name]
    cmd += ["--no-run", "--message-format=json"]
    return cmd


def build_rust_binary_test_cmd(
    test_bin: str,
    test_name: str,
    *,
    nocapture: bool = True,
    test_threads: int | None = None,
) -> list[str]:
    """Build direct compiled test-binary invocation (no cargo overhead per probe)."""
    cmd = [str(test_bin), str(test_name), "--exact"]
    if nocapture:
        cmd.append("--nocapture")
    if test_threads is not None:
        cmd.append(f"--test-threads={int(test_threads)}")
    return cmd


def load_reached_site_ids(cov_file: Path) -> set[int]:
    """Parse site IDs recorded by __testaudit_cov_hit into a set of ints."""
    if not cov_file.is_file():
        return set()
    reached: set[int] = set()
    for raw in cov_file.read_text(encoding="utf-8", errors="replace").splitlines():
        tok = raw.strip()
        if not tok:
            continue
        if "\t" in tok:
            tok = tok.rsplit("\t", 1)[-1].strip()
        if tok.isdigit():
            reached.add(int(tok))
    return reached


def filter_mutants_by_reachability(
    items: list[Any],
    reached_site_ids: set[int],
    *,
    site_id_fn: Any = None,
) -> tuple[list[Any], int]:
    """Keep only sites present in reached_site_ids; return (kept, discarded_count)."""
    kept: list[Any] = []
    discarded = 0
    for idx, item in enumerate(items):
        if callable(site_id_fn):
            sid = int(site_id_fn(item))
        elif isinstance(item, dict):
            sid = int(item.get("site_id", item.get("slot", idx + 1)))
        elif hasattr(item, "slot"):
            sid = int(item.slot)
        else:
            sid = idx + 1
        if sid in reached_site_ids:
            kept.append(item)
        else:
            discarded += 1
    return kept, discarded


def outcome_to_matrix_cell(summary: str, kill_kind: str | None) -> str:
    """Map schemata outcome (summary, kill_kind) into {SURVIVED, ASSERT_KILL, CRASH_OR_TIMEOUT}."""
    if summary == "MissedMutant" or summary == KILL_MATRIX_SURVIVED:
        return KILL_MATRIX_SURVIVED
    if summary == "Timeout" or summary == KILL_MATRIX_CRASH_OR_TIMEOUT:
        return KILL_MATRIX_CRASH_OR_TIMEOUT
    if summary == "CaughtMutant":
        return KILL_MATRIX_ASSERT_KILL if kill_kind == "A" else KILL_MATRIX_CRASH_OR_TIMEOUT
    if summary == KILL_MATRIX_ASSERT_KILL:
        return KILL_MATRIX_ASSERT_KILL
    return KILL_MATRIX_CRASH_OR_TIMEOUT


def build_kill_matrix(
    test_names: list[str],
    site_ids: list[str],
    cell_outcomes: dict[tuple[str, str], str],
    *,
    reached_by_test: dict[str, set[str]] | None = None,
    language: str = "rust",
) -> dict[str, Any]:
    """Build multi-test kill matrix K[T_i, m_j] over {SURVIVED, ASSERT_KILL, CRASH_OR_TIMEOUT}."""
    matrix: dict[str, dict[str, str]] = {}
    counts = {c: 0 for c in KILL_MATRIX_OUTCOMES}
    unreached_cells = 0
    for t_name in test_names:
        row: dict[str, str] = {}
        t_reach = reached_by_test.get(t_name) if reached_by_test is not None else None
        for sid in site_ids:
            cell = cell_outcomes.get((t_name, sid))
            if cell is None:
                if t_reach is not None and sid not in t_reach:
                    unreached_cells += 1
                continue
            if cell not in KILL_MATRIX_OUTCOMES:
                raise ValueError(f"Invalid kill matrix cell outcome: {cell!r}")
            row[sid] = cell
            counts[cell] += 1
        matrix[t_name] = row
    return {
        "schema_version": "v3.2",
        "language": language,
        "tests": list(test_names),
        "mutants": list(site_ids),
        "matrix": matrix,
        "counts": counts,
        "unreached_cells": unreached_cells,
    }


def serialize_kill_matrix(matrix: dict[str, Any]) -> str:
    """Serialize kill matrix deterministically as JSON."""
    return json.dumps(matrix, sort_keys=True)

_RAW_STR_START_RE = re.compile(r'b?r(#*)"')
_RUST_ASSERT_LOG_RE = re.compile(
    r"(assertion\s+.*failed|panicked at.*assert|left:\s|right:\s|assert_eq|assert_ne|assert_matches|should\s+panic|did\s+not\s+panic|expected\s+panic|panicked\s+at.*tests?/)",
    re.IGNORECASE,
)
_RUST_PANIC_LOC_RE = re.compile(r"panicked at (?:[^:\n]+:\s*)?([^\s:'\"]+\.rs):(\d+)")
_RUST_1_PASSED_RE = re.compile(r"\b1 passed;\s*0 failed\b")


def panic_in_test_span(output: str, test_file: str = "", test_span: list[int] | None = None) -> bool:
    if not test_file:
        return False
    norm_t = test_file.replace("\\", "/")
    t_name = Path(norm_t).name
    for m in _RUST_PANIC_LOC_RE.finditer(output):
        pfile = m.group(1).replace("\\", "/")
        pline = int(m.group(2))
        if pfile == norm_t or pfile.endswith("/" + norm_t) or norm_t.endswith("/" + pfile) or Path(pfile).name == t_name:
            if test_span and len(test_span) == 2 and test_span[0] > 0 and test_span[1] >= test_span[0]:
                if int(test_span[0]) <= pline <= int(test_span[1]):
                    return True
            else:
                return True
    return False


@dataclass(frozen=True)
class ArmRange:
    slot: int
    start_line: int
    end_line: int
    mutant: dict[str, Any]


@dataclass(frozen=True)
class SchemataOutcome:
    mutant: dict[str, Any]
    summary: str  # "CaughtMutant" | "MissedMutant" | "Timeout" | "Unviable"
    kill_kind: str | None  # "A" | "C" | None
    wall_s: float


def line_starts(text: str) -> list[int]:
    starts = [0]
    for idx, ch in enumerate(text):
        if ch == "\n":
            starts.append(idx + 1)
    return starts


def line_col_to_offset(starts: list[int], text_len: int, line: int, col: int) -> int | None:
    if line < 1 or line > len(starts) or col < 1:
        return None
    off = starts[line - 1] + (col - 1)
    if off > text_len:
        return None
    return off


def _skip_rust_non_code(text: str, pos: int, limit: int) -> int | None:
    ch = text[pos]
    nxt = text[pos + 1] if pos + 1 < limit else ""
    if ch == "/" and nxt == "/":
        nl = text.find("\n", pos + 2, limit)
        return limit if nl == -1 else nl + 1
    if ch == "/" and nxt == "*":
        depth, idx = 1, pos + 2
        while idx < limit and depth > 0:
            if text[idx : idx + 2] == "/*":
                depth, idx = depth + 1, idx + 2
            elif text[idx : idx + 2] == "*/":
                depth, idx = depth - 1, idx + 2
            else:
                idx += 1
        return idx
    raw = _RAW_STR_START_RE.match(text, pos, limit)
    if raw:
        close = '"' + raw.group(1)
        end = text.find(close, raw.end(), limit)
        return limit if end == -1 else end + len(close)
    if ch == '"':
        idx = pos + 1
        while idx < limit:
            if text[idx] == "\\":
                idx += 2
            elif text[idx] == '"':
                return idx + 1
            else:
                idx += 1
        return limit
    if ch == "'":
        if pos + 2 < limit and text[pos + 1] == "\\":
            end = text.find("'", pos + 3, min(limit, pos + 12))
            return end + 1 if end != -1 else pos + 1
        if pos + 2 < limit and text[pos + 2] == "'":
            return pos + 3
        return pos + 1
    return None


def find_matching_brace(text: str, open_pos: int, limit: int | None = None) -> int | None:
    end = len(text) if limit is None else min(limit, len(text))
    if open_pos >= end or text[open_pos] != "{":
        return None
    depth, pos = 1, open_pos + 1
    while pos < end:
        skipped = _skip_rust_non_code(text, pos, end)
        if skipped is not None:
            pos = skipped
            continue
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return pos
        pos += 1
    return None


def find_fn_body_braces(text: str, fn_start: int, fn_end: int) -> tuple[int, int] | None:
    limit = min(fn_end, len(text))
    pos, paren_depth, bracket_depth = fn_start, 0, 0
    while pos < limit:
        skipped = _skip_rust_non_code(text, pos, limit)
        if skipped is not None:
            pos = skipped
            continue
        ch = text[pos]
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "{" and paren_depth == 0 and bracket_depth == 0:
            header = text[fn_start:pos]
            if re.search(r"\bconst\s+fn\b", header):
                return None
            close = find_matching_brace(text, pos, limit)
            if close is None or text[close + 1 : limit].strip():
                return None
            return pos, close
        pos += 1
    return None


def _mutant_offsets(
    starts: list[int],
    text_len: int,
    mutant: dict[str, Any],
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    fn_meta = mutant.get("function")
    span = mutant.get("span")
    if not isinstance(fn_meta, dict) or not isinstance(span, dict):
        return None
    fn_span = fn_meta.get("span")
    if not isinstance(fn_span, dict):
        return None
    f_start = line_col_to_offset(starts, text_len, fn_span["start"]["line"], fn_span["start"]["column"])
    f_end = line_col_to_offset(starts, text_len, fn_span["end"]["line"], fn_span["end"]["column"])
    m_start = line_col_to_offset(starts, text_len, span["start"]["line"], span["start"]["column"])
    m_end = line_col_to_offset(starts, text_len, span["end"]["line"], span["end"]["column"])
    if None in (f_start, f_end, m_start, m_end):
        return None
    return (f_start, f_end), (m_start, m_end)


def detect_crate_root(crate_dir: Path, rel_sut: str | None = None) -> tuple[Path, str] | None:
    """Return (crate_root_dir, helper_rel_path) for the crate owning rel_sut."""
    search_dirs: list[Path] = []
    if rel_sut:
        cur = (crate_dir / rel_sut).resolve().parent
        root_res = crate_dir.resolve()
        while cur == root_res or root_res in cur.parents:
            search_dirs.append(cur)
            if cur == root_res:
                break
            cur = cur.parent
    else:
        search_dirs.append(crate_dir.resolve())

    for cand in search_dirs:
        if (cand / "Cargo.toml").is_file():
            if (cand / "src" / "lib.rs").is_file():
                rel = str((cand / "src" / "lib.rs").relative_to(crate_dir.resolve())).replace("\\", "/")
                return cand, rel
            if (cand / "src" / "main.rs").is_file():
                rel = str((cand / "src" / "main.rs").relative_to(crate_dir.resolve())).replace("\\", "/")
                return cand, rel
    return None


def crate_package_name(crate_root: Path) -> str | None:
    """Parse [package] name = \"...\" from crate_root/Cargo.toml."""
    toml = crate_root / "Cargo.toml"
    if not toml.is_file():
        return None
    in_pkg = False
    for raw in toml.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            in_pkg = line == "[package]"
            continue
        if in_pkg:
            m = re.match(r'^name\s*=\s*"([^"]+)"', line)
            if m:
                return m.group(1)
    return None


def filter_covered_mutants(
    mutants: list[dict[str, Any]],
    covered_lines: dict[str, set[int]],
    sut_file: str,
    sut_spans: set[int] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Keep only mutants on llvm-cov covered lines; strictly require sut_spans when non-empty."""
    norm_sut = sut_file.replace("\\", "/")
    kept: list[dict[str, Any]] = []
    filtered = 0
    for m in mutants:
        mfile = str(m.get("file", "")).replace("\\", "/")
        if norm_sut and mfile != norm_sut:
            # Handle workspace relative paths where cargo-mutants omits or prefixes subcrate
            if not mfile.endswith(norm_sut) and not norm_sut.endswith(mfile):
                filtered += 1
                continue
        line = ((m.get("span") or {}).get("start") or {}).get("line")
        cov = covered_lines.get(mfile) or covered_lines.get(norm_sut) or set()
        if line is None or line not in cov:
            filtered += 1
            continue
        if sut_spans and line not in sut_spans:
            filtered += 1
            continue
        kept.append(m)
    return kept, filtered


def _render_match_block(
    orig_body: str,
    body_offset: int,
    entries: list[tuple[int, int, int, dict[str, Any]]],
    start_line: int,
) -> tuple[str, list[ArmRange], int]:
    lines_out: list[str] = [f"\n{SCHEMATA_ALLOW}\nmatch crate::{HELPER_FN_NAME}() {{\n"]
    cur_line = start_line + lines_out[0].count("\n")
    ranges: list[ArmRange] = []
    for slot, m_start, m_end, mutant in entries:
        rel_s, rel_e = m_start - body_offset, m_end - body_offset
        mutated = orig_body[:rel_s] + str(mutant["replacement"]) + orig_body[rel_e:]
        arm_head = f"{slot} => {{\n"
        arm_tail = "\n}\n"
        arm_text = arm_head + mutated + arm_tail
        end_line = cur_line + arm_text.count("\n")
        ranges.append(ArmRange(slot=slot, start_line=cur_line, end_line=end_line, mutant=mutant))
        lines_out.append(arm_text)
        cur_line = end_line
    cov_calls = "".join(f"crate::{COV_HELPER_FN_NAME}({slot});\n" for slot, _ms, _me, _m in entries)
    lines_out.append(f"_ => {{\n{cov_calls}{orig_body}\n}}\n}}\n")
    cur_line += lines_out[-1].count("\n")
    return "".join(lines_out), ranges, cur_line


def render_instrumented_file(
    orig_text: str,
    chunk_mutants: list[dict[str, Any]],
    *,
    inject_helper: bool = False,
) -> tuple[str, list[ArmRange], list[dict[str, Any]]]:
    """Render schemata-instrumented Rust source; return (src, arm_ranges, ineligible)."""
    starts = line_starts(orig_text)
    grouped: dict[tuple[int, int], list[tuple[int, int, int, dict[str, Any]]]] = {}
    ineligible: list[dict[str, Any]] = []
    for mutant in chunk_mutants:
        offsets = _mutant_offsets(starts, len(orig_text), mutant)
        if offsets is None:
            ineligible.append(mutant)
            continue
        (f_start, f_end), (m_start, m_end) = offsets
        body = find_fn_body_braces(orig_text, f_start, f_end)
        if body is None or m_start <= body[0] or m_end > body[1]:
            ineligible.append(mutant)
            continue
        grouped.setdefault(body, []).append((0, m_start, m_end, mutant))

    replacements = sorted(grouped.items(), key=lambda kv: kv[0][0])
    pieces: list[str] = []
    cursor = 0
    arm_ranges: list[ArmRange] = []
    current_line = 1
    next_slot = 1
    for (open_brace, close_brace), raw_entries in replacements:
        entries: list[tuple[int, int, int, dict[str, Any]]] = []
        for _, m_start, m_end, mutant in raw_entries:
            entries.append((next_slot, m_start, m_end, mutant))
            next_slot += 1
        prefix = orig_text[cursor : open_brace + 1]
        pieces.append(prefix)
        current_line += prefix.count("\n")
        orig_body = orig_text[open_brace + 1 : close_brace]
        block, new_ranges, current_line = _render_match_block(orig_body, open_brace + 1, entries, current_line)
        pieces.append(block)
        arm_ranges.extend(new_ranges)
        cursor = close_brace
    pieces.append(orig_text[cursor:])
    result = "".join(pieces)
    if inject_helper and f"fn {HELPER_FN_NAME}" not in result:
        result = result + HELPER_RUST
    return result, arm_ranges, ineligible


def _error_slots_for_spans(
    spans: list[dict[str, Any]],
    norm_target: str,
    arm_ranges: list[ArmRange],
) -> set[int]:
    slots: set[int] = set()
    for span in spans:
        fname = str(span.get("file_name") or "").replace("\\", "/")
        if not (fname.endswith(norm_target) or norm_target.endswith(fname)):
            continue
        err_line = int(span.get("line_start") or 0)
        for arm in arm_ranges:
            if arm.start_line <= err_line <= arm.end_line:
                slots.add(arm.slot)
                break
    return slots


def parse_compiler_json(
    stdout: str,
    target_rel: str,
    arm_ranges: list[ArmRange],
) -> tuple[list[str], set[int], bool]:
    """Parse cargo --message-format=json output into (test_executables, failed_slots, unmapped_err)."""
    executables: list[str] = []
    failed_slots: set[int] = set()
    unmapped_error = False
    norm_target = target_rel.replace("\\", "/")
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        reason = msg.get("reason")
        if reason == "compiler-artifact" and msg.get("executable") and (msg.get("profile") or {}).get("test"):
            exe = str(msg["executable"])
            if exe not in executables:
                executables.append(exe)
        elif reason == "compiler-message":
            inner = msg.get("message") or {}
            if inner.get("level") != "error":
                continue
            matched = _error_slots_for_spans(inner.get("spans") or [], norm_target, arm_ranges)
            if matched:
                failed_slots.update(matched)
            else:
                unmapped_error = True
    return executables, failed_slots, unmapped_error


def _mutant_key(mutant: dict[str, Any]) -> tuple[Any, ...]:
    span = mutant.get("span") or {}
    st = span.get("start") or {}
    en = span.get("end") or {}
    return (
        mutant.get("file", ""),
        st.get("line"),
        st.get("column"),
        en.get("line"),
        en.get("column"),
        mutant.get("replacement", ""),
    )


def build_rust_env(build_jobs: int = 2) -> dict[str, str]:
    env = dict(os.environ)
    env["CARGO_BUILD_JOBS"] = str(build_jobs)
    env["CARGO_INCREMENTAL"] = "1"
    rf = env.get("RUSTFLAGS", "").strip()
    if "debuginfo=" not in rf:
        env["RUSTFLAGS"] = f"{rf} -C debuginfo=0".strip()
    return env


def _docker_prefix(
    repo_dir: Path,
    *,
    build_jobs: int,
    docker_image: str,
    extra_mounts: list[tuple[Path, str, bool]] | None = None,
    entrypoint: str = "/usr/bin/timeout",
) -> list[str]:
    cargo_home = Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo")))
    rustup_home = Path(os.environ.get("RUSTUP_HOME", str(Path.home() / ".rustup")))
    repo_res = repo_dir.resolve()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:exec,mode=1777",
        "--memory",
        "2048m",
        "--memory-swap",
        "2048m",
        "--pids-limit",
        "512",
        "--cpus",
        "2",
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        "-w",
        str(repo_res),
        "--entrypoint",
        entrypoint,
        "-v",
        "/usr:/usr:ro",
        "-v",
        "/lib:/lib:ro",
        "-v",
        "/etc/alternatives:/etc/alternatives:ro",
        "-v",
        "/etc/ld.so.cache:/etc/ld.so.cache:ro",
        "-v",
        f"{cargo_home}:/opt/cargo:ro",
        "-v",
        f"{rustup_home}:/opt/rustup:ro",
        "-v",
        f"{repo_res}:{repo_res}",
        "-e",
        "HOME=/tmp",
        "-e",
        "CARGO_HOME=/opt/cargo",
        "-e",
        "RUSTUP_HOME=/opt/rustup",
        "-e",
        "CARGO_NET_OFFLINE=true",
        "-e",
        "CARGO_INCREMENTAL=1",
        "-e",
        "RUSTFLAGS=-C debuginfo=0",
        "-e",
        f"CARGO_BUILD_JOBS={build_jobs}",
        "-e",
        "PATH=/opt/cargo/bin:/usr/bin:/bin",
    ]
    for host_p, cont_p, ro in extra_mounts or []:
        cmd += ["-v", f"{host_p.resolve()}:{cont_p}{':ro' if ro else ''}"]
    cmd.append(docker_image)
    return cmd


def _run_cargo(
    argv: list[str],
    repo_dir: Path,
    *,
    build_jobs: int = 2,
    timeout_sec: int = 300,
    sandbox_docker: bool = False,
    docker_image: str = "postgres:17",
) -> subprocess.CompletedProcess[str]:
    if not sandbox_docker:
        return subprocess.run(
            argv,
            cwd=repo_dir,
            env=build_rust_env(build_jobs),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_sec,
        )
    cmd = _docker_prefix(repo_dir, build_jobs=build_jobs, docker_image=docker_image)
    cmd += ["-k", "5", str(timeout_sec), *argv]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_sec + 30)


def _select_test_binary(
    executables: list[str],
    test_selector: str,
    repo_dir: Path,
    *,
    build_jobs: int,
    sandbox_docker: bool,
    docker_image: str,
) -> str | None:
    if not executables:
        return None
    for exe in executables:
        p = _run_cargo(
            [exe, "--list", "--exact", test_selector],
            repo_dir,
            build_jobs=build_jobs,
            timeout_sec=30,
            sandbox_docker=sandbox_docker,
            docker_image=docker_image,
        )
        if p.returncode == 0 and f"{test_selector}: test" in p.stdout:
            return exe
    return None


def classify_rust_log(
    returncode: int,
    output: str,
    is_del: bool,
    timed_out: bool,
    *,
    test_file: str = "",
    test_span: list[int] | None = None,
) -> tuple[str, str | None]:
    if returncode == 0 and not timed_out:
        return "MissedMutant", None
    if timed_out:
        return "Timeout", "C"
    if _RUST_ASSERT_LOG_RE.search(output) or panic_in_test_span(output, test_file, test_span):
        return "CaughtMutant", "A"
    return "CaughtMutant", "C"


def _run_slots_batch(
    test_bin: str,
    arms: list[ArmRange],
    test_selector: str,
    repo_dir: Path,
    *,
    per_mutant_timeout: int = 30,
    build_jobs: int = 2,
    sandbox_docker: bool = False,
    docker_image: str = "postgres:17",
    test_file: str = "",
    test_span: list[int] | None = None,
) -> list[SchemataOutcome] | None:
    """Run all schemata slots (plus slot 0 baseline) in a single container/loop."""
    slots = [0] + [a.slot for a in arms]
    outcomes: list[SchemataOutcome] = []

    with tempfile.TemporaryDirectory(prefix="rsbatch_") as tmp:
        tmp_path = Path(tmp)
        script = tmp_path / "run_slots.sh"
        out_dir_cont = "/rsout" if sandbox_docker else str(tmp_path)
        script_body = (
            "#!/bin/sh\n"
            "set -u\n"
            f'BIN="$1"\nSEL="$2"\nOUT="{out_dir_cont}"\nTO="$3"\nshift 3\n'
            'for SLOT in "$@"; do\n'
            f'  {MUTANT_ENV_VAR}="$SLOT" /usr/bin/timeout -k 3 "$TO" "$BIN" "$SEL" --exact --nocapture --test-threads=1 >"$OUT/s_${{SLOT}}.log" 2>&1\n'
            '  RC=$?\n'
            '  printf "%s\\t%s\\n" "$SLOT" "$RC" >>"$OUT/results.tsv"\n'
            "done\n"
        )
        script.write_text(script_body, encoding="utf-8")
        os.chmod(script, 0o755)
        batch_timeout = max(60, min(900, per_mutant_timeout * len(slots) + 30))
        if sandbox_docker:
            cmd = _docker_prefix(
                repo_dir,
                build_jobs=build_jobs,
                docker_image=docker_image,
                extra_mounts=[(tmp_path, "/rsout", False)],
                entrypoint="/bin/sh",
            )
            cmd += ["/rsout/run_slots.sh", test_bin, test_selector, str(per_mutant_timeout), *[str(s) for s in slots]]
            t0 = time.monotonic()
            subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=batch_timeout)
            elapsed = time.monotonic() - t0
        else:
            t0 = time.monotonic()
            proc = subprocess.Popen(
                ["/bin/sh", str(script), test_bin, test_selector, str(per_mutant_timeout), *[str(s) for s in slots]],
                cwd=repo_dir,
                env=build_rust_env(build_jobs),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            try:
                proc.communicate(timeout=batch_timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate(timeout=5)
            elapsed = time.monotonic() - t0

        rc_map: dict[int, int] = {}
        tsv = tmp_path / "results.tsv"
        if tsv.is_file():
            for line in tsv.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split("\t")
                if len(parts) == 2:
                    try:
                        rc_map[int(parts[0])] = int(parts[1])
                    except ValueError:
                        continue

        # Verify slot 0 baseline actually ran and passed exactly 1 test
        s0_log_file = tmp_path / "s_0.log"
        s0_log = s0_log_file.read_text(encoding="utf-8", errors="replace") if s0_log_file.is_file() else ""
        if rc_map.get(0) != 0 or not _RUST_1_PASSED_RE.search(s0_log):
            return None

        per_dt = round(elapsed / max(1, len(slots)), 4)
        for arm in arms:
            rc = rc_map.get(arm.slot)
            log_file = tmp_path / f"s_{arm.slot}.log"
            log_txt = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
            if rc is None:
                outcomes.append(SchemataOutcome(arm.mutant, "Unviable", None, per_dt))
                continue
            timed_out = rc in (124, 137)
            genre = str(arm.mutant.get("genre") or "")
            repl = str(arm.mutant.get("replacement") or "").strip()
            is_del = genre == "FnValue" and repl == "()"
            summ, kind = classify_rust_log(
                rc,
                log_txt,
                is_del,
                timed_out,
                test_file=test_file,
                test_span=test_span,
            )
            outcomes.append(SchemataOutcome(arm.mutant, summ, kind, per_dt))
    return outcomes


def run_schemata_for_test(
    repo_dir: Path,
    sut_file: str,
    test_selector: str,
    covered_lines: dict[str, set[int]],
    listed_mutants: list[dict[str, Any]],
    *,
    build_jobs: int = 2,
    per_mutant_timeout: int = 30,
    compile_timeout: int = 300,
    sandbox_docker: bool = False,
    docker_image: str = "postgres:17",
    max_arms: int = DEFAULT_MAX_ARMS_PER_CHUNK,
    test_file: str = "",
    test_span: list[int] | None = None,
    sut_spans: set[int] | None = None,
) -> tuple[bool, list[SchemataOutcome], int, str]:
    """Run single-compile schemata for one Rust test.

    Returns (schemata_ok, outcomes, filtered_uncovered, note).
    If schemata_ok is False, callers should fall back to `cargo mutants --in-place`.
    """
    kept, filtered = filter_covered_mutants(listed_mutants, covered_lines, sut_file, sut_spans=sut_spans)
    if not kept:
        return True, [], filtered, "no_covered_mutants"

    kept = kept[:max_arms]
    root_info = detect_crate_root(repo_dir, sut_file)
    if root_info is None:
        return False, [], filtered, "no_crate_root"
    crate_root, helper_rel = root_info
    sut_path = repo_dir / sut_file
    helper_path = repo_dir / helper_rel
    if not sut_path.is_file() or not helper_path.is_file():
        return False, [], filtered, "missing_source_file"

    orig_sut = sut_path.read_bytes()
    orig_helper = helper_path.read_bytes()
    orig_sut_text = orig_sut.decode("utf-8", errors="replace")
    orig_helper_text = orig_helper.decode("utf-8", errors="replace")
    inject_here = sut_file.replace("\\", "/") == helper_rel.replace("\\", "/")

    active = list(kept)
    pruned_outcomes: list[SchemataOutcome] = []
    try:
        if not inject_here and HELPER_FN_NAME not in orig_helper_text:
            helper_path.write_text(orig_helper_text + HELPER_RUST, encoding="utf-8")

        executables: list[str] = []
        arm_ranges: list[ArmRange] = []
        compiled_ok = False
        has_main = (crate_root / "src" / "main.rs").is_file()
        root_toml = repo_dir / "Cargo.toml"
        is_workspace = root_toml.is_file() and "[workspace]" in root_toml.read_text(encoding="utf-8", errors="replace")
        pkg_name = crate_package_name(crate_root) if is_workspace else None
        for _ in range(MAX_COMPILE_PRUNE_ROUNDS):
            if not active:
                break
            rendered, arm_ranges, ineligible = render_instrumented_file(
                orig_sut_text,
                active,
                inject_helper=inject_here,
            )
            if ineligible:
                inelig_keys = {_mutant_key(m) for m in ineligible}
                pruned_outcomes.extend(SchemataOutcome(m, "Unviable", None, 0.0) for m in ineligible)
                active = [m for m in active if _mutant_key(m) not in inelig_keys]
            if not arm_ranges:
                break
            sut_path.write_text(rendered, encoding="utf-8")
            cmd = build_cargo_no_run_cmd(
                package_name=pkg_name,
                lib_only=bool(helper_rel.endswith("src/lib.rs") and not has_main and "::" in test_selector),
            )
            proc = _run_cargo(
                cmd,
                repo_dir,
                build_jobs=build_jobs,
                timeout_sec=compile_timeout,
                sandbox_docker=sandbox_docker,
                docker_image=docker_image,
            )
            executables, failed_slots, unmapped_error = parse_compiler_json(proc.stdout, sut_file, arm_ranges)
            if proc.returncode == 0 and executables:
                compiled_ok = True
                break
            if failed_slots and not unmapped_error:
                dropped_keys = {_mutant_key(arm.mutant) for arm in arm_ranges if arm.slot in failed_slots}
                for arm in arm_ranges:
                    if arm.slot in failed_slots:
                        pruned_outcomes.append(SchemataOutcome(arm.mutant, "Unviable", None, 0.0))
                active = [m for m in active if _mutant_key(m) not in dropped_keys]
                continue
            return False, [], filtered, "schemata_compile_error_unmapped"

        if not compiled_ok or not arm_ranges:
            return True, pruned_outcomes, filtered, "all_arms_unviable"

        test_bin = _select_test_binary(
            executables,
            test_selector,
            repo_dir,
            build_jobs=build_jobs,
            sandbox_docker=sandbox_docker,
            docker_image=docker_image,
        )
        if not test_bin:
            return False, [], filtered, "no_test_binary"

        slot_outcomes = _run_slots_batch(
            test_bin,
            arm_ranges,
            test_selector,
            repo_dir,
            per_mutant_timeout=per_mutant_timeout,
            build_jobs=build_jobs,
            sandbox_docker=sandbox_docker,
            docker_image=docker_image,
            test_file=test_file,
            test_span=test_span,
        )
        if slot_outcomes is None:
            return False, [], filtered, "baseline_not_runnable"
        return True, pruned_outcomes + slot_outcomes, filtered, "ok"
    finally:
        sut_path.write_bytes(orig_sut)
        if not inject_here:
            helper_path.write_bytes(orig_helper)


def run_reachability_pretrace(
    test_bin: str,
    test_names: list[str],
    repo_dir: Path,
    *,
    per_test_timeout: int = 30,
    build_jobs: int = 2,
    sandbox_docker: bool = False,
    docker_image: str = "postgres:17",
) -> dict[str, set[int]]:
    """Run E = 1 reachability pre-trace (TESTAUDIT_MUTANT_ID=0, TESTAUDIT_COV_FILE=<path>) per test."""
    reached_map: dict[str, set[int]] = {}
    with tempfile.TemporaryDirectory(prefix="rscovtrace_") as tmp:
        tmp_path = Path(tmp)
        for idx, t_name in enumerate(test_names):
            cov_host = tmp_path / f"cov_{idx}.txt"
            cov_env_path = f"/covtrace/cov_{idx}.txt" if sandbox_docker else str(cov_host)
            bin_cmd = build_rust_binary_test_cmd(test_bin, t_name, nocapture=True, test_threads=1)
            if sandbox_docker:
                cmd = _docker_prefix(
                    repo_dir,
                    build_jobs=build_jobs,
                    docker_image=docker_image,
                    extra_mounts=[(tmp_path, "/covtrace", False)],
                )
                cmd += [
                    "-k",
                    "3",
                    str(per_test_timeout),
                    "env",
                    f"{MUTANT_ENV_VAR}=0",
                    f"{COV_FILE_ENV_VAR}={cov_env_path}",
                    *bin_cmd,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=per_test_timeout + 15)
            else:
                env = build_rust_env(build_jobs)
                env[MUTANT_ENV_VAR] = "0"
                env[COV_FILE_ENV_VAR] = cov_env_path
                proc = subprocess.run(
                    bin_cmd,
                    cwd=repo_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=per_test_timeout,
                )
            if proc.returncode == 0:
                reached_map[t_name] = load_reached_site_ids(cov_host)
            else:
                reached_map[t_name] = set()
    return reached_map


def run_schemata_matrix_for_tests(
    repo_dir: Path,
    sut_file: str,
    test_names: list[str],
    listed_mutants: list[dict[str, Any]],
    *,
    build_jobs: int = 2,
    per_mutant_timeout: int = 30,
    compile_timeout: int = 300,
    sandbox_docker: bool = False,
    docker_image: str = "postgres:17",
    max_arms: int = DEFAULT_MAX_ARMS_PER_CHUNK,
    test_files: dict[str, str] | None = None,
    test_spans: dict[str, list[int] | None] | None = None,
) -> tuple[bool, dict[str, Any], str]:
    """Compile once, run E=1 reachability pre-trace, probe reached (T_i, m_j), emit kill matrix."""
    if not test_names or not listed_mutants:
        return True, build_kill_matrix(test_names, [], {}, language="rust"), "empty_input"
    root_info = detect_crate_root(repo_dir, sut_file)
    if root_info is None:
        return False, build_kill_matrix(test_names, [], {}, language="rust"), "no_crate_root"
    crate_root, helper_rel = root_info
    sut_path = repo_dir / sut_file
    helper_path = repo_dir / helper_rel
    if not sut_path.is_file() or not helper_path.is_file():
        return False, build_kill_matrix(test_names, [], {}, language="rust"), "missing_source_file"

    orig_sut = sut_path.read_bytes()
    orig_helper = helper_path.read_bytes()
    orig_sut_text = orig_sut.decode("utf-8", errors="replace")
    orig_helper_text = orig_helper.decode("utf-8", errors="replace")
    inject_here = sut_file.replace("\\", "/") == helper_rel.replace("\\", "/")

    active = list(listed_mutants[:max_arms])
    try:
        if not inject_here and HELPER_FN_NAME not in orig_helper_text:
            helper_path.write_text(orig_helper_text + HELPER_RUST, encoding="utf-8")
        has_main = (crate_root / "src" / "main.rs").is_file()
        root_toml = repo_dir / "Cargo.toml"
        is_workspace = root_toml.is_file() and "[workspace]" in root_toml.read_text(encoding="utf-8", errors="replace")
        pkg_name = crate_package_name(crate_root) if is_workspace else None

        executables: list[str] = []
        arm_ranges: list[ArmRange] = []
        compiled_ok = False
        for _ in range(MAX_COMPILE_PRUNE_ROUNDS):
            if not active:
                break
            rendered, arm_ranges, ineligible = render_instrumented_file(
                orig_sut_text, active, inject_helper=inject_here
            )
            if ineligible:
                inelig_keys = {_mutant_key(m) for m in ineligible}
                active = [m for m in active if _mutant_key(m) not in inelig_keys]
            if not arm_ranges:
                break
            sut_path.write_text(rendered, encoding="utf-8")
            cmd = build_cargo_no_run_cmd(
                package_name=pkg_name,
                lib_only=bool(helper_rel.endswith("src/lib.rs") and not has_main and any("::" in t for t in test_names)),
            )
            proc = _run_cargo(
                cmd, repo_dir, build_jobs=build_jobs, timeout_sec=compile_timeout,
                sandbox_docker=sandbox_docker, docker_image=docker_image,
            )
            executables, failed_slots, unmapped_error = parse_compiler_json(proc.stdout, sut_file, arm_ranges)
            if proc.returncode == 0 and executables:
                compiled_ok = True
                break
            if failed_slots and not unmapped_error:
                dropped_keys = {_mutant_key(a.mutant) for a in arm_ranges if a.slot in failed_slots}
                active = [m for m in active if _mutant_key(m) not in dropped_keys]
                continue
            return False, build_kill_matrix(test_names, [], {}, language="rust"), "schemata_compile_error_unmapped"

        if not compiled_ok or not arm_ranges:
            return True, build_kill_matrix(test_names, [], {}, language="rust"), "all_arms_unviable"

        test_bin = _select_test_binary(
            executables, test_names[0], repo_dir,
            build_jobs=build_jobs, sandbox_docker=sandbox_docker, docker_image=docker_image,
        )
        if not test_bin:
            return False, build_kill_matrix(test_names, [], {}, language="rust"), "no_test_binary"

        reached_slots = run_reachability_pretrace(
            test_bin, test_names, repo_dir,
            per_test_timeout=per_mutant_timeout, build_jobs=build_jobs,
            sandbox_docker=sandbox_docker, docker_image=docker_image,
        )
        site_ids = [f"m_{a.slot}" for a in arm_ranges]
        reached_by_test = {
            t: {f"m_{a.slot}" for a in arm_ranges if a.slot in reached_slots.get(t, set())}
            for t in test_names
        }
        cell_outcomes: dict[tuple[str, str], str] = {}
        for t_name in test_names:
            t_arms, _discarded = filter_mutants_by_reachability(arm_ranges, reached_slots.get(t_name, set()))
            if not t_arms:
                continue
            outcomes = _run_slots_batch(
                test_bin, t_arms, t_name, repo_dir,
                per_mutant_timeout=per_mutant_timeout, build_jobs=build_jobs,
                sandbox_docker=sandbox_docker, docker_image=docker_image,
                test_file=(test_files or {}).get(t_name, ""),
                test_span=(test_spans or {}).get(t_name),
            )
            if outcomes is None:
                continue
            for arm, out in zip(t_arms, outcomes):
                if out.summary == "Unviable":
                    continue
                cell_outcomes[(t_name, f"m_{arm.slot}")] = outcome_to_matrix_cell(out.summary, out.kill_kind)
        matrix = build_kill_matrix(
            test_names, site_ids, cell_outcomes, reached_by_test=reached_by_test, language="rust"
        )
        return True, matrix, "ok"
    finally:
        sut_path.write_bytes(orig_sut)
        if not inject_here:
            helper_path.write_bytes(orig_helper)
