#!/usr/bin/env python3
"""Scoped C# (S, A, C) mutation worker harness using `dotnet test --no-build`.

Enforces:
- HoldoutGuard rejection + AIDev holdout rejection before mutating any repo.
- Scoped line-level deterministic C# mutants inside sut_line_span (boolean/relational/
  logical/return-constant/statement-deletion), always reverting in finally.
- Exact (S, A, C) outcome classification via sac_verdict.classify_sac.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from holdout_guard import HoldoutGuard  # noqa: E402
from sac_verdict import attach_sac_metadata, classify_sac, taint_suspicion_score  # noqa: E402

DEFAULT_BIN = Path(os.environ.get("TEST_AUDIT_BIN", Path(__file__).resolve().parents[2] / "target" / "release" / "test-audit"))
DEFAULT_SCRATCH = Path(os.environ.get("TEST_AUDIT_WORK_DIR", Path(tempfile.gettempdir()) / "test-audit-work"))
MAX_MUTANTS = 14
MAX_SUT_SPAN_LINES = 200
MAX_WHOLE_CLASS_SPAN_LINES = 80
MUTANT_ENV_VAR = "TESTAUDIT_MUTANT_ID"
COV_FILE_ENV_VAR = "TESTAUDIT_COV_FILE"
KILL_MATRIX_SURVIVED = "SURVIVED"
KILL_MATRIX_ASSERT_KILL = "ASSERT_KILL"
KILL_MATRIX_CRASH_OR_TIMEOUT = "CRASH_OR_TIMEOUT"
KILL_MATRIX_OUTCOMES = (
    KILL_MATRIX_SURVIVED,
    KILL_MATRIX_ASSERT_KILL,
    KILL_MATRIX_CRASH_OR_TIMEOUT,
)
COV_HELPER_CS = """
#pragma warning disable
#nullable disable
internal static class __TestAuditCov
{
    public static readonly int Slot = int.TryParse(System.Environment.GetEnvironmentVariable("TESTAUDIT_MUTANT_ID"), out var v) ? v : 0;
    private static readonly string CovFile = System.Environment.GetEnvironmentVariable("TESTAUDIT_COV_FILE");
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<int, byte> Seen = new System.Collections.Concurrent.ConcurrentDictionary<int, byte>();
    private static readonly object Gate = new object();
    public static void Hit(int line)
    {
        if ((Slot == -1 || Slot == 0) && !string.IsNullOrEmpty(CovFile) && Seen.TryAdd(line, 0))
        {
            lock (Gate) { System.IO.File.AppendAllText(CovFile, line + "\\n"); }
        }
    }
    public static void HitSite(int siteId) { Hit(siteId); }
    public static bool HitBool(int line) { Hit(line); return true; }
    public static T HitVal<T>(int line, T value) { Hit(line); return value; }
}
"""

_CS_CAPACITY_RE = re.compile(
    r"\bnew\s+(?:List|Dictionary|StringBuilder)(?:<[^>\n]*>)?\s*\(",
)
_CS_LOGGER_RE = re.compile(
    r"\b(?:_?logger|_?log|ILogger)\.Log[A-Za-z]*\s*\(",
)
_CS_CONFIGURE_AWAIT_RE = re.compile(
    r"\.ConfigureAwait\s*\(\s*(?:false|true)\s*\)",
)
_CS_VSTEST_PASSED_RE = re.compile(r"^\s*Passed\s+([^\s\[]+)", re.MULTILINE)
_CS_VSTEST_FAILED_RE = re.compile(r"^\s*Failed\s+([^\s\[]+)", re.MULTILINE)


def classify_benign_csharp_mutant(
    mutant_or_before: dict[str, Any] | str,
    after: str = "",
    *,
    line_text: str = "",
) -> str | None:
    """Return a benign tag if a C# mutant only affects capacity hints, ILogger calls, or ConfigureAwait(false)."""
    if isinstance(mutant_or_before, dict):
        before = str(mutant_or_before.get("before") or "")
        repl = str(after or mutant_or_before.get("after") or "")
        ctx = str(line_text or mutant_or_before.get("line_text") or "")
    else:
        before = str(mutant_or_before or "")
        repl = str(after or "")
        ctx = str(line_text or "")

    pair_blob = f"{before}\n{repl}"
    before_s = before.strip()
    repl_s = repl.strip()
    is_delete = repl_s in ("", "/* deleted */")

    # Detect ConfigureAwait(false) toggles or removals without masking unrelated edits on the same line.
    if _CS_CONFIGURE_AWAIT_RE.search(pair_blob):
        b_strip = _CS_CONFIGURE_AWAIT_RE.sub("", before_s)
        a_strip = _CS_CONFIGURE_AWAIT_RE.sub("", repl_s)
        if b_strip == a_strip or (is_delete and ".ConfigureAwait(false)" in before_s):
            return "configure_await"
        if re.search(r"\.ConfigureAwait\s*\(\s*false\s*\)", before_s) and re.search(r"\.ConfigureAwait\s*\(\s*true\s*\)", repl_s):
            return "configure_await"

    if _CS_CAPACITY_RE.search(before_s):
        b_norm = re.sub(r"(\bnew\s+(?:List|Dictionary|StringBuilder)(?:<[^>\n]*>)?\s*)\([^)]*\)", r"\1()", before_s)
        a_norm = re.sub(r"(\bnew\s+(?:List|Dictionary|StringBuilder)(?:<[^>\n]*>)?\s*)\([^)]*\)", r"\1()", repl_s)
        if b_norm == a_norm or is_delete:
            return "capacity_hint"
    elif _CS_CAPACITY_RE.search(repl_s):
        b_norm = re.sub(r"(\bnew\s+(?:List|Dictionary|StringBuilder)(?:<[^>\n]*>)?\s*)\([^)]*\)", r"\1()", before_s)
        a_norm = re.sub(r"(\bnew\s+(?:List|Dictionary|StringBuilder)(?:<[^>\n]*>)?\s*)\([^)]*\)", r"\1()", repl_s)
        if b_norm == a_norm:
            return "capacity_hint"

    if _CS_LOGGER_RE.search(before_s) and (is_delete or _CS_LOGGER_RE.search(repl_s)):
        if is_delete or re.sub(r"\.Log[A-Za-z]*\s*\([^)]*\)", ".Log()", before_s) == re.sub(r"\.Log[A-Za-z]*\s*\([^)]*\)", ".Log()", repl_s):
            return "logging_stmt"

    if not before_s and ctx.strip():
        if _CS_CONFIGURE_AWAIT_RE.search(ctx) and (is_delete or "ConfigureAwait" in repl_s):
            return "configure_await"
        if _CS_CAPACITY_RE.search(ctx) and (is_delete or _CS_CAPACITY_RE.search(repl_s)):
            return "capacity_hint"
        if _CS_LOGGER_RE.search(ctx) and is_delete:
            return "logging_stmt"
    return None


def build_cs_release_build_cmd(
    proj: str | Path,
    tfm: str | None = None,
) -> list[str]:
    """Build compile-once Release command with MSBUILD_FAST_FLAGS."""
    cmd = ["dotnet", "build", str(proj)]
    if tfm:
        cmd += ["-f", tfm]
    cmd += ["-c", "Release", "--nologo", "-v", "m", *MSBUILD_FAST_FLAGS]
    return cmd


_CS_BUILD_DLL_RE = re.compile(r"^\s*[^:\r\n]+?\s+->\s+([^\r\n]+?\.dll)\s*$", re.MULTILINE)


def resolve_cs_test_assembly(
    proj: Path,
    tfm: str | None = None,
    *,
    configuration: str = "Release",
    build_stdout: str = "",
    cwd: Path | None = None,
) -> Path | None:
    """Locate compiled test assembly DLL via build stdout, bin/<cfg>/, or msbuild TargetPath."""
    proj_stem_lo = proj.stem.lower()
    proj_base_lo = proj_stem_lo.split(".roslyn", 1)[0]
    proj_dir_lo = proj.parent.name.lower()

    if build_stdout:
        ranked: list[tuple[int, int, Path]] = []
        for idx, raw in enumerate(_CS_BUILD_DLL_RE.findall(build_stdout)):
            cand = Path(raw.strip().strip('"'))
            if not cand.is_file():
                continue
            c_stem_lo = cand.stem.lower()
            c_path_lo = str(cand).replace("\\", "/").lower()
            if c_stem_lo == proj_stem_lo:
                rank = 0
            elif c_stem_lo == proj_base_lo or proj_stem_lo.startswith(c_stem_lo + "."):
                rank = 1
            elif proj_stem_lo in c_path_lo or (proj_dir_lo and proj_dir_lo in c_path_lo):
                rank = 2
            else:
                continue
            ranked.append((rank, -idx, cand))
        if ranked:
            ranked.sort(key=lambda x: (x[0], x[1]))
            return ranked[0][2]

    bin_cfg = proj.parent / "bin" / configuration
    dll_name = f"{proj.stem}.dll"
    if tfm:
        cand = bin_cfg / tfm / dll_name
        if cand.is_file():
            return cand
    elif bin_cfg.is_dir():
        matches = sorted(bin_cfg.glob(f"*/{dll_name}"))
        if matches:
            return matches[0]

    # Fallback for UseArtifactsOutput or custom OutputPath/AssemblyName layouts.
    tp_cmd = [
        "dotnet",
        "msbuild",
        str(proj),
        "-getProperty:TargetPath",
        f"-p:Configuration={configuration}",
    ]
    if tfm:
        tp_cmd.append(f"-p:TargetFramework={tfm}")
    tp_cmd.append("-nologo")
    try:
        tp = _run_dotnet(tp_cmd, cwd=cwd or proj.parent, timeout_sec=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if tp.returncode == 0:
        for line in reversed(tp.stdout.splitlines()):
            cand_txt = line.strip().strip('"')
            if cand_txt.lower().endswith(".dll"):
                cand = Path(cand_txt)
                if cand.is_file():
                    return cand
    return None


def build_cs_vstest_cmd(
    test_assembly: str | Path,
    exact_tests: list[str],
    *,
    logger: str | None = None,
) -> list[str]:
    """Build compile-once dotnet vstest invocation with zero rebuild."""
    if not exact_tests:
        raise ValueError("exact_tests must be non-empty")
    cmd = ["dotnet", "vstest", str(test_assembly), f"/Tests:{','.join(exact_tests)}"]
    if logger:
        cmd.append(f"/Logger:{logger}")
    return cmd


def load_cs_reached_lines(cov_file: Path) -> set[int]:
    """Parse line/site IDs emitted by __TestAuditCov into a set of ints."""
    if not cov_file.is_file():
        return set()
    lines: set[int] = set()
    for raw in cov_file.read_text(encoding="utf-8", errors="replace").splitlines():
        tok = raw.strip()
        if tok.isdigit():
            lines.add(int(tok))
    return lines


def filter_cs_entries_by_reachability(
    entries: list[dict[str, Any]],
    reached_lines: set[int],
) -> tuple[list[dict[str, Any]], int]:
    """Discard schemata entries whose lines were not hit during E = 1 pre-trace."""
    kept: list[dict[str, Any]] = []
    discarded = 0
    for entry in entries:
        if int(entry["line"]) in reached_lines:
            kept.append(entry)
        else:
            discarded += 1
    return kept, discarded


def _cs_outcome_to_matrix_cell(outcome: str) -> str:
    if outcome in ("S", KILL_MATRIX_SURVIVED):
        return KILL_MATRIX_SURVIVED
    if outcome in ("A", KILL_MATRIX_ASSERT_KILL):
        return KILL_MATRIX_ASSERT_KILL
    return KILL_MATRIX_CRASH_OR_TIMEOUT


def parse_vstest_per_test_outcomes(
    output: str,
    tests: list[str],
    *,
    returncode: int = 0,
    test_file: str = "",
    test_span: list[int] | None = None,
) -> dict[str, str]:
    """Parse dotnet vstest stdout into per-test {SURVIVED, ASSERT_KILL, CRASH_OR_TIMEOUT}."""
    results: dict[str, str] = {}
    passed = {m.group(1) for m in _CS_VSTEST_PASSED_RE.finditer(output)}
    failed_matches = list(_CS_VSTEST_FAILED_RE.finditer(output))
    failed_blocks: dict[str, str] = {}
    for idx, m in enumerate(failed_matches):
        start = m.start()
        end = failed_matches[idx + 1].start() if idx + 1 < len(failed_matches) else len(output)
        failed_blocks[m.group(1)] = output[start:end]

    for t in tests:
        short = t.rsplit(".", 1)[-1]
        matched_fail = next((k for k in failed_blocks if k == t or k.endswith("." + short) or k == short), None)
        if matched_fail is not None:
            cls = classify_dotnet_outcome(1, failed_blocks[matched_fail], test_file=test_file, test_span=test_span)
            results[t] = _cs_outcome_to_matrix_cell(cls)
            continue
        matched_pass = any(k == t or k.endswith("." + short) or k == short for k in passed)
        if matched_pass:
            results[t] = KILL_MATRIX_SURVIVED
            continue
        # Fallback to overall returncode when vstest omits per-test lines.
        cls = classify_dotnet_outcome(returncode, output, test_file=test_file, test_span=test_span)
        results[t] = _cs_outcome_to_matrix_cell(cls)
    return results


def build_cs_kill_matrix(
    test_names: list[str],
    site_ids: list[str],
    cell_outcomes: dict[tuple[str, str], str],
    *,
    reached_by_test: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Build C# multi-test kill matrix K[T_i, m_j] over {SURVIVED, ASSERT_KILL, CRASH_OR_TIMEOUT}."""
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
        "language": "csharp",
        "tests": list(test_names),
        "mutants": list(site_ids),
        "matrix": matrix,
        "counts": counts,
        "unreached_cells": unreached_cells,
    }


def serialize_cs_kill_matrix(matrix: dict[str, Any]) -> str:
    """Serialize C# kill matrix deterministically as JSON."""
    return json.dumps(matrix, sort_keys=True)


def run_cs_schemata_matrix_for_tests(
    repo_dir: Path,
    proj: Path,
    sut_path: Path,
    test_names: list[str],
    mutants: list[dict[str, Any]],
    *,
    tfm: str | None = None,
    timeout_sec: int = 90,
    build_timeout_sec: int = 180,
) -> tuple[bool, dict[str, Any], str]:
    """Compile once in Release, E=1 pre-trace via COV_FILE, probe reached sites with vstest."""
    if not test_names or not mutants:
        return True, build_cs_kill_matrix(test_names, [], {}), "empty_input"
    orig_bytes = sut_path.read_bytes()
    orig_src = orig_bytes.decode("utf-8", errors="replace")
    schemata_src, entries = generate_cs_schemata(orig_src, mutants)
    if not entries:
        return True, build_cs_kill_matrix(test_names, [], {}), "no_schemata_mutants"
    try:
        sut_path.write_text(schemata_src, encoding="utf-8")
        bp = _run_dotnet(build_cs_release_build_cmd(proj, tfm=tfm), cwd=repo_dir, timeout_sec=build_timeout_sec)
        if bp.returncode != 0:
            return False, build_cs_kill_matrix(test_names, [], {}), "schemata_build_failed"
        test_asm = resolve_cs_test_assembly(
            proj,
            tfm=tfm,
            configuration="Release",
            build_stdout=(bp.stdout or "") + "\n" + (bp.stderr or ""),
            cwd=repo_dir,
        )
        if test_asm is None:
            return False, build_cs_kill_matrix(test_names, [], {}), "missing_test_assembly"

        reached_lines_by_test: dict[str, set[int]] = {}
        with tempfile.TemporaryDirectory(prefix="cscovtrace_") as tmp:
            tmp_path = Path(tmp)
            for idx, t_name in enumerate(test_names):
                cov_file = tmp_path / f"cov_{idx}.txt"
                cov_p = _run_dotnet(
                    build_cs_vstest_cmd(test_asm, [t_name]),
                    cwd=repo_dir,
                    timeout_sec=timeout_sec,
                    extra_env={MUTANT_ENV_VAR: "0", COV_FILE_ENV_VAR: str(cov_file)},
                )
                if _dotnet_test_passed(cov_p.stdout + cov_p.stderr, cov_p.returncode):
                    reached_lines_by_test[t_name] = load_cs_reached_lines(cov_file)
                else:
                    reached_lines_by_test[t_name] = set()

        site_ids = [f"m_{e['slot']}" for e in entries]
        reached_by_test = {
            t: {f"m_{e['slot']}" for e in entries if int(e["line"]) in reached_lines_by_test.get(t, set())}
            for t in test_names
        }
        cell_outcomes: dict[tuple[str, str], str] = {}
        for entry in entries:
            sid = f"m_{entry['slot']}"
            reaching_tests = [t for t in test_names if int(entry["line"]) in reached_lines_by_test.get(t, set())]
            if not reaching_tests:
                continue
            try:
                mp = _run_dotnet(
                    build_cs_vstest_cmd(test_asm, reaching_tests),
                    cwd=repo_dir,
                    timeout_sec=timeout_sec,
                    extra_env={MUTANT_ENV_VAR: str(entry["slot"])},
                )
                per_test = parse_vstest_per_test_outcomes(
                    mp.stdout + mp.stderr, reaching_tests, returncode=mp.returncode
                )
            except subprocess.TimeoutExpired:
                per_test = {t: KILL_MATRIX_CRASH_OR_TIMEOUT for t in reaching_tests}
            for t_name, cell in per_test.items():
                cell_outcomes[(t_name, sid)] = cell

        return True, build_cs_kill_matrix(test_names, site_ids, cell_outcomes, reached_by_test=reached_by_test), "ok"
    finally:
        sut_path.write_bytes(orig_bytes)
CS_MOCK_RE = re.compile(r"\b(Mock<|Substitute\.For|FakeItEasy|A\.Fake)\b")
CS_NO_TEST_RE = re.compile(r"(No test matches|Total tests:\s*0\b)", re.IGNORECASE)
CS_PASSED_RE = re.compile(r"\bPassed\b", re.IGNORECASE)
CS_TFM_BLOCK_RE = re.compile(r"<TargetFrameworks?>(.*?)</TargetFrameworks?>", re.IGNORECASE | re.DOTALL)
CS_LINUX_TFM_RE = re.compile(r"^net(6|7|8|9|10|11)\.0$", re.IGNORECASE)
_TFM_PREF_ORDER = {"net10.0": 0, "net9.0": 1, "net8.0": 2, "net7.0": 3, "net6.0": 4, "net11.0": 5}

MSBUILD_NO_ZOMBIE_ENV = {
    "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    "DOTNET_NOLOGO": "1",
    "DOTNET_BUILDD_DISABLE": "1",
    "DOTNET_CLI_USE_MSBUILD_SERVER": "0",
    "DOTNET_CLI_DO_NOT_USE_MSBUILD_SERVER": "1",
    "MSBUILDDISABLENODEREUSE": "1",
    "DOTNET_gcServer": "0",
    "DOTNET_ROLL_FORWARD": "Major",
    "UseSharedCompilation": "false",
}
MSBUILD_FAST_FLAGS = [
    "-p:RunAnalyzers=false",
    "-p:RunAnalyzersDuringBuild=false",
    "-p:EnforceCodeStyleInBuild=false",
    "-p:GenerateDocumentationFile=false",
    "-p:UseSharedCompilation=false",
    "-p:TreatWarningsAsErrors=false",
    "-p:WarningsNotAsErrors=",
    "-p:NoWarn=CS0162%3BCS0168%3BCS0219%3BCS1591",
    "/nr:false",
    "-m:2",
]

CS_ASSERT_RE = re.compile(
    r"(Xunit\.Sdk|AssertionException|AssertFailedException|FluentAssertions|Shouldly|Assert\.|Expected:|Actual:|Throws|ThrowAsync|ExpectedException|did not throw)",
    re.IGNORECASE,
)
CS_TEST_FRAME_RE = re.compile(r"in\s+[^\n]*Tests?\.cs:line\s+\d+", re.IGNORECASE)
CS_CRASH_RE = re.compile(
    r"(NullReferenceException|ArgumentNullException|ArgumentException|InvalidOperationException|IndexOutOfRangeException|KeyNotFoundException|DivideByZeroException|FormatException|TimeoutException)",
    re.IGNORECASE,
)
CS_COMPILE_ERR_RE = re.compile(r"error\s+CS\d+", re.IGNORECASE)

_CS_REL_SWAPS: list[tuple[str, str]] = [
    ("==", "!="),
    ("!=", "=="),
    ("<=", "<"),
    (">=", ">"),
    (" < ", " <= "),
    (" > ", " >= "),
    (" && ", " || "),
    (" || ", " && "),
]
_CS_IF_RE = re.compile(r"^(\s*(?:else\s+)?if\s*\()(.+)(\)\s*(?:\{)?\s*)$")
_CS_VAR_RE = re.compile(r"^(\s*var\s+[A-Za-z_][A-Za-z0-9_]*\s*=\s*)(.+)(;\s*)$")
_CS_TYPED_LOCAL_RE = re.compile(
    r"^(\s*(?:(?:scoped|using)\s+)?[\w<>\[\],\.\?]+\s+[A-Za-z_][A-Za-z0-9_]*\s*=\s*)(.+)(;\s*)$"
)
_CS_TYPED_LOCAL_KW_HEAD_RE = re.compile(
    r"^(?:return|throw|await|yield|new|case|default|const|ref|out|in|static|public|private|internal|protected|readonly|volatile|override|virtual|abstract|sealed|async|extern|unsafe|partial|else|do|try|catch|finally|if|for|foreach|while|switch|lock|fixed|checked|unchecked)\b"
)
_CS_TYPED_LOCAL_STMT_RE = re.compile(
    r"^(?:(?:readonly|ref|scoped|using)\s+)*[\w<>\[\],\.\?]+\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:=|;)"
)
_CS_EXPR_BODY_RE = re.compile(
    r"^(\s*(?:(?:public|private|protected|internal|static|virtual|override|sealed|new|async|extern|unsafe|partial)\s+)*(?:[\w<>\[\],\.\?]+\s+)+[\w\.<>\[\]]+\s*(?:\([^;{}]*\))?\s*=>\s*)(.+)(;\s*)$"
)
_CS_SWITCH_ARM_RE = re.compile(
    r"^(\s*[^;{}]+?\s*=>\s*)(.+)(,\s*)$"
)
_CS_SWITCH_ARM_KW_HEAD_RE = re.compile(
    r"^(?:public|private|protected|internal|static|var|readonly|const|return|throw|using|namespace|class|struct|record|interface|enum)\b"
)
_CS_IF_UNSAFE_RE = re.compile(r"\bout\s+|\bis\s+(?!null\b|not\s+null\b|true\b|false\b)\w+\s+[A-Za-z_]")
_CS_VAR_UNSAFE_RE = re.compile(r"(Span|stackalloc|\bref\s+|\bout\s+|=>|new\s*\()")
_CS_DECL_HEADER_RE = re.compile(
    r"^(?:(?:public|private|protected|internal|static|abstract|sealed|partial|readonly|ref|record|unsafe|new|file)\s+)*(?:class|struct|record|interface|enum)\b"
)
_CS_IS_NULL_SWAPS: list[tuple[str, str]] = [
    (" is not null", " is null"),
    (" is null", " is not null"),
    (" is not true", " is true"),
    (" is true", " is not true"),
    (" is not false", " is false"),
    (" is false", " is not false"),
]
_CS_ARITH_SWAPS: list[tuple[str, str]] = [
    (" + ", " - "),
    (" - ", " + "),
]


def _prev_nonempty_code_line(lines: list[str], ln: int) -> str:
    """Return stripped text of nearest preceding non-empty, non-comment line (1-indexed ln)."""
    for idx in range(ln - 2, -1, -1):
        s = lines[idx].strip()
        if not s or s.startswith("//") or s.startswith("/*") or s.startswith("*"):
            continue
        return s
    return ""


def _is_continuation_prev(prev: str) -> bool:
    if not prev:
        return False
    if prev.startswith("[") and prev.endswith("]"):
        return False
    if prev.endswith(("=>", ",", "(", "=", "?", ":", "&&", "||", "??", "+", "-", "*", "/", "|", "&")):
        return True
    if not prev.endswith(("{", "}", ";", "]")):
        return True
    return False


def _is_const_or_non_mutable_header(stripped: str) -> bool:
    if re.search(r"\bconst\b", stripped):
        return True
    if stripped.startswith(("[", "using ", "namespace ", "case ", "default:", "{", "}")):
        return True
    if _CS_DECL_HEADER_RE.match(stripped):
        return True
    return False


def _mutate_cs_expr(expr: str, *, allow_arith: bool = True, allow_num: bool = False, allow_coalesce_default: bool = True) -> list[tuple[str, str]]:
    """Return deterministic (op_name, mutated_expr) flips for a C# value expression."""
    out: list[tuple[str, str]] = []
    e_strip = expr.strip()
    if not e_strip or e_strip.startswith("throw "):
        return out
    if allow_num:
        if e_strip in ("true", "false"):
            out.append(("boolean-flip", "false" if e_strip == "true" else "true"))
            return out
        m_num = re.fullmatch(r"-?\d+", e_strip)
        if m_num:
            out.append(("return-constant", "0" if m_num.group(0) != "0" else "1"))
            return out
    for old, new in _CS_IS_NULL_SWAPS:
        if old in expr:
            rep = _replace_outside_strings(expr, old, new)
            if rep is not None:
                out.append(("null-check-flip", rep))
                break
    for old, new in _CS_REL_SWAPS:
        if old in expr:
            rep = _replace_outside_strings(expr, old, new)
            if rep is not None:
                out.append(("relational-logical-flip", rep))
                break
    if allow_arith:
        for old, new in _CS_ARITH_SWAPS:
            if old in expr:
                rep = _replace_outside_strings(expr, old, new)
                if rep is not None:
                    out.append(("arith-flip", rep))
                    break
    if "true" in expr:
        rep = _replace_outside_strings(expr, "true", "false", word_boundary=True)
        if rep is not None:
            out.append(("boolean-flip", rep))
    elif "false" in expr:
        rep = _replace_outside_strings(expr, "false", "true", word_boundary=True)
        if rep is not None:
            out.append(("boolean-flip", rep))
    if allow_coalesce_default and " ?? " in expr and "??=" not in expr:
        rep = _replace_outside_strings(expr, " ?? ", " ?? ")
        if rep is not None:
            out.append(("null-coalesce-default", "default!"))
    return out


def _parens_balanced(expr: str) -> bool:
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def has_cs_mocks(rec: dict[str, Any] | None) -> bool:
    if not rec:
        return False
    if int((rec.get("static_signals") or {}).get("mock_setups", 0)) >= 1:
        return True
    blob = rec.get("test_code_normalized", "") + "\n" + "\n".join(rec.get("inlined_helpers") or [])
    return CS_MOCK_RE.search(blob) is not None


def pick_linux_tfm(proj: Path) -> str | None:
    """Return a preferred Linux TFM when proj is multi-targeted, else None."""
    try:
        txt = proj.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    tfms: list[str] = []
    is_multi = False
    for m in CS_TFM_BLOCK_RE.finditer(txt):
        raw = m.group(1)
        if ";" in raw or "TargetFrameworks" in m.group(0):
            is_multi = True
        for part in raw.split(";"):
            t = part.strip()
            if t:
                tfms.append(t)
    if not is_multi:
        return None
    linux_tfms = [t for t in tfms if CS_LINUX_TFM_RE.match(t)]
    if not linux_tfms:
        return None
    linux_tfms.sort(key=lambda t: _TFM_PREF_ORDER.get(t.lower(), 99))
    return linux_tfms[0]


def _dotnet_test_passed(output: str, returncode: int) -> bool:
    if returncode != 0:
        return False
    if CS_NO_TEST_RE.search(output):
        return False
    return CS_PASSED_RE.search(output) is not None


def _cs_frame_in_test_span(frame_line: str, test_file: str = "", test_span: list[int] | None = None) -> bool:
    if test_file:
        t_name = Path(test_file.replace("\\", "/")).name
        m = re.search(r"in\s+[^\n]*[/\\]?([^/\\:\n]+\.cs):line\s+(\d+)", frame_line, re.IGNORECASE)
        if m and m.group(1).lower() == t_name.lower():
            if test_span and len(test_span) == 2 and test_span[0] > 0 and test_span[1] >= test_span[0]:
                return int(test_span[0]) <= int(m.group(2)) <= int(test_span[1])
            return True
    return CS_TEST_FRAME_RE.search(frame_line) is not None


def classify_dotnet_outcome(
    returncode: int,
    output: str,
    *,
    test_file: str = "",
    test_span: list[int] | None = None,
) -> str:
    if returncode == 0:
        return "S"
    if CS_COMPILE_ERR_RE.search(output):
        return "invalid"
    if CS_ASSERT_RE.search(output):
        return "A"
    first_frame = re.search(r"^\s*at\s+[^\n]+", output, re.MULTILINE)
    if first_frame and _cs_frame_in_test_span(first_frame.group(0), test_file, test_span):
        return "A"
    if CS_CRASH_RE.search(output):
        return "C"
    return "C"


def _cs_all_outcome(rec: dict[str, Any], m: dict[str, Any], outcome: str) -> dict[str, Any] | None:
    """Behavioral-only all_mutant_outcomes entry for one evaluated covered mutant."""
    if not m.get("is_vb"):
        return None
    verdict = {"S": "SURVIVED", "A": "ASSERT_KILL", "C": "CRASH_KILL"}.get(outcome)
    if not verdict:
        return None
    entry = {
        "file": str(rec.get("sut_file_path") or ""),
        "line": m.get("line"),
        "op": str(m.get("op") or ""),
        "before": str(m.get("before") or "")[:500],
        "after": str(m.get("after") or "")[:500],
        "verdict": verdict,
    }
    benign_tag = classify_benign_csharp_mutant(entry)
    if benign_tag is not None:
        entry["benign_tag"] = benign_tag
    return entry


def _replace_outside_strings(line: str, old: str, new: str, *, word_boundary: bool = False) -> str | None:
    """Replace the first occurrence of `old` outside C# string/char literals and // comments."""
    n = len(line)
    m = len(old)
    i = 0
    in_str: str | None = None
    verbatim = False
    while i < n:
        ch = line[i]
        if in_str is not None:
            if in_str == '"' and verbatim:
                if ch == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        i += 2
                        continue
                    in_str = None
                    verbatim = False
            else:
                if ch == "\\":
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
            i += 1
            continue
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        if ch == "@" and i + 1 < n and line[i + 1] == '"':
            in_str = '"'
            verbatim = True
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            verbatim = False
            i += 1
            continue
        if line.startswith(old, i):
            if word_boundary:
                prev_ok = i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_")
                next_ok = (i + m) >= n or not (line[i + m].isalnum() or line[i + m] == "_")
                if not (prev_ok and next_ok):
                    i += 1
                    continue
            return line[:i] + new + line[i + m :]
        i += 1
    return None


def _select_cs_sut_span(rec: dict[str, Any]) -> tuple[list[int] | None, str | None]:
    """Prefer resolved method spans (<=200 lines); only allow compact whole-class spans (<=80 lines)."""
    sut_file = str(rec.get("sut_file_path") or "").replace("\\", "/")
    method_spans: list[list[int]] = []
    class_spans: list[list[int]] = []
    for s in rec.get("resolved_sut") or []:
        spath = str(s.get("path") or "").replace("\\", "/")
        if sut_file and spath and spath != sut_file and not spath.endswith("/" + sut_file) and not sut_file.endswith("/" + spath):
            continue
        sp = s.get("line_span")
        if not sp or len(sp) != 2 or int(sp[0]) <= 0 or int(sp[1]) < int(sp[0]):
            continue
        pair = [int(sp[0]), int(sp[1])]
        if "." in str(s.get("symbol") or ""):
            method_spans.append(pair)
        else:
            class_spans.append(pair)

    if method_spans:
        good = [p for p in method_spans if (p[1] - p[0]) <= MAX_SUT_SPAN_LINES]
        if not good:
            size = min(p[1] - p[0] for p in method_spans)
            return None, f"span_too_large_{size}"
        lo = min(p[0] for p in good)
        hi = max(p[1] for p in good)
        if (hi - lo) <= MAX_SUT_SPAN_LINES:
            return [lo, hi], None
        return good[0], None

    fallback_sp = rec.get("sut_line_span")
    if not class_spans and fallback_sp and len(fallback_sp) == 2 and int(fallback_sp[0]) > 0 and int(fallback_sp[1]) >= int(fallback_sp[0]):
        class_spans.append([int(fallback_sp[0]), int(fallback_sp[1])])

    if not class_spans:
        return None, "missing_sut_span"
    good_cls = [p for p in class_spans if (p[1] - p[0]) <= MAX_WHOLE_CLASS_SPAN_LINES]
    if good_cls:
        return good_cls[0], None
    size = min(p[1] - p[0] for p in class_spans)
    return None, f"span_too_large_{size}"


def generate_cs_mutants(src: str, span: list[int] | None) -> list[dict[str, Any]]:
    lines = src.splitlines(keepends=True)
    lo = max(1, int(span[0])) if span and len(span) == 2 and span[0] > 0 else 1
    hi = min(len(lines), int(span[1])) if span and len(span) == 2 and span[1] >= lo else len(lines)
    mutants: list[dict[str, Any]] = []
    for ln in range(lo, hi + 1):
        line = lines[ln - 1]
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("/*"):
            continue
        if _is_const_or_non_mutable_header(stripped):
            continue
        # Skip optional parameter lines inside method signatures (no terminating ';', '{', '}', or switch-arm ',')
        if stripped.endswith(")") and "=" in stripped and not stripped.startswith(("if ", "if(", "else if", "while ", "for ", "foreach ")):
            continue
        line_no_nl = line.rstrip("\r\n")
        nl = "\n" if line.endswith("\n") else ""

        # Modern C#: single-line expression-bodied member (<decl> => <expr>;)
        m_eb = _CS_EXPR_BODY_RE.match(line_no_nl)
        if m_eb and _parens_balanced(m_eb.group(1)) and _parens_balanced(m_eb.group(2)) and "=>" not in m_eb.group(2):
            prefix, orig_expr, suffix = m_eb.group(1), m_eb.group(2), m_eb.group(3)
            if not orig_expr.strip().startswith("throw ") and not _CS_VAR_UNSAFE_RE.search(orig_expr) and not re.search(r"\bref\b", prefix):
                is_void = re.search(r"\bvoid\b", prefix) is not None
                flips = _mutate_cs_expr(orig_expr, allow_arith=not is_void, allow_num=not is_void, allow_coalesce_default=not is_void)
                for op_name, mut_expr in flips:
                    mut_line = f"{prefix}{mut_expr}{suffix}{nl}"
                    mutants.append({
                        "line": ln,
                        "op": op_name,
                        "is_vb": not is_void,
                        "is_ret": not is_void,
                        "before": stripped[:160],
                        "after": mut_line.strip()[:160],
                        "new_line": mut_line,
                        "mut_expr": mut_expr,
                    })
                if is_void:
                    mutants.append({
                        "line": ln,
                        "op": "delete-statement",
                        "is_vb": False,
                        "is_ret": False,
                        "before": stripped[:160],
                        "after": "/* deleted */",
                        "new_line": f"{prefix}/* deleted */{suffix}{nl}",
                        "mut_expr": "",
                    })
                elif orig_expr.strip() not in ("default", "default!", "null"):
                    mut_line = f"{prefix}default!{suffix}{nl}"
                    mutants.append({
                        "line": ln,
                        "op": "return-default",
                        "is_vb": True,
                        "is_ret": True,
                        "before": stripped[:160],
                        "after": mut_line.strip()[:160],
                        "new_line": mut_line,
                        "mut_expr": "default!",
                    })
                continue

        # Modern C#: single-line switch expression arm (<pattern> => <expr>,)
        m_sw = _CS_SWITCH_ARM_RE.match(line_no_nl)
        if m_sw and not _CS_SWITCH_ARM_KW_HEAD_RE.match(stripped) and _parens_balanced(m_sw.group(2)) and "=>" not in m_sw.group(2):
            prefix, orig_expr, suffix = m_sw.group(1), m_sw.group(2), m_sw.group(3)
            if not orig_expr.strip().startswith("throw ") and not _CS_VAR_UNSAFE_RE.search(orig_expr):
                for op_name, mut_expr in _mutate_cs_expr(orig_expr, allow_arith=True, allow_num=True, allow_coalesce_default=False):
                    mut_line = f"{prefix}{mut_expr}{suffix}{nl}"
                    mutants.append({
                        "line": ln,
                        "op": op_name,
                        "is_vb": True,
                        "is_ret": False,
                        "before": stripped[:160],
                        "after": mut_line.strip()[:160],
                        "new_line": mut_line,
                        "mut_expr": mut_expr,
                    })
                continue

        # Return literal replacements
        m_ret_bool = re.search(r"\breturn\s+(true|false)\s*;", line)
        if m_ret_bool:
            old = m_ret_bool.group(1)
            new = "false" if old == "true" else "true"
            mutants.append({
                "line": ln,
                "op": "return-bool-flip",
                "is_vb": True,
                "is_ret": True,
                "before": stripped[:160],
                "after": line.replace(f"return {old}", f"return {new}", 1).strip()[:160],
                "new_line": line.replace(f"return {old}", f"return {new}", 1),
            })
            continue
        m_ret_num = re.search(r"\breturn\s+(-?\d+)\s*;", line)
        if m_ret_num:
            old = m_ret_num.group(1)
            new = "0" if old != "0" else "1"
            mutants.append({
                "line": ln,
                "op": "return-constant",
                "is_vb": True,
                "is_ret": True,
                "before": stripped[:160],
                "after": line.replace(f"return {old}", f"return {new}", 1).strip()[:160],
                "new_line": line.replace(f"return {old}", f"return {new}", 1),
            })
        elif stripped.startswith("return ") and stripped.endswith(";") and "return;" not in stripped:
            mutants.append({
                "line": ln,
                "op": "return-default",
                "is_vb": True,
                "is_ret": True,
                "before": stripped[:160],
                "after": line[: len(line) - len(line.lstrip())] + "return default!;",
                "new_line": line[: len(line) - len(line.lstrip())] + "return default!;\n",
            })
        # is null / is not null / is true / is false flips
        for old, new in _CS_IS_NULL_SWAPS:
            if old in stripped:
                rep = _replace_outside_strings(line, old, new)
                if rep is not None:
                    mutants.append({
                        "line": ln,
                        "op": "null-check-flip",
                        "is_vb": True,
                        "is_ret": False,
                        "before": stripped[:160],
                        "after": rep.strip()[:160],
                        "new_line": rep,
                    })
                    break
        # Relational / logical flips strictly outside string/char literals
        for old, new in _CS_REL_SWAPS:
            if old in stripped:
                rep = _replace_outside_strings(line, old, new)
                if rep is not None:
                    mutants.append({
                        "line": ln,
                        "op": "relational-logical-flip",
                        "is_vb": True,
                        "is_ret": False,
                        "before": stripped[:160],
                        "after": rep.strip()[:160],
                        "new_line": rep,
                    })
                    break
        # Arithmetic + / - flip on value lines (return / var / typed local decl)
        if stripped.startswith("return ") or _CS_VAR_RE.match(line_no_nl) or (
            _CS_TYPED_LOCAL_RE.match(line_no_nl) and not _CS_TYPED_LOCAL_KW_HEAD_RE.match(stripped)
        ):
            for old, new in _CS_ARITH_SWAPS:
                if old in stripped:
                    rep = _replace_outside_strings(line, old, new)
                    if rep is not None:
                        mutants.append({
                            "line": ln,
                            "op": "arith-flip",
                            "is_vb": True,
                            "is_ret": stripped.startswith("return "),
                            "before": stripped[:160],
                            "after": rep.strip()[:160],
                            "new_line": rep,
                        })
                        break
        # Simple true/false literal flip outside return and strings
        if "true" in stripped and not stripped.startswith("return "):
            rep = _replace_outside_strings(line, "true", "false", word_boundary=True)
            if rep is not None:
                mutants.append({
                    "line": ln,
                    "op": "boolean-flip",
                    "is_vb": True,
                    "is_ret": False,
                    "before": stripped[:160],
                    "after": rep.strip()[:160],
                    "new_line": rep,
                })
        elif "false" in stripped and not stripped.startswith("return "):
            rep = _replace_outside_strings(line, "false", "true", word_boundary=True)
            if rep is not None:
                mutants.append({
                    "line": ln,
                    "op": "boolean-flip",
                    "is_vb": True,
                    "is_ret": False,
                    "before": stripped[:160],
                    "after": rep.strip()[:160],
                    "new_line": rep,
                })
        # Statement deletion for non-return simple statements (never typed local decls or const/continuation lines)
        if (
            stripped.endswith(";")
            and not stripped.startswith(("return ", "var ", "if ", "else", "for ", "while ", "throw ", "yield ", "case ", "default:", ".", ")", "?", ":", "&&", "||", "??", "=>"))
            and not _CS_TYPED_LOCAL_STMT_RE.match(stripped)
            and not _is_continuation_prev(_prev_nonempty_code_line(lines, ln))
        ):
            indent = line[: len(line) - len(line.lstrip())]
            mutants.append({
                "line": ln,
                "op": "delete-statement",
                "is_vb": False,
                "is_ret": False,
                "before": stripped[:160],
                "after": "/* deleted */",
                "new_line": f"{indent}/* deleted */\n",
            })
    # Prioritize non-crashing relational/logical/boolean/literal mutants before return-default and deletions
    vb_strong = [m for m in mutants if m["is_vb"] and m["op"] != "return-default"]
    vb_ret_def = [m for m in mutants if m["is_vb"] and m["op"] == "return-default"]
    dl = [m for m in mutants if not m["is_vb"]]
    return (vb_strong + vb_ret_def + dl)[:MAX_MUTANTS]


def _is_wrappable_stmt(stripped: str) -> bool:
    if not stripped.endswith(";"):
        return False
    if re.search(r"\bconst\b", stripped.split("=", 1)[0]):
        return False
    if stripped.startswith((
        "var ", "const ", "if ", "else", "for ", "foreach ", "while ", "using ",
        "case ", "default:", "{", "}", "public ", "private ", "internal ", "protected ",
        "static ", "readonly ", "event ", "delegate ", "return;", "throw ", "yield ",
        "get;", "get ", "set;", "set ", "init;", "init ",
        ".", ")", "?", ":", "&&", "||", "??", "=>",
    )):
        return False
    if "=> " in stripped and not stripped.startswith("return "):
        return False
    if "{ get;" in stripped or "{get;" in stripped:
        return False
    if not stripped.startswith("return ") and _CS_TYPED_LOCAL_STMT_RE.match(stripped):
        return False
    return stripped.count("(") == stripped.count(")") and stripped.count("{") == stripped.count("}")


def generate_cs_schemata(src: str, mutants: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Wrap eligible single-line mutants with __TestAuditCov slot gates and coverage probe.

    Returns (instrumented_src, schemata_entries_with_slot).
    """
    lines = src.splitlines(keepends=True)
    by_line: dict[int, list[dict[str, Any]]] = {}
    for m in mutants:
        ln = int(m["line"])
        if 1 <= ln <= len(lines):
            by_line.setdefault(ln, []).append(m)

    entries: list[dict[str, Any]] = []
    next_slot = 1
    out_lines = list(lines)
    for ln, line_muts in sorted(by_line.items()):
        orig = lines[ln - 1]
        stripped = orig.strip()
        nl = "\n" if orig.endswith("\n") else ""

        orig_no_nl = orig.rstrip("\r\n")
        if re.search(r"\bconst\b", stripped.split("=", 1)[0]):
            continue
        prev_stripped = _prev_nonempty_code_line(lines, ln)

        # Branch A: single-line if (...) / else if (...) with ternary condition gate
        m_if = _CS_IF_RE.match(orig_no_nl)
        if m_if and _parens_balanced(m_if.group(2)) and not any(ch in m_if.group(2) for ch in ";{}") and not _CS_IF_UNSAFE_RE.search(m_if.group(2)):
            prefix, orig_cond, suffix = m_if.group(1), m_if.group(2), m_if.group(3)
            cond_entries: list[tuple[int, str, dict[str, Any]]] = []
            for m in line_muts:
                mm = _CS_IF_RE.match(m["new_line"].rstrip("\r\n"))
                if mm and mm.group(1) == prefix and mm.group(3) == suffix:
                    cond_entries.append((next_slot, mm.group(2), m))
                    next_slot += 1
            if cond_entries:
                expr = f"(__TestAuditCov.HitBool({ln}) && ({orig_cond}))"
                for slot, mut_cond, m in reversed(cond_entries):
                    expr = f"__TestAuditCov.Slot == {slot} ? ({mut_cond}) : ({expr})"
                    entries.append({**m, "slot": slot})
                out_lines[ln - 1] = f"{prefix}{expr}{suffix}{nl}"
                continue

        # Branch B: single-line var x = <rhs>; or typed local declaration <Type> x = <rhs>;
        m_var = _CS_VAR_RE.match(orig_no_nl)
        m_var_re = _CS_VAR_RE
        if m_var is None and not _CS_TYPED_LOCAL_KW_HEAD_RE.match(stripped) and not _is_continuation_prev(prev_stripped):
            m_var = _CS_TYPED_LOCAL_RE.match(orig_no_nl)
            m_var_re = _CS_TYPED_LOCAL_RE
        if m_var and _parens_balanced(m_var.group(2)) and not _CS_VAR_UNSAFE_RE.search(m_var.group(2)) and not m_var.group(2).strip().startswith("throw "):
            prefix, orig_rhs, suffix = m_var.group(1), m_var.group(2), m_var.group(3)
            rhs_entries: list[tuple[int, str, dict[str, Any]]] = []
            for m in line_muts:
                mm = m_var_re.match(m["new_line"].rstrip("\r\n"))
                if mm and mm.group(1) == prefix and mm.group(3) == suffix:
                    rhs_entries.append((next_slot, mm.group(2), m))
                    next_slot += 1
            if rhs_entries:
                expr = f"__TestAuditCov.HitVal({ln}, ({orig_rhs}))"
                for slot, mut_rhs, m in reversed(rhs_entries):
                    expr = f"__TestAuditCov.Slot == {slot} ? ({mut_rhs}) : ({expr})"
                    entries.append({**m, "slot": slot})
                out_lines[ln - 1] = f"{prefix}{expr}{suffix}{nl}"
                continue

        # Branch D: single-line expression-bodied member (<decl> => <expr>;)
        m_eb = _CS_EXPR_BODY_RE.match(orig_no_nl)
        if m_eb and _parens_balanced(m_eb.group(1)) and _parens_balanced(m_eb.group(2)) and "=>" not in m_eb.group(2) and not re.search(r"\bref\b", m_eb.group(1)) and not _CS_VAR_UNSAFE_RE.search(m_eb.group(2)) and not m_eb.group(2).strip().startswith("throw "):
            prefix, orig_expr, suffix = m_eb.group(1), m_eb.group(2), m_eb.group(3)
            is_void = re.search(r"\bvoid\b", prefix) is not None
            eb_entries: list[tuple[int, str, dict[str, Any]]] = []
            for m in line_muts:
                if "mut_expr" in m:
                    eb_entries.append((next_slot, str(m["mut_expr"]), m))
                    next_slot += 1
                else:
                    mm = _CS_EXPR_BODY_RE.match(m["new_line"].rstrip("\r\n"))
                    if mm and mm.group(1) == prefix and mm.group(3) == suffix:
                        eb_entries.append((next_slot, mm.group(2), m))
                        next_slot += 1
            if eb_entries:
                if is_void:
                    head = re.sub(r"\s*=>\s*$", " ", prefix)
                    chain_parts: list[str] = []
                    for idx, (slot, mut_expr, m) in enumerate(eb_entries):
                        kw = "if" if idx == 0 else "else if"
                        body = f"{mut_expr};" if mut_expr.strip() else "/* deleted */"
                        chain_parts.append(f"{kw} (__TestAuditCov.Slot == {slot}) {{ {body} }}")
                        entries.append({**m, "slot": slot})
                    chain_parts.append(f"else if (__TestAuditCov.Slot == -1 || __TestAuditCov.Slot == 0) {{ __TestAuditCov.Hit({ln}); {orig_expr}; }}")
                    chain_parts.append(f"else {{ {orig_expr}; }}")
                    out_lines[ln - 1] = f"{head}{{ {' '.join(chain_parts)} }}{nl}"
                else:
                    expr = f"__TestAuditCov.HitVal({ln}, ({orig_expr}))"
                    for slot, mut_expr, m in reversed(eb_entries):
                        expr = f"__TestAuditCov.Slot == {slot} ? ({mut_expr}) : ({expr})"
                        entries.append({**m, "slot": slot})
                    out_lines[ln - 1] = f"{prefix}({expr}){suffix}{nl}"
                continue

        # Branch E: single-line switch expression arm (<pattern> => <expr>,)
        m_sw = _CS_SWITCH_ARM_RE.match(orig_no_nl)
        if m_sw and not _CS_SWITCH_ARM_KW_HEAD_RE.match(stripped) and _parens_balanced(m_sw.group(2)) and "=>" not in m_sw.group(2) and not _CS_VAR_UNSAFE_RE.search(m_sw.group(2)) and not m_sw.group(2).strip().startswith("throw "):
            prefix, orig_expr, suffix = m_sw.group(1), m_sw.group(2), m_sw.group(3)
            sw_entries: list[tuple[int, str, dict[str, Any]]] = []
            for m in line_muts:
                if "mut_expr" in m:
                    sw_entries.append((next_slot, str(m["mut_expr"]), m))
                    next_slot += 1
                else:
                    mm = _CS_SWITCH_ARM_RE.match(m["new_line"].rstrip("\r\n"))
                    if mm and mm.group(1) == prefix and mm.group(3) == suffix:
                        sw_entries.append((next_slot, mm.group(2), m))
                        next_slot += 1
            if sw_entries:
                expr = f"__TestAuditCov.HitVal({ln}, ({orig_expr}))"
                for slot, mut_expr, m in reversed(sw_entries):
                    expr = f"__TestAuditCov.Slot == {slot} ? ({mut_expr}) : ({expr})"
                    entries.append({**m, "slot": slot})
                out_lines[ln - 1] = f"{prefix}({expr}){suffix}{nl}"
                continue

        # Branch C: existing wrappable statements (never continuation lines or typed local decls)
        if _is_continuation_prev(prev_stripped) or not _is_wrappable_stmt(stripped):
            continue
        indent = orig[: len(orig) - len(orig.lstrip())]
        # Chain if/else-if gates for all mutants on this line + slot -1 coverage probe
        chain: list[str] = []
        for m in line_muts:
            slot = next_slot
            next_slot += 1
            mut_stmt = m["new_line"].strip()
            kw = "if" if not chain else "else if"
            chain.append(f"{indent}{kw} (__TestAuditCov.Slot == {slot}) {{ {mut_stmt} }}{nl}")
            entries.append({**m, "slot": slot})
        chain.append(f"{indent}else if (__TestAuditCov.Slot == -1 || __TestAuditCov.Slot == 0) {{ __TestAuditCov.Hit({ln}); {stripped} }}{nl}")
        chain.append(f"{indent}else {{ {stripped} }}{nl}")
        out_lines[ln - 1] = "".join(chain)
    if not entries:
        return src, []
    instrumented = "".join(out_lines)
    if "class __TestAuditCov" not in instrumented:
        instrumented = instrumented + COV_HELPER_CS
    return instrumented, entries


_CS_STATIC_READONLY_RE = re.compile(
    r"^(\s*(?:(?:public|private|protected|internal|static|readonly|volatile|new)\s+)+[\w<>\[\],\.\?]+\s+[A-Za-z_][A-Za-z0-9_]*\s*=\s*)(.+?)(;\s*)$"
)
_CS_AUTO_PROP_RE = re.compile(
    r"^(\s*(?:(?:public|private|protected|internal|static|virtual|override|sealed|new|required)\s+)*[\w<>\[\],\.\?]+\s+[A-Za-z_][A-Za-z0-9_]*\s*\{\s*get;\s*(?:(?:private|protected|internal)\s+)?(?:(?:set|init);\s*)?\}\s*=\s*)(.+?)(;\s*)$"
)


def _cs_bracket_delta(line: str) -> int:
    depth = 0
    i = 0
    n = len(line)
    in_str: str | None = None
    verbatim = False
    while i < n:
        ch = line[i]
        if in_str is not None:
            if in_str == '"' and verbatim:
                if ch == '"':
                    if i + 1 < n and line[i + 1] == '"':
                        i += 2
                        continue
                    in_str = None
                    verbatim = False
            else:
                if ch == "\\":
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
            i += 1
            continue
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        if ch == "@" and i + 1 < n and line[i + 1] == '"':
            in_str = '"'
            verbatim = True
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            verbatim = False
            i += 1
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        i += 1
    return depth


def _cs_initializer_mutation(expr: str, declaration: str = "") -> str | None:
    stripped = expr.strip()
    if stripped in ("true", "false"):
        return "false" if stripped == "true" else "true"
    m_num = re.fullmatch(r"-?\d+(?:\.\d+)?[fFdDmM]?", stripped)
    if m_num:
        if re.search(r"\b(byte|sbyte|short|ushort|uint|ulong|nint|nuint)\b", declaration):
            return None
        body = re.sub(r"[fFdDmM]$", "", stripped)
        try:
            num = float(body) if "." in body else int(body)
        except ValueError:
            return None
        return "0" if num != 0 else "1"
    if re.fullmatch(r'"(?:[^"\\]|\\.)*"', stripped):
        return '"__testaudit_mut__"'
    if "true" in stripped:
        rep = _replace_outside_strings(stripped, "true", "false", word_boundary=True)
        if rep is not None and rep != stripped:
            return rep
    if "false" in stripped:
        rep = _replace_outside_strings(stripped, "false", "true", word_boundary=True)
        if rep is not None and rep != stripped:
            return rep
    return None


def generate_cs_outside_method_schemata(
    src: str,
    sut_span: list[int] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Slot-gate mutations in static readonly fields and auto-property initializers."""
    lines = src.splitlines(keepends=True)
    lo = max(1, int(sut_span[0])) if sut_span and len(sut_span) == 2 and sut_span[0] > 0 else 1
    hi = min(len(lines), int(sut_span[1])) if sut_span and len(sut_span) == 2 and sut_span[1] >= lo else len(lines)
    out_lines = list(lines)
    entries: list[dict[str, Any]] = []
    next_slot = 1
    pending_attr = False
    attr_depth = 0
    for ln in range(1, hi + 1):
        orig = lines[ln - 1]
        stripped = orig.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if attr_depth > 0:
            attr_depth += _cs_bracket_delta(stripped)
            if attr_depth <= 0:
                attr_depth = 0
                pending_attr = True
            continue
        if stripped.startswith("["):
            delta = _cs_bracket_delta(stripped)
            if delta > 0:
                attr_depth = delta
                pending_attr = False
            else:
                close = stripped.rfind("]")
                trailing = stripped[close + 1 :].strip() if close >= 0 else ""
                pending_attr = not bool(trailing)
            continue
        if pending_attr:
            pending_attr = False
            continue
        if ln < lo:
            continue
        if re.search(r"\bconst\b", stripped):
            continue
        prefix = mut_expr = suffix = op_name = None
        m_field = _CS_STATIC_READONLY_RE.match(orig.rstrip("\r\n"))
        if m_field and re.search(r"\bstatic\b", m_field.group(1)) and re.search(r"\breadonly\b", m_field.group(1)):
            prefix, orig_expr, suffix = m_field.group(1), m_field.group(2), m_field.group(3)
            op_name = "static-readonly-field"
        else:
            m_prop = _CS_AUTO_PROP_RE.match(orig.rstrip("\r\n"))
            if m_prop:
                prefix, orig_expr, suffix = m_prop.group(1), m_prop.group(2), m_prop.group(3)
                op_name = "auto-property-initializer"
        if prefix is None or orig_expr is None or op_name is None:
            continue
        mut_expr = _cs_initializer_mutation(orig_expr, orig)
        if mut_expr is None:
            continue
        slot = next_slot
        next_slot += 1
        nl = "\n" if orig.endswith("\n") else ""
        new_line = f"{prefix}(__TestAuditCov.Slot == {slot} ? {mut_expr} : {orig_expr}){suffix}{nl}"
        out_lines[ln - 1] = new_line
        entries.append({
            "line": ln,
            "op": op_name,
            "is_vb": True,
            "is_ret": False,
            "before": stripped[:160],
            "after": f"{prefix}(__TestAuditCov.Slot == {slot} ? {mut_expr} : {orig_expr}){suffix}".strip()[:160],
            "new_line": new_line,
            "slot": slot,
        })
    if not entries:
        return src, []
    instrumented = "".join(out_lines)
    if "class __TestAuditCov" not in instrumented:
        instrumented = instrumented + COV_HELPER_CS
    return instrumented, entries


def _run_dotnet(
    cmd: list[str],
    cwd: Path,
    timeout_sec: int = 120,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, **MSBUILD_NO_ZOMBIE_ENV}
    if extra_env:
        env.update(extra_env)
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False, timeout=timeout_sec)


def _find_project_for_test(repo_dir: Path, test_rel: str) -> Path | None:
    cur = (repo_dir / test_rel).parent
    while cur != repo_dir.parent:
        csprojs = sorted(cur.glob("*.csproj"))
        if csprojs:
            return csprojs[0]
        if cur == repo_dir:
            break
        cur = cur.parent
    return None


def _select_with_control(
    items: list[tuple[float, str, dict[str, Any]]],
    limit: int,
    seed: str,
    selection_mode: str = "suspicious",
) -> list[tuple[str, dict[str, Any]]]:
    if not items or limit <= 0:
        return []
    if selection_mode == "random":
        rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16))
        ordered_key = sorted(items, key=lambda x: x[1])
        picked = ordered_key if len(ordered_key) <= limit else rng.sample(ordered_key, limit)
        return [("holdout_random", x[2]) for x in picked]
    ordered = sorted(items, key=lambda x: (-x[0], x[1]))
    if len(ordered) <= limit:
        return [("suspicious", x[2]) for x in ordered]
    n_susp = round(limit * 0.85)
    if limit >= 4:
        n_susp = min(n_susp, limit - 1)
    selected = [("suspicious", x[2]) for x in ordered[:n_susp]]
    rest = ordered[n_susp:]
    rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16))
    selected.extend(("random_control", x[2]) for x in rng.sample(rest, min(limit - n_susp, len(rest))))
    return selected


def run_repo(
    repo_dir: Path,
    repo_id: str,
    binary: Path,
    out_path: Path,
    *,
    skipped_out: Path | None = None,
    limit: int = 20,
    timeout_sec: int = 90,
    aidev_holdout: Path | None = None,
    skip_holdout_check: bool = False,
    skip_aidev_holdout_check: bool = False,
    selection_mode: str = "suspicious",
) -> dict[str, Any]:
    if not skip_aidev_holdout_check and aidev_holdout and aidev_holdout.is_file():
        held = {l.strip() for l in aidev_holdout.read_text(encoding="utf-8").splitlines() if l.strip()}
        if repo_id in held:
            return {"repo_id": repo_id, "skipped": "aidev_holdout_repo", "emitted": 0}
    if not shutil.which("dotnet"):
        return {"repo_id": repo_id, "skipped": "dotnet_not_found", "emitted": 0}

    guard = None if skip_holdout_check else HoldoutGuard(print_summary=False)
    dump = subprocess.run(
        [str(binary), "--root", str(repo_dir), "--dump-pairs", "--repo-id", repo_id],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    records = [json.loads(l) for l in dump.stdout.split("\n") if l.strip()]
    cs_records = [r for r in records if r.get("language") == "csharp" and r.get("sut_file_path")]
    if guard is not None:
        cs_records = [r for r in cs_records if guard.reject_reason(r, exclude_dev_modules=True, check_word_sut=False) is None]

    scored = [(taint_suspicion_score(r), r["test_selector"], r) for r in cs_records]
    chosen = _select_with_control(scored, limit, seed=f"cs:{repo_id}", selection_mode=selection_mode)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    emitted = 0
    defects_cnt = 0
    skipped_cnt = 0
    built_projects: set[Path] = set()
    proj_tfms: dict[Path, str | None] = {}

    def _log_skip(rec: dict[str, Any], reason: str, stats: dict[str, Any] | None = None, *, slice_name: str = "suspicious") -> None:
        nonlocal skipped_cnt
        skipped_cnt += 1
        if skipped_out is not None:
            skipped_out.parent.mkdir(parents=True, exist_ok=True)
            srow: dict[str, Any] = {
                "repo_id": repo_id,
                "test_selector": rec["test_selector"],
                "language": "csharp",
                "reason": reason,
                "stats": stats or {},
            }
            attach_sac_metadata(srow, label=None, reason=reason, stats=stats or {}, sampling_slice=slice_name, rec=rec)
            with open(skipped_out, "a", encoding="utf-8") as sfh:
                sfh.write(json.dumps(srow) + "\n")

    for slice_name, rec in chosen:
        proj = _find_project_for_test(repo_dir, rec["file_path"])
        if proj is None:
            _log_skip(rec, "missing_csproj", slice_name=slice_name)
            continue
        if proj not in proj_tfms:
            proj_tfms[proj] = pick_linux_tfm(proj)
        tfm = proj_tfms[proj]
        tfm_args = ["-f", tfm] if tfm else []
        if proj not in built_projects:
            bp = _run_dotnet(["dotnet", "build", str(proj), *tfm_args, "--nologo", "-v", "q", *MSBUILD_FAST_FLAGS], cwd=repo_dir, timeout_sec=180)
            if bp.returncode != 0:
                _log_skip(rec, "build_failed", slice_name=slice_name)
                continue
            built_projects.add(proj)

        flt = f"FullyQualifiedName~{rec['test_selector']}"
        base_p = _run_dotnet(
            ["dotnet", "test", str(proj), *tfm_args, "--no-build", "--nologo", "-v", "n", "--filter", flt],
            cwd=repo_dir,
            timeout_sec=timeout_sec,
            extra_env={MUTANT_ENV_VAR: "0"},
        )
        if not _dotnet_test_passed(base_p.stdout + base_p.stderr, base_p.returncode):
            _log_skip(rec, "not_runnable", slice_name=slice_name)
            continue

        sut_path = repo_dir / rec["sut_file_path"]
        if not sut_path.is_file():
            _log_skip(rec, "missing_sut_file", slice_name=slice_name)
            continue
        orig_bytes = sut_path.read_bytes()
        orig_src = orig_bytes.decode("utf-8", errors="replace")
        scoped_span, span_skip = _select_cs_sut_span(rec)
        if span_skip is not None:
            _log_skip(rec, span_skip, slice_name=slice_name)
            continue
        mutants = generate_cs_mutants(orig_src, scoped_span)
        if not mutants:
            _log_skip(rec, "no_mutants", slice_name=slice_name)
            continue

        schemata_src, schemata_entries = generate_cs_schemata(orig_src, mutants)
        if not schemata_entries:
            _log_skip(rec, "no_schemata_mutants", slice_name=slice_name)
            continue

        s_cnt = a_cnt = c_cnt = inv_cnt = vb_valid = ret_valid = ret_survived = del_assert_kills = 0
        surviving_diffs: list[dict[str, Any]] = []
        all_mutant_outcomes: list[dict[str, Any]] = []
        covered_lines: set[int] = set()
        test_file = str(rec.get("file_path") or "")
        test_span = rec.get("span")
        skip_reason: str | None = None

        try:
            sut_path.write_text(schemata_src, encoding="utf-8")
            sbp = _run_dotnet(
                ["dotnet", "build", str(proj), *tfm_args, "--nologo", "-v", "q", *MSBUILD_FAST_FLAGS],
                cwd=repo_dir,
                timeout_sec=180,
            )
            if sbp.returncode != 0:
                skip_reason = "schemata_build_failed"
            else:
                # Mandatory single-pass line coverage probe (slot -1)
                with tempfile.TemporaryDirectory(prefix="cscov_") as tmp:
                    cov_file = Path(tmp) / "cov.txt"
                    cov_p = _run_dotnet(
                        ["dotnet", "test", str(proj), *tfm_args, "--no-build", "--nologo", "-v", "n", "--filter", flt],
                        cwd=repo_dir,
                        timeout_sec=timeout_sec,
                        extra_env={MUTANT_ENV_VAR: "-1", COV_FILE_ENV_VAR: str(cov_file)},
                    )
                    if not _dotnet_test_passed(cov_p.stdout + cov_p.stderr, cov_p.returncode):
                        skip_reason = "coverage_probe_failed"
                    else:
                        if cov_file.is_file():
                            for ln_txt in cov_file.read_text(encoding="utf-8", errors="replace").splitlines():
                                ln_txt = ln_txt.strip()
                                if ln_txt.isdigit():
                                    covered_lines.add(int(ln_txt))
                        covered_entries = [m for m in schemata_entries if int(m["line"]) in covered_lines]
                        if not covered_entries:
                            if has_cs_mocks(rec):
                                row = {
                                    "repo_id": repo_id,
                                    "test_selector": rec["test_selector"],
                                    "language": "csharp",
                                    "label": "DEFECT",
                                    "verdict_reason": "MOCK_BYPASS_DEFECT",
                                    "selection_slice": slice_name,
                                    "stats": {"covered_mutant_lines": 0, "S": 0, "A": 0, "C": 0},
                                    "record": rec,
                                }
                                attach_sac_metadata(row, label="DEFECT", reason="MOCK_BYPASS_DEFECT", stats=row["stats"], sampling_slice=slice_name, rec=rec)
                                with open(out_path, "a", encoding="utf-8") as fh:
                                    fh.write(json.dumps(row) + "\n")
                                    fh.flush()
                                emitted += 1
                                defects_cnt += 1
                                continue
                            skip_reason = "sut_unreached_no_mocks"
                        else:
                            for m in covered_entries:
                                try:
                                    mp = _run_dotnet(
                                        ["dotnet", "test", str(proj), *tfm_args, "--no-build", "--nologo", "-v", "n", "--filter", flt],
                                        cwd=repo_dir,
                                        timeout_sec=timeout_sec,
                                        extra_env={MUTANT_ENV_VAR: str(m["slot"])},
                                    )
                                    outcome = classify_dotnet_outcome(
                                        mp.returncode,
                                        mp.stdout + mp.stderr,
                                        test_file=test_file,
                                        test_span=test_span,
                                    )
                                except subprocess.TimeoutExpired:
                                    outcome = "C"
                                if outcome == "invalid":
                                    inv_cnt += 1
                                    continue
                                if m["is_vb"]:
                                    entry = _cs_all_outcome(rec, m, outcome)
                                    if entry:
                                        all_mutant_outcomes.append(entry)
                                    vb_valid += 1
                                    if m["is_ret"]:
                                        ret_valid += 1
                                    if outcome == "S":
                                        s_cnt += 1
                                        if m["is_ret"]:
                                            ret_survived += 1
                                        surviving_diffs.append({
                                            "file": rec["sut_file_path"],
                                            "line": m["line"],
                                            "op": m["op"],
                                            "before": m["before"],
                                            "after": m["after"],
                                        })
                                    elif outcome == "A":
                                        a_cnt += 1
                                    else:
                                        c_cnt += 1
                                elif outcome == "A":
                                    del_assert_kills += 1
                                elif outcome == "C":
                                    c_cnt += 1
        finally:
            sut_path.write_bytes(orig_bytes)

        if skip_reason is not None:
            _log_skip(rec, skip_reason, {"covered_mutant_lines": len(covered_lines)}, slice_name=slice_name)
            continue

        label, reason, stats = classify_sac(
            s=s_cnt,
            a=a_cnt,
            c=c_cnt,
            invalid=inv_cnt,
            valid_behavioral=vb_valid,
            ret_valid=ret_valid,
            ret_survived=ret_survived,
            del_assert_kills=del_assert_kills,
            surviving_diffs=surviving_diffs,
            rec=rec,
            test_selector=rec["test_selector"],
        )
        stats["covered_mutant_lines"] = len(covered_lines)
        stats["all_mutant_outcomes"] = all_mutant_outcomes
        if label is not None:
            row = {
                "repo_id": repo_id,
                "test_selector": rec["test_selector"],
                "language": "csharp",
                "label": label,
                "verdict_reason": reason,
                "selection_slice": slice_name,
                "stats": stats,
                "record": rec,
            }
            attach_sac_metadata(row, label=label, reason=reason, stats=stats, sampling_slice=slice_name, rec=rec)
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            emitted += 1
            if label == "DEFECT":
                defects_cnt += 1
        else:
            _log_skip(rec, reason, stats, slice_name=slice_name)

    return {
        "repo_id": repo_id,
        "cs_records_total": len(cs_records),
        "selected": len(chosen),
        "emitted": emitted,
        "defects": defects_cnt,
        "skipped": skipped_cnt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Scoped C# (S, A, C) mutation worker harness")
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_SCRATCH / "mined_cs_pairs.jsonl")
    parser.add_argument("--skipped-out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--aidev-holdout", type=Path, default=None)
    parser.add_argument("--selection-mode", choices=("suspicious", "random"), default="suspicious")
    parser.add_argument("--skip-holdout-check", action="store_true")
    parser.add_argument("--skip-aidev-holdout-check", action="store_true")
    args = parser.parse_args()
    res = run_repo(
        args.repo_dir,
        args.repo_id or args.repo_dir.name,
        args.binary,
        args.out,
        skipped_out=args.skipped_out,
        limit=args.limit,
        aidev_holdout=args.aidev_holdout,
        skip_holdout_check=args.skip_holdout_check,
        skip_aidev_holdout_check=args.skip_aidev_holdout_check,
        selection_mode=args.selection_mode,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
