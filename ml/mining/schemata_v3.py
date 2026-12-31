"""Diff-scoped schemata helpers: per-test coverage, single-compile commands, fork isolation, fault matrix."""
from __future__ import annotations

import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import types
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TESTAUDIT_MUTANT_ID_ENV = "TESTAUDIT_MUTANT_ID"

OUTCOME_SURVIVED = "SURVIVED"
OUTCOME_ASSERT_KILL = "ASSERT_KILL"
OUTCOME_CRASH_KILL = "CRASH_KILL"
OUTCOME_NOT_REACHED = "NOT_REACHED"
OUTCOME_UNPROBED = "UNPROBED"
VALID_OUTCOMES = frozenset(
    {
        OUTCOME_SURVIVED,
        OUTCOME_ASSERT_KILL,
        OUTCOME_CRASH_KILL,
        OUTCOME_NOT_REACHED,
        OUTCOME_UNPROBED,
    }
)


# ---------------------------------------------------------------------------
# Diff-scoped per-test coverage
# ---------------------------------------------------------------------------

TestPair = tuple[str, Callable[[], Any]]


def _normalize_tests(test_fn_or_cmd: Any) -> list[TestPair]:
    if callable(test_fn_or_cmd):
        return [(getattr(test_fn_or_cmd, "__name__", "test"), test_fn_or_cmd)]
    if isinstance(test_fn_or_cmd, Mapping):
        items = list(test_fn_or_cmd.items())
    elif (
        isinstance(test_fn_or_cmd, tuple)
        and len(test_fn_or_cmd) == 2
        and isinstance(test_fn_or_cmd[0], str)
        and callable(test_fn_or_cmd[1])
    ):
        items = [test_fn_or_cmd]
    else:
        items = list(test_fn_or_cmd)
    pairs: list[TestPair] = []
    for item in items:
        if callable(item):
            pairs.append((getattr(item, "__name__", f"test_{len(pairs)}"), item))
            continue
        test_id, fn = item
        if not callable(fn):
            raise TypeError(f"test {test_id!r} is not callable")
        pairs.append((str(test_id), fn))
    return pairs


def _normalize_code_objects(touched_code_objects: Any) -> set[types.CodeType]:
    if isinstance(touched_code_objects, types.CodeType | types.FunctionType | types.MethodType):
        items = [touched_code_objects]
    else:
        items = list(touched_code_objects)
    codes: set[types.CodeType] = set()
    for obj in items:
        code = obj if isinstance(obj, types.CodeType) else getattr(obj, "__code__", None)
        if not isinstance(code, types.CodeType):
            raise TypeError(f"not a code object or Python function: {obj!r}")
        codes.add(code)
    return codes


def _acquire_monitoring_tool_id(name: str = "schemata-v3") -> int | None:
    mon = getattr(sys, "monitoring", None)
    if mon is None:
        return None
    for tool_id in (5, 4, 3, 2, 1, 0):
        try:
            if mon.get_tool(tool_id) is not None:
                continue
            mon.use_tool_id(tool_id, name)
            return tool_id
        except (ValueError, RuntimeError):
            continue
    return None


def _trace_py312(pairs: Sequence[TestPair], codes: set[types.CodeType]) -> dict[str, set[int]] | None:
    mon = sys.monitoring
    tool_id = _acquire_monitoring_tool_id()
    if tool_id is None:
        return None
    covered: dict[str, set[int]] = {test_id: set() for test_id, _ in pairs}
    current: dict[str, str | None] = {"test_id": None}

    def _on_line(code: types.CodeType, line_number: int) -> Any:
        test_id = current["test_id"]
        if test_id is not None:
            covered[test_id].add(int(line_number))
        return mon.DISABLE

    try:
        mon.register_callback(tool_id, mon.events.LINE, _on_line)
        for code in codes:
            mon.set_local_events(tool_id, code, mon.events.LINE)
        for test_id, fn in pairs:
            current["test_id"] = test_id
            mon.restart_events()
            try:
                fn()
            finally:
                current["test_id"] = None
    finally:
        try:
            for code in codes:
                try:
                    mon.set_local_events(tool_id, code, 0)
                except (ValueError, RuntimeError):
                    pass
        finally:
            try:
                mon.register_callback(tool_id, mon.events.LINE, None)
            except (ValueError, RuntimeError):
                pass
            try:
                mon.free_tool_id(tool_id)
            except (ValueError, RuntimeError):
                pass
    return covered


def _trace_with_settrace(pairs: Sequence[TestPair], codes: set[types.CodeType]) -> dict[str, set[int]]:
    covered: dict[str, set[int]] = {test_id: set() for test_id, _ in pairs}
    current: dict[str, str | None] = {"test_id": None}

    def _tracer(frame: Any, event: str, arg: Any) -> Any:
        if event == "call":
            return _tracer if frame.f_code in codes else None
        if event == "line" and frame.f_code in codes:
            test_id = current["test_id"]
            if test_id is not None:
                covered[test_id].add(int(frame.f_lineno))
        return _tracer

    for test_id, fn in pairs:
        current["test_id"] = test_id
        previous = sys.gettrace()
        sys.settrace(_tracer)
        try:
            fn()
        finally:
            sys.settrace(previous)
            current["test_id"] = None
    return covered


def trace_test_coverage_py(
    test_fn_or_cmd: Any,
    touched_code_objects: Any,
) -> dict[str, set[int]]:
    """Run tests in-process and return test_id -> hit line numbers in touched code objects.

    Uses sys.monitoring local LINE events on Python 3.12+ with DISABLE and
    restart_events at each test boundary; falls back to sys.settrace.
    """
    pairs = _normalize_tests(test_fn_or_cmd)
    codes = _normalize_code_objects(touched_code_objects)
    if not codes:
        return {test_id: set() for test_id, _ in pairs}
    if sys.version_info >= (3, 12) and hasattr(sys, "monitoring"):
        result = _trace_py312(pairs, codes)
        if result is not None:
            return result
    return _trace_with_settrace(pairs, codes)


# ---------------------------------------------------------------------------
# Timeout clamping and single-compile command builders
# ---------------------------------------------------------------------------

def clamp_timeout(
    baseline_s: float,
    mult: float = 3.0,
    min_s: float = 2.0,
    max_s: float = 60.0,
) -> float:
    """Clamp baseline * mult into [min_s, max_s]; multiplier must be within 2x..5x."""
    try:
        baseline = float(baseline_s)
        factor = float(mult)
        lo = float(min_s)
        hi = float(max_s)
    except (TypeError, ValueError) as exc:
        raise ValueError("timeout arguments must be numeric") from exc
    if not math.isfinite(baseline) or baseline <= 0.0:
        raise ValueError("baseline_s must be a finite positive number")
    if not math.isfinite(factor) or factor < 2.0 or factor > 5.0:
        raise ValueError("mult must be within 2x..5x baseline")
    if not math.isfinite(lo) or not math.isfinite(hi) or lo <= 0.0 or hi < lo:
        raise ValueError("invalid timeout bounds")
    return min(hi, max(lo, baseline * factor))


def _run_cmd(cmd: Sequence[str], cwd: str | os.PathLike[str] | None, timeout_sec: float | None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=None if cwd is None else str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def build_rust_compile_cmd(extra_args: Sequence[str] | None = None) -> list[str]:
    cmd = ["cargo", "test", "--no-run"]
    if extra_args:
        cmd.extend(str(a) for a in extra_args)
    return cmd


def build_rust_test_cmd(binary_path: str | os.PathLike[str], test_selector: str) -> list[str]:
    return [str(binary_path), str(test_selector), "--exact", "--nocapture"]


def run_rust_compile(
    cwd: str | os.PathLike[str],
    timeout_sec: float,
    extra_args: Sequence[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return _run_cmd(build_rust_compile_cmd(extra_args), cwd, timeout_sec)


def run_rust_test(
    binary_path: str | os.PathLike[str],
    test_selector: str,
    timeout_sec: float,
    cwd: str | os.PathLike[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return _run_cmd(build_rust_test_cmd(binary_path, test_selector), cwd, timeout_sec)


def build_csharp_build_cmd(
    project: str | os.PathLike[str],
    no_incremental: bool = True,
    framework: str | None = None,
) -> list[str]:
    cmd = ["dotnet", "build", str(project)]
    if no_incremental:
        cmd.append("--no-incremental")
    if framework:
        cmd.extend(["-f", str(framework)])
    return cmd


def build_csharp_test_cmd(
    project: str | os.PathLike[str],
    test_filter: str,
    framework: str | None = None,
) -> list[str]:
    cmd = ["dotnet", "test", str(project), "--no-build", "--filter", str(test_filter)]
    if framework:
        cmd.extend(["-f", str(framework)])
    return cmd


def run_csharp_build(
    cwd: str | os.PathLike[str],
    project: str | os.PathLike[str],
    timeout_sec: float,
    no_incremental: bool = True,
    framework: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return _run_cmd(build_csharp_build_cmd(project, no_incremental, framework), cwd, timeout_sec)


def run_csharp_test(
    cwd: str | os.PathLike[str],
    project: str | os.PathLike[str],
    test_filter: str,
    timeout_sec: float,
    framework: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return _run_cmd(build_csharp_test_cmd(project, test_filter, framework), cwd, timeout_sec)


def build_vitest_cmd(file_path: str | os.PathLike[str], selector: str | None) -> list[str]:
    cmd = ["vitest", "run", str(file_path)]
    if selector:
        cmd.extend(["-t", str(selector)])
    return cmd


def run_vitest(
    cwd: str | os.PathLike[str],
    file_path: str | os.PathLike[str],
    selector: str | None,
    timeout_sec: float,
) -> subprocess.CompletedProcess[str]:
    return _run_cmd(build_vitest_cmd(file_path, selector), cwd, timeout_sec)


# ---------------------------------------------------------------------------
# Isolated Python mutant switching
# ---------------------------------------------------------------------------

def _child_runner_rc(test_runner_fn: Callable[[], Any]) -> int:
    result = test_runner_fn()
    if result is None:
        return 0
    if hasattr(result, "returncode"):
        return int(result.returncode)
    if isinstance(result, bool):
        return 0 if result else 1
    if isinstance(result, int):
        return int(result)
    return 0


def run_forked_mutant(
    target_file: str | os.PathLike[str],
    mut_src: str | bytes | None,
    test_runner_fn: Callable[[], Any],
    timeout_sec: float,
    *,
    mutant_id: str | int | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run test_runner_fn in a forked child with the SUT mutation applied only there.

    Child writes mut_src (if given) and optionally exports TESTAUDIT_MUTANT_ID
    for pre-instrumented files. Parent restores the original target file and
    never imports the SUT, so dirty module cache cannot leak back.
    """
    target_path = Path(target_file)
    target_resolved = os.path.realpath(str(target_path))
    original_exists = target_path.is_file()
    original_bytes = target_path.read_bytes() if original_exists else None

    sys.stdout.flush()
    sys.stderr.flush()
    out_f = tempfile.TemporaryFile()
    err_f = tempfile.TemporaryFile()
    timed_out = False
    status: int | None = None
    try:
        pid = os.fork()
        if pid == 0:
            try:
                try:
                    os.setsid()
                except OSError:
                    pass
                os.dup2(out_f.fileno(), 1)
                os.dup2(err_f.fileno(), 2)
                os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
                if env:
                    for key, value in env.items():
                        os.environ[str(key)] = str(value)
                if mutant_id is not None:
                    os.environ[TESTAUDIT_MUTANT_ID_ENV] = str(mutant_id)
                if mut_src is not None:
                    data = mut_src.encode("utf-8") if isinstance(mut_src, str) else bytes(mut_src)
                    target_path.write_bytes(data)
                    for mod_name, mod in list(sys.modules.items()):
                        mod_file = getattr(mod, "__file__", None)
                        if mod_file and os.path.realpath(str(mod_file)) == target_resolved:
                            sys.modules.pop(mod_name, None)
                rc = _child_runner_rc(test_runner_fn)
            except BaseException:
                try:
                    traceback.print_exc()
                except BaseException:
                    pass
                rc = 1
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except BaseException:
                pass
            os._exit(rc)

        deadline = time.monotonic() + float(timeout_sec)
        while True:
            wpid, st = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                status = st
                break
            if time.monotonic() >= deadline:
                timed_out = True
                try:
                    os.killpg(pid, signal.SIGKILL)
                except OSError:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                try:
                    _, status = os.waitpid(pid, 0)
                except ChildProcessError:
                    status = None
                break
            time.sleep(0.005)

        def _read(f: Any) -> str:
            try:
                f.seek(0)
                return f.read().decode("utf-8", errors="replace")
            finally:
                f.close()

        stdout = _read(out_f)
        stderr = _read(err_f)
        out_f = None
        err_f = None
    finally:
        if out_f is not None:
            try:
                out_f.close()
            except OSError:
                pass
        if err_f is not None:
            try:
                err_f.close()
            except OSError:
                pass
        if original_exists:
            try:
                if original_bytes is not None and (not target_path.is_file() or target_path.read_bytes() != original_bytes):
                    target_path.write_bytes(original_bytes)
            except OSError:
                pass
        else:
            try:
                if target_path.exists():
                    target_path.unlink()
            except OSError:
                pass

    if timed_out:
        marker = f"{stderr}\ntimeout" if stderr else "timeout"
        return {"returncode": 124, "stdout": stdout, "stderr": marker, "timed_out": True}
    if status is None:
        returncode = 1
    elif os.WIFEXITED(status):
        returncode = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        returncode = 128 + os.WTERMSIG(status)
    else:
        returncode = 1
    return {"returncode": returncode, "stdout": stdout, "stderr": stderr, "timed_out": False}


# ---------------------------------------------------------------------------
# Guard-aware bipartite (Tests x Outcomes) fault matrix
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MutantSite:
    site_id: str
    file: str
    line: int
    op: str
    is_guard_fallthrough: bool = False
    guard_return_site_id: str | None = None
    before: str | None = None
    after: str | None = None
    line_text: str | None = None
    field_names: tuple[str, ...] | list[str] = ()


class FaultMatrix:
    """Bipartite tests x mutant sites matrix storing one outcome per cell."""

    def __init__(
        self,
        sites: Iterable[MutantSite] | None = None,
        outcomes: Mapping[Any, Mapping[str, str]] | None = None,
    ) -> None:
        self.sites: dict[str, MutantSite] = {}
        self._outcomes: dict[str, dict[str, str]] = {}
        if sites:
            for site in sites:
                self.add_site(site)
        if outcomes:
            for test_id, row in outcomes.items():
                for site_id, outcome in row.items():
                    self.record(test_id, site_id, outcome)

    def add_site(self, site: MutantSite) -> MutantSite:
        if site.site_id in self.sites:
            raise ValueError(f"duplicate site_id: {site.site_id}")
        self.sites[site.site_id] = site
        return site

    def record(self, test_id: Any, site_id: str, outcome: str) -> None:
        test_key = str(test_id)
        site_key = str(site_id)
        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"invalid outcome: {outcome!r}")
        if site_key not in self.sites:
            raise KeyError(f"unknown site_id: {site_key}")
        self._outcomes.setdefault(test_key, {})[site_key] = outcome
    add_outcome = record
    set_outcome = record

    def register_test(self, test_id: Any) -> None:
        self._outcomes.setdefault(str(test_id), {})

    def has_unprobed(self) -> bool:
        return any(
            outcome == OUTCOME_UNPROBED
            for row in self._outcomes.values()
            for outcome in row.values()
        )

    def site_unprobed_count(self, site_id: str) -> int:
        site_key = str(site_id)
        return sum(
            1
            for row in self._outcomes.values()
            if row.get(site_key) == OUTCOME_UNPROBED
        )

    def unprobed_sites(self) -> list[str]:
        return [
            sid for sid in self.sites
            if self.site_unprobed_count(sid) > 0
        ]

    def outcome(self, test_id: Any, site_id: str) -> str:
        return self._outcomes.get(str(test_id), {}).get(str(site_id), OUTCOME_NOT_REACHED)

    def tests(self) -> list[str]:
        return list(self._outcomes.keys())

    def rows(self) -> dict[str, dict[str, str]]:
        return {test_id: dict(row) for test_id, row in self._outcomes.items()}


def evaluate_matrix(matrix: FaultMatrix) -> dict[str, Any]:
    """Evaluate checked sites, guard credit, marginal unique kills, redundant tests."""
    tests = matrix.tests()
    assert_kills: dict[str, set[str]] = {t: set() for t in tests}
    unprobed_by_test: dict[str, set[str]] = {t: set() for t in tests}
    reached_sites: dict[str, int] = {t: 0 for t in tests}
    unprobed_cells = 0
    for test_id in tests:
        row = matrix._outcomes.get(test_id, {})
        for site_id, outcome in row.items():
            if outcome == OUTCOME_UNPROBED:
                unprobed_cells += 1
                unprobed_by_test[test_id].add(site_id)
            if outcome != OUTCOME_NOT_REACHED:
                reached_sites[test_id] += 1
            if outcome == OUTCOME_ASSERT_KILL:
                assert_kills[test_id].add(site_id)

    checked_sites: list[str] = []
    checked_reasons: dict[str, str] = {}
    checked_by: dict[str, list[str]] = {}
    for site_id, site in matrix.sites.items():
        assert_tests = [
            t
            for t in tests
            if matrix._outcomes.get(t, {}).get(site_id) == OUTCOME_ASSERT_KILL
        ]
        if assert_tests:
            checked_sites.append(site_id)
            checked_reasons[site_id] = "assert_kill"
            checked_by[site_id] = assert_tests
            continue
        if site.is_guard_fallthrough and site.guard_return_site_id:
            credit_tests = [
                t
                for t in tests
                if matrix._outcomes.get(t, {}).get(site_id) == OUTCOME_CRASH_KILL
                and matrix._outcomes.get(t, {}).get(site.guard_return_site_id)
                == OUTCOME_ASSERT_KILL
            ]
            if credit_tests:
                checked_sites.append(site_id)
                checked_reasons[site_id] = "guard_fallthrough_credit"
                checked_by[site_id] = credit_tests

    unchecked_outcomes: list[str] = []
    unreached_sites: list[str] = []
    for site_id in matrix.sites:
        if site_id in checked_reasons:
            continue
        outcomes = [
            matrix._outcomes.get(t, {}).get(site_id, OUTCOME_NOT_REACHED)
            for t in tests
        ]
        if any(
            o in (OUTCOME_SURVIVED, OUTCOME_CRASH_KILL, OUTCOME_UNPROBED)
            for o in outcomes
        ):
            unchecked_outcomes.append(site_id)
        else:
            unreached_sites.append(site_id)

    complete = not matrix.has_unprobed()
    redundancy_valid = all(
        len(
            [
                t
                for t in tests
                if matrix.outcome(t, sid) == OUTCOME_ASSERT_KILL
            ]
        )
        >= 2
        for sid in matrix.unprobed_sites()
    )

    marginal_unique_assert_kills: dict[str, int] | None
    redundant_tests: list[str] | None
    symmetric_duplicate_clusters: list[list[str]] | None
    strictly_subsumed_tests: list[str] | None
    if redundancy_valid:
        marginal_unique_assert_kills = {}
        for test_id in tests:
            others: set[str] = set()
            for other in tests:
                if other != test_id:
                    others |= assert_kills[other]
            marginal_unique_assert_kills[test_id] = len(
                assert_kills[test_id] - others
            )
        redundant_tests = [
            t
            for t in tests
            if reached_sites[t] > 0 and marginal_unique_assert_kills[t] == 0
        ]
        if complete:
            clusters: dict[frozenset[str], list[str]] = {}
            for test_id in tests:
                key = frozenset(assert_kills[test_id])
                if key:
                    clusters.setdefault(key, []).append(test_id)
            symmetric_duplicate_clusters = [
                group for group in clusters.values() if len(group) >= 2
            ]
        else:
            symmetric_duplicate_clusters = None
        strictly_subsumed_tests = []
        for t in tests:
            if reached_sites[t] <= 0:
                continue
            for u in tests:
                if u == t:
                    continue
                if (
                    assert_kills[t] <= assert_kills[u]
                    and unprobed_by_test[t] <= assert_kills[u]
                    and (assert_kills[t] < assert_kills[u] or t > u)
                ):
                    strictly_subsumed_tests.append(t)
                    break
    else:
        marginal_unique_assert_kills = None
        redundant_tests = None
        symmetric_duplicate_clusters = None
        strictly_subsumed_tests = None

    return {
        "checked_sites": checked_sites,
        "checked_reasons": checked_reasons,
        "checked_by": checked_by,
        "unchecked_outcomes": unchecked_outcomes,
        "unreached_sites": unreached_sites,
        "marginal_unique_assert_kills": marginal_unique_assert_kills,
        "redundant_tests": redundant_tests,
        "symmetric_duplicate_clusters": symmetric_duplicate_clusters,
        "strictly_subsumed_tests": strictly_subsumed_tests,
        "reached_sites": reached_sites,
        "complete": complete,
        "redundancy_valid": redundancy_valid,
        "unprobed_cells": unprobed_cells,
    }


# ---------------------------------------------------------------------------
# SAPIENT dual-axis (outer survival x inner sibling-test affinity) scheduling
# ---------------------------------------------------------------------------

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LITERAL_RE = re.compile(
    r""""(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|-?\d+(?:\.\d+)?"""
)
_KEYWORDS = frozenset(
    {
        "and", "as", "assert", "break", "class", "continue", "def", "del", "elif",
        "else", "except", "False", "finally", "for", "from", "global", "if", "import",
        "in", "is", "lambda", "None", "nonlocal", "not", "or", "pass", "raise",
        "return", "True", "try", "while", "with", "yield",
    }
)
_BOUNDARY_OP_TOKENS = (
    "branch", "condition", "relational", "logical", "flip", "negate",
    "boundary", "compare",
)
_BOUNDARY_TEST_RE = re.compile(
    r'""|\'\'|\[\s*\]|\{\s*\}|\b(?:null|None|nil|undefined)\b'
    r"|(?<![A-Za-z0-9_])(?:-1|0|1)(?![A-Za-z0-9_])"
)


def _xmt_tier(op: Any) -> int:
    """Map mutation operation names to XMT priority tiers."""
    name = str(op or "").strip().lower()
    if "delete" in name:
        return 3
    if "return" in name or "fnvalue" in name:
        return 0
    if any(token in name for token in _BOUNDARY_OP_TOKENS):
        return 1
    return 2


def _site_value(site: MutantSite | Mapping[str, Any], key: str) -> Any:
    if isinstance(site, Mapping):
        return site.get(key)
    return getattr(site, key, None)


def _tokens_from(value: Any) -> set[str]:
    tokens: set[str] = set()
    if isinstance(value, Mapping):
        values: Sequence[Any] = list(value.keys())
    elif isinstance(value, str):
        values = [value]
    elif isinstance(value, Iterable):
        values = list(value)
    else:
        values = []
    for item in values:
        for token in _IDENT_RE.findall(str(item)):
            if token not in _KEYWORDS:
                tokens.add(token.casefold())
    return tokens


def _test_flag(test_rec: Mapping[str, Any], key: str) -> Any:
    value = test_rec.get(key)
    if value is None:
        taint = test_rec.get("taint_signals")
        if isinstance(taint, Mapping):
            value = taint.get(key)
    if isinstance(value, str) and value.strip().lower() in {"", "0", "false", "none", "no"}:
        return False
    return value


def _test_text(test_rec: Mapping[str, Any], key: str) -> str:
    parts: list[str] = []
    value = test_rec.get(key)
    if isinstance(value, str):
        parts.append(value)
    taint = test_rec.get("taint_signals")
    if isinstance(taint, Mapping):
        tvalue = taint.get(key)
        if isinstance(tvalue, str):
            parts.append(tvalue)
    return "\n".join(parts)


def score_test_kill_affinity(
    test_rec: Mapping[str, Any],
    site: MutantSite | Mapping[str, Any],
) -> float:
    """Heuristic score: higher means a test is more likely to ASSERT_KILL the site."""
    if not isinstance(test_rec, Mapping):
        test_rec = {}
    site_texts = [
        str(_site_value(site, key) or "")
        for key in ("before", "after", "line_text")
    ]
    site_fields: set[str] = set()
    for key in ("field_names", "before", "after", "line_text"):
        site_fields |= _tokens_from(_site_value(site, key))
    observed_raw = test_rec.get("observed_return_fields")
    if observed_raw is None:
        taint = test_rec.get("taint_signals")
        if isinstance(taint, Mapping):
            observed_raw = taint.get("observed_return_fields")
    observed = _tokens_from(observed_raw)
    field_overlap = site_fields & observed
    score = 3.0 * min(len(field_overlap), 6)

    literal_matches: set[str] = set()
    test_code = "\n".join(
        part
        for part in (
            _test_text(test_rec, "test_code_normalized"),
            _test_text(test_rec, "assert_text"),
        )
        if part
    )
    if test_code:
        for match in _LITERAL_RE.finditer(" ".join(site_texts)):
            token = match.group(0)
            if token[:1] in {"'", '"'}:
                value = token[1:-1]
                matched = bool(value) and value in test_code
            else:
                value = token
                matched = bool(
                    re.search(rf"(?<![A-Za-z0-9_]){re.escape(value)}(?![A-Za-z0-9_])", test_code)
                )
            if matched:
                literal_matches.add(token)
    score += 2.0 * min(len(literal_matches), 4)

    op_norm = str(_site_value(site, "op") or "").lower()
    boundary_op = any(token in op_norm for token in _BOUNDARY_OP_TOKENS)
    if boundary_op and test_code and _BOUNDARY_TEST_RE.search(test_code):
        score += 1.0

    count_raw = _test_flag(test_rec, "sut_ret_value_assert_count")
    try:
        has_sut_assert = float(count_raw) > 0
    except (TypeError, ValueError):
        has_sut_assert = False
    if has_sut_assert:
        score += 0.5
    if _test_flag(test_rec, "mock_verify_only_oracle"):
        score -= 0.5
    return float(score) if math.isfinite(score) else 0.0


def score_sites_with_bundle(
    bundle_or_path: Mapping[str, Any] | str | os.PathLike[str],
    rec: Mapping[str, Any],
    sites: Sequence[MutantSite],
) -> dict[str, float]:
    """Score MutantSite entries using a frozen site_gbdt_native JSON bundle."""
    if not sites:
        return {}
    if isinstance(bundle_or_path, Mapping):
        bundle = dict(bundle_or_path)
    else:
        import json as _json

        bundle = _json.loads(Path(bundle_or_path).read_text(encoding="utf-8"))
    repo_root = str(Path(__file__).resolve().parent.parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from ml.v3.site_gbdt import rank_candidate_sites_gbdt

    cands = [
        {
            "op": site.op,
            "line": site.line,
            "before": site.before or "",
            "after": site.after or "",
        }
        for site in sites
    ]
    probs = rank_candidate_sites_gbdt(bundle, dict(rec or {}), cands)
    return {site.site_id: float(p) for site, p in zip(sites, probs)}


def schedule_dual_axis_probes(
    sites: Sequence[MutantSite],
    reach_map: Mapping[str, Sequence[str]],
    test_records: Mapping[str, Mapping[str, Any]],
    site_survival_scores: Mapping[str, float] | None = None,
    probe_fn: Callable[[str, MutantSite], str] | None = None,
    stop_on_first_assert_kill: bool = True,
    mode: str | None = None,
    site_bundle: Mapping[str, Any] | str | os.PathLike[str] | None = None,
) -> tuple[FaultMatrix, dict[str, Any]]:
    """Schedule probes outer by survival (XMT tie-break), inner by SAPIENT affinity."""
    if not callable(probe_fn):
        raise ValueError("probe_fn must be callable")
    if mode is None:
        mode = "fast_survivor" if stop_on_first_assert_kill else "full_attribution"
    if mode not in {"fast_survivor", "redundancy_2kill", "full_attribution"}:
        raise ValueError(f"unknown scheduling mode: {mode!r}")
    target_kills = {
        "fast_survivor": 1,
        "redundancy_2kill": 2,
        "full_attribution": None,
    }[mode]
    matrix = FaultMatrix(sites)
    if site_survival_scores is None and site_bundle is not None and test_records:
        first_rec = next(iter(test_records.values()), {})
        scores: Mapping[str, float] = score_sites_with_bundle(
            site_bundle, first_rec, list(matrix.sites.values())
        )
    else:
        scores = site_survival_scores or {}

    if isinstance(reach_map, Mapping):
        for raw_reach in reach_map.values():
            if isinstance(raw_reach, str):
                raw_reach = (raw_reach,)
            for raw_tid in raw_reach or ():
                matrix.register_test(str(raw_tid))

    def _survival(site: MutantSite) -> float:
        raw = scores.get(site.site_id, 0.5) if isinstance(scores, Mapping) else 0.5
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 0.5
        return value if math.isfinite(value) else 0.5

    outer = sorted(
        matrix.sites.values(),
        key=lambda site: (-_survival(site), _xmt_tier(site.op), str(site.site_id)),
    )
    outer_order = [site.site_id for site in outer]
    inner_orders: dict[str, list[str]] = {}
    early_exited_sites: list[str] = []
    probes_executed = 0
    total_possible_probes = 0

    for site in outer:
        raw_reach = reach_map.get(site.site_id, ()) if isinstance(reach_map, Mapping) else ()
        if isinstance(raw_reach, str):
            raw_reach = (raw_reach,)
        seen: set[str] = set()
        candidate_tests: list[str] = []
        for raw_tid in raw_reach or ():
            tid = str(raw_tid)
            if tid not in seen:
                seen.add(tid)
                candidate_tests.append(tid)

        def _affinity(tid: str) -> float:
            rec = test_records.get(tid, {}) if isinstance(test_records, Mapping) else {}
            if not isinstance(rec, Mapping):
                rec = {}
            return score_test_kill_affinity(rec, site)

        ordered_tests = sorted(candidate_tests, key=lambda tid: (-_affinity(tid), tid))
        inner_orders[site.site_id] = ordered_tests
        total_possible_probes += len(ordered_tests)
        assert_kill_count = 0
        for idx, tid in enumerate(ordered_tests):
            if target_kills is not None and assert_kill_count >= target_kills:
                for remaining_tid in ordered_tests[idx:]:
                    matrix.record(remaining_tid, site.site_id, OUTCOME_UNPROBED)
                early_exited_sites.append(site.site_id)
                break
            outcome = probe_fn(tid, site)
            matrix.record(tid, site.site_id, outcome)
            probes_executed += 1
            if outcome == OUTCOME_ASSERT_KILL:
                assert_kill_count += 1
        else:
            if target_kills is not None and assert_kill_count >= target_kills:
                early_exited_sites.append(site.site_id)

    # On-demand guard-fallthrough completion for early-exited guard-return cells.
    for guard_site in outer:
        if not (guard_site.is_guard_fallthrough and guard_site.guard_return_site_id):
            continue
        ret_id = str(guard_site.guard_return_site_id)
        ret_site = matrix.sites.get(ret_id)
        if ret_site is None:
            continue
        if any(
            matrix.outcome(t, guard_site.site_id) == OUTCOME_ASSERT_KILL
            for t in matrix.tests()
        ):
            continue
        credited = any(
            matrix.outcome(t, guard_site.site_id) == OUTCOME_CRASH_KILL
            and matrix.outcome(t, ret_id) == OUTCOME_ASSERT_KILL
            for t in matrix.tests()
        )
        for tid in inner_orders.get(ret_id, matrix.tests()):
            if credited and mode != "full_attribution":
                break
            if (
                matrix.outcome(tid, guard_site.site_id) == OUTCOME_CRASH_KILL
                and matrix.outcome(tid, ret_id) == OUTCOME_UNPROBED
            ):
                outcome = probe_fn(tid, ret_site)
                matrix.record(tid, ret_id, outcome)
                probes_executed += 1
                if outcome == OUTCOME_ASSERT_KILL:
                    credited = True

    unprobed_count = sum(
        1
        for row in matrix._outcomes.values()
        for outcome in row.values()
        if outcome == OUTCOME_UNPROBED
    )
    stats: dict[str, Any] = {
        "probes_executed": probes_executed,
        "total_possible_probes": total_possible_probes,
        "probes_saved": total_possible_probes - probes_executed,
        "outer_order": outer_order,
        "inner_orders": inner_orders,
        "early_exited_sites": early_exited_sites,
        "mode": mode,
        "unprobed_probes": unprobed_count,
        "evaluation": evaluate_matrix(matrix),
    }
    return matrix, stats
