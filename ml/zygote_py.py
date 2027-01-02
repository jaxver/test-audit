#!/usr/bin/env python3
"""Milestone 4.2: Pre-pool single-threaded Python 3.12+ fork zygote driver.

Reads a LanguageGatePlan JSON document from stdin and writes a LanguageGateOutput
JSON document to stdout.  A PEP 669 sys.monitoring baseline trace records per-test
production reachability and assertion counts; in-memory AST schemata then probe each
reached mutant site in a forked (or prewarmed-spawned fallback) child process.
"""

from __future__ import annotations

import ast
import importlib.abc
import importlib.machinery
import importlib.util
import json
import mmap
import os
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

THREAD_ENV = {
    "POLARS_MAX_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}
GUARD_EXC_NAMES = frozenset(
    {"AttributeError", "TypeError", "IndexError", "KeyError", "ValueError"}
)
MMAP_SIZE = 8 * 1024 * 1024
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[A-Za-z]+")
COMPARE_SWAP = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}
ARITH_SWAP = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
    ast.FloorDiv: ast.Mod,
    ast.Mod: ast.FloorDiv,
    ast.Pow: ast.Mult,
    ast.LShift: ast.RShift,
    ast.RShift: ast.LShift,
}
NEG_RETURN_RE = re.compile(r"^\s*return\s+(?:None|False|0(?:\.0)?|\[\]|\{\}|\(\)|''|\"\")\b")
PYTEST_BASE_ARGS = (
    "-q",
    "--no-header",
    "--tb=no",
    "-o",
    "addopts=",
    "-o",
    "log_cli=false",
    "-o",
    "log_file=",
    "-p",
    "no:cacheprovider",
    "-p",
    "no:cov",
    "-p",
    "no:xdist",
    "-p",
    "no:benchmark",
)


def read_proc_threads() -> int:
    """Read the current process thread count from /proc/self/status."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 1


def _thread_env(active_slot: int | None = None) -> dict[str, str]:
    env = dict(THREAD_ENV)
    env["TA_MUTANT_ID"] = "0" if active_slot is None else str(int(active_slot))
    return env


# ---------------------------------------------------------------------------
# Shared mmap IPC (fork path)


class SharedIpc:
    def __init__(self, size: int = MMAP_SIZE) -> None:
        self.size = size
        self.mm = mmap.mmap(
            -1,
            size,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )

    def clear(self) -> None:
        self.mm[0:4] = b"\x00\x00\x00\x00"

    def write_json(self, obj: Any) -> None:
        data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        if len(data) > self.size - 4:
            data = json.dumps({"error": "ipc_overflow"}).encode("utf-8")
        self.mm[0:4] = struct.pack(">I", len(data))
        self.mm[4 : 4 + len(data)] = data

    def read_json(self) -> Any | None:
        raw_len = bytes(self.mm[0:4])
        if len(raw_len) < 4:
            return None
        length = struct.unpack(">I", raw_len)[0]
        if length == 0 or length > self.size - 4:
            return None
        try:
            return json.loads(bytes(self.mm[4 : 4 + length]).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None


# ---------------------------------------------------------------------------
# Fork helper


def _fork_run(fn: Any, timeout_s: float) -> bool:
    """Fork, run fn() in child, wait up to timeout_s. Returns True when timed out."""
    pid = os.fork()
    if pid == 0:
        try:
            try:
                os.setsid()
            except OSError:
                pass
            devnull = os.open(os.devnull, os.O_RDWR)
            for fd in (0, 1, 2):
                try:
                    os.dup2(devnull, fd)
                except OSError:
                    pass
            fn()
        except BaseException:  # swallow: exempt forked child exits via os._exit(0) without touching parent
            pass
        finally:
            os._exit(0)
    deadline = time.monotonic() + timeout_s
    timed_out = False
    while True:
        wpid, _status = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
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
                os.waitpid(pid, 0)
            except OSError:
                pass
            break
        time.sleep(0.002)
    return timed_out


# ---------------------------------------------------------------------------
# Source mutation


def _parse_after_expr(after: str) -> ast.expr | None:
    if not after or not after.strip():
        return None
    try:
        node = ast.parse(after.strip(), mode="eval").body
        return node
    except SyntaxError:
        return None


def _mutate_constant_value(val: Any) -> Any:
    if isinstance(val, bool):
        return not val
    if isinstance(val, (int, float)):
        return 0 if val != 0 else 1
    if isinstance(val, str):
        return "" if val else "__mutated__"
    if val is None:
        return 0
    return None


def _mutate_ast(tree: ast.AST, site: dict[str, Any]) -> tuple[bool, ast.AST]:
    op = str(site.get("op") or "")
    line = site.get("line")
    try:
        want_line = int(line) if line is not None else None
    except (TypeError, ValueError):
        want_line = None
    before = str(site.get("before") or "").strip()
    after = str(site.get("after") or "")
    changed = False

    def on_line(node: ast.AST) -> bool:
        return want_line is None or getattr(node, "lineno", None) == want_line

    if op in ("return-constant", "constant-flip"):
        if op == "return-constant":
            targets = [n for n in ast.walk(tree) if isinstance(n, ast.Return) and on_line(n)]
            if not targets:
                targets = [n for n in ast.walk(tree) if isinstance(n, ast.Return)]
            if not targets:
                return False, tree
            target = targets[0]
            if target.value is None:
                return False, tree
            rep = _parse_after_expr(after)
            if rep is None:
                if isinstance(target.value, ast.Constant):
                    rep = ast.Constant(value=_mutate_constant_value(target.value.value))
                else:
                    rep = ast.Constant(value=None)
            target.value = rep
            return True, tree
        constants = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and on_line(n)]
        if before:
            filtered = []
            for n in constants:
                try:
                    seg = ast.unparse(n).strip()
                except Exception:
                    seg = None
                if seg == before or str(n.value) == before or repr(n.value) == before:
                    filtered.append(n)
            if filtered:
                constants = filtered
        if not constants:
            constants = [n for n in ast.walk(tree) if isinstance(n, ast.Constant)]
        if not constants:
            return False, tree
        target_c = constants[0]
        rep_c = _parse_after_expr(after)
        if rep_c is None:
            rep_c = ast.Constant(value=_mutate_constant_value(target_c.value))
        parent_map = _parent_map(tree)
        parent = parent_map.get(id(target_c))
        if parent is None:
            return False, tree
        _replace_child(parent, target_c, rep_c)
        return True, tree

    if op == "relational-flip":
        comps = [n for n in ast.walk(tree) if isinstance(n, ast.Compare) and on_line(n)]
        if not comps:
            comps = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
        if not comps:
            return False, tree
        target_cmp = comps[0]
        if len(target_cmp.ops) == 1 and type(target_cmp.ops[0]) in COMPARE_SWAP:
            try:
                mapped = COMPARE_SWAP[type(target_cmp.ops[0])]
            except KeyError:
                return False, tree
            target_cmp.ops[0] = mapped()
            return True, tree
        return False, tree

    if op == "boolean-flip":
        if before in ("True", "False"):
            bool_consts = [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.Constant)
                and isinstance(n.value, bool)
                and on_line(n)
                and str(n.value) == before
            ]
            if not bool_consts:
                bool_consts = [
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Constant)
                    and isinstance(n.value, bool)
                    and on_line(n)
                ]
            if bool_consts:
                tgt_c = bool_consts[0]
                tgt_c.value = not tgt_c.value
                return True, tree
        bops = [n for n in ast.walk(tree) if isinstance(n, ast.BoolOp) and on_line(n)]
        if not bops:
            bops = [n for n in ast.walk(tree) if isinstance(n, ast.BoolOp)]
        if not bops:
            return False, tree
        tgt = bops[0]
        tgt.op = ast.Or() if isinstance(tgt.op, ast.And) else ast.And()
        return True, tree

    if op == "negate-condition":
        conds = [
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.If, ast.While, ast.IfExp, ast.Assert)) and on_line(n)
        ]
        if not conds:
            conds = [n for n in ast.walk(tree) if isinstance(n, (ast.If, ast.While, ast.IfExp))]
        if not conds:
            return False, tree
        tgt = conds[0]
        if isinstance(tgt, ast.Assert):
            cond = tgt.test
        else:
            cond = tgt.test
        new_test = ast.UnaryOp(op=ast.Not(), operand=cond)
        if isinstance(tgt, ast.Assert):
            tgt.test = new_test
        else:
            tgt.test = new_test
        return True, tree

    if op == "remove-not":
        nots = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not) and on_line(n)
        ]
        if not nots:
            nots = [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not)
            ]
        if not nots:
            return False, tree
        tgt_not = nots[0]
        parent_map = _parent_map(tree)
        parent = parent_map.get(id(tgt_not))
        if parent is None:
            return False, tree
        _replace_child(parent, tgt_not, tgt_not.operand)
        return True, tree

    if op == "arith-flip":
        bins = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp) and on_line(n)]
        if not bins:
            bins = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp)]
        if not bins:
            return False, tree
        tgt_b = bins[0]
        mapped = ARITH_SWAP.get(type(tgt_b.op))
        if mapped is None:
            return False, tree
        tgt_b.op = mapped()
        return True, tree

    if op == "delete-statement":
        candidates = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.stmt)
            and not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module))
            and on_line(n)
        ]
        if not candidates:
            return False, tree
        target_stmt = candidates[0]
        parent_map = _parent_map(tree)
        parent = parent_map.get(id(target_stmt))
        if parent is None:
            return False, tree
        for _field, value in ast.iter_fields(parent):
            if isinstance(value, list):
                for idx, item in enumerate(value):
                    if item is target_stmt:
                        value[idx] = ast.Pass()
                        return True, tree
        return False, tree
    return changed, tree


def _parent_map(tree: ast.AST) -> dict[int, ast.AST]:
    parents: dict[int, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
    return parents


def _replace_child(parent: ast.AST, old: ast.AST, new: ast.AST) -> None:
    for field, value in ast.iter_fields(parent):
        if value is old:
            setattr(parent, field, new)
            return
        if isinstance(value, list):
            for idx, item in enumerate(value):
                if item is old:
                    value[idx] = new
                    return


def _apply_textual(source: str, line: int | None, before: str, after: str) -> str | None:
    if not before:
        return None
    lines = source.splitlines(keepends=True)
    if line is not None and 1 <= int(line) <= len(lines):
        idx = int(line) - 1
        if before in lines[idx]:
            lines[idx] = lines[idx].replace(before, after, 1)
            return "".join(lines)
    if before in source:
        return source.replace(before, after, 1)
    return None


def mutate_source(source: str, site: dict[str, Any]) -> str | None:
    """Return mutated source for site, or None if the site could not be applied."""
    before = str(site.get("before") or "")
    after = str(site.get("after") or "")
    line_raw = site.get("line")
    try:
        line = int(line_raw) if line_raw is not None else None
    except (TypeError, ValueError):
        line = None
    mutated: str | None = None
    try:
        tree = ast.parse(source)
        ok, new_tree = _mutate_ast(tree, site)
        if ok:
            ast.fix_missing_locations(new_tree)
            mutated = ast.unparse(new_tree)
    except (SyntaxError, ValueError, TypeError):
        mutated = None
    if mutated is not None:
        return mutated
    span = site.get("byte_span")
    if isinstance(span, list) and len(span) == 2:
        try:
            start_b, end_b = int(span[0]), int(span[1])
            raw = source.encode("utf-8")
            if 0 <= start_b < end_b <= len(raw):
                segment = raw[start_b:end_b].decode("utf-8", errors="replace")
                if (not before or segment.strip() == before.strip() or before in segment) and after:
                    return (raw[:start_b] + after.encode("utf-8") + raw[end_b:]).decode(
                        "utf-8", errors="replace"
                    )
        except (TypeError, ValueError, UnicodeDecodeError):
            pass
    if before and after:
        return _apply_textual(source, line, before, after)
    return None


# ---------------------------------------------------------------------------
# In-memory schemata import hook


class _MemLoader(importlib.abc.Loader):
    def __init__(self, path: str, source: str) -> None:
        self.path = path
        self.source = source

    def create_module(self, spec: Any) -> Any:
        return None

    def exec_module(self, module: Any) -> None:
        module.__file__ = self.path
        code = compile(self.source, self.path, "exec")
        exec(code, module.__dict__)


class _MutatingFinder(importlib.abc.MetaPathFinder):
    def __init__(self, sources: dict[str, str]) -> None:
        self.sources = sources

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        except (ImportError, ValueError):
            return None
        if spec is None or not spec.origin:
            return None
        origin = os.path.abspath(spec.origin)
        src = self.sources.get(origin)
        if src is None:
            return None
        loader = _MemLoader(origin, src)
        return importlib.util.spec_from_file_location(
            fullname,
            origin,
            loader=loader,
            submodule_search_locations=spec.submodule_search_locations,
        )


def _install_import_hook(sources: dict[str, str]) -> None:
    if not sources:
        return
    norm_sources = {os.path.abspath(k): v for k, v in sources.items()}
    sys.meta_path.insert(0, _MutatingFinder(norm_sources))
    # Also intercept importlib.util.spec_from_file_location (used by script/validator tests
    # that load production modules directly by path, bypassing sys.meta_path).
    orig_spec_from_file = importlib.util.spec_from_file_location
    _sentinel = object()

    def _patched_spec_from_file_location(
        name: str,
        location: Any = None,
        *,
        loader: Any = None,
        submodule_search_locations: Any = _sentinel,
    ) -> Any:
        if location is not None:
            try:
                abs_loc = os.path.abspath(os.fspath(location))
            except TypeError:
                abs_loc = ""
            src = norm_sources.get(abs_loc)
            if src is not None:
                loader = _MemLoader(abs_loc, src)
        if submodule_search_locations is _sentinel:
            return orig_spec_from_file(name, location, loader=loader)
        return orig_spec_from_file(
            name,
            location,
            loader=loader,
            submodule_search_locations=submodule_search_locations,
        )

    importlib.util.spec_from_file_location = _patched_spec_from_file_location  # type: ignore[assignment]
    # Evict any pre-loaded module matching a mutated path so the hook takes effect.
    for mod_name, mod in list(sys.modules.items()):
        mod_file = getattr(mod, "__file__", None)
        if mod_file and os.path.abspath(str(mod_file)) in norm_sources:
            sys.modules.pop(mod_name, None)


# ---------------------------------------------------------------------------
# File classification / trace helpers


def _is_test_path(rel_path: str) -> bool:
    parts = rel_path.replace("\\", "/").split("/")
    name = parts[-1]
    if {"tests", "test", ".venv", "venv"} & set(parts):
        return True
    if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
        return True
    return False


def _production_files(root: Path) -> set[str]:
    out: set[str] = set()
    skip_dirs = {".git", ".venv", "venv", "target", "__pycache__", ".mypy_cache", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for fname in filenames:
            if not fname.endswith(".py"):
                continue
            full = Path(dirpath) / fname
            try:
                rel = full.resolve().relative_to(root).as_posix()
            except ValueError:
                continue
            if not _is_test_path(rel):
                out.add(str(full.resolve()))
    return out


def _assert_lines_for_file(path: str) -> set[int]:
    try:
        src = Path(path).read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return set()
    return {int(n.lineno) for n in ast.walk(tree) if isinstance(n, ast.Assert)}


def _site_file_abs(root: Path, site: dict[str, Any]) -> Path:
    fp = str(site.get("file_path") or "")
    p = Path(fp)
    if not p.is_absolute():
        p = root / p
    try:
        return p.resolve()
    except OSError:
        return p


# ---------------------------------------------------------------------------
# Baseline trace child


def _make_trace_plugin(
    pytest: Any,
    root: Path,
    plan: dict[str, Any],
    stream_path: Path | None = None,
) -> Any:
    prod_files = _production_files(root)
    site_lines: dict[str, dict[int, list[int]]] = {}
    for site in plan.get("sites") or []:
        try:
            line = int(site.get("line") or 0)
            sid = int(site.get("site_id") or 0)
            abs_path = str(_site_file_abs(root, site))
        except (TypeError, ValueError):
            continue
        site_lines.setdefault(abs_path, {}).setdefault(line, []).append(sid)
    delta_ids = set(str(x) for x in (plan.get("delta_test_ids") or []))
    delta_s_abs: set[str] = set(site_lines.keys())
    for fp in plan.get("delta_s_files") or []:
        p = Path(str(fp))
        if not p.is_absolute():
            p = root / p
        try:
            delta_s_abs.add(str(p.resolve()))
        except OSError:
            delta_s_abs.add(str(p))
    # Scope Class-A fault/retry contract tracing strictly to delta-S files when present
    # so unrelated setup/bootstrap exceptions never mask an unexercised fault contract.
    contract_prod_files: set[str] = delta_s_abs if delta_s_abs else prod_files
    assert_lines_cache: dict[str, set[int]] = {}
    src_line_cache: dict[str, list[str]] = {}
    file_kind_cache: dict[str, tuple[str, str]] = {}
    retry_code_cache: dict[Any, bool] = {}
    root_prefix = str(root.resolve()) + os.sep
    RETRY_TOKENS = frozenset(
        {"retry", "retries", "attempt", "attempts", "backoff", "reconnect", "rollback"}
    )

    class Tracer:
        def __init__(self) -> None:
            self.active = False
            self.current_node = ""
            self.reached: set[int] = set()
            self.prod_hits: set[tuple[str, int]] = set()
            self.assert_count = 0
            self.assert_hits: set[tuple[str, int, int]] = set()
            self.error_branches: set[tuple[str, int, int]] = set()
            self.neg_returns: set[tuple[str, int]] = set()
            self.saved: dict[str, dict[str, Any]] = {}
            self.tool_id: int | None = None
            self.local_codes: set[Any] = set()

        def start(self, nodeid: str) -> None:
            self.current_node = nodeid
            self.reached = set()
            self.prod_hits = set()
            self.assert_count = 0
            self.assert_hits = set()
            self.error_branches = set()
            self.neg_returns = set()
            self.active = True

        def stop(self) -> None:
            self.active = False
            self.saved[self.current_node] = {
                "reached_site_ids": sorted(self.reached),
                "prod_frames_hit": len(self.prod_hits),
                "assertions_executed": self.assert_count,
                "traced_error_branches": len(self.error_branches),
                "traced_negative_return_branches": len(self.neg_returns),
            }

        def _file_kind(self, raw_fn: str) -> tuple[str, str]:
            cached = file_kind_cache.get(raw_fn)
            if cached is not None:
                return cached
            try:
                abs_fn = str(Path(raw_fn).resolve())
            except OSError:
                abs_fn = raw_fn
            if abs_fn in prod_files or abs_fn in site_lines:
                res = ("prod", abs_fn)
            elif abs_fn.startswith(root_prefix) or abs_fn == root_prefix[:-1]:
                res = ("test", abs_fn)
            else:
                res = ("ignore", abs_fn)
            file_kind_cache[raw_fn] = res
            return res

        def _line_text(self, path: str, lineno: int) -> str:
            lines = src_line_cache.get(path)
            if lines is None:
                try:
                    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    lines = []
                src_line_cache[path] = lines
            if 1 <= lineno <= len(lines):
                return lines[lineno - 1]
            return ""

        def _is_retry_code(self, code: Any) -> bool:
            cached = retry_code_cache.get(code)
            if cached is not None:
                return cached
            kind, abs_fn = self._file_kind(code.co_filename)
            if kind != "prod" or abs_fn not in contract_prod_files:
                retry_code_cache[code] = False
                return False
            names = [str(code.co_name or "")]
            names.extend(str(v) for v in getattr(code, "co_varnames", ()))
            names.extend(str(v) for v in getattr(code, "co_names", ()))
            matched = False
            for nm in names:
                parts = re.split(r"[^a-z0-9]+", nm.lower())
                if any(tok in RETRY_TOKENS for tok in parts if tok):
                    matched = True
                    break
            retry_code_cache[code] = matched
            return matched

        def on_py_start(self, code: Any, offset: int) -> Any:
            if self.tool_id is None:
                return sys.monitoring.DISABLE
            kind, abs_fn = self._file_kind(code.co_filename)
            if kind == "ignore":
                return sys.monitoring.DISABLE
            if code not in self.local_codes:
                self.local_codes.add(code)
                mon = sys.monitoring
                if kind == "prod":
                    ev = mon.events.LINE
                    if self._is_retry_code(code):
                        ev |= mon.events.BRANCH | mon.events.JUMP
                    try:
                        mon.set_local_events(self.tool_id, code, ev)
                    except (ValueError, RuntimeError):
                        pass
                elif kind == "test":
                    alines = assert_lines_cache.get(abs_fn)
                    if alines is None:
                        alines = _assert_lines_for_file(abs_fn)
                        assert_lines_cache[abs_fn] = alines
                    if alines:
                        try:
                            mon.set_local_events(self.tool_id, code, mon.events.LINE)
                        except (ValueError, RuntimeError):
                            pass
            return sys.monitoring.DISABLE

        def on_line(self, code: Any, lineno: int) -> Any:
            if not self.active:
                return None
            try:
                kind, abs_fn = self._file_kind(code.co_filename)
                if kind == "prod":
                    ln = int(lineno)
                    self.prod_hits.add((abs_fn, ln))
                    sids = site_lines.get(abs_fn)
                    if sids is not None:
                        for sid in sids.get(ln, ()):
                            self.reached.add(sid)
                    text = self._line_text(abs_fn, ln)
                    if NEG_RETURN_RE.match(text):
                        self.neg_returns.add((abs_fn, ln))
                elif kind == "test":
                    alines = assert_lines_cache.get(abs_fn)
                    if alines and int(lineno) in alines:
                        key = (abs_fn, int(code.co_firstlineno), int(lineno))
                        if key not in self.assert_hits:
                            self.assert_hits.add(key)
                            self.assert_count += 1
            except Exception:  # swallow: exempt PEP 669 callback must not raise into target test execution
                pass
            return None

        def on_branch(self, code: Any, offset: int, dest: int) -> Any:
            if not self.active:
                return None
            if dest < offset and self._is_retry_code(code):
                self.error_branches.add((code.co_filename, int(code.co_firstlineno), int(offset)))
            return None

        def on_jump(self, code: Any, offset: int, dest: int) -> Any:
            if not self.active:
                return None
            if dest < offset and self._is_retry_code(code):
                self.error_branches.add((code.co_filename, int(code.co_firstlineno), int(offset)))
            return None

        def on_raise(self, code: Any, offset: int, exc: Any) -> Any:
            if not self.active:
                return None
            if isinstance(exc, (StopIteration, GeneratorExit, AssertionError)):
                return None
            try:
                kind, abs_fn = self._file_kind(code.co_filename)
                if kind == "prod" and abs_fn in contract_prod_files:
                    self.error_branches.add((abs_fn, int(code.co_firstlineno), int(offset)))
            except Exception:  # swallow: exempt PEP 669 raise callback must not perturb target exceptions
                pass
            return None

        def install(self) -> None:
            mon = sys.monitoring
            for candidate in (3, 4, 5, 2, 0):
                try:
                    mon.use_tool_id(candidate, "test_audit_zygote")
                    self.tool_id = candidate
                    break
                except ValueError:
                    continue
            if self.tool_id is None:
                return
            mon.register_callback(self.tool_id, mon.events.PY_START, self.on_py_start)
            mon.register_callback(self.tool_id, mon.events.LINE, self.on_line)
            mon.register_callback(self.tool_id, mon.events.BRANCH, self.on_branch)
            mon.register_callback(self.tool_id, mon.events.JUMP, self.on_jump)
            mon.register_callback(self.tool_id, mon.events.RAISE, self.on_raise)
            # PY_START and RAISE are enabled globally (RAISE is global-only in PEP 669);
            # stdlib/site-packages code objects are permanently DISABLEd on first PY_START,
            # while repo prod/test code objects get local LINE/(BRANCH|JUMP) events.
            mon.set_events(self.tool_id, mon.events.PY_START | mon.events.RAISE)

    tracer = Tracer()
    tracer.install()

    class TracePlugin:
        def __init__(self) -> None:
            self.outcomes: dict[str, dict[str, str]] = {}
            self.records: list[dict[str, Any]] = []

        def _canonical_nodeid(self, item: Any) -> str:
            file_path = str(item.nodeid).split("::", 1)[0]
            try:
                item_path = getattr(item, "path", None)
                if item_path is not None:
                    file_path = Path(item_path).resolve().relative_to(root).as_posix()
            except ValueError:
                pass
            suffix = str(item.nodeid).split("::", 1)[1] if "::" in str(item.nodeid) else str(item.name)
            return f"{file_path}::{suffix}"

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_call(self, item: Any) -> Any:
            tracer.start(item.nodeid)
            try:
                yield
            finally:
                tracer.stop()

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_makereport(self, item: Any, call: Any) -> Any:
            outcome = yield
            report = outcome.get_result()
            if report.when in ("setup", "call", "teardown"):
                state = self.outcomes.setdefault(item.nodeid, {})
                if report.skipped:
                    state[report.when] = "skipped"
                elif report.failed:
                    state[report.when] = "failed"
                elif report.passed:
                    state[report.when] = "passed"

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_protocol(self, item: Any, nextitem: Any) -> Any:
            t0 = time.perf_counter()
            self.outcomes[item.nodeid] = {}
            outcome = yield
            try:
                outcome.get_result()
            except Exception:  # swallow: exempt pytest hookwrapper re-raises test failures from get_result()
                pass
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            state = self.outcomes.get(item.nodeid, {})
            skipped = any(v == "skipped" for v in state.values())
            failed = any(v == "failed" for v in state.values())
            passed = state.get("call") == "passed" and not failed and not skipped
            stats = tracer.saved.get(
                item.nodeid,
                {
                    "reached_site_ids": [],
                    "prod_frames_hit": 0,
                    "assertions_executed": 0,
                    "traced_error_branches": 0,
                    "traced_negative_return_branches": 0,
                },
            )
            canonical_id = self._canonical_nodeid(item)
            file_path = canonical_id.split("::", 1)[0]
            rec = {
                "test_id": canonical_id,
                "file_path": file_path,
                "was_skipped": bool(skipped),
                "passed": bool(passed),
                "baseline_ms": int(elapsed_ms),
                "reached_site_ids": list(stats["reached_site_ids"]),
                "prod_frames_hit": int(stats["prod_frames_hit"]),
                "assertions_executed": int(stats["assertions_executed"]),
                "traced_error_branches": int(stats["traced_error_branches"]),
                "traced_negative_return_branches": int(
                    stats["traced_negative_return_branches"]
                ),
                "has_static_sut_ref": canonical_id in delta_ids or str(item.nodeid) in delta_ids,
            }
            self.records.append(rec)
            if stream_path is not None:
                try:
                    with open(stream_path, "a", encoding="utf-8") as sf:
                        sf.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        sf.flush()
                except OSError:
                    pass

    return TracePlugin()


def _extra_sys_paths(root: Path, plan: dict[str, Any]) -> list[str]:
    """Discover monorepo Python project roots (pyproject.toml / pytest.ini / src) near target files."""
    paths: list[str] = [str(root)]
    seen: set[str] = {str(root)}
    rel_items: list[str] = list(plan.get("trace_test_files") or [])
    for site in plan.get("sites") or []:
        fp = site.get("file_path")
        if fp:
            rel_items.append(str(fp))
    for rel in rel_items:
        p = Path(rel)
        cur = (p if p.is_absolute() else (root / p)).resolve().parent
        while True:
            for marker in ("pyproject.toml", "pytest.ini", "setup.py", "setup.cfg"):
                if (cur / marker).is_file():
                    s = str(cur)
                    if s not in seen:
                        seen.add(s)
                        paths.insert(0, s)
                    src_dir = cur / "src"
                    if src_dir.is_dir() and str(src_dir) not in seen:
                        seen.add(str(src_dir))
                        paths.insert(0, str(src_dir))
            if cur == root or not str(cur).startswith(str(root)):
                break
            if cur.parent == cur:
                break
            cur = cur.parent
    return paths


def _pytest_config_for(root: Path, rel_target: str) -> tuple[Path, Path | None]:
    """Locate the nearest ancestor pytest configuration directory for a target file."""
    p = Path(rel_target)
    cur = (p if p.is_absolute() else (root / p)).resolve().parent
    while True:
        ini = cur / "pytest.ini"
        if ini.is_file():
            return cur, ini
        pyproj = cur / "pyproject.toml"
        if pyproj.is_file():
            try:
                if "[tool.pytest" in pyproj.read_text(encoding="utf-8", errors="ignore"):
                    return cur, pyproj
            except OSError:
                pass
        setup_cfg = cur / "setup.cfg"
        if setup_cfg.is_file():
            try:
                if "[tool:pytest" in setup_cfg.read_text(encoding="utf-8", errors="ignore"):
                    return cur, setup_cfg
            except OSError:
                pass
        if cur == root or not str(cur).startswith(str(root)):
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    return root, None


def _run_baseline_task(
    root: Path,
    plan: dict[str, Any],
    targets: list[str],
    stream_path: Path | None = None,
) -> tuple[list[dict[str, Any]], int]:
    env_vals = _thread_env(0)
    os.environ.update(env_vals)
    for p in reversed(_extra_sys_paths(root, plan)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pytest  # imported after env setup

    groups: dict[tuple[Path, Path | None], list[str]] = {}
    group_order: list[tuple[Path, Path | None]] = []
    for t in targets:
        key = _pytest_config_for(root, t)
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        abs_t = str((Path(t) if Path(t).is_absolute() else (root / t)).resolve())
        groups[key].append(abs_t)

    all_records: list[dict[str, Any]] = []
    last_rc = 0
    for cfg_dir, cfg_file in group_order:
        plugin = _make_trace_plugin(pytest, root, plan, stream_path=stream_path)
        args = [*PYTEST_BASE_ARGS]
        if cfg_file is not None:
            args.extend(["-c", str(cfg_file), f"--rootdir={cfg_dir}"])
        args.extend(groups[(cfg_dir, cfg_file)])
        os.chdir(cfg_dir)
        if str(cfg_dir) not in sys.path:
            sys.path.insert(0, str(cfg_dir))
        try:
            rc = int(pytest.main(args, plugins=[plugin]))
        except BaseException:
            rc = 1
        all_records.extend(plugin.records)
        if rc != 0:
            last_rc = rc
    os.chdir(root)
    return all_records, (0 if all_records else last_rc)


# ---------------------------------------------------------------------------
# Probe child


def _make_site_probe_plugin(
    pytest: Any,
    root: Path,
    site: dict[str, Any],
    ordered_node_ids: list[str],
    timeouts_by_id: dict[str, float],
    deadline: float,
) -> Any:
    order_map = {nid: idx for idx, nid in enumerate(ordered_node_ids)}

    class SiteProbePlugin:
        def __init__(self) -> None:
            self.probes: list[dict[str, Any]] = []
            self.killed = False
            self.budget_exceeded = False
            self._cur_raw = ""
            self._cur_start = 0.0

        def _canonical_nodeid(self, item: Any) -> str:
            file_path = str(item.nodeid).split("::", 1)[0]
            try:
                item_path = getattr(item, "path", None)
                if item_path is not None:
                    file_path = Path(item_path).resolve().relative_to(root).as_posix()
            except ValueError:
                pass
            suffix = (
                str(item.nodeid).split("::", 1)[1]
                if "::" in str(item.nodeid)
                else str(item.name)
            )
            return f"{file_path}::{suffix}"

        def _classify_exc(self, excinfo: Any) -> str:
            typename = str(getattr(excinfo, "typename", "") or "")
            try:
                msg = str(excinfo.value)
            except Exception:
                msg = ""
            if (
                typename == "AssertionError"
                or typename.endswith("AssertionError")
                or typename in ("Failed", "DidNotRaise")
                or "DID NOT RAISE" in msg
            ):
                return "assertion"
            if typename in GUARD_EXC_NAMES:
                return "guard"
            return "crash"

        def pytest_collection_modifyitems(self, items: list[Any]) -> None:
            items.sort(
                key=lambda it: order_map.get(self._canonical_nodeid(it), len(order_map) + 1)
            )

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_call(self, item: Any) -> Any:
            cid = self._canonical_nodeid(item)
            item_timeout_s = float(timeouts_by_id.get(cid, 0.5))
            if item_timeout_s > 0.0 and hasattr(signal, "setitimer"):
                def _on_alarm(_signum: int, _frame: Any) -> None:
                    raise TimeoutError("probe item timeout")

                prev = signal.signal(signal.SIGALRM, _on_alarm)
                signal.setitimer(signal.ITIMER_REAL, item_timeout_s)
                try:
                    yield
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0.0)
                    signal.signal(signal.SIGALRM, prev)
            else:
                yield

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_protocol(self, item: Any, nextitem: Any) -> Any:
            self._cur_raw = ""
            self._cur_start = time.monotonic()
            outcome = yield
            try:
                outcome.get_result()
            except Exception:  # swallow: exempt pytest hookwrapper re-raises probe failures from get_result()
                pass
            cid = self._canonical_nodeid(item)
            elapsed_ms = int((time.monotonic() - self._cur_start) * 1000)
            raw_kind = self._cur_raw or "crash"
            cell_outcome = _outcome_for_raw(site, {"raw": raw_kind})
            self.probes.append(
                {"test_id": cid, "outcome": cell_outcome, "elapsed_ms": elapsed_ms}
            )
            if isinstance(cell_outcome, dict) and "AssertKill" in cell_outcome:
                self.killed = True
                item.session.shouldstop = True
            elif time.monotonic() >= deadline:
                self.budget_exceeded = True
                item.session.shouldstop = True

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_makereport(self, item: Any, call: Any) -> Any:
            outcome = yield
            report = outcome.get_result()
            if report.when == "call":
                if call.excinfo is None:
                    if report.skipped:
                        self._cur_raw = "skipped"
                    elif report.passed:
                        self._cur_raw = "passed"
                    else:
                        self._cur_raw = "crash"
                else:
                    self._cur_raw = self._classify_exc(call.excinfo)
            elif report.when == "setup" and call.excinfo is not None:
                if report.skipped:
                    self._cur_raw = "skipped"
                else:
                    self._cur_raw = self._classify_exc(call.excinfo)

    return SiteProbePlugin()


def _group_node_ids_by_file(ordered_node_ids: list[str]) -> list[list[str]]:
    batches: dict[str, list[str]] = {}
    order: list[str] = []
    for nid in ordered_node_ids:
        fp = nid.split("::", 1)[0]
        if fp not in batches:
            batches[fp] = []
            order.append(fp)
        batches[fp].append(nid)
    return [batches[fp] for fp in order]


def _run_site_probes_task(
    root: Path,
    plan: dict[str, Any],
    site: dict[str, Any],
    ordered_node_ids: list[str],
    timeouts_by_id: dict[str, float],
    remaining_budget_s: float,
) -> dict[str, Any]:
    os.environ.update(_thread_env(int(site.get("site_id") or 0)))
    abs_file = _site_file_abs(root, site)
    try:
        original = abs_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"probes": [], "mutated": False, "budget_exceeded": False, "error": "source missing"}
    mutated = mutate_source(original, site)
    sources: dict[str, str] = {str(abs_file): mutated if mutated is not None else original}
    _install_import_hook(sources)
    os.chdir(root)
    for p in reversed(_extra_sys_paths(root, plan)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pytest

    deadline = time.monotonic() + max(0.5, remaining_budget_s)
    all_probes: list[dict[str, Any]] = []
    budget_exceeded = False
    for batch in _group_node_ids_by_file(ordered_node_ids):
        if time.monotonic() >= deadline:
            budget_exceeded = True
            break
        fp = batch[0].split("::", 1)[0]
        cfg_dir, cfg_file = _pytest_config_for(root, fp)
        os.chdir(cfg_dir)
        if str(cfg_dir) not in sys.path:
            sys.path.insert(0, str(cfg_dir))
        abs_batch: list[str] = []
        for nid in batch:
            parts = nid.split("::", 1)
            abs_fp = str((Path(parts[0]) if Path(parts[0]).is_absolute() else (root / parts[0])).resolve())
            abs_batch.append(f"{abs_fp}::{parts[1]}" if len(parts) == 2 else abs_fp)
        args = [*PYTEST_BASE_ARGS]
        if cfg_file is not None:
            args.extend(["-c", str(cfg_file), f"--rootdir={cfg_dir}"])
        args.extend(abs_batch)
        plugin = _make_site_probe_plugin(pytest, root, site, batch, timeouts_by_id, deadline)
        try:
            pytest.main(args, plugins=[plugin])
        except BaseException:  # swallow: exempt pytest.main may raise SystemExit on shouldstop
            pass
        all_probes.extend(plugin.probes)
        if plugin.killed:
            break
        if plugin.budget_exceeded:
            budget_exceeded = True
            break
    os.chdir(root)
    return {
        "probes": all_probes,
        "mutated": mutated is not None,
        "budget_exceeded": budget_exceeded,
    }


# ---------------------------------------------------------------------------
# PrewarmedSpawnPool (threaded-parent fallback)


class PrewarmedSpawnPool:
    def __init__(self, root: Path, env: dict[str, str]) -> None:
        self.root = root
        self.env = dict(env)
        self.proc: subprocess.Popen[str] | None = None
        self._spawn()

    def _spawn(self) -> None:
        try:
            self.proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                cwd=str(self.root),
                env=self.env,
                bufsize=1,
            )
            if self.proc.stdout is not None:
                ready, _, _ = select.select([self.proc.stdout.fileno()], [], [], 10.0)
                if ready:
                    line = self.proc.stdout.readline()
                    if not line:
                        self._terminate(self.proc)
                        self.proc = None
            else:
                self._terminate(self.proc)
                self.proc = None
        except OSError:
            self.proc = None

    def _terminate(self, proc: subprocess.Popen[str]) -> None:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except OSError:
            pass

    def run(self, task: dict[str, Any], timeout_s: float) -> Any | None:
        if self.proc is None or self.proc.poll() is not None:
            self._spawn()
        proc = self.proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            return None
        line = ""
        try:
            proc.stdin.write(json.dumps(task) + "\n")
            proc.stdin.flush()
            ready, _, _ = select.select([proc.stdout.fileno()], [], [], timeout_s)
            if ready:
                line = proc.stdout.readline()
        except (OSError, ValueError):
            line = ""
        self._terminate(proc)
        self._spawn()
        if not line:
            return None
        try:
            return json.loads(line)
        except ValueError:
            return None

    def close(self) -> None:
        if self.proc is not None:
            self._terminate(self.proc)
            self.proc = None


def _worker_main() -> int:
    proto_fd = os.dup(1)
    proto = os.fdopen(proto_fd, "w", buffering=1)
    devnull = os.open(os.devnull, os.O_RDWR)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
    except OSError:
        pass
    try:
        import pytest  # noqa: F401 - prewarm before collection imports
    except ImportError:
        pass
    try:
        proto.write(json.dumps({"ready": True}) + "\n")
        proto.flush()
    except OSError:
        return 0
    line = sys.stdin.readline()
    if not line:
        return 0
    try:
        task = json.loads(line)
    except ValueError:
        return 0
    try:
        root = Path(task["root"]).resolve()
        if task.get("kind") == "baseline":
            records, rc = _run_baseline_task(root, task.get("plan") or {}, task.get("targets") or [])
            resp: dict[str, Any] = {"ok": True, "records": records, "rc": rc}
        else:
            result = _run_site_probes_task(
                root,
                task.get("plan") or {},
                task.get("site") or {},
                list(task.get("node_ids") or []),
                dict(task.get("timeouts_by_id") or {}),
                float(task.get("remaining_budget_s") or 10.0),
            )
            resp = {"ok": True, "result": result}
    except BaseException as exc:
        resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        proto.write(json.dumps(resp) + "\n")
        proto.flush()
    except OSError:
        pass
    return 0


# ---------------------------------------------------------------------------
# Ranking / rollup


def _tokens(text: str) -> set[str]:
    out: set[str] = set()
    for tok in TOKEN_RE.findall(text or ""):
        out.add(tok.lower())
        for part in re.split(r"_+|(?<=[a-z])(?=[A-Z])", tok):
            if part:
                out.add(part.lower())
    return out


def _sapient_score(site: dict[str, Any], test_id: str, test_source: str) -> int:
    site_text = " ".join(
        str(site.get(k) or "") for k in ("before", "after", "symbol")
    )
    site_tokens = _tokens(site_text)
    test_tokens = _tokens(test_id)
    if test_source:
        test_tokens |= _tokens(test_source)
    overlap = len(site_tokens & test_tokens)
    literal_overlap = 0
    hay = test_id + "\n" + test_source
    literals = re.findall(r"'([^']+)'", site_text)
    literals += re.findall(r'"([^"]+)"', site_text)
    literals += re.findall(r"\b\d+\b", site_text)
    for sval in literals:
        if sval and sval in hay:
            literal_overlap += 1
    return overlap * 2 + literal_overlap * 3


def _order_reach_tests(
    site: dict[str, Any],
    records: list[dict[str, Any]],
    root: Path,
    delta_ids: list[str],
) -> list[str]:
    delta_pos = {tid: idx for idx, tid in enumerate(delta_ids)}
    source_cache: dict[str, str] = {}
    scored: list[tuple[int, int, int, str]] = []
    for rec in records:
        tid = str(rec["test_id"])
        if int(site["site_id"]) not in [int(x) for x in rec.get("reached_site_ids", [])]:
            continue
        fp = str(rec.get("file_path") or tid.split("::", 1)[0])
        src = source_cache.get(fp)
        if src is None:
            try:
                src = (root / fp).read_text(encoding="utf-8", errors="replace")
            except OSError:
                src = ""
            source_cache[fp] = src
        score = _sapient_score(site, tid, src)
        dpos = delta_pos.get(tid, len(delta_ids) + 1000000)
        in_delta = 0 if tid in delta_pos else 1
        base_ms = int(rec.get("baseline_ms") or 0)
        scored.append((-score, in_delta, base_ms, dpos, len(scored), tid))
    scored.sort()
    return [tid for _, _, _, _, _, tid in scored]


def _normalize_cone(cone: Any) -> tuple[str, list[str]]:
    if isinstance(cone, str):
        return cone, []
    if isinstance(cone, dict):
        if "Partial" in cone:
            val = cone.get("Partial") or {}
            skipped = val.get("skipped_targets") if isinstance(val, dict) else []
            return "Partial", list(skipped or [])
        if "Complete" in cone:
            return "Complete", []
    return "Complete", []


def _role_str(role: Any) -> str:
    if isinstance(role, str):
        return role
    if isinstance(role, dict):
        return next(iter(role), "Standard")
    return "Standard"


def _verdict_uncovered(cone: Any) -> Any:
    kind, skipped = _normalize_cone(cone)
    if kind == "Partial":
        return {"UncoveredOutsideScope": {"skipped_targets": skipped}}
    return "UncoveredInScopedSuite"


def _inconclusive(reason: str) -> dict[str, Any]:
    return {"VerificationInconclusive": {"reason": reason}}


def _rollup(
    role: str,
    reached_count: int,
    probes: list[dict[str, Any]],
    cone: Any,
) -> Any:
    if reached_count == 0:
        return _verdict_uncovered(cone)
    probes_run = len(probes)
    for probe in probes:
        outcome = probe.get("outcome")
        if isinstance(outcome, dict) and "AssertKill" in outcome:
            return {"Killed": {"killer_test": probe["test_id"], "probes_run": probes_run}}
    if any(p.get("outcome") == "Survived" for p in probes):
        return {
            "PseudoTestedSurvived": {
                "reached_count": reached_count,
                "probes_run": probes_run,
            }
        }
    for probe in probes:
        if probe.get("outcome") == "CrashOrTimeout":
            if role == "DefensiveGuard":
                return _inconclusive("GateBudgetExceeded")
            return {
                "PseudoTestedCrashOnly": {
                    "reached_count": reached_count,
                    "crashing_test": probe["test_id"],
                }
            }
    return _inconclusive("GateBudgetExceeded")


def _outcome_for_raw(site: dict[str, Any], raw: dict[str, Any] | None) -> Any:
    if raw is None:
        return "CrashOrTimeout"
    kind = raw.get("raw")
    if kind == "passed" or kind == "skipped":
        return "Survived"
    if kind == "assertion":
        return {"AssertKill": {"via_guard_fallthrough": False}}
    if kind == "guard":
        if _role_str(site.get("role")) == "DefensiveGuard":
            return {"AssertKill": {"via_guard_fallthrough": True}}
        return "CrashOrTimeout"
    return "CrashOrTimeout"


# ---------------------------------------------------------------------------
# Gate orchestration


def _kill_child_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        os.waitpid(pid, 0)
    except OSError:
        pass


def _spawn_site_probe_fork(
    root: Path,
    plan: dict[str, Any],
    site: dict[str, Any],
    ordered_node_ids: list[str],
    timeouts_by_id: dict[str, float],
    remaining_budget_s: float,
) -> tuple[int, SharedIpc]:
    child_ipc = SharedIpc(size=2 * 1024 * 1024)
    child_ipc.clear()
    pid = os.fork()
    if pid == 0:
        try:
            try:
                os.setsid()
            except OSError:
                pass
            devnull = os.open(os.devnull, os.O_RDWR)
            for fd in (0, 1, 2):
                try:
                    os.dup2(devnull, fd)
                except OSError:
                    pass
            result = _run_site_probes_task(
                root, plan, site, ordered_node_ids, timeouts_by_id, remaining_budget_s
            )
            child_ipc.write_json(result)
        except BaseException:  # swallow: exempt forked probe child always exits via os._exit(0)
            pass
        finally:
            os._exit(0)
    return pid, child_ipc


def _finalize_site_result(
    site: dict[str, Any],
    role: str,
    reach: list[str],
    cone: Any,
    site_res: dict[str, Any] | None,
    p_elapsed: int,
    budget_expired: bool,
    diagnostics: list[str],
) -> dict[str, Any]:
    sid = int(site.get("site_id") or 0)
    if site_res is None:
        if budget_expired:
            probes: list[dict[str, Any]] = []
            verdict = _inconclusive("GateBudgetExceeded")
        else:
            probes = [
                {
                    "test_id": reach[0],
                    "outcome": "CrashOrTimeout",
                    "elapsed_ms": p_elapsed,
                }
            ]
            verdict = _rollup(role, len(reach), probes, cone)
    else:
        if not site_res.get("mutated", True):
            diagnostics.append(f"site {sid}: mutation not applied")
        probes = list(site_res.get("probes") or [])
        has_kill = any(
            isinstance(p.get("outcome"), dict) and "AssertKill" in p["outcome"]
            for p in probes
        )
        if site_res.get("budget_exceeded") and not has_kill:
            verdict = _inconclusive("GateBudgetExceeded")
        else:
            verdict = _rollup(role, len(reach), probes, cone)
    return {
        "site": site,
        "verdict": verdict,
        "reached_tests": reach,
        "probes": probes,
        "elapsed_ms": p_elapsed,
    }


def _read_streamed_records(stream_path: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    try:
        with open(stream_path, encoding="utf-8", errors="replace") as sf:
            for line in sf:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and obj.get("test_id"):
                        recs.append(obj)
                except ValueError:
                    continue
    except OSError:
        pass
    return recs


def _baseline_records_fork(
    ipc: SharedIpc, root: Path, plan: dict[str, Any], targets: list[str], timeout_s: float
) -> tuple[list[dict[str, Any]], int, bool]:
    ipc.clear()
    fd, tmp_name = tempfile.mkstemp(prefix="ta_py_trace_", suffix=".jsonl")
    os.close(fd)
    stream_path = Path(tmp_name)

    def child() -> None:
        records, rc = _run_baseline_task(root, plan, targets, stream_path=stream_path)
        ipc.write_json({"records": records, "rc": rc})

    try:
        timed_out = _fork_run(child, timeout_s)
        if timed_out:
            partial = _read_streamed_records(stream_path)
            return partial, (0 if partial else 1), True
        result = ipc.read_json()
        if isinstance(result, dict):
            recs = result.get("records")
            rc = int(result.get("rc") or 0)
            if isinstance(recs, list):
                return recs, rc, False
        partial = _read_streamed_records(stream_path)
        if partial:
            return partial, 0, False
        return [], 1, False
    finally:
        try:
            stream_path.unlink(missing_ok=True)
        except OSError:
            pass


def _run_baseline_batch(
    root: Path,
    plan: dict[str, Any],
    targets: list[str],
    timeout_s: float,
    pool: PrewarmedSpawnPool | None,
    ipc: SharedIpc | None,
    diagnostics: list[str],
) -> tuple[list[dict[str, Any]], int, bool]:
    if not targets:
        return [], 0, False
    if pool is not None:
        resp = pool.run(
            {
                "kind": "baseline",
                "root": str(root),
                "plan": plan,
                "targets": targets,
            },
            timeout_s,
        )
        if isinstance(resp, dict) and resp.get("ok"):
            return list(resp.get("records") or []), int(resp.get("rc") or 0), False
        diagnostics.append("baseline trace failed in spawn fallback")
        return [], 1, True
    if ipc is not None:
        return _baseline_records_fork(ipc, root, plan, targets, timeout_s)
    return [], 1, False


def _probe_sites_batch(
    root: Path,
    plan: dict[str, Any],
    runnable: list[tuple[dict[str, Any], str, list[str], dict[str, float]]],
    cone: Any,
    pool: PrewarmedSpawnPool | None,
    budget_ms: int,
    probe_deadline: float,
    diagnostics: list[str],
) -> tuple[dict[int, dict[str, Any]], int]:
    results: dict[int, dict[str, Any]] = {}
    probe_ms_total = 0
    if not runnable:
        return results, probe_ms_total
    if pool is not None:
        for site, role, reach, timeouts_by_id in runnable:
            sid = int(site.get("site_id") or 0)
            now = time.monotonic()
            if budget_ms <= 0 or now >= probe_deadline:
                results[sid] = {
                    "site": site,
                    "verdict": _inconclusive("GateBudgetExceeded"),
                    "reached_tests": reach,
                    "probes": [],
                    "elapsed_ms": 0,
                }
                continue
            remaining_s = max(0.5, probe_deadline - now)
            outer_timeout_s = max(12.0, remaining_s + 5.0)
            p0 = time.monotonic()
            resp = pool.run(
                {
                    "kind": "site_probes",
                    "root": str(root),
                    "plan": plan,
                    "site": site,
                    "node_ids": reach,
                    "timeouts_by_id": timeouts_by_id,
                    "remaining_budget_s": remaining_s,
                },
                outer_timeout_s,
            )
            p_elapsed = int((time.monotonic() - p0) * 1000)
            probe_ms_total += p_elapsed
            site_res = resp.get("result") if isinstance(resp, dict) and resp.get("ok") else None
            results[sid] = _finalize_site_result(
                site,
                role,
                reach,
                cone,
                site_res,
                p_elapsed,
                time.monotonic() >= probe_deadline,
                diagnostics,
            )
        return results, probe_ms_total

    max_workers = max(1, min(4, os.cpu_count() or 1, len(runnable) or 1))
    queue = list(runnable)
    active: dict[int, tuple[dict[str, Any], str, list[str], SharedIpc, float, float]] = {}
    while queue or active:
        now = time.monotonic()
        while queue and len(active) < max_workers and budget_ms > 0 and now < probe_deadline:
            site, role, reach, timeouts_by_id = queue.pop(0)
            remaining_s = max(0.5, probe_deadline - now)
            pid, child_ipc = _spawn_site_probe_fork(
                root, plan, site, reach, timeouts_by_id, remaining_s
            )
            child_deadline = min(probe_deadline + 2.0, now + max(12.0, remaining_s + 2.0))
            active[pid] = (site, role, reach, child_ipc, now, child_deadline)
            now = time.monotonic()
        if not active:
            for site, _role, reach, _to in queue:
                sid = int(site.get("site_id") or 0)
                results[sid] = {
                    "site": site,
                    "verdict": _inconclusive("GateBudgetExceeded"),
                    "reached_tests": reach,
                    "probes": [],
                    "elapsed_ms": 0,
                }
            queue.clear()
            break
        finished_pids: list[int] = []
        now = time.monotonic()
        for pid, (site, role, reach, child_ipc, t0, cdeadline) in list(active.items()):
            wpid, _status = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                p_elapsed = int((time.monotonic() - t0) * 1000)
                probe_ms_total += p_elapsed
                raw_obj = child_ipc.read_json()
                site_res = raw_obj if isinstance(raw_obj, dict) else None
                try:
                    child_ipc.mm.close()
                except (OSError, BufferError, ValueError):
                    pass
                sid = int(site.get("site_id") or 0)
                results[sid] = _finalize_site_result(
                    site,
                    role,
                    reach,
                    cone,
                    site_res,
                    p_elapsed,
                    time.monotonic() >= probe_deadline,
                    diagnostics,
                )
                finished_pids.append(pid)
            elif now >= cdeadline:
                _kill_child_group(pid)
                p_elapsed = int((time.monotonic() - t0) * 1000)
                probe_ms_total += p_elapsed
                try:
                    child_ipc.mm.close()
                except (OSError, BufferError, ValueError):
                    pass
                sid = int(site.get("site_id") or 0)
                results[sid] = _finalize_site_result(
                    site,
                    role,
                    reach,
                    cone,
                    None,
                    p_elapsed,
                    True,
                    diagnostics,
                )
                finished_pids.append(pid)
        for pid in finished_pids:
            active.pop(pid, None)
        if active and not finished_pids:
            time.sleep(0.005)
    return results, probe_ms_total


def _is_killed_verdict(verdict: Any) -> bool:
    return isinstance(verdict, dict) and "Killed" in verdict


def run_gate(root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    root = root.resolve()
    os.environ.update(THREAD_ENV)
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    diagnostics: list[str] = []
    # Import pytest before measuring threads / forking so children inherit it.
    import pytest  # noqa: F401

    threads = read_proc_threads()
    diagnostics.append(f"Threads={threads}")
    pool: PrewarmedSpawnPool | None = None
    ipc: SharedIpc | None = None
    if threads >= 2:
        pool = PrewarmedSpawnPool(root, {**os.environ, **_thread_env(0)})
        diagnostics.append("fallback: PrewarmedSpawnPool")
    else:
        ipc = SharedIpc()

    trace_files = [str(x) for x in (plan.get("trace_test_files") or [])]
    stage_a_files = [str(x) for x in (plan.get("stage_a_test_files") or [])]
    stage_b_files = [str(x) for x in (plan.get("stage_b_test_files") or [])]
    if not stage_a_files and not stage_b_files:
        stage_a_files = list(trace_files)
    else:
        seen_a = set(stage_a_files)
        stage_b_files = [f for f in stage_b_files if f not in seen_a]

    plan_sites = list(plan.get("sites") or [])
    sites_sorted = sorted(
        plan_sites,
        key=lambda s: float(s.get("survival_score") or 0.0),
        reverse=True,
    )
    delta_ids = [str(x) for x in (plan.get("delta_test_ids") or [])]
    cone = plan.get("cone", "Complete")
    budget_raw = plan.get("gate_budget_ms", 60000)
    budget_ms = int(budget_raw) if budget_raw is not None else 60000
    overall_start = time.monotonic()
    overall_deadline = overall_start + max(0.0, budget_ms / 1000.0)

    build_ms = 0
    trace_ms = 0
    probe_ms_total = 0

    records: list[dict[str, Any]] = []
    seen_record_ids: set[str] = set()

    def _merge_records(new_recs: list[dict[str, Any]]) -> None:
        for r in new_recs:
            tid = str(r.get("test_id") or "")
            if tid and tid not in seen_record_ids:
                seen_record_ids.add(tid)
                records.append(r)

    # -----------------------------------------------------------------------
    # Stage A: Direct Fast Ring (PR-touched non-heavy + stem/direct unit tests)
    # Cap Stage A tracing at 45% (when Stage B exists) or 60% of gate_budget_ms,
    # reserving at least 40% strictly for mutant probing.
    # -----------------------------------------------------------------------
    budget_s = max(0.0, budget_ms / 1000.0)
    trace_ceiling_deadline = overall_start + budget_s * 0.60
    trace_a_start = time.monotonic()
    stage_a_budget_s = budget_s * (0.45 if stage_b_files else 0.60)
    stage_a_deadline = overall_start + stage_a_budget_s
    stage_a_timed_out = False
    stage_a_rc = 0
    batch_size_a = 4
    for idx in range(0, len(stage_a_files), batch_size_a):
        batch = stage_a_files[idx : idx + batch_size_a]
        rem = stage_a_deadline - time.monotonic()
        if idx > 0 and rem < 1.5:
            stage_a_timed_out = True
            diagnostics.append(
                f"stage_a_budget_exceeded: skipped {len(stage_a_files) - idx}/{len(stage_a_files)} targets"
            )
            break
        rem_batches = max(1, (len(stage_a_files) - idx + batch_size_a - 1) // batch_size_a)
        if rem <= 0:
            batch_timeout = 2.0
        elif rem_batches == 1:
            batch_timeout = max(2.0, rem)
        else:
            batch_timeout = max(10.0, min(rem, (rem / rem_batches) * 1.5))
        recs, rc, timed_out = _run_baseline_batch(
            root, plan, batch, batch_timeout, pool, ipc, diagnostics
        )
        _merge_records(recs)
        if timed_out:
            stage_a_timed_out = True
            diagnostics.append(
                f"stage_a trace timed out on batch {idx // batch_size_a + 1} (kept {len(recs)} partial records)"
            )
            if stage_a_deadline - time.monotonic() < 3.0:
                break
        if rc != 0:
            stage_a_rc = rc
    trace_ms += int((time.monotonic() - trace_a_start) * 1000)

    stage_a_collection_failed = bool(
        stage_a_timed_out or (stage_a_files and not records and stage_a_rc != 0)
    )
    if stage_a_collection_failed and not records:
        diagnostics.append(
            f"baseline trace produced 0 records (rc={stage_a_rc}, targets={len(stage_a_files)})"
        )

    results_by_site: dict[int, dict[str, Any]] = {}
    base_record_by_id = {str(r.get("test_id")): r for r in records}

    # Probe all sites reached in Stage A right away so Stage A kills finalize immediately.
    stage_a_runnable: list[tuple[dict[str, Any], str, list[str], dict[str, float]]] = []
    probed_tests_by_site: dict[int, set[str]] = {}
    for site in sites_sorted:
        sid = int(site.get("site_id") or 0)
        role = _role_str(site.get("role"))
        reach = _order_reach_tests(site, records, root, delta_ids)
        if not reach:
            continue
        timeouts_by_id = {
            tid: max(
                0.250,
                3.0 * int((base_record_by_id.get(tid) or {}).get("baseline_ms") or 0) / 1000.0,
            )
            for tid in reach
        }
        stage_a_runnable.append((site, role, reach, timeouts_by_id))
        probed_tests_by_site[sid] = set(reach)

    stage_a_results, p_ms = _probe_sites_batch(
        root, plan, stage_a_runnable, cone, pool, budget_ms, overall_deadline, diagnostics
    )
    probe_ms_total += p_ms
    results_by_site.update(stage_a_results)

    # -----------------------------------------------------------------------
    # Stage B: Outer Reverse Cone (only if sites remain unkilled & trace ceiling allows)
    # -----------------------------------------------------------------------
    open_sites = [
        s
        for s in sites_sorted
        if not _is_killed_verdict((results_by_site.get(int(s.get("site_id") or 0)) or {}).get("verdict"))
    ]
    stage_b_incomplete = False
    stage_b_executed_files = 0
    if stage_b_files and open_sites:
        trace_b_start = time.monotonic()
        batch_size_b = 4
        for idx in range(0, len(stage_b_files), batch_size_b):
            rem = trace_ceiling_deadline - time.monotonic()
            if budget_ms <= 0 or rem < 1.5:
                stage_b_incomplete = True
                diagnostics.append(
                    f"stage_b_budget_exceeded: skipped {len(stage_b_files) - idx}/{len(stage_b_files)} outer targets"
                )
                break
            batch = stage_b_files[idx : idx + batch_size_b]
            rem_batches = max(1, (len(stage_b_files) - idx + batch_size_b - 1) // batch_size_b)
            batch_timeout = rem if rem_batches == 1 else max(10.0, min(rem, (rem / rem_batches) * 1.5))
            recs, _rc, timed_out = _run_baseline_batch(
                root, plan, batch, batch_timeout, pool, ipc, diagnostics
            )
            _merge_records(recs)
            if timed_out:
                stage_b_incomplete = True
                diagnostics.append(
                    f"stage_b trace timed out after {stage_b_executed_files}/{len(stage_b_files)} outer targets (kept {len(recs)} partial records)"
                )
                if trace_ceiling_deadline - time.monotonic() < 3.0:
                    break
            else:
                stage_b_executed_files += len(batch)
        trace_ms += int((time.monotonic() - trace_b_start) * 1000)

        if records:
            base_record_by_id = {str(r.get("test_id")): r for r in records}
            stage_b_runnable: list[tuple[dict[str, Any], str, list[str], dict[str, float]]] = []
            for site in open_sites:
                sid = int(site.get("site_id") or 0)
                role = _role_str(site.get("role"))
                all_reach = _order_reach_tests(site, records, root, delta_ids)
                prev_tested = probed_tests_by_site.get(sid, set())
                new_reach = [tid for tid in all_reach if tid not in prev_tested]
                if not new_reach:
                    continue
                timeouts_by_id = {
                    tid: max(
                        0.250,
                        3.0
                        * int((base_record_by_id.get(tid) or {}).get("baseline_ms") or 0)
                        / 1000.0,
                    )
                    for tid in new_reach
                }
                stage_b_runnable.append((site, role, new_reach, timeouts_by_id))

            if stage_b_runnable:
                stage_b_results, p_ms_b = _probe_sites_batch(
                    root,
                    plan,
                    stage_b_runnable,
                    cone,
                    pool,
                    budget_ms,
                    overall_deadline,
                    diagnostics,
                )
                probe_ms_total += p_ms_b
                for sid, new_res in stage_b_results.items():
                    prev = results_by_site.get(sid)
                    if prev is None:
                        results_by_site[sid] = new_res
                    else:
                        merged_reach = list(prev.get("reached_tests") or [])
                        for t in new_res.get("reached_tests") or []:
                            if t not in merged_reach:
                                merged_reach.append(t)
                        merged_probes = list(prev.get("probes") or []) + list(
                            new_res.get("probes") or []
                        )
                        role = _role_str(new_res["site"].get("role"))
                        if _is_killed_verdict(new_res.get("verdict")) or (
                            isinstance(new_res.get("verdict"), dict)
                            and "VerificationInconclusive" in new_res["verdict"]
                            and not merged_probes
                        ):
                            verdict = new_res["verdict"]
                        else:
                            verdict = _rollup(role, len(merged_reach), merged_probes, cone)
                        results_by_site[sid] = {
                            "site": new_res["site"],
                            "verdict": verdict,
                            "reached_tests": merged_reach,
                            "probes": merged_probes,
                            "elapsed_ms": int(prev.get("elapsed_ms") or 0)
                            + int(new_res.get("elapsed_ms") or 0),
                        }

    if stage_b_files:
        diagnostics.append(
            f"staged_cone: stage_a={len(stage_a_files)} stage_b={stage_b_executed_files}/{len(stage_b_files)}"
        )

    # Finalize any site still without a result (0 reaching tests).
    # Priority 1 soundness: if baseline tracing was truncated by GateBudgetExceeded in Stage A
    # OR Stage B, never emit UncoveredInScopedSuite; downgrade to advisory GateBudgetExceeded.
    trace_budget_truncated = stage_a_timed_out or stage_b_incomplete
    for site in sites_sorted:
        sid = int(site.get("site_id") or 0)
        if sid in results_by_site:
            continue
        if trace_budget_truncated:
            verdict = _inconclusive("GateBudgetExceeded")
        elif stage_a_collection_failed:
            verdict = _inconclusive("BaselineTestFailed")
        else:
            verdict = _verdict_uncovered(cone)
        results_by_site[sid] = {
            "site": site,
            "verdict": verdict,
            "reached_tests": [],
            "probes": [],
            "elapsed_ms": 0,
        }

    if pool is not None:
        pool.close()

    site_results = [
        results_by_site[int(s["site_id"])]
        for s in plan_sites
        if int(s["site_id"]) in results_by_site
    ]
    return {
        "language": str(plan.get("language") or "python"),
        "site_results": site_results,
        "test_traces": records,
        "build_ms": build_ms,
        "trace_ms": trace_ms,
        "probe_ms": probe_ms_total,
        "diagnostics": diagnostics,
    }


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--worker" in args:
        return _worker_main()
    root_str: str | None = None
    i = 0
    while i < len(args):
        if args[i] == "--root" and i + 1 < len(args):
            root_str = args[i + 1]
            i += 2
            continue
        i += 1
    if root_str is None:
        sys.stderr.write("usage: zygote_py.py --root DIR\n")
        return 2
    try:
        plan = json.load(sys.stdin)
    except ValueError as exc:
        sys.stderr.write(f"invalid plan json: {exc}\n")
        return 2
    output = run_gate(Path(root_str), plan)
    sys.stdout.write(json.dumps(output))
    sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
