"""Rotten Green runtime assertion liveness helpers.

Tracks per-test executed lines by real source file (never by bare line number),
then classifies DumpRecord.assertion_sites liveness without extra test runs on
Python when baseline coverage already emitted per-file executed lines.
"""
from __future__ import annotations

import os
import sys
import types
from collections.abc import Iterable, Mapping
from typing import Any


def _normalize_pairs(test_pairs: Any) -> list[tuple[str, Any]]:
    if callable(test_pairs):
        return [(getattr(test_pairs, "__name__", "test"), test_pairs)]
    if isinstance(test_pairs, Mapping):
        items: Iterable[Any] = list(test_pairs.items())
        pairs = [(str(tid), fn) for tid, fn in items]
    elif (
        isinstance(test_pairs, tuple)
        and len(test_pairs) == 2
        and isinstance(test_pairs[0], str)
        and callable(test_pairs[1])
    ):
        pairs = [(test_pairs[0], test_pairs[1])]
    else:
        pairs = []
        for i, item in enumerate(test_pairs):
            if callable(item):
                pairs.append((getattr(item, "__name__", f"test_{i}"), item))
            else:
                tid, fn = item
                pairs.append((str(tid), fn))
    for tid, fn in pairs:
        if not callable(fn):
            raise TypeError(f"test {tid!r} is not callable")
    return pairs


def _collect_code_objects(obj: Any, out: set[types.CodeType], seen: set[int]) -> None:
    if isinstance(obj, types.CodeType):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        out.add(obj)
        for const in obj.co_consts:
            if isinstance(const, types.CodeType):
                _collect_code_objects(const, out, seen)
        return
    if isinstance(obj, (types.FunctionType, types.MethodType)):
        _collect_code_objects(obj.__code__, out, seen)
        return
    if isinstance(obj, Mapping):
        for v in obj.values():
            _collect_code_objects(v, out, seen)
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            _collect_code_objects(v, out, seen)
        return
    if isinstance(obj, (types.ModuleType, type)):
        for v in vars(obj).values():
            if isinstance(v, (types.FunctionType, types.MethodType, types.CodeType)):
                _collect_code_objects(v, out, seen)
        return
    code = getattr(obj, "__code__", None)
    if isinstance(code, types.CodeType):
        _collect_code_objects(code, out, seen)


def _normalize_code_objects(code_objects: Any) -> set[types.CodeType]:
    codes: set[types.CodeType] = set()
    seen: set[int] = set()
    if isinstance(code_objects, (types.CodeType, types.FunctionType, types.MethodType)):
        _collect_code_objects(code_objects, codes, seen)
    elif isinstance(code_objects, Mapping) or isinstance(code_objects, (list, tuple, set, frozenset)):
        for obj in code_objects if not isinstance(code_objects, Mapping) else code_objects.values():
            _collect_code_objects(obj, codes, seen)
    elif isinstance(code_objects, (types.ModuleType, type)):
        _collect_code_objects(code_objects, codes, seen)
    else:
        _collect_code_objects(code_objects, codes, seen)
    return codes


def _acquire_monitoring_tool_id(name: str = "rotten-green") -> int | None:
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


def _trace_py312(pairs: list[tuple[str, Any]], codes: set[types.CodeType]) -> dict[str, dict[str, set[int]]] | None:
    mon = sys.monitoring
    tool_id = _acquire_monitoring_tool_id()
    if tool_id is None:
        return None
    covered: dict[str, dict[str, set[int]]] = {tid: {} for tid, _ in pairs}
    current: dict[str, str | None] = {"test_id": None}

    def _on_line(code: types.CodeType, line_number: int) -> Any:
        tid = current["test_id"]
        if tid is not None:
            real = os.path.realpath(code.co_filename)
            covered[tid].setdefault(real, set()).add(int(line_number))
        return mon.DISABLE

    try:
        mon.register_callback(tool_id, mon.events.LINE, _on_line)
        for code in codes:
            mon.set_local_events(tool_id, code, mon.events.LINE)
        for tid, fn in pairs:
            current["test_id"] = tid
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


def _trace_with_settrace(pairs: list[tuple[str, Any]], codes: set[types.CodeType]) -> dict[str, dict[str, set[int]]]:
    covered: dict[str, dict[str, set[int]]] = {tid: {} for tid, _ in pairs}
    current: dict[str, str | None] = {"test_id": None}

    def _tracer(frame: Any, event: str, arg: Any) -> Any:
        if event == "call":
            return _tracer if frame.f_code in codes else None
        if event == "line" and frame.f_code in codes:
            tid = current["test_id"]
            if tid is not None:
                real = os.path.realpath(frame.f_code.co_filename)
                covered[tid].setdefault(real, set()).add(int(frame.f_lineno))
        return _tracer

    for tid, fn in pairs:
        current["test_id"] = tid
        previous = sys.gettrace()
        sys.settrace(_tracer)
        try:
            fn()
        finally:
            sys.settrace(previous)
            current["test_id"] = None
    return covered


def trace_test_coverage_by_file_py(test_pairs: Any, code_objects: Any) -> dict[str, dict[str, set[int]]]:
    """Return test_id -> {realpath(co_filename): set[executed line numbers]}."""
    pairs = _normalize_pairs(test_pairs)
    codes = _normalize_code_objects(code_objects)
    if not codes:
        return {tid: {} for tid, _ in pairs}
    if sys.version_info >= (3, 12) and hasattr(sys, "monitoring"):
        result = _trace_py312(pairs, codes)
        if result is not None:
            return result
    return _trace_with_settrace(pairs, codes)


def _norm_path(path: Any) -> str:
    if path is None:
        return ""
    p = str(path).replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    try:
        p = os.path.normpath(p).replace("\\", "/")
    except (TypeError, ValueError):
        pass
    if p == ".":
        return ""
    return p


def _site_get(site: Any, key: str, default: Any = None) -> Any:
    if isinstance(site, Mapping):
        return site.get(key, default)
    return getattr(site, key, default)


def _site_span(site: Any) -> tuple[int, int]:
    span = _site_get(site, "line_span")
    if isinstance(span, (list, tuple)) and len(span) >= 2:
        return int(span[0]), int(span[1])
    start = _site_get(site, "start")
    end = _site_get(site, "end", start)
    if start is None:
        line = _site_get(site, "line", 0)
        return int(line), int(line)
    return int(start), int(end if end is not None else start)


def _normalize_executed_map(raw: Any) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    if isinstance(raw, Mapping):
        if raw and all(isinstance(v, Mapping) for v in raw.values()):
            for sub in raw.values():
                merged = _normalize_executed_map(sub)
                for f, lines in merged.items():
                    out.setdefault(f, set()).update(lines)
            return out
        for file_name, lines in raw.items():
            if isinstance(lines, (list, tuple, set, frozenset)):
                out.setdefault(_norm_path(file_name), set()).update(int(x) for x in lines)
            elif not isinstance(lines, Mapping):
                try:
                    out.setdefault(_norm_path(file_name), set()).add(int(lines))
                except (TypeError, ValueError):
                    pass
    elif isinstance(raw, (list, tuple, set, frozenset)):
        for item in raw:
            if isinstance(item, Mapping):
                if item and all(isinstance(v, Mapping) for v in item.values()):
                    for sub in item.values():
                        merged = _normalize_executed_map(sub)
                        for f, lines in merged.items():
                            out.setdefault(f, set()).update(lines)
                else:
                    merged = _normalize_executed_map(item)
                    for f, lines in merged.items():
                        out.setdefault(f, set()).update(lines)
    return out


def _merge_executed(executed_lines_by_file: Any, parametrize_group_executed: Any) -> dict[str, set[int]]:
    merged = _normalize_executed_map(executed_lines_by_file)
    if parametrize_group_executed is None:
        return merged
    extra = _normalize_executed_map(parametrize_group_executed)
    for f, lines in extra.items():
        merged.setdefault(f, set()).update(lines)
    return merged


def _path_suffix_match(site_path: str, key: str) -> bool:
    a = site_path.strip("/")
    b = key.strip("/")
    if not a or not b:
        return False
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def _lines_for_file(file_name: Any, executed: dict[str, set[int]]) -> set[int]:
    norm = _norm_path(file_name)
    if norm in executed:
        return executed[norm]
    matches = [lines for key, lines in executed.items() if _path_suffix_match(norm, key)]
    if len(matches) == 1:
        return matches[0]
    return set()


def _site_hit(site: Any, executed: dict[str, set[int]]) -> bool:
    file_name = _site_get(site, "file", "")
    lines = _lines_for_file(file_name, executed)
    start, end = _site_span(site)
    if end < start:
        start, end = end, start
    return bool(lines.intersection(range(start, end + 1)))


def classify_assertion_liveness(
    assertion_sites: Any,
    executed_lines_by_file: Any,
    *,
    test_status: str = "passed",
    parametrize_group_executed: Any = None,
) -> dict[str, Any]:
    """Classify assertion-site runtime liveness for one test."""
    if str(test_status).lower() not in ("passed", "pass", "ok"):
        return {"status": "skipped_non_passing", "unexecuted_sites": [], "executed_sites": []}

    active_sites = [
        s for s in (assertion_sites or [])
        if not bool(_site_get(s, "inside_raises_body", False))
    ]
    if not active_sites:
        return {"status": "absent", "unexecuted_sites": [], "executed_sites": []}

    executed = _merge_executed(executed_lines_by_file, parametrize_group_executed)

    ungrouped: list[Any] = []
    groups: dict[tuple[str, Any], list[Any]] = {}
    for site in active_sites:
        gid = _site_get(site, "branch_group_id")
        if gid is None:
            ungrouped.append(site)
        else:
            key = (_norm_path(_site_get(site, "file", "")), gid)
            groups.setdefault(key, []).append(site)

    executed_sites: list[Any] = []
    unexecuted_sites: list[Any] = []
    hits = 0

    for site in ungrouped:
        if _site_hit(site, executed):
            executed_sites.append(site)
            hits += 1
        else:
            unexecuted_sites.append(site)

    for _key, arms in groups.items():
        if any(_site_hit(arm, executed) for arm in arms):
            executed_sites.extend(arms)
            hits += 1
        else:
            unexecuted_sites.extend(arms)

    all_done = not unexecuted_sites
    if hits == 0:
        status = "present_but_unexecuted"
    elif all_done:
        status = "executed"
    else:
        status = "partially_executed"
    return {
        "status": status,
        "unexecuted_sites": unexecuted_sites,
        "executed_sites": executed_sites,
    }
