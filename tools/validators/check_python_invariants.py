#!/usr/bin/env python3
"""Static Python invariant checker and shrink-only ratchet for test-audit.

Encodes historical bug classes discovered in this repository:
- ``py-id-cache-key`` (strict): ``self.<attr>[id(...)]`` / ``.get(id(...))`` cache keys
  that suffer from ``id()`` reuse once AST trees are garbage-collected.
- ``py-silent-io-skip`` (strict on core scanner/validator files): ``except OSError``
  silently returning empty/None or passing instead of failing with a tool error.
- ``py-torch-fp16-train-autocast`` (strict in ``ml/``): ``torch.autocast(..., dtype=torch.float16)``
  without a ``torch.cuda.is_bf16_supported()`` guard.
- ``py-swallowed-error`` (ratchet): bare / ``Exception`` / ``BaseException`` handler with a silent
  body (``pass``, ``continue``, ``...``) unless marked ``# swallow: exempt <reason>``.
- ``py-subprocess-timeout`` (ratchet, non-test files): ``subprocess.run/call/check_call/check_output``
  without ``timeout=`` (or ``timeout=None``) unless marked ``# timeout: exempt <reason>``.
- ``py-guarded-noqa`` (ratchet): ``# noqa`` comments suppressing correctness/silent-failure rules.

Exit codes: 0 pass, 1 violation or stale baseline, 2 tool error.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tools.validators._baseline import (
    Key,
    SampleHit,
    compare_baseline,
    load_baseline,
    write_baseline,
)
from tools.validators._git import repo_root, tracked_files
from tools.validators.failure_format import Failure, ToolError, emit, zero_scan_failure

CHECK = "python-invariants"
DEFAULT_BASELINE_REL = "tools/validators/python_invariants_baseline.json"
LOCK_IN_CMD = "python3 -m tools.validators.check_python_invariants --write-baseline"

BROAD_EXCEPTIONS = frozenset({"Exception", "BaseException"})
IO_EXCEPTIONS = frozenset({"OSError", "IOError"})
SUBPROCESS_RUNNERS = frozenset({"run", "call", "check_call", "check_output"})
GUARDED_NOQA_CODES = frozenset({"BLE001", "S110", "S112", "B904", "F821", "F601", "PLW1510", "B023"})
CACHE_METHODS = frozenset({"get", "setdefault", "pop", "__getitem__", "__setitem__"})

SWALLOW_EXEMPT_RE = re.compile(r"swallow:\s*exempt\b(?P<reason>.*)")
TIMEOUT_EXEMPT_RE = re.compile(r"timeout:\s*exempt\b(?P<reason>.*)")
NOQA_RE = re.compile(r"#\s*noqa\b:?\s*(?P<codes>[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*)", re.IGNORECASE)

STRICT_RULES = frozenset({
    "py-id-cache-key",
    "py-silent-io-skip",
    "py-torch-fp16-train-autocast",
    "py-empty-exempt-reason",
})


@dataclass(frozen=True)
class Finding:
    rule_id: str
    path: str
    line: int
    message: str
    remedy: str


def is_test_path(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    name = parts[-1] if parts else ""
    return name.startswith("test_") or name.endswith("_test.py") or "tests" in parts or name == "conftest.py"


def is_core_scanner_path(rel_path: str) -> bool:
    if is_test_path(rel_path):
        return False
    return rel_path == "testaudit.py" or rel_path.startswith("tools/")


def _marker_status(lines: list[str], line_no: int, pattern: re.Pattern[str]) -> str | None:
    for idx in (line_no, line_no - 1):
        if 1 <= idx <= len(lines):
            match = pattern.search(lines[idx - 1])
            if match:
                return "ok" if match.group("reason").strip() else "empty"
    return None


def _is_id_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "id" and len(node.args) == 1


def _is_self_or_cls_attr(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in {"self", "cls"}


def _exc_names(node: ast.expr | None) -> set[str]:
    if node is None:
        return set()
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Tuple):
        out: set[str] = set()
        for elt in node.elts:
            out.update(_exc_names(elt))
        return out
    return set()


def _is_silent_body(body: list[ast.stmt]) -> bool:
    for stmt in body:
        if isinstance(stmt, ast.Pass | ast.Continue):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis:
            continue
        return False
    return True


def _is_silent_or_empty_return_body(body: list[ast.stmt]) -> bool:
    if _is_silent_body(body):
        return True
    if len(body) == 1:
        stmt = body[0]
        if isinstance(stmt, ast.Return):
            val = stmt.value
            if val is None:
                return True
            if isinstance(val, ast.Constant) and val.value in (None, "", 0, False):
                return True
            if isinstance(val, ast.List | ast.Dict | ast.Tuple | ast.Set) and not (
                getattr(val, "elts", None) or getattr(val, "keys", None)
            ):
                return True
        if isinstance(stmt, ast.Assign):
            val = stmt.value
            if isinstance(val, ast.Constant) and val.value in (None, ""):
                return True
    return False


def _subprocess_aliases(tree: ast.Module) -> tuple[set[str], dict[str, str]]:
    modules: set[str] = set()
    funcs: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess":
                    modules.add(alias.asname or "subprocess")
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            for alias in node.names:
                if alias.name in SUBPROCESS_RUNNERS:
                    funcs[alias.asname or alias.name] = alias.name
    return modules, funcs


def _subprocess_runner_name(call: ast.Call, modules: set[str], funcs: dict[str, str]) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in modules:
        return func.attr if func.attr in SUBPROCESS_RUNNERS else None
    if isinstance(func, ast.Name):
        return funcs.get(func.id)
    return None


def _has_explicit_timeout(call: ast.Call) -> bool:
    if any(kw.arg is None for kw in call.keywords):
        return True
    for kw in call.keywords:
        if kw.arg == "timeout":
            return not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
    return False


def _is_torch_fp16_autocast_call(call: ast.Call) -> bool:
    func = call.func
    is_autocast = False
    if isinstance(func, ast.Attribute) and func.attr == "autocast" and (
        (isinstance(func.value, ast.Name) and func.value.id == "torch")
        or (
            isinstance(func.value, ast.Attribute)
            and func.value.attr == "amp"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "torch"
        )
    ):
        is_autocast = True
    if not is_autocast:
        return False
    for kw in call.keywords:
        if kw.arg == "dtype" and isinstance(kw.value, ast.Attribute) and kw.value.attr == "float16":
            return True
    return False


def _contains_bf16_guard(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr == "is_bf16_supported":
            return True
    return False


def _scan_guarded_noqa(source: str, rel_path: str) -> list[Finding]:
    findings: list[Finding] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            if token.type != tokenize.COMMENT:
                continue
            match = NOQA_RE.search(token.string)
            if not match:
                continue
            codes = sorted({c.strip().upper() for c in match.group("codes").split(",")} & GUARDED_NOQA_CODES)
            if codes:
                findings.append(
                    Finding(
                        rule_id="py-guarded-noqa",
                        path=rel_path,
                        line=token.start[0],
                        message=f"guarded noqa suppression ({', '.join(codes)})",
                        remedy="fix the underlying correctness/error-handling issue instead of suppressing it with # noqa",
                    )
                )
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        raise ToolError(f"cannot tokenize {rel_path}: {exc}") from exc
    return findings


def scan_source(source: str, rel_path: str) -> list[Finding]:
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        raise ToolError(f"syntax error in {rel_path}:{exc.lineno}: {exc.msg}") from exc

    lines = source.splitlines()
    findings: list[Finding] = []
    test_file = is_test_path(rel_path)
    core_scanner = is_core_scanner_path(rel_path)

    modules, funcs = _subprocess_aliases(tree)

    for node in ast.walk(tree):
        # 1. py-id-cache-key: instance/class cache keyed by id(...)
        if isinstance(node, ast.Subscript) and _is_self_or_cls_attr(node.value) and _is_id_call(node.slice):
            findings.append(
                Finding(
                    rule_id="py-id-cache-key",
                    path=rel_path,
                    line=node.lineno,
                    message="instance/class cache indexed by id(...); dropped AST nodes reuse object ids",
                    remedy="key the cache on the object/node itself and clear per-file caches after scanning",
                )
            )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in CACHE_METHODS
            and _is_self_or_cls_attr(node.func.value)
            and node.args
            and _is_id_call(node.args[0])
        ):
            findings.append(
                Finding(
                    rule_id="py-id-cache-key",
                    path=rel_path,
                    line=node.lineno,
                    message=f"instance/class cache .{node.func.attr}(id(...)) risks stale hits after GC",
                    remedy="key the cache on the object/node itself and clear per-file caches after scanning",
                )
            )

        # 2. py-silent-io-skip & py-swallowed-error
        if isinstance(node, ast.ExceptHandler):
            names = _exc_names(node.type)
            is_broad = node.type is None or bool(names & BROAD_EXCEPTIONS)
            if is_broad and _is_silent_body(node.body) and not test_file:
                status = _marker_status(lines, node.lineno, SWALLOW_EXEMPT_RE)
                if status == "empty":
                    findings.append(
                        Finding(
                            rule_id="py-empty-exempt-reason",
                            path=rel_path,
                            line=node.lineno,
                            message="swallow: exempt marker has an empty reason",
                            remedy="provide a concrete reason after `swallow: exempt` or handle the error explicitly",
                        )
                    )
                elif status is None:
                    findings.append(
                        Finding(
                            rule_id="py-swallowed-error",
                            path=rel_path,
                            line=node.lineno,
                            message="broad except with silent body (pass/continue/...)",
                            remedy="narrow the exception type, surface/log the error, or add `# swallow: exempt <reason>`",
                        )
                    )
            elif core_scanner and bool(names & IO_EXCEPTIONS) and _is_silent_or_empty_return_body(node.body):
                status = _marker_status(lines, node.lineno, SWALLOW_EXEMPT_RE)
                if status == "empty":
                    findings.append(
                        Finding(
                            rule_id="py-empty-exempt-reason",
                            path=rel_path,
                            line=node.lineno,
                            message="swallow: exempt marker has an empty reason",
                            remedy="provide a concrete reason after `swallow: exempt` or propagate the OSError",
                        )
                    )
                elif status is None:
                    findings.append(
                        Finding(
                            rule_id="py-silent-io-skip",
                            path=rel_path,
                            line=node.lineno,
                            message="core scanner/validator silently skips OSError instead of failing with exit 2",
                            remedy="propagate the OSError as a tool error (exit 2) or document an explicit `# swallow: exempt <reason>`",
                        )
                    )

        # 3. py-subprocess-timeout (non-test files)
        if isinstance(node, ast.Call) and not test_file and (modules or funcs):
            runner = _subprocess_runner_name(node, modules, funcs)
            if runner is not None and not _has_explicit_timeout(node):
                status = _marker_status(lines, node.lineno, TIMEOUT_EXEMPT_RE)
                if status == "empty":
                    findings.append(
                        Finding(
                            rule_id="py-empty-exempt-reason",
                            path=rel_path,
                            line=node.lineno,
                            message="timeout: exempt marker has an empty reason",
                            remedy="provide a concrete reason after `timeout: exempt` or pass timeout=<seconds>",
                        )
                    )
                elif status is None:
                    findings.append(
                        Finding(
                            rule_id="py-subprocess-timeout",
                            path=rel_path,
                            line=node.lineno,
                            message=f"subprocess.{runner}() called without timeout=",
                            remedy="pass an explicit timeout=<seconds> or document `# timeout: exempt <reason>`",
                        )
                    )

        # 4. py-torch-fp16-train-autocast (ml/ code)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and rel_path.startswith("ml/") and not test_file:
            fp16_calls = [sub for sub in ast.walk(node) if isinstance(sub, ast.Call) and _is_torch_fp16_autocast_call(sub)]
            if fp16_calls and not _contains_bf16_guard(node):
                findings.append(
                    Finding(
                        rule_id="py-torch-fp16-train-autocast",
                        path=rel_path,
                        line=fp16_calls[0].lineno,
                        message="torch.autocast(..., dtype=torch.float16) without torch.cuda.is_bf16_supported() guard",
                        remedy="guard CUDA training autocast with torch.cuda.is_bf16_supported() and use bfloat16 when available",
                    )
                )

    if not test_file:
        findings.extend(_scan_guarded_noqa(source, rel_path))
    return findings


def _collect_targets(root: Path, files: list[str] | None) -> list[str]:
    if files:
        targets = [Path(f).as_posix() for f in files if f.endswith(".py")]
    else:
        targets = tracked_files(root, "*.py")
    return [p for p in sorted(set(targets)) if not p.startswith("conformance/cases/")]


def run(
    root: Path,
    baseline_path: Path,
    *,
    files: list[str] | None = None,
    write: bool = False,
    allow_growth: bool = False,
) -> int:
    targets = _collect_targets(root, files)
    if not targets:
        return emit(
            CHECK,
            0,
            [zero_scan_failure(CHECK, "*.py", "run from a repository checkout containing tracked Python files")],
        )

    strict_failures: list[Failure] = []
    ratchet_counts: Counter[Key] = Counter()
    first_hit: dict[Key, SampleHit] = {}
    scanned = 0

    for rel_path in targets:
        full = root / rel_path
        if not full.is_file():
            raise ToolError(f"tracked Python file missing on disk: {rel_path}")
        scanned += 1
        source = full.read_text(encoding="utf-8-sig")
        for finding in scan_source(source, rel_path):
            if finding.rule_id in STRICT_RULES:
                strict_failures.append(
                    Failure(
                        check_id=CHECK,
                        path=finding.path,
                        line=finding.line,
                        message=f"{finding.rule_id}: {finding.message}",
                        remedy=finding.remedy,
                    )
                )
            else:
                key = (finding.rule_id, finding.path)
                ratchet_counts[key] += 1
                hit = SampleHit(line=finding.line, message=finding.message, remedy=finding.remedy)
                if key not in first_hit or hit.line < first_hit[key].line:
                    first_hit[key] = hit

    if write:
        if files:
            raise ToolError("--write-baseline requires a full-repo scan (do not pass individual files)")
        write_baseline(baseline_path, ratchet_counts, allow_growth=allow_growth)
        print(f"{CHECK}: wrote baseline ({sum(ratchet_counts.values())} findings across {len(ratchet_counts)} rule/file pairs)")
        return 0

    baseline = load_baseline(baseline_path)
    if files:
        scoped_baseline = {k: v for k, v in baseline.items() if k[1] in set(targets)}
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

    return emit(CHECK, scanned, [*strict_failures, *ratchet_failures])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="optional Python files to scan (defaults to all tracked .py files)")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--write-baseline", action="store_true", help="rewrite baseline JSON (refuses growth unless --allow-growth)")
    parser.add_argument("--allow-growth", action="store_true", help="allow baseline counts to increase with --write-baseline")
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
            write=args.write_baseline,
            allow_growth=args.allow_growth,
        )
    except (ToolError, OSError) as exc:
        print(f"ERROR {CHECK}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
