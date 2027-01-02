#!/usr/bin/env python3
"""Static analysis guards encoding verified failure patterns for pre-commit and CI.

Rules:
  TA001  Python `id()` stored in a persistent attribute/closure cache or keyed on a
         CodeType (`code`) object (GC address reuse drops tracing or returns stale hits).
  TA002  Hardcoded local user home paths (plus optional `.git/info/hygiene-patterns` or
         `TEST_AUDIT_HYGIENE_REGEX` org/machine hygiene rules).
  TA003  `sites.first()` in `src/runners/*.rs` instead of iterating all `plan.sites`.
  TA004  `starts_with("[FAIL] <TAG>")` in `src/gate_report.rs` without matching `"[WARN] <TAG>"`.
  TA005  `sys.meta_path` mutating hook without `spec_from_file_location` interception.
  TA006  Invalid YAML syntax in `.yml`/`.yaml` files (when PyYAML is installed).
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

BUILTIN_HYGIENE_RE = re.compile(
    r"(?:/(?:home|Users)/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\)"
)
FAIL_PREFIX_RE = re.compile(r'starts_with\(\s*"\[FAIL\]\s+([A-Z0-9_]+)\s*"\s*\)')
SITES_FIRST_RE = re.compile(r"\.sites\.first\s*\(")
CACHE_METHODS = frozenset({"add", "get", "discard", "setdefault", "pop", "update"})
TEXT_EXTS = frozenset(
    {
        ".py",
        ".rs",
        ".ts",
        ".tsx",
        ".js",
        ".mjs",
        ".cjs",
        ".cs",
        ".md",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".sh",
        ".txt",
        ".cfg",
        ".ini",
    }
)


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    message: str


def _load_extra_hygiene_patterns(cwd: Path) -> list[re.Pattern[str]]:
    patterns: list[re.Pattern[str]] = []
    env_rx = os.environ.get("TEST_AUDIT_HYGIENE_REGEX", "").strip()
    if env_rx:
        patterns.append(re.compile(env_rx, re.IGNORECASE))

    candidate_files: list[Path] = [cwd / ".git" / "info" / "hygiene-patterns"]
    proc = subprocess.run(
        ["git", "-C", str(cwd), "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        git_dir = Path(proc.stdout.strip())
        if not git_dir.is_absolute():
            git_dir = (cwd / git_dir).resolve()
        extra = git_dir / "info" / "hygiene-patterns"
        if extra not in candidate_files:
            candidate_files.append(extra)

    for p in candidate_files:
        if not p.is_file():
            continue
        for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            patterns.append(re.compile(line, re.IGNORECASE))
        break
    return patterns


def _is_id_call(node: ast.AST) -> ast.Call | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "id"
        and len(node.args) == 1
    ):
        return node
    return None


def _is_code_arg(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        low = node.id.lower()
        return low == "code" or low.endswith("_code") or low == "co"
    if isinstance(node, ast.Attribute):
        return node.attr == "__code__" or node.attr.endswith("_code")
    return False


def _expr_contains_id_key(
    node: ast.AST, id_vars: dict[str, bool]
) -> tuple[bool, bool]:
    """Return (uses_id, uses_code_id) for a key expression (including tuples)."""
    call = _is_id_call(node)
    if call is not None:
        return True, _is_code_arg(call.args[0])
    if isinstance(node, ast.Name) and node.id in id_vars:
        return True, id_vars[node.id]
    if isinstance(node, ast.Tuple):
        uses_any = False
        uses_code = False
        for elt in node.elts:
            a, b = _expr_contains_id_key(elt, id_vars)
            uses_any = uses_any or a
            uses_code = uses_code or b
        return uses_any, uses_code
    return False, False


def _assigned_names_in_body(stmts: list[ast.stmt]) -> set[str]:
    names: set[str] = set()

    def _collect_target(target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _collect_target(elt)

    def _walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            return
        if isinstance(node, ast.Assign):
            for t in node.targets:
                _collect_target(t)
        elif isinstance(node, (ast.AnnAssign, ast.For)):
            _collect_target(node.target)
        for child in ast.iter_child_nodes(node):
            _walk(child)

    for s in stmts:
        _walk(s)
    return names


def _check_ta001_python(rel: str, src: str, tree: ast.Module) -> list[Violation]:
    lines = src.splitlines()
    violations: list[Violation] = []
    seen_lines: set[int] = set()

    def _allowed(lineno: int) -> bool:
        if 1 <= lineno <= len(lines):
            return "static-guard: allow-id-key" in lines[lineno - 1]
        return False

    def _report(lineno: int, msg: str) -> None:
        if lineno in seen_lines or _allowed(lineno):
            return
        seen_lines.add(lineno)
        violations.append(Violation("TA001", rel, lineno, msg))

    def _is_persistent_container(
        container: ast.AST, local_names: set[str], enclosing_names: set[str]
    ) -> str | None:
        if (
            isinstance(container, ast.Attribute)
            and isinstance(container.value, ast.Name)
            and container.value.id == "self"
        ):
            return f"self.{container.attr}"
        if (
            isinstance(container, ast.Name)
            and container.id not in local_names
            and container.id in enclosing_names
        ):
            return container.id
        return None

    def _collect_value_names(expr: ast.AST, out: set[str]) -> None:
        """Collect variable names referenced as values (excluding direct Call.func)."""
        if isinstance(expr, ast.Name):
            out.add(expr.id)
            return
        if isinstance(expr, ast.Call):
            for a in expr.args:
                _collect_value_names(a, out)
            for kw in expr.keywords:
                _collect_value_names(kw.value, out)
            return
        for c in ast.iter_child_nodes(expr):
            _collect_value_names(c, out)

    def _collect_escaped_names(parent_stmts: list[ast.stmt]) -> set[str]:
        """Collect function names returned or passed as callback arguments in this scope."""
        out: set[str] = set()

        def _walk(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return
            if isinstance(node, ast.Return) and node.value is not None:
                _collect_value_names(node.value, out)
            elif isinstance(node, ast.Call):
                for a in node.args:
                    _collect_value_names(a, out)
                for kw in node.keywords:
                    _collect_value_names(kw.value, out)
            for child in ast.iter_child_nodes(node):
                _walk(child)

        for stmt in parent_stmts:
            _walk(stmt)
        return out

    def _inspect_scope(
        stmts: list[ast.stmt],
        enclosing_names: set[str],
        param_names: set[str],
        *,
        escapes_enclosing: bool,
    ) -> None:
        local_names = _assigned_names_in_body(stmts) | param_names
        escaped_here = _collect_escaped_names(stmts)
        id_vars: dict[str, bool] = {}

        # First pass within this scope (non-descending into nested defs): collect vars carrying id(...).
        def _collect_id_vars(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt = node.targets[0]
                uses_id, uses_code = _expr_contains_id_key(node.value, id_vars)
                if isinstance(tgt, ast.Name) and uses_id:
                    id_vars[tgt.id] = uses_code
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                uses_id, uses_code = _expr_contains_id_key(node.value, id_vars)
                if isinstance(node.target, ast.Name) and uses_id:
                    id_vars[node.target.id] = uses_code
            for child in ast.iter_child_nodes(node):
                _collect_id_vars(child)

        for s in stmts:
            _collect_id_vars(s)

        def _check_use(container: ast.AST, key: ast.AST, lineno: int) -> None:
            uses_id, uses_code = _expr_contains_id_key(key, id_vars)
            if not uses_id:
                return
            persistent = _is_persistent_container(
                container,
                local_names,
                enclosing_names if escapes_enclosing else set(),
            )
            if persistent is not None:
                _report(
                    lineno,
                    f"id() used as key in persistent container `{persistent}`; "
                    "GC address reuse causes silent cache collisions (key on the object or a stable value)",
                )
            elif uses_code:
                _report(
                    lineno,
                    "id(code) used as container key; freed <module>/<class> CodeType addresses are reused "
                    "(key on the CodeType object or (co_filename, co_firstlineno, offset))",
                )

        def _walk_exprs(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
                if node.args.vararg:
                    args.add(node.args.vararg.arg)
                if node.args.kwarg:
                    args.add(node.args.kwarg.arg)
                child_escapes = escapes_enclosing or (node.name in escaped_here)
                _inspect_scope(
                    node.body,
                    enclosing_names | local_names,
                    args,
                    escapes_enclosing=child_escapes,
                )
                return
            if isinstance(node, ast.ClassDef):
                _inspect_scope(
                    node.body,
                    enclosing_names | local_names,
                    set(),
                    escapes_enclosing=True,
                )
                return
            if isinstance(node, ast.Subscript):
                _check_use(node.value, node.slice, getattr(node, "lineno", 1))
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in CACHE_METHODS
                and node.args
            ):
                _check_use(node.func.value, node.args[0], getattr(node, "lineno", 1))
            elif isinstance(node, ast.Compare):
                left = node.left
                for op, comp in zip(node.ops, node.comparators):
                    if isinstance(op, (ast.In, ast.NotIn)):
                        _check_use(comp, left, getattr(node, "lineno", 1))
                    left = comp
            for child in ast.iter_child_nodes(node):
                _walk_exprs(child)

        for s in stmts:
            _walk_exprs(s)

    _inspect_scope(tree.body, set(), set(), escapes_enclosing=False)
    return violations


def _check_ta005_meta_path(rel: str, src: str, tree: ast.Module) -> list[Violation]:
    if rel.startswith("tests/") or "/tests/" in rel:
        return []
    if "spec_from_file_location" in src or "static-guard: allow-meta-path" in src:
        return []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("insert", "append")
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "meta_path"
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id == "sys"
        ):
            return [
                Violation(
                    "TA005",
                    rel,
                    getattr(node, "lineno", 1),
                    "mutates sys.meta_path without intercepting importlib.util.spec_from_file_location",
                )
            ]
    return []


def _check_ta002_hygiene(
    rel: str, src: str, extra_patterns: list[re.Pattern[str]]
) -> list[Violation]:
    if Path(rel).name == "AGENTS.md":
        return []
    has_builtin = BUILTIN_HYGIENE_RE.search(src) is not None
    matched_extra = [pat for pat in extra_patterns if pat.search(src) is not None]
    if not has_builtin and not matched_extra:
        return []
    violations: list[Violation] = []
    for lineno, line in enumerate(src.splitlines(), 1):
        if "static-guard: allow-hygiene" in line:
            continue
        if has_builtin and BUILTIN_HYGIENE_RE.search(line):
            violations.append(
                Violation(
                    "TA002",
                    rel,
                    lineno,
                    "hardcoded local user home path found in tracked file",
                )
            )
            continue
        for pat in matched_extra:
            if pat.search(line):
                violations.append(
                    Violation(
                        "TA002",
                        rel,
                        lineno,
                        "local hygiene pattern matched in tracked file",
                    )
                )
                break
    return violations


def _check_rust_guards(rel: str, src: str) -> list[Violation]:
    violations: list[Violation] = []
    lines = src.splitlines()
    norm = rel.replace("\\", "/")
    if norm.startswith("src/runners/") or "/src/runners/" in norm:
        for lineno, line in enumerate(lines, 1):
            if "static-guard: allow-sites-first" in line:
                continue
            if SITES_FIRST_RE.search(line):
                violations.append(
                    Violation(
                        "TA003",
                        rel,
                        lineno,
                        "`.sites.first()` misses multi-file diffs; iterate all `plan.sites`",
                    )
                )
    if norm == "src/gate_report.rs" or norm.endswith("/src/gate_report.rs"):
        for lineno, line in enumerate(lines, 1):
            if "static-guard: allow-fail-only" in line:
                continue
            m = FAIL_PREFIX_RE.search(line)
            if m:
                tag = m.group(1)
                if f'"[WARN] {tag}' not in src:
                    violations.append(
                        Violation(
                            "TA004",
                            rel,
                            lineno,
                            f'filters `"[FAIL] {tag} "` without matching `"[WARN] {tag} "` for `--fail-on` parity',
                        )
                    )
    return violations


YAML_QUOTED_TRAILING_RE = re.compile(
    r'^\s*(?:-\s+)?[A-Za-z0-9_.-]+\s*:\s*"(?:[^"\\]|\\.)*"\s+[^#\s]'
)


def _check_ta006_yaml(rel: str, src: str) -> list[Violation]:
    for lineno, line in enumerate(src.splitlines(), 1):
        if YAML_QUOTED_TRAILING_RE.match(line):
            return [
                Violation(
                    "TA006",
                    rel,
                    lineno,
                    "invalid YAML scalar: double-quoted value has trailing unquoted tokens (drop leading quotes or use a `|` block scalar)",
                )
            ]
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return []
    try:
        yaml.safe_load(src)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        lineno = int(mark.line) + 1 if mark is not None else 1
        return [Violation("TA006", rel, lineno, f"invalid YAML syntax: {exc}")]
    return []


def check_file(
    path: Path, cwd: Path, extra_hygiene: list[re.Pattern[str]]
) -> list[Violation]:
    if not path.is_file():
        return []
    try:
        raw = path.read_bytes()
    except OSError as exc:  # swallow: exempt unreadable files surface as tool error in main()
        raise OSError(f"cannot read {path}: {exc}") from exc
    if b"\x00" in raw[:8192]:
        return []
    try:
        rel = path.resolve().relative_to(cwd.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()

    ext = path.suffix.lower()
    if ext not in TEXT_EXTS and path.name not in {"Makefile", "Dockerfile", "LICENSE"}:
        return []
    src = raw.decode("utf-8", errors="replace")
    violations: list[Violation] = []
    violations.extend(_check_ta002_hygiene(rel, src, extra_hygiene))

    if ext == ".py":
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError:
            tree = None
        if tree is not None:
            violations.extend(_check_ta001_python(rel, src, tree))
            violations.extend(_check_ta005_meta_path(rel, src, tree))
    elif ext == ".rs":
        violations.extend(_check_rust_guards(rel, src))
    elif ext in {".yml", ".yaml"}:
        violations.extend(_check_ta006_yaml(rel, src))
    return violations


def _default_tracked_files(cwd: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "-C", str(cwd), "ls-files"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [cwd / line for line in proc.stdout.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cwd = Path.cwd()
    paths = [Path(a) for a in args] if args else _default_tracked_files(cwd)
    extra_hygiene = _load_extra_hygiene_patterns(cwd)
    violations: list[Violation] = []
    for p in paths:
        try:
            violations.extend(check_file(p, cwd, extra_hygiene))
        except OSError as exc:
            print(f"static-guards error: {exc}", file=sys.stderr)
            return 2
    for v in violations:
        print(f"{v.path}:{v.line}: {v.rule} {v.message}")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
