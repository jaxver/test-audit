#!/usr/bin/env python3
"""Flag tests that cannot catch a bug: a small set of high-precision static rules for Python tests.

Test names, comments and formatting are never read. Blocking under ``--check``:

* ``py-cannot-fail``: an assertion no behaviour can break (``len(x) >= 0``, ``x or True``, ``a or not a``,
  ``isinstance(x, type(x))``, a non-empty tuple, a truthy literal outside a reached marker).
* ``py-source-grep``: the test reads source text and every assertion is a substring, regex or existence probe.
* ``py-xfail-non-strict``: an xfail that passes whether or not the bug is fixed.

Reported but never blocking:

* ``py-no-assert``: nothing can fail the test. Assertions in helpers, fixtures and imported modules count,
  as does a call that sits inside a raising assertion in a sibling test.
* ``py-weak-only``: every assertion is a non-null, type or non-empty check.

Exit 0 pass, 1 violation, 2 tool error.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CHECK = "test-audit"
BASELINE = ".test-audit-baseline.json"
HELPER_DEPTH = 4
GIT_LOCATION_VARS = {
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_PREFIX",
    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE",
}

HINTS = {
    "py-cannot-fail": "this assertion is true whatever the code does; assert the value the code should produce",
    "py-source-grep": "the test reads source text instead of running it; run the code and assert what it does",
    "py-xfail-non-strict": "set strict=True, or the marker passes whether or not the bug is fixed",
    "py-no-assert": "nothing can fail this test; assert the outcome, or delete it",
    "py-weak-only": "assert the exact value instead of non-null, type or non-empty, or delete the test",
}

REPORT_ONLY = frozenset({"py-no-assert", "py-weak-only"})

CATEGORIES = {
    "py-cannot-fail": "no-outcome", "py-source-grep": "no-outcome", "py-no-assert": "no-outcome",
    "py-weak-only": "weak-assertion", "py-xfail-non-strict": "hygiene",
}
EXCLUDED_PREFIXES = (".agents/skills/",)
SKIP_DIRS = frozenset({".git", "node_modules", ".venv", "venv", "bin", "obj", "__pycache__", ".agents", "artifacts"})

MOCK_WIRING_CALLS = frozenset(
    {
        "assert_called",
        "assert_called_once",
        "assert_called_with",
        "assert_called_once_with",
        "assert_any_call",
        "assert_has_calls",
        "assert_not_called",
        "assert_awaited",
        "assert_awaited_once",
        "assert_awaited_with",
        "assert_awaited_once_with",
        "assert_any_await",
        "assert_has_awaits",
        "assert_not_awaited",
    }
)
NOT_CALLED = frozenset({"assert_not_called", "assert_not_awaited"})
MOCK_WIRING_READS = frozenset(
    {"call_count", "called", "call_args", "call_args_list", "mock_calls", "method_calls", "await_count", "awaited", "await_args"}
)
UNITTEST_WEAK = frozenset({"assertIsNotNone", "assertIsInstance", "assertTrue"})
UNITTEST_RAISES = frozenset({"assertRaises", "assertRaisesRegex", "assertWarns", "assertWarnsRegex"})
TIMERS = frozenset({"perf_counter", "perf_counter_ns", "monotonic", "monotonic_ns", "process_time", "timeit"})
RECORDERS = frozenset({"print", "record_property", "emit_metric", "record_metric"})
NEGATIVE_WORDS = re.compile(
    r"error|invalid|reject|refus|denied|deny|fail|forbid|block|conflict|violation|problem|exit|returncode|status|"
    r"code|warn|reason|stderr|detail|raise|exception|missing|unknown|skip|empty|none|false|not_|cannot|unavailable|"
    r"declin|abort|ignored|outcome|result|ok\b|valid|\berr\b",
    re.IGNORECASE,
)
BOUNDARY = re.compile(
    r"subprocess|popen|check_output|check_call|^os$|^sys$|shutil|socket|ssl|signal|request|httpx|http|url|"
    r"aiohttp|websocket|^time$|sleep|monotonic|perf_counter|datetime|^date$|clock|now$|utcnow|today|environ|env$|"
    r"getenv|setenv|^path$|pathlib|^open$|builtins|tempfile|platform|uuid|random|secrets|getpass|psutil|docker|"
    r"^_?gh(_|$)|^gh|_gh$|git|^_?run$|_run_|run_command|^_?api|_api|transport|launch|spawn|which|webbrowser|smtp|"
    r"logging|logger|^log$|^print$|^input$|stdin|stdout|stderr|argv|executable|frozen|^home$|cwd|exists|is_file|"
    r"is_dir|read_text|write_text|read_bytes|write_bytes|asyncio|create_subprocess|fetch|probe|host|network|"
    r"process|pid|kill|terminate|stat$|mkdir|unlink|rename|replace|getmtime|listdir|glob|walk|scandir|home|"
    r"playwright|browser|selenium|boto|s3|redis|postgres|psycopg|sqlite|connect|dsn|keyring|winreg|ctypes|"
    r"monitor|stdio|pipe|exec|shell|pwsh|powershell|notify|send|mail|slack|webhook|token|secret|credential",
    re.IGNORECASE,
)
PY_BUILTIN_CALLS = frozenset(dir(builtins))
RAISING_CALL = re.compile(r"^(?:assert|expect|validate)")
TIMEOUT_WAITS = frozenset({"wait_for", "wait_until"})
SPY_NAME = re.compile(r"(?:^|_)(?:calls|captured|recorded|received|invocations|spy)$", re.IGNORECASE)
PATCH_CALLS = frozenset({"patch", "object", "setattr", "setenv", "delenv", "setitem", "delitem", "chdir", "syspath_prepend"})
BOUNDARY_MODULES = frozenset(
    {
        "subprocess", "socket", "ssl", "requests", "httpx", "urllib", "urllib3", "http", "aiohttp", "websocket",
        "websockets", "shutil", "psutil", "os", "tempfile", "glob", "platform", "getpass", "signal", "sqlite3",
        "psycopg", "psycopg2", "asyncpg", "docker", "boto3", "selenium", "playwright", "smtplib", "keyring",
        "ctypes", "winreg", "fcntl", "msvcrt", "webbrowser",
    }
)


SOURCE_SUFFIX = re.compile(r"\.(?:cs|xaml|axaml|py)$")
SOURCE_READS = frozenset({"read_text", "read_bytes", "open", "read", "readlines", "getsource", "getsourcelines", "parse"})
BUILTIN_FIXTURES = frozenset(
    {"tmp_path", "tmp_path_factory", "tmpdir", "monkeypatch", "capsys", "capfd", "caplog", "recwarn"}
)
EXTERNAL_ROOTS = frozenset(sys.stdlib_module_names) - {"subprocess", "runpy", "importlib", "multiprocessing"} | {
    "pytest", "_pytest", "hypothesis", "orjson", "yaml", "thefuzz", "rapidfuzz", "numpy", "pandas", "freezegun"
}
FIXTURE_WORDS = re.compile(r"fixture|testdata|test_data|samples?\b", re.IGNORECASE)
TEXT_PROBES = frozenset({"count", "index", "find", "rfind", "rindex", "search", "findall", "match"})
PATH_CALLS = frozenset({"Path", "PurePath", "open", "joinpath", "with_name", "read_text"})
LIVE_BOUNDARIES = BOUNDARY_MODULES - {"os", "tempfile", "glob", "shutil", "platform"}
ARTIFACT_WORDS = re.compile(r"schema", re.IGNORECASE)
TREE_SCANS = frozenset({"glob", "rglob", "iterdir", "walk", "scandir", "listdir"})
MODULE_DUNDERS = frozenset({"self", "cls", "__file__", "__name__", "__doc__"})
DYNAMIC_CALLS = frozenset({"exec", "eval", "compile", "__import__"})
TEST_SUPPORT = re.compile(r"(?:^|/)[^/]*(?:test|helper|fixture|support|assert|conftest)[^/]*(?:/|$)", re.IGNORECASE)


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class Failure:
    path: str
    message: str
    remedy: str
    line: int | None = None


@dataclass(frozen=True)
class Finding:
    path: str
    test: str
    line: int
    rule: str
    hint: str
    category: str | None = None
    related_test: str | None = None
    evidence: dict[str, Any] | None = None


def _finding_dict(finding: Finding) -> dict[str, Any]:
    out: dict[str, Any] = {
        "path": finding.path,
        "test": finding.test,
        "line": finding.line,
        "rule": finding.rule,
        "hint": finding.hint,
    }
    if finding.category is not None:
        out["category"] = finding.category
    return out


@dataclass
class Summary:
    strong: int = 0
    weak: int = 0
    wiring: int = 0
    raises: int = 0
    negative: bool = False
    ordering: bool = False
    timer: bool = False
    records: bool = False
    internal_wiring: int = 0
    spy: int = 0
    patches: int = 0
    internal_targets: list[str] = field(default_factory=list)
    calls: set[str] = field(default_factory=set)
    raise_targets: set[str] = field(default_factory=set)
    not_called: list[tuple[str, int]] = field(default_factory=list)
    xfail_loose: bool = False
    read_counts: list[int] = field(default_factory=list)
    compute_count: bool = False

    def merge_helper(self, other: Summary) -> None:
        self.strong += other.strong
        self.weak += other.weak
        self.wiring += other.wiring
        self.raises += other.raises
        self.negative |= other.negative
        self.ordering |= other.ordering
        self.internal_wiring += other.internal_wiring
        self.spy += other.spy

    @property
    def asserts(self) -> int:
        return self.strong + self.weak + self.wiring + self.raises


# Any attribute in a list, namespaced or not, with or without the Attribute suffix.
CS_TEST_ATTR = re.compile(
    r"[\[,]\s*(?:\w+\.)*(?:\w*Fact|\w*Theory|\w*TestMethod|TestCaseSource|TestCase|Test)(?:Attribute)?\s*(?=[\](,])"
)
CS_METHOD = re.compile(
    r"^[ \t]*((?:\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]\s*)*)"
    r"((?:(?:public|private|protected|internal|static|async|override|virtual|sealed|unsafe|new|extern|partial)\s+)*)"
    r"(?!(?:return|await|new|throw|else|var|using|yield|case|goto)\b)"
    r"[\w.?\[\],]+(?:<[^;{}()=]*>)?[?\[\]]*\s+"
    r"(\w+)\s*(?:<[^;{}()=]*>)?\s*\(",
    re.MULTILINE,
)
CS_LEXEME = re.compile(
    r'//[^\n]*|/\*.*?\*/|[$@]*("{3,}).*?\1|\$?@\$?"(?:[^"]|"")*"|\$?"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.){1,6}\'',
    re.DOTALL,
)


def is_csharp_test_file(path: str) -> bool:
    if not path.endswith(".cs") or path.startswith(EXCLUDED_PREFIXES):
        return False
    parts = path.split("/")[:-1]
    if any(part in {"bin", "obj"} for part in parts):
        return False
    return any(part in {"tests", "Tests"} or part.endswith("Tests") for part in parts)


def call_span(text: str, open_at: int) -> str:
    if open_at < 0:
        return ""
    depth = 0
    for i in range(open_at, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_at : i + 1]
    return text[open_at:]


def blank_csharp(text: str) -> str:
    def wipe(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith(("//", "/*")):
            return re.sub(r"[^\n]", " ", token)
        quote = token.index(token.lstrip("$@")[0])
        head = token[: quote + 1]
        if token.lstrip("$@").startswith('"""'):
            width = len(match.group(1))
            head = token[: quote + width]
            return head + re.sub(r"[^\n]", " ", token[len(head) : -width]) + token[-width:]
        return head + re.sub(r"[^\n]", " ", token[len(head) : -1]) + token[-1]

    return CS_LEXEME.sub(wipe, text)


def statement_end(text: str, start: int) -> int:
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == ";" and depth <= 0:
            return i
    return len(text)


def csharp_methods(text: str) -> Iterator[tuple[str, str, int, str]]:
    pos = 0
    while True:
        match = CS_METHOD.search(text, pos)
        if not match:
            return
        params = call_span(text, match.end() - 1)
        after = match.end() - 1 + len(params)
        rest = text[after : after + 400]
        stripped = rest.lstrip()
        offset = after + len(rest) - len(stripped)
        name = match.group(3)
        if stripped.startswith("=>"):
            end = statement_end(text, offset)
            yield name, match.group(1), match.start(), text[offset:end]
            pos = end
        elif stripped.startswith("{") or re.match(r"where\b|:\s*(?:base|this)\s*\(", stripped):
            brace = text.find("{", offset)
            if brace < 0:
                return
            depth = 0
            end = len(text)
            for k in range(brace, len(text)):
                if text[k] == "{":
                    depth += 1
                elif text[k] == "}":
                    depth -= 1
                    if depth == 0:
                        end = k + 1
                        break
            yield name, match.group(1), match.start(), text[brace:end]
            pos = brace + 1
        else:
            pos = match.end()


def is_python_test_file(path: str) -> bool:
    if not path.endswith(".py") or path.startswith(EXCLUDED_PREFIXES):
        return False
    parts = path.split("/")
    name = parts[-1]
    if name == "conftest.py":
        return False
    return name.startswith("test_") or name.endswith("_test.py")


def in_scope(path: str) -> bool:
    if path.startswith(EXCLUDED_PREFIXES):
        return False
    return is_python_test_file(path) or is_csharp_test_file(path)


def _walk_nodes(node: ast.AST) -> list[ast.AST]:
    out = [node]
    for cur in out:
        out.extend(ast.iter_child_nodes(cur))
    return out


def dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    elif isinstance(node, ast.Call):
        parts.append(dotted(node.func) + "()")
    else:
        return ""
    return ".".join(reversed(parts))


def call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def is_weak_test(test: ast.expr) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return all(is_weak_test(value) for value in test.values)
    if isinstance(test, ast.Constant):
        return True
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op, right = test.ops[0], test.comparators[0]
        if isinstance(op, ast.IsNot) and isinstance(right, ast.Constant) and right.value is None:
            return True
        if (
            isinstance(test.left, ast.Call)
            and call_name(test.left) == "len"
            and isinstance(right, ast.Constant)
            and (
                (isinstance(op, ast.Gt) and right.value == 0)
                or (isinstance(op, ast.GtE) and right.value == 1)
                or (isinstance(op, ast.NotEq) and right.value == 0)
            )
        ):
            return True
    if isinstance(test, ast.Call) and isinstance(test.func, ast.Name):
        return test.func.id in {"isinstance", "callable", "hasattr"}
    return False


def is_always_true(test: ast.expr) -> bool:
    """True when no value of the code under test can make ``assert test`` fail."""
    if isinstance(test, ast.Constant):
        return bool(test.value)
    if isinstance(test, ast.Tuple):
        return bool(test.elts)
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        if any(isinstance(v, ast.Constant) and v.value for v in test.values):
            return True
        return any(_negates(a, b) for a in test.values for b in test.values)
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        left, op, right = test.left, test.ops[0], test.comparators[0]
        if isinstance(op, (ast.Lt, ast.LtE)):
            left, right = right, left
            op = ast.Gt() if isinstance(op, ast.Lt) else ast.GtE()
        if isinstance(left, ast.Call) and call_name(left) == "len":
            text = ast.unparse(right)
            return (isinstance(op, ast.GtE) and text == "0") or (isinstance(op, ast.Gt) and text == "-1")
        return False
    if isinstance(test, ast.Call) and call_name(test) == "isinstance" and len(test.args) == 2:
        value, kind = test.args
        return (
            isinstance(kind, ast.Call)
            and call_name(kind) == "type"
            and len(kind.args) == 1
            and ast.dump(kind.args[0]) == ast.dump(value)
        )
    return False


def _negates(a: ast.expr, b: ast.expr) -> bool:
    if isinstance(a, ast.UnaryOp) and isinstance(a.op, ast.Not):
        return ast.dump(a.operand) == ast.dump(b)
    if isinstance(a, ast.Compare) and isinstance(b, ast.Compare) and len(a.ops) == len(b.ops) == 1:
        opposite = (type(a.ops[0]), type(b.ops[0])) in {(ast.Is, ast.IsNot), (ast.Eq, ast.NotEq), (ast.In, ast.NotIn)}
        return (
            opposite
            and ast.dump(a.left) == ast.dump(b.left)
            and ast.dump(a.comparators[0]) == ast.dump(b.comparators[0])
        )
    return False


def cannot_fail_line(nodes: list[ast.AST]) -> int | None:
    """Line of the first assertion that cannot fail, if any."""
    # A literal ``assert True`` beside another way to fail is a reached marker.
    marker_ok = any(
        isinstance(n, ast.Raise)
        or (isinstance(n, ast.Call) and call_name(n) == "fail")
        or (isinstance(n, ast.Assert) and isinstance(n.test, ast.Constant) and not n.test.value)
        for n in nodes
    )
    lines = []
    for node in nodes:
        test = None
        if isinstance(node, ast.Assert):
            test = node.test
        elif isinstance(node, ast.Call) and node.args:
            name = call_name(node)
            if name == "assertTrue":
                test = node.args[0]
            elif name in {"assertGreaterEqual", "assertGreater"} and len(node.args) >= 2:
                op = ast.GtE() if name == "assertGreaterEqual" else ast.Gt()
                test = ast.Compare(left=node.args[0], ops=[op], comparators=[node.args[1]])
        if test is None or (marker_ok and isinstance(test, ast.Constant)):
            continue
        if is_always_true(test):
            lines.append(node.lineno)
    return min(lines, default=None)


def is_negative_expr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.Not):
            return True
        if isinstance(sub, (ast.List, ast.Dict, ast.Set, ast.Tuple)) and not (
            getattr(sub, "elts", None) or getattr(sub, "keys", None)
        ):
            return True
        if isinstance(sub, ast.Compare):
            if any(isinstance(op, (ast.NotEq, ast.NotIn)) for op in sub.ops):
                return True
            if is_nonzero_exit(sub):
                return True
            if any(isinstance(c, ast.Constant) and c.value in (None, False) for c in sub.comparators) and not any(
                isinstance(op, ast.IsNot) for op in sub.ops
            ):
                return True
        if isinstance(sub, ast.Constant):
            value = sub.value
            if value is False or (isinstance(value, int) and not isinstance(value, bool) and 400 <= value < 600):
                return True
            if isinstance(value, str) and NEGATIVE_WORDS.search(value):
                return True
        if isinstance(sub, ast.Name) and NEGATIVE_WORDS.search(sub.id):
            return True
        if isinstance(sub, ast.Attribute) and NEGATIVE_WORDS.search(sub.attr):
            return True
    return False


def is_nonzero_exit(compare: ast.Compare) -> bool:
    return (
        isinstance(compare.left, ast.Call)
        and call_name(compare.left) == "main"
        and any(
            isinstance(c, ast.Constant) and type(c.value) is int and c.value != 0 for c in compare.comparators
        )
    )


def is_fixture(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        dotted(d.func if isinstance(d, ast.Call) else d).split(".")[-1] == "fixture" for d in fn.decorator_list
    )


def names_assigned(node: ast.Assign | ast.AnnAssign) -> set[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return {sub.id for target in targets for sub in ast.walk(target) if isinstance(sub, ast.Name)}


def has_ordering(node: ast.AST) -> bool:
    return any(
        isinstance(sub, ast.Compare) and any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in sub.ops)
        for sub in ast.walk(node)
    ) or any(isinstance(sub, ast.Call) and call_name(sub) in {"min", "max"} for sub in ast.walk(node))


def is_boundary_target(target: str) -> bool:
    return any(BOUNDARY.search(segment) for segment in target.replace("()", "").split(".") if segment)


def names_in(node: ast.AST) -> set[str]:
    found: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            name = call_name(sub)
            if name:
                found.add(name)
        elif isinstance(sub, ast.Name):
            found.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            found.add(sub.attr)
    return found


def parametrize_names(decorators: list[ast.expr]) -> set[str]:
    found: set[str] = set()
    for decorator in decorators:
        if not (isinstance(decorator, ast.Call) and dotted(decorator.func).endswith("parametrize") and decorator.args):
            continue
        first = decorator.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            found |= {part.strip() for part in first.value.split(",")}
        elif isinstance(first, (ast.List, ast.Tuple)):
            found |= {elt.value for elt in first.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)}
    return found


def bound_names(node: ast.AST) -> set[str]:
    found: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            found.add(sub.id)
        elif isinstance(sub, ast.arg):
            found.add(sub.arg)
        elif (
            (isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub is not node)
            or (isinstance(sub, ast.ExceptHandler) and sub.name)
        ):
            found.add(sub.name)
    return found


def is_literal_text(node: ast.expr) -> bool:
    return (isinstance(node, ast.Constant) and isinstance(node.value, str)) or isinstance(node, ast.JoinedStr)


def is_grep_operand(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant) and type(node.value) in {int, str}:
        return True
    if isinstance(node, (ast.List, ast.Tuple)):
        return all(is_grep_operand(elt) for elt in node.elts)
    if isinstance(node, ast.Call):
        name = call_name(node)
        if name in TEXT_PROBES and node.args and is_literal_text(node.args[0]):
            return True
        if name == "len" and node.args:
            return is_grep_operand(node.args[0])
    return False


def is_grep_assert(test: ast.expr) -> bool:
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return is_grep_assert(test.operand)
    if isinstance(test, ast.BoolOp):
        return all(is_grep_assert(value) for value in test.values)
    if isinstance(test, ast.Call):
        name = call_name(test)
        if name in {"search", "match", "fullmatch", "findall"} and test.args and is_literal_text(test.args[0]):
            return True
        return name in {"exists", "is_file", "is_dir"} and not test.args
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op = test.ops[0]
        if isinstance(op, (ast.In, ast.NotIn)):
            return is_literal_text(test.left)
        return is_grep_operand(test.left) and is_grep_operand(test.comparators[0])
    return False


def is_local_code(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    reads = any(isinstance(sub, ast.Call) and call_name(sub) in SOURCE_READS | {"load", "safe_load"} for sub in ast.walk(fn))
    return bool(fn.args.args or fn.args.posonlyargs or fn.args.kwonlyargs) and not reads


class PythonModule:
    def __init__(self, scanner: Scanner, path: str, tree: ast.Module) -> None:
        self.scanner = scanner
        self.path = path
        self.tree = tree
        self.functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        self.imports: dict[str, tuple[str, str | None]] = {}
        self.top_level: dict[str, ast.AST] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.top_level.setdefault(node.name, node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                for name in names_assigned(node):
                    self.top_level.setdefault(name, node.value)
        for node in tree.body:
            self._collect(node)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.imports[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname else alias.name.split(".")[0],
                        None,
                    )
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                for alias in node.names:
                    self.imports[alias.asname or alias.name] = (node.module, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.level:
                base = "/".join(path.split("/")[: -node.level])
                module = ".".join(filter(None, [base.replace("/", "."), node.module or ""]))
                for alias in node.names:
                    self.imports[alias.asname or alias.name] = ("." + module, alias.name)

    def _collect(self, node: ast.stmt) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.functions.setdefault(node.name, node)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("test"):
                    self.functions.setdefault(item.name, item)


class Scanner:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.tests = 0  # test functions and methods discovered, whatever rules apply to them
        self._modules: dict[str, PythonModule | None] = {}
        self._summaries: dict[ast.AST, Summary] = {}  # keyed by node: id() is reused once a tree is dropped
        self._tokens: dict[str, frozenset[str]] = {}
        self._resolve_cache: dict[tuple[str, str], str | None] = {}
        self._cs_index: dict[str, dict[str, list[tuple[str, str]]]] = {}
        self._cs_summaries: dict[tuple[str, str], Summary] = {}
        self._cs_texts: dict[str, str] = {}
        self._boundary_reach: dict[ast.AST, bool] = {}
        self._enum_cache: dict[tuple[str, str], dict[tuple[str, str], str]] = {}
        self._wrapper_cache: dict[tuple[str, str], tuple[str, str, str, tuple[str, ...]] | None] = {}
        self._repo_num_consts: dict[str, dict[str, int | float]] = {}
        self._cs_narrowed_summaries: dict[tuple[str, str], Summary] = {}
        self._mutable_globals: dict[str, frozenset[str]] = {}

    def module(self, path: str) -> PythonModule | None:
        if path not in self._modules:
            try:
                tree = ast.parse((self.root / path).read_text(encoding="utf-8-sig", errors="replace"))
            except (SyntaxError, ValueError):
                self._modules[path] = None
            else:
                self._modules[path] = PythonModule(self, path, tree)
        return self._modules[path]

    def resolve_module(self, from_path: str, dotted_name: str) -> str | None:
        key = (from_path.rsplit("/", 1)[0] if "/" in from_path else "", dotted_name)
        if key in self._resolve_cache:
            return self._resolve_cache[key]
        result = None
        rel = dotted_name.lstrip(".").replace(".", "/")
        if dotted_name.startswith("."):
            bases = [""]
        else:
            parts = from_path.split("/")[:-1]
            bases = ["/".join(parts[:i]) for i in range(len(parts), -1, -1)]
        for base in bases:
            stem = f"{base}/{rel}" if base else rel
            for candidate in (f"{stem}.py", f"{stem}/__init__.py"):
                if (self.root / candidate).is_file():
                    result = candidate
                    break
            if result:
                break
        self._resolve_cache[key] = result
        return result


    def conftests(self, path: str) -> list[PythonModule]:
        parts = path.split("/")[:-1]
        found = []
        for i in range(len(parts), -1, -1):
            candidate = "/".join(parts[:i] + ["conftest.py"])
            if (self.root / candidate).is_file():
                module = self.module(candidate)
                if module:
                    found.append(module)
        return found

    def helper_module(self, path: str | None) -> PythonModule | None:
        if not path or not TEST_SUPPORT.search(path):
            return None
        return self.module(path)

    def lookup_helper(
        self, module: PythonModule, call: ast.Call, params: set[str]
    ) -> tuple[PythonModule, ast.FunctionDef | ast.AsyncFunctionDef] | None:
        func = call.func
        name = None
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if func.value.id in {"self", "cls"}:
                name = func.attr
            elif func.value.id in module.imports:
                target, member = module.imports[func.value.id]
                resolved = self.resolve_module(module.path, f"{target}.{member}" if member else target)
                other = self.helper_module(resolved)
                if other and func.attr in other.functions:
                    return other, other.functions[func.attr]
                return None
        if not name:
            return None
        if name in module.functions and not (name.startswith("test") and name not in params):
            return module, module.functions[name]
        if name in module.imports:
            target, member = module.imports[name]
            if member:
                resolved = self.resolve_module(module.path, target)
                other = self.helper_module(resolved)
                if other and member in other.functions:
                    return other, other.functions[member]
        for conftest in self.conftests(module.path):
            if name in conftest.functions:
                return conftest, conftest.functions[name]
        return None

    def summarize(
        self,
        module: PythonModule,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        depth: int,
        stack: tuple[int, ...] = (),
        fn_nodes: list[ast.AST] | None = None,
    ) -> Summary:
        cached = self._summaries.get(fn) if stack else None
        if cached is not None:
            return cached
        summary = Summary()
        params = {arg.arg for arg in fn.args.args + fn.args.kwonlyargs}
        patched: dict[str, bool] = {}
        nodes = fn_nodes if fn_nodes is not None else _walk_nodes(fn)
        {
            node.name: node for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fn
        }
        for decorator in fn.decorator_list:
            self._decorator(decorator, summary)
        for node in list(fn.decorator_list) + nodes:
            if isinstance(node, ast.Call) and call_name(node) in PATCH_CALLS:
                target = self._patch_target(module, node)
                if target is not None and target.startswith("repo:") and not is_boundary_target(target):
                    summary.patches += 1
        for node in nodes:
            if isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    expr = item.context_expr
                    if isinstance(expr, ast.Call):
                        if self._is_raises(expr):
                            for stmt in node.body:
                                summary.raise_targets |= names_in(stmt)
                        target = self._patch_target(module, expr)
                        if target is not None and isinstance(item.optional_vars, ast.Name):
                            patched[item.optional_vars.id] = not is_boundary_target(target)
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                target = self._patch_target(module, node.value)
                if target is not None:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            patched[tgt.id] = not is_boundary_target(target)
        for node in nodes:
            if node is fn:
                continue
            if isinstance(node, ast.Assert):
                self._assert(node, summary, patched)
            elif isinstance(node, ast.Raise) and node.exc is not None:
                exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
                if dotted(exc).split(".")[-1] in {"AssertionError", "Failed"} or dotted(exc).endswith("fail.Exception"):
                    summary.strong += 1
                    summary.negative = True
            elif isinstance(node, ast.Call):
                self._call(module, node, summary, patched, params, depth, stack + (id(fn),))
        if stack:
            self._summaries[fn] = summary
        return summary

    def _decorator(self, decorator: ast.expr, summary: Summary) -> None:
        text = dotted(decorator.func if isinstance(decorator, ast.Call) else decorator)
        if text.endswith("mark.xfail"):
            strict = isinstance(decorator, ast.Call) and any(
                kw.arg == "strict" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in decorator.keywords
            )
            summary.xfail_loose = not strict

    def _is_raises(self, call: ast.Call) -> bool:
        name = dotted(call.func)
        return name.endswith(("pytest.raises", "pytest.warns")) or name in {"raises"} or call_name(call) in UNITTEST_RAISES

    def _patch_target(self, module: PythonModule, call: ast.Call) -> str | None:
        name = dotted(call.func)
        last = name.split(".")[-1]
        if last == "object" and name.endswith("patch.object") and len(call.args) >= 2:
            owner = self._owner(module, call.args[0])
            attr = call.args[1].value if isinstance(call.args[1], ast.Constant) else ""
            return f"{owner}.{attr}" if owner is not None else "external." + str(attr)
        if last == "patch" and call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
            return self._string_target(module, call.args[0].value)
        if last == "setattr" and name.startswith("monkeypatch") and call.args:
            first = call.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                return self._string_target(module, first.value)
            if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant):
                owner = self._owner(module, first)
                return f"{owner}.{call.args[1].value}" if owner is not None else f"external.{call.args[1].value}"
            return "external"
        if last in {"setenv", "delenv", "setitem", "delitem", "chdir", "syspath_prepend"} and name.startswith("monkeypatch"):
            return "os.environ"
        return None

    def _string_target(self, module: PythonModule, target: str) -> str:
        parts = target.split(".")
        for i in range(len(parts) - 1, 0, -1):
            if self.resolve_module(module.path, ".".join(parts[:i])):
                return "repo:" + target if not is_boundary_target(".".join(parts[i:])) else target
        return "external." + target

    def _owner(self, module: PythonModule, node: ast.expr) -> str | None:
        text = dotted(node)
        if not text:
            return None
        head = text.split(".")[0]
        if head in module.imports:
            target, member = module.imports[head]
            full = f"{target}.{member}" if member else target
            if self.resolve_module(module.path, full) or self.resolve_module(module.path, target):
                return "repo:" + text
            return "external." + text
        if head in module.functions or any(
            isinstance(n, ast.ClassDef) and n.name == head for n in module.tree.body
        ):
            return None
        return None


    def _assert(self, node: ast.Assert, summary: Summary, patched: dict[str, bool]) -> None:
        test = node.test
        reads = [
            sub
            for sub in ast.walk(test)
            if isinstance(sub, ast.Attribute) and sub.attr in MOCK_WIRING_READS
        ]
        if is_negative_expr(test):
            summary.negative = True
        if has_ordering(test):
            summary.ordering = True
        if reads or any(SPY_NAME.search(name) for name in names_in(test)):
            summary.spy += 1
        if reads:
            summary.wiring += 1
            if any(patched.get(dotted(sub.value).split(".")[0], False) for sub in reads):
                summary.internal_wiring += 1
            for sub in reads:
                if sub.attr in {"called", "call_count", "await_count", "awaited"} and isinstance(sub.value, ast.Attribute):
                    zero = (
                        isinstance(test, ast.UnaryOp)
                        or (
                            isinstance(test, ast.Compare)
                            and any(isinstance(c, ast.Constant) and c.value in (0, False) for c in test.comparators)
                        )
                    )
                    if zero:
                        summary.not_called.append((sub.value.attr, node.lineno))
        elif is_weak_test(test):
            summary.weak += 1
        else:
            summary.strong += 1

    def _call(
        self,
        module: PythonModule,
        node: ast.Call,
        summary: Summary,
        patched: dict[str, bool],
        params: set[str],
        depth: int,
        stack: tuple[int, ...],
    ) -> None:
        name = call_name(node)
        full = dotted(node.func)
        summary.calls.add(name)
        if any(
            kw.arg in {"side_effect"} and "AssertionError" in names_in(kw.value) for kw in node.keywords
        ) or (name in {"Mock", "MagicMock", "AsyncMock"} and any("AssertionError" in names_in(a) for a in node.args)):
            summary.strong += 1
        if any(kw.arg == "check" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in node.keywords):
            summary.strong += 1
        if name in TIMEOUT_WAITS and (len(node.args) >= 2 or any(kw.arg == "timeout" for kw in node.keywords)):
            summary.strong += 1
        if name == "find" and (full == "hypothesis.find" or module.imports.get("find", ("", None))[0] == "hypothesis"):
            summary.strong += 1
        if name in TIMERS or full in {"time.time", "time.time_ns"}:
            summary.timer = True
        if name in RECORDERS:
            summary.records = True
        if name == "xfail" and full.endswith("pytest.xfail"):
            summary.xfail_loose = True
        if name in MOCK_WIRING_CALLS:
            summary.wiring += 1
            summary.spy += 1
            owner = dotted(node.func.value) if isinstance(node.func, ast.Attribute) else ""
            if patched.get(owner.split(".")[0], False):
                summary.internal_wiring += 1
            if name in NOT_CALLED:
                summary.negative = True
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Attribute):
                    summary.not_called.append((node.func.value.attr, node.lineno))
            return
        if self._is_raises(node):
            summary.raises += 1
            summary.negative = True
            for arg in node.args[1:2]:
                summary.raise_targets |= names_in(arg)
            return
        if full.endswith("pytest.fail") or (name == "fail" and full.startswith("self.")):
            summary.strong += 1
            return
        if full.startswith("self.") and name.startswith("assert"):
            judged = name == "assertTrue" and bool(node.args)
            if is_weak_test(node.args[0]) if judged else name in UNITTEST_WEAK:
                summary.weak += 1
            else:
                summary.strong += 1
            if is_negative_expr(node) or name in {"assertFalse", "assertIsNone", "assertNotEqual", "assertNotIn"}:
                summary.negative = True
            return
        helper = self.lookup_helper(module, node, params) if depth > 0 else None
        if helper is not None:
            helper_module, helper_fn = helper
            if id(helper_fn) not in stack:
                sub = self.summarize(helper_module, helper_fn, depth - 1, stack)
                if sub.asserts:
                    summary.merge_helper(sub)
                    summary.negative |= bool(NEGATIVE_WORDS.search(helper_fn.name))
                    if sub.raises:
                        for arg in list(node.args) + [kw.value for kw in node.keywords]:
                            summary.raise_targets |= names_in(arg)
                    return
        bare = name.lstrip("_")
        if RAISING_CALL.match(bare) or name in {"verify", "check"}:
            if helper is None or RAISING_CALL.match(bare):
                summary.strong += 1
                if is_negative_expr(node) or "not" in name or "raise" in name or "error" in name or "fail" in name:
                    summary.negative = True

    def is_repo_import(self, module: PythonModule, name: str) -> bool:
        target, member = module.imports[name]
        if target.startswith("."):
            return True
        if self.resolve_module(module.path, target) or (member and self.resolve_module(module.path, f"{target}.{member}")):
            return True
        return target.split(".")[0] not in EXTERNAL_ROOTS

    def production_reach(
        self, module: PythonModule, owner: ast.ClassDef | None, fn: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> str:
        decorators = list(fn.decorator_list) + (list(owner.decorator_list) if owner else [])
        data = parametrize_names(decorators)
        args = {a.arg for a in fn.args.args + fn.args.kwonlyargs} - {"self", "cls"}
        if args - BUILTIN_FIXTURES - data:
            return "production"
        methods = {
            item.name: item for item in (owner.body if owner else []) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        stack: list[ast.AST] = [fn]
        seen: set[int] = set()
        source = reads = scans = fixture = artifact = False
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            bound = bound_names(node)
            for sub in ast.walk(node):
                parts: list[ast.expr] = []
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
                    parts = [sub.left, sub.right]
                elif isinstance(sub, ast.Call) and call_name(sub) in PATH_CALLS:
                    parts = list(sub.args)
                for part in parts:
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        source |= bool(SOURCE_SUFFIX.search(part.value))
                        fixture |= bool(FIXTURE_WORDS.search(part.value))
                        artifact |= bool(ARTIFACT_WORDS.search(part.value))
                if isinstance(sub, ast.Call):
                    reads |= call_name(sub) in SOURCE_READS
                    scans |= call_name(sub) in TREE_SCANS
                    if isinstance(sub.func, ast.Name) and sub.func.id in DYNAMIC_CALLS:
                        return "production"
                if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id in {"self", "cls"}:
                    if sub.attr not in methods:
                        return "production"
                    stack.append(methods[sub.attr])
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id not in bound:
                    name = sub.id
                    if name in MODULE_DUNDERS or (name in PY_BUILTIN_CALLS and name not in module.top_level):
                        continue
                    if name in module.imports:
                        if self.is_repo_import(module, name) or module.imports[name][0].split(".")[0] in LIVE_BOUNDARIES:
                            return "production"
                    elif name in module.top_level:
                        target = module.top_level[name]
                        if isinstance(target, (ast.FunctionDef, ast.AsyncFunctionDef)) and is_local_code(target):
                            return "production"
                        if isinstance(target, ast.Call) and call_name(target) == "compile":
                            return "production"
                        stack.append(target)
                    else:
                        return "production"
        if artifact or scans:
            return "lint"
        if source and reads:
            return "grep"
        return "data" if reads and not fixture else "none"


    def python_tests(self, module: PythonModule) -> Iterator[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
        for node in module.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                if not is_fixture(node):
                    yield node.name, node
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if (
                        isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and item.name.startswith("test")
                        and not is_fixture(item)
                    ):
                        yield f"{node.name}::{item.name}", item

    def python_findings(self, path: str) -> list[Finding]:
        module = self.module(path)
        if module is None:
            return []
        raw_tests = list(self.python_tests(module))
        self.tests += len(raw_tests)
        test_nodes = [_walk_nodes(fn) for _, fn in raw_tests]
        tests = [
            (name, fn, self.summarize(module, fn, HELPER_DEPTH, fn_nodes=fn_nodes))
            for (name, fn), fn_nodes in zip(raw_tests, test_nodes)
        ]
        raise_targets: set[str] = set()
        for _, _, summary in tests:
            raise_targets |= summary.raise_targets
        found: list[Finding] = []
        for (name, fn, summary), fn_nodes in zip(tests, test_nodes):
            rules: list[tuple[str, int]] = []
            if summary.xfail_loose:
                rules.append(("py-xfail-non-strict", fn.lineno))
            if summary.asserts == 0:
                if not (summary.calls - PY_BUILTIN_CALLS) & raise_targets:
                    rules.append(("py-no-assert", fn.lineno))
            else:
                if summary.weak and not (summary.strong or summary.raises or summary.wiring):
                    rules.append(("py-weak-only", fn.lineno))
                owner = module.top_level.get(name.split("::")[0]) if "::" in name else None
                reach = self.production_reach(module, owner if isinstance(owner, ast.ClassDef) else None, fn)
                greps = [node.test for node in fn_nodes if isinstance(node, ast.Assert)]
                if (reach == "grep" or "getsource" in summary.calls) and greps and all(map(is_grep_assert, greps)):
                    rules.append(("py-source-grep", fn.lineno))
            if (line := cannot_fail_line(fn_nodes)) is not None:
                rules.append(("py-cannot-fail", line))
            for rule, line in rules:
                found.append(Finding(path, name, line, rule, HINTS[rule], category=CATEGORIES[rule]))
        if not path.endswith("/conftest.py") and path != "conftest.py":
            self._modules.pop(path, None)
        # Both caches key on this file's nodes too; keeping them would keep every dropped tree alive.
        self._summaries.clear()
        self._boundary_reach.clear()
        return found


    def scan_file(self, path: str) -> list[Finding]:
        if is_python_test_file(path):
            return self.python_findings(path)
        if is_csharp_test_file(path):
            self.tests += self.csharp_test_count(path)
        return []

    def csharp_test_count(self, path: str) -> int:
        text = blank_csharp((self.root / path).read_text(encoding="utf-8-sig", errors="replace"))
        return sum(1 for _, attrs, _, _ in csharp_methods(text) if CS_TEST_ATTR.search(attrs))

    def scan(self, paths: Iterable[str]) -> list[Finding]:
        found: list[Finding] = []
        for path in paths:
            found += self.scan_file(path)
        return found


def discover(root: Path) -> list[str]:
    if (root / ".git").exists():
        result = subprocess.run(
            ["git", "ls-files", "-z"], cwd=root, capture_output=True, timeout=120, check=False,
            env={k: v for k, v in os.environ.items() if k not in GIT_LOCATION_VARS},
        )
        if result.returncode:
            raise ToolError(f"git ls-files failed: {os.fsdecode(result.stderr).strip()}")
        return sorted(p for p in os.fsdecode(result.stdout).split("\0") if in_scope(p) and (root / p).is_file())
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        for filename in filenames:
            rel = filename if rel_dir == "." else f"{rel_dir}/{filename}"
            if in_scope(rel):
                found.append(rel)
    return sorted(found)


def expand(root: Path, args: list[str]) -> list[str] | None:
    """Explicit paths as root-relative files; a directory stands for the test files under it."""
    if not args:
        return None
    files: list[str] = []
    for arg in args:
        relative = Path(arg).as_posix()
        if (root / arg).is_dir():
            prefix = "" if relative == "." else f"{relative.rstrip('/')}/"
            files += [path for path in discover(root) if path.startswith(prefix)]
        else:
            files.append(relative)
    return list(dict.fromkeys(files))


def tally(found: list[Finding]) -> tuple[dict[str, int], dict[str, Finding]]:
    counts: dict[str, int] = {}
    first: dict[str, Finding] = {}
    for finding in found:
        if finding.rule in REPORT_ONLY:
            continue
        key = f"{finding.path}::{finding.rule}"
        counts[key] = counts.get(key, 0) + 1
        first.setdefault(key, finding)
    return counts, first


def load_baseline(path: Path) -> dict[str, int]:
    if not path.is_file():
        raise ToolError(f"baseline missing: {path.name}; create it with --update-baseline --allow-new")
    return json.loads(path.read_text(encoding="utf-8"))["files"]


def check(root: Path, paths: list[str] | None, baseline_path: Path) -> tuple[int, int, list[Failure]]:
    scoped = paths is not None
    candidates = [p for p in (paths if scoped else discover(root)) if in_scope(p) and (root / p).is_file()]
    scanner = Scanner(root)
    counts, first = tally(scanner.scan(candidates))
    baseline = load_baseline(baseline_path)
    failures: list[Failure] = []
    for key in sorted(counts):
        allowed = baseline.get(key, 0)
        if counts[key] > allowed:
            finding = first[key]
            failures.append(
                Failure(
                    finding.path,
                    f"{finding.rule}: {counts[key]} test(s), baseline allows {allowed}; first: {finding.test}",
                    HINTS[finding.rule],
                    line=finding.line,
                )
            )
    if not scoped:
        for key, allowed in sorted(baseline.items()):
            actual = counts.get(key, 0)
            if actual < allowed:
                path, rule = key.rsplit("::", 1)
                failures.append(
                    Failure(
                        path,
                        f"{rule}: findings fell from {allowed} to {actual}",
                        "lock the gain in: rerun with --update-baseline",
                    )
                )
    return len(candidates), scanner.tests, failures


def update_baseline(root: Path, allow_new: bool, baseline_path: Path) -> int:
    scanner = Scanner(root)
    counts, _ = tally(scanner.scan(discover(root)))
    if not scanner.tests:
        raise ToolError("no test functions were found; refusing to write the baseline")
    current = load_baseline(baseline_path) if baseline_path.is_file() else {}
    raised = sorted(key for key, n in counts.items() if n > current.get(key, 0))
    if raised and not allow_new:
        print(
            f"ERROR refusing to raise or add baseline entries for: {', '.join(raised[:10])}; "
            "fix the tests, or pass --allow-new to accept them",
            file=sys.stderr,
        )
        return 2
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(
        json.dumps({"version": 1, "files": dict(sorted(counts.items()))}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{CHECK}: baseline now {sum(counts.values())} findings in {len(counts)} keys")
    return 0


def report(root: Path, paths: list[str] | None, as_json: bool) -> int:
    candidates = [p for p in (discover(root) if paths is None else paths) if in_scope(p)]
    scanner = Scanner(root)
    found = scanner.scan(candidates)
    if as_json:
        print(json.dumps([_finding_dict(f) for f in found], indent=1))
        return 0
    by_rule: dict[str, int] = {}
    for f in found:
        print(f"{f.path}:{f.line} {f.test} [{f.rule}] {f.hint}")
        by_rule[f.rule] = by_rule.get(f.rule, 0) + 1
    print(f"{CHECK}: scanned {scanner.tests} tests in {len(candidates)} files, {len(found)} findings " + json.dumps(dict(sorted(by_rule.items()))))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="optional file list; empty scans every tracked test file")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="target repository root")
    parser.add_argument("--baseline", type=Path, default=Path(BASELINE), help="baseline path, relative to the root unless absolute")
    parser.add_argument("--check", action="store_true", help="ratchet against the baseline")
    parser.add_argument("--json", action="store_true", help="report findings as JSON")
    parser.add_argument("--update-baseline", action="store_true", help="lower the baseline to the current counts")
    parser.add_argument("--allow-new", action="store_true", help="with --update-baseline, also add or raise entries")
    args = parser.parse_args(argv)
    if args.update_baseline and args.files:
        parser.error("--update-baseline performs a full scan; do not pass file arguments")
    if not args.root.is_dir():
        parser.error("--root must be an existing directory")
    root = args.root.resolve()
    if any(not (root / path).resolve().is_relative_to(root) or Path(path).is_absolute() for path in args.files):
        parser.error("files must be repository-relative paths within --root")
    missing = [path for path in args.files if not (root / path).exists()]
    if missing:
        parser.error(f"no such file or directory: {', '.join(missing)}")
    directories = [path for path in args.files if (root / path).is_dir()]
    files = expand(root, args.files)
    baseline_path = root / args.baseline
    try:
        if args.update_baseline:
            return update_baseline(root, args.allow_new, baseline_path)
        if not args.check:
            return report(root, files, args.json)
        scanned, tests, failures = check(root, files, baseline_path)
    except (ToolError, OSError, subprocess.TimeoutExpired, ValueError, KeyError, SyntaxError, AttributeError, TypeError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    if tests == 0 and (not args.files or directories):
        failures = [Failure(".", "scanned zero items; the check cannot prove anything", "check the scan root")]
    for failure in failures:
        location = f"{failure.path}:{failure.line}" if failure.line is not None else failure.path
        print(f"FAIL {CHECK} - {location} {failure.message}\nRemedy: {failure.remedy}")
    print(f"{CHECK}: scanned {tests} tests in {scanned} files, violations {len(failures)}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
