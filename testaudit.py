#!/usr/bin/env python3
"""Audit Python and C# tests for weak checks and mock-only assertions.

Python tests (AST) and C# test projects (lexer plus brace matching) are read one test at a time. An
assertion is anything that can fail the test: ``assert``, ``pytest.raises``/``pytest.fail``, unittest
``self.assert*``, ``raise AssertionError``, ``side_effect=AssertionError``, xUnit ``Assert.*``, Moq
``Verify``, FluentAssertions ``Should()``, a thrown exception, or a call to a helper (same file,
``conftest.py``, an imported module, a fixture that returns a function, a C# method in the same test
project) that holds one, followed transitively to a fixed depth.

Rules:

* ``py-no-assert`` / ``cs-no-assert``: nothing can fail the test. A test whose called function also
  sits inside a raising assertion in a sibling test, or whose name says accepts/allows next to a raising
  sibling, is a guard accept path; a name that declares no-throw (``does_not_raise``, ``never_blocks``) is
  the spec. Calls to ``validate*``, ``wait_for(..., timeout)`` and ``hypothesis.find`` count as assertions.
* ``py-cannot-fail`` (report only): an assertion no behaviour can break (``len(x) >= 0``, ``x or True``,
  ``a or not a``, ``isinstance(x, type(x))``, a non-empty tuple, a truthy literal outside a reached marker).
* ``py-weak-only`` / ``cs-null-only``: every assertion is a non-null, type or non-empty check.
* ``py-wiring-only``: every assertion is a mock call assertion on a patch of the repository's own code.
* ``py-internal-mocks``: three or more distinct patches of the repository's own functions or classes. A
  patch does not count when it targets a process, network, clock, environment, file system or ``gh``/``git``
  boundary, an upper-case constant, a module-level variable (store or state injection), a function whose
  body reaches such a boundary within two calls, or when its replacement raises (fault injection, guard).
* ``py-spy-only`` (report only, not ratcheted): every assertion reads what a patched fake recorded.
* ``py-injected-fake-calls-only``: every assertion compares the call history of a locally constructed fake
  injected into repository code; no assertion checks an outcome.
* ``py-injected-fake-echo`` (report only): assertions read the injected fake's configured collection
  unchanged, optionally with its call history.
* ``py-unknown-mock-attr``: ``mock.attr.assert_not_called()`` where no imported repository module
  names ``attr``, so the assertion holds whatever the code does.
* ``py-xfail-non-strict``: an xfail that passes whether or not the bug is fixed.
* ``py-perf-unbounded``: a timing test that prints or records a duration and compares nothing.
* ``py-name-claims-failure`` (report only, not ratcheted): the name says rejects/raises/fails, the body has no negative assertion.
* ``cs-read-call-count``: Moq ``Verify`` of a positive call count (excluding ``Times.Never``) on a read
  method (``Get``/``List``/``Load``...).
* ``cs-compute-count-with-outcome`` (report only): an exact Moq count on a build or refresh call
  alongside a stronger outcome assertion; review whether the count is part of the behavior.
* ``py-source-grep``: the test reads a ``.cs``/``.xaml``/``.axaml``/``.py`` file (or ``inspect.getsource``) and
  every assertion is a literal substring, regex, count or existence probe. Tests that scan a directory are lints.
* ``py-no-production-call``: nothing the test reaches (same-file helpers and constants followed) names repository
  code, a non-builtin fixture, a live boundary or a same-file function that takes arguments; it asserts on data
  built in the test or read from a fixture file. Reads of schemas or other repository files are contracts.
* ``py-constant-restated``: an assertion compares a repository module constant with a literal.
* ``py-mock-echo``: every assertion compares a literal that a mock was told to return (2xx status aside).
* ``py-mock-payload-echo`` (report only): assertions check fields from a mock's configured collection,
  with optional type, length, or success-status checks.
* ``py-duplicate-body`` / ``cs-duplicate-body`` (report only, not ratcheted): the same body (and decorators or
  attributes) is already a test in the file.
* ``py-getter-tautology`` / ``cs-getter-tautology``: every assertion reads back an attribute/property the
  test set through the constructor or object initializer of the same variable, and nothing else is called.

The baseline maps ``path::rule`` to a count. ``--check`` fails a count
above its baseline and a count below it until ``--update-baseline`` locks the gain in. The update never
raises a count or adds a key unless ``--allow-new`` is passed. Without ``--check`` the tool reports
every finding (``--json`` for machine output).

Exit 0 pass, 1 violation, 2 tool error.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import copy
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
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
    "py-cannot-fail": "this assertion is true whatever the code does; assert the value the test name promises",
    "py-no-assert": "assert the outcome the name promises, or delete the test",
    "py-weak-only": "assert the exact value instead of non-null, type or non-empty, or delete the test",
    "py-wiring-only": "assert the observable result or persisted state instead of mock calls on own code",
    "py-spy-only": "every assertion reads what a fake recorded; assert the returned value or persisted state instead",
    "py-injected-fake-calls-only": "assert the outcome as well as (or instead of) the injected fake's call history",
    "py-injected-fake-echo": "check whether the assertion proves more than the fake's configured return value",
    "py-internal-mocks": "drive real collaborators (tmp store, temp repo) and patch only external boundaries",
    "py-unknown-mock-attr": "the code under test never names this attribute; assert on the method it really calls or use spec=",
    "py-xfail-non-strict": "make the xfail strict=True with a reason naming its issue, or delete it",
    "py-perf-unbounded": "assert a time bound, or move the measurement to a benchmark harness",
    "py-name-claims-failure": "assert the refusal (pytest.raises, error code, status) or rename the test",
    "cs-no-assert": "assert the outcome the name promises, or delete the test",
    "cs-null-only": "assert values or behaviour instead of NotNull/IsType on constructed objects, or delete the test",
    "cs-read-call-count": "drop the call count on the read method and assert the state the reload shows",
    "cs-compute-count-with-outcome": "check whether the exact call count is required beyond the outcome assertion",
    "py-source-grep": "the test greps source text; test the behaviour, or move a real ban into a lint",
    "py-no-production-call": "the test calls no repository code; call the code under test or delete the test",
    "py-constant-restated": "the assertion restates a module constant; assert the behaviour the constant drives",
    "py-duplicate-body": "the same body is already a test in this file; delete it or parametrize the inputs",
    "py-mock-echo": "the assertions read back the canned value a mock returned; drive the real collaborator",
    "py-mock-payload-echo": "check whether the test verifies a transformation or only repeats the mock payload",
    "cs-duplicate-body": "the same body is already a test in this file; delete it or make it a Theory",
    "cs-getter-tautology": "the test reads back the constructor arguments; assert behaviour the type computes",
    "py-getter-tautology": "the test reads back the constructor keyword arguments; assert behaviour the type computes",
    "py-weak-assertion-in-test": "weak assertion alongside stronger assertions; strip it or assert an exact value",
    "py-read-call-count": "drop the read-method call count and assert the observable outcome instead",
    "py-wrapper-spy": "drop the call-history assertion on the wrapper spy; keep the outcome assertions",
    "py-const-pin": "the assertion pins a numeric module constant; assert the behaviour the constant drives",
    "py-internal-patch-ext": "test replaces 3+ internal collaborators; drive real collaborators with a temp store",
    "py-mock-port-args": "test asserts call arguments on an unspec'd internal port mock/fake; drive a real collaborator",
    "py-json-roundtrip-echo": "the assertions only echo a plain dict round-tripped through mock JSON serialization",
    "py-forwarding-spy": "the test only asserts that a patched spy received the forwarded input arguments",
    "py-fixture-content": "the test only asserts on fixture/manifest data without exercising production logic",
    "py-constant-loop": "the test loops over an imported constant and restates it, or only checks imported symbols are truthy",
    "py-argv-echo": "the test only echoes literal CLI arguments back from parse_args without testing behaviour",
    "py-zero-assert-claim": "test name promises a rejection/exclusion/required contract but body has no assertion",
    "py-stdlib-json-roundtrip": "plain stdlib json round-trip or sys.modules branch; test repository logic directly",
    "py-subsumed-test": "test setup, action, and assertions are subsumed by another test in this file",
    "cs-subsumed-test": "test setup, action, and assertions are subsumed by another test in this file",
    "py-property-invariance": "same result for distinct inputs; express as a property `f(x) == f(y)` over equivalent inputs",
    "py-property-reference-oracle": "equals stdlib reference for any valid input; replace example with a property",
    "py-property-scalar-grammar": "canonical input example; a round-trip or grammar property over generated inputs covers it",
    "py-property-backend-toggle": "fallback must equal the primary backend for any valid input; express as a differential property",
    "py-property-fuzz-seeds": "seed examples into a round-trip checker; promote to a property-based test over generated inputs",
    "cs-null-only-advisory": "assert values or behaviour instead of NotNull/IsType on constructed objects, or delete the test",
    "cs-render-frame-only": "render check only asserts non-null/true frame; assert rendered content or behaviour",
    "cs-clear-without-seed": "test asserts collection is empty after clear/reset without populating it first",
    "cs-timing-unbounded": "timing test logs elapsed duration without asserting a time bound",
    "cs-reflection-only": "test inspects types/properties via reflection without exercising behaviour",
    "cs-source-grep": "the test greps a source/XAML file; test the behaviour, or move a real ban into a lint",
    "cs-ui-existence-only": "UI test only checks FindControl existence/nullability without exercising interaction",
}

REPORT_ONLY = frozenset({
    "py-cannot-fail", "py-spy-only", "py-injected-fake-echo", "py-name-claims-failure", "py-duplicate-body", "cs-duplicate-body",
    "py-mock-payload-echo",
    "cs-compute-count-with-outcome",
    "py-weak-assertion-in-test", "py-read-call-count", "py-wrapper-spy", "py-const-pin",
    "py-internal-patch-ext", "py-mock-port-args", "py-json-roundtrip-echo", "py-forwarding-spy",
    "py-fixture-content", "py-constant-loop", "py-argv-echo", "py-zero-assert-claim", "py-stdlib-json-roundtrip",
    "py-subsumed-test", "cs-subsumed-test",
    "py-property-invariance", "py-property-reference-oracle", "py-property-scalar-grammar",
    "py-property-backend-toggle", "py-property-fuzz-seeds",
    "cs-null-only-advisory", "cs-render-frame-only", "cs-clear-without-seed",
    "cs-timing-unbounded", "cs-reflection-only", "cs-source-grep", "cs-ui-existence-only",
    "py-getter-tautology",
})

CATEGORIES = {
    "py-no-assert": "no-outcome", "cs-no-assert": "no-outcome",
    "py-no-production-call": "no-outcome", "py-source-grep": "no-outcome", "cs-source-grep": "no-outcome",
    "py-constant-restated": "no-outcome", "py-mock-echo": "no-outcome", "py-mock-payload-echo": "no-outcome",
    "py-injected-fake-calls-only": "no-outcome", "py-injected-fake-echo": "no-outcome",
    "py-spy-only": "no-outcome", "py-wiring-only": "no-outcome",
    "py-json-roundtrip-echo": "no-outcome", "py-forwarding-spy": "no-outcome",
    "py-fixture-content": "no-outcome", "py-constant-loop": "no-outcome",
    "py-argv-echo": "no-outcome", "py-zero-assert-claim": "no-outcome", "py-stdlib-json-roundtrip": "no-outcome",
    "cs-getter-tautology": "no-outcome", "cs-clear-without-seed": "no-outcome",
    "py-getter-tautology": "no-outcome",
    "cs-render-frame-only": "no-outcome", "cs-reflection-only": "no-outcome", "cs-ui-existence-only": "no-outcome",
    "py-weak-only": "weak-assertion", "cs-null-only": "weak-assertion", "cs-null-only-advisory": "weak-assertion",
    "cs-read-call-count": "weak-assertion", "cs-compute-count-with-outcome": "weak-assertion",
    "py-weak-assertion-in-test": "weak-assertion", "py-read-call-count": "weak-assertion",
    "py-wrapper-spy": "weak-assertion", "py-const-pin": "weak-assertion",
    "py-perf-unbounded": "weak-assertion", "cs-timing-unbounded": "weak-assertion",
    "py-name-claims-failure": "weak-assertion",
    "py-internal-mocks": "over-mocked", "py-internal-patch-ext": "over-mocked", "py-mock-port-args": "over-mocked",
    "py-duplicate-body": "overlap", "cs-duplicate-body": "overlap",
    "py-subsumed-test": "overlap", "cs-subsumed-test": "overlap",
    "py-property-invariance": "property-candidate", "py-property-reference-oracle": "property-candidate",
    "py-property-scalar-grammar": "property-candidate", "py-property-backend-toggle": "property-candidate",
    "py-property-fuzz-seeds": "property-candidate",
    "py-unknown-mock-attr": "hygiene", "py-xfail-non-strict": "hygiene",
    "py-cannot-fail": "no-outcome",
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
PERF_WORDS = re.compile(r"perf|latency|benchmark|throughput|load_cost|scaling|timing")
FAILURE_NAME = re.compile(r"(?:^|_)(?:rejects?|rejected|raises|refuses?|refused|fails|denies|denied|forbids|forbidden)(?:_|$)")
POSITIVE_OUTCOME_NAME = re.compile(
    r"(?:^|_)(?:accepts?|allows?|permits?|succeeds?|keeps?|preserves?|recovers?|tolerates?|survives?)(?:_|$)"
)
CONDITIONAL_FAIL_CLAUSE = re.compile(r"(?:^|_)(?:when|if|after|while|on)_[a-z0-9_]*_fails?(?:_|$)")
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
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
NO_THROW_NAME = re.compile(
    r"(?:does_?not|doesnt|never|no)_(?:raise|throw|escape|crash|block|fail|break|poison)|swallow|survives|tolerat",
    re.IGNORECASE,
)
ACCEPT_NAME = re.compile(r"(?:^|_)(?:accepts?|allows?|permits?)(?:_|$)|(?:Accepts?|Allows?|Permits?)(?=[A-Z_]|$)")
RAISING_CALL = re.compile(r"^(?:assert|expect|validate)")
TIMEOUT_WAITS = frozenset({"wait_for", "wait_until"})
SPY_NAME = re.compile(r"(?:^|_)(?:calls|captured|recorded|received|invocations|spy)$", re.IGNORECASE)
PATCH_CALLS = frozenset({"patch", "object", "setattr", "setenv", "delenv", "setitem", "delitem", "chdir", "syspath_prepend"})
CONSTANT_NAME = re.compile(r"^_*[A-Z][A-Z0-9_]*$")
FAULT_NAME = re.compile(r"(?:Error|Exception|Interrupt|Exit)$|raise|fail|throw", re.IGNORECASE)
BOUNDARY_MODULES = frozenset(
    {
        "subprocess", "socket", "ssl", "requests", "httpx", "urllib", "urllib3", "http", "aiohttp", "websocket",
        "websockets", "shutil", "psutil", "os", "tempfile", "glob", "platform", "getpass", "signal", "sqlite3",
        "psycopg", "psycopg2", "asyncpg", "docker", "boto3", "selenium", "playwright", "smtplib", "keyring",
        "ctypes", "winreg", "fcntl", "msvcrt", "webbrowser",
    }
)
CLOCK_MODULES = frozenset({"time", "datetime"})
CLOCK_CALLS = frozenset({"now", "utcnow", "today", "time", "time_ns", "sleep", "monotonic", "perf_counter"})
PURE_OS_PATH = frozenset({"join", "basename", "dirname", "splitext", "normpath", "relpath", "abspath", "split", "sep"})
IO_METHODS = frozenset(
    {"read_text", "write_text", "read_bytes", "write_bytes", "iterdir", "glob", "rglob", "mkdir", "unlink", "open", "stat"}
)

CS_READ_VERB = re.compile(r"^(?:Get|List|Load|Fetch|Read|Query|Find|Search|Lookup|Resolve|Peek|Try[A-Z]\w*Get)")
CS_COUNT = re.compile(r"Times\.(?:Never|Exactly|Once|AtLeastOnce|AtLeast|AtMost|AtMostOnce|Between)\b")
CS_POSITIVE_COUNT = re.compile(r"\bTimes\.(?:Once\b|AtLeastOnce\b|AtLeast\b|AtMost\b|AtMostOnce\b|Between\b|Exactly\s*\(\s*[1-9]\d*\s*\))")
CS_ASSERT = re.compile(r"\bAssert\.(\w+)")
CS_WEAK = frozenset({"NotNull", "IsType", "IsAssignableFrom", "NotEmpty"})
CS_RAISES = re.compile(
    r"\bAssert\.(?:Throws|ThrowsAsync|ThrowsAny|ThrowsAnyAsync)\b|\.Should\(\)\.Throw|\bRecord\.Exception(?:Async)?\b|"
    r"\.ThrowAsync\b|\.Throw<"
)
CS_SHOULD = re.compile(r"\.Should\(\)\s*\.\s*(\w+)")
CS_SHOULD_WEAK = frozenset({"NotBeNull", "BeOfType", "BeAssignableTo", "NotBeEmpty"})
CS_VERIFY = re.compile(r"\.(?:Verify|VerifyAll|VerifyNoOtherCalls|Received|DidNotReceive)\b|MustHaveHappened|MustNotHaveHappened")
CS_THROW = re.compile(r"\bthrow\s+new\b")
CS_TRUE_NULL = re.compile(r"Assert\.(?:True|False)\(\s*[\w.\[\]()]+\s*(?:!=|==|is not|is)\s*null\s*\)")
CS_CALL = re.compile(r"\b([A-Z_]\w*)\s*(?:<[^<>();{}]*(?:<[^<>();{}]*>[^<>();{}]*)*>)?\s*\(")
CS_KEYWORDS = frozenset(
    {"if", "for", "foreach", "while", "switch", "using", "catch", "lock", "nameof", "typeof", "sizeof", "return", "new", "await"}
)
CS_TEST_ATTR = re.compile(r"\[\s*(?:[\w.]*\.)?(?:\w*Fact|\w*Theory|Test|TestMethod|TestCase)\b")
CS_METHOD = re.compile(
    r"^[ \t]*((?:\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]\s*)*)"
    r"((?:(?:public|private|protected|internal|static|async|override|virtual|sealed|unsafe|new|extern|partial)\s+)*)"
    r"(?!(?:return|await|new|throw|else|var|using|yield|case|goto)\b)"
    r"[\w.?\[\],]+(?:<[^;{}()=]*>)?[?\[\]]*\s+"
    r"(\w+)\s*(?:<[^;{}()=]*>)?\s*\(",
    re.MULTILINE,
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
MOCK_FACTORIES = frozenset({"Mock", "MagicMock", "AsyncMock", "NonCallableMock"})
CS_CONSTRUCT = re.compile(r"\b(?:var|[A-Z][\w.<>\[\]?]*)\s+(\w+)\s*=\s*new\s+[A-Z]\w*(?:<[^<>]*>)?\s*")
CS_GETTER_NAMES = frozenset({"Equal", "StrictEqual", "Same", "True", "False"})
CS_GETTER_ASSERT = re.compile(
    r"Assert\.(?:Equal|StrictEqual|Same)\(\s*(?P<expected>[^,()]+?)\s*,\s*(?P<var>\w+)\.(?P<prop>\w+)\s*\)|"
    r"Assert\.(?P<flag>True|False)\(\s*(?P<fvar>\w+)\.(?P<fprop>\w+)\s*\)"
)
TEST_SUPPORT = re.compile(r"(?:^|/)[^/]*(?:test|helper|fixture|support|assert|conftest)[^/]*(?:/|$)", re.IGNORECASE)
CS_LEXEME = re.compile(
    r'//[^\n]*|/\*.*?\*/|[$@]*("{3,}).*?\1|\$?@\$?"(?:[^"]|"")*"|\$?"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.){1,6}\'',
    re.DOTALL,
)

PY_TYPE_CONTRACT_NAME = re.compile(
    r"(?:^|_)(?:type|types|schema|schemas|contract|signature|interface|protocol|"
    r"isinstance|hasattr|callable|shape|fields|annotation|annotations)(?:_|$)",
    re.IGNORECASE,
)
PY_READ_MOCK_VERB = re.compile(
    r"(?:^|_)(?:get|list|load|fetch|read|find|query|lookup|resolve|check|probe|open|batch_get|peek|search)(?:_|$)",
    re.IGNORECASE,
)
PY_NEG_WRAPPER_NAME = re.compile(r"(?:^|_)(?:no|never|rejects?|reuses?|denied|denies)(?:_|$)")
PY_WRAPPER_PROC_VAR = re.compile(r"proc|sock|thread|child", re.IGNORECASE)
PY_CONST_PIN_WORDS = re.compile(r"timeout|interval|deadline|ttl|limit|budget|retries|window", re.IGNORECASE)
PY_PORT_NAME = re.compile(r"store|repositor|repo\b|service|manager|ledger|outbox|registry", re.IGNORECASE)
PY_NOT_PORT_NAME = re.compile(
    r"client|session|http|request|process|socket|driver|clock|sleep|popen|response|ws\b|websocket|logger",
    re.IGNORECASE,
)
PY_ZERO_CLAIM_NAME = re.compile(
    r"(?:^|_)(?:is_required|required_on|must_be_required|without_(?:exposing|leaking|revealing)|"
    r"not_exposed|redact|hides?|masks?)(?:_|$)"
)
PY_PROP_UTILITY_CALLS = frozenset({
    "len", "float", "int", "str", "list", "dict", "set", "tuple", "sorted", "isinstance", "repr", "round",
    "abs", "sum", "min", "max", "bool", "bytes", "any", "all", "frozenset", "enumerate", "zip", "range",
    "getattr", "hasattr", "dedent", "textwrap.dedent", "json.dumps", "json.loads", "math.isnan", "math.isinf",
    "approx", "pytest.approx",
})
PY_PROP_REF_ORACLE = re.compile(r"^(json|pickle|copy|base64|urllib\.parse|html|zlib)\.\w+$")
PY_CANON_NUM = re.compile(r"^\s*[-+]?\d+([.,]\d+)?\s*$")
PY_CANON_CLK = re.compile(r"^\s*\d{1,2}(:\d{2}){1,2}([.,]\d+)?\s*$")
PY_CANON_WORDS = re.compile(r"^[ \t\n]*[A-Za-z]+([ \t\n]+[A-Za-z]+)*[ \t\n]*$")
PY_FUZZ_SEED_CALL = re.compile(r"^\w+\.check_\w*round_?trip\w*$")

CS_ASSERTS_CALL = re.compile(r"\bAssert\.(\w+)\s*\(")
CS_COMPUTE_METHOD = re.compile(
    r"^(?:Build|Refresh|Compute|Calculate|Evaluate|Recompute|Rebuild|Project|Optimi[sz]e|Simulate|Search)[A-Z]\w*"
)
CS_COMPUTE_EXCLUDE = re.compile(r"Burst|Locally|Coalesc|Throttl|Idempot", re.IGNORECASE)
CS_RENDER_RE = re.compile(r"CaptureRenderedFrame|RenderTargetBitmap|CaptureFrame|TakeScreenshot|RenderToBitmap")
CS_RENDER_STRONG = re.compile(r"Assert\.(?:Equal|InRange|Contains|NotEqual|Same)\b")
CS_CLEAR_NAME = re.compile(r"Clear|Reset|Remov|Discard", re.IGNORECASE)
CS_CLEAR_ACT = re.compile(r"\bawait\b|\.Execute|\.Invoke|\.Load|\.Refresh|\.Apply")
CS_TIMING_SIG = re.compile(r"Measure\w*Async|\bStopwatch\b|\bElapsed|Timing")
CS_TIMING_OUT = re.compile(r"WriteLine|Console\.|ITestOutputHelper|_output")
CS_TIMING_BOUND = re.compile(
    r"Assert\.(?:InRange|True|False)\([^;]*(?:<|<=|>|>=|Budget|Within|InRange|Passed)"
    r"|Assert\.(?:InRange|True)\([^;]*Ms|PassedBudget|BeLessThan|BeInRange|BeLessOrEqualTo|\bAssert\.All\("
)
CS_TIMING_ALLOWED = frozenset({"NotEmpty", "NotNull", "True", "Equal", "Contains", "All", "Single"})
CS_REFL_REFINED = re.compile(
    r"\.GetProperty\(|\.GetProperties\(|\.GetMethod\(|\.GetMethods\(|\.GetField\(|\.IsAssignableFrom\(|\.BaseType\b"
)
CS_REFL_EXCL = re.compile(r"JsonSerializer|Serialize|Enum\.GetValues")
CS_REFL_BEHAVIOR = re.compile(
    r"\bawait\b|\.Execute|\.Invoke\(|\.Add\(|\.Load\w*\(|Render|Show\(|FindControl|Settle\(|\.Run\("
)
CS_REFL_SUT_NEW = re.compile(
    r"\bnew\s+(?!List|Dictionary|HashSet|\w*Attribute|string|object|\[\])[A-Z]\w*(?:ViewModel|Service|Model|Window|View|Dialog)\b"
)
CS_FILE_READ = re.compile(
    r"\bFile\.(?:ReadAllText|ReadAllLines|ReadLines|ReadAllBytes|ReadAllTextAsync|ReadAllLinesAsync)\b"
    r"|\bReadRepoFile\b|\bReadSource\w*\(|\bReadText\w*\("
)
CS_DIR_SCAN = re.compile(r"Directory\.(?:Enumerate|Get)\w*|EnumerateFiles|\.GetFiles\(|SearchOption\.AllDirectories")
CS_GREP_ALLOWED = frozenset({
    "Contains", "DoesNotContain", "Matches", "DoesNotMatch", "StartsWith", "EndsWith",
    "NotEmpty", "True", "False", "NotNull", "NotEqual",
})
CS_GREP_PROBE = re.compile(r"Regex\.IsMatch|\.Contains\(|\.StartsWith\(|\.EndsWith\(|IndexOf\(")
CS_GREP_NEW = frozenset({
    "Regex", "List", "Dictionary", "HashSet", "StringBuilder", "Exception", "string",
    "InvalidOperationException", "FileInfo", "DirectoryInfo", "Uri",
})
CS_UI_FIND_CONTROL = re.compile(r"\bFindControl\b")
CS_UI_INTERACT = re.compile(
    r"\b(?:Click|RaiseEvent|IsExpanded\s*=|Execute\w*|SelectedItem\s*=|SelectedIndex\s*="
    r"|Text\s*=|\.Focus\(|Invoke\(|Press\w*|KeyPress|Tap\(|Expand\w*|Select\w*\(|SendKeys|Raise\w*)"
)
CS_UI_ALLOWED = frozenset({"NotNull", "Null", "True", "False", "IsType", "NotEmpty", "DoesNotContain", "Contains"})
CS_UI_BOOL_PROBE = re.compile(r"!=\s*null|==\s*null|\bis\s+(?:not\s+)?null|Visible|\bIsVisible\b")
CS_SETUP_HELPER = re.compile(
    r"^(?:Open|Create|Build|Settle|Show|Run|Arrange|Setup|SetUp|Start|Launch|Make|Capture|Measure|Host|Pump|Wait|Layout|Realize)\w*$"
)
CS_FIND_PROBE = re.compile(r"\bFind(?:Descendant|Control)\w*\b")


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
    if finding.related_test is not None:
        out["related_test"] = finding.related_test
    if finding.evidence is not None:
        out["evidence"] = finding.evidence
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


def is_python_test_file(path: str) -> bool:
    if not path.endswith(".py") or path.startswith(EXCLUDED_PREFIXES):
        return False
    parts = path.split("/")
    name = parts[-1]
    if name == "conftest.py":
        return False
    return name.startswith("test_") or name.endswith("_test.py")


def is_csharp_test_file(path: str) -> bool:
    if not path.endswith(".cs") or path.startswith(EXCLUDED_PREFIXES):
        return False
    parts = path.split("/")[:-1]
    if any(part in {"bin", "obj"} for part in parts):
        return False
    return any(part in {"tests", "Tests"} or part.endswith("Tests") for part in parts)


def in_scope(path: str) -> bool:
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
        return test.func.id in {"isinstance", "callable", "hasattr", "issubclass"}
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


def raises_inside(fn: ast.AST) -> bool:
    return any(
        isinstance(sub, ast.Raise) or (isinstance(sub, ast.Call) and FAULT_NAME.search(call_name(sub)))
        for sub in ast.walk(fn)
    )


def is_fault_value(value: ast.expr | None, local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]) -> bool:
    if value is None:
        return False
    if isinstance(value, ast.Lambda):
        return raises_inside(value.body)
    if isinstance(value, ast.Name) and value.id in local_defs:
        return raises_inside(local_defs[value.id])
    if isinstance(value, ast.Call):
        if any(kw.arg == "side_effect" and is_fault_effect(kw.value, local_defs) for kw in value.keywords):
            return True
        return bool(FAULT_NAME.search(call_name(value))) and call_name(value) not in {"Mock", "MagicMock", "AsyncMock"}
    return False


def is_fault_effect(value: ast.expr, local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]) -> bool:
    text = dotted(value.func if isinstance(value, ast.Call) else value)
    return bool(text and re.search(r"(?:Error|Exception|Interrupt|Exit)$", text)) or is_fault_value(value, local_defs)


def is_fault(
    call: ast.Call, replacement: ast.expr | None, local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
) -> bool:
    if any(kw.arg == "side_effect" and is_fault_effect(kw.value, local_defs) for kw in call.keywords):
        return True
    return is_fault_value(replacement, local_defs)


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


def literal_value(node: ast.expr) -> tuple[bool, object]:
    try:
        return True, ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False, None


def body_key(fn: ast.FunctionDef | ast.AsyncFunctionDef, owner: str) -> str:
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    dumped = "".join(ast.dump(stmt) for stmt in body) + "".join(ast.dump(d) for d in fn.decorator_list)
    uses_self = any(isinstance(sub, ast.Name) and sub.id in {"self", "cls"} for stmt in body for sub in ast.walk(stmt))
    return (owner if uses_self else "") + "|" + dumped


def csharp_args(span: str) -> list[str]:
    inner = span[1:-1]
    parts, depth, current = [], 0, []
    for ch in inner:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def csharp_constructed(raw: str) -> dict[str, set[tuple[str | None, str]]]:
    found: dict[str, set[tuple[str | None, str]]] = {}
    for match in CS_CONSTRUCT.finditer(raw):
        pairs: set[tuple[str | None, str]] = set()
        cursor = match.end()
        if raw.startswith("(", cursor):
            span = call_span(raw, cursor)
            for arg in csharp_args(span):
                named = re.match(r"^(\w+)\s*:\s*(.+)$", arg, re.DOTALL)
                pairs.add((named.group(1).lower(), named.group(2).strip()) if named else (None, arg))
            cursor += len(span)
        rest = raw[cursor:].lstrip()
        if rest.startswith("{"):
            body = rest[1 : rest.find("}")] if "}" in rest else ""
            for name, value in re.findall(r"(\w+)\s*=\s*([^,\n]+)", body):
                pairs.add((name.lower(), value.strip().rstrip(",").strip()))
        found[match.group(1)] = pairs
    return found


def csharp_getter_tautology(raw: str, blanked: str) -> bool:
    asserts = CS_ASSERT.findall(blanked)
    if not asserts or any(name not in CS_GETTER_NAMES for name in asserts):
        return False
    if CS_SHOULD.search(blanked) or CS_VERIFY.search(blanked) or CS_RAISES.search(blanked):
        return False
    constructed = csharp_constructed(raw)
    if not constructed or re.search(r"\b(?:" + "|".join(constructed) + r")\.\w+\s*[-+*/]?=[^=]", blanked):
        return False
    types = set(re.findall(r"\bnew\s+([A-Z]\w*)", blanked))
    if set(CS_CALL.findall(blanked)) - CS_KEYWORDS - types - CS_GETTER_NAMES:
        return False
    matches = list(CS_GETTER_ASSERT.finditer(raw))
    if len(matches) != len(asserts):
        return False
    for match in matches:
        variable = match.group("var") or match.group("fvar")
        prop = (match.group("prop") or match.group("fprop")).lower()
        expected = match.group("expected") or match.group("flag").lower()
        pairs = constructed.get(variable)
        if pairs is None or ((prop, expected.strip()) not in pairs and (None, expected.strip()) not in pairs):
            return False
    return True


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

    def repo_module_paths(self) -> list[str]:
        found = []
        for module, name in self.imports.values():
            for candidate in ([f"{module}.{name}"] if name else []) + [module]:
                resolved = self.scanner.resolve_module(self.path, candidate)
                if resolved:
                    found.append(resolved)
                    break
        return found


class Scanner:
    def __init__(self, root: Path) -> None:
        self.root = root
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

    def tokens(self, path: str) -> frozenset[str]:
        if path not in self._tokens:
            text = (self.root / path).read_text(encoding="utf-8-sig", errors="replace")
            self._tokens[path] = frozenset(re.findall(r"\w+", text))
        return self._tokens[path]

    def directory_tokens(self, directory: str) -> frozenset[str]:
        key = directory + "/"
        if key not in self._tokens:
            found: set[str] = set()
            base = self.root / directory
            if base.is_dir():
                for child in base.iterdir():
                    if child.suffix == ".py" and child.is_file():
                        found |= self.tokens(f"{directory}/{child.name}" if directory else child.name)
            self._tokens[key] = frozenset(found)
        return self._tokens[key]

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
        local_defs = {
            node.name: node for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fn
        }
        for decorator in fn.decorator_list:
            self._decorator(decorator, summary)
        for node in list(fn.decorator_list) + nodes:
            if isinstance(node, ast.Call) and call_name(node) in PATCH_CALLS:
                target = self._patch_target(module, node)
                if target is not None and target.startswith("repo:") and not is_boundary_target(target):
                    summary.patches += 1
                key = self._internal_patch(module, node, local_defs)
                if key is not None:
                    summary.internal_targets.append(key)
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

    def _internal_patch(
        self, module: PythonModule, call: ast.Call, local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    ) -> str | None:
        site = self._patch_site(module, call)
        if site is None:
            return None
        path, attrs, replacement = site
        if not attrs or is_boundary_target(".".join(attrs)) or CONSTANT_NAME.match(attrs[-1]):
            return None
        if is_fault(call, replacement, local_defs):
            return None
        kind, home, definition = self._member(path, attrs, 3)
        if kind in {"variable", "external"}:
            return None
        if definition is not None and self._reaches_boundary(home, definition, 2):
            return None
        return f"{home}:{'.'.join(attrs)}"

    def _patch_site(self, module: PythonModule, call: ast.Call) -> tuple[str, list[str], ast.expr | None] | None:
        name = dotted(call.func)
        last = name.split(".")[-1]
        args = call.args
        new = next((kw.value for kw in call.keywords if kw.arg in {"new", "value"}), None)
        if last == "object" and name.endswith("patch.object") and len(args) >= 2:
            owner, attr, replacement = args[0], args[1], args[2] if len(args) > 2 else new
        elif last == "setattr" and name.startswith("monkeypatch") and len(args) >= 3:
            owner, attr, replacement = args[0], args[1], args[2]
        elif last in {"patch", "setattr"} and (last == "patch" or name.startswith("monkeypatch")) and args:
            if not (isinstance(args[0], ast.Constant) and isinstance(args[0].value, str)):
                return None
            replacement = args[1] if len(args) > 1 else new
            return self._split_target(module, args[0].value, replacement)
        else:
            return None
        if not (isinstance(attr, ast.Constant) and isinstance(attr.value, str)):
            return None
        text = dotted(owner)
        head, _, rest = text.partition(".")
        if not text or head not in module.imports:
            return None
        target, member = module.imports[head]
        full = ".".join(filter(None, [target, member, rest, attr.value]))
        return self._split_target(module, full, replacement)

    def _split_target(
        self, module: PythonModule, target: str, replacement: ast.expr | None
    ) -> tuple[str, list[str], ast.expr | None] | None:
        parts = target.split(".")
        for i in range(len(parts) - 1, 0, -1):
            resolved = self.resolve_module(module.path, ".".join(parts[:i]))
            if resolved:
                return resolved, [p for p in parts[i:] if p], replacement
        return None

    def _member(
        self, path: str, attrs: list[str], depth: int
    ) -> tuple[str, str, ast.FunctionDef | ast.AsyncFunctionDef | None]:
        owner = self.module(path)
        if owner is None:
            return "unknown", path, None
        first = attrs[0]
        for node in owner.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == first:
                return ("function", path, node) if len(attrs) == 1 else ("method", path, None)
            if isinstance(node, ast.ClassDef) and node.name == first:
                if len(attrs) == 1:
                    return "class", path, None
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == attrs[1]:
                        return "function", path, item
                return "method", path, None
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and first in names_assigned(node):
                return ("variable", path, None) if len(attrs) == 1 else ("method", path, None)
        if first in owner.imports:
            target, member = owner.imports[first]
            full = ".".join(filter(None, [target, member]))
            resolved = self.resolve_module(path, full)
            if resolved:
                return self._member(resolved, attrs[1:], depth - 1) if len(attrs) > 1 and depth else ("module", path, None)
            resolved = self.resolve_module(path, target) if member else None
            if resolved is None:
                return "external", path, None
            if depth:
                return self._member(resolved, [member] + attrs[1:], depth - 1)
        return "unknown", path, None

    def _reaches_boundary(self, path: str, fn: ast.AST, depth: int) -> bool:
        cached = self._boundary_reach.get(fn)
        if cached is not None:
            return cached
        self._boundary_reach[fn] = False
        owner = self.module(path)
        found = False
        if owner is not None:
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call):
                    continue
                if self._is_boundary_call(owner, node):
                    found = True
                    break
                if depth and isinstance(node.func, ast.Name) and node.func.id in owner.functions:
                    if self._reaches_boundary(path, owner.functions[node.func.id], depth - 1):
                        found = True
                        break
        self._boundary_reach[fn] = found
        return found

    def _is_boundary_call(self, owner: PythonModule, call: ast.Call) -> bool:
        name = call_name(call)
        if isinstance(call.func, ast.Name) and name in {"open", "urlopen"}:
            return True
        if isinstance(call.func, ast.Attribute) and name in IO_METHODS:
            return True
        parts = dotted(call.func).split(".")
        if parts[0] not in owner.imports:
            return False
        target, member = owner.imports[parts[0]]
        root = target.lstrip(".").split(".")[0]
        if root in CLOCK_MODULES:
            return name in CLOCK_CALLS
        if root == "os" and "path" in parts[:-1] + [member or ""] and name in PURE_OS_PATH:
            return False
        return root in BOUNDARY_MODULES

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
            if name in UNITTEST_WEAK:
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

    def _module_mutable_globals(self, path: str) -> frozenset[str]:
        cached = self._mutable_globals.get(path)
        if cached is not None:
            return cached
        mod = self.module(path)
        if mod is None:
            self._mutable_globals[path] = frozenset()
            return frozenset()
        mutable: set[str] = set()
        mutating_methods = {"clear", "pop", "popitem", "update", "setdefault", "append", "extend", "insert", "remove", "add", "discard"}
        for stmt in mod.tree.body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                is_mut_container = isinstance(stmt.value, (ast.Dict, ast.List, ast.Set)) or (
                    isinstance(stmt.value, ast.Call) and call_name(stmt.value) in {"dict", "list", "set", "defaultdict", "deque"}
                )
                if is_mut_container:
                    mutable |= names_assigned(stmt)
        for node in ast.walk(mod.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Global):
                        mutable.update(sub.names)
                    elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in mutating_methods:
                        if isinstance(sub.func.value, ast.Name):
                            mutable.add(sub.func.value.id)
                    elif isinstance(sub, (ast.Assign, ast.AugAssign)):
                        targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                        for t in targets:
                            if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                                mutable.add(t.value.id)
                    elif isinstance(sub, ast.Delete):
                        for t in sub.targets:
                            if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                                mutable.add(t.value.id)
        result = frozenset(mutable)
        self._mutable_globals[path] = result
        return result

    def _is_mutable_repo_attr(self, module: PythonModule, ref: ast.expr, aliases: dict[str, str]) -> bool:
        target_mod_name: str | None = None
        attr_name: str | None = None
        if isinstance(ref, ast.Name) and ref.id in module.imports:
            target_mod_name, attr_name = module.imports[ref.id]
        elif isinstance(ref, ast.Attribute):
            head = dotted(ref).split(".")[0]
            head = aliases.get(head, head)
            if head in module.imports:
                mod_name, member = module.imports[head]
                target_mod_name = f"{mod_name}.{member}" if member else mod_name
                attr_name = ref.attr
        if not target_mod_name or not attr_name:
            return False
        resolved = self.resolve_module(module.path, target_mod_name)
        if not resolved:
            return False
        return attr_name in self._module_mutable_globals(resolved)

    def constant_restated(self, module: PythonModule, fn: ast.AST, fn_nodes: list[ast.AST] | None = None) -> bool:
        nodes = fn_nodes if fn_nodes is not None else _walk_nodes(fn)
        has_eq = any(
            (isinstance(sub, ast.Assert) and isinstance(sub.test, ast.Compare) and len(sub.test.ops) == 1 and isinstance(sub.test.ops[0], ast.Eq))
            or (isinstance(sub, ast.Call) and call_name(sub) == "assertEqual" and len(sub.args) >= 2)
            for sub in nodes
        )
        if not has_eq:
            return False
        has_sha256_pin = any(
            isinstance(sub, ast.Constant) and isinstance(sub.value, str) and (
                bool(SHA256_HEX.match(sub.value)) or "[0-9a-f]{64}" in sub.value
            )
            for sub in nodes
        )
        if has_sha256_pin:
            return False
        aliases = {
            target.id: sub.value.id
            for sub in nodes
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Name) and sub.value.id in module.imports
            for target in sub.targets
            if isinstance(target, ast.Name)
        }

        def constant_ref(node: ast.expr) -> bool:
            if isinstance(node, ast.Name) and node.id in module.imports:
                member = module.imports[node.id][1]
                return bool(member and CONSTANT_NAME.match(member)) and self.is_repo_import(module, node.id)
            if isinstance(node, ast.Attribute) and CONSTANT_NAME.match(node.attr):
                head = dotted(node).split(".")[0]
                head = aliases.get(head, head)
                return head in module.imports and self.is_repo_import(module, head)
            return False

        for sub in nodes:
            pair: tuple[ast.expr, ast.expr] | None = None
            if isinstance(sub, ast.Assert) and isinstance(sub.test, ast.Compare) and len(sub.test.ops) == 1:
                if isinstance(sub.test.ops[0], ast.Eq):
                    pair = (sub.test.left, sub.test.comparators[0])
            elif isinstance(sub, ast.Call) and call_name(sub) == "assertEqual" and len(sub.args) >= 2:
                pair = (sub.args[0], sub.args[1])
            if pair is None:
                continue
            for ref, other in (pair, pair[::-1]):
                if constant_ref(ref) and literal_value(other)[0] and not self._is_mutable_repo_attr(module, ref, aliases):
                    return True
        return False

    def python_getter_tautology(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, method: str, raise_targets: set[str]) -> bool:
        if ACCEPT_NAME.search(method):
            return False
        stmts = list(fn.body)
        if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant) and isinstance(stmts[0].value.value, str):
            stmts = stmts[1:]
        if not stmts:
            return False
        constructed: dict[str, dict[str, str]] = {}
        assert_count = 0
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                var = stmt.targets[0].id
                val = stmt.value
                if isinstance(val, ast.Call) and val.keywords and not val.args:
                    ctor = call_name(val)
                    if ctor and ctor[0].isupper() and ctor not in raise_targets and all(kw.arg is not None for kw in val.keywords):
                        constructed[var] = {kw.arg: ast.dump(kw.value) for kw in val.keywords if kw.arg is not None}
                        continue
                return False
            if isinstance(stmt, ast.Assert) and isinstance(stmt.test, ast.Compare) and len(stmt.test.ops) == 1 and isinstance(stmt.test.ops[0], (ast.Eq, ast.Is)):
                left, right = stmt.test.left, stmt.test.comparators[0]
                matched = False
                for attr_side, val_side in ((left, right), (right, left)):
                    if isinstance(attr_side, ast.Attribute) and isinstance(attr_side.value, ast.Name):
                        kwargs = constructed.get(attr_side.value.id)
                        if kwargs is not None and kwargs.get(attr_side.attr) == ast.dump(val_side):
                            matched = True
                            break
                if not matched:
                    return False
                assert_count += 1
                continue
            return False
        return bool(constructed) and assert_count > 0

    def mock_returns(self, fn: ast.AST, fn_nodes: list[ast.AST] | None = None) -> list[ast.expr]:
        nodes = fn_nodes if fn_nodes is not None else _walk_nodes(fn)
        locals_: dict[str, ast.expr] = {}
        canned: list[ast.expr] = []
        for sub in nodes:
            if isinstance(sub, ast.Assign):
                for target in sub.targets:
                    if isinstance(target, ast.Name):
                        locals_[target.id] = sub.value
                    elif isinstance(target, ast.Attribute) and target.attr == "return_value":
                        canned.append(sub.value)
            elif isinstance(sub, ast.Call) and (call_name(sub) in MOCK_FACTORIES or call_name(sub) in PATCH_CALLS):
                canned += [kw.value for kw in sub.keywords if kw.arg == "return_value"]
        return [locals_.get(expr.id, expr) if isinstance(expr, ast.Name) else expr for expr in canned]

    def mock_echo(self, fn: ast.AST, canned: list[ast.expr], fn_nodes: list[ast.AST] | None = None) -> bool:
        values: set[object] = set()
        for expr in canned:
            for leaf in ast.walk(expr):
                if isinstance(leaf, ast.Constant) and type(leaf.value) in {str, int, float} and leaf.value not in {"", 0, 1}:
                    values.add(leaf.value)
        if not values:
            return False
        nodes = fn_nodes if fn_nodes is not None else _walk_nodes(fn)
        echoes = 0
        for sub in nodes:
            if not isinstance(sub, ast.Assert):
                continue
            test = sub.test
            if any(isinstance(n, ast.Attribute) and n.attr in MOCK_WIRING_READS for n in ast.walk(test)):
                continue
            if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
                sides = [test.left, test.comparators[0]]
                literals = [side.value for side in sides if isinstance(side, ast.Constant)]
                if any(type(v) in {str, int, float} and v in values for v in literals):
                    echoes += 1
                    continue
                if "status_code" in names_in(test) and any(isinstance(v, int) and 200 <= v < 300 for v in literals):
                    continue
            return False
        return echoes > 0

    def mock_payload_echo(
        self,
        fn: ast.AST,
        canned: list[ast.expr],
        summary: Summary,
        fn_nodes: list[ast.AST] | None = None,
    ) -> bool:
        if not any(isinstance(expr, (ast.Dict, ast.List, ast.Tuple)) for expr in canned):
            return False
        nodes = fn_nodes if fn_nodes is not None else _walk_nodes(fn)
        checks = [node.test for node in nodes if isinstance(node, ast.Assert)]
        if len(checks) + summary.wiring != summary.asserts:
            return False

        def projects(expr: ast.expr, data: ast.expr) -> tuple[str, ast.expr] | None:
            if isinstance(expr, ast.Name):
                return expr.id, data
            if not isinstance(expr, ast.Subscript) or not isinstance(expr.slice, ast.Constant):
                return None
            parent = projects(expr.value, data)
            if parent is None:
                return None
            name, value = parent
            key = expr.slice.value
            if isinstance(value, (ast.List, ast.Tuple)) and type(key) is int and 0 <= key < len(value.elts):
                return name, value.elts[key]
            if isinstance(value, ast.Dict):
                for k, v in zip(value.keys, value.values):
                    if isinstance(k, ast.Constant) and k.value == key:
                        return name, v
            return None

        for data in canned:
            roots: set[str] = set()
            fields = 0
            for check in checks:
                if isinstance(check, ast.Call) and call_name(check) == "isinstance" and check.args:
                    if isinstance(check.args[0], ast.Name):
                        roots.add(check.args[0].id)
                        continue
                if not (isinstance(check, ast.Compare) and len(check.ops) == 1 and isinstance(check.ops[0], ast.Eq)):
                    break
                left, right = check.left, check.comparators[0]
                if not isinstance(right, ast.Constant):
                    break
                if isinstance(left, ast.Attribute) and left.attr == "status_code" and type(right.value) is int:
                    if 200 <= right.value < 300:
                        continue
                if isinstance(left, ast.Call) and call_name(left) == "len" and len(left.args) == 1:
                    arg = left.args[0]
                    if isinstance(arg, ast.Name) and isinstance(data, (ast.Dict, ast.List, ast.Tuple)):
                        if right.value == len(data.keys if isinstance(data, ast.Dict) else data.elts):
                            roots.add(arg.id)
                            continue
                match = projects(left, data) if isinstance(left, ast.Subscript) else None
                if match is None or not isinstance(match[1], ast.Constant) or match[1].value != right.value:
                    break
                roots.add(match[0])
                fields += 1
            else:
                if fields and len(roots) == 1:
                    return True
        return False

    def injected_fake_finding(
        self,
        module: PythonModule,
        fn: ast.AST,
        summary: Summary,
        fn_nodes: list[ast.AST] | None = None,
    ) -> str | None:
        nodes = fn_nodes if fn_nodes is not None else _walk_nodes(fn)
        checks = [node.test for node in nodes if isinstance(node, ast.Assert)]
        if not checks or len(checks) != summary.asserts:
            return None
        fakes = {
            target.id: node.value
            for node in nodes
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
            and call_name(node.value).startswith("Fake")
            and isinstance(module.top_level.get(call_name(node.value)), ast.ClassDef)
            for target in node.targets if isinstance(target, ast.Name)
        }
        if not fakes:
            return None
        injected = set()
        for node in nodes:
            if isinstance(node, ast.Call) and call_name(node) in PATCH_CALLS:
                site = self._patch_site(module, node)
                if site and isinstance(site[2], ast.Name) and site[2].id in fakes:
                    if not is_boundary_target(".".join(site[1])):
                        injected.add(site[2].id)
        if not injected:
            return None

        canned = [
            value
            for name in injected
            for kw in fakes[name].keywords
            if kw.arg == "return_value" or (kw.arg and kw.arg.endswith("_result"))
            for ok, value in [literal_value(kw.value)]
            if ok and isinstance(value, (list, tuple, dict)) and value
        ]

        def is_call_history(expr: ast.AST) -> bool:
            while isinstance(expr, ast.Subscript):
                expr = expr.value
            return (
                isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)
                and expr.value.id in injected and bool(SPY_NAME.search(expr.attr))
            )

        echoes = 0
        for test in checks:
            if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
                return None
            sides = (test.left, test.comparators[0])
            if (
                any(map(is_call_history, sides))
                and all(not isinstance(node, ast.Call) for node in ast.walk(test))
                and {node.id for node in ast.walk(test) if isinstance(node, ast.Name)} <= injected
            ):
                continue
            if any(ok and value in canned for ok, value in map(literal_value, sides)):
                echoes += 1
            else:
                return None
        return "py-injected-fake-echo" if echoes else "py-injected-fake-calls-only"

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
        test_nodes = [_walk_nodes(fn) for _, fn in raw_tests]
        tests = [
            (name, fn, self.summarize(module, fn, HELPER_DEPTH, fn_nodes=fn_nodes))
            for (name, fn), fn_nodes in zip(raw_tests, test_nodes)
        ]
        raise_targets: set[str] = set()
        for _, _, summary in tests:
            raise_targets |= summary.raise_targets
        has_raising_sibling = any(summary.raises for _, _, summary in tests)
        sig_counts: dict[tuple[str, int, tuple[str, ...]], int] = {}
        sigs: list[tuple[str, int, tuple[str, ...]]] = []
        for name, fn, _ in tests:
            owner_name = name.split("::")[0] if "::" in name else ""
            b = fn.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant):
                b = b[1:]
            sig = (owner_name, len(b), tuple(type(s).__name__ for s in b))
            sigs.append(sig)
            sig_counts[sig] = sig_counts.get(sig, 0) + 1
        repo_tokens: frozenset[str] | None = None
        found: list[Finding] = []
        bodies: set[str] = set()
        for (name, fn, summary), fn_nodes, sig in zip(tests, test_nodes, sigs):
            rules = []
            method = name.split("::")[-1]
            if summary.xfail_loose:
                rules.append("py-xfail-non-strict")
            if summary.asserts == 0:
                accept = (
                    bool((summary.calls - PY_BUILTIN_CALLS) & raise_targets)
                    or bool(NO_THROW_NAME.search(method))
                    or (has_raising_sibling and bool(ACCEPT_NAME.search(method)))
                )
                if summary.timer and (summary.records or PERF_WORDS.search(method) or PERF_WORDS.search(path)):
                    rules.append("py-perf-unbounded")
                elif not accept:
                    rules.append("py-no-assert")
            else:
                if summary.timer and summary.records and not summary.ordering and summary.strong == 0:
                    rules.append("py-perf-unbounded")
                elif summary.weak and not (summary.strong or summary.raises or summary.wiring or FAILURE_NAME.search(method)):
                    rules.append("py-weak-only")
                if summary.wiring and summary.wiring == summary.asserts and summary.internal_wiring:
                    rules.append("py-wiring-only")
                elif summary.calls & PATCH_CALLS and (
                    fake_finding := self.injected_fake_finding(module, fn, summary, fn_nodes=fn_nodes)
                ):
                    rules.append(fake_finding)
                elif summary.patches and summary.spy >= summary.asserts and not self._is_cli_arg_forwarding_spy(fn, fn_nodes=fn_nodes):
                    rules.append("py-spy-only")
                cleaned_method = CONDITIONAL_FAIL_CLAUSE.sub("_", method)
                if FAILURE_NAME.search(cleaned_method) and not POSITIVE_OUTCOME_NAME.search(method) and not summary.negative and not summary.raises:
                    rules.append("py-name-claims-failure")
            if len(set(summary.internal_targets)) >= 3:
                rules.append("py-internal-mocks")
            owner_name = sig[0]
            owner = module.top_level.get(owner_name)
            if sig_counts[sig] >= 2:
                key = body_key(fn, owner_name)
                if key in bodies:
                    rules.append("py-duplicate-body")
                bodies.add(key)
            if summary.asserts:
                reach = self.production_reach(module, owner if isinstance(owner, ast.ClassDef) else None, fn)
                greps = [node.test for node in fn_nodes if isinstance(node, ast.Assert)]
                if (reach == "grep" or "getsource" in summary.calls) and greps and all(map(is_grep_assert, greps)):
                    rules.append("py-source-grep")
                elif reach == "none":
                    rules.append("py-no-production-call")
                if self.constant_restated(module, fn, fn_nodes=fn_nodes):
                    rules.append("py-constant-restated")
                if self.python_getter_tautology(fn, method, raise_targets):
                    rules.append("py-getter-tautology")
                canned = self.mock_returns(fn, fn_nodes=fn_nodes)
                if self.mock_echo(fn, canned, fn_nodes=fn_nodes):
                    rules.append("py-mock-echo")
                elif self.mock_payload_echo(fn, canned, summary, fn_nodes=fn_nodes):
                    rules.append("py-mock-payload-echo")
            if summary.not_called:
                if repo_tokens is None:
                    repo_tokens = self._code_tokens(module)
                if repo_tokens:
                    other = self._configured_attrs(fn, fn_nodes=fn_nodes)
                    for attr, _ in summary.not_called:
                        if attr not in repo_tokens and attr not in other:
                            rules.append("py-unknown-mock-attr")
                            break
            for rule in dict.fromkeys(rules):
                found.append(Finding(path, name, fn.lineno, rule, HINTS[rule], category=CATEGORIES.get(rule)))
            if (line := cannot_fail_line(fn_nodes)) is not None:
                rule = "py-cannot-fail"
                found.append(Finding(path, name, line, rule, HINTS[rule], category=CATEGORIES.get(rule)))
            found.extend(self._py_advisory_findings(module, name, fn, summary, set(rules), all_nodes=fn_nodes))
            if "py-no-production-call" not in rules and "py-source-grep" not in rules:
                found.extend(self._py_property_findings(module, name, fn, all_nodes=fn_nodes))
        if len(tests) >= 2:
            dup_names = {f.test for f in found if f.rule == "py-duplicate-body"}
            found.extend(f for f in self._py_overlap_findings(module, tests) if f.test not in dup_names)
        if is_python_test_file(path) and not path.endswith("/conftest.py") and path != "conftest.py":
            self._modules.pop(path, None)
        # Both caches key on this file's nodes too; keeping them would keep every dropped tree alive.
        self._summaries.clear()
        self._boundary_reach.clear()
        return found

    def _is_cli_arg_forwarding_spy(self, fn: ast.AST, fn_nodes: list[ast.AST] | None = None) -> bool:
        nodes = fn_nodes if fn_nodes is not None else _walk_nodes(fn)
        has_cli_flags = any(
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("--")
            for node in nodes
        )
        if not has_cli_flags:
            return False
        checks = [node.test for node in nodes if isinstance(node, ast.Assert)]
        if not checks:
            return False
        for test in checks:
            if not any(isinstance(sub, ast.Subscript) for sub in ast.walk(test)):
                return False
        return True

    def _code_tokens(self, module: PythonModule) -> frozenset[str]:
        paths = [p for p in module.repo_module_paths() if not is_python_test_file(p)]
        tokens: set[str] = set()
        for path in paths:
            tokens |= self.directory_tokens(path.rsplit("/", 1)[0] if "/" in path else "")
        return frozenset(tokens)

    def _configured_attrs(self, fn: ast.AST, fn_nodes: list[ast.AST] | None = None) -> set[str]:
        nodes = fn_nodes if fn_nodes is not None else _walk_nodes(fn)
        found = set()
        for node in nodes:
            if isinstance(node, ast.keyword) and node.arg in {"spec", "spec_set", "autospec"}:
                found.add("*")
        return found

    def csharp_findings(self, path: str) -> list[Finding]:
        text = self._cs_text(path)
        methods = list(csharp_methods(text))
        tests = [(name, attrs, start, body) for name, attrs, start, body in methods if CS_TEST_ATTR.search(attrs)]
        summaries = [(name, start, self.cs_summary(path, body, HELPER_DEPTH, (name,))) for name, _, start, body in tests]
        raise_targets: set[str] = set()
        for _, _, summary in summaries:
            raise_targets |= summary.raise_targets
        has_raising_sibling = any(summary.raises for _, _, summary in summaries)
        found: list[Finding] = []
        raw = self._cs_raw(path)
        bodies: set[str] = set()
        same_file_helpers = {mname: mbody for mname, _, _, mbody in methods}
        for (name, start, summary), (_, attrs, _, body) in zip(summaries, tests):
            line = text.count("\n", 0, start) + 1
            rules = []
            offset = text.find(body, start)
            raw_body = raw[offset : offset + len(body)] if offset >= 0 else body
            head = text.find(attrs, start)
            key = re.sub(r"\s+", "", raw[head : head + len(attrs)] + raw_body)
            if key in bodies:
                rules.append("cs-duplicate-body")
            bodies.add(key)
            if csharp_getter_tautology(raw_body, body):
                rules.append("cs-getter-tautology")
            if summary.asserts == 0:
                accept = bool(summary.calls & raise_targets) or (has_raising_sibling and bool(ACCEPT_NAME.search(name)))
                if not accept:
                    rules.append("cs-no-assert")
            elif summary.weak and not (summary.strong or summary.raises or summary.wiring):
                rules.append("cs-null-only")
            if summary.read_counts:
                rules.append("cs-read-call-count")
            elif (
                self._cs_compute_count_expanded(name, body)
                and (CS_ASSERT.search(body) or CS_SHOULD.search(body))
            ) or (
                summary.compute_count
                and any(
                    m.group(1) not in CS_WEAK and not m.group(1).startswith("Throws")
                    for m in CS_ASSERT.finditer(body)
                )
            ):
                rules.append("cs-compute-count-with-outcome")
            rules.extend(self._cs_advisory_rules(path, name, body, summary, same_file_helpers, set(rules)))
            for rule in dict.fromkeys(rules):
                found.append(Finding(path, name, line, rule, HINTS[rule], category=CATEGORIES.get(rule)))
        return found

    def _cs_raw(self, path: str) -> str:
        return (self.root / path).read_text(encoding="utf-8-sig", errors="replace")

    def _cs_text(self, path: str) -> str:
        if path not in self._cs_texts:
            self._cs_texts[path] = blank_csharp((self.root / path).read_text(encoding="utf-8-sig", errors="replace"))
        return self._cs_texts[path]

    def cs_index(self, path: str) -> dict[str, list[tuple[str, str]]]:
        project = csharp_project(path)
        if project not in self._cs_index:
            index: dict[str, list[tuple[str, str]]] = {}
            base = self.root / project if project else self.root
            for file in sorted(base.rglob("*.cs")):
                rel = file.relative_to(self.root).as_posix()
                if not is_csharp_test_file(rel):
                    continue
                for name, _, _, body in csharp_methods(self._cs_text(rel)):
                    index.setdefault(name, []).append((rel, body))
            self._cs_index[project] = index
        return self._cs_index[project]

    def cs_summary(self, path: str, body: str, depth: int, stack: tuple[str, ...]) -> Summary:
        summary = Summary()
        for match in CS_ASSERT.finditer(body):
            member = match.group(1)
            if member.startswith("Throws"):
                continue
            if member in CS_WEAK or (member in {"True", "False"} and CS_TRUE_NULL.match(body, match.start())):
                summary.weak += 1
            else:
                summary.strong += 1
        for match in CS_SHOULD.finditer(body):
            if match.group(1) in CS_SHOULD_WEAK:
                summary.weak += 1
            elif not match.group(1).startswith("Throw"):
                summary.strong += 1
        for match in CS_RAISES.finditer(body):
            summary.raises += 1
            summary.raise_targets |= set(CS_CALL.findall(call_span(body, body.find("(", match.end() - 1))))
        summary.wiring += len(CS_VERIFY.findall(body))
        summary.strong += len(CS_THROW.findall(body))
        for match in re.finditer(r"\.Verify\s*\(", body):
            span = call_span(body, match.end() - 1)
            method = re.search(r"=>\s*\w+\s*\.\s*(\w+)", span)
            if method and CS_READ_VERB.match(method.group(1)) and CS_POSITIVE_COUNT.search(span):
                summary.read_counts.append(match.start())
            elif method and re.match(r"(?:Build|Refresh)[A-Z]", method.group(1)):
                summary.compute_count |= bool(re.search(r"\bTimes\.(?:Once\b|Exactly\s*\(\s*[1-9]\d*\s*\))", span))
        calls = set(CS_CALL.findall(body)) - CS_KEYWORDS
        summary.calls = calls
        if depth > 0:
            index = self.cs_index(path)
            for name in sorted(calls):
                if name in stack or name == "Assert" or name not in index:
                    continue
                candidates = sorted(index[name], key=lambda item: item[0] != path)
                for rel, helper_body in candidates[:3]:
                    key = (rel, name)
                    sub = self._cs_summaries.get(key)
                    if sub is None:
                        sub = self.cs_summary(rel, helper_body, depth - 1, stack + (name,))
                        self._cs_summaries[key] = sub
                    if sub.asserts:
                        summary.merge_helper(sub)
                        break
        return summary

    def _py_advisory_findings(
        self,
        module: PythonModule,
        name: str,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        summary: Summary,
        existing_rules: set[str],
        all_nodes: list[ast.AST] | None = None,
    ) -> list[Finding]:
        out: list[Finding] = []
        method = name.split("::")[-1]
        direct_stmts = _iter_direct_stmts(fn)
        asserts = [s for s in direct_stmts if isinstance(s, ast.Assert)]
        if all_nodes is None:
            all_nodes = _walk_nodes(fn)
        local_defs = {
            n.name: n
            for n in all_nodes
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not fn
        }

        def add(rule: str, line: int = fn.lineno, hint: str | None = None) -> None:
            out.append(Finding(module.path, name, line, rule, hint or HINTS[rule], category=CATEGORIES.get(rule)))

        if (summary.strong or summary.raises) and asserts and not PY_TYPE_CONTRACT_NAME.search(method):
            other_asserts = [
                a
                for a in asserts
                if not is_weak_test(a.test)
                and not any(isinstance(sub, ast.Attribute) and sub.attr in MOCK_WIRING_READS for sub in ast.walk(a.test))
            ]
            if other_asserts:
                strong_dumps = [ast.dump(s.test) for s in other_asserts]
                for a in asserts:
                    operand = _py_weak_pinpoint_operand(a.test)
                    if operand is not None:
                        op_dump = ast.dump(operand)
                        if not any(op_dump in sd for sd in strong_dumps):
                            add("py-weak-assertion-in-test", a.lineno)
                            break

        if asserts and (summary.strong or summary.raises) and "py-mock-payload-echo" not in existing_rules:
            outcome_asserts = [
                a
                for a in asserts
                if not any(isinstance(sub, ast.Attribute) and sub.attr in MOCK_WIRING_READS for sub in ast.walk(a.test))
            ]
            if outcome_asserts:
                noarg_calls = [
                    n
                    for n in all_nodes
                    if isinstance(n, ast.Call)
                    and call_name(n) in {"assert_called_once", "assert_called", "assert_awaited_once"}
                    and not n.args
                    and not n.keywords
                ]
                cnt_attrs = [
                    (a.lineno, sub)
                    for a in asserts
                    for sub in ast.walk(a.test)
                    if isinstance(sub, ast.Attribute) and sub.attr in {"call_count", "called", "await_count"}
                ]
                pool = [(c.lineno, dotted(c.func.value) if isinstance(c.func, ast.Attribute) else "") for c in noarg_calls] + [
                    (ln, dotted(sub.value)) for ln, sub in cnt_attrs
                ]
                if pool and all(PY_READ_MOCK_VERB.search(re.sub(r"[^A-Za-z0-9_]+", "_", p)) for _, p in pool):
                    add("py-read-call-count", pool[0][0])

        wrapper_vars = _py_wrapper_spy_vars(fn, local_defs, all_nodes=all_nodes)
        if wrapper_vars and not PY_WRAPPER_PROC_VAR.search(" ".join(wrapper_vars)):
            rec_asserts = [a for a in asserts if names_in(a.test) & wrapper_vars]
            if rec_asserts:
                suppressed = False
                for a in rec_asserts:
                    txt = ast.unparse(a.test)
                    if re.search(r"\bnot\b", txt):
                        suppressed = True
                        break
                    if re.search(r"==\s*\(?0\b|\(0, 0\)|: 0\}", txt) and PY_NEG_WRAPPER_NAME.search(method):
                        suppressed = True
                        break
                if not suppressed:
                    add("py-wrapper-spy", rec_asserts[0].lineno)

        if asserts:
            if "py-constant-restated" not in existing_rules:
                pin_line = self._py_const_pin_line(module, asserts)
                if pin_line is not None:
                    add("py-const-pin", pin_line)

        if len(set(summary.internal_targets)) < 3:
            extra_patches = self._py_internal_patch_ext(module, fn, local_defs, all_nodes=all_nodes)
            if len(set(summary.internal_targets)) + len(extra_patches) >= 3:
                add("py-internal-patch-ext")

        if self._py_has_mock_port_args(module, fn, all_nodes, asserts):
            add("py-mock-port-args")

        if summary.asserts and self._py_is_json_roundtrip_echo(fn, all_nodes, asserts):
            add("py-json-roundtrip-echo")

        if summary.asserts and not self._is_cli_arg_forwarding_spy(fn, fn_nodes=all_nodes) and not PY_NEG_WRAPPER_NAME.search(method):
            if self._py_is_forwarding_spy(fn, all_nodes, asserts, local_defs):
                add("py-forwarding-spy")

        if len(asserts) >= 3 and not summary.raises and self._py_is_fixture_content_only(fn, all_nodes, asserts):
            add("py-fixture-content")

        if summary.asserts and self._py_is_constant_loop(module, fn, all_nodes, asserts):
            add("py-constant-loop")

        if len(asserts) >= 2 and self._py_is_argv_echo(all_nodes, asserts):
            add("py-argv-echo")

        if summary.asserts == 0 and not summary.raises and "py-no-assert" not in existing_rules:
            if PY_ZERO_CLAIM_NAME.search(method) and not re.search(r"(?:^|_)(?:no|do_not)_block", method):
                add("py-zero-assert-claim")

        if summary.asserts and self._py_is_stdlib_json_roundtrip(all_nodes, asserts):
            add("py-stdlib-json-roundtrip")

        return out

    def _py_const_pin_line(self, module: PythonModule, asserts: list[ast.Assert]) -> int | None:
        cand_asserts = []
        for a in asserts:
            if isinstance(a.test, ast.Compare) and len(a.test.ops) == 1 and isinstance(a.test.ops[0], ast.Eq):
                for side in (a.test.left, a.test.comparators[0]):
                    if isinstance(side, ast.Constant) and type(side.value) in (int, float) and abs(side.value) >= 3:
                        if PY_CONST_PIN_WORDS.search(ast.unparse(a.test)):
                            cand_asserts.append((a.lineno, side.value))
                            break
        if not cand_asserts:
            return None
        consts: set[int | float] = set()
        for path in module.repo_module_paths():
            if is_python_test_file(path):
                continue
            cdict = self._repo_num_consts.get(path)
            if cdict is None:
                cdict = {}
                target_mod = self.module(path)
                if target_mod is not None:
                    for node in target_mod.tree.body:
                        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                            cname = node.targets[0].id
                            if CONSTANT_NAME.match(cname) and isinstance(node.value, ast.Constant) and type(node.value.value) in (int, float):
                                cdict[cname] = node.value.value
                self._repo_num_consts[path] = cdict
            consts.update(cdict.values())
        for ln, val in cand_asserts:
            if val in consts:
                return ln
        return None

    def _py_internal_patch_ext(
        self,
        module: PythonModule,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        all_nodes: list[ast.AST] | None = None,
    ) -> set[tuple[str, str, str]]:
        nodes = all_nodes if all_nodes is not None else _walk_nodes(fn)
        triples: list[tuple[ast.expr | None, str, ast.expr | None, ast.Call]] = []
        for n in nodes:
            if isinstance(n, ast.Call):
                nm = dotted(n.func)
                last = call_name(n)
                if last == "setattr" and nm.startswith("monkeypatch") and len(n.args) >= 3 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
                    triples.append((n.args[0], n.args[1].value, n.args[2], n))
                elif nm.endswith("patch.object") and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
                    repl = n.args[2] if len(n.args) > 2 else next((k.value for k in n.keywords if k.arg in {"new", "side_effect", "return_value"}), None)
                    triples.append((n.args[0], n.args[1].value, repl, n))
        if not triples:
            return set()
        local_imports: dict[str, tuple[str, str | None]] = {}
        for n in nodes:
            if isinstance(n, ast.Import):
                for a in n.names:
                    local_imports[(a.asname or a.name).split(".")[0]] = (a.name, None)
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    local_imports[a.asname or a.name] = (("." * n.level) + (n.module or ""), a.name)
        alias_vars: set[str] = set()
        for st in module.tree.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and isinstance(st.value, ast.Call):
                if dotted(st.value.func).endswith(("module_from_spec", "import_module", "load_module", "spec_from_file_location")):
                    alias_vars.add(st.targets[0].id)
        keys: set[tuple[str, str, str]] = set()
        for owner, attr, repl, call in triples:
            if owner is None or is_boundary_target(attr) or CONSTANT_NAME.match(attr) or is_fault(call, repl, local_defs):
                continue
            if not _py_feeds_data(repl, local_defs):
                continue
            rn = dotted(owner).split(".")[0]
            if not rn or rn in module.imports:
                continue
            if rn in local_imports or rn in alias_vars:
                keys.add(("mod", rn, attr))
            elif rn not in {"monkeypatch", "sys", "os", "time", "Path", "builtins"}:
                keys.add(("obj", ast.dump(owner), attr))
        return keys

    def _py_has_mock_port_args(
        self,
        module: PythonModule,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        all_nodes: list[ast.AST],
        asserts: list[ast.Assert],
    ) -> bool:
        mock_vars: set[str] = set()
        for st in all_nodes:
            if isinstance(st, ast.Assign):
                v = st.value
                if isinstance(v, ast.Call):
                    nm = call_name(v)
                    ismock = nm in {"Mock", "MagicMock", "AsyncMock"} and not any(k.arg in {"spec", "spec_set"} for k in v.keywords) and not v.args
                    isfake = nm.startswith(("_Fake", "Fake")) and isinstance(module.top_level.get(nm), ast.ClassDef)
                    if ismock or isfake:
                        for t in st.targets:
                            if isinstance(t, ast.Name) and PY_PORT_NAME.search(t.id) and not PY_NOT_PORT_NAME.search(t.id):
                                mock_vars.add(t.id)
                elif isinstance(v, ast.Name) and st.targets and isinstance(st.targets[0], ast.Tuple):
                    for e in st.targets[0].elts:
                        if isinstance(e, ast.Name) and e.id.startswith("mock_") and PY_PORT_NAME.search(e.id):
                            mock_vars.add(e.id)
        if not mock_vars:
            return False
        port_call_checks = MOCK_WIRING_CALLS - NOT_CALLED
        port_read_checks = {"call_args", "call_args_list", "await_args", "await_args_list", "kwargs", "args"}
        for x in all_nodes:
            if isinstance(x, ast.Call) and call_name(x) in port_call_checks and isinstance(x.func, ast.Attribute):
                if dotted(x.func.value).split(".")[0] in mock_vars:
                    return True
        for a in asserts:
            for sub in ast.walk(a.test):
                if isinstance(sub, ast.Attribute) and sub.attr in port_read_checks:
                    if dotted(sub.value).split(".")[0] in mock_vars:
                        return True
            if (names_in(a.test) & mock_vars) and re.search(r"\bcalls?\b", ast.unparse(a.test)):
                return True
        return False

    def _py_is_json_roundtrip_echo(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        all_nodes: list[ast.AST],
        asserts: list[ast.Assert],
    ) -> bool:
        if not asserts:
            return False
        has_json_loads = any(isinstance(n, ast.Call) and call_name(n) == "loads" for n in all_nodes)
        has_call_args = any(isinstance(n, ast.Attribute) and n.attr in {"call_args", "call_args_list"} for n in all_nodes)
        if not (has_json_loads and has_call_args):
            return False
        bound_structs: dict[str, ast.expr] = {}
        input_names: set[str] = set()
        for n in all_nodes:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and isinstance(n.value, (ast.Dict, ast.List)):
                bound_structs[n.targets[0].id] = n.value
        input_structs: list[ast.expr] = []
        for n in all_nodes:
            if isinstance(n, ast.Call) and call_name(n) not in MOCK_WIRING_CALLS:
                for arg in list(n.args) + [kw.value for kw in n.keywords]:
                    if isinstance(arg, (ast.Dict, ast.List)):
                        input_structs.append(arg)
                    elif isinstance(arg, ast.Name) and arg.id in bound_structs:
                        input_structs.append(bound_structs[arg.id])
                        input_names.add(arg.id)
        if not input_structs:
            return False

        def collect_kv(node: ast.AST) -> set[tuple[object, object]]:
            res: set[tuple[object, object]] = set()
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if isinstance(k, ast.Constant):
                        if isinstance(v, ast.Constant):
                            res.add((k.value, v.value))
                        else:
                            res |= collect_kv(v)
            elif isinstance(node, ast.List):
                for elt in node.elts:
                    res |= collect_kv(elt)
            return res

        kv_pairs: set[tuple[object, object]] = set()
        for st_node in input_structs:
            kv_pairs |= collect_kv(st_node)
        if not kv_pairs:
            return False
        echoes = 0
        non_echo = 0
        for a in asserts:
            t = a.test
            if any(isinstance(sub, ast.Attribute) and sub.attr in MOCK_WIRING_READS for sub in ast.walk(t)):
                continue
            matched = False
            if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
                left, right = t.left, t.comparators[0]
                if (isinstance(right, ast.Name) and right.id in input_names) or (isinstance(left, ast.Name) and left.id in input_names):
                    matched = True
                else:
                    sub = left if isinstance(left, ast.Subscript) else (right if isinstance(right, ast.Subscript) else None)
                    cst = right if sub is left else left
                    if sub is not None and isinstance(sub.slice, ast.Constant) and isinstance(cst, ast.Constant):
                        if (sub.slice.value, cst.value) in kv_pairs:
                            matched = True
            elif isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Is) and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value is None:
                if isinstance(t.left, ast.Subscript) and isinstance(t.left.slice, ast.Constant) and (t.left.slice.value, None) in kv_pairs:
                    matched = True
            if matched:
                echoes += 1
            else:
                non_echo += 1
        return echoes > 0 and non_echo <= max(1, echoes // 2)

    def _py_is_forwarding_spy(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        all_nodes: list[ast.AST],
        asserts: list[ast.Assert],
        local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    ) -> bool:
        recorders: set[str] = set()
        for n in all_nodes:
            if isinstance(n, ast.Call):
                nm = dotted(n.func)
                last = call_name(n)
                repl = None
                if last == "setattr" and nm.startswith("monkeypatch"):
                    if len(n.args) >= 3:
                        repl = n.args[2]
                    elif len(n.args) == 2 and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                        repl = n.args[1]
                elif nm.endswith("patch.object") and len(n.args) >= 2:
                    repl = n.args[2] if len(n.args) > 2 else next((k.value for k in n.keywords if k.arg in {"new", "side_effect"}), None)
                elif last == "patch":
                    repl = n.args[1] if len(n.args) >= 2 else next((k.value for k in n.keywords if k.arg in {"new", "side_effect"}), None)
                if isinstance(repl, ast.Name) and repl.id in local_defs:
                    recorders |= _closure_append_vars(local_defs[repl.id])
                elif isinstance(repl, ast.Lambda):
                    for sub in ast.walk(repl.body):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in {"append", "extend", "update"} and isinstance(sub.func.value, ast.Name):
                            recorders.add(sub.func.value.id)
        if not recorders:
            return False
        rec_asserts = [a for a in asserts if names_in(a.test) & recorders]
        if not rec_asserts or len(asserts) - len(rec_asserts) > 1:
            return False
        inputs: set[str] = set()
        for n in all_nodes:
            if isinstance(n, ast.Call):
                for arg in list(n.args) + [k.value for k in n.keywords]:
                    inputs.add(ast.dump(arg))
                    if isinstance(arg, ast.Name):
                        inputs.add(arg.id)
        for a in rec_asserts:
            t = a.test
            if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)):
                return False
            rhs = t.comparators[0]
            if isinstance(rhs, (ast.List, ast.Tuple, ast.Set)) and not rhs.elts:
                return False
            if isinstance(rhs, ast.Dict) and not rhs.keys:
                return False
            if isinstance(rhs, ast.Constant) and rhs.value in (None, 0, False):
                return False
            for leaf in ast.walk(rhs):
                if isinstance(leaf, ast.Name):
                    if leaf.id not in inputs:
                        return False
                elif isinstance(leaf, ast.Constant):
                    if ast.dump(leaf) not in inputs and leaf.value not in (None, 0, 1):
                        return False
        return True

    def _py_is_fixture_content_only(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        all_nodes: list[ast.AST],
        asserts: list[ast.Assert],
    ) -> bool:
        deps: dict[str, set[str]] = defaultdict(set)
        for p in [a.arg for a in fn.args.args + fn.args.kwonlyargs]:
            if p not in {"self", "cls"}:
                deps[p].add("<param>")
        for st in all_nodes:
            tg: list[ast.expr] = []
            rhs: ast.expr | None = None
            if isinstance(st, ast.Assign):
                tg, rhs = st.targets, st.value
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                tg, rhs = [st.target], st.value
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                tg, rhs = [st.target], st.iter
            if rhs is not None:
                calls = {call_name(c) for c in ast.walk(rhs) if isinstance(c, ast.Call)}
                used = {x.id for x in ast.walk(rhs) if isinstance(x, ast.Name)}
                val_deps = calls | {d for u in used for d in deps.get(u, ())}
                for t in tg:
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name):
                            deps[x.id] |= val_deps
        pure_ok = PY_BUILTIN_CALLS | {"<param>"}
        saw_fixture_loader = False
        for a in asserts:
            origins = {call_name(c) for c in ast.walk(a.test) if isinstance(c, ast.Call)}
            for nm in names_in(a.test):
                origins |= deps.get(nm, set())
            for orig in origins:
                if "fixture" in orig.lower():
                    saw_fixture_loader = True
                elif orig not in pure_ok:
                    return False
        return saw_fixture_loader

    def _py_is_constant_loop(
        self,
        module: PythonModule,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        all_nodes: list[ast.AST],
        asserts: list[ast.Assert],
    ) -> bool:
        if asserts and all(isinstance(a.test, ast.Name) and a.test.id in module.imports for a in asserts):
            return True
        for n in all_nodes:
            if isinstance(n, ast.For) and isinstance(n.iter, (ast.Name, ast.Attribute)):
                nm = n.iter.id if isinstance(n.iter, ast.Name) else n.iter.attr
                root_ok = (isinstance(n.iter, ast.Name) and nm in module.imports) or (
                    isinstance(n.iter, ast.Attribute) and dotted(n.iter).split(".")[0] in module.imports
                )
                if CONSTANT_NAME.match(nm) and root_ok:
                    inside = [s for s in ast.walk(n) if isinstance(s, ast.Assert)]
                    if len(inside) == len(asserts):
                        return True
        return False

    def _py_is_argv_echo(self, all_nodes: list[ast.AST], asserts: list[ast.Assert]) -> bool:
        argv_node = None
        for n in all_nodes:
            if isinstance(n, ast.Call) and call_name(n) in {"parse_args", "parse_known_args"} and n.args and isinstance(n.args[0], (ast.List, ast.Tuple)):
                argv_node = n.args[0]
                break
        if argv_node is None:
            return False
        lits = {e.value for e in argv_node.elts if isinstance(e, ast.Constant)}
        for a in asserts:
            t = a.test
            if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)):
                return False
            if not (isinstance(t.left, ast.Attribute) and isinstance(t.comparators[0], ast.Constant)):
                return False
            if t.comparators[0].value not in lits:
                return False
        return True

    def _py_is_stdlib_json_roundtrip(self, all_nodes: list[ast.AST], asserts: list[ast.Assert]) -> bool:
        for n in all_nodes:
            if isinstance(n, ast.If) and "sys.modules" in ast.unparse(n.test):
                return True
        if len(asserts) == 1 and isinstance(asserts[0].test, ast.Compare):
            cmp = asserts[0].test
            if len(cmp.ops) == 1 and isinstance(cmp.ops[0], ast.Eq) and isinstance(cmp.left, ast.Call):
                if call_name(cmp.left) in {"json_loads", "loads"} and len(cmp.left.args) == 1:
                    inner = cmp.left.args[0]
                    if isinstance(inner, ast.Call) and call_name(inner) in {"json_dumps", "dumps"}:
                        return True
        return False

    def _py_property_findings(
        self,
        module: PythonModule,
        name: str,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        all_nodes: list[ast.AST] | None = None,
    ) -> list[Finding]:
        out: list[Finding] = []
        nodes = all_nodes if all_nodes is not None else _walk_nodes(fn)
        params = [a.arg for a in fn.args.args if a.arg not in ("self", "cls")]
        parametrize = any("parametrize" in dotted(d.func if isinstance(d, ast.Call) else d) for d in fn.decorator_list)
        asserts: list[ast.Assert] = []
        calls: list[ast.Call] = []
        call_names: list[str] = []
        has_raise_stmt = False
        has_loop = False
        lit_locals: set[str] = set()
        for node in nodes:
            if isinstance(node, ast.Assert):
                asserts.append(node)
            elif isinstance(node, ast.Call):
                calls.append(node)
                call_names.append(dotted(node.func))
            elif isinstance(node, ast.Raise):
                has_raise_stmt = True
            elif isinstance(node, (ast.For, ast.While)):
                has_loop = True
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and _py_is_lit(node.value):
                lit_locals.add(node.targets[0].id)

        has_mock = (
            "monkeypatch" in params
            or any(re.search(r"Mock|patch|monkeypatch|fake|Fake|stub", n) for n in call_names if n)
        )
        has_io = "tmp_path" in params or any(
            n in {"open", "print"} or n.endswith(("read_text", "write_text", "open", "mkdir", "read_bytes"))
            for n in call_names if n
        )
        has_raises = has_raise_stmt or any(n.endswith("raises") for n in call_names if n)
        only_eq = bool(asserts) and all(
            isinstance(a.test, ast.Compare) and len(a.test.ops) == 1 and isinstance(a.test.ops[0], ast.Eq)
            for a in asserts
        )
        user_calls = [n for n in call_names if n and n not in PY_PROP_UTILITY_CALLS and not n.startswith("pytest.")]

        def emit(rule: str, hint: str) -> None:
            out.append(Finding(module.path, name, fn.lineno, rule, hint, category="property-candidate"))

        if not has_mock and not has_io and not has_raises and only_eq and not any(n.endswith("assertNotEqual") for n in call_names):
            callee_inv: str | None = None
            for a in asserts:
                cmp = a.test
                assert isinstance(cmp, ast.Compare)
                left, right = cmp.left, cmp.comparators[0]
                if not (isinstance(left, ast.Call) and isinstance(right, ast.Call)):
                    callee_inv = None
                    break
                ln, rn = dotted(left.func), dotted(right.func)
                if not ln or ln != rn or ln in PY_PROP_UTILITY_CALLS or ln.startswith("pytest."):
                    callee_inv = None
                    break
                if ast.unparse(left.args) == ast.unparse(right.args) and ast.unparse(left.keywords) == ast.unparse(right.keywords):
                    callee_inv = None
                    break
                if not all(_py_is_lit_or_local(arg, lit_locals) for call in (left, right) for arg in call.args):
                    callee_inv = None
                    break
                if not all(_py_is_lit_or_local(kw.value, lit_locals) for call in (left, right) for kw in call.keywords):
                    callee_inv = None
                    break
                callee_inv = ln
            if callee_inv:
                emit("py-property-invariance", f"same `{callee_inv}` result for distinct inputs; assert as a property")

        if not has_io and not has_raises and lit_locals:
            for a in asserts:
                if isinstance(a.test, ast.Compare) and len(a.test.ops) == 1 and isinstance(a.test.ops[0], ast.Eq):
                    for side in (a.test.left, a.test.comparators[0]):
                        ref_calls = [dotted(c.func) for c in ast.walk(side) if isinstance(c, ast.Call) and PY_PROP_REF_ORACLE.match(dotted(c.func))]
                        if ref_calls and (names_in(side) & lit_locals):
                            emit("py-property-reference-oracle", f"equals stdlib `{ref_calls[0]}(...)` for any valid value; assert as a property")
                            break
                    else:
                        continue
                    break

        if not has_mock and not has_io and not has_raises and not has_loop and len(set(user_calls)) == 1 and only_eq and (not params or parametrize):
            ok_scalar = True
            has_str_arg = False
            for a in asserts:
                cmp = a.test
                assert isinstance(cmp, ast.Compare)
                left, right = cmp.left, cmp.comparators[0]
                call, expected = (left, right) if isinstance(left, ast.Call) else (right, left)
                if not isinstance(call, ast.Call) or not _py_is_scalar_ok(expected) or _py_is_edge_arg(expected):
                    ok_scalar = False
                    break
                if call.keywords or not call.args or not all(_py_is_scalar_ok(x) and not _py_is_edge_arg(x) and _py_is_canon_arg(x) for x in call.args):
                    ok_scalar = False
                    break
                if any(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in call.args):
                    has_str_arg = True
            if ok_scalar and (has_str_arg or parametrize or len(asserts) >= 2):
                emit("py-property-scalar-grammar", f"examples of `{user_calls[0]}` over canonical inputs; a round-trip or grammar property covers them")

        if not has_io and not has_raises and only_eq:
            has_toggle = False
            for n in nodes:
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and call_name(n.value).startswith("Fake"):
                    if any((kw.arg or "").endswith("_error") for kw in n.value.keywords):
                        has_toggle = True
                        break
                elif isinstance(n, ast.Call) and dotted(n.func) == "monkeypatch.setattr" and len(n.args) == 3 and isinstance(n.args[2], ast.Constant) and n.args[2].value is None:
                    has_toggle = True
                    break
            if has_toggle and not any(
                (isinstance(n, ast.Attribute) and n.attr in MOCK_WIRING_READS)
                or (isinstance(n, ast.Call) and call_name(n) in MOCK_WIRING_CALLS)
                or (isinstance(n, ast.Name) and n.id.startswith("OPT_"))
                for n in nodes
            ):
                sut_calls = {u for u in user_calls if not re.match(r"^(Fake\w*|monkeypatch\.\w+|json\.\w+)$", u)}
                if len(sut_calls) == 1:
                    emit("py-property-backend-toggle", f"fallback `{next(iter(sut_calls))}` must equal the primary backend for any valid input")

        if len(fn.body) == 1 and isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Call):
            seed_name = dotted(fn.body[0].value.func)
            if PY_FUZZ_SEED_CALL.match(seed_name):
                emit("py-property-fuzz-seeds", f"seed examples into `{seed_name}`; promote to a property-based test")

        return out

    def _py_overlap_findings(
        self,
        module: PythonModule,
        tests: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, Summary]],
    ) -> list[Finding]:
        groups: dict[tuple[str, bool, tuple[str, ...], int], list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, Summary]]] = defaultdict(list)
        for name, fn, summary in tests:
            owner = name.split("::")[0] if "::" in name else ""
            params = tuple(
                a.arg
                for a in (list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs))
                if a.arg not in {"self", "cls"}
            )
            gkey = (owner, isinstance(fn, ast.AsyncFunctionDef), params, len(fn.decorator_list))
            groups[gkey].append((name, fn, summary))
        cand_groups = [g for g in groups.values() if len(g) >= 2]
        if not cand_groups:
            return []
        enum_vals = self._resolve_enum_values(module)
        wrappers = self._resolve_wrappers(module)
        const_map = {
            k: v
            for k, v in module.top_level.items()
            if isinstance(v, (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set)) and _py_is_lit(v)
        }
        prod_names = {
            local_name
            for local_name, (mod_name, attr_name) in module.imports.items()
            if (resolved := self.resolve_module(module.path, f"{mod_name}.{attr_name}" if attr_name else mod_name) or self.resolve_module(module.path, mod_name))
            and not is_python_test_file(resolved)
        }
        out: list[Finding] = []
        for group in cand_groups:
            decomps = [_decompose_py_test(module.path, name, fn, const_map, enum_vals, wrappers, prod_names) for name, fn, _ in group]
            for idx, a in enumerate(decomps):
                if not a.action_stmts and not a.assertions:
                    continue
                for jdx, b in enumerate(decomps):
                    if idx == jdx or a.decorators != b.decorators:
                        continue
                    matched_how: str | None = None
                    if a.setup_stmts == b.setup_stmts and a.action_stmts == b.action_stmts and a.assertions <= b.assertions:
                        if len(a.assertions) < len(b.assertions) or (len(a.assertions) == len(b.assertions) and idx > jdx):
                            matched_how = f"covered by {b.name}: identical setup and action, {len(a.assertions)}/{len(b.assertions)} assertions"
                    elif a.assertions and a.action_stmts == b.action_stmts and len(a.setup_stmts) < len(b.setup_stmts) and set(a.setup_stmts) < set(b.setup_stmts) and a.assertions <= b.assertions:
                        if a.setup_stmts or (a.fixture_params and a.assertions == b.assertions):
                            matched_how = f"covered by {b.name}: strict subset setup with identical action and {len(a.assertions)}/{len(b.assertions)} assertions"
                    elif a.uses_wrapper and not b.uses_wrapper and a.setup_stmts == b.setup_stmts and a.core_action_stmts == b.core_action_stmts and a.core_assertions <= b.core_assertions:
                        matched_how = f"covered by {b.name}: thin wrapper over {','.join(a.wrapper_targets)} with identical action and assertions"
                    if matched_how:
                        out.append(
                            Finding(
                                module.path,
                                a.name,
                                a.line,
                                "py-subsumed-test",
                                matched_how,
                                category="overlap",
                                related_test=b.name,
                            )
                        )
                        break
        return out

    def _resolve_enum_values(self, module: PythonModule) -> dict[tuple[str, str], str]:
        enum_vals: dict[tuple[str, str], str] = {}
        for local_name, (mod_name, attr_name) in module.imports.items():
            if mod_name.split(".")[0] in EXTERNAL_ROOTS:
                continue
            resolved = None
            for cand in ([f"{mod_name}.{attr_name}"] if attr_name else []) + [mod_name]:
                resolved = self.resolve_module(module.path, cand)
                if resolved:
                    break
            if not resolved:
                continue
            cls_name = attr_name or local_name
            ckey = (resolved, cls_name)
            if ckey in self._enum_cache:
                for (_, k_mem), v in self._enum_cache[ckey].items():
                    enum_vals[(local_name, k_mem)] = v
                continue
            cls_vals: dict[tuple[str, str], str] = {}
            target_mod = self.module(resolved)
            if target_mod:
                cls_node = target_mod.top_level.get(cls_name)
                if isinstance(cls_node, ast.ClassDef) and any("Enum" in ast.unparse(b) for b in cls_node.bases):
                    for item in cls_node.body:
                        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
                            cls_vals[(cls_name, item.targets[0].id)] = item.value.value
                            enum_vals[(local_name, item.targets[0].id)] = item.value.value
            self._enum_cache[ckey] = cls_vals
        return enum_vals

    def _resolve_wrappers(self, module: PythonModule) -> dict[str, tuple[str, str, str, tuple[str, ...]]]:
        wrappers: dict[str, tuple[str, str, str, tuple[str, ...]]] = {}
        for local_name, (mod_name, attr_name) in module.imports.items():
            if not attr_name:
                continue
            resolved = self.resolve_module(module.path, mod_name)
            if not resolved or is_python_test_file(resolved):
                continue
            ckey = (resolved, attr_name)
            if ckey in self._wrapper_cache:
                info = self._wrapper_cache[ckey]
                if info is not None:
                    wrappers[local_name] = info
                continue
            found_info: tuple[str, str, str, tuple[str, ...]] | None = None
            target_mod = self.module(resolved)
            if target_mod and isinstance(fn_node := target_mod.functions.get(attr_name), (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = fn_node.body
                if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                    body = body[1:]
                if body and isinstance(body[-1], ast.Return) and body[-1].value is not None:
                    last = body[-1]
                    kw_def = tuple(kwa.arg for kwa, kwd in zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults) if kwd is not None)
                    if len(body) == 1 and isinstance(last.value, ast.Call):
                        core_name = call_name(last.value)
                        if core_name and core_name != attr_name:
                            found_info = (core_name, "direct", "", kw_def)
                    elif len(body) <= 3:
                        proj_attr = ""
                        for n in ast.walk(last.value):
                            if isinstance(n, (ast.SetComp, ast.ListComp, ast.GeneratorExp)) and isinstance(n.elt, ast.Attribute):
                                proj_attr = n.elt.attr
                                break
                        for c in (n for n in ast.walk(last.value) if isinstance(n, ast.Call)):
                            cname = call_name(c)
                            if cname in target_mod.functions and cname != attr_name:
                                found_info = (cname, "projection", proj_attr, kw_def)
                                break
            self._wrapper_cache[ckey] = found_info
            if found_info is not None:
                wrappers[local_name] = found_info
        return wrappers

    def _cs_compute_count_expanded(self, name: str, body: str) -> bool:
        if CS_COMPUTE_EXCLUDE.search(name):
            return False
        for m in re.finditer(r"\.Verify\s*\(", body):
            span = call_span(body, m.end() - 1)
            mm = re.search(r"=>\s*\w+\s*\.\s*(\w+)", span)
            if not mm or not CS_COUNT.search(span):
                continue
            method = mm.group(1)
            if CS_READ_VERB.match(method):
                return False
            if CS_COMPUTE_METHOD.match(method):
                return True
        return False

    def _cs_advisory_rules(
        self,
        path: str,
        name: str,
        body: str,
        summary: Summary,
        same_file_helpers: dict[str, str],
        existing_rules: set[str],
    ) -> list[str]:
        rules: list[str] = []
        asserts = CS_ASSERTS_CALL.findall(body)
        chain = body + "".join(same_file_helpers[c] for c in set(CS_CALL.findall(body)) if c in same_file_helpers)
        chain_asserts = CS_ASSERTS_CALL.findall(chain)
        if CS_RENDER_RE.search(chain) and chain_asserts and len(chain_asserts) <= 2 and all(a in {"NotNull", "True"} for a in chain_asserts) and not CS_RENDER_STRONG.search(chain):
            rules.append("cs-render-frame-only")
        if CS_CLEAR_NAME.search(name) and "Constructor" not in name and len(asserts) == 1:
            empty_targets = re.findall(r"Assert\.Empty\(\s*([\w.]+)\s*\)", body)
            if len(empty_targets) == 1 and len(re.findall(r"\b" + re.escape(empty_targets[0].split(".")[-1]) + r"\b", body)) == 1 and CS_CLEAR_ACT.search(body):
                rules.append("cs-clear-without-seed")
        if CS_TIMING_SIG.search(body) and CS_TIMING_OUT.search(body) and asserts and "InRange" not in asserts and all(a in CS_TIMING_ALLOWED for a in asserts) and not CS_TIMING_BOUND.search(body):
            rules.append("cs-timing-unbounded")
        if CS_REFL_REFINED.search(chain) and not CS_REFL_EXCL.search(name) and not CS_REFL_EXCL.search(chain) and not CS_REFL_BEHAVIOR.search(body) and CS_ASSERTS_CALL.search(chain) and not CS_REFL_SUT_NEW.search(body):
            rules.append("cs-reflection-only")
        if _cs_is_source_grep(body, same_file_helpers, asserts):
            rules.append("cs-source-grep")
        if _cs_is_ui_existence_only(body, asserts):
            rules.append("cs-ui-existence-only")
        if "cs-null-only" not in existing_rules and not CS_FIND_PROBE.search(body):
            ns = self._cs_summary_narrowed(path, body, HELPER_DEPTH, (name,))
            if ns.asserts > 0 and ns.weak and not (ns.strong or ns.raises or ns.wiring):
                rules.append("cs-null-only-advisory")
        return rules

    def _cs_summary_narrowed(self, path: str, body: str, depth: int, stack: tuple[str, ...]) -> Summary:
        summary = Summary()
        for match in CS_ASSERT.finditer(body):
            member = match.group(1)
            if member.startswith("Throws"):
                continue
            if member in CS_WEAK or (member in {"True", "False"} and CS_TRUE_NULL.match(body, match.start())):
                summary.weak += 1
            else:
                summary.strong += 1
        for match in CS_SHOULD.finditer(body):
            if match.group(1) in CS_SHOULD_WEAK:
                summary.weak += 1
            elif not match.group(1).startswith("Throw"):
                summary.strong += 1
        for _match in CS_RAISES.finditer(body):
            summary.raises += 1
        summary.wiring += len(CS_VERIFY.findall(body))
        summary.strong += len(CS_THROW.findall(body))
        calls = set(CS_CALL.findall(body)) - CS_KEYWORDS
        summary.calls = calls
        if depth > 0:
            index = self.cs_index(path)
            for cname in sorted(calls):
                if cname in stack or cname == "Assert" or cname not in index or CS_SETUP_HELPER.match(cname):
                    continue
                candidates = sorted(index[cname], key=lambda item: item[0] != path)
                for rel, helper_body in candidates[:3]:
                    key = (rel, cname)
                    sub = self._cs_narrowed_summaries.get(key)
                    if sub is None:
                        sub = self._cs_summary_narrowed(rel, helper_body, depth - 1, stack + (cname,))
                        self._cs_narrowed_summaries[key] = sub
                    if sub.asserts:
                        summary.merge_helper(sub)
                        break
        return summary

    def _cs_overlap_decomp(self, raw_body: str) -> tuple[str, frozenset[str], str]:
        inner = raw_body.strip()
        if inner.startswith("{") and inner.endswith("}"):
            inner = inner[1:-1]
        clean = re.sub(r"//[^\n]*|/\*.*?\*/", "", inner, flags=re.DOTALL)
        stmts = [re.sub(r"\s+", "", s.strip()) for s in clean.split(";") if s.strip()]
        asserts: set[str] = set()
        non_asserts: list[str] = []
        for s in stmts:
            if s.startswith("Assert.") or ".Should()." in s or ".Verify(" in s or ".VerifyNoOtherCalls(" in s:
                asserts.add(s)
            else:
                non_asserts.append(s)
        setup_action = ";".join(non_asserts)
        return setup_action, frozenset(asserts), re.sub(r"\s+", "", clean)

    def _cs_overlap_findings(
        self,
        path: str,
        decomps: list[tuple[str, int, str, str, frozenset[str], str]],
    ) -> list[Finding]:
        out: list[Finding] = []
        for i, (name_a, line_a, attrs_a, sa_a, as_a, _) in enumerate(decomps):
            if not as_a:
                continue
            norm_attrs_a = re.sub(r"\s+", "", attrs_a)
            for j, (name_b, _, attrs_b, sa_b, as_b, _) in enumerate(decomps):
                if i == j or norm_attrs_a != re.sub(r"\s+", "", attrs_b) or sa_a != sa_b:
                    continue
                if as_a < as_b or (as_a == as_b and i > j):
                    out.append(
                        Finding(
                            path,
                            name_a,
                            line_a,
                            "cs-subsumed-test",
                            f"covered by {name_b}: identical setup and action, {len(as_a)}/{len(as_b)} assertions",
                            category="overlap",
                            related_test=name_b,
                        )
                    )
                    break
        return out

    def scan_file(self, path: str) -> list[Finding]:
        if is_python_test_file(path):
            return self.python_findings(path)
        if is_csharp_test_file(path):
            return self.csharp_findings(path)
        return []

    def scan(self, paths: Iterable[str]) -> list[Finding]:
        found: list[Finding] = []
        for path in paths:
            found += self.scan_file(path)
        return found


def _iter_direct_stmts(node: ast.AST) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    body = getattr(node, "body", None)
    if not isinstance(body, list):
        return out
    stack = list(body)
    while stack:
        stmt = stack.pop(0)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(stmt)
        for child_field in ("body", "orelse", "finalbody"):
            sub = getattr(stmt, child_field, None)
            if isinstance(sub, list):
                stack.extend(sub)
        for handler in getattr(stmt, "handlers", ()) or ():
            if isinstance(handler, ast.ExceptHandler):
                stack.extend(handler.body)
    return out


def _py_weak_pinpoint_operand(test: ast.expr) -> ast.expr | None:
    if isinstance(test, ast.Call):
        cname = call_name(test)
        if cname == "hasattr" and len(test.args) == 2:
            return test.args[0]
        if cname == "callable" and len(test.args) == 1:
            return test.args[0]
        if cname == "isinstance" and len(test.args) == 2:
            t_arg = test.args[1]
            builtin_types = {"list", "dict", "tuple", "set", "str", "int", "float", "bool", "deque"}
            if isinstance(t_arg, ast.Name) and t_arg.id in builtin_types:
                return test.args[0]
            if isinstance(t_arg, ast.Tuple) and t_arg.elts and all(isinstance(e, ast.Name) and e.id in builtin_types for e in t_arg.elts):
                return test.args[0]
    return None


def _closure_append_vars(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    loc = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    if fn.args.vararg:
        loc.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        loc.add(fn.args.kwarg.arg)
    nl: set[str] = set()
    nodes = _walk_nodes(fn)
    for sub in nodes:
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            loc.add(sub.id)
        elif isinstance(sub, ast.Nonlocal):
            nl.update(sub.names)
    out: set[str] = set()
    for sub in nodes:
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr in {"append", "extend", "update", "add", "insert", "setdefault"} and isinstance(sub.func.value, ast.Name):
                rn = sub.func.value.id
                if rn not in loc or rn in nl:
                    out.add(rn)
        elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Subscript) and isinstance(sub.target.value, ast.Name):
            rn = sub.target.value.id
            if rn not in loc or rn in nl:
                out.add(rn)
        elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
            rn = sub.target.id
            if rn not in loc or rn in nl:
                out.add(rn)
        elif isinstance(sub, ast.Assign):
            for t in sub.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                    rn = t.value.id
                    if rn not in loc or rn in nl:
                        out.add(rn)
    return out


def _py_wrapper_spy_vars(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    all_nodes: list[ast.AST] | None = None,
) -> set[str]:
    out: set[str] = set()
    for n in (all_nodes if all_nodes is not None else _walk_nodes(fn)):
        if isinstance(n, ast.Call):
            nm = dotted(n.func)
            last = call_name(n)
            repl = None
            if last == "setattr" and nm.startswith("monkeypatch"):
                if len(n.args) >= 3:
                    repl = n.args[2]
                elif len(n.args) == 2 and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                    repl = n.args[1]
            elif nm.endswith("patch.object") and len(n.args) >= 2:
                repl = n.args[2] if len(n.args) > 2 else next((k.value for k in n.keywords if k.arg in {"new", "side_effect"}), None)
            elif last == "patch":
                repl = n.args[1] if len(n.args) >= 2 else next((k.value for k in n.keywords if k.arg in {"new", "side_effect"}), None)
            if isinstance(repl, ast.Name) and repl.id in local_defs:
                d = local_defs[repl.id]
                if any(isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and re.match(r"(?:_?orig|_?original|_?real)", x.func.id) for x in ast.walk(d)):
                    out |= _closure_append_vars(d)
    return out


def _py_feeds_data(repl: ast.expr | None, local_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]) -> bool:
    if isinstance(repl, ast.Lambda):
        b = repl.body
        return not (isinstance(b, ast.Constant) and b.value in (None, False, True, 0))
    if isinstance(repl, ast.Name) and repl.id in local_defs:
        rets = [x for x in ast.walk(local_defs[repl.id]) if isinstance(x, ast.Return)]
        return any(x.value is not None and not (isinstance(x.value, ast.Constant) and x.value.value in (None, False, True, 0)) for x in rets)
    return False


def _py_is_lit(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert, ast.Not)) and _py_is_lit(node.operand)
    if isinstance(node, ast.JoinedStr):
        return all(isinstance(v, ast.Constant) or (isinstance(v, ast.FormattedValue) and _py_is_lit(v.value)) for v in node.values)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_py_is_lit(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is not None and _py_is_lit(k) and _py_is_lit(v) for k, v in zip(node.keys, node.values))
    if isinstance(node, ast.BinOp):
        return _py_is_lit(node.left) and _py_is_lit(node.right)
    if isinstance(node, ast.Call) and not node.keywords and dotted(node.func) in {"float", "int", "str", "Decimal", "bytes", "dict", "list", "tuple", "set", "frozenset"}:
        return all(_py_is_lit(a) for a in node.args)
    return False


def _py_is_lit_or_local(node: ast.AST, lit_locals: set[str]) -> bool:
    return node.id in lit_locals if isinstance(node, ast.Name) else _py_is_lit(node)


def _py_is_scalar_ok(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) or (isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant))


def _py_is_edge_arg(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, bool) or node.value in ("", b""))


def _py_is_canon_arg(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp):
        node = node.operand
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool) or node.value is None:
        return False
    if isinstance(node.value, int):
        return True
    if isinstance(node.value, str):
        return bool(PY_CANON_NUM.match(node.value) or PY_CANON_CLK.match(node.value) or PY_CANON_WORDS.match(node.value))
    return False


_OVERLAP_NON_ALPHA = frozenset({
    "True", "False", "None", "self", "cls", "len", "str", "int", "float", "bool", "list", "dict", "set", "tuple",
    "sorted", "any", "all", "isinstance", "issubclass", "hasattr", "getattr", "pytest",
    "Exception", "ValueError", "TypeError", "KeyError", "RuntimeError", "AssertionError", "PermissionError",
})


class _AlphaOverlapNormalizer(ast.NodeTransformer):
    def __init__(
        self,
        local_vars: set[str],
        params: tuple[str, ...],
        enum_values: dict[tuple[str, str], str],
        const_map: dict[str, ast.AST],
    ) -> None:
        self.local_vars = local_vars
        self.enum_values = enum_values
        self.const_map = const_map
        self.mapping: dict[str, str] = {p: f"__p{i}" for i, p in enumerate(params)}

    def _rename(self, name: str) -> str:
        if name not in self.mapping:
            self.mapping[name] = f"__v{len(self.mapping)}"
        return self.mapping[name]

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.local_vars and node.id not in _OVERLAP_NON_ALPHA:
            return ast.copy_location(ast.Name(id=self._rename(node.id), ctx=node.ctx), node)
        if isinstance(node.ctx, ast.Load) and node.id in self.const_map:
            return copy.deepcopy(self.const_map[node.id])
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        if isinstance(node.value, ast.Name) and (node.value.id, node.attr) in self.enum_values:
            return ast.copy_location(ast.Constant(value=self.enum_values[(node.value.id, node.attr)]), node)
        node.value = self.visit(node.value)
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.name and node.name in self.local_vars:
            node.name = self._rename(node.name)
        if node.type:
            node.type = self.visit(node.type)
        node.body = [self.visit(s) for s in node.body]
        return node


@dataclass(frozen=True)
class _PyTestDecomp:
    name: str
    line: int
    owner: str
    is_async: bool
    decorators: tuple[str, ...]
    fixture_params: tuple[str, ...]
    setup_stmts: tuple[str, ...]
    action_stmts: tuple[str, ...]
    core_action_stmts: tuple[str, ...]
    assertions: frozenset[str]
    core_assertions: frozenset[str]
    uses_wrapper: bool
    wrapper_targets: tuple[str, ...]


def _is_overlap_assert_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Assert):
        return True
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return any(
            isinstance(item.context_expr, ast.Call)
            and call_name(item.context_expr) in {"raises", "pytest.raises", "assertRaises", "assertRaisesRegex"}
            for item in stmt.items
        )
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        cname = call_name(stmt.value)
        return cname.rsplit(".", 1)[-1].startswith("assert") or cname in {"pytest.fail", "fail"}
    return False


def _norm_dump(
    node: ast.AST,
    mapping: dict[str, str],
    local_vars: set[str],
    enum_values: dict[tuple[str, str], str],
    const_map: dict[str, ast.AST],
    subst: tuple[str, ast.AST] | None = None,
    proj_vars: dict[str, tuple[str, str]] | None = None,
) -> str:
    if isinstance(node, ast.Name):
        if subst is not None and node.id == subst[0] and isinstance(node.ctx, ast.Load):
            return _norm_dump(subst[1], mapping, local_vars, enum_values, const_map, None, proj_vars)
        if proj_vars is not None and node.id in proj_vars and isinstance(node.ctx, ast.Load):
            src_var, attr = proj_vars[node.id]
            return f"PROJ({src_var}.{attr})"
        if node.id in local_vars and node.id not in _OVERLAP_NON_ALPHA:
            if node.id not in mapping:
                mapping[node.id] = f"__v{len(mapping)}"
            return f"Name({mapping[node.id]})"
        if isinstance(node.ctx, ast.Load) and node.id in const_map:
            return ast.dump(const_map[node.id])
        return f"Name({node.id})"
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and (node.value.id, node.attr) in enum_values:
        return f"Const({enum_values[(node.value.id, node.attr)]!r})"
    if isinstance(node, ast.Constant):
        return f"Const({node.value!r})"
    parts: list[str] = []
    for field_name, value in ast.iter_fields(node):
        if field_name == "ctx":
            continue
        if isinstance(value, ast.AST):
            parts.append(f"{field_name}={_norm_dump(value, mapping, local_vars, enum_values, const_map, subst, proj_vars)}")
        elif isinstance(value, list):
            items = [
                _norm_dump(x, mapping, local_vars, enum_values, const_map, subst, proj_vars)
                if isinstance(x, ast.AST)
                else repr(x)
                for x in value
            ]
            parts.append(f"{field_name}=[{','.join(items)}]")
        else:
            if field_name == "name" and isinstance(node, ast.ExceptHandler) and value in local_vars:
                if value not in mapping:
                    mapping[value] = f"__v{len(mapping)}"
                value = mapping[value]
            parts.append(f"{field_name}={value!r}")
    return f"{type(node).__name__}({','.join(parts)})"


def _decompose_py_test(
    path: str,
    name: str,
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    const_map: dict[str, ast.AST],
    enum_values: dict[tuple[str, str], str],
    wrappers: dict[str, tuple[str, str, str, tuple[str, ...]]],
    prod_names: set[str],
) -> _PyTestDecomp:
    owner = name.split("::")[0] if "::" in name else ""
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    params = tuple(a.arg for a in (list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)) if a.arg not in {"self", "cls"})
    decorators = tuple(ast.dump(d) for d in fn.decorator_list)
    local_vars: set[str] = set(params)
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                local_vars.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                local_vars.add(node.name)
            elif isinstance(node, ast.withitem) and isinstance(node.optional_vars, ast.Name):
                local_vars.add(node.optional_vars.id)
    mapping: dict[str, str] = {p: f"__p{i}" for i, p in enumerate(params)}
    literal_lists: dict[str, list[ast.AST]] = {}
    for s in body:
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) and isinstance(s.value, (ast.List, ast.Tuple)):
            literal_lists[s.targets[0].id] = list(s.value.elts)

    def dump_stmt(st: ast.AST, subst: tuple[str, ast.AST] | None = None, pv: dict[str, tuple[str, str]] | None = None) -> str:
        return _norm_dump(st, mapping, local_vars, enum_values, const_map, subst, pv)

    setup_stmts: list[str] = []
    action_nodes: list[ast.stmt] = []
    action_dumps: list[str] = []
    assertions: set[str] = set()
    core_assertions: set[str] = set()
    proj_vars: dict[str, tuple[str, str]] = {}
    assert_stmts: list[ast.stmt] = []
    seen_action = False
    for s in body:
        if isinstance(s, ast.For) and isinstance(s.target, ast.Name) and not s.orelse and all(_is_overlap_assert_stmt(b) for b in s.body):
            elts = list(s.iter.elts) if isinstance(s.iter, (ast.List, ast.Tuple)) else (literal_lists.get(s.iter.id) if isinstance(s.iter, ast.Name) else None)
            if elts is not None and len(elts) <= 50:
                seen_action = True
                vname = s.target.id
                for elt in elts:
                    for b in s.body:
                        if isinstance(b, ast.Assert):
                            assertions.add(f"ASSERT:{dump_stmt(b.test, (vname, elt))}")
                            core_assertions.add(f"ASSERT:{dump_stmt(b.test, (vname, elt), proj_vars)}")
                continue
        if isinstance(s, (ast.With, ast.AsyncWith)) and _is_overlap_assert_stmt(s):
            seen_action = True
            assert_stmts.append(s)
            body_dump = ";".join(dump_stmt(inner) for inner in s.body)
            for item in s.items:
                r = f"RAISES:{dump_stmt(item.context_expr)}:{body_dump}"
                assertions.add(r)
                core_assertions.add(r)
            for inner in s.body:
                if isinstance(inner, ast.Assert):
                    assertions.add(f"ASSERT:{dump_stmt(inner.test)}")
                    core_assertions.add(f"ASSERT:{dump_stmt(inner.test, None, proj_vars)}")
        elif isinstance(s, ast.Assert):
            seen_action = True
            assert_stmts.append(s)
            assertions.add(f"ASSERT:{dump_stmt(s.test)}")
            core_assertions.add(f"ASSERT:{dump_stmt(s.test, None, proj_vars)}")
        elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and _is_overlap_assert_stmt(s):
            seen_action = True
            assert_stmts.append(s)
            r = f"ASSERT_CALL:{dump_stmt(s.value)}"
            assertions.add(r)
            core_assertions.add(r)
        else:
            if isinstance(s, ast.Assign) and not _contains_prod_call(s, prod_names) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) and isinstance(s.value, (ast.SetComp, ast.ListComp)):
                if isinstance(s.value.elt, ast.Attribute) and len(s.value.generators) == 1 and isinstance(s.value.generators[0].iter, ast.Name):
                    src_id = s.value.generators[0].iter.id
                    src_norm = mapping.setdefault(src_id, f"__v{len(mapping)}") if src_id in local_vars else src_id
                    proj_vars[s.targets[0].id] = (src_norm, s.value.elt.attr)
                    continue
            if not seen_action and _contains_prod_call(s, prod_names):
                seen_action = True
            if seen_action:
                action_nodes.append(s)
                action_dumps.append(dump_stmt(s))
            else:
                setup_stmts.append(dump_stmt(s))
    if not action_nodes and setup_stmts:
        setup_stmts.pop()
        for s in reversed(body):
            if not _is_overlap_assert_stmt(s):
                action_nodes = [s]
                action_dumps = [dump_stmt(s)]
                break
    wrapper_targets: list[str] = []
    wrapper_proj_vars: dict[str, str] = {}
    core_action_stmts: list[str] = []
    for node, adump in zip(action_nodes, action_dumps):
        cdump = adump
        tvar = node.targets[0].id if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) else ""
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in wrappers:
                core_name, mode, proj_attr, kw_def = wrappers[sub.func.id]
                passed_kw = {kw.arg for kw in sub.keywords if kw.arg}
                if not (kw_def and not set(kw_def) <= passed_kw):
                    wrapper_targets.append(f"{sub.func.id}->{core_name}")
                    if mode == "direct" and sub.args and isinstance(sub.args[0], ast.List) and len(sub.args[0].elts) == 1 and isinstance(sub.args[0].elts[0], ast.Dict):
                        old_call = dump_stmt(sub)
                        unwrapped_call = ast.Call(func=ast.Name(id=core_name, ctx=ast.Load()), args=[sub.args[0].elts[0]] + list(sub.args[1:]), keywords=sub.keywords)
                        cdump = cdump.replace(old_call, dump_stmt(unwrapped_call))
                    else:
                        cdump = cdump.replace(f"Name({sub.func.id})", f"Name({core_name})")
                        if mode == "projection" and proj_attr and tvar:
                            wrapper_proj_vars[tvar] = proj_attr
        core_action_stmts.append(cdump)
    if wrapper_proj_vars:
        proj_map: dict[str, tuple[str, str]] = dict(proj_vars)
        for v, pattr in wrapper_proj_vars.items():
            v_norm = mapping.get(v, v)
            proj_map[v] = (v_norm, pattr)
        core_assertions = set()
        for s in assert_stmts:
            if isinstance(s, (ast.With, ast.AsyncWith)):
                body_dump = ";".join(dump_stmt(inner) for inner in s.body)
                for item in s.items:
                    core_assertions.add(f"RAISES:{dump_stmt(item.context_expr)}:{body_dump}")
                for inner in s.body:
                    if isinstance(inner, ast.Assert):
                        core_assertions.add(f"ASSERT:{dump_stmt(inner.test, None, proj_map)}")
            elif isinstance(s, ast.Assert):
                core_assertions.add(f"ASSERT:{dump_stmt(s.test, None, proj_map)}")
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
                core_assertions.add(f"ASSERT_CALL:{dump_stmt(s.value, None, proj_map)}")
    return _PyTestDecomp(
        name=name,
        line=fn.lineno,
        owner=owner,
        is_async=isinstance(fn, ast.AsyncFunctionDef),
        decorators=decorators,
        fixture_params=params,
        setup_stmts=tuple(setup_stmts),
        action_stmts=tuple(action_dumps),
        core_action_stmts=tuple(core_action_stmts),
        assertions=frozenset(assertions),
        core_assertions=frozenset(core_assertions),
        uses_wrapper=bool(wrapper_targets),
        wrapper_targets=tuple(wrapper_targets),
    )


def _rewrite_proj_expr(expr: ast.expr, proj_vars: dict[str, tuple[str, str]]) -> ast.expr:
    if isinstance(expr, ast.Name) and expr.id in proj_vars:
        src_var, attr = proj_vars[expr.id]
        return ast.SetComp(
            elt=ast.Attribute(value=ast.Name(id="_it", ctx=ast.Load()), attr=attr, ctx=ast.Load()),
            generators=[ast.comprehension(target=ast.Name(id="_it", ctx=ast.Store()), iter=ast.Name(id=src_var, ctx=ast.Load()), ifs=[], is_async=0)],
        )
    for fld, val in ast.iter_fields(expr):
        if isinstance(val, ast.expr):
            setattr(expr, fld, _rewrite_proj_expr(val, proj_vars))
        elif isinstance(val, list):
            setattr(expr, fld, [_rewrite_proj_expr(x, proj_vars) if isinstance(x, ast.expr) else x for x in val])
    return expr


def _contains_prod_call(stmt: ast.AST, prod_names: set[str]) -> bool:
    for node in ast.walk(stmt):
        if isinstance(node, ast.Call):
            cname = call_name(node)
            if cname in prod_names or cname.split(".", 1)[0] in prod_names:
                return True
    return False


def _cs_is_source_grep(body: str, same_file_helpers: dict[str, str], asserts: list[str]) -> bool:
    reads = bool(CS_FILE_READ.search(body)) or any(
        (hb := same_file_helpers.get(cn)) and CS_FILE_READ.search(hb)
        for cn in set(re.findall(r"\b([A-Z]\w*)\s*\(", body))
    )
    if not reads or CS_DIR_SCAN.search(body):
        return False
    if any((hb := same_file_helpers.get(cn)) and CS_DIR_SCAN.search(hb) for cn in set(re.findall(r"\b([A-Z]\w*)\s*\(", body))):
        return False
    if not asserts or not all(a in CS_GREP_ALLOWED for a in asserts) or not CS_GREP_PROBE.search(body):
        return False
    return not [n for n in re.findall(r"\bnew\s+([A-Z]\w*)", body) if n not in CS_GREP_NEW]


def _cs_is_ui_existence_only(body: str, asserts: list[str]) -> bool:
    if not CS_UI_FIND_CONTROL.search(body):
        return False
    if not asserts or not all(a in CS_UI_ALLOWED for a in asserts) or CS_UI_INTERACT.search(body):
        return False
    for m in re.finditer(r"\bAssert\.(True|False)\s*\(", body):
        if not CS_UI_BOOL_PROBE.search(call_span(body, m.end() - 1)):
            return False
    return True


def csharp_project(path: str) -> str:
    parts = path.split("/")[:-1]
    for i, part in enumerate(parts):
        if part in {"tests", "Tests"} or part.endswith("Tests"):
            return "/".join(parts[: i + 1])
    return "/".join(parts)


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


def check(root: Path, paths: list[str] | None, baseline_path: Path) -> tuple[int, list[Failure]]:
    scoped = paths is not None
    candidates = [p for p in (paths if scoped else discover(root)) if in_scope(p) and (root / p).is_file()]
    counts, first = tally(Scanner(root).scan(candidates))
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
    return len(candidates), failures


def update_baseline(root: Path, allow_new: bool, baseline_path: Path) -> int:
    candidates = discover(root)
    if not candidates:
        raise ToolError("no test files were scanned; refusing to write the baseline")
    counts, _ = tally(Scanner(root).scan(candidates))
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


def report(
    root: Path,
    paths: list[str] | None,
    as_json: bool,
    evidence_paths: list[Path] | None = None,
    evidence_root: str | None = None,
    run_mutations: bool = False,
    mutate_targets: list[str] | None = None,
    mutate_max: int = 20,
    mutate_timeout: float = 10.0,
) -> int:
    candidates = [p for p in (paths or discover(root)) if in_scope(p)]
    found = Scanner(root).scan(candidates)
    evidence_payload: dict[str, Any] | None = None
    if evidence_paths or run_mutations:
        import testaudit_evidence

        ev_list: list[dict[str, Any]] = []
        if evidence_paths:
            ev_list.append(testaudit_evidence.load_evidence(evidence_paths, root=root, evidence_root=evidence_root))
        if run_mutations:
            if not mutate_targets:
                raise ToolError("--run-mutations requires at least one --mutate-target")
            ev_list.append(
                testaudit_evidence.run_scratch_mutations(
                    root,
                    mutate_targets,
                    max_mutants_per_file=mutate_max,
                    timeout_s=mutate_timeout,
                )
            )
        merged = ev_list[0] if len(ev_list) == 1 else testaudit_evidence.merge_evidence(ev_list)
        evidence_payload = testaudit_evidence.attach_evidence(found, merged)
    if as_json:
        if evidence_payload is not None:
            print(json.dumps(evidence_payload, indent=1))
        else:
            print(json.dumps([_finding_dict(f) for f in found], indent=1))
        return 0
    rows = evidence_payload["findings"] if evidence_payload is not None else [_finding_dict(f) for f in found]
    for row in rows:
        ev = row.get("evidence")
        ev_tag = f" [evidence:{ev['state']}]" if isinstance(ev, dict) else ""
        rel_tag = f" (see {row['related_test']})" if row.get("related_test") else ""
        print(f"{row['path']}:{row['line']} {row['test']} [{row['rule']}]{ev_tag} {row['hint']}{rel_tag}")
    by_rule: dict[str, int] = {}
    for finding in found:
        by_rule[finding.rule] = by_rule.get(finding.rule, 0) + 1
    print(f"{CHECK}: scanned {len(candidates)} files, {len(found)} findings " + json.dumps(dict(sorted(by_rule.items()))))
    if evidence_payload is not None:
        print(f"{CHECK}: evidence {evidence_payload['summary']}")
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
    parser.add_argument("--evidence", action="append", type=Path, default=[], help="optional offline mutation report JSON")
    parser.add_argument("--evidence-root", type=str, default=None, help="test root prefix for mapping relative evidence paths")
    parser.add_argument("--run-mutations", action="store_true", help="run allowlisted Python mutations in an isolated scratch copy")
    parser.add_argument("--mutate-target", action="append", default=[], help="target Python source file(s) for --run-mutations")
    parser.add_argument("--mutate-max", type=int, default=20, help="maximum mutants per file for --run-mutations")
    parser.add_argument("--mutate-timeout", type=float, default=10.0, help="per-mutant pytest timeout in seconds")
    args = parser.parse_args(argv)
    if args.update_baseline and args.files:
        parser.error("--update-baseline performs a full scan; do not pass file arguments")
    if (args.check or args.update_baseline) and (args.evidence or args.run_mutations):
        parser.error("--evidence and --run-mutations cannot be combined with --check or --update-baseline")
    if args.mutate_max < 1:
        parser.error("--mutate-max must be >= 1")
    if not args.root.is_dir():
        parser.error("--root must be an existing directory")
    root = args.root.resolve()
    if any(not (root / path).resolve().is_relative_to(root) or Path(path).is_absolute() for path in args.files):
        parser.error("files must be repository-relative paths within --root")
    baseline_path = root / args.baseline
    try:
        if args.update_baseline:
            return update_baseline(root, args.allow_new, baseline_path)
        if not args.check:
            return report(
                root,
                args.files or None,
                args.json,
                evidence_paths=args.evidence or None,
                evidence_root=args.evidence_root,
                run_mutations=args.run_mutations,
                mutate_targets=args.mutate_target or None,
                mutate_max=args.mutate_max,
                mutate_timeout=args.mutate_timeout,
            )
        scanned, failures = check(root, args.files or None, baseline_path)
    except (ToolError, OSError, subprocess.TimeoutExpired, ValueError, KeyError, SyntaxError, AttributeError, TypeError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    if scanned == 0 and not args.files:
        failures = [Failure(".", "scanned zero items; the check cannot prove anything", "check the scan root")]
    for failure in failures:
        location = f"{failure.path}:{failure.line}" if failure.line is not None else failure.path
        print(f"FAIL {CHECK} - {location} {failure.message}\nRemedy: {failure.remedy}")
    print(f"{CHECK}: scanned {scanned}, violations {len(failures)}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
