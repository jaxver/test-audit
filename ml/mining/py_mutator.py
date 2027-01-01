"""Deterministic covered-line Python AST mutator with isolated Docker sandbox.

Strictly read-only with respect to v3/ml/ and v3/repos/:
- Copies each repository lazily into $TEST_AUDIT_WORK_DIR/work/<repo> (default: <tempdir>/test-audit-work/work/<repo>).
- Mounts v3/ml/mut/venv/<repo> strictly read-only (:ro).
- Never mutates v3/ml/mut/work or any primary workspace file.
- Caps Docker container RAM at 1024 MiB, 2 CPUs, 256 PIDs, no network.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from sac_verdict import classify_sac

DEFAULT_V3_ROOT = Path(os.environ.get("TEST_AUDIT_CORPUS_ROOT", "."))
DEFAULT_SCRATCH = Path(os.environ.get("TEST_AUDIT_WORK_DIR", Path(tempfile.gettempdir()) / "test-audit-work"))
DEFAULT_DOCKER_IMAGE = os.environ.get("TEST_AUDIT_DOCKER_IMAGE", "postgres:17")

STAGE_CAP = 16
MIN_MUTANTS = 5
MIN_VB_MUTANTS = 3
MIN_ZERO_KILL_MUTANTS = 2
MIN_BOUNDARY_EQ_VB = 6
MEM_FLOOR_GIB = 4.0

VALUE_BRANCH_OPS = frozenset({
    "return-constant",
    "boolean-flip",
    "relational-flip",
    "negate-condition",
    "remove-not",
    "constant-flip",
})
RETURN_REPLACE_OPS = frozenset({"return-constant"})
MOCK_TOKEN_RE = re.compile(r"\b(mock|MagicMock|AsyncMock|monkeypatch|patch)\b", re.IGNORECASE)

_COMPARE_OP_SWAPS: dict[type[ast.cmpop], type[ast.cmpop]] = {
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

DELETABLE = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Raise, ast.Delete, ast.Expr)


def mem_available_gib() -> float:
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 999.0


def is_production(rel: str) -> bool:
    parts = rel.split("/")
    name = parts[-1]
    return not (
        {"tests", "test", ".venv", "venv"} & set(parts)
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def body_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in node.body:
                end = getattr(stmt, "end_lineno", None) or stmt.lineno
                # Skip pure string literal docstrings
                if (
                    stmt is node.body[0]
                    and isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    continue
                lines.update(range(stmt.lineno, end + 1))
    return lines

def _outside_constant_nodes(tree: ast.AST) -> list[ast.Constant]:
    """Constants in function defaults and class/module Assign/AnnAssign values."""
    out: list[ast.Constant] = []
    seen: set[int] = set()

    def _add_constants(expr: ast.AST | None) -> None:
        if expr is None:
            return
        for child in ast.walk(expr):
            if isinstance(child, ast.Constant) and id(child) not in seen:
                val = child.value
                if isinstance(val, (bool, int, float, str)) or val is None:
                    seen.add(id(child))
                    out.append(child)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for default in list(args.defaults) + [d for d in args.kw_defaults if d is not None]:
                _add_constants(default)
        elif isinstance(node, (ast.Module, ast.ClassDef)):
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    _add_constants(stmt.value)
                elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    _add_constants(stmt.value)
    return out


def outside_method_lines(tree: ast.AST) -> set[int]:
    """Line numbers carrying mutable function-default or class/module constants."""
    return {int(c.lineno) for c in _outside_constant_nodes(tree)}


def or_fallback_indices(tree: ast.AST) -> set[int]:
    """Return ast.walk indices of value-producing `x or default()` fallback expressions.

    Boolean predicates inside `if`/`while`/`assert`/ternary tests, `not (...)`, or
    pure comparison disjunctions (`a == 1 or b == 2`) are excluded so branch predicates
    retain normal mutation priority.
    """
    node_to_idx = {id(n): i for i, n in enumerate(ast.walk(tree))}
    out: set[int] = set()

    def _visit(node: ast.AST, in_bool_ctx: bool) -> None:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            if not in_bool_ctx and not all(
                isinstance(v, (ast.Compare, ast.UnaryOp)) for v in node.values
            ):
                idx = node_to_idx.get(id(node))
                if idx is not None:
                    out.add(idx)
            for v in node.values:
                _visit(v, in_bool_ctx)
            return
        if isinstance(node, ast.BoolOp):
            for v in node.values:
                _visit(v, in_bool_ctx)
            return
        if isinstance(node, (ast.If, ast.While)):
            _visit(node.test, True)
            for stmt in node.body:
                _visit(stmt, False)
            for stmt in node.orelse:
                _visit(stmt, False)
            return
        if isinstance(node, ast.IfExp):
            _visit(node.test, True)
            _visit(node.body, False)
            _visit(node.orelse, False)
            return
        if isinstance(node, ast.Assert):
            _visit(node.test, True)
            if node.msg is not None:
                _visit(node.msg, False)
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            _visit(node.operand, True)
            return
        if isinstance(node, ast.comprehension):
            _visit(node.target, False)
            _visit(node.iter, False)
            for cond in node.ifs:
                _visit(cond, True)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, False)

    _visit(tree, False)
    return out


def candidates(
    tree: ast.AST,
    lines: set[int],
    include_outside_method: bool = False,
) -> list[tuple[int, str, int]]:
    """Return (walk_index, operator, line) for deterministic AST mutants on covered lines."""
    out: list[tuple[int, str, int]] = []
    outside_ids: set[int] = set()
    if include_outside_method:
        outside_ids = {id(c) for c in _outside_constant_nodes(tree)}
    for idx, node in enumerate(ast.walk(tree)):
        line = getattr(node, "lineno", None)
        if line not in lines:
            continue
        if id(node) in outside_ids and isinstance(node, ast.Constant):
            out.append((idx, "constant-flip", int(line)))
            continue
        if isinstance(node, ast.Compare) and node.ops and type(node.ops[0]) in _COMPARE_OP_SWAPS:
            out.append((idx, "relational-flip", line))
        if isinstance(node, ast.BoolOp):
            out.append((idx, "boolean-flip", line))
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            out.append((idx, "negate-condition", line))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            out.append((idx, "remove-not", line))
        if isinstance(node, ast.Return) and node.value is not None:
            if not (isinstance(node.value, ast.Constant) and node.value.value is None):
                out.append((idx, "return-constant", line))
        if isinstance(node, DELETABLE) and not (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        ):
            out.append((idx, "delete-statement", line))
    return out


def apply_mutant(tree: ast.AST, idx: int, op: str) -> tuple[str, str, str]:
    """Apply mutation operator at walk index; return (mutated_src, before, after)."""
    new = copy.deepcopy(tree)
    node = list(ast.walk(new))[idx]
    before = ast.unparse(node).split("\n")[0][:160]
    if op == "relational-flip":
        node.ops[0] = _COMPARE_OP_SWAPS[type(node.ops[0])]()  # type: ignore[attr-defined]
    elif op == "boolean-flip":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()  # type: ignore[attr-defined]
    elif op == "negate-condition":
        node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)  # type: ignore[attr-defined]
    elif op == "constant-flip":
        if not isinstance(node, ast.Constant):
            raise RuntimeError("constant-flip target is not a Constant")
        val = node.value
        if isinstance(val, bool):
            node.value = not val
        elif isinstance(val, float):
            node.value = 0.0 if val != 0 else 1.0
        elif isinstance(val, int):
            node.value = 0 if val != 0 else 1
        elif isinstance(val, str):
            node.value = "" if val else "__mutated__"
        elif val is None:
            node.value = 0
        else:
            node.value = None
    elif op == "return-constant":
        val = node.value  # type: ignore[attr-defined]
        if isinstance(val, ast.Constant) and isinstance(val.value, bool):
            node.value = ast.Constant(value=not val.value)  # type: ignore[attr-defined]
        elif (
            isinstance(val, ast.Constant)
            and isinstance(val.value, (int, float))
            and not isinstance(val.value, bool)
        ):
            node.value = ast.Constant(value=0 if val.value != 0 else 1)  # type: ignore[attr-defined]
        else:
            node.value = ast.Constant(value=None)  # type: ignore[attr-defined]
    else:
        replacement: ast.AST = node.operand if op == "remove-not" else ast.Pass()  # type: ignore[attr-defined]
        replaced = False
        for parent in ast.walk(new):
            for field, value in ast.iter_fields(parent):
                if value is node:
                    setattr(parent, field, replacement)
                    replaced = True
                elif isinstance(value, list) and node in value:
                    value[value.index(node)] = replacement
                    replaced = True
        if not replaced:
            raise RuntimeError(f"Failed to replace AST node for op={op}")
        node = replacement
    ast.fix_missing_locations(new)
    return ast.unparse(new), before, ast.unparse(node).split("\n")[0][:160]

def clean_pycache(work: Path) -> None:
    for cache in work.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def ensure_work_copy(repo: str, v3_root: Path, scratch: Path, *, worker_id: int = 0) -> Path:
    work_root = scratch / (f"work_w{worker_id}" if worker_id > 0 else "work")
    work = work_root / repo
    marker = work / ".mining_ready"
    if marker.is_file():
        return work
    src = v3_root / "repos" / repo
    if not src.is_dir():
        raise FileNotFoundError(f"Repository source missing: {src}")
    if work.exists():
        shutil.rmtree(work)
    work.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-a", str(src), str(work)], check=True)
    marker.write_text("ok\n", encoding="utf-8")
    return work


def _active_subdir(
    repo: str,
    file_path: str,
    repo_subdirs: dict[str, str] | None = None,
) -> str | None:
    subdir = (repo_subdirs or {}).get(repo)
    if not subdir:
        return None
    clean = subdir.strip("/")
    if file_path.startswith(clean + "/"):
        return clean
    return None


def pytest_nodeid(
    repo: str,
    file_path: str,
    test_id: str,
    repo_subdirs: dict[str, str] | None = None,
) -> str:
    test = file_path
    subdir = _active_subdir(repo, file_path, repo_subdirs)
    if subdir:
        test = test.removeprefix(subdir + "/")
    return f"{test}::{test_id}"


IMAGE_PY_VENV = Path("/opt/pyminer-venv")
_TB_FRAME_RE = re.compile(r"^([^\s:]+\.py):(\d+): in ", re.MULTILINE)
_TEST_FILE_NAME_RE = re.compile(r"(^|/)(test_[^/]*|[^/]*_test|conftest)\.py$", re.IGNORECASE)


def _is_image_python(venv: Path, use_image_python: bool) -> bool:
    return use_image_python or venv == IMAGE_PY_VENV


def sandbox_run(
    repo: str,
    test_file: str,
    argv: list[str],
    out: Path,
    work: Path,
    venv: Path,
    *,
    timeout_sec: int = 90,
    mem_mb: int = 1024,
    cpus: int = 2,
    repo_subdirs: dict[str, str] | None = None,
    extra_ro_mounts: dict[str, list[str]] | None = None,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    use_image_python: bool = False,
) -> subprocess.CompletedProcess[str]:
    in_image = _is_image_python(venv, use_image_python)
    subdir = _active_subdir(repo, test_file, repo_subdirs)
    cwd = work / subdir if subdir else work
    # Put mutated work tree src/root strictly FIRST on PYTHONPATH to override editable .pth entries
    paths = [cwd / "src", cwd, work / "src", work]
    parent = (work / test_file).parent
    while parent != work and work in parent.parents:
        paths += [parent / "src", parent]
        parent = parent.parent
    dedup_paths: list[str] = []
    seen_p: set[str] = set()
    for p in paths:
        ps = str(p)
        if p.is_dir() and ps not in seen_p:
            seen_p.add(ps)
            dedup_paths.append(ps)
    env = {
        "HOME": "/tmp/home",
        "PATH": f"{venv}/bin:/usr/bin",
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "COVERAGE_CORE": "ctrace",
        "PYTHONPATH": ":".join(dedup_paths),
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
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
        f"{mem_mb}m",
        "--memory-swap",
        f"{mem_mb}m",
        "--pids-limit",
        "256",
        "--cpus",
        str(cpus),
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        "-w",
        str(cwd),
        "--entrypoint",
        "/usr/bin/timeout",
    ]
    if not in_image:
        cmd += [
            "-v",
            "/usr:/usr:ro",
            "-v",
            "/etc/passwd:/etc/passwd:ro",
            "-v",
            "/etc/alternatives:/etc/alternatives:ro",
            "-v",
            f"{venv}:{venv}:ro",
        ]
    cmd += [
        "-v",
        f"{work}:{work}",
        "-v",
        f"{out}:/out",
    ]
    for mount_path in (extra_ro_mounts or {}).get(repo, []):
        mp = Path(mount_path)
        if mp.exists():
            cmd += ["-v", f"{mp}:{mp}:ro"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    return subprocess.run(
        [*cmd, docker_image, "-k", "5", str(timeout_sec), *argv],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout_sec + 30,
    )


def test_argv(
    repo: str,
    file_path: str,
    test_id: str,
    python_bin: str,
    extra: tuple[str, ...] = (),
    repo_subdirs: dict[str, str] | None = None,
) -> list[str]:
    return [
        python_bin,
        *extra,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "-p",
        "no:cov",
        "-p",
        "no:cacheprovider",
        "-q",
        "-x",
        "-rfE",
        "--tb=short",
        "--no-header",
        pytest_nodeid(repo, file_path, test_id, repo_subdirs=repo_subdirs),
    ]


def _is_test_frame(frame_path: str, test_file: str) -> bool:
    norm = frame_path.replace("\\", "/")
    norm_t = test_file.replace("\\", "/")
    if norm_t and (norm == norm_t or norm.endswith("/" + norm_t) or norm_t.endswith("/" + norm) or Path(norm).name == Path(norm_t).name):
        return True
    return _TEST_FILE_NAME_RE.search(norm) is not None


def _classify_raw(returncode: int, stdout: str, stderr: str, test_file: str = "") -> str:
    text = stdout + stderr
    if returncode == 0:
        return "survived"
    if returncode in (124, 137):
        return "caught-crash"
    if returncode != 1:
        return "invalid"
    if any(mark in text for mark in ("AssertionError", "\nE   assert", "Failed: DID NOT", "DID NOT RAISE", "assertRaises", "pytest.raises")):
        return "caught-assert"
    # Check final traceback frame before the `E   ` exception line:
    # if the exception fired on the test file's own expression/assertion line, classify as oracle kill (A).
    err_pos = text.find("\nE   ")
    tb_slice = text[:err_pos] if err_pos != -1 else text
    frames = _TB_FRAME_RE.findall(tb_slice)
    if frames:
        last_file = frames[-1][0]
        if _is_test_frame(last_file, test_file):
            return "caught-assert"
    return "caught-crash"


def classify_outcome(proc: subprocess.CompletedProcess[str], test_file: str = "") -> str:
    return _classify_raw(proc.returncode, proc.stdout, proc.stderr, test_file=test_file)


_BATCH_DRIVER_SCRIPT = r"""
import json
import os
import pathlib
import subprocess
import sys

manifest = json.loads(pathlib.Path("/out/mutants.json").read_text(encoding="utf-8"))
pytest_argv = manifest["pytest_argv"]
timeout_sec = int(manifest["timeout_sec"])
work = pathlib.Path(manifest["work_dir"])

def unlink_pyc(target: pathlib.Path) -> None:
    cache_dir = target.parent / "__pycache__"
    if not cache_dir.is_dir():
        return
    stem = target.stem
    for pyc in cache_dir.glob(f"{stem}.*.pyc"):
        try:
            pyc.unlink()
        except OSError:
            pass

def run_once():
    try:
        p = subprocess.run(pytest_argv, capture_output=True, text=True, errors="replace", timeout=timeout_sec)
        return p.returncode, p.stdout[-4000:], p.stderr[-2000:], False
    except subprocess.TimeoutExpired:
        return 124, "", "timeout", True

reprint_failed = []
results = []
for f_entry in manifest["files"]:
    rel = f_entry["file"]
    target = work / rel
    orig = target.read_bytes()
    reprint_path = pathlib.Path(f_entry["reprint_path"])
    try:
        target.write_bytes(reprint_path.read_bytes())
        unlink_pyc(target)
        rc, out, err, to = run_once()
        if rc != 0 or to:
            reprint_failed.append(rel)
            continue
        for m in f_entry["mutants"]:
            m_path = pathlib.Path(m["src_path"])
            try:
                target.write_bytes(m_path.read_bytes())
                unlink_pyc(target)
                mrc, mout, merr, mto = run_once()
                results.append({"id": m["id"], "rc": mrc, "stdout": mout, "stderr": merr, "timeout": mto})
            finally:
                target.write_bytes(orig)
                unlink_pyc(target)
    finally:
        target.write_bytes(orig)
        unlink_pyc(target)

pathlib.Path("/out/results.json").write_text(
    json.dumps({"reprint_failed": reprint_failed, "results": results}),
    encoding="utf-8",
)
"""


def venv_is_ready(venv: Path, venv_override: Path | None, in_image: bool) -> bool:
    """Explicit venv_override only needs bin/python; cached v3_root venvs need .ready."""
    if in_image:
        return True
    if venv_override is not None:
        return (venv / "bin/python").is_file()
    return (venv / ".ready").is_file()


def run_batch_mutants(
    repo: str,
    file_path: str,
    test_id: str,
    work: Path,
    venv: Path,
    out: Path,
    file_batches: list[dict[str, Any]],
    *,
    timeout_sec: int = 90,
    repo_subdirs: dict[str, str] | None = None,
    extra_ro_mounts: dict[str, list[str]] | None = None,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    use_image_python: bool = False,
) -> tuple[dict[int, str], set[str]]:
    """Run all mutants (plus per-file reprint controls) inside ONE offline Docker container.

    Returns ({mutant_id: outcome}, reprint_failed_files).
    """
    python_bin = str(venv / "bin/python")
    driver_path = out / "_batch_driver.py"
    driver_path.write_text(_BATCH_DRIVER_SCRIPT, encoding="utf-8")

    backups: dict[Path, bytes] = {}
    manifest_files: list[dict[str, Any]] = []
    total_runs = 0
    for fidx, fb in enumerate(file_batches):
        rel = fb["file"]
        target = work / rel
        backups[target] = target.read_bytes()
        rep_path = out / f"rep_{fidx}.py"
        rep_path.write_text(fb["reprint_src"], encoding="utf-8")
        m_entries = []
        for m in fb["mutants"]:
            mp = out / f"mut_{m['id']}.py"
            mp.write_text(m["source"], encoding="utf-8")
            m_entries.append({"id": m["id"], "src_path": f"/out/mut_{m['id']}.py"})
            total_runs += 1
        total_runs += 1  # reprint control
        manifest_files.append({
            "file": rel,
            "reprint_path": f"/out/rep_{fidx}.py",
            "mutants": m_entries,
        })

    manifest = {
        "work_dir": str(work),
        "timeout_sec": timeout_sec,
        "pytest_argv": test_argv(repo, file_path, test_id, python_bin, repo_subdirs=repo_subdirs),
        "files": manifest_files,
    }
    (out / "mutants.json").write_text(json.dumps(manifest), encoding="utf-8")
    batch_timeout = min(1200, max(timeout_sec + 30, timeout_sec * max(1, total_runs) + 60))

    try:
        sandbox_run(
            repo,
            file_path,
            [python_bin, "/out/_batch_driver.py"],
            out,
            work,
            venv,
            timeout_sec=batch_timeout,
            repo_subdirs=repo_subdirs,
            extra_ro_mounts=extra_ro_mounts,
            docker_image=docker_image,
            use_image_python=use_image_python,
        )
    finally:
        for target, orig in backups.items():
            try:
                target.write_bytes(orig)
            except OSError:
                pass

    res_path = out / "results.json"
    if not res_path.is_file():
        return {}, {fb["file"] for fb in file_batches}
    data = json.loads(res_path.read_text(encoding="utf-8"))
    outcomes: dict[int, str] = {}
    for item in data.get("results") or []:
        if item.get("timeout"):
            outcomes[int(item["id"])] = "caught-crash"
        else:
            outcomes[int(item["id"])] = _classify_raw(
                int(item.get("rc", 2)),
                str(item.get("stdout", "")),
                str(item.get("stderr", "")),
                test_file=file_path,
            )
    return outcomes, set(data.get("reprint_failed") or [])


def has_mock_evidence(rec: dict[str, Any] | None) -> bool:
    if not rec:
        return False
    if int((rec.get("static_signals") or {}).get("mock_setups", 0)) >= 1:
        return True
    blob = rec.get("test_code_normalized", "") + "\n" + "\n".join(rec.get("inlined_helpers") or [])
    return MOCK_TOKEN_RE.search(blob) is not None


def classify_case_verdict(
    summary: dict[str, Any],
    rec: dict[str, Any] | None = None,
) -> tuple[str | None, str, dict[str, Any]]:
    """Return (label_or_None, reason, stats) with mock-bypass and value/branch guards."""
    empty_stats: dict[str, Any] = {
        "valid": 0,
        "total_kills": 0,
        "caught_assert": 0,
        "caught_crash": 0,
        "survived": 0,
        "invalid": 0,
        "vb_valid": 0,
        "vb_kills": 0,
        "vb_assert_kills": 0,
        "vb_kill_rate": None,
        "ret_valid": 0,
        "ret_survived": 0,
        "del_valid": 0,
        "del_kills": 0,
        "kill_rate": None,
        "strict_ok": False,
        "all_mutant_outcomes": [],
    }
    if not summary.get("runnable"):
        return None, "not_runnable", empty_stats

    mutants = summary.get("mutants") or []
    valid = [m for m in mutants if m["outcome"] != "invalid"]
    vb = [m for m in valid if m.get("op") in VALUE_BRANCH_OPS]
    ret_m = [m for m in valid if m.get("op") in RETURN_REPLACE_OPS]
    del_m = [m for m in valid if m.get("op") not in VALUE_BRANCH_OPS]

    caught_assert = sum(m["outcome"] == "caught-assert" for m in valid)
    caught_crash = sum(m["outcome"] == "caught-crash" for m in valid)
    total_kills = caught_assert + caught_crash
    survived = sum(m["outcome"] == "survived" for m in valid)

    vb_survived = sum(m["outcome"] == "survived" for m in vb)
    vb_kills = sum(m["outcome"] in ("caught-assert", "caught-crash") for m in vb)
    vb_assert_kills = sum(m["outcome"] == "caught-assert" for m in vb)
    ret_survived = sum(m["outcome"] == "survived" for m in ret_m)
    del_kills = sum(m["outcome"] in ("caught-assert", "caught-crash") for m in del_m)
    del_assert_kills = sum(m["outcome"] == "caught-assert" for m in del_m)
    surviving_diffs = [
        {"file": m.get("file"), "line": m.get("line"), "op": m.get("op"), "before": m.get("before"), "after": m.get("after")}
        for m in vb
        if m["outcome"] == "survived"
    ][:4]
    outcome_verdicts = {"survived": "SURVIVED", "caught-assert": "ASSERT_KILL", "caught-crash": "CRASH_KILL"}
    all_mutant_outcomes = [
        {
            "file": str(m.get("file") or ""),
            "line": m.get("line"),
            "op": str(m.get("op") or ""),
            "before": str(m.get("before") or "")[:500],
            "after": str(m.get("after") or "")[:500],
            "verdict": outcome_verdicts[m["outcome"]],
        }
        for m in vb
        if m.get("outcome") in outcome_verdicts
    ]

    stats: dict[str, Any] = {
        "valid": len(valid),
        "total_kills": total_kills,
        "caught_assert": caught_assert,
        "caught_crash": caught_crash,
        "survived": survived,
        "invalid": len(mutants) - len(valid),
        "vb_valid": len(vb),
        "vb_kills": vb_kills,
        "vb_assert_kills": vb_assert_kills,
        "vb_kill_rate": round(vb_kills / len(vb), 4) if vb else None,
        "ret_valid": len(ret_m),
        "ret_survived": ret_survived,
        "del_valid": len(del_m),
        "del_kills": del_kills,
        "del_assert_kills": del_assert_kills,
        "kill_rate": round(total_kills / len(valid), 4) if valid else None,
        "strict_ok": len(vb) >= 1 and vb_assert_kills == len(vb),
        "S": vb_survived,
        "A": vb_assert_kills,
        "C": caught_crash,
        "surviving_diffs": surviving_diffs,
        "all_mutant_outcomes": all_mutant_outcomes,
    }

    if summary.get("unresolved_sut"):
        return None, "unresolved_sut", stats

    if summary.get("mock_bypass"):
        if has_mock_evidence(rec):
            return "DEFECT", "MOCK_BYPASS_DEFECT", stats
        return None, "sut_unreached_no_mocks", stats

    if summary.get("zero_sut"):
        if has_mock_evidence(rec):
            return "DEFECT", "MOCK_BYPASS_DEFECT", stats
        return None, "sut_unreached_no_mocks", stats

    # Guard against import/collection-time crash masking (exit code 2 -> invalid)
    if total_kills == 0 and (stats["invalid"] >= 5 or stats["invalid"] > stats["valid"]):
        return None, f"high_invalid_mutant_rate_inv={stats['invalid']}_valid={stats['valid']}", stats

    label, reason, sac_stats = classify_sac(
        s=vb_survived,
        a=vb_assert_kills,
        c=stats["C"],
        invalid=stats["invalid"],
        valid_behavioral=len(vb),
        ret_valid=len(ret_m),
        ret_survived=ret_survived,
        del_assert_kills=del_assert_kills,
        surviving_diffs=surviving_diffs,
        rec=rec,
        test_selector=str((rec or {}).get("test_selector") or summary.get("case") or ""),
    )
    stats.update({"assert_kill_rate": sac_stats.get("assert_kill_rate"), "valid_behavioral": len(vb)})
    return label, reason, stats


def extract_all_executed_lines(
    cov_json: Path,
    work: Path,
    subdir: str | None = None,
    *,
    non_production_only: bool = False,
) -> dict[str, set[int]]:
    """Return rel_path -> raw executed lines for all in-work files from coverage json."""
    out: dict[str, set[int]] = {}
    if not cov_json.is_file():
        return out
    try:
        files = json.loads(cov_json.read_text(encoding="utf-8")).get("files") or {}
    except (OSError, json.JSONDecodeError):
        return out
    work_resolved = work.resolve()
    for name, info in files.items():
        path = Path(name)
        if not path.is_absolute():
            path = (work / subdir / name) if subdir else (work / name)
        resolved = path.resolve()
        if work_resolved not in resolved.parents:
            continue
        rel = str(resolved.relative_to(work_resolved))
        if non_production_only and is_production(rel):
            continue
        lines = {int(x) for x in (info.get("executed_lines") or [])}
        if lines:
            out[rel] = lines
    return out


def run_baseline(
    repo: str,
    file_path: str,
    test_id: str,
    work: Path,
    venv: Path,
    out: Path,
    *,
    timeout_sec: int = 90,
    repo_subdirs: dict[str, str] | None = None,
    extra_ro_mounts: dict[str, list[str]] | None = None,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    use_image_python: bool = False,
    extra_executed: dict[str, set[int]] | None = None,
) -> tuple[bool, dict[str, set[int]], str, int]:
    python_bin = str(venv / "bin/python")
    (out / "rc").write_text(
        f"[run]\npatch = subprocess\nparallel = true\ndata_file = /out/cov\ninclude = {work}/*\n",
        encoding="utf-8",
    )
    proc = sandbox_run(
        repo,
        file_path,
        test_argv(repo, file_path, test_id, python_bin, ("-m", "coverage", "run", "--rcfile=/out/rc"), repo_subdirs=repo_subdirs),
        out,
        work,
        venv,
        timeout_sec=timeout_sec,
        repo_subdirs=repo_subdirs,
        extra_ro_mounts=extra_ro_mounts,
        docker_image=docker_image,
        use_image_python=use_image_python,
    )
    passed = proc.returncode == 0 and " passed" in proc.stdout
    executed: dict[str, set[int]] = {}
    external_work_hits = 0
    if not passed:
        return False, executed, (proc.stdout + proc.stderr)[-600:], external_work_hits

    for step in (["combine"], ["json", "-o", "/out/cov.json"]):
        sandbox_run(
            repo,
            file_path,
            [python_bin, "-m", "coverage", step[0], "--rcfile=/out/rc", "-q", *step[1:]],
            out,
            work,
            venv,
            timeout_sec=45,
            repo_subdirs=repo_subdirs,
            extra_ro_mounts=extra_ro_mounts,
            docker_image=docker_image,
            use_image_python=use_image_python,
        )

    cov_json = out / "cov.json"
    work_resolved = work.resolve()
    subdir = _active_subdir(repo, file_path, repo_subdirs)
    if cov_json.is_file():
        files = json.loads(cov_json.read_text(encoding="utf-8")).get("files") or {}
        for name, info in files.items():
            path = Path(name)
            if not path.is_absolute():
                path = (work / subdir / name) if subdir else (work / name)
            resolved = path.resolve()
            if work_resolved not in resolved.parents:
                external_work_hits += 1
                continue
            rel = str(resolved.relative_to(work_resolved))
            if not is_production(rel) or not resolved.is_file():
                continue
            try:
                tree = ast.parse(resolved.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            lines = set(info.get("executed_lines") or []) & body_lines(tree)
            if lines:
                executed[rel] = lines
    if extra_executed is not None:
        extra_executed.update(
            extract_all_executed_lines(cov_json, work, subdir, non_production_only=True)
        )
    return True, executed, (proc.stdout + proc.stderr)[-600:], external_work_hits


def run_case(
    rec: dict[str, Any],
    *,
    v3_root: Path = DEFAULT_V3_ROOT,
    scratch: Path = DEFAULT_SCRATCH,
    timeout_sec: int = 90,
    stage_cap: int = STAGE_CAP,
    repo_subdirs: dict[str, str] | None = None,
    extra_ro_mounts: dict[str, list[str]] | None = None,
    worker_id: int = 0,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    venv_override: Path | None = None,
    work_dir_override: Path | None = None,
    batch_mode: bool = True,
    use_image_python: bool = False,
    include_outside_method: bool = False,
) -> dict[str, Any]:
    """Run baseline coverage + deterministic AST mutation probe for a single test record."""
    avail = mem_available_gib()
    if avail < MEM_FLOOR_GIB:
        raise MemoryError(f"Host MemAvailable={avail:.2f} GiB below safety floor {MEM_FLOOR_GIB:.2f} GiB")

    repo = rec["repo_id"]
    file_path = rec["file_path"]
    test_id = rec["test_id"]
    selector = rec["test_selector"]
    venv = venv_override if venv_override is not None else (v3_root / "ml/mut/venv" / repo)
    in_image = _is_image_python(venv, use_image_python)
    if not venv_is_ready(venv, venv_override, in_image):
        return {"case": f"{repo}::{selector}", "runnable": False, "mutants": [], "tail": "venv not ready"}

    work = work_dir_override if work_dir_override is not None else ensure_work_copy(repo, v3_root, scratch, worker_id=worker_id)
    python_bin = str(venv / "bin/python")
    clean_pycache(work)

    with tempfile.TemporaryDirectory(prefix="pymut_") as tmp:
        out = Path(tmp)
        extra_executed: dict[str, set[int]] = {}
        try:
            passed, executed, tail, external_work_hits = run_baseline(
                repo,
                file_path,
                test_id,
                work,
                venv,
                out,
                timeout_sec=timeout_sec,
                repo_subdirs=repo_subdirs,
                extra_ro_mounts=extra_ro_mounts,
                docker_image=docker_image,
                use_image_python=in_image,
                extra_executed=extra_executed,
            )
        except subprocess.TimeoutExpired:
            return {"case": f"{repo}::{selector}", "runnable": False, "mutants": [], "tail": "baseline timeout"}

        summary: dict[str, Any] = {
            "case": f"{repo}::{selector}",
            "runnable": passed,
            "mutants": [],
            "executed_files": sorted(executed),
            "executed_line_count": sum(len(v) for v in executed.values()),
            "extra_executed_files": sorted(extra_executed),
            "extra_executed_line_count": sum(len(v) for v in extra_executed.values()),
            "external_work_hits": external_work_hits,
        }
        if not passed:
            summary["tail"] = tail
            return summary

        # Include both resolved_sut and 1-hop resolved_sut_callees; never fall back to unrelated stage="other" files
        sut_spans: dict[str, set[int]] = {}
        for s in list(rec.get("resolved_sut") or []) + list(rec.get("resolved_sut_callees") or []):
            sp = s.get("line_span")
            if s.get("path") and sp and len(sp) == 2:
                sut_spans.setdefault(s["path"], set()).update(range(int(sp[0]), int(sp[1]) + 1))

        if not sut_spans:
            summary.update(zero_sut=False, mock_bypass=not executed, sut_resolved=False, unresolved_sut=True)
            summary["reprint_failed"] = []
            return summary

        sut_hit = {f: lines & sut_spans.get(f, set()) for f, lines in executed.items()}
        sut_hit = {f: lines for f, lines in sut_hit.items() if lines}
        mock_bypass = not executed
        summary.update(
            zero_sut=not sut_hit,
            mock_bypass=mock_bypass,
            sut_resolved=True,
            unresolved_sut=False,
        )
        if mock_bypass or not sut_hit:
            summary["reprint_failed"] = []
            return summary

        rng = random.Random(f"{repo}::{selector}")
        unreadable: dict[str, bool] = {}

        def _prepare_stage_batches(stage: str, pool: dict[str, set[int]], start_id: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
            trees: dict[str, ast.AST] = {}
            for f in sorted(pool):
                try:
                    trees[f] = ast.parse((work / f).read_text(encoding="utf-8", errors="replace"))
                except SyntaxError:
                    continue
            every = [(f, *c) for f, tree in trees.items() for c in candidates(tree, pool[f], include_outside_method=include_outside_method)]
            vb_cands = [c for c in every if c[2] in VALUE_BRANCH_OPS]
            del_cands = [c for c in every if c[2] not in VALUE_BRANCH_OPS]
            picked = rng.sample(vb_cands, min(stage_cap, len(vb_cands)))
            if len(picked) < stage_cap and del_cands:
                picked.extend(rng.sample(del_cands, min(stage_cap - len(picked), len(del_cands))))

            by_file: dict[str, list[dict[str, Any]]] = {}
            metas: list[dict[str, Any]] = []
            mid = start_id
            for f, idx, op, line in picked:
                try:
                    source, before, after = apply_mutant(trees[f], idx, op)
                except Exception:
                    metas.append({
                        "id": mid,
                        "stage": stage,
                        "file": f,
                        "line": line,
                        "op": op,
                        "before": "",
                        "after": "",
                        "outcome": "invalid",
                    })
                    mid += 1
                    continue
                meta = {
                    "id": mid,
                    "stage": stage,
                    "file": f,
                    "line": line,
                    "op": op,
                    "before": before,
                    "after": after,
                    "source": source,
                }
                by_file.setdefault(f, []).append(meta)
                metas.append(meta)
                mid += 1

            batches = [
                {"file": f, "reprint_src": ast.unparse(trees[f]), "mutants": ms}
                for f, ms in by_file.items()
            ]
            return batches, metas, mid

        next_id = 0
        for stage, pool in (("sut", sut_hit),):
            batches, metas, next_id = _prepare_stage_batches(stage, pool, next_id)
            if not metas:
                continue

            if batch_mode and batches:
                batch_out = out / f"batch_{stage}"
                batch_out.mkdir(parents=True, exist_ok=True)
                try:
                    outcomes_map, bad_files = run_batch_mutants(
                        repo,
                        file_path,
                        test_id,
                        work,
                        venv,
                        batch_out,
                        batches,
                        timeout_sec=timeout_sec,
                        repo_subdirs=repo_subdirs,
                        extra_ro_mounts=extra_ro_mounts,
                        docker_image=docker_image,
                        use_image_python=in_image,
                    )
                except subprocess.TimeoutExpired:
                    outcomes_map, bad_files = {}, set()
                for bf in bad_files:
                    unreadable[bf] = True
                for meta in metas:
                    if "outcome" in meta:
                        summary["mutants"].append({k: v for k, v in meta.items() if k not in ("id", "source")})
                        continue
                    if meta["file"] in bad_files:
                        continue
                    res = outcomes_map.get(meta["id"], "invalid")
                    summary["mutants"].append({
                        "stage": meta["stage"],
                        "file": meta["file"],
                        "line": meta["line"],
                        "op": meta["op"],
                        "before": meta["before"],
                        "after": meta["after"],
                        "outcome": res,
                    })
            else:
                for meta in metas:
                    if "outcome" in meta:
                        summary["mutants"].append({k: v for k, v in meta.items() if k not in ("id", "source")})
                        continue
                    f = meta["file"]
                    target = work / f
                    original = target.read_bytes()
                    try:
                        if f not in unreadable:
                            rep_src = next(b["reprint_src"] for b in batches if b["file"] == f)
                            target.write_text(rep_src, encoding="utf-8")
                            clean_pycache(work)
                            ctrl = sandbox_run(
                                repo,
                                file_path,
                                test_argv(repo, file_path, test_id, python_bin, repo_subdirs=repo_subdirs),
                                out,
                                work,
                                venv,
                                timeout_sec=timeout_sec,
                                repo_subdirs=repo_subdirs,
                                extra_ro_mounts=extra_ro_mounts,
                                docker_image=docker_image,
                                use_image_python=in_image,
                            )
                            unreadable[f] = classify_outcome(ctrl, test_file=file_path) != "survived"
                        if unreadable[f]:
                            continue
                        target.write_text(meta["source"], encoding="utf-8")
                        clean_pycache(work)
                        proc = sandbox_run(
                            repo,
                            file_path,
                            test_argv(repo, file_path, test_id, python_bin, repo_subdirs=repo_subdirs),
                            out,
                            work,
                            venv,
                            timeout_sec=timeout_sec,
                            repo_subdirs=repo_subdirs,
                            extra_ro_mounts=extra_ro_mounts,
                            docker_image=docker_image,
                            use_image_python=in_image,
                        )
                        result = classify_outcome(proc, test_file=file_path)
                    except subprocess.TimeoutExpired:
                        result = "caught-crash"
                    except Exception:
                        result = "invalid"
                    finally:
                        target.write_bytes(original)
                    summary["mutants"].append({
                        "stage": meta["stage"],
                        "file": f,
                        "line": meta["line"],
                        "op": meta["op"],
                        "before": meta["before"],
                        "after": meta["after"],
                        "outcome": result,
                    })
        summary["reprint_failed"] = sorted(f for f, bad in unreadable.items() if bad)
        return summary
