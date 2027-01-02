"""End-to-end Stage 3 verification tests for ml/verify_top_k.py."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFY_SCRIPT = REPO_ROOT / "ml" / "verify_top_k.py"


def _tree_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_python_verify_top_k_proves_smoke_and_passes_strong(tmp_path: Path) -> None:
    src = tmp_path / "calc.py"
    src.write_text(
        "def discount(price: int) -> int:\n"
        "    if price > 100:\n"
        "        return price - 10\n"
        "    return price\n",
        encoding="utf-8",
    )
    test_file = tmp_path / "test_calc.py"
    test_file.write_text(
        "from calc import discount\n\n"
        "def test_smoke():\n"
        "    discount(120)\n"
        "    assert True\n\n"
        "def test_strong():\n"
        "    assert discount(120) == 110\n"
        "    assert discount(100) == 100\n"
        "    assert discount(50) == 50\n",
        encoding="utf-8",
    )
    before = _tree_hashes(tmp_path)
    records = [
        {
            "language": "python",
            "file_path": "test_calc.py",
            "test_id": "test_smoke",
            "test_selector": "test_calc.py::test_smoke",
            "span": [3, 5],
            "sut_file_path": "calc.py",
            "sut_line_span": [1, 4],
            "defect_probability": 0.9,
            "tier": "audit",
        },
        {
            "language": "python",
            "file_path": "test_calc.py",
            "test_id": "test_strong",
            "test_selector": "test_calc.py::test_strong",
            "span": [7, 10],
            "sut_file_path": "calc.py",
            "sut_line_span": [1, 4],
            "defect_probability": 0.1,
            "tier": "ok",
        },
    ]
    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--root", str(tmp_path), "--top-k", "2", "--max-mutants", "5", "--timeout", "30"],
        input="\n".join(json.dumps(r) for r in records) + "\n",
        env={**os.environ, "TEST_AUDIT_SITE_BUNDLE": "none"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    data = json.loads(proc.stdout)
    assert data["skipped"] == [], data["skipped"]
    assert len(data["verified"]) == 2
    by_id = {v["test_id"]: v for v in data["verified"]}
    assert by_id["test_smoke"]["verdict"] == "verified_defect", by_id["test_smoke"]
    assert by_id["test_smoke"]["verdict_reason"] == "VACUOUS_ZERO_KILL"
    assert by_id["test_smoke"]["sac_counts"]["A"] == 0
    assert by_id["test_smoke"]["sac_counts"]["S"] >= 2
    assert len(by_id["test_smoke"]["surviving_diffs"]) >= 2
    for diff in by_id["test_smoke"]["surviving_diffs"]:
        assert diff["file"] and diff["line"] > 0 and diff["op"] and diff["before"] and diff["after"]
    assert by_id["test_strong"]["verdict"] == "verified_ok", by_id["test_strong"]
    assert by_id["test_strong"]["sac_counts"]["A"] >= 1
    assert by_id["test_strong"]["verdict_reason"] == "FAST_ASSERT_KILL"
    assert by_id["test_strong"]["early_exit"] is True
    assert by_id["test_strong"]["mutants_run"] == 1
    assert by_id["test_smoke"]["early_exit"] is False
    # Live working tree must be completely untouched
    assert _tree_hashes(tmp_path) == before


def test_ts_missing_stryker_skips_gracefully(tmp_path: Path) -> None:
    (tmp_path / "sum.ts").write_text("export function sum(a: number, b: number) { return a + b; }\n", encoding="utf-8")
    (tmp_path / "sum.test.ts").write_text("import { sum } from './sum';\n", encoding="utf-8")
    rec = {
        "language": "typescript",
        "file_path": "sum.test.ts",
        "test_id": "sum adds",
        "test_selector": "sum adds",
        "span": [1, 1],
        "sut_file_path": "sum.ts",
        "sut_line_span": [1, 1],
    }
    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--root", str(tmp_path), "--top-k", "1"],
        input=json.dumps(rec) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    data = json.loads(proc.stdout)
    assert data["verified"] == []
    assert data["skipped"] and data["skipped"][0]["reason"] == "missing_tool:stryker"


def _write_branchy_repo(tmp_path: Path) -> tuple[Path, Path]:
    code = (
        "def classify(score: int) -> int:\n"
        "    if score > 90:\n"
        "        return 4\n"
        "    if score > 80:\n"
        "        return 3\n"
        "    if score > 70:\n"
        "        return 2\n"
        "    return 1\n"
    )
    (tmp_path / "grade.py").write_text(code, encoding="utf-8")
    test_file = tmp_path / "test_grade.py"
    return tmp_path, test_file


def test_order_mutants_xmt() -> None:
    sys.path.insert(0, str(REPO_ROOT / "ml"))
    from verify_top_k import order_mutants_xmt

    cands = [
        (0, "delete-statement", 1),
        (1, "return-constant", 2),
        (2, "relational-flip", 3),
        (3, "delete-statement", 4),
        (4, "return-default", 5),
        (5, "fnvalue-mutation", 6),
        (6, "negate-condition", 7),
        (7, "boolean-flip", 8),
        (8, "arithmetic-op", 9),
        (9, "return-none", 10),
    ]
    ordered = order_mutants_xmt(cands)
    ops = [c[1] for c in ordered]
    assert ops[:4] == ["return-constant", "return-default", "fnvalue-mutation", "return-none"]
    assert ops[4:6] == ["relational-flip", "negate-condition"] or ops[4:6] == ["relational-flip", "boolean-flip"]
    tier_idx = {op: i for i, op in enumerate(ops)}
    assert tier_idx["relational-flip"] < tier_idx["arithmetic-op"] < tier_idx["delete-statement"]
    # stable within tier
    assert [c[0] for c in ordered if c[1] == "delete-statement"] == [0, 3]
    assert [c[0] for c in ordered if c[1] == "relational-flip"] == [2]
    assert ordered[0][0] == 1
    # dicts with op/genre keys
    dicts = [{"genre": "FnValue", "id": 1}, {"genre": "RelationalOp", "id": 2}, {"genre": "FnBody", "id": 3}]
    assert [d["id"] for d in order_mutants_xmt(dicts)] == [1, 2, 3]
    assert [d["id"] for d in order_mutants_xmt(dicts, lang="rust")] == [1, 2, 3]


def test_fail_fast_exits_on_first_assert_kill(tmp_path: Path) -> None:
    root, test_file = _write_branchy_repo(tmp_path)
    test_file.write_text(
        "from grade import classify\n\n"
        "def test_strong():\n"
        "    assert classify(95) == 4\n"
        "    assert classify(85) == 3\n"
        "    assert classify(75) == 2\n"
        "    assert classify(50) == 1\n",
        encoding="utf-8",
    )
    rec = {
        "language": "python",
        "file_path": "test_grade.py",
        "test_id": "test_strong",
        "test_selector": "test_grade.py::test_strong",
        "span": [3, 7],
        "sut_file_path": "grade.py",
        "sut_line_span": [1, 9],
        "defect_probability": 0.9,
        "tier": "audit",
    }
    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--root", str(root), "--top-k", "1", "--max-mutants", "20", "--timeout", "30"],
        input=json.dumps(rec) + "\n",
        env={**os.environ, "TEST_AUDIT_SITE_BUNDLE": "none"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["skipped"] == []
    assert len(payload["verified"]) == 1
    item = payload["verified"][0]
    assert item["verdict"] == "verified_ok", item
    assert item["verdict_reason"] == "FAST_ASSERT_KILL"
    assert item["mutants_run"] == 1
    assert item["early_exit"] is True
    assert item["sac_counts"]["vb_valid"] == 1

    proc2 = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--root", str(root), "--top-k", "1", "--max-mutants", "20", "--timeout", "30", "--no-fail-fast"],
        input=json.dumps(rec) + "\n",
        env={**os.environ, "TEST_AUDIT_SITE_BUNDLE": "none"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    item2 = json.loads(proc2.stdout)["verified"][0]
    assert item2["verdict"] == "verified_ok", item2
    assert item2["early_exit"] is False
    assert item2["mutants_run"] > 1
    assert item2["mutants_run"] >= 6
    assert item2["sac_counts"]["vb_valid"] >= 6

    proc_site = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--root", str(root), "--top-k", "1", "--max-mutants", "20", "--timeout", "30"],
        input=json.dumps(rec) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_site.returncode == 0, proc_site.stderr
    item_site = json.loads(proc_site.stdout)["verified"][0]
    assert item_site["verdict"] == "verified_ok", item_site
    assert item_site["verdict_reason"] == "FAST_ASSERT_KILL"
    assert item_site["early_exit"] is True
    assert item_site["probe_order_source"] == "site_gbdt_native"
    assert item_site["mutants_run"] < item2["mutants_run"]


def test_defect_not_short_circuited(tmp_path: Path) -> None:
    root, test_file = _write_branchy_repo(tmp_path)
    test_file.write_text(
        "from grade import classify\n\n"
        "def test_weak():\n"
        "    classify(95)\n"
        "    assert True\n",
        encoding="utf-8",
    )
    rec = {
        "language": "python",
        "file_path": "test_grade.py",
        "test_id": "test_weak",
        "test_selector": "test_grade.py::test_weak",
        "span": [3, 5],
        "sut_file_path": "grade.py",
        "sut_line_span": [1, 9],
        "defect_probability": 0.9,
        "tier": "audit",
    }
    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--root", str(root), "--top-k", "1", "--max-mutants", "6", "--timeout", "30"],
        input=json.dumps(rec) + "\n", capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["skipped"] == []
    assert len(payload["verified"]) == 1
    item = payload["verified"][0]
    assert item["verdict"] == "verified_defect", item
    assert item["verdict_reason"] == "VACUOUS_ZERO_KILL"
    assert item["early_exit"] is False
    assert item["sac_counts"]["A"] == 0
    assert item["mutants_run"] >= 2
    assert len(item["surviving_diffs"]) >= 1


def test_fork_runner_parity_and_speed(tmp_path: Path) -> None:
    if not sys.platform.startswith("linux"):
        return
    sys.path.insert(0, str(REPO_ROOT / "ml" / "mining"))
    import py_mutator as pm
    from py_fork_runner import ForkPytestRunner

    work = tmp_path / "work"
    work.mkdir()
    src = (
        "def f(x: int) -> int:\n"
        "    if x > 10 and x < 100:\n"
        "        return x + 1\n"
        "    if x > 0:\n"
        "        return x - 1\n"
        "    return 0\n"
    )
    sut = work / "sut.py"
    sut.write_text(src, encoding="utf-8")
    test_arg = "test_sut.py::test_one"
    (work / "test_sut.py").write_text(
        "from sut import f\n\n"
        "def test_one():\n"
        "    assert f(20) == 21\n"
        "    assert f(5) == 4\n"
        "    assert f(-1) == 0\n",
        encoding="utf-8",
    )
    tree = ast.parse(src)
    covered = set(range(1, 7))
    cands = pm.candidates(tree, covered)
    assert len(cands) >= 8
    muts = []
    for idx, op, _line in cands[:8]:
        ms, _b, _a = pm.apply_mutant(tree, idx, op)
        muts.append((idx, op, ms))
    orig = sut.read_bytes()
    env = {**os.environ, "PYTHONPATH": str(work), "PYTHONDONTWRITEBYTECODE": "1"}
    def verdict(raw: str) -> str:
        return {"survived": "S", "caught-assert": "A"}.get(raw, "C")

    sub_results = []
    t0 = time.monotonic()
    try:
        for _idx, _op, ms in muts:
            sut.write_text(ms, encoding="utf-8")
            rp = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--no-header", "-x", test_arg],
                cwd=work, env=env, capture_output=True, text=True, timeout=30, check=False,
            )
            sub_results.append(verdict(pm._classify_raw(rp.returncode, rp.stdout, rp.stderr, test_file="test_sut.py")))
    finally:
        sut.write_bytes(orig)
    sub_s = time.monotonic() - t0

    fork_results = []
    t0 = time.monotonic()
    with ForkPytestRunner(sys.executable, work, env) as runner:
        for _idx, _op, ms in muts:
            r = runner.run_mutant(str(sut), ms, test_arg, timeout_sec=30)
            fork_results.append(verdict(pm._classify_raw(r["returncode"], r["stdout"], r["stderr"], test_file="test_sut.py")))
    fork_s = time.monotonic() - t0
    sut.write_bytes(orig)
    assert fork_results == sub_results, (fork_results, sub_results)
    assert "A" in fork_results and "S" in fork_results
    print(f"[verify] fork_runner speedup: subprocess={sub_s:.3f}s fork={fork_s:.3f}s factor={sub_s / max(fork_s, 1e-6):.2f}x")


def test_site_gbdt_loads_without_sklearn_or_numpy() -> None:
    """Frozen v3_site_ranker_bundle.json must score cleanly via pure stdlib."""
    bundle = REPO_ROOT / "models" / "v3_site_ranker_bundle.json"
    assert bundle.is_file()
    code = (
        "import json, sys\n"
        "for mod in ('sklearn', 'numpy', 'torch', 'xgboost'):\n"
        "    sys.modules[mod] = None\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'ml')!r})\n"
        "import verify_top_k as vtk\n"
        f"scorer = vtk._load_site_scorer({str(bundle)!r})\n"
        "assert scorer is not None\n"
        "assert getattr(scorer, 'order_source', None) == 'site_gbdt_native'\n"
        "rec = {'language': 'python', 'test_code_normalized': 'assert f(1) == 2', "
        "'resolved_sut': [{'code': 'def f(x):\\n    if x > 0:\\n        return x + 1\\n    return 0\\n', 'line_span': [1, 4]}], "
        "'taint_signals': {'sut_branch_count': 1, 'sut_ret_value_assert_count': 1}}\n"
        "cands = [(0, 'return-constant', 3), (1, 'relational-flip', 2)]\n"
        "scores = scorer(cands, rec)\n"
        "assert len(scores) == 2 and all(0.0 <= s <= 1.0 for s in scores), scores\n"
        "print(json.dumps(scores))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout} stderr={proc.stderr}"
    scores_stdlib = json.loads(proc.stdout)

    # Compare against numpy-enabled path if available.
    sys.path.insert(0, str(REPO_ROOT / "ml"))
    from ml.v3.site_gbdt import (
        _candidate_site,
        _lookup_op_prior,
        _sut_code_of,
        extract_site_features,
        score_compact_bundle,
    )
    try:
        import numpy as np
    except ImportError:
        return
    data = json.loads(bundle.read_text(encoding="utf-8"))
    rec = {
        "language": "python",
        "test_code_normalized": "assert f(1) == 2",
        "resolved_sut": [{"code": "def f(x):\n    if x > 0:\n        return x + 1\n    return 0\n", "line_span": [1, 4]}],
        "taint_signals": {"sut_branch_count": 1, "sut_ret_value_assert_count": 1},
    }
    cands = [(0, "return-constant", 3), (1, "relational-flip", 2)]
    names = list(data["feature_names"])
    rows = []
    ops = []
    for c in cands:
        site = _candidate_site(c, rec)
        ops.append(str(site.get("op") or ""))
        feats = extract_site_features(site, rec, _sut_code_of(rec))
        rows.append([feats.get(n, 0.0) for n in names])
    margins = score_compact_bundle(data, np.asarray(rows, dtype=np.float32))
    w_g = float(data.get("blend_gbdt_weight", 0.25))
    w_o = float(data.get("blend_op_weight", 0.75))
    scores_np = [
        w_g * (1.0 / (1.0 + float(np.exp(-np.clip(m, -50.0, 50.0))))) + w_o * float(_lookup_op_prior(data, op))
        for m, op in zip(margins, ops)
    ]
    for a, b in zip(scores_stdlib, scores_np):
        assert abs(a - b) < 1e-6, (a, b)


def test_missing_coverage_skips_with_explicit_missing_tool_reason(tmp_path: Path) -> None:
    """Clean env without coverage skips explicitly instead of silently failing baseline."""
    import shlex

    (tmp_path / "calc.py").write_text(
        "def discount(price: int) -> int:\n"
        "    return price - 10 if price > 100 else price\n",
        encoding="utf-8",
    )
    (tmp_path / "test_calc.py").write_text(
        "from calc import discount\n\n"
        "def test_strong():\n"
        "    assert discount(120) == 110\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / ".venv" / "bin" / "python"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do case "$arg" in coverage|*"import coverage"*) exit 1;; esac; done\n'
        f"exec {shlex.quote(sys.executable)} \"$@\"\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    rec = {
        "language": "python",
        "file_path": "test_calc.py",
        "test_id": "test_strong",
        "test_selector": "test_calc.py::test_strong",
        "span": [3, 4],
        "sut_file_path": "calc.py",
        "sut_line_span": [1, 2],
        "defect_probability": 0.9,
        "tier": "audit",
    }
    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--root", str(tmp_path), "--top-k", "1", "--max-mutants", "5"],
        input=json.dumps(rec) + "\n",
        env={**os.environ, "TEST_AUDIT_SITE_BUNDLE": "none"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["verified"] == []
    assert data["skipped"] == [
        {"file_path": "test_calc.py", "test_id": "test_strong", "reason": "missing_tool:coverage"}
    ]


def test_copy_isolated_hardlink_write_does_not_mutate_live_root(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "ml"))
    import verify_top_k as vtk

    live = tmp_path / "live"
    live.mkdir()
    src = live / "mod.py"
    src.write_text("def x():\n    return 1\n", encoding="utf-8")
    orig_inode = src.stat().st_ino
    iso = vtk._copy_isolated(live)
    try:
        copied = iso / "repo" / "mod.py"
        assert copied.is_file()
        vtk._write_detached_text(copied, "def x():\n    return 999\n")
        assert src.read_text(encoding="utf-8") == "def x():\n    return 1\n"
        assert src.stat().st_ino == orig_inode
    finally:
        import shutil
        shutil.rmtree(iso, ignore_errors=True)
