"""Tests for ml/zygote_py.py (Milestone 4.2 Python zygote driver)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ML_DIR = Path(__file__).resolve().parents[1]
ZYGOTE = ML_DIR / "zygote_py.py"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import zygote_py  # noqa: E402


def _site(
    site_id: int,
    file_path: str,
    line: int,
    op: str,
    before: str,
    after: str,
    *,
    role: str = "Standard",
    survival_score: float = 1.0,
    symbol: str = "sut",
) -> dict[str, Any]:
    return {
        "site_id": site_id,
        "file_path": file_path,
        "language": "python",
        "line": line,
        "col": 5,
        "byte_span": [0, 0],
        "op": op,
        "before": before,
        "after": after,
        "symbol": symbol,
        "role": role,
        "survival_score": survival_score,
    }


def _plan(
    sites: list[dict[str, Any]],
    trace_test_files: list[str],
    *,
    delta_test_ids: list[str] | None = None,
    cone: Any = "Complete",
    gate_budget_ms: int = 60000,
) -> dict[str, Any]:
    return {
        "language": "python",
        "sites": sites,
        "trace_test_files": trace_test_files,
        "delta_test_ids": delta_test_ids or [],
        "cone": cone,
        "gate_budget_ms": gate_budget_ms,
    }


def _run_zygote(
    root: Path,
    plan: dict[str, Any],
    *,
    wrapper: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    argv = [sys.executable, str(ZYGOTE), "--root", str(root)]
    if wrapper is not None:
        wrapper_path = root / "thread_wrapper.py"
        wrapper_path.write_text(wrapper.format(ml_dir=str(ML_DIR), root=str(root)), encoding="utf-8")
        argv = [sys.executable, str(wrapper_path)]
    proc = subprocess.run(
        argv,
        input=json.dumps(plan),
        text=True,
        capture_output=True,
        timeout=timeout,
        cwd=str(root),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


def _by_site(output: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(sr["site"]["site_id"]): sr for sr in output["site_results"]}


def test_stress_25_probes_threads_one(tmp_path: Path) -> None:
    """25 probes across heavy-thread libs must keep the pre-pool parent single-threaded."""
    funcs = []
    for idx in range(1, 6):
        funcs.append(f"def f{idx}(x):\n    return x * 1\n")
    (tmp_path / "heavy_math.py").write_text("\n".join(funcs), encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    test_src = (
        "import asyncio\n"
        "from heavy_math import f1, f2, f3, f4, f5\n"
        "\n"
        "def test_case_0():\n"
        "    import duckdb\n"
        "    import polars as pl\n"
        "    df = pl.DataFrame({'a': [1, 2]}).select(pl.col('a').sum())\n"
        "    assert int(df.item()) == 3\n"
        "    assert duckdb.sql('select 1 + 1').fetchone()[0] == 2\n"
        "    asyncio.run(asyncio.sleep(0))\n"
        "    assert all(isinstance(fn(2), int) for fn in (f1, f2, f3, f4, f5))\n"
        "\n"
        + "\n".join(
            f"def test_case_{idx}():\n"
            f"    assert all(isinstance(fn(2), int) for fn in (f1, f2, f3, f4, f5))\n"
            for idx in range(1, 5)
        )
    )
    (tests_dir / "test_heavy.py").write_text(test_src, encoding="utf-8")
    sites = [
        _site(idx, "heavy_math.py", (idx - 1) * 3 + 2, "constant-flip", "1", "0", symbol=f"f{idx}")
        for idx in range(1, 6)
    ]
    plan = _plan(sites, ["tests/test_heavy.py"])
    output = _run_zygote(tmp_path, plan)
    assert "Threads=1" in output["diagnostics"]
    results = _by_site(output)
    total_probes = 0
    for idx in range(1, 6):
        verdict = results[idx]["verdict"]
        assert verdict == {"PseudoTestedSurvived": {"reached_count": 5, "probes_run": 5}}
        total_probes += verdict["PseudoTestedSurvived"]["probes_run"]
    assert total_probes == 25
    assert zygote_py.read_proc_threads() >= 1
    assert all(trace["assertions_executed"] >= 1 for trace in output["test_traces"])


def test_forced_threads_fallback(tmp_path: Path) -> None:
    """A parent with >= 2 threads falls back to the prewarmed spawn pool."""
    (tmp_path / "calc.py").write_text(
        "def is_adult(age):\n    return age >= 18\n", encoding="utf-8"
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_calc.py").write_text(
        "from calc import is_adult\n\ndef test_adult():\n    assert is_adult(18) is True\n",
        encoding="utf-8",
    )
    plan = _plan(
        [_site(1, "calc.py", 2, "relational-flip", "age >= 18", "age > 18")],
        ["tests/test_calc.py"],
    )
    wrapper = (
        "import sys, threading\n"
        "sys.path.insert(0, {ml_dir!r})\n"
        "import zygote_py\n"
        "ev = threading.Event()\n"
        "t = threading.Thread(target=ev.wait)\n"
        "t.start()\n"
        "sys.argv = ['zygote_py.py', '--root', {root!r}]\n"
        "rc = zygote_py.main()\n"
        "ev.set()\n"
        "raise SystemExit(rc)\n"
    )
    output = _run_zygote(tmp_path, plan, wrapper=wrapper)
    thread_lines = [d for d in output["diagnostics"] if d.startswith("Threads=")]
    assert thread_lines and int(thread_lines[0].split("=", 1)[1]) >= 2
    assert any("PrewarmedSpawnPool" in d for d in output["diagnostics"])
    results = _by_site(output)
    assert results[1]["verdict"]["Killed"]["killer_test"].endswith("test_adult")


def test_defensive_guard_fallthrough_vs_standard(tmp_path: Path) -> None:
    """Guard exceptions credit DefensiveGuard but are crash-only for Standard sites."""
    (tmp_path / "model.py").write_text(
        "class Box:\n"
        "    def __init__(self, value):\n"
        "        self.value = value\n"
        "\n"
        "def fetch(box):\n"
        "    return box\n",
        encoding="utf-8",
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_model.py").write_text(
        "from model import Box, fetch\n"
        "\n"
        "def test_fetch():\n"
        "    assert fetch(Box(5)).value == 5\n",
        encoding="utf-8",
    )
    guard_site = _site(
        1,
        "model.py",
        6,
        "return-constant",
        "box",
        "None",
        role="DefensiveGuard",
        survival_score=2.0,
        symbol="fetch",
    )
    standard_site = _site(
        2,
        "model.py",
        6,
        "return-constant",
        "box",
        "None",
        role="Standard",
        survival_score=1.0,
        symbol="fetch",
    )
    plan = _plan([guard_site, standard_site], ["tests/test_model.py"])
    output = _run_zygote(tmp_path, plan)
    results = _by_site(output)
    assert results[1]["verdict"]["Killed"]["killer_test"].endswith("test_fetch")
    assert results[1]["probes"][0]["outcome"] == {
        "AssertKill": {"via_guard_fallthrough": True}
    }
    assert results[2]["verdict"] == {
        "PseudoTestedCrashOnly": {
            "reached_count": 1,
            "crashing_test": "tests/test_model.py::test_fetch",
        }
    }
    assert results[2]["probes"][0]["outcome"] == "CrashOrTimeout"


def test_silent_early_return_assertions_zero(tmp_path: Path) -> None:
    """A passing guard-returning test executes zero assertions; healthy sibling asserts."""
    (tmp_path / "guard.py").write_text(
        "def check(data):\n"
        "    if data is None:\n"
        "        return\n"
        "    return data.strip()\n",
        encoding="utf-8",
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_guard.py").write_text(
        "from guard import check\n"
        "\n"
        "def test_early():\n"
        "    check(None)\n"
        "\n"
        "def test_healthy():\n"
        "    assert check('  hi ') == 'hi'\n",
        encoding="utf-8",
    )
    plan = _plan([], ["tests/test_guard.py"])
    output = _run_zygote(tmp_path, plan)
    traces = {t["test_id"]: t for t in output["test_traces"]}
    early = traces["tests/test_guard.py::test_early"]
    healthy = traces["tests/test_guard.py::test_healthy"]
    assert early["passed"] is True
    assert early["was_skipped"] is False
    assert early["assertions_executed"] == 0
    assert early["prod_frames_hit"] >= 1
    assert healthy["passed"] is True
    assert healthy["assertions_executed"] >= 1
    assert healthy["prod_frames_hit"] >= 1


def test_sibling_inclusive_reachability(tmp_path: Path) -> None:
    """Baseline trace includes sibling test files and both reach the site."""
    (tmp_path / "shared.py").write_text(
        "def scale(x):\n    return x * 1\n", encoding="utf-8"
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_a.py").write_text(
        "from shared import scale\n\ndef test_a():\n    assert scale(2) is not None\n",
        encoding="utf-8",
    )
    (tests_dir / "test_b.py").write_text(
        "from shared import scale\n\ndef test_b():\n    assert scale(3) is not None\n",
        encoding="utf-8",
    )
    plan = _plan(
        [_site(1, "shared.py", 2, "constant-flip", "1", "0", symbol="scale")],
        ["tests/test_a.py", "tests/test_b.py"],
        delta_test_ids=["tests/test_a.py::test_a"],
    )
    output = _run_zygote(tmp_path, plan)
    result = _by_site(output)[1]
    assert set(result["reached_tests"]) == {
        "tests/test_a.py::test_a",
        "tests/test_b.py::test_b",
    }
    assert result["verdict"] == {
        "PseudoTestedSurvived": {"reached_count": 2, "probes_run": 2}
    }


def test_gate_budget_ms_truncation(tmp_path: Path) -> None:
    """Zero probe budget truncates reached sites to GateBudgetExceeded, uncovered stays."""
    (tmp_path / "budget_sut.py").write_text(
        "def used(x):\n    return x >= 1\n\ndef unused(x):\n    return x + 2\n",
        encoding="utf-8",
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_budget.py").write_text(
        "from budget_sut import used\n\ndef test_used():\n    assert used(1)\n",
        encoding="utf-8",
    )
    sites = [
        _site(1, "budget_sut.py", 2, "relational-flip", "x >= 1", "x > 1", survival_score=2.0),
        _site(2, "budget_sut.py", 5, "constant-flip", "2", "3", survival_score=1.0),
    ]
    plan = _plan(sites, ["tests/test_budget.py"], gate_budget_ms=0)
    output = _run_zygote(tmp_path, plan)
    results = _by_site(output)
    assert results[1]["verdict"] == {
        "VerificationInconclusive": {"reason": "GateBudgetExceeded"}
    }
    assert results[1]["probes"] == []
    assert results[2]["verdict"] == "UncoveredInScopedSuite"
    assert results[2]["probes"] == []
