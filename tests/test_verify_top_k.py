"""End-to-end Stage 3 verification tests for ml/verify_top_k.py."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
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
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    data = json.loads(proc.stdout)
    by_id = {v["test_id"]: v for v in data["verified"]}
    assert by_id["test_smoke"]["verdict"] == "verified_defect", by_id["test_smoke"]
    assert by_id["test_smoke"]["sac_counts"]["A"] == 0
    assert by_id["test_smoke"]["sac_counts"]["S"] >= 2
    assert len(by_id["test_smoke"]["surviving_diffs"]) >= 2
    for diff in by_id["test_smoke"]["surviving_diffs"]:
        assert diff["file"] and diff["line"] > 0 and diff["op"] and diff["before"] and diff["after"]
    assert by_id["test_strong"]["verdict"] == "verified_ok", by_id["test_strong"]
    assert by_id["test_strong"]["sac_counts"]["A"] >= 2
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
