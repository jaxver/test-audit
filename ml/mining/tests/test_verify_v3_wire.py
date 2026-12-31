"""Unit tests for site_head probe ordering and schemata_v3 matrix wiring in ml/verify_top_k.py."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[2]
MINING_DIR = ML_DIR / "mining"
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(MINING_DIR))

import verify_top_k as vtk  # noqa: E402


def _cands():
    return [
        (0, "delete-statement", 10),
        (1, "return-constant", 11),
        (2, "relational-flip", 12),
    ]


class OrderMutantsWithSiteModelTests(unittest.TestCase):
    def test_site_scorer_overrides_xmt_order(self):
        cands = _cands()
        scorer = lambda cs, rec: [0.1, 0.2, 0.99]
        ordered, source = vtk.order_mutants_with_site_model(cands, {"test_id": "t"}, site_scorer=scorer)
        self.assertEqual(source, "site_head")
        self.assertEqual([c[0] for c in ordered], [2, 1, 0])

    def test_none_scorer_falls_back_to_xmt(self):
        cands = _cands()
        ordered, source = vtk.order_mutants_with_site_model(cands, {}, site_scorer=None)
        self.assertEqual(source, "xmt_heuristic")
        self.assertEqual([c[0] for c in ordered], [c[0] for c in vtk.order_mutants_xmt(cands)])

    def test_raising_scorer_falls_back_cleanly(self):
        cands = _cands()

        def bad(cs, rec):
            raise RuntimeError("boom")

        ordered, source = vtk.order_mutants_with_site_model(cands, {}, site_scorer=bad)
        self.assertEqual(source, "xmt_heuristic")
        self.assertEqual(ordered, vtk.order_mutants_xmt(cands))

    def test_malformed_scorer_falls_back_cleanly(self):
        cands = _cands()
        for bad_scores in ([1.0], [1.0, math.nan, 2.0], "not-scores"):
            ordered, source = vtk.order_mutants_with_site_model(cands, {}, site_scorer=lambda cs, rec, b=bad_scores: b)
            self.assertEqual(source, "xmt_heuristic")
            self.assertEqual(ordered, vtk.order_mutants_xmt(cands))


class AggregateSutMatrixTests(unittest.TestCase):
    def _item(self, test_id, surviving_diffs, a=0, c=0, s=None):
        return {
            "file_path": "tests/test_mod.py",
            "test_id": test_id,
            "sut_file_path": "src/mod.py",
            "sut_symbol": "mod.fn",
            "surviving_diffs": surviving_diffs,
            "sac_counts": {"S": len(surviving_diffs) if s is None else s, "A": a, "C": c},
        }

    def _records(self, *ids):
        return [
            {
                "file_path": "tests/test_mod.py",
                "test_id": tid,
                "sut_file_path": "src/mod.py",
                "resolved_sut": [{"symbol": "mod.fn", "path": "src/mod.py"}],
            }
            for tid in ids
        ]

    def test_recorded_mutant_outcomes_yield_verified_redundancy(self):
        site = {"file": "src/mod.py", "line": 5, "op": "return-constant", "before": "return x", "after": "return 1"}
        sid = "src/mod.py:5:return-constant"
        strong = self._item("test_strong", [], a=1)
        strong["mutant_outcomes"] = [
            {"site_id": sid, "file": "src/mod.py", "line": 5, "op": "return-constant", "outcome": "ASSERT_KILL"}
        ]
        weak = self._item("test_weak", [site], a=0)
        weak["mutant_outcomes"] = [
            {"site_id": sid, "file": "src/mod.py", "line": 5, "op": "return-constant", "outcome": "SURVIVED"}
        ]
        res = vtk.aggregate_sut_matrix([strong, weak], self._records("test_strong", "test_weak"), matrix_enabled=True)
        self.assertEqual(res["redundant_tests"], ["test_weak"])
        self.assertTrue(res["redundancy_valid"])
        self.assertEqual(res["redundancy_status"], "verified")
        self.assertEqual(res["groups"][0]["redundancy_status"], "verified")
        self.assertEqual(res["unchecked_outcomes"], [])

    def test_aggregate_never_fabricates_assert_kill_from_a_cnt(self):
        site = {"file": "src/mod.py", "line": 5, "op": "return-constant", "before": "return x", "after": "return 1"}
        items = [
            self._item("test_strong", [], a=2),
            self._item("test_weak", [site], a=0),
        ]
        res = vtk.aggregate_sut_matrix(items, self._records("test_strong", "test_weak"), matrix_enabled=True)
        self.assertEqual(res["redundant_tests"], [])
        self.assertFalse(res["redundancy_valid"])
        self.assertEqual(res["redundancy_status"], "suppressed_incomplete")
        self.assertEqual(res["groups"][0]["redundant_tests"], [])
        self.assertFalse(res["groups"][0]["redundancy_valid"])
        self.assertEqual(res["groups"][0]["redundancy_status"], "suppressed_incomplete")

    def test_exact_unchecked_outcomes_for_surviving_sites(self):
        site_x = {"file": "src/mod.py", "line": 5, "op": "return-constant"}
        items = [
            self._item("test_a", [site_x], a=0),
            self._item("test_b", [site_x], a=0),
        ]
        res = vtk.aggregate_sut_matrix(items, self._records("test_a", "test_b"), matrix_enabled=True)
        self.assertEqual(res["unchecked_outcomes"], ["src/mod.py:5:return-constant"])

    def test_single_test_group_not_flagged_redundant(self):
        site = {"file": "src/mod.py", "line": 5, "op": "return-constant"}
        items = [self._item("test_only", [site], a=0)]
        res = vtk.aggregate_sut_matrix(items, self._records("test_only"), matrix_enabled=True)
        self.assertEqual(res["redundant_tests"], [])
        self.assertEqual(res["groups"][0]["evaluated"], False)

    def test_matrix_disabled_skips_evaluation(self):
        site = {"file": "src/mod.py", "line": 5, "op": "return-constant"}
        items = [self._item("t1", [site]), self._item("t2", [site])]
        res = vtk.aggregate_sut_matrix(items, self._records("t1", "t2"), matrix_enabled=False)
        self.assertEqual(res["redundant_tests"], [])
        self.assertEqual(res["groups"][0]["evaluated"], False)


class EmittedJsonBackwardCompatTests(unittest.TestCase):
    def test_top_level_keys_preserved_and_flags_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(vtk.__file__),
                    "--root", tmp,
                    "--site-model", str(Path(tmp) / "missing-model.json"),
                    "--base-ref", "origin/main",
                ],
                input="",
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        for key in ("verified", "skipped", "elapsed_s", "redundant_tests", "unchecked_outcomes"):
            self.assertIn(key, data)
        self.assertEqual(data["verified"], [])
        self.assertEqual(data["skipped"], [])
        self.assertEqual(data["redundant_tests"], [])
        self.assertEqual(data["unchecked_outcomes"], [])
        self.assertIsInstance(data["elapsed_s"], float)
        self.assertIn("site model", proc.stderr.lower())

    def test_no_matrix_mode_flag_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(vtk.__file__), "--root", tmp, "--no-matrix-mode"],
                input="",
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["redundant_tests"], [])


if __name__ == "__main__":
    unittest.main()
