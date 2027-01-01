"""Unit tests for site_head probe ordering and schemata_v3 matrix wiring in ml/verify_top_k.py."""
from __future__ import annotations

import json
import math
import os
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

    def test_fail_fast_covered_sites_are_unprobed_not_falsely_redundant(self):
        sid1 = "src/mod.py:5:return-constant"
        sid2 = "src/mod.py:9:return-constant"
        items = []
        for name in ("test_a", "test_b"):
            item = self._item(name, [], a=1)
            item["early_exit"] = True
            item["covered_sites"] = [sid1, sid2]
            item["mutant_outcomes"] = [
                {"site_id": sid1, "file": "src/mod.py", "line": 5, "op": "return-constant", "outcome": "ASSERT_KILL"}
            ]
            items.append(item)
        res = vtk.aggregate_sut_matrix(items, self._records("test_a", "test_b"), matrix_enabled=True)
        self.assertFalse(res["redundancy_valid"])
        self.assertFalse(res["matrix_complete"])
        self.assertEqual(res["redundant_tests"], [])
        self.assertEqual(res["redundancy_status"], "suppressed_incomplete")
        self.assertEqual(res["groups"][0]["redundant_tests"], [])
        self.assertEqual(res["groups"][0]["redundancy_status"], "suppressed_incomplete")
        self.assertIn(sid2, res["unchecked_outcomes"])

    def test_fail_fast_without_covered_sites_and_del_assert_kills_force_incomplete(self):
        sid = "src/mod.py:5:return-constant"
        site = {"site_id": sid, "file": "src/mod.py", "line": 5, "op": "return-constant", "outcome": "ASSERT_KILL"}
        item_a = self._item("test_a", [], a=1)
        item_a["early_exit"] = True
        item_a["mutant_outcomes"] = [site]
        item_b = self._item("test_b", [], a=1)
        item_b["early_exit"] = True
        item_b["mutant_outcomes"] = [site]
        res = vtk.aggregate_sut_matrix([item_a, item_b], self._records("test_a", "test_b"), matrix_enabled=True)
        self.assertFalse(res["redundancy_valid"])
        self.assertFalse(res["matrix_complete"])
        self.assertEqual(res["redundant_tests"], [])

        del_a = self._item("t1", [], a=0)
        del_a["sac_counts"]["del_assert_kills"] = 1
        del_b = self._item("t2", [], a=0)
        res_del = vtk.aggregate_sut_matrix([del_a, del_b], self._records("t1", "t2"), matrix_enabled=True)
        self.assertFalse(res_del["redundancy_valid"])
        self.assertFalse(res_del["matrix_complete"])
        self.assertEqual(res_del["redundancy_status"], "suppressed_incomplete")

    def test_stats_fallback_fields_are_read(self):
        s2 = {"file": "src/mod.py", "line": 9, "op": "return-constant"}
        sid1 = "src/mod.py:5:return-constant"
        sid2 = "src/mod.py:9:return-constant"
        item = self._item("t1", [], a=1)
        item.pop("sac_counts")
        item["stats"] = {
            "A": 1, "C": 0, "del_assert_kills": 0,
            "early_exit": True,
            "covered_sites": [sid1, sid2],
            "all_mutant_outcomes": [
                {"site_id": sid1, "file": "src/mod.py", "line": 5, "op": "return-constant", "outcome": "ASSERT_KILL"}
            ],
        }
        other = self._item("t2", [s2], a=0)
        res = vtk.aggregate_sut_matrix([item, other], self._records("t1", "t2"), matrix_enabled=True)
        self.assertFalse(res["redundancy_valid"])
        self.assertIn(sid2, res["unchecked_outcomes"])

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


class VerifyCrashOnlyAndOrFallbackTests(unittest.TestCase):
    def test_or_fallback_indices_flags_value_defaults_not_branch_predicates(self):
        import ast
        import py_mutator as pm

        src = (
            "def f(a, b, now_utc, d):\n"
            "    ts = now_utc or _utc_now()\n"
            "    val = d.get('k') or ''\n"
            "    flag = (a == 1) or (b == 2)\n"
            "    if a or b:\n"
            "        return ts or val\n"
            "    return flag\n"
        )
        tree = ast.parse(src)
        fb = pm.or_fallback_indices(tree)
        cands = pm.candidates(tree, pm.body_lines(tree))
        fb_lines = sorted(line for idx, op, line in cands if op == "boolean-flip" and idx in fb)
        non_fb_bool_lines = sorted(line for idx, op, line in cands if op == "boolean-flip" and idx not in fb)
        self.assertEqual(fb_lines, [2, 3, 6])
        self.assertEqual(non_fb_bool_lines, [4, 5])

    def test_map_verdict_demotes_crash_only_and_requires_survivor(self):
        verdict, reason = vtk._map_verdict(None, {"S": 0, "A": 0, "C": 3, "del_assert_kills": 0})
        self.assertEqual(verdict, "verify_crash_only")
        self.assertEqual(reason, "CRASH_ONLY_NO_SURVIVOR")
        verdict2, reason2 = vtk._map_verdict("DEFECT", {"S": 0, "A": 0, "C": 2, "del_assert_kills": 0})
        self.assertEqual(verdict2, "verify_crash_only")
        self.assertEqual(reason2, "CRASH_ONLY_NO_SURVIVOR")
        verdict3, _ = vtk._map_verdict("DEFECT", {"S": 2, "A": 0, "C": 1, "del_assert_kills": 0})
        self.assertEqual(verdict3, "verified_defect")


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

    def test_default_site_gbdt_bundle_loads_and_env_disables(self):
        old = os.environ.pop("TEST_AUDIT_SITE_BUNDLE", None)
        try:
            default_path = vtk._default_site_bundle_path()
            self.assertIsNotNone(default_path)
            self.assertTrue(
                str(default_path).endswith("models/v32_site_ranker_bundle.json")
                or str(default_path).endswith("models/v3_site_ranker_bundle.json")
            )
            scorer = vtk._load_site_scorer(default_path)
            self.assertIsNotNone(scorer)
            rec = {
                "language": "python",
                "resolved_sut": [{"code": "def f(x):\n    return x + 1\n"}],
                "sut_line_span": [1, 2],
                "test_code_normalized": "assert f(1) == 2",
                "taint_signals": {},
            }
            cands = [(0, "return-constant", 2), (1, "boolean-flip", 2)]
            ordered, source = vtk.order_mutants_with_site_model(cands, rec, site_scorer=scorer)
            self.assertEqual(source, "site_gbdt_native")
            self.assertEqual(len(ordered), 2)
            os.environ["TEST_AUDIT_SITE_BUNDLE"] = "off"
            self.assertIsNone(vtk._default_site_bundle_path())
        finally:
            if old is not None:
                os.environ["TEST_AUDIT_SITE_BUNDLE"] = old
            else:
                os.environ.pop("TEST_AUDIT_SITE_BUNDLE", None)


if __name__ == "__main__":
    unittest.main()
