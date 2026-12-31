"""Unit tests for ml/mining/schemata_v3.py."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import schemata_v3 as sv

_GLOBAL_COUNTER = 0


def _load_temp_module(tmpdir: str, name: str, source: str):
    path = Path(tmpdir) / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


BRANCHY_SRC = """def branchy(x):
    if x > 0:
        return 1
    return 2
"""


class TraceCoverageTests(unittest.TestCase):
    def _branchy_module(self, tmp: str):
        name = f"_schemata_v3_sut_{time.time_ns()}"
        return _load_temp_module(tmp, name, BRANCHY_SRC)

    def test_monitoring_trace_distinct_lines_and_clean_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = self._branchy_module(tmp)
            first = mod.branchy.__code__.co_firstlineno
            self.assertTrue(hasattr(sys, "monitoring"))
            before = {i: sys.monitoring.get_tool(i) for i in range(6)}
            covered = sv.trace_test_coverage_py(
                [
                    ("positive", lambda: mod.branchy(5)),
                    ("negative", lambda: mod.branchy(-5)),
                ],
                [mod.branchy],
            )
            after = {i: sys.monitoring.get_tool(i) for i in range(6)}
            self.assertEqual(set(covered), {"positive", "negative"})
            self.assertEqual(covered["positive"], {first + 1, first + 2})
            self.assertEqual(covered["negative"], {first + 1, first + 3})
            self.assertNotEqual(covered["positive"], covered["negative"])
            self.assertEqual(before, after)
            self.assertNotIn("schemata-v3", after.values())

    def test_settrace_fallback_distinct_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = self._branchy_module(tmp)
            first = mod.branchy.__code__.co_firstlineno
            with mock.patch.object(sv.sys, "version_info", (3, 11, 0)):
                covered = sv.trace_test_coverage_py(
                    {
                        "positive": lambda: mod.branchy(5),
                        "negative": lambda: mod.branchy(-5),
                    },
                    [mod.branchy],
                )
            self.assertEqual(covered["positive"], {first + 1, first + 2})
            self.assertEqual(covered["negative"], {first + 1, first + 3})


class ForkedMutantTests(unittest.TestCase):
    def test_isolation_restores_target_and_hides_child_globals(self):
        global _GLOBAL_COUNTER
        _GLOBAL_COUNTER = 0
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sut.py"
            target.write_text("ORIGINAL", encoding="utf-8")
            seen: list[str] = []

            def runner():
                global _GLOBAL_COUNTER
                _GLOBAL_COUNTER += 1
                content = target.read_text(encoding="utf-8")
                seen.append(content)
                print(f"content={content} counter={_GLOBAL_COUNTER}")
                return 7

            result = sv.run_forked_mutant(target, "MUTATED", runner, timeout_sec=5.0)
            self.assertEqual(result["returncode"], 7)
            self.assertIn("content=MUTATED", result["stdout"])
            self.assertIn("counter=1", result["stdout"])
            self.assertEqual(_GLOBAL_COUNTER, 0)
            self.assertEqual(seen, [])
            self.assertEqual(target.read_text(encoding="utf-8"), "ORIGINAL")

    def test_dormant_env_var_switch_for_preinstrumented_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sut.py"
            target.write_text("ORIGINAL", encoding="utf-8")
            prior = os.environ.get(sv.TESTAUDIT_MUTANT_ID_ENV)

            def runner():
                print(os.environ.get(sv.TESTAUDIT_MUTANT_ID_ENV, ""))
                return 0

            result = sv.run_forked_mutant(
                target, None, runner, timeout_sec=5.0, mutant_id="slot-9"
            )
            self.assertEqual(result["returncode"], 0)
            self.assertEqual(result["stdout"].strip(), "slot-9")
            self.assertEqual(os.environ.get(sv.TESTAUDIT_MUTANT_ID_ENV), prior)
            self.assertEqual(target.read_text(encoding="utf-8"), "ORIGINAL")

    def test_timeout_kills_child_process_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sut.py"
            target.write_text("ORIGINAL", encoding="utf-8")
            pid_file = Path(tmp) / "grandchild.pid"

            def runner():
                proc = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(30)"]
                )
                pid_file.write_text(str(proc.pid), encoding="utf-8")
                time.sleep(30)
                return 0

            start = time.monotonic()
            result = sv.run_forked_mutant(target, "MUTATED", runner, timeout_sec=0.4)
            elapsed = time.monotonic() - start
            self.assertTrue(result["timed_out"])
            self.assertEqual(result["returncode"], 124)
            self.assertLess(elapsed, 5.0)
            gpid = int(pid_file.read_text(encoding="utf-8"))
            alive = True
            try:
                for _ in range(100):
                    try:
                        os.kill(gpid, 0)
                    except ProcessLookupError:
                        alive = False
                        break
                    time.sleep(0.02)
            finally:
                if alive:
                    try:
                        os.kill(gpid, 9)
                    except OSError:
                        pass
            self.assertFalse(alive, "grandchild in child process group survived timeout kill")
            self.assertEqual(target.read_text(encoding="utf-8"), "ORIGINAL")


class FaultMatrixTests(unittest.TestCase):
    def _sites(self):
        return [
            sv.MutantSite("s_std", "src/mod.py", 10, "return-default"),
            sv.MutantSite("s_crash", "src/mod.py", 12, "return-default"),
            sv.MutantSite(
                "s_guard",
                "src/mod.py",
                20,
                "condition",
                is_guard_fallthrough=True,
                guard_return_site_id="s_guard_ret",
            ),
            sv.MutantSite("s_guard_ret", "src/mod.py", 21, "return-constant"),
        ]

    def test_standard_rule_assert_kill_checks_but_plain_crash_does_not(self):
        matrix = sv.FaultMatrix(
            self._sites(),
            outcomes={
                "T1": {
                    "s_std": "ASSERT_KILL",
                    "s_crash": "CRASH_KILL",
                    "s_guard": "NOT_REACHED",
                    "s_guard_ret": "NOT_REACHED",
                }
            },
        )
        res = sv.evaluate_matrix(matrix)
        self.assertEqual(res["checked_reasons"].get("s_std"), "assert_kill")
        self.assertNotIn("s_crash", res["checked_sites"])
        self.assertIn("s_crash", res["unchecked_outcomes"])

    def test_guard_fallthrough_credited_when_same_test_assert_kills_return(self):
        matrix = sv.FaultMatrix(
            self._sites(),
            outcomes={
                "T1": {
                    "s_std": "SURVIVED",
                    "s_crash": "NOT_REACHED",
                    "s_guard": "CRASH_KILL",
                    "s_guard_ret": "ASSERT_KILL",
                }
            },
        )
        res = sv.evaluate_matrix(matrix)
        self.assertEqual(
            res["checked_reasons"].get("s_guard"), "guard_fallthrough_credit"
        )
        self.assertIn("s_guard", res["checked_sites"])
        self.assertEqual(res["checked_by"]["s_guard"], ["T1"])
        self.assertNotIn("s_guard", res["unchecked_outcomes"])

    def test_guard_fallthrough_not_credited_when_return_killed_by_other_test(self):
        matrix = sv.FaultMatrix(
            self._sites(),
            outcomes={
                "T1": {
                    "s_std": "NOT_REACHED",
                    "s_crash": "NOT_REACHED",
                    "s_guard": "CRASH_KILL",
                    "s_guard_ret": "NOT_REACHED",
                },
                "T2": {
                    "s_std": "NOT_REACHED",
                    "s_crash": "NOT_REACHED",
                    "s_guard": "NOT_REACHED",
                    "s_guard_ret": "ASSERT_KILL",
                },
            },
        )
        res = sv.evaluate_matrix(matrix)
        self.assertNotIn("s_guard", res["checked_sites"])
        self.assertIn("s_guard", res["unchecked_outcomes"])

    def test_guard_fallthrough_not_credited_when_return_survived(self):
        matrix = sv.FaultMatrix(
            self._sites(),
            outcomes={
                "T1": {
                    "s_std": "NOT_REACHED",
                    "s_crash": "NOT_REACHED",
                    "s_guard": "CRASH_KILL",
                    "s_guard_ret": "SURVIVED",
                }
            },
        )
        res = sv.evaluate_matrix(matrix)
        self.assertNotIn("s_guard", res["checked_sites"])
        self.assertIn("s_guard", res["unchecked_outcomes"])

    def test_redundant_tests_and_unique_killers(self):
        sites = [
            sv.MutantSite("s1", "src/mod.py", 1, "op1"),
            sv.MutantSite("s2", "src/mod.py", 2, "op2"),
            sv.MutantSite("s3", "src/mod.py", 3, "op3"),
        ]
        matrix = sv.FaultMatrix(
            sites,
            outcomes={
                "T_unique_1": {"s1": "ASSERT_KILL", "s2": "ASSERT_KILL", "s3": "SURVIVED"},
                "T_duplicate": {"s1": "ASSERT_KILL", "s2": "NOT_REACHED", "s3": "NOT_REACHED"},
                "T_unique_2": {"s1": "NOT_REACHED", "s2": "SURVIVED", "s3": "ASSERT_KILL"},
                "T_nonreaching": {"s1": "NOT_REACHED", "s2": "NOT_REACHED", "s3": "NOT_REACHED"},
            },
        )
        res = sv.evaluate_matrix(matrix)
        marginal = res["marginal_unique_assert_kills"]
        self.assertEqual(marginal["T_unique_1"], 1)
        self.assertEqual(marginal["T_duplicate"], 0)
        self.assertEqual(marginal["T_unique_2"], 1)
        self.assertEqual(marginal["T_nonreaching"], 0)
        self.assertEqual(res["redundant_tests"], ["T_duplicate"])
        self.assertEqual(res["reached_sites"]["T_nonreaching"], 0)

    def test_unprobed_cell_with_single_assert_kill_is_structurally_unsound(self):
        sites = [sv.MutantSite("s1", "src/mod.py", 1, "op1")]
        matrix = sv.FaultMatrix(
            sites,
            outcomes={
                "T1": {"s1": "ASSERT_KILL"},
                "T2": {"s1": "UNPROBED"},
            },
        )
        res = sv.evaluate_matrix(matrix)
        self.assertFalse(res["redundancy_valid"])
        self.assertFalse(res["complete"])
        self.assertIsNone(res["marginal_unique_assert_kills"])
        self.assertIsNone(res["redundant_tests"])
        self.assertIsNone(res["symmetric_duplicate_clusters"])
        self.assertIsNone(res["strictly_subsumed_tests"])
        self.assertEqual(res["unprobed_cells"], 1)
        self.assertEqual(res["reached_sites"]["T2"], 1)
        self.assertEqual(matrix.unprobed_sites(), ["s1"])
        self.assertEqual(matrix.site_unprobed_count("s1"), 1)
        self.assertTrue(matrix.has_unprobed())

    def test_five_test_redundancy_2kill_matches_full_attribution(self):
        sites = [
            sv.MutantSite("s_hot", "src/m.py", 1, "op"),
            sv.MutantSite("s_pair", "src/m.py", 2, "op"),
            sv.MutantSite("s_sub", "src/m.py", 3, "op"),
            sv.MutantSite("s_extra", "src/m.py", 4, "op"),
            sv.MutantSite("s_unique", "src/m.py", 5, "op"),
        ]
        reach = {
            "s_hot": ["T1", "T2", "T3", "T4", "T5"],
            "s_pair": ["T4", "T5"],
            "s_sub": ["T1", "T2"],
            "s_extra": ["T2"],
            "s_unique": ["T3"],
        }
        kills = {
            "s_hot": {"T1", "T2", "T3", "T4", "T5"},
            "s_pair": {"T4", "T5"},
            "s_sub": {"T1", "T2"},
            "s_extra": {"T2"},
            "s_unique": {"T3"},
        }

        def probe(tid, site):
            return sv.OUTCOME_ASSERT_KILL if tid in kills[site.site_id] else sv.OUTCOME_SURVIVED

        runs = {}
        for mode in ("redundancy_2kill", "full_attribution"):
            runs[mode] = sv.schedule_dual_axis_probes(
                sites, reach, {}, mode=mode, probe_fn=probe
            )
        matrix2, stats2 = runs["redundancy_2kill"]
        _, stats_full = runs["full_attribution"]
        ev2, evfull = stats2["evaluation"], stats_full["evaluation"]
        for key in ("checked_sites", "unchecked_outcomes", "marginal_unique_assert_kills", "redundant_tests"):
            self.assertEqual(ev2[key], evfull[key], key)
        self.assertEqual(ev2["redundant_tests"], ["T1", "T4", "T5"])
        self.assertIsNone(ev2["symmetric_duplicate_clusters"])
        self.assertIn(["T4", "T5"], evfull["symmetric_duplicate_clusters"])
        self.assertIn("T1", ev2["strictly_subsumed_tests"])
        self.assertEqual(ev2["marginal_unique_assert_kills"]["T3"], 1)
        self.assertGreaterEqual(stats2["probes_saved"], 3)
        self.assertEqual(stats2["unprobed_probes"], 3)
        self.assertEqual(matrix2.outcome("T5", "s_hot"), sv.OUTCOME_UNPROBED)
        self.assertEqual(stats_full["probes_saved"], 0)

    def test_partial_strict_subsumption_excludes_nonreaching_and_uncovered_unprobed(self):
        sites = [
            sv.MutantSite("s1", "src/m.py", 1, "op"),
            sv.MutantSite("s2", "src/m.py", 2, "op"),
        ]
        matrix = sv.FaultMatrix(
            sites,
            outcomes={
                "T_a_sub": {"s1": "ASSERT_KILL", "s2": "NOT_REACHED"},
                "T_aa_other1": {"s1": "NOT_REACHED", "s2": "ASSERT_KILL"},
                "T_ab_other2": {"s1": "NOT_REACHED", "s2": "ASSERT_KILL"},
                "T_z_partial": {"s1": "ASSERT_KILL", "s2": "UNPROBED"},
                "T_empty": {"s1": "NOT_REACHED", "s2": "NOT_REACHED"},
            },
        )
        res = sv.evaluate_matrix(matrix)
        self.assertTrue(res["redundancy_valid"])
        self.assertFalse(res["complete"])
        self.assertNotIn("T_empty", res["strictly_subsumed_tests"])
        self.assertNotIn("T_z_partial", res["strictly_subsumed_tests"])
        self.assertIsNone(res["symmetric_duplicate_clusters"])

    def test_fast_survivor_is_incomplete_and_on_demand_restores_guard_credit(self):
        sites = [
            sv.MutantSite("g_ret", "src/guard.py", 20, "return_value"),
            sv.MutantSite(
                "g_guard",
                "src/guard.py",
                21,
                "flip_branch",
                is_guard_fallthrough=True,
                guard_return_site_id="g_ret",
            ),
        ]
        calls = []

        def probe(tid, site):
            calls.append((tid, site.site_id))
            if site.site_id == "g_guard":
                return sv.OUTCOME_CRASH_KILL if tid == "T_b_crash" else sv.OUTCOME_SURVIVED
            return sv.OUTCOME_ASSERT_KILL if tid in ("T_a_killer", "T_b_crash") else sv.OUTCOME_SURVIVED

        matrix, stats = sv.schedule_dual_axis_probes(
            sites,
            {"g_ret": ["T_a_killer", "T_b_crash", "T_c_other"], "g_guard": ["T_b_crash"]},
            {},
            site_survival_scores={"g_ret": 0.9, "g_guard": 0.1},
            probe_fn=probe,
            mode="fast_survivor",
        )
        self.assertEqual(stats["mode"], "fast_survivor")
        ev = stats["evaluation"]
        self.assertFalse(ev["complete"])
        self.assertIn(("T_b_crash", "g_ret"), calls)
        self.assertNotIn(("T_c_other", "g_ret"), calls)
        self.assertEqual(ev["checked_reasons"]["g_guard"], "guard_fallthrough_credit")
        self.assertEqual(ev["checked_by"]["g_guard"], ["T_b_crash"])
        self.assertEqual(matrix.outcome("T_c_other", "g_ret"), sv.OUTCOME_UNPROBED)

        sites_hot = [sv.MutantSite("s_hot", "src/m.py", 1, "op")]
        reach = {"s_hot": ["T1", "T2", "T3", "T4", "T5"]}
        _, hot_stats = sv.schedule_dual_axis_probes(
            sites_hot, reach, {},
            mode="fast_survivor",
            probe_fn=lambda tid, site: sv.OUTCOME_ASSERT_KILL,
        )
        hot_ev = hot_stats["evaluation"]
        self.assertFalse(hot_ev["complete"])
        self.assertFalse(hot_ev["redundancy_valid"])
        self.assertIsNone(hot_ev["redundant_tests"])
        self.assertIsNone(hot_ev["marginal_unique_assert_kills"])
        with self.assertRaises(ValueError):
            sv.schedule_dual_axis_probes(sites_hot, reach, {}, probe_fn=lambda t, s: sv.OUTCOME_SURVIVED, mode="bogus")


class ClampTimeoutAndBuildersTests(unittest.TestCase):
    def test_clamp_timeout(self):
        self.assertEqual(sv.clamp_timeout(1.0), 3.0)
        self.assertEqual(sv.clamp_timeout(0.1), 2.0)
        self.assertEqual(sv.clamp_timeout(100.0), 60.0)
        self.assertEqual(sv.clamp_timeout(2.0, mult=2.0), 4.0)
        self.assertEqual(sv.clamp_timeout(2.0, mult=5.0), 10.0)

    def test_clamp_timeout_rejects_invalid_multiplier(self):
        for bad in (1.99, 5.01, 0.0, -3.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                sv.clamp_timeout(1.0, mult=bad)
        with self.assertRaises(ValueError):
            sv.clamp_timeout(0.0)

    def test_rust_command_builders(self):
        self.assertEqual(sv.build_rust_compile_cmd(), ["cargo", "test", "--no-run"])
        self.assertEqual(
            sv.build_rust_test_cmd("target/debug/deps/demo-abcd", "mod::test_x"),
            ["target/debug/deps/demo-abcd", "mod::test_x", "--exact", "--nocapture"],
        )

    def test_csharp_command_builders(self):
        self.assertEqual(
            sv.build_csharp_build_cmd("proj.csproj"),
            ["dotnet", "build", "proj.csproj", "--no-incremental"],
        )
        self.assertEqual(
            sv.build_csharp_test_cmd("proj.csproj", "FullyQualifiedName~Ns.Test"),
            [
                "dotnet",
                "test",
                "proj.csproj",
                "--no-build",
                "--filter",
                "FullyQualifiedName~Ns.Test",
            ],
        )

    def test_vitest_command_builder(self):
        self.assertEqual(
            sv.build_vitest_cmd("src/foo.test.ts", "handles empty"),
            ["vitest", "run", "src/foo.test.ts", "-t", "handles empty"],
        )


class DualAxisSchedulingTests(unittest.TestCase):
    def test_xmt_tier_and_affinity_scoring(self):
        self.assertEqual(sv._xmt_tier("return_value"), 0)
        self.assertEqual(sv._xmt_tier("fnvalue"), 0)
        self.assertEqual(sv._xmt_tier("flip_branch"), 1)
        self.assertEqual(sv._xmt_tier("relational_ge"), 1)
        self.assertEqual(sv._xmt_tier("replace_op"), 2)
        self.assertEqual(sv._xmt_tier("delete_stmt"), 3)

        empty_score = sv.score_test_kill_affinity({}, {"op": "relational"})
        self.assertIsInstance(empty_score, float)
        self.assertTrue(empty_score == empty_score and abs(empty_score) != float("inf"))

        site = {
            "op": "relational",
            "before": "price >= 42",
            "after": "price > 42",
            "line_text": "if price >= 42: discount = discount",
            "field_names": ["discount"],
        }
        strong = {
            "observed_return_fields": ["discount"],
            "test_code_normalized": "assert order.discount == 42 and qty == 1",
            "assert_text": "assert result == 1",
            "sut_ret_value_assert_count": 2,
        }
        mock_only = {
            "test_code_normalized": "assert mock.verify()",
            "mock_verify_only_oracle": True,
        }
        self.assertGreater(
            sv.score_test_kill_affinity(strong, site),
            sv.score_test_kill_affinity(mock_only, site),
        )
        taint_rec = {
            "taint_signals": {
                "observed_return_fields": ["discount"],
                "sut_ret_value_assert_count": 1,
            }
        }
        self.assertGreater(
            sv.score_test_kill_affinity(taint_rec, site),
            sv.score_test_kill_affinity({}, site),
        )

    def test_outer_axis_survival_then_xmt_tier(self):
        sites = [
            sv.MutantSite("s_del_high", "src/a.py", 1, "delete_stmt"),
            sv.MutantSite("s_return", "src/a.py", 2, "return_value"),
            sv.MutantSite("s_branch", "src/a.py", 3, "flip_branch"),
            sv.MutantSite("s_other", "src/a.py", 4, "replace_op"),
            sv.MutantSite("s_delete", "src/a.py", 5, "delete_stmt"),
        ]
        scores = {
            "s_del_high": 0.95,
            "s_return": 0.5,
            "s_branch": 0.5,
            "s_other": 0.5,
            "s_delete": 0.5,
        }
        _, stats = sv.schedule_dual_axis_probes(
            sites,
            {},
            {},
            site_survival_scores=scores,
            probe_fn=lambda tid, site: sv.OUTCOME_SURVIVED,
        )
        self.assertEqual(
            stats["outer_order"],
            ["s_del_high", "s_return", "s_branch", "s_other", "s_delete"],
        )
        _, default_stats = sv.schedule_dual_axis_probes(
            sites, {}, {}, site_survival_scores=None, probe_fn=lambda tid, site: sv.OUTCOME_SURVIVED
        )
        self.assertEqual(
            default_stats["outer_order"],
            ["s_return", "s_branch", "s_other", "s_del_high", "s_delete"],
        )

    def test_inner_sapient_affinity_and_assert_kill_early_exit(self):
        site = sv.MutantSite(
            "s_fixed",
            "src/pricing.py",
            10,
            "relational_ge",
            before="price >= 42",
            after="price > 42",
            line_text="if price >= 42: total = price * 2",
            field_names=("discount",),
        )
        tests = {
            "T_mock": {
                "test_code_normalized": "assert mock.verify()",
                "mock_verify_only_oracle": True,
            },
            "T_unrelated": {
                "test_code_normalized": "assert total == 7",
                "observed_return_fields": ["tax"],
                "sut_ret_value_assert_count": 1,
            },
            "T_killer": {
                "test_code_normalized": "assert order.discount == 42 and boundary == 1",
                "observed_return_fields": ["discount"],
                "sut_ret_value_assert_count": 2,
            },
        }
        calls = []

        def probe(tid, queried):
            calls.append((tid, queried.site_id))
            return sv.OUTCOME_ASSERT_KILL if tid == "T_killer" else sv.OUTCOME_SURVIVED

        matrix, stats = sv.schedule_dual_axis_probes(
            [site],
            {"s_fixed": ["T_mock", "T_unrelated", "T_killer"]},
            tests,
            site_survival_scores={"s_fixed": 0.8},
            probe_fn=probe,
        )
        self.assertEqual(stats["inner_orders"]["s_fixed"], ["T_killer", "T_unrelated", "T_mock"])
        self.assertEqual(stats["probes_executed"], 1)
        self.assertEqual(stats["total_possible_probes"], 3)
        self.assertEqual(stats["probes_saved"], 2)
        self.assertEqual(stats["early_exited_sites"], ["s_fixed"])
        self.assertEqual(calls, [("T_killer", "s_fixed")])
        self.assertEqual(matrix.outcome("T_killer", "s_fixed"), sv.OUTCOME_ASSERT_KILL)

    def test_crash_kill_does_not_early_exit_and_preserves_guard_credit(self):
        sites = [
            sv.MutantSite("g_ret", "src/guard.py", 20, "return_value"),
            sv.MutantSite(
                "g_guard",
                "src/guard.py",
                21,
                "flip_branch",
                is_guard_fallthrough=True,
                guard_return_site_id="g_ret",
            ),
        ]
        tests = {"T1": {}, "T2": {}, "T3": {}}
        calls = []

        def probe(tid, site):
            calls.append((tid, site.site_id))
            if site.site_id == "g_guard":
                if tid == "T1":
                    return sv.OUTCOME_CRASH_KILL
                return sv.OUTCOME_SURVIVED
            if site.site_id == "g_ret" and tid == "T1":
                return sv.OUTCOME_ASSERT_KILL
            return sv.OUTCOME_SURVIVED

        matrix, stats = sv.schedule_dual_axis_probes(
            sites,
            {"g_guard": ["T1", "T2"], "g_ret": ["T1"]},
            tests,
            site_survival_scores={"g_guard": 0.9, "g_ret": 0.1},
            probe_fn=probe,
        )
        self.assertEqual(stats["probes_executed"], 3)
        self.assertEqual(stats["early_exited_sites"], ["g_ret"])
        self.assertIn(("T2", "g_guard"), calls)
        evaluation = stats["evaluation"]
        self.assertEqual(evaluation["checked_reasons"]["g_guard"], "guard_fallthrough_credit")
        self.assertEqual(evaluation["checked_by"]["g_guard"], ["T1"])
        self.assertEqual(evaluation["checked_reasons"]["g_ret"], "assert_kill")

        calls.clear()

        def probe_later_assert(tid, site):
            calls.append((tid, site.site_id))
            if site.site_id == "g_guard":
                if tid == "T1":
                    return sv.OUTCOME_CRASH_KILL
                if tid == "T2":
                    return sv.OUTCOME_ASSERT_KILL
                return sv.OUTCOME_SURVIVED
            return sv.OUTCOME_SURVIVED

        matrix2, stats2 = sv.schedule_dual_axis_probes(
            [sites[1]],
            {"g_guard": ["T1", "T2", "T3"]},
            tests,
            site_survival_scores={"g_guard": 0.9},
            probe_fn=probe_later_assert,
        )
        self.assertEqual(stats2["probes_executed"], 2)
        self.assertEqual(stats2["early_exited_sites"], ["g_guard"])
        self.assertEqual(calls, [("T1", "g_guard"), ("T2", "g_guard")])
        self.assertEqual(matrix2.outcome("T2", "g_guard"), sv.OUTCOME_ASSERT_KILL)

    def test_stop_on_first_assert_kill_false_runs_all_reaching_tests(self):
        sites = [
            sv.MutantSite("s1", "src/x.py", 1, "other_op"),
            sv.MutantSite("s2", "src/x.py", 2, "other_op"),
        ]
        matrix, stats = sv.schedule_dual_axis_probes(
            sites,
            {"s1": ["T1", "T2"], "s2": ["T1", "T2"]},
            {},
            site_survival_scores={},
            probe_fn=lambda tid, site: sv.OUTCOME_ASSERT_KILL,
            stop_on_first_assert_kill=False,
        )
        self.assertEqual(stats["probes_executed"], 4)
        self.assertEqual(stats["total_possible_probes"], 4)
        self.assertEqual(stats["probes_saved"], 0)
        self.assertEqual(stats["early_exited_sites"], [])
        self.assertEqual(len(matrix.tests()), 2)
        self.assertEqual(len(matrix.rows()["T1"]), 2)

    def test_sparse_inputs_and_none_scores_are_deterministic(self):
        sites = [sv.MutantSite("s1", "src/x.py", 1, "unknown_op")]
        kwargs = {
            "sites": sites,
            "reach_map": {},
            "test_records": {},
            "site_survival_scores": None,
            "probe_fn": lambda tid, site: sv.OUTCOME_SURVIVED,
        }
        _, stats_a = sv.schedule_dual_axis_probes(**kwargs)
        _, stats_b = sv.schedule_dual_axis_probes(**kwargs)
        self.assertEqual(stats_a, stats_b)
        self.assertEqual(stats_a["probes_executed"], 0)
        self.assertEqual(stats_a["total_possible_probes"], 0)
        self.assertEqual(stats_a["probes_saved"], 0)
        self.assertEqual(stats_a["outer_order"], ["s1"])
        self.assertEqual(stats_a["inner_orders"], {"s1": []})
        self.assertIn("checked_sites", stats_a["evaluation"])

        _, sparse_stats = sv.schedule_dual_axis_probes(
            sites,
            {"s1": ["T_missing"]},
            {},
            site_survival_scores=None,
            probe_fn=lambda tid, site: sv.OUTCOME_SURVIVED,
        )
        self.assertEqual(sparse_stats["inner_orders"], {"s1": ["T_missing"]})
        self.assertEqual(sparse_stats["probes_executed"], 1)
        with self.assertRaises(ValueError):
            sv.schedule_dual_axis_probes(sites, {}, {}, probe_fn=None)


if __name__ == "__main__":
    unittest.main()
