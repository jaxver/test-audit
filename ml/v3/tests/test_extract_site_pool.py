#!/usr/bin/env python3
"""Unit tests for ml/v3/extract_site_pool.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "v2"))
sys.path.insert(0, str(HERE.parent.parent / "mining"))

import extract_site_pool as esp  # noqa: E402


class TestZeroLeakage(unittest.TestCase):
    def test_accepts_disjoint(self):
        kept = [{"id": "a1", "repo_id": "repo_a"}]
        canary = [{"id": "b1", "repo_id": "repo_b"}]
        esp.assert_zero_leakage(kept, canary, {"repo_c"})

    def test_raises_on_canary_id_overlap(self):
        kept = [{"id": "shared", "repo_id": "repo_a"}]
        canary = [{"id": "shared", "repo_id": "repo_b"}]
        with self.assertRaises(AssertionError):
            esp.assert_zero_leakage(kept, canary)

    def test_raises_on_canary_repo_overlap(self):
        kept = [{"id": "a1", "repo_id": "repo_a"}]
        canary = [{"id": "a2", "repo_id": "repo_a"}]
        with self.assertRaises(AssertionError):
            esp.assert_zero_leakage(kept, canary)

    def test_raises_on_exclude_repo_overlap(self):
        kept = [{"id": "a1", "repo_id": "repo_a"}]
        with self.assertRaises(AssertionError):
            esp.assert_zero_leakage(kept, [], {"repo_a"})

    def test_raises_on_site_row_id_overlap(self):
        kept = [{"row_id": "shared#0", "repo_id": "repo_a"}]
        canary = [{"id": "shared", "repo_id": "repo_b"}]
        with self.assertRaises(AssertionError):
            esp.assert_zero_leakage(kept, canary)


class TestAlignMutCharSpan(unittest.TestCase):
    def test_python_exact_relative_line(self):
        code = "def f(x):\n    if x > 0:\n        return x + 1\n    return 0\n"
        span = esp.align_mut_char_span(code, [10, 13], 11, before="x > 0")
        self.assertIsNotNone(span)
        self.assertEqual(code[span[0]:span[1]], "x > 0")

    def test_csharp_exact_relative_line(self):
        code = "public int Count(IList<int> items)\n{\n    if (items.Count <= 0) return 0;\n    return items.Count;\n}\n"
        span = esp.align_mut_char_span(code, [100, 104], 102, before="items.Count <= 0")
        self.assertIsNotNone(span)
        self.assertEqual(code[span[0]:span[1]], "items.Count <= 0")

    def test_typescript_exact_relative_line(self):
        code = "export function parse(v: string) {\n  if (v === null) return [];\n  return v.split(',');\n}\n"
        span = esp.align_mut_char_span(code, [40, 43], 41, before="v === null")
        self.assertIsNotNone(span)
        self.assertEqual(code[span[0]:span[1]], "v === null")

    def test_rust_exact_relative_line(self):
        code = "pub fn check(items: &[u8]) -> bool {\n    if items.len() > 0 {\n        return true;\n    }\n    false\n}\n"
        span = esp.align_mut_char_span(code, [7, 12], 8, before="items.len() > 0")
        self.assertIsNotNone(span)
        self.assertEqual(code[span[0]:span[1]], "items.len() > 0")

    def test_fallback_unique_substring_when_line_drifts(self):
        code = "def f(x):\n    return x + 1\n"
        # wrong line offset: line 99 is out of range; unique token still resolves
        span = esp.align_mut_char_span(code, [10, 11], 99, before="x + 1")
        self.assertIsNotNone(span)
        self.assertEqual(code[span[0]:span[1]], "x + 1")

    def test_fallback_when_before_not_on_relative_line(self):
        code = "def f(x):\n    y = x + 1\n    return y\n"
        span = esp.align_mut_char_span(code, [10, 12], 11, before="y + 2")
        self.assertIsNone(span)
        span2 = esp.align_mut_char_span(code, [10, 12], 11, before="x + 1")
        self.assertEqual(code[span2[0]:span2[1]], "x + 1")

    def test_none_when_unalignable(self):
        code = "def f(x):\n    return x\n"
        self.assertIsNone(esp.align_mut_char_span(code, [10, 11], 10, before="missing_token"))
        self.assertIsNone(esp.align_mut_char_span("", [1, 2], 1, before="x"))
        # ambiguous duplicate elsewhere and not on declared line -> do not guess
        dup = "def f():\n    a = x\n    b = x\n"
        self.assertIsNone(esp.align_mut_char_span(dup, [1, 2], 1, before="x"))

    def test_empty_before_uses_stripped_line_span(self):
        code = "def f(x):\n    return x  \n"
        span = esp.align_mut_char_span(code, [10, 11], 11, before="")
        self.assertIsNotNone(span)
        self.assertEqual(code[span[0]:span[1]], "return x")


class TestInferredKillSites(unittest.TestCase):
    def _check_spans(self, code, sites):
        for s in sites:
            start, end = s["mut_char_span"]
            self.assertTrue(0 <= start < end <= len(code))
            self.assertEqual(code[start:end], s["before"])
            self.assertGreaterEqual(s["mut_rel_line"], 0)

    def test_python_ignores_comments_and_caps(self):
        code = (
            "def f(x):\n"
            "    # return 999\n"
            "    if x > 0:\n"
            "        return x + 1\n"
            "    return 0\n"
        )
        sites = esp.extract_inferred_kill_sites(code, "python", 2)
        self.assertLessEqual(len(sites), 2)
        self.assertEqual(len(sites), 2)
        self._check_spans(code, sites)
        for s in sites:
            self.assertNotIn("999", s["before"])
            self.assertNotEqual(s["mut_rel_line"], 1)

    def test_csharp_ignores_comments(self):
        code = (
            "public int Run(int count)\n"
            "{\n"
            "    // if (count < 0) return -1;\n"
            "    if (count <= 0) return 0;\n"
            "    return count;\n"
            "}\n"
        )
        sites = esp.extract_inferred_kill_sites(code, "csharp", 5)
        self.assertTrue(sites)
        self._check_spans(code, sites)
        self.assertTrue(any(s["before"] == "<=" and s["after"] == "<" for s in sites))
        for s in sites:
            self.assertNotEqual(s["mut_rel_line"], 2)

    def test_typescript_ignores_comments(self):
        code = (
            "export function ok(a: number, b: number): boolean {\n"
            "  // const dead = a === b;\n"
            "  const same = a === b;\n"
            "  return same;\n"
            "}\n"
        )
        sites = esp.extract_inferred_kill_sites(code, "typescript", 5)
        self.assertTrue(sites)
        self._check_spans(code, sites)
        self.assertTrue(any(s["before"] == "===" and s["after"] == "!==" for s in sites))
        for s in sites:
            self.assertNotEqual(s["mut_rel_line"], 1)

    def test_rust_ignores_comments(self):
        code = (
            "pub fn check(items: &[u8]) -> bool {\n"
            "    // if items.len() < 1 { return false; }\n"
            "    if items.len() > 0 {\n"
            "        return true;\n"
            "    }\n"
            "    false\n"
            "}\n"
        )
        sites = esp.extract_inferred_kill_sites(code, "rust", 6)
        self.assertTrue(sites)
        self._check_spans(code, sites)
        self.assertTrue(any(s["before"] == ">" and s["after"] == ">=" for s in sites))
        for s in sites:
            self.assertNotEqual(s["mut_rel_line"], 1)

    def test_cap_zero_and_respects_cap(self):
        code = "def f(a, b):\n    return a + b if a > 0 and b > 0 else 0\n"
        self.assertEqual(esp.extract_inferred_kill_sites(code, "python", 0), [])
        sites = esp.extract_inferred_kill_sites(code, "python", 1)
        self.assertEqual(len(sites), 1)
        self.assertEqual(esp.extract_inferred_kill_sites("", "python", 3), [])


class TestEquivalenceBuckets(unittest.TestCase):
    def test_capacity_hint(self):
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "csharp", "before": "new List<int>()", "after": "new List<int>(capacity)"}), "capacity_hint")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "csharp", "before": "items.EnsureCapacity(n)", "after": "items.EnsureCapacity(n + 1)"}), "capacity_hint")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "rust", "before": "Vec::new()", "after": "Vec::with_capacity(n)"}), "capacity_hint")

    def test_logging_telemetry(self):
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "csharp", "before": "ILogger logger", "after": 'logger.LogInformation("x")'}), "logging_telemetry")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "rust", "before": 'tracing::info!("a")', "after": 'tracing::debug!("b")'}), "logging_telemetry")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "typescript", "before": "console.log(a)", "after": "console.log(b)"}), "logging_telemetry")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "python", "before": "print(a)", "after": "print(b)"}), "logging_telemetry")

    def test_idempotent_clamp(self):
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "rust", "before": "x.clamp(0, 255)", "after": "x"}), "idempotent_clamp")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "csharp", "before": "Math.Min(a, b)", "after": "a"}), "idempotent_clamp")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "python", "before": "min(a, b)", "after": "a"}), "idempotent_clamp")

    def test_formatting_whitespace(self):
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "python", "before": "return   x", "after": "return x"}), "formatting_whitespace")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "csharp", "before": '"Error: {0}"', "after": '"Error: {1}"'}), "formatting_whitespace")

    def test_early_guard_negative_test(self):
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "rust", "sut_s_count": 1, "op": "return_replace", "before": "compute(x)", "after": "None"}),
            "early_guard_negative_test")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "csharp", "sut_s_count": 1, "before": "value", "after": "null"}),
            "early_guard_negative_test")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "rust", "sut_s_count": 1, "before": "value", "after": "Err(e)"}),
            "early_guard_negative_test")
        # S != 1 is not an early-guard S==1 equivalence
        self.assertNotEqual(esp.classify_equivalence_bucket(
            {"language": "rust", "sut_s_count": 2, "before": "compute(x)", "after": "None"}),
            "early_guard_negative_test")

    def test_boundary_zero_equiv(self):
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "csharp", "before": "if (x <= 0)", "after": "if (x < 0)"}), "boundary_zero_equiv")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "rust", "before": "items.len() > 0", "after": "items.len() >= 0"}), "boundary_zero_equiv")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "python", "before": 's != ""', "after": 's == ""'}), "boundary_zero_equiv")

    def test_likely_true_behavioral(self):
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "python", "before": "a + b", "after": "a - b"}), "likely_true_behavioral")
        self.assertEqual(esp.classify_equivalence_bucket(
            {"language": "typescript", "before": "a === b", "after": "a !== b"}), "likely_true_behavioral")


class TestBuildSitePoolEndToEnd(unittest.TestCase):
    def test_build_site_pool_provenance_and_audit(self):
        py_code = "def f(x):\n    if x > 0:\n        return x + 1\n    return 0\n"
        rs_code = "pub fn check(items: &[u8]) -> bool {\n    if items.len() > 0 {\n        return true;\n    }\n    false\n}\n"
        cs_code = "public int Count(IList<int> items)\n{\n    if (items.Count <= 0) return 0;\n    return items.Count;\n}\n"

        rows = [
            {
                "id": "row_py", "label": "DEFECT", "language": "python",
                "repo_id": "repo_py",
                "sac_counts": {"S": 2, "A": 1, "C": 0, "vb_valid": 3},
                "stats": {"S": 2, "A": 1, "C": 0, "vb_valid": 3, "surviving_diffs": [
                    {"file": "pkg/mod.py", "line": 11, "op": "comparison", "before": "x > 0", "after": "x <= 0"},
                    {"file": "pkg/mod.py", "line": 12, "op": "return_replace", "before": "x + 1", "after": "x - 1"},
                ]},
                "record": {
                    "repo_id": "repo_py", "language": "python", "test_id": "test_mod.py::test_f",
                    "sut_line_span": [10, 13],
                    "resolved_sut": [{"path": "pkg/mod.py", "symbol": "f", "line_span": [10, 13], "code": py_code}],
                },
            },
            {
                "id": "row_rs", "label": "OK", "language": "rust",
                "repo_id": "repo_rs",
                "sac_counts": {"S": 0, "A": 2, "C": 0, "vb_valid": 4},
                "stats": {"S": 0, "A": 2, "C": 0, "vb_valid": 4, "surviving_diffs": []},
                "record": {
                    "repo_id": "repo_rs", "language": "rust", "test_id": "tests::check",
                    "sut_line_span": [7, 12], "sut_file_path": "src/lib.rs",
                    "resolved_sut": [{"path": "src/lib.rs", "symbol": "check", "line_span": [7, 12], "code": rs_code}],
                },
            },
            {
                "id": "row_cs", "label": "DEFECT", "language": "csharp",
                "repo_id": "repo_cs",
                "sac_counts": {"S": 1, "A": 0, "C": 1, "vb_valid": 2},
                "stats": {"S": 1, "A": 0, "C": 1, "vb_valid": 2, "surviving_diffs": [
                    {"file": "src/Count.cs", "line": 102, "op": "comparison", "before": "items.Count <= 0", "after": "items.Count < 0"},
                ]},
                "record": {
                    "repo_id": "repo_cs", "language": "csharp", "test_id": "CountTests.Count",
                    "sut_file_path": "src/Count.cs", "sut_line_span": [100, 104],
                    "resolved_sut": [{"path": "src/Count.cs", "symbol": "Count", "line_span": [100, 104], "code": cs_code}],
                },
            },
        ]

        sites, audit = esp.build_site_pool(rows, canary_rows=[], exclude_repos=())

        self.assertEqual(len(sites), 5)
        for site in sites:
            self.assertEqual(tuple(site.keys()), esp.SITE_KEYS)
        logged = [s for s in sites if s["provenance"] == "logged_survivor"]
        inferred = [s for s in sites if s["provenance"] == "inferred_s0_kill"]
        self.assertEqual(len(logged), 3)
        self.assertEqual(len(inferred), 2)
        self.assertTrue(all(s["verdict"] == "SURVIVED" for s in logged))
        self.assertTrue(all(s["verdict"] == "KILLED" for s in inferred))
        # infer cap is min(A=2, vb_valid=4) == 2 and never over-emits
        self.assertTrue(all(s["row_id"] == "row_rs" for s in inferred))
        for s in logged:
            self.assertIsNotNone(s["mut_char_span"])
        for s in sites:
            if s["mut_char_span"]:
                start, end = s["mut_char_span"]
                self.assertLess(start, end)

        # audit structure
        self.assertEqual(audit["schema"], "v3_site_equiv_audit_v1")
        for section in ("overall", "csharp_rust_s1_defects"):
            self.assertIn(section, audit)
            self.assertEqual(set(audit[section]["buckets"].keys()), set(esp.EQUIV_BUCKETS))
        self.assertIn("by_language", audit)
        for lang_summary in audit["by_language"].values():
            self.assertEqual(set(lang_summary["buckets"].keys()), set(esp.EQUIV_BUCKETS))
        self.assertEqual(audit["overall"]["total"], 3)
        self.assertEqual(sum(b["count"] for b in audit["overall"]["buckets"].values()), 3)
        self.assertEqual(audit["by_language"]["python"]["total"], 2)
        self.assertEqual(audit["by_language"]["csharp"]["total"], 1)
        self.assertEqual(audit["csharp_rust_s1_defects"]["total"], 1)
        for bucket in esp.EQUIV_BUCKETS:
            self.assertLessEqual(len(audit["overall"]["buckets"][bucket]["samples"]), 5)
            self.assertIsInstance(audit["overall"]["buckets"][bucket]["pct"], float)

    def test_build_site_pool_rejects_canary_leak_and_excludes_repos(self):
        row = {
            "id": "r1", "label": "DEFECT", "language": "python", "repo_id": "repo_x",
            "sac_counts": {"S": 0, "A": 0, "C": 0}, "stats": {"S": 0, "A": 0, "C": 0},
            "record": {"repo_id": "repo_x", "language": "python", "test_id": "t",
                       "resolved_sut": [{"path": "a.py", "code": "def f():\n    return 1\n"}]},
        }
        canary = [{"id": "r2", "repo_id": "repo_x", "record": {"repo_id": "repo_x"}}]
        with self.assertRaises(AssertionError):
            esp.build_site_pool([row], canary_rows=canary)
        sites, _ = esp.build_site_pool([row], canary_rows=[], exclude_repos={"repo_x"})
        self.assertEqual(sites, [])

    def test_load_exclude_repos_text_and_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "excl.txt"
            p.write_text('# comment\nrepo_a\n{"repo_id": "repo_b"}\n', encoding="utf-8")
            self.assertEqual(esp.load_exclude_repos(p), {"repo_a", "repo_b"})


class TestMixedAndTwinRecovery(unittest.TestCase):
    def _parent_row(self, row_id="p1", repo_id="repo_a", code=None, **counts):
        code = code or "def f(x, y):\n    if x > y:\n        return y\n    return x\n"
        sac = {"S": 0, "A": 0, "C": 0}
        sac.update(counts)
        return {
            "id": row_id, "label": "DEFECT", "language": "python", "repo_id": repo_id,
            "sac_counts": sac, "stats": {**sac},
            "record": {
                "repo_id": repo_id, "language": "python", "test_id": "test_parent",
                "sut_line_span": [10, 14],
                "resolved_sut": [{"path": "pkg/m.py", "symbol": "f", "line_span": [10, 14], "code": code}],
            },
        }

    def test_strict_mixed_kill_excludes_survivor_line(self):
        code = "def f(x, y):\n    if x > y:\n        return y\n    return x\n"
        row = self._parent_row("r_mix", "repo_mix", code=code, S=1, A=2, C=0, vb_valid=3)
        row["stats"]["surviving_diffs"] = [
            {"file": "pkg/m.py", "line": 11, "op": "comparison", "before": "x > y", "after": "x <= y"},
        ]
        row["record"]["resolved_sut"][0]["line_span"] = [10, 14]
        row["record"]["sut_line_span"] = [10, 14]
        sites, audit = esp.build_site_pool([row])
        mixed = [s for s in sites if s["provenance"] == "inferred_mixed_kill"]
        self.assertEqual(len(mixed), 2)
        self.assertTrue(all(s["verdict"] == "KILLED" for s in mixed))
        self.assertTrue(all(s["scrub_tag"] == "NA_KILLED" for s in mixed))
        self.assertTrue(all(s["mut_rel_line"] != 1 for s in mixed))
        self.assertTrue(all(s["mut_line"] != 11 for s in mixed))
        self.assertTrue(all(s["row_id"] == "r_mix" for s in mixed))
        self.assertTrue(any(s["op"] == "return_replace" for s in mixed))
        self.assertEqual(audit["dual_label_sut_counts"]["overall"], 1)
        self.assertEqual(audit["dual_label_sut_counts"]["by_language"]["python"], 1)

    def test_mixed_ret_recovery(self):
        code = "def f(x, y):\n    if x > y:\n        return y\n    return x\n"
        row = self._parent_row("r_ret", "repo_ret", code=code, S=1, A=1, C=0, vb_valid=2,
                               ret_valid=2, ret_survived=1)
        row["stats"]["ret_valid"] = 2
        row["stats"]["ret_survived"] = 1
        row["stats"]["surviving_diffs"] = [
            {"file": "pkg/m.py", "line": 12, "op": "return_replace", "before": "y", "after": "None"},
        ]
        sites, _ = esp.build_site_pool([row])
        self.assertEqual([s for s in sites if s["provenance"] == "inferred_mixed_kill"], [])
        ret_sites = [s for s in sites if s["provenance"] == "inferred_mixed_kill_ret"]
        self.assertEqual(len(ret_sites), 1)
        self.assertEqual(ret_sites[0]["verdict"], "KILLED")
        self.assertEqual(ret_sites[0]["mut_rel_line"], 3)
        self.assertEqual(ret_sites[0]["op"], "return_replace")
        self.assertEqual(ret_sites[0]["scrub_tag"], "NA_KILLED")

    def test_contrastive_twins_emit_paired_flips_and_reject_leaks(self):
        parent = self._parent_row("p1", "repo_a")
        twin = {
            "id": "p1::weak_twin", "parent_id": "p1", "parent_test_id": "test_parent",
            "repo_id": "repo_a", "language": "python", "y": 1, "label": "DEFECT",
            "record": {
                "repo_id": "repo_a", "language": "python", "test_selector": "test_weak",
                "sut_line_span": [10, 14],
                "resolved_sut": [{"path": "pkg/m.py", "symbol": "f", "line_span": [10, 14],
                                  "code": parent["record"]["resolved_sut"][0]["code"]}],
            },
        }
        sites, audit = esp.build_site_pool([parent], contrastive_twins=[twin])
        flips = [s for s in sites if s["provenance"] == "contrastive_twin_flip"]
        self.assertEqual(len(flips), 2)
        by_verdict = {s["verdict"]: s for s in flips}
        self.assertEqual(set(by_verdict), {"KILLED", "SURVIVED"})
        self.assertEqual(by_verdict["KILLED"]["test_id"], "test_parent")
        self.assertEqual(by_verdict["SURVIVED"]["test_id"], "test_weak")
        self.assertEqual(by_verdict["KILLED"]["mut_char_span"], by_verdict["SURVIVED"]["mut_char_span"])
        self.assertEqual(by_verdict["KILLED"]["mut_rel_line"], by_verdict["SURVIVED"]["mut_rel_line"])
        self.assertEqual(by_verdict["SURVIVED"]["scrub_tag"], "TRUE_UNCHECKED_DEFECT")
        dual = audit["dual_label_sut_counts"]
        self.assertEqual(dual["overall"], 1)
        self.assertEqual(dual["by_language"], {"python": 1})
        self.assertEqual(dual["counts_by_provenance_and_language"]["contrastive_twin_flip"]["python"], 2)

        with self.assertRaises(AssertionError):
            esp.build_site_pool([parent], canary_rows=[{"id": "p1", "repo_id": "repo_b"}], contrastive_twins=[twin])
        with self.assertRaises(AssertionError):
            esp.build_site_pool([parent], exclude_repos={"repo_a"}, contrastive_twins=[twin])

        orphan = {**twin, "parent_id": "missing_parent"}
        sites2, _ = esp.build_site_pool([parent], contrastive_twins=[orphan])
        self.assertEqual([s for s in sites2 if s["provenance"] == "contrastive_twin_flip"], [])

    def test_audit_scrub_tag_counts_and_dual_label_counts_present(self):
        code = "def f(x):\n    if x > 0:\n        return x + 1\n    return 0\n"
        row = self._parent_row("r_audit", "repo_audit", code=code, S=1, A=0, C=1)
        row["stats"]["surviving_diffs"] = [
            {"file": "pkg/m.py", "line": 12, "op": "arithmetic", "before": "x + 1", "after": "x - 1"},
        ]
        sites, audit = esp.build_site_pool([row])
        self.assertIn("scrub_tag_counts", audit)
        self.assertEqual(set(audit["scrub_tag_counts"]["overall"].keys()), set(esp.SCRUB_TAGS))
        self.assertIn("python", audit["scrub_tag_counts"]["by_language"])
        self.assertIn("dual_label_sut_counts", audit)
        self.assertIn("overall", audit["dual_label_sut_counts"])
        self.assertIn("by_language", audit["dual_label_sut_counts"])
        self.assertIn("counts_by_provenance_and_language", audit["dual_label_sut_counts"])
        self.assertIn("logged_survivor", audit["counts_by_provenance_and_language"])
        for bucket in audit["overall"]["buckets"].values():
            for sample in bucket["samples"]:
                self.assertIn("equivalence_bucket", sample)
        self.assertEqual(len(sites), 1)
        self.assertIn(sites[0]["scrub_tag"], esp.SCRUB_TAGS)


class TestScrubTagClassification(unittest.TestCase):
    def test_equivalent_or_benign_including_empty_before(self):
        self.assertEqual(esp.classify_scrub_tag(
            {"verdict": "SURVIVED", "language": "rust", "before": "Vec::new()",
             "after": "Vec::with_capacity(n)"}), "EQUIVALENT_OR_BENIGN")
        rs_code = ("pub fn check(items: &[u8]) -> bool {\n"
                   "    if items.len() > 0 {\n"
                   "        return true;\n"
                   "    }\n"
                   "    false\n"
                   "}\n")
        rs_site = {"verdict": "SURVIVED", "language": "rust", "sut_s_count": 1,
                   "op": "FnValue", "before": "", "after": "true",
                   "mut_rel_line": 2, "mut_line": 9, "sut_span": [7, 12]}
        self.assertEqual(esp.classify_scrub_tag(rs_site, rs_code), "EQUIVALENT_OR_BENIGN")

        ts_code = ("export function ok(x: number): number {\n"
                   "  if (x > 0) {\n"
                   "    return x;\n"
                   "  }\n"
                   "  return 0;\n"
                   "}\n")
        ts_site = {"verdict": "SURVIVED", "language": "typescript", "sut_s_count": 1,
                   "op": "StringLiteral", "before": "", "after": "x", "mut_rel_line": 2}
        self.assertEqual(esp.classify_scrub_tag(ts_site, ts_code), "EQUIVALENT_OR_BENIGN")

    def test_out_of_scope_focused_test(self):
        self.assertEqual(esp.classify_scrub_tag(
            {"verdict": "SURVIVED", "language": "rust", "sut_s_count": 1,
             "op": "return_replace", "before": "value", "after": "None", "mut_rel_line": 1}),
            "OUT_OF_SCOPE_FOCUSED_TEST")
        code = "def parse(x):\n    if x <= 0:\n        return None\n    return x + 1\n"
        site = {"verdict": "SURVIVED", "language": "python", "sut_s_count": 2,
                "op": "arithmetic", "before": "x + 1", "after": "x - 1",
                "mut_rel_line": 3, "test_id": "test_parse_raises_on_invalid"}
        row = {"record": {"language": "python", "test_id": "test_parse_raises_on_invalid"}}
        self.assertEqual(esp.classify_scrub_tag(site, code, row), "OUT_OF_SCOPE_FOCUSED_TEST")

    def test_true_unchecked_defect_and_killed(self):
        code = "def parse(x):\n    if x <= 0:\n        return None\n    return x + 1\n"
        site = {"verdict": "SURVIVED", "language": "python", "sut_s_count": 2,
                "op": "arithmetic", "before": "x + 1", "after": "x - 1",
                "mut_rel_line": 3, "test_id": "test_parse_valid"}
        row = {"record": {"language": "python", "test_id": "test_parse_valid"}}
        self.assertEqual(esp.classify_scrub_tag(site, code, row), "TRUE_UNCHECKED_DEFECT")
        self.assertEqual(esp.classify_scrub_tag(
            {"verdict": "KILLED", "language": "python"}), "NA_KILLED")


class TestRealOutcomesOnly(unittest.TestCase):
    def _row(self, rid, lang, code, outcomes, *, s=1, a=1, c=1, path="src/ok.py"):
        rec = {
            "repo_id": "repo_x",
            "language": lang,
            "test_id": "t1",
            "test_selector": "tests::t1",
            "sut_file_path": path,
            "sut_line_span": [40, 45],
            "resolved_sut": [{"path": path, "code": code, "line_span": [40, 45]}],
        }
        return {
            "id": rid,
            "repo_id": "repo_x",
            "language": lang,
            "record": rec,
            "sac_counts": {"S": s, "A": a, "C": c},
            "stats": {
                "all_mutant_outcomes": outcomes,
                "surviving_diffs": [{"file": path, "line": 41, "op": "old_op", "before": "x", "after": "y"}],
            },
        }

    def test_real_outcomes_only_filters_and_never_infers(self):
        code = "export function ok(x: number): number {\n  if (x > 0) {\n    return x;\n  }\n  return 0;\n}\n"
        outcomes = [
            {"file": "./src/ok.ts", "line": 41, "op": "BooleanLiteral", "before": "", "after": "false", "verdict": "SURVIVED"},
            {"file": "src/ok.ts", "line": 41, "op": "BooleanLiteral", "before": "", "after": "false", "verdict": "ASSERT_KILL"},
            {"file": "src/ok.ts", "line": 42, "op": "ArithmeticOperator", "before": "", "after": "x - 1", "verdict": "CRASH_KILL"},
        ]
        row = self._row("r_ts", "typescript", code, outcomes, path="src/ok.ts")
        sites, audit = esp.build_site_pool([row], real_outcomes_only=True)
        self.assertEqual(len(sites), 2)
        provs = {s["provenance"] for s in sites}
        self.assertEqual(provs, {"real_survivor", "real_assert_kill"})
        verdicts = {s["verdict"] for s in sites}
        self.assertEqual(verdicts, {"SURVIVED", "KILLED"})
        self.assertFalse(any(s["provenance"] in (
            "inferred_s0_kill", "inferred_mixed_kill", "inferred_mixed_kill_ret", "contrastive_twin_flip"
        ) for s in sites))
        # empty-before TS rows align identically to the stripped source line for both classes
        spans = [tuple(s["mut_char_span"]) for s in sites]
        self.assertEqual(spans[0], spans[1])
        self.assertIsNotNone(sites[0]["mut_char_span"])
        start, end = sites[0]["mut_char_span"]
        self.assertEqual(code[start:end], "if (x > 0) {")
        self.assertIn("provenance_parity", audit)
        self.assertIn("op_jaccard", audit["provenance_parity"])

    def test_real_outcomes_only_python_and_ignores_logged_diffs(self):
        code = "def f(x):\n    if x > 0:\n        return x + 1\n    return 0\n"
        outcomes = [
            {"file": "src/ok.py", "line": 41, "op": "relational-flip", "before": "x > 0", "after": "x <= 0", "verdict": "SURVIVED"},
            {"file": "src/ok.py", "line": 41, "op": "relational-flip", "before": "x > 0", "after": "x <= 0", "verdict": "ASSERT_KILL"},
        ]
        row = self._row("r_py", "python", code, outcomes)
        sites, audit = esp.build_site_pool([row], real_outcomes_only=True)
        self.assertIn("provenance_parity", audit)
        self.assertEqual(sorted(s["provenance"] for s in sites), ["real_assert_kill", "real_survivor"])
        self.assertTrue(all(s["op"] == "relational-flip" for s in sites))
        self.assertEqual(sites[0]["mut_char_span"], sites[1]["mut_char_span"])
        # inferred S==0 kill row must emit nothing in real mode
        zero_row = self._row("r_zero", "python", code, [], s=0, a=2, c=0)
        sites2, _ = esp.build_site_pool([zero_row], real_outcomes_only=True)
        self.assertEqual(sites2, [])


class TestAuditProvenanceParity(unittest.TestCase):
    def _site(self, rid, verdict, op, span, lang="python", tag="TRUE_UNCHECKED_DEFECT"):
        return {
            "row_id": rid, "verdict": verdict, "op": op, "language": lang,
            "mut_char_span": span, "scrub_tag": tag,
        }

    def test_clean_parity_detected(self):
        sites = [
            self._site("r1", "SURVIVED", "relational-flip", [10, 15]),
            self._site("r1", "SURVIVED", "return_replace", [20, 25]),
            self._site("r1", "KILLED", "relational-flip", [10, 15]),
            self._site("r1", "KILLED", "return_replace", [20, 26]),
            self._site("r1", "SURVIVED", "x", [10, 15], tag="EQUIVALENT_OR_BENIGN"),
        ]
        out = esp.audit_provenance_parity(sites)
        self.assertEqual(out["n_mixed_suts"], 1)
        self.assertEqual(out["n_mixed_suts_by_language"], {"python": 1})
        self.assertGreater(out["op_jaccard"], 0.5)
        self.assertTrue(0.6 <= out["span_len_ratio"] <= 1.6)
        self.assertGreater(out["shared_op_site_frac"], 0.0)
        self.assertEqual(out["ops_y1"], ["relational-flip", "return_replace"])
        self.assertEqual(out["ops_y0"], ["relational-flip", "return_replace"])

    def test_confounded_pool_detected(self):
        sites = [
            self._site("r2", "SURVIVED", "heap_heuristic", [10, 15]),
            self._site("r2", "KILLED", "mutate", [10, 15]),
        ]
        out = esp.audit_provenance_parity(sites)
        self.assertEqual(out["n_mixed_suts"], 1)
        self.assertEqual(out["op_jaccard"], 0.0)
        self.assertEqual(out["shared_op_site_frac"], 0.0)


class TestHarvestRealSites(unittest.TestCase):
    def _row(self, rid, repo, lang="python", s=1, a=1, c=0):
        rec = {"repo_id": repo, "language": lang, "test_id": rid, "test_selector": f"t::{rid}"}
        return {"id": rid, "repo_id": repo, "language": lang, "record": rec,
                "sac_counts": {"S": s, "A": a, "C": c}}

    def test_select_climb_mixed_repos_filters_ranks_and_caps(self):
        import harvest_real_sites as hrs
        rows = [
            self._row("a1", "repo_a"), self._row("a2", "repo_a"), self._row("a3", "repo_a"),
            self._row("b1", "repo_b"),
            self._row("c1", "repo_c", s=1, a=0),  # not mixed
            self._row("d1", "repo_canary"),
            self._row("e1", "repo_excl"),
            self._row("f1", "repo_done"),
            self._row("g1", "repo_ts", lang="typescript"),
        ]
        selected = hrs.select_climb_mixed_repos(
            rows, "python",
            canary_repos={"repo_canary"},
            exclude_repos={"repo_excl"},
            done_repos={"repo_done"},
            max_repos=1,
            max_tests_per_repo=2,
        )
        self.assertEqual([s["repo_id"] for s in selected], ["repo_a"])
        self.assertEqual(len(selected[0]["rows"]), 2)
        # rank by mixed count, cap by max_repos
        selected2 = hrs.select_climb_mixed_repos(rows, "python", canary_repos={"repo_canary"},
                                                 exclude_repos={"repo_excl"}, max_repos=3, max_tests_per_repo=2)
        self.assertEqual([s["repo_id"] for s in selected2], ["repo_a", "repo_b", "repo_done"])
        self.assertEqual(len(selected2[0]["rows"]), 2)
        selected3 = hrs.select_climb_mixed_repos(rows, "python", max_tests_per_repo=15)
        self.assertEqual(selected3[0]["repo_id"], "repo_a")
        self.assertEqual(len(selected3[0]["rows"]), 3)

    def test_harvest_repos_streams_done_file_and_cleans_temp_dirs(self):
        import harvest_real_sites as hrs
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_path = tmp_path / "harvested.jsonl"
            done_file = tmp_path / "done.txt"
            work_root = tmp_path / "work"
            seen_dirs: list[Path] = []

            def clone_fn(repo_id, dest_dir, timeout_s):
                repo_dir = Path(dest_dir) / "repo"
                repo_dir.mkdir(parents=True, exist_ok=True)
                seen_dirs.append(repo_dir)
                return repo_dir

            def mutator_fn(repo_id, rows, repo_dir, wr, timeout_s):
                self.assertTrue(Path(repo_dir).is_dir())
                return [{
                    "id": r["id"], "repo_id": repo_id, "language": "python",
                    "record": r["record"], "sac_counts": r["sac_counts"],
                    "stats": {"S": 1, "A": 1, "C": 0, "all_mutant_outcomes": [
                        {"file": "a.py", "line": 1, "op": "relational-flip", "before": "a > b",
                         "after": "a <= b", "verdict": "SURVIVED"},
                    ]},
                } for r in rows]

            repos = [{"repo_id": "repo_a", "rows": [self._row("a1", "repo_a")]}]
            from unittest import mock
            with mock.patch.object(hrs, "_resolve_py_venv", return_value=work_root / "venv"):
                summary = hrs.harvest_repos(
                    repos, "python",
                    out_path=out_path, done_file=done_file, work_root=work_root,
                    clone_fn=clone_fn, mutator_fn=mutator_fn, workers=1, min_free_gib=0.0,
                )
            self.assertEqual(summary["rows_emitted"], 1)
            lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["id"], "a1")
            self.assertEqual(lines[0]["stats"]["all_mutant_outcomes"][0]["verdict"], "SURVIVED")
            self.assertEqual(done_file.read_text(encoding="utf-8").strip(), "repo_a")
            self.assertEqual(list(work_root.iterdir()), [])

            # low disk guard stops cleanly without error
            out_path2 = tmp_path / "harvested2.jsonl"
            with mock.patch.object(hrs, "_resolve_py_venv", return_value=work_root / "venv"):
                summary2 = hrs.harvest_repos(
                    repos, "python",
                    out_path=out_path2, done_file=tmp_path / "done2.txt", work_root=work_root,
                    min_free_gib=1e9, clone_fn=clone_fn, mutator_fn=mutator_fn, workers=1,
                )
            self.assertTrue(summary2["stopped_low_disk"])
            self.assertEqual(summary2["rows_emitted"], 0)
            self.assertFalse(out_path2.exists())


class TestBehavioralOutcomesAndSpanPrecision(unittest.TestCase):
    def test_py_classify_excludes_non_behavioral_delete(self):
        import py_mutator
        summary = {"runnable": True, "mutants": [
            {"file": "a.py", "line": 1, "op": "relational-flip", "before": "x > 0", "after": "x <= 0", "outcome": "survived"},
            {"file": "a.py", "line": 2, "op": "return-constant", "before": "x", "after": "0", "outcome": "caught-assert"},
            {"file": "a.py", "line": 3, "op": "delete-statement", "before": "pass", "after": "", "outcome": "survived"},
            {"file": "a.py", "line": 4, "op": "relational-flip", "before": "a == b", "after": "a != b", "outcome": "caught-crash"},
        ]}
        _label, _reason, stats = py_mutator.classify_case_verdict(summary)
        outcomes = stats["all_mutant_outcomes"]
        self.assertEqual(len(outcomes), 3)
        self.assertNotIn("delete-statement", [o["op"] for o in outcomes])
        self.assertEqual({o["verdict"] for o in outcomes}, {"SURVIVED", "ASSERT_KILL", "CRASH_KILL"})

    def test_csharp_helper_behavioral_only(self):
        import csharp_mutator
        rec = {"sut_file_path": "src/A.cs"}
        self.assertIsNone(csharp_mutator._cs_all_outcome(
            rec, {"is_vb": False, "line": 3, "op": "delete-statement", "before": "x", "after": ""}, "S"))
        entry = csharp_mutator._cs_all_outcome(
            rec, {"is_vb": True, "line": 5, "op": "relational-flip", "before": "a > b", "after": "a <= b"}, "A")
        self.assertEqual(entry["verdict"], "ASSERT_KILL")
        self.assertEqual(entry["file"], "src/A.cs")
        self.assertIsNone(csharp_mutator._cs_all_outcome(
            rec, {"is_vb": True, "line": 5, "op": "relational-flip"}, "invalid"))

    def test_rust_schemata_excludes_deletion_and_carries_col_span(self):
        import rust_mutator
        from rust_schemata import SchemataOutcome
        outcomes = [
            SchemataOutcome({"file": "src/lib.rs", "span": {"start": {"line": 5, "column": 8}, "end": {"line": 5, "column": 14}},
                             "genre": "BinaryOperator", "replacement": "a <= b"}, "CaughtMutant", "A", 0.1),
            SchemataOutcome({"file": "src/lib.rs", "span": {"start": {"line": 6, "column": 1}, "end": {"line": 6, "column": 2}},
                             "genre": "FnValue", "replacement": "()"}, "MissedMutant", None, 0.1),
            SchemataOutcome({"file": "src/lib.rs", "span": {"start": {"line": 7, "column": 1}, "end": {"line": 7, "column": 2}},
                             "genre": "FnValue", "replacement": "0"}, "MissedMutant", None, 0.1),
        ]
        _label, _reason, stats = rust_mutator.parse_schemata_outcomes(outcomes, 0, rec={"test_selector": "t"})
        all_out = stats["all_mutant_outcomes"]
        self.assertEqual(len(all_out), 2)
        self.assertEqual([o["verdict"] for o in all_out], ["ASSERT_KILL", "SURVIVED"])
        self.assertEqual(all_out[0]["col_span"], [8, 14])
        self.assertEqual(all_out[0]["loc"]["start"]["line"], 5)

    def test_vitest_stryker_statuses_and_col_span(self):
        import vitest_mutator
        report = {
            "testFiles": {"t.ts": {"tests": [{"id": "t1", "name": "does x"}]}},
            "files": {"src/a.ts": {"mutants": [
                {"status": "Survived", "mutatorName": "RelationalOperator", "replacement": "a <= b",
                 "location": {"start": {"line": 3, "column": 4}, "end": {"line": 3, "column": 10}},
                 "coveredBy": ["t1"], "killedBy": []},
                {"status": "Killed", "mutatorName": "RelationalOperator", "replacement": "a >= b",
                 "statusReason": "AssertionError: expected 1 to be 2",
                 "location": {"start": {"line": 3, "column": 12}, "end": {"line": 3, "column": 18}},
                 "coveredBy": ["t1"], "killedBy": ["t1"]},
                {"status": "Timeout", "mutatorName": "ArithmeticOperator", "replacement": "a - b",
                 "location": {"start": {"line": 4, "column": 1}, "end": {"line": 4, "column": 6}},
                 "coveredBy": ["t1"], "killedBy": []},
                {"status": "RuntimeError", "mutatorName": "ArithmeticOperator", "replacement": "a * b",
                 "coveredBy": ["t1"], "killedBy": []},
                {"status": "Pending", "mutatorName": "ArithmeticOperator", "replacement": "a / b",
                 "coveredBy": ["t1"], "killedBy": []},
                {"status": "NoCoverage", "mutatorName": "ArithmeticOperator", "replacement": "a % b",
                 "coveredBy": ["t1"], "killedBy": []},
                {"status": "Survived", "mutatorName": "BlockStatement", "replacement": "{}",
                 "location": {"start": {"line": 6, "column": 1}, "end": {"line": 6, "column": 3}},
                 "coveredBy": ["t1"], "killedBy": []},
                {"status": "Survived", "mutatorName": "StringLiteral", "replacement": '""',
                 "coveredBy": ["t1"], "killedBy": []},
            ]}},
        }
        skipped: list[dict] = []
        rows = vitest_mutator.parse_stryker_report(report, "repo_x", skipped_out=skipped)
        emitted = rows or skipped
        self.assertEqual(len(emitted), 1)
        outcomes = emitted[0]["stats"]["all_mutant_outcomes"]
        self.assertEqual([o["verdict"] for o in outcomes], ["SURVIVED", "ASSERT_KILL", "CRASH_KILL"])
        self.assertEqual(outcomes[0]["col_span"], [4, 10])
        self.assertEqual(outcomes[1]["col_span"], [12, 18])
        self.assertEqual(outcomes[2]["col_span"], [1, 6])
        self.assertTrue(all(o["op"] != "BlockStatement" for o in outcomes))

    def test_align_col_span_and_identical_for_both_classes(self):
        code = "export function ok(x: number) {\n  if (a > 0 && b < 5) {\n    return x;\n  }\n  return 0;\n}\n"
        span = esp.align_mut_char_span(code, [40, 45], 41, before="", after="", col_span=[7, 12])
        self.assertIsNotNone(span)
        line_base = code.index("\n", 0) + 1
        self.assertEqual(span, [line_base + 6, line_base + 11])
        self.assertEqual(code[span[0]:span[1]], "a > 0")
        self.assertTrue(0 < span[0] < span[1] <= len(code))
        outcomes = [
            {"file": "./src/ok.ts", "line": 41, "op": "BooleanOperator", "before": "", "after": "false",
             "verdict": "SURVIVED", "col_span": [7, 12]},
            {"file": "src/ok.ts", "line": 41, "op": "BooleanOperator", "before": "", "after": "true",
             "verdict": "ASSERT_KILL", "col_span": [16, 21]},
        ]
        rec = {"repo_id": "r", "language": "typescript", "test_id": "t", "test_selector": "tests::t",
               "sut_file_path": "src/ok.ts", "sut_line_span": [40, 45],
               "resolved_sut": [{"path": "src/ok.ts", "code": code, "line_span": [40, 45]}]}
        row = {"id": "r1", "repo_id": "r", "language": "typescript", "record": rec,
               "sac_counts": {"S": 1, "A": 1, "C": 0}, "stats": {"all_mutant_outcomes": outcomes}}
        sites, _audit = esp.build_site_pool([row], real_outcomes_only=True)
        self.assertEqual(len(sites), 2)
        self.assertEqual(len({tuple(s["mut_char_span"]) for s in sites}), 2)
        self.assertEqual(sites[0]["sut_file"], "src/ok.ts")
        self.assertEqual(sites[1]["sut_file"], "src/ok.ts")
        self.assertEqual(code[sites[0]["mut_char_span"][0]:sites[0]["mut_char_span"][1]], "a > 0")
        self.assertEqual(code[sites[1]["mut_char_span"][0]:sites[1]["mut_char_span"][1]], "b < 5")

    def test_secondary_sut_span_selected_by_line(self):
        entry1 = {"path": "src/a.py", "code": "def a():\n    return 1\n", "line_span": [40, 45]}
        entry2 = {"path": "src/a.py", "code": "def b(x):\n    if x > 0:\n        return x\n", "line_span": [100, 105]}
        entries = [entry1, entry2]
        self.assertEqual(esp._match_sut_entry(entries, "src/a.py", 102)["line_span"], [100, 105])
        self.assertEqual(esp._match_sut_entry(entries, "src/a.py", 41)["line_span"], [40, 45])
        self.assertIsNone(esp._match_sut_entry(entries, "other.py", 102))
        rec = {"repo_id": "r", "language": "python", "test_id": "t", "test_selector": "tests::t",
               "sut_file_path": "src/a.py", "sut_line_span": [1, 3], "resolved_sut": entries}
        outcomes = [{"file": "src/a.py", "line": 102, "op": "relational-flip", "before": "x > 0",
                     "after": "x <= 0", "verdict": "SURVIVED"}]
        row = {"id": "r2", "repo_id": "r", "language": "python", "record": rec,
               "sac_counts": {"S": 1, "A": 0, "C": 0}, "stats": {"all_mutant_outcomes": outcomes}}
        sites, _ = esp.build_site_pool([row], real_outcomes_only=True)
        self.assertEqual(len(sites), 1)
        site = sites[0]
        self.assertEqual(site["sut_span"], [100, 105])
        self.assertEqual(site["mut_rel_line"], 2)
        s, e2 = site["mut_char_span"]
        self.assertEqual(entry2["code"][s:e2], "x > 0")

    def test_boundary_flip_off_by_one_is_true_unchecked(self):
        self.assertEqual(esp.classify_equivalence_bucket({"before": "x > a", "after": "x >= a"}), "likely_true_behavioral")
        code = "def f(x, a):\n    if x > a:\n        return x\n    return 0\n"
        site = {"verdict": "SURVIVED", "language": "python", "sut_s_count": 2,
                "op": "relational-flip", "before": "x > a", "after": "x >= a",
                "mut_rel_line": 1, "test_id": "test_ok"}
        row = {"record": {"language": "python", "test_id": "test_ok"}}
        self.assertEqual(esp.classify_scrub_tag(site, code, row), "TRUE_UNCHECKED_DEFECT")
        self.assertEqual(esp.classify_equivalence_bucket({"before": "x > 0", "after": "x >= 0"}), "boundary_zero_equiv")

    def test_survivor_only_audit_and_real_survivor_scrub_counts(self):
        code = "def f(x, a):\n    if x > a:\n        return x\n    return 0\n"
        outcomes = [
            {"file": "src/a.py", "line": 41, "op": "relational-flip", "before": "x > a", "after": "x >= a", "verdict": "SURVIVED"},
            {"file": "src/a.py", "line": 41, "op": "relational-flip", "before": "x > a", "after": "x >= a", "verdict": "ASSERT_KILL"},
        ]
        rec = {"repo_id": "r", "language": "python", "test_id": "test_ok", "test_selector": "tests::t",
               "sut_file_path": "src/a.py", "sut_line_span": [40, 45],
               "resolved_sut": [{"path": "src/a.py", "code": code, "line_span": [40, 45]}]}
        row = {"id": "r3", "repo_id": "r", "language": "python", "record": rec,
               "sac_counts": {"S": 1, "A": 1, "C": 0}, "stats": {"all_mutant_outcomes": outcomes}}
        _sites, audit = esp.build_site_pool([row], real_outcomes_only=True)
        self.assertEqual(audit["overall"]["total"], 1)
        self.assertEqual(audit["counts_by_provenance_and_language"]["real_survivor"]["python"], 1)
        self.assertEqual(sum(audit["scrub_tag_counts"]["overall"].values()), 1)


class TestHarvestFollowups(unittest.TestCase):
    def _row(self, rid, repo, lang="python", s=1, a=1, c=0):
        rec = {"repo_id": repo, "language": lang, "test_id": rid, "test_selector": f"t::{rid}"}
        return {"id": rid, "repo_id": repo, "language": lang, "record": rec,
                "sac_counts": {"S": s, "A": a, "C": c}}

    def test_read_mutator_rows_retains_skipped_with_outcomes(self):
        import harvest_real_sites as hrs
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mut_out = tmp_path / "m.jsonl"
            skipped = tmp_path / "s.jsonl"
            mut_out.write_text(json.dumps({"test_selector": "t1", "stats": {"all_mutant_outcomes": [{"op": "x"}]}}) + "\n", encoding="utf-8")
            skipped.write_text(
                json.dumps({"test_selector": "t2", "stats": {"all_mutant_outcomes": [{"op": "y"}]}}) + "\n"
                + json.dumps({"test_selector": "t3", "stats": {"all_mutant_outcomes": []}}) + "\n",
                encoding="utf-8",
            )
            rows = hrs._read_mutator_rows(mut_out, skipped)
            self.assertEqual([r["test_selector"] for r in rows], ["t1", "t2"])

    def test_harvest_one_drops_empty_outcomes(self):
        from unittest import mock

        import harvest_real_sites as hrs
        rows = [self._row("a1", "repo_a"), self._row("a2", "repo_a")]
        fake = [
            {"test_selector": "t::a1", "label": None, "stats": {"all_mutant_outcomes": []}},
            {"test_selector": "t::a2", "label": None, "stats": {"all_mutant_outcomes": [{"op": "relational-flip", "verdict": "ASSERT_KILL"}]}},
        ]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(hrs, "_run_upstream", return_value=fake):
            out = hrs._harvest_one("python", "repo_a", rows, Path(tmp), work_root=Path(tmp), timeout_s=10)
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["id"], "a2")
            self.assertEqual(out[0]["stats"]["all_mutant_outcomes"][0]["verdict"], "ASSERT_KILL")

    def test_include_pure_per_lang_sampling(self):
        import harvest_real_sites as hrs
        rows = [
            self._row("m1", "repo_m"),
            self._row("k1", "repo_k", s=0, a=2),
            self._row("k2", "repo_k2", s=0, a=1),
            self._row("v1", "repo_v", s=2, a=0),
            self._row("v2", "repo_v2", s=3, a=0),
        ]
        base = hrs.select_climb_mixed_repos(rows, "python")
        self.assertEqual([s["repo_id"] for s in base], ["repo_m"])
        sel = hrs.select_climb_mixed_repos(rows, "python", include_pure_per_lang=1, seed=0)
        ids = sorted(str(r["id"]) for spec in sel for r in spec["rows"])
        self.assertEqual(len(ids), 3)
        self.assertIn("m1", ids)
        kills = [i for i in ids if i.startswith("k")]
        survives = [i for i in ids if i.startswith("v")]
        self.assertEqual((len(kills), len(survives)), (1, 1))
        sel2 = hrs.select_climb_mixed_repos(rows, "python", include_pure_per_lang=1, seed=0)
        self.assertEqual(ids, sorted(str(r["id"]) for spec in sel2 for r in spec["rows"]))

    def test_cuda_visible_devices_set_unconditionally(self):
        import os
        import subprocess
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
        code = (f"import sys, os; sys.path.insert(0, {str(HERE.parent)!r}); "
                "import harvest_real_sites; print(os.environ['CUDA_VISIBLE_DEVICES'])")
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        self.assertEqual(proc.stdout.strip(), "")

    def test_repos_done_and_low_disk_accounting(self):
        import harvest_real_sites as hrs
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repos = [{"repo_id": "repo_a", "rows": [self._row("a1", "repo_a")]},
                     {"repo_id": "repo_b", "rows": [self._row("b1", "repo_b")]}]
            from unittest import mock
            with mock.patch.object(hrs, "_resolve_py_venv", return_value=tmp_path / "venv"):
                summary = hrs.harvest_repos(
                    repos, "python", out_path=tmp_path / "o.jsonl", done_file=tmp_path / "d.txt",
                    work_root=tmp_path / "w", min_free_gib=1e9, workers=1,
                )
            self.assertEqual(summary["repos_done"], 0)
            self.assertEqual(summary["skipped_low_disk"], 2)
            self.assertTrue(summary["stopped_low_disk"])

            def bad_clone(repo_id, dest_dir, timeout_s):
                raise RuntimeError("clone boom")

            with mock.patch.object(hrs, "_resolve_py_venv", return_value=tmp_path / "venv"):
                summary2 = hrs.harvest_repos(
                    repos[:1], "python", out_path=tmp_path / "o2.jsonl", done_file=tmp_path / "d2.txt",
                    work_root=tmp_path / "w", min_free_gib=0.0, workers=1, clone_fn=bad_clone,
                )
            self.assertEqual(summary2["repos_done"], 1)
            self.assertEqual(summary2["rows_emitted"], 0)
            self.assertTrue(summary2["errors"])
            self.assertEqual((tmp_path / "d2.txt").read_text(encoding="utf-8").strip(), "repo_a")
            self.assertEqual(list((tmp_path / "w").iterdir()), [])


class TestFinalBlockerFixes(unittest.TestCase):
    def test_py_venv_ready_helper(self):
        import py_mutator
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp)
            self.assertFalse(py_mutator.venv_is_ready(venv, None, False))
            (venv / "bin").mkdir()
            (venv / "bin" / "python").write_text("", encoding="utf-8")
            self.assertTrue(py_mutator.venv_is_ready(venv, venv, False))
            self.assertFalse(py_mutator.venv_is_ready(venv, None, False))
            (venv / ".ready").write_text("ok\n", encoding="utf-8")
            self.assertTrue(py_mutator.venv_is_ready(venv, None, False))
            self.assertTrue(py_mutator.venv_is_ready(venv, None, True))

    def test_resolve_py_venv_writes_ready_marker(self):
        import harvest_real_sites as hrs
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            venv = work_root / "py_harvest_venv"
            (venv / "bin").mkdir(parents=True)
            py = venv / "bin" / "python"
            py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            py.chmod(0o755)
            got = hrs._resolve_py_venv(work_root, None)
            self.assertEqual(got, venv)
            self.assertTrue((venv / ".ready").is_file())
            # explicit py_venv does not require .ready
            other = work_root / "other_venv"
            (other / "bin").mkdir(parents=True)
            opy = other / "bin" / "python"
            opy.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            opy.chmod(0o755)
            self.assertEqual(hrs._resolve_py_venv(work_root, str(other)), other)

    def test_harvest_repos_resolves_py_venv_once_across_workers(self):
        from unittest import mock

        import harvest_real_sites as hrs
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            calls = {"n": 0}

            def fake_resolve(work_root, py_venv):
                calls["n"] += 1
                return tmp_path / "venv"

            def fake_clone(repo_id, dest_dir, timeout_s):
                repo_dir = Path(dest_dir) / "repo"
                repo_dir.mkdir(parents=True, exist_ok=True)
                return repo_dir

            def fake_mut(repo_id, rows, repo_dir, wr, timeout_s):
                return []

            repos = [
                {"repo_id": "repo_a", "rows": [{"id": "a1", "record": {"test_selector": "t::a1"}}]},
                {"repo_id": "repo_b", "rows": [{"id": "b1", "record": {"test_selector": "t::b1"}}]},
            ]
            with mock.patch.object(hrs, "_resolve_py_venv", side_effect=fake_resolve):
                summary = hrs.harvest_repos(
                    repos, "python", out_path=tmp_path / "o.jsonl", work_root=tmp_path / "w",
                    workers=2, clone_fn=fake_clone, mutator_fn=fake_mut, min_free_gib=0.0,
                )
            self.assertEqual(calls["n"], 1)
            self.assertEqual(summary["repos_done"], 2)

    def test_ensure_node_deps_pm_and_failures(self):
        from unittest import mock

        import harvest_real_sites as hrs
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            (repo / "package.json").write_text(json.dumps({"devDependencies": {"vitest": "^1"}}), encoding="utf-8")
            # non-vitest repo fails before any install call
            bad = Path(tmp) / "bad"
            bad.mkdir()
            (bad / "package.json").write_text(json.dumps({"devDependencies": {}}), encoding="utf-8")
            with mock.patch.object(hrs.subprocess, "run") as run:
                with self.assertRaises(RuntimeError):
                    hrs._ensure_node_deps(bad, timeout_s=10)
                run.assert_not_called()

            # pnpm repo: install failure aborts without add
            (repo / "pnpm-lock.yaml").write_text("", encoding="utf-8")
            cmds: list[list[str]] = []

            def fail_install(cmd, **kwargs):
                cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 1, "", "boom")

            with mock.patch.object(hrs.subprocess, "run", side_effect=fail_install):
                with self.assertRaises(RuntimeError):
                    hrs._ensure_node_deps(repo, timeout_s=10)
            self.assertEqual(len(cmds), 1)
            self.assertEqual(cmds[0][:2], ["pnpm", "install"])

            # pnpm repo: uses pnpm add for stryker and requires node_modules/vitest
            cmds.clear()

            def ok_install(cmd, **kwargs):
                cmds.append(list(cmd))
                nm = repo / "node_modules"
                if "add" in cmd:
                    for pkg in ("@stryker-mutator/core", "@stryker-mutator/vitest-runner", "vitest"):
                        (nm / pkg).mkdir(parents=True, exist_ok=True)
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(hrs.subprocess, "run", side_effect=ok_install):
                hrs._ensure_node_deps(repo, timeout_s=10)
            self.assertEqual(cmds[0][:2], ["pnpm", "install"])
            self.assertEqual(cmds[1][:2], ["pnpm", "add"])
            self.assertEqual(cmds[1][0], "pnpm")
            self.assertTrue((repo / "node_modules" / "vitest").is_dir())

    def test_deadline_caps_subprocess_and_checks_expiry(self):
        from unittest import mock

        import harvest_real_sites as hrs
        past = __import__("time").monotonic() - 5
        hrs._DEADLINE_TLS.deadline = past
        try:
            with self.assertRaises(TimeoutError):
                hrs._check_deadline(past)
            with self.assertRaises(subprocess.TimeoutExpired):
                hrs._capped_subprocess_run(["echo", "hi"], timeout=10)
        finally:
            hrs._DEADLINE_TLS.deadline = None
        self.assertEqual(hrs._remaining_timeout(None, 30), 30)
        with self.assertRaises(TimeoutError):
            hrs._remaining_timeout(past, 30)
        future = __import__("time").monotonic() + 100
        horizon = __import__("time").monotonic() + 5
        hrs._DEADLINE_TLS.deadline = horizon
        calls: list[dict] = []

        def fake_orig(*args, **kwargs):
            calls.append(kwargs)
            return "ok"

        try:
            with mock.patch.object(hrs, "_ORIG_SUBPROCESS_RUN", side_effect=fake_orig):
                hrs._capped_subprocess_run(["echo"], timeout=100)
                hrs._capped_subprocess_run(["echo"])
        finally:
            hrs._DEADLINE_TLS.deadline = None
        self.assertLessEqual(calls[0]["timeout"], 5)
        self.assertGreater(calls[0]["timeout"], 0)
        self.assertLessEqual(calls[1]["timeout"], 5)
        self.assertGreater(future, past)
        # expired deadline skips upstream work before launching anything
        with self.assertRaises(TimeoutError):
            hrs._run_upstream("python", "r", [{"record": {"test_selector": "t"}}], Path("."),
                              work_root=Path("."), timeout_s=10, deadline=past)


if __name__ == "__main__":
    unittest.main()
