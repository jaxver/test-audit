#!/usr/bin/env python3
"""Unit tests for ml/v3/extract_site_pool.py."""

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "v2"))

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


if __name__ == "__main__":
    unittest.main()
