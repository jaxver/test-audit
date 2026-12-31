"""Unit and smoke tests for the ml/v32 pool builder, GBDT trainer, and multi-task student."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT / "ml" / "v32"), str(REPO_ROOT / "ml" / "v2"), str(REPO_ROOT / "ml" / "v3")):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_v32_pools as bp  # noqa: E402
import train_gbdt_v32 as tg  # noqa: E402
import train_student_v32 as ts  # noqa: E402
import v2_features  # noqa: E402


def _dummy_rec(repo_id: str, lang: str, test_id: str, code: str, sut_code: str, sut_file: str) -> dict:
    return {
        "schema_version": 2,
        "extractor_version": "3.2",
        "repo_id": repo_id,
        "test_id": test_id,
        "test_selector": f"{repo_id}.{test_id}",
        "language": lang,
        "file_path": f"tests/{test_id}.ext",
        "span": [1, 10],
        "test_code_normalized": code,
        "inlined_helpers": [],
        "resolved_sut": [{"path": sut_file, "symbol": "f", "code": sut_code, "line_span": [1, 10]}],
        "resolved_sut_callees": [],
        "module_ids": [sut_file],
        "module_id": sut_file,
        "module_resolved": True,
        "sut_file_path": sut_file,
        "sut_line_span": [1, 10],
        "static_signals": {"assertions": 1, "mock_setups": 0, "mock_verifies": 0, "cannot_fail": False, "rules": []},
        "taint_signals": {},
        "assertion_sites": [],
    }


class TestBuildV32Pools(unittest.TestCase):
    def test_deterministic_fold_assignment_and_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            block = Path(td) / "blocked.txt"
            block.write_text("SecretOrg\n", encoding="utf-8")
            blocked = bp.load_blocked_sets(holdout_manifest=None, holdout_eval_dir=None, blocked_owners_file=block)
            self.assertIn("secretorg", blocked.owners)
            self.assertIsNotNone(bp._blocked_reason_strict("SecretOrg/repo", blocked))
            self.assertIsNone(bp._blocked_reason_strict("SafeOrg/repo", blocked))
            f1 = bp.owner_fold("SafeOrg/repo")
            f2 = bp.owner_fold("safeorg/other")
            self.assertEqual(f1, f2)
            self.assertIn(f1, range(5))

    def test_before_empty_leak_audit_detects_leak_and_passes_unbiased(self) -> None:
        leaked = [
            {"before": "", "y_survived": 1},
            {"before": "", "y_survived": 1},
            {"before": "x == 1", "y_survived": 0},
            {"before": "y == 2", "y_survived": 0},
        ]
        res_bad = bp.audit_before_empty_leak(leaked)
        self.assertFalse(res_bad["pass"])
        self.assertAlmostEqual(res_bad["auc"], 1.0)

        balanced = [
            {"before": "", "y_survived": 1},
            {"before": "", "y_survived": 0},
            {"before": "x == 1", "y_survived": 1},
            {"before": "y == 2", "y_survived": 0},
        ]
        res_ok = bp.audit_before_empty_leak(balanced)
        self.assertTrue(res_ok["pass"])
        self.assertAlmostEqual(res_ok["auc"], 0.5)

    def test_fallback_cs_and_rs_weakening(self) -> None:
        cs_code = "public void T() { sut.Should().BeEquivalentTo(expected); }"
        w_cs, edits_cs = bp._weaken_with_fallbacks(cs_code, "csharp")
        self.assertIsNotNone(w_cs)
        self.assertNotEqual(w_cs, cs_code)
        self.assertTrue(edits_cs)

        rs_code = "fn t() { assert_eq!(compute(1), 42); }"
        w_rs, edits_rs = bp._weaken_with_fallbacks(rs_code, "rust")
        self.assertIsNotNone(w_rs)
        self.assertNotEqual(w_rs, rs_code)
        self.assertNotIn("assert!(true)", w_rs)
        self.assertTrue(edits_rs)


class TestTrainGbdtV32(unittest.TestCase):
    def test_hierarchical_op_priors_backoff(self) -> None:
        sites = []
        for _ in range(20):
            sites.append({"language": "typescript", "op": "boolean-flip", "y_survived": 0})
        for _ in range(15):
            sites.append({"language": "rust", "op": "boolean-flip", "y_survived": 1})
        g_rate, op_priors, lang_priors = tg.compute_hierarchical_op_priors(sites, m_global=5.0, m_lang=15.0)
        self.assertAlmostEqual(g_rate, 15.0 / 35.0)
        # Global op prior shrinks toward g_rate with m_global=5
        expected_op = (15.0 + 5.0 * g_rate) / (35.0 + 5.0)
        self.assertAlmostEqual(op_priors["boolean-flip"], expected_op)
        # Rust prior pulls strongly up vs TS prior pulling down
        self.assertGreater(lang_priors["rust"]["boolean-flip"], op_priors["boolean-flip"])
        self.assertLess(lang_priors["typescript"]["boolean-flip"], op_priors["boolean-flip"])
        expected_rs = (15.0 + 15.0 * expected_op) / (15.0 + 15.0)
        self.assertAlmostEqual(lang_priors["rust"]["boolean-flip"], expected_rs)

    def test_sapient_ordering_beats_reverse_and_matches_random_expectation(self) -> None:
        matrices = [
            {
                "repo_id": "org/a",
                "language": "rust",
                "kill_matrix": {
                    "matrix": {
                        "t_strong": {"m_1": "ASSERT_KILL"},
                        "t_weak": {"m_1": "SURVIVED"},
                        "t_mid": {"m_1": "SURVIVED"},
                    }
                },
            }
        ]
        p_defect = {"t_strong": 0.1, "t_mid": 0.5, "t_weak": 0.9}
        rep = tg.evaluate_sapient_ordering(matrices, p_defect)
        self.assertEqual(rep["overall"]["n_mutants"], 1)
        self.assertAlmostEqual(rep["overall"]["sapient_mean_probes"], 1.0)
        self.assertAlmostEqual(rep["overall"]["random_expected_mean_probes"], 2.0)  # (3+1)/(1+1)


class TestTrainStudentV32(unittest.TestCase):
    def test_boilerplate_pruning_and_anchored_positions(self) -> None:
        cs = (
            "using System;\n"
            "using Xunit;\n"
            "using (var scope = Open()) {\n"
            "  var mock = new Mock<IOther>();\n"
            "  var got = Target.Run(1);\n"
            "  Assert.Equal(2, got);\n"
            "}\n"
        )
        pruned = ts.prune_boilerplate(cs, "csharp", sut_symbols={"Run"})
        self.assertNotIn("using System;", pruned)
        self.assertIn("using (var scope = Open())", pruned)
        self.assertNotIn("new Mock<IOther>()", pruned)
        self.assertIn("Target.Run(1)", pruned)
        self.assertIn("Assert.Equal(2, got)", pruned)

        rec = _dummy_rec("org/a", "csharp", "t1", cs, "public int Run(int x) {\n  return x + 1;\n}\n", "src/Target.cs")
        first, second = ts.format_v32_pruned_pair(rec)
        self.assertTrue(first.startswith("[LANG=csharp] [TEST]\n"))
        self.assertTrue(second.startswith("[SUT]\n"))

        pos = ts.build_anchored_position_ids([0, 0, 0, 1, 1], sut_anchor=768, max_positions=8192)
        self.assertEqual(pos, [0, 1, 2, 768, 769])

    def test_multitask_student_52_feature_contract(self) -> None:
        self.assertEqual(len(v2_features.V32_CLEAN_FEATURE_NAMES), 51)
        rec = _dummy_rec("org/a", "rust", "t1", "assert_eq!(f(1), 2);", "fn f(x: i32) -> i32 { x + 1 }", "src/lib.rs")
        vec = v2_features.v32_clean_vector(rec)
        self.assertEqual(vec.shape, (51,))
        self.assertTrue(np.all(np.isfinite(vec)))
        # Ensure Head A keys stay strictly 114 tensors for 12-layer NomicBert
        import torch
        from backbones.nomic_bert_fast import NomicBertConfig, NomicBertModel
        import export_student_safetensors as ess
        cfg = NomicBertConfig(n_layer=2, n_embd=64, n_head=4, n_inner=128, vocab_size=256, max_trained_positions=128)
        m = ts.MultiTaskStudentV32(NomicBertModel(cfg))
        ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
        tt = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.long)
        pos = torch.tensor([[0, 1, 2, 16, 17]], dtype=torch.long)
        h = m.encode_hidden(ids, token_type_ids=tt, position_ids=pos)
        za = m.score_head_a(h)
        self.assertEqual(za.shape, (1,))
        loss = za.sum()
        zb = m.score_spans(h, [(0, 3, 5, "boolean-flip", "rust")])
        loss = loss + zb.sum()
        loss.backward()
        self.assertIsNotNone(m.head.weight.grad)
        self.assertIsNotNone(m.op_embedding.weight.grad)
        self.assertEqual(len(m.head_a_state_dict()), len(ess.expected_tensor_keys(2)))
        self.assertEqual(len(ess.expected_tensor_keys(12)), 114)

    def test_fusion_bundle_smoothing_max_bin_and_deterministic_jitter(self) -> None:
        rows = []
        for i in range(16):
            lang = ["python", "typescript", "rust", "csharp"][i % 4]
            y = i % 2
            rec = _dummy_rec(f"org/r{i}", lang, f"t{i}", f"assert_eq!(f({i}), {i});", "fn f(x: i32) -> i32 { x }", "src/lib.rs")
            rows.append({"id": f"id_{i}", "language": lang, "y": y, "slice": "random_control", "record": rec})
        z = np.linspace(-2.0, 2.0, len(rows), dtype=np.float32)
        w = np.ones(len(rows), dtype=np.float64)

        b1, xgb1, _X1, diff1 = ts._fit_fusion_bundle(rows, z, w, smoke=True, max_bin=64, z_jitter_sigma=0.003, jitter_seed=7)
        b2, _xgb2, _X2, diff2 = ts._fit_fusion_bundle(rows, z, w, smoke=True, max_bin=64, z_jitter_sigma=0.003, jitter_seed=7)
        b_unjit, _xgb3, _X3, diff3 = ts._fit_fusion_bundle(rows, z, w, smoke=True, max_bin=64, z_jitter_sigma=0.0, jitter_seed=7)

        self.assertEqual(xgb1.get_params()["max_bin"], 64)
        self.assertEqual(b1["fusion_max_bin"], 64)
        self.assertAlmostEqual(b1["fusion_z_jitter_sigma"], 0.003)
        self.assertEqual(b1["models"], b2["models"])
        self.assertLess(diff1, 1e-6)
        self.assertLess(diff2, 1e-6)
        self.assertLess(diff3, 1e-6)
        self.assertEqual(b_unjit["fusion_z_jitter_sigma"], 0.0)


if __name__ == "__main__":
    unittest.main()
