import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import distill_cross_5to1 as d5  # noqa: E402


class TestAssertDisjointCanary(unittest.TestCase):
    def test_disjoint_passes(self):
        train = [{"id": "a", "repo_id": "r1"}, {"id": "b", "repo_id": "r2"}]
        canary = [{"id": "c", "repo_id": "r3"}, {"id": "d", "repo_id": "r4"}]
        self.assertTrue(d5.assert_disjoint_canary(train, canary))

    def test_id_overlap_raises(self):
        train = [{"id": "a", "repo_id": "r1"}]
        canary = [{"id": "a", "repo_id": "r9"}]
        with self.assertRaises(AssertionError):
            d5.assert_disjoint_canary(train, canary)

    def test_repo_overlap_raises(self):
        train = [{"id": "a", "repo_id": "r1"}]
        canary = [{"id": "z", "repo_id": "r1"}]
        with self.assertRaises(AssertionError):
            d5.assert_disjoint_canary(train, canary)


class TestKDLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.z = torch.randn(6, requires_grad=True)
        self.t = torch.randn(6)
        self.y = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
        self.w = torch.tensor([1.0, 2.0, 1.5, 0.5, 1.0, 3.0])

    def test_alpha_one_is_smooth_l1(self):
        loss = d5.kd_loss(self.z, self.t, self.y, alpha_kd=1.0)
        expected = F.smooth_l1_loss(self.z, self.t)
        self.assertTrue(torch.allclose(loss, expected))

    def test_alpha_zero_is_bce(self):
        loss = d5.kd_loss(self.z, self.t, self.y, alpha_kd=0.0)
        expected = F.binary_cross_entropy_with_logits(self.z, self.y)
        self.assertTrue(torch.allclose(loss, expected))

    def test_alpha_07_combination_and_weighting(self):
        loss = d5.kd_loss(self.z, self.t, self.y, alpha_kd=0.7)
        expected = (0.7 * F.smooth_l1_loss(self.z, self.t)
                    + 0.3 * F.binary_cross_entropy_with_logits(self.z, self.y))
        self.assertTrue(torch.allclose(loss, expected))
        wloss = d5.kd_loss(self.z, self.t, self.y, alpha_kd=0.7, sample_weight=self.w)
        per = (0.7 * F.smooth_l1_loss(self.z, self.t, reduction="none")
               + 0.3 * F.binary_cross_entropy_with_logits(self.z, self.y, reduction="none"))
        wexpected = (per * self.w).sum() / self.w.sum()
        self.assertTrue(torch.allclose(wloss, wexpected))

    def test_gradients_are_finite(self):
        z = self.z.detach().clone().requires_grad_(True)
        loss = d5.kd_loss(z, self.t, self.y, alpha_kd=0.7, sample_weight=self.w)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum()), 0.0)


class TestCascadeScoreFixedTau(unittest.TestCase):
    @staticmethod
    def _scorers(p1_map, p2_map, calls=None):
        def s1(records):
            if calls is not None:
                calls.append(("s1", [r["id"] for r in records]))
            return np.array([p1_map[r["id"]] for r in records], dtype=np.float32)

        def s2(records):
            if calls is not None:
                calls.append(("s2", [r["id"] for r in records]))
            return np.array([p2_map[r["id"]] for r in records], dtype=np.float32)

        return s1, s2

    def test_zero_routed_rows_works_cleanly(self):
        records = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
        p1_map = {"a": 0.01, "b": 0.05, "c": 0.19}
        p2_map = {"a": 0.9, "b": 0.9, "c": 0.9}
        calls = []
        s1, s2 = self._scorers(p1_map, p2_map, calls)
        p1, p_final, routed = d5.cascade_score_fixed_tau(records, s1, s2, 0.20)
        self.assertFalse(routed.any())
        self.assertEqual(int(routed.sum()), 0)
        np.testing.assert_array_equal(p_final, p1)
        self.assertEqual([c[0] for c in calls], ["s1"])

    def test_mixed_rows_route_strictly_by_ge(self):
        records = [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}]
        p1_map = {"a": 0.05, "b": 0.20, "c": 0.15, "d": 0.40}
        p2_map = {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6}
        calls = []
        s1, s2 = self._scorers(p1_map, p2_map, calls)
        p1, p_final, routed = d5.cascade_score_fixed_tau(records, s1, s2, 0.20)
        np.testing.assert_array_equal(routed, np.array([False, True, False, True]))
        np.testing.assert_allclose(p_final, np.array([0.05, 0.8, 0.15, 0.6], np.float32))
        self.assertEqual(calls[-1], ("s2", ["b", "d"]))

    def test_single_row_matches_batched_bit_for_bit(self):
        records = [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}, {"id": "e"}]
        p1_map = {"a": 0.05, "b": 0.20, "c": 0.25, "d": 0.40, "e": 0.11}
        p2_map = {"a": 0.9, "b": 0.81, "c": 0.73, "d": 0.64, "e": 0.55}
        s1, s2 = self._scorers(p1_map, p2_map)
        p1_batch, pf_batch, routed_batch = d5.cascade_score_fixed_tau(records, s1, s2, 0.20)
        p1_single = np.zeros(len(records), np.float32)
        pf_single = np.zeros(len(records), np.float32)
        routed_single = np.zeros(len(records), bool)
        for i, rec in enumerate(records):
            p1i, pfi, ri = d5.cascade_score_fixed_tau([rec], s1, s2, 0.20)
            p1_single[i] = p1i[0]
            pf_single[i] = pfi[0]
            routed_single[i] = ri[0]
        np.testing.assert_array_equal(routed_batch, routed_single)
        np.testing.assert_array_equal(p1_batch, p1_single)
        max_abs_diff = float(np.max(np.abs(pf_batch - pf_single)))
        self.assertEqual(max_abs_diff, 0.0)


class TestComputeParityMetrics(unittest.TestCase):
    def test_synthetic_teacher_student(self):
        from sklearn.metrics import average_precision_score as ap

        teacher = np.array([0.90, 0.70, 0.20, 0.10, 0.60])
        student = np.array([0.85, 0.60, 0.30, 0.05, 0.55])
        y = np.array([1, 1, 0, 0, 1])
        m = d5.compute_parity_metrics(teacher, student, y, tau_block=0.65)
        self.assertEqual(m["n"], 5)
        self.assertEqual(m["pos"], 3)
        self.assertAlmostEqual(m["teacher_pr_auc"], float(ap(y, teacher)))
        self.assertAlmostEqual(m["student_pr_auc"], float(ap(y, student)))
        self.assertAlmostEqual(m["delta_pr_auc"], float(ap(y, student) - ap(y, teacher)))
        self.assertAlmostEqual(m["pearson"], float(np.corrcoef(teacher, student)[0, 1]))
        self.assertAlmostEqual(m["spearman"], 1.0)
        self.assertAlmostEqual(m["max_abs_diff"], 0.10)
        self.assertAlmostEqual(m["tau_block"], 0.65)
        # teacher flags 0.90 and 0.70; student flags only 0.85 -> row b disagrees
        self.assertAlmostEqual(m["tau_block_agreement"], 0.8)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            d5.compute_parity_metrics([0.1, 0.2], [0.1], [0, 1])


if __name__ == "__main__":
    unittest.main()
