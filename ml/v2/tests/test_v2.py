import json, sys, tempfile, unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import calibrate, hillclimb, train_cross_student as tc  # noqa: E402


def synth_rows(n=200, seed=0):
    rng = np.random.default_rng(seed)
    langs = ["python", "python", "csharp", "typescript", "rust"]
    rows = []
    for i in range(n):
        rows.append({"id": f"r{i}", "repo_id": f"repo{i % 20}", "module_id": f"mod{i % 40}", "file_path": "f.py",
                     "language": langs[i % 5], "y": int(i % 5 == 0),
                     "slice": "m1_top" if i % 4 == 0 else "random_control", "record": {"idx": i}})
    y = np.array([r["y"] for r in rows])
    return rows, y, rng


class TestHillclimb(unittest.TestCase):
    def test_partition_repo_disjoint_and_deterministic(self):
        rows, _, _ = synth_rows(100)
        climb, canary = hillclimb.partition(rows, canary_frac=0.2, seed=0)
        a = {r["repo_id"] for r, m in zip(rows, climb) if m}
        b = {r["repo_id"] for r, m in zip(rows, canary) if m}
        self.assertFalse(a & b)
        self.assertEqual(len(a) + len(b), 20)
        climb2, canary2 = hillclimb.partition(rows, canary_frac=0.2, seed=0)
        self.assertTrue((climb == climb2).all() and (canary == canary2).all())

    def test_holdout_path_blocked(self):
        with self.assertRaises(SystemExit):
            hillclimb.block_holdout("data/v2_holdout.jsonl")
        hillclimb.block_holdout("data/v2_train_pool.jsonl")

    def test_propensity_weights_emphasise_random_control(self):
        rows, _, _ = synth_rows(40)
        w = hillclimb.propensity_weights(rows)
        for r, wi in zip(rows, w):
            if r["slice"] == "m1_top":
                self.assertLess(wi, 1.0)
            elif r["slice"] == "random_control":
                self.assertGreater(wi, 1.0)
        self.assertAlmostEqual(float(w.mean()), 1.0)

    def test_weighted_pr_auc_differs_from_unweighted(self):
        from sklearn.metrics import average_precision_score as ap
        y = np.array([1, 0, 0, 1, 0])
        p = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
        w = np.array([0.05, 1.0, 1.0, 5.0, 1.0])
        self.assertGreater(abs(ap(y, p) - ap(y, p, sample_weight=w)), 1e-3)

    def _scorer(self, p, slow=False, leaky=False):
        def score(records):
            out = []
            for r in records:
                x = int(r["idx"]) % 7
                iters = 400 if slow else 60
                for _ in range(iters):
                    x = (x * 3 + 1) % 1000003
                v = float(p[int(r["idx"])]) + 1e-9 * x
                if leaky and len(records) > 1:
                    v += 0.01
                out.append(v)
            return np.array(out, float)
        return score

    def _gate_case(self, cand_p, slow=False, leaky=False, B=150):
        rows, y, rng = synth_rows(300, seed=3)
        rows = [{"id": f"s{i}", "repo_id": f"repo{i % 15}", "module_id": f"m{i % 30}", "file_path": "f.py",
                 "language": ["python", "python", "csharp", "typescript", "rust"][i % 5],
                 "y": int(i % 4 == 0), "slice": "random_control", "record": {"idx": i}} for i in range(300)]
        y = np.array([r["y"] for r in rows])
        base = 0.2 + 0.1 * rng.standard_normal(len(rows)) + 0.25 * y
        if callable(cand_p):
            cand = cand_p(base, y, rows, rng)
        else:
            cand = cand_p
        g4 = hillclimb.verify_scorer(self._scorer(cand, slow=slow, leaky=leaky), rows,
                                     incumbent_scorer=self._scorer(base), bench_n=128)
        return rows, hillclimb.evaluate_gates(rows, {"p": base}, {"p": cand}, B=B, gate4=g4)

    def test_gate1_pass_and_reject_small_gain(self):
        _, res = self._gate_case(lambda base, y, rows, rng: base + 0.4 * y + 0.05 * rng.standard_normal(len(base)))
        self.assertTrue(res["pass"], res)
        self.assertTrue(res["gates"]["gate1_pr_auc"])
        _, res = self._gate_case(lambda base, y, rows, rng: base + 0.001 * rng.standard_normal(len(base)))
        self.assertFalse(res["pass"])
        self.assertFalse(res["gates"]["gate1_pr_auc"])

    def test_gate2_precision_non_regression(self):
        def perfect_incumbent(base, y, rows, rng):
            return np.where(y == 1, 1.0, 0.0)
        def weak_candidate(base, y, rows, rng):
            return rng.standard_normal(len(y))
        rows, y, rng = synth_rows(300, seed=5)
        rows = [{"id": f"s{i}", "repo_id": f"repo{i % 15}", "module_id": f"m{i % 30}", "file_path": "f.py",
                 "language": ["python", "python", "csharp", "typescript", "rust"][i % 5],
                 "y": int(i % 4 == 0), "slice": "random_control", "record": {"idx": i}} for i in range(300)]
        y = np.array([r["y"] for r in rows])
        p_inc = perfect_incumbent(None, y, rows, rng)
        p_cand = weak_candidate(None, y, rows, rng)
        g4 = hillclimb.verify_scorer(self._scorer(p_cand), rows, incumbent_scorer=self._scorer(p_inc), bench_n=128)
        res = hillclimb.evaluate_gates(rows, {"p": p_inc}, {"p": p_cand}, B=100, gate4=g4)
        self.assertFalse(res["pass"])
        self.assertFalse(res["gates"]["gate2_precision"])
        self.assertLess(res["detail"]["delta_p_at_r25"], -0.005)
        self.assertLess(res["detail"]["delta_wilson_lcb_top10pct"], -0.005)

    def test_gate3_language_regression(self):
        def hurt_rust(base, y, rows, rng):
            p = base + 0.4 * y
            mask = np.array([r["language"] == "rust" for r in rows])
            p[mask] = 1.0 - p[mask]
            return p
        rows, res = self._gate_case(hurt_rust)
        self.assertFalse(res["gates"]["gate3_per_language"])
        self.assertFalse(res["pass"])
        self.assertLess(res["detail"]["delta_by_language"]["rust"], -0.015)

    def test_gate4_determinism_and_latency(self):
        good = lambda base, y, rows, rng: base + 0.4 * y + 0.05 * rng.standard_normal(len(base))
        _, res = self._gate_case(good)
        self.assertTrue(res["gates"]["gate4_determinism_latency"])
        _, res = self._gate_case(good, slow=True)
        self.assertFalse(res["gates"]["gate4_determinism_latency"])
        _, res = self._gate_case(good, leaky=True)
        self.assertFalse(res["gates"]["gate4_determinism_latency"])
        rows, y, rng = synth_rows(120, seed=6)
        base = 0.2 + 0.1 * rng.standard_normal(len(rows)) + 0.25 * y
        fake = {"p": (base + 0.5 * y).tolist(), "latency_s": 0.0001, "deterministic": True}
        res = hillclimb.evaluate_gates(rows, {"p": base}, fake, B=50)
        self.assertFalse(res["gates"]["gate4_determinism_latency"])
        self.assertFalse(res["pass"])

    def test_verify_scorer_and_command_interfaces(self):
        rows = [{"repo_id": "r1" if i < 4 else "r2", "record": {"x": float(i), "idx": i}} for i in range(8)]

        def slow_incumbent(records):
            s = 0.0
            for _ in range(20000):
                s += 1.0
            return np.array([float(r["x"]) * 0.5 for r in records])

        mod = "def score_records(records, device='cpu'):\n    return [float(r['x']) * 0.5 for r in records]\n"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scorer_mod.py"
            p.write_text(mod)
            scorer = hillclimb.load_scorer(str(p))
            g4 = hillclimb.verify_scorer(scorer, rows, incumbent_scorer=slow_incumbent, bench_n=8)
            self.assertTrue(g4["deterministic"])
            self.assertTrue(g4["pass"])
            bad = lambda recs: np.array([float(r["x"]) * 0.5 + (0.001 if len(recs) > 1 else 0.0) for r in recs])
            self.assertFalse(hillclimb.verify_scorer(bad, rows, incumbent_scorer=slow_incumbent, bench_n=8)["pass"])
            sh = Path(tmp) / "score.sh"
            sh.write_text("#!/bin/sh\npython3 -c \"import json,sys; recs=json.load(sys.stdin); "
                          "print(json.dumps([float(r['x'])*0.5 for r in recs]))\"\n")
            shscorer = hillclimb.load_scorer("sh " + str(sh))
            self.assertTrue(hillclimb.verify_scorer(shscorer, rows, bench_n=8)["deterministic"])

    def test_ledger_canary_gate_and_rollback(self):
        rows, res_ok = self._gate_case(lambda base, y, rows, rng: base + 0.4 * y + 0.05 * rng.standard_normal(len(base)), B=100)
        self.assertTrue(res_ok["pass"])
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "hillclimb_ledger.jsonl"
            self.assertFalse(hillclimb.canary_allowed(hillclimb.ledger_state(ledger)))
            with self.assertRaises(SystemExit):
                hillclimb.decide(ledger, rows, "inc", "c0", res_ok, canary_eval={"pass": True})
            for i in range(5):
                self.assertTrue(hillclimb.decide(ledger, rows, f"c{i - 1}", f"c{i}", res_ok))
            st = hillclimb.ledger_state(ledger)
            self.assertEqual(st["accepted_since_canary"], 5)
            self.assertTrue(hillclimb.canary_allowed(st))
            self.assertFalse(hillclimb.decide(ledger, rows, "c4", "c5", res_ok, canary_eval={"pass": False}))
            self.assertEqual(hillclimb.ledger_state(ledger)["incumbent"], "c4")
            self.assertTrue(hillclimb.decide(ledger, rows, "c4", "c6", res_ok, canary_eval={"pass": True}))
            self.assertEqual(hillclimb.ledger_state(ledger)["incumbent"], "c6")
            self.assertEqual(hillclimb.ledger_state(ledger)["accepted_since_canary"], 0)
            rejected = dict(res_ok, pass_=False)
            bad = dict(res_ok)
            bad["pass"] = False
            self.assertFalse(hillclimb.decide(ledger, rows, "c6", "c7", bad))
            self.assertEqual(hillclimb.ledger_state(ledger)["incumbent"], "c6")


    def test_determinism_and_latency_helpers(self):
        records = [{"x": i} for i in range(128)]
        scorer = lambda recs: np.array([r["x"] * 0.5 for r in recs], float)
        self.assertTrue(hillclimb.single_file_determinism(scorer, records, probe=7))
        bad = lambda recs: np.array([r["x"] * 0.5 + (1.0 if len(recs) > 1 else 0.0) for r in recs], float)
        self.assertFalse(hillclimb.single_file_determinism(bad, records, probe=7))
        lat = hillclimb.measure_cpu_latency(scorer, records, n=128)
        self.assertGreater(lat, 0.0)

    def test_load_pool_v2_slices_weights_and_kill_rate(self):
        rows = [
            {"id": "a", "label": "OK", "sampling_slice": "suspicious",
             "sac_counts": {"assert_kill_rate": 0.0},
             "record": {"repo_id": "r1", "module_id": "m1", "file_path": "f.py", "language": "python"}},
            {"id": "b", "label": "DEFECT", "sampling_slice": "random_control",
             "sac_counts": {"assert_kill_rate": 1.0},
             "record": {"repo_id": "r1", "module_id": "m2", "file_path": "g.py", "language": "python"}},
            {"id": "c", "label": "OK", "sampling_slice": "backlog_readjudicated",
             "stats": {"assert_kill_rate": 0.5},
             "record": {"repo_id": "r2", "module_id": "m3", "file_path": "h.py", "language": "csharp"}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "v2_train_pool.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            loaded = hillclimb.load_pool(str(p))
        self.assertEqual([r["slice"] for r in loaded], ["suspicious", "random_control", "backlog_readjudicated"])
        self.assertEqual([r["y"] for r in loaded], [0, 1, 0])
        self.assertEqual([r["assert_kill_rate"] for r in loaded], [0.0, 1.0, 0.5])
        self.assertEqual(hillclimb.DEFAULT_WEIGHTS["suspicious"], 0.15)
        self.assertEqual(hillclimb.DEFAULT_WEIGHTS["backlog_readjudicated"], 0.15)
        w = hillclimb.propensity_weights(loaded)
        self.assertAlmostEqual(float(w[0]), float(w[2]))
        self.assertLess(float(w[0]), float(w[1]))

    def test_calibrate_cli_thresholds(self):
        rng = np.random.default_rng(2)
        n = 300
        y = (rng.random(n) < 0.15).astype(int)
        p = np.clip(0.2 + 0.5 * y + 0.1 * rng.standard_normal(n), 0, 1)
        out = calibrate.thresholds_for_oof({"p": p.tolist(), "y": y.tolist(), "fold": (np.arange(n) % 5).tolist()})
        self.assertTrue(out["wilson_only"])
        self.assertIn("tau_block", out)
        self.assertIn("tau_audit", out)


class TestCalibrate(unittest.TestCase):
    def test_fold_ensemble_alignment_and_average(self):
        rng = np.random.default_rng(0)
        n = 200
        y = np.array([i % 5 == 0 for i in range(n)], int)
        fold = rng.permutation(np.arange(n) % 5)
        margins = [rng.standard_normal(n) + 1.5 * y for _ in range(5)]
        oof, ens, cals = calibrate.calibrate_ensemble(margins, y, fold)
        self.assertEqual(oof.shape, (n,))
        self.assertTrue(((ens >= 0) & (ens <= 1)).all())
        self.assertEqual(len(cals), 5)
        for k in range(5):
            rows = np.where(fold == k)[0]
            self.assertTrue(np.allclose(oof[rows], calibrate.apply_calibrator(cals[k], margins[k][rows])))
        self.assertTrue(np.allclose(ens, np.mean([calibrate.apply_calibrator(c, m) for c, m in zip(cals, margins)], axis=0)))
        from sklearn.metrics import average_precision_score as ap
        self.assertGreater(ap(y, ens), ap(y, margins[0]))

    def test_choose_threshold_uses_wilson_lcb(self):
        y = np.array([1] * 9 + [0] * 1 + [0] * 40 + [1] * 5)
        p = np.concatenate([np.linspace(1.0, 0.9, 10), np.linspace(0.5, 0.1, 45)])
        self.assertIsNone(calibrate.choose_threshold(y, p, 0.90, lcb_conf=0.90, min_tp=5))
        res = calibrate.choose_threshold(y, p, 0.60, lcb_conf=0.90, min_tp=5)
        self.assertIsNotNone(res)
        self.assertGreaterEqual(res["wilson_lcb"], 0.60)
        y_big = np.concatenate([np.ones(950), np.zeros(50)])
        p_big = np.linspace(1, 0.5, 1000)
        ok = calibrate.choose_threshold(y_big, p_big, 0.90, lcb_conf=0.90, min_tp=100)
        self.assertIsNotNone(ok)
        self.assertGreaterEqual(ok["wilson_lcb"], 0.90)

    def test_thresholds_for_oof_defaults_to_oof_not_ensemble(self):
        rng = np.random.default_rng(4)
        n = 300
        y = (rng.random(n) < 0.2).astype(int)
        fold = np.arange(n) % 5
        margins = [1.2 * y + rng.standard_normal(n) + 0.8 * k for k in range(5)]
        oof_p, ens, _ = calibrate.calibrate_ensemble(margins, y, fold)
        self.assertGreater(float(np.max(np.abs(oof_p - ens))), 1e-3)
        base = {"y": y.tolist(), "fold": fold.tolist(), "margins": [m.tolist() for m in margins]}
        default = calibrate.thresholds_for_oof(dict(base))
        expected = calibrate.thresholds_for_oof({"p": oof_p.tolist(), "y": y.tolist(), "fold": fold.tolist()})
        for kind in ("tau_block", "tau_audit"):
            if expected[kind] is None:
                self.assertIsNone(default[kind])
            else:
                self.assertAlmostEqual(default[kind]["threshold"], expected[kind]["threshold"])
                self.assertEqual(default[kind]["flagged"], expected[kind]["flagged"])
        use_ens = calibrate.thresholds_for_oof({**base, "use_ensemble": True})
        expected_ens = calibrate.thresholds_for_oof({"p": ens.tolist(), "y": y.tolist(), "fold": fold.tolist()})
        for kind in ("tau_block", "tau_audit"):
            if expected_ens[kind] is None:
                self.assertIsNone(use_ens[kind])
            else:
                self.assertAlmostEqual(use_ens[kind]["threshold"], expected_ens[kind]["threshold"])
                self.assertEqual(use_ens[kind]["flagged"], expected_ens[kind]["flagged"])

    def test_wilson_lcb_values(self):
        self.assertLess(calibrate.wilson_lcb(26, 52, 0.90), 0.50)
        self.assertGreater(calibrate.wilson_lcb(95, 100, 0.90), 0.90)
        self.assertLess(calibrate.wilson_lcb(9, 10, 0.90), 0.90)


class TestCrossStudent(unittest.TestCase):
    def test_dual_loss_weights_and_nan_rows(self):
        logits = torch.tensor([0.5, -0.2, 1.0, 0.0], requires_grad=True)
        y = torch.tensor([1.0, 0.0, 1.0, 0.0])
        kill = torch.tensor([0.8, float("nan"), 0.0, 0.5])
        loss = tc.dual_loss(logits, y, kill)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits.detach(), y, reduction="none")
        smooth = torch.nn.functional.smooth_l1_loss(torch.sigmoid(logits.detach()), 1.0 - kill.clamp(0, 1), reduction="none")
        expected = torch.tensor([0.7 * bce[0] + 0.3 * smooth[0], bce[1], 0.7 * bce[2] + 0.3 * smooth[2],
                                 0.7 * bce[3] + 0.3 * smooth[3]]).mean()
        self.assertTrue(torch.allclose(loss.detach(), expected, atol=1e-6))
        bce_only = tc.dual_loss(logits.detach(), y, None)
        self.assertTrue(torch.allclose(bce_only, bce.mean(), atol=1e-6))

    def test_load_skipped_excludes_canary_repos(self):
        rec = {"repo_id": "keep", "language": "python", "test_code_normalized": "",
               "static_signals": {}, "taint_signals": {}}
        rows = [
            {"id": "a", "record": rec, "sac_counts": {"assert_kill_rate": 0.2}},
            {"id": "b", "record": dict(rec, repo_id="blocked"), "sac_counts": {"assert_kill_rate": 0.5}},
            {"id": "c", "record": rec, "stats": {"assert_kill_rate": 0.7}},
            {"id": "d", "record": rec},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "v2_train_skipped.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            loaded = tc.load_skipped(str(p), exclude_repos={"blocked"})
        self.assertEqual([r["id"] for r in loaded], ["a", "c"])
        self.assertEqual([r["kill_rate"] for r in loaded], [0.2, 0.7])
        with self.assertRaises(SystemExit):
            tc.load_skipped("/tmp/v2_holdout.jsonl")

    def test_fusion_fold_margins_are_out_of_fold(self):
        rec = {"language": "python", "test_code_normalized": "def test_fn():\n    assert f(1) == 2",
               "static_signals": {"assertions": 1, "mock_setups": 0, "mock_verifies": 0, "cannot_fail": False, "rules": []},
               "inlined_helpers": [], "resolved_sut": [{"path": "a.py", "symbol": "f", "code": "def f(x): return x+1"}],
               "resolved_sut_callees": [], "taint_signals": {"mock_passthrough_assert_count": 0}}
        rng = np.random.default_rng(0)
        rows = [{"id": f"r{i}", "record": dict(rec, test_code_normalized=f"def test_{i}():\n    assert f({i}) == {i + 1}")}
                for i in range(80)]
        y = np.array([int(i % 4 == 0) for i in range(80)], int)
        fold = np.arange(80) % 5
        z = rng.standard_normal(80)
        margins, oof, models = tc.fusion_fold_margins(rows, z, y, fold, params=dict(n_estimators=10, max_depth=2),
                                                      device="cpu")
        self.assertEqual(margins.shape, (5, 80))
        self.assertTrue(np.isfinite(margins).all())
        self.assertEqual(len(models), 5)
        self.assertTrue(all(m is not None for m in models))
        sig = 1.0 / (1.0 + np.exp(-margins))
        for k in range(5):
            self.assertTrue(np.allclose(oof[fold == k], sig[k][fold == k], atol=1e-5))

    def test_dual_loss_survival_direction(self):
        pos, neg = torch.tensor([2.0]), torch.tensor([-2.0])
        y = torch.tensor([1.0])
        low_kill = torch.tensor([0.0])
        self.assertLess(float(tc.dual_loss(pos, y, low_kill)), float(tc.dual_loss(neg, y, low_kill)))
        y0 = torch.tensor([0.0])
        high_kill = torch.tensor([1.0])
        self.assertLess(float(tc.dual_loss(neg, y0, high_kill)), float(tc.dual_loss(pos, y0, high_kill)))

    def test_cross_text_format_and_features(self):
        import v2_features
        rec = {"language": "python", "test_code_normalized": "def test_fn():\n    assert f(1) == 2",
               "static_signals": {"assertions": 1, "mock_setups": 0, "mock_verifies": 0, "cannot_fail": False, "rules": []},
               "inlined_helpers": ["def h(): return 1"], "resolved_sut": [{"path": "a.py", "symbol": "f", "code": "def f(x): return x+1"}],
               "resolved_sut_callees": [{"path": "a.py", "symbol": "g", "code": "def g(): return 0"}],
               "taint_signals": {"mock_passthrough_assert_count": 1, "mock_passthrough_ratio": 0.25,
                                 "mock_targets_resolved_sut": True, "sut_branch_count": 3, "test_distinct_sut_calls": 2}}
        left, right = v2_features.pair_texts(rec)
        self.assertTrue(left.startswith("<|python|> <|taint_summary|> "))
        self.assertIn("taint mock_passthrough=1(0.25)", left)
        self.assertIn("def f(x): return x+1", left)
        self.assertIn("def g(): return 0", left)
        self.assertTrue(right.endswith("assert f(1) == 2\ndef h(): return 1"))
        text = v2_features.cross_text(rec)
        self.assertNotIn("<|sep|>", text)
        self.assertEqual(text, left + "\n" + right)
        v = v2_features.vector(rec)
        self.assertEqual(v.shape, (len(v2_features.FEATURE_NAMES),))
        self.assertTrue(np.isfinite(v).all())
        self.assertEqual(len(v2_features.FEATURE_NAMES), 43)
        idx = v2_features.FEATURE_NAMES.index("taint_mock_passthrough_count")
        self.assertAlmostEqual(float(v[idx]), float(np.log1p(1)))


if __name__ == "__main__":
    unittest.main()
