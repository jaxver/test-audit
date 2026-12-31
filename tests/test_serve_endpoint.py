"""Deterministic unit tests for ml/serve_endpoint.py (skipped when optional ML deps are absent)."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

try:
    import numpy as np
    import torch
    import xgboost  # noqa: F401
    import serve_endpoint as se
    HAVE_DEPS = True
except Exception:
    HAVE_DEPS = False


def _base_rec(**over):
    rec = {
        "file_path": "pkg/tests/test_sample.py",
        "test_id": "test_value",
        "language": "python",
        "test_code_normalized": "def test_value():\n    assert compute(1) == 2",
        "inlined_helpers": [],
        "resolved_sut": [{"path": "pkg/mod.py", "symbol": "compute", "code": "def compute(x): return x + 1"}],
        "resolved_sut_callees": [{"path": "pkg/mod.py", "symbol": "helper", "code": "def helper(): return 1"}],
        "static_signals": {"assertions": 1, "mock_setups": 0, "mock_verifies": 0, "cannot_fail": False, "rules": []},
        "taint_signals": {
            "mock_passthrough_assert_count": 1,
            "mock_passthrough_ratio": 0.25,
            "sut_branch_count": 3,
            "test_distinct_sut_calls": 1,
            "mock_targets_resolved_sut": True,
        },
        "schema_version": 2,
    }
    rec.update(over)
    return rec


class FakeTokenizer:
    pad_token_id = 0

    @staticmethod
    def _enc(text, limit):
        codes = [min(90, 1 + (ord(c) % 50)) for c in str(text)[:max(0, limit - 3)]]
        return [1] + codes + [2]

    def __call__(self, text, text_pair=None, add_special_tokens=True, truncation=True, max_length=2048, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [self._enc(t, max_length) for t in text]}
        left = self._enc(text, max_length)
        if text_pair is None:
            ids = left
        else:
            ids = left + self._enc(text_pair, max_length)
            if truncation:
                ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


@unittest.skipUnless(HAVE_DEPS, "serve_endpoint dependencies (torch/transformers/xgboost) not installed")
class TestServeEndpoint(unittest.TestCase):
    def _v1_bundle(self, tmp: Path):
        from xgboost import XGBClassifier

        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 768 + 33 + 1 + 16)).astype(np.float32)
        y = (rng.random(40) < 0.3).astype(int)
        model = XGBClassifier(n_estimators=5, max_depth=2, eval_metric="logloss").fit(X, y)
        model.save_model(str(tmp / "model.ubj"))
        np.savez(tmp / "pca.npz", mean=np.zeros(768, np.float32),
                 components=rng.normal(size=(16, 768)).astype(np.float32))
        (tmp / "meta.json").write_text(json.dumps({
            "model": "v1_test", "backbone": "nomic-ai/CodeRankEmbed", "pca_dim": 16}))
        cal = {"model": "v1_test", "platt_coef": 0.9, "platt_intercept": 0.1,
               "tau_audit": 0.5, "tau_block": None}
        (tmp / "calibration.json").write_text(json.dumps(cal))
        return model, cal

    def _fake_v1_encoder(self):
        class FakeEmbeddingModel:
            def __init__(self):
                self.config = types.SimpleNamespace(hidden_size=768)

            def eval(self):
                return self

            def to(self, device):
                return self

            def __call__(self, input_ids=None, attention_mask=None, **kwargs):
                mask = attention_mask.float().unsqueeze(-1) if attention_mask is not None else torch.ones(
                    input_ids.shape[0], input_ids.shape[1], 1)
                base = (input_ids.float().unsqueeze(-1) * mask).sum(1) / mask.sum(1).clamp(min=1)
                vec = torch.arange(1, 769, dtype=torch.float32).unsqueeze(0) / 768.0 * base
                h = torch.zeros(input_ids.shape[0], input_ids.shape[1], 768)
                h[:, 0, :] = vec
                return types.SimpleNamespace(last_hidden_state=h)

        return FakeTokenizer(), FakeEmbeddingModel(), "cpu", 0

    def test_v1_bundle_regression_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model, cal = self._v1_bundle(tmp)
            scorer = se.Model(tmp, tmp / "calibration.json", encoder=self._fake_v1_encoder())
            self.assertEqual(scorer.schema_version, 1)
            rec = _base_rec(schema_version=1)
            out = scorer.score([rec])
            tests = [rec["test_code_normalized"]]
            suts = [se.sut_text(rec)]
            tok, m, device, pad = self._fake_v1_encoder()
            T = se.encode_texts(tok, m, device, pad, tests)
            S = se.encode_texts(tok, m, device, pad, suts)
            cos = (T * S).sum(1, keepdims=True).astype(np.float32)
            pca = np.load(tmp / "pca.npz")
            P = ((S - pca["mean"]) @ pca["components"].T).astype(np.float32)
            X = np.hstack([T, np.array([se.vector(rec)], np.float32), cos, P])
            margin = model.predict(X, output_margin=True)
            expected = float(1.0 / (1.0 + np.exp(-(cal["platt_coef"] * margin[0] + cal["platt_intercept"]))))
            self.assertEqual(out[0]["category"], "model-audit")
            self.assertAlmostEqual(out[0]["defect_probability"], expected, places=6)
            self.assertEqual(out[0]["tier"], "audit" if expected >= cal["tau_audit"] else "ok")
            self.assertEqual(out[0]["file_path"], rec["file_path"])

    def test_v2_xgb_payload_and_missing_taint_default(self):
        from xgboost import XGBClassifier

        rng = np.random.default_rng(1)
        X = rng.normal(size=(60, len(se.V2_FEATURE_NAMES))).astype(np.float32)
        y = (rng.random(60) < 0.25).astype(int)
        model = XGBClassifier(n_estimators=5, max_depth=2, eval_metric="logloss").fit(X, y)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model.save_model(str(tmp / "model.ubj"))
            (tmp / "meta.json").write_text(json.dumps({
                "schema_version": 2, "model": "v2_xgb_test", "bundle_type": "v2_xgb",
                "feature_names": se.V2_FEATURE_NAMES}))
            (tmp / "calibration.json").write_text(json.dumps({
                "platt_coef": 0.7, "platt_intercept": -0.2, "tau_audit": 0.5, "tau_block": None}))
            scorer = se.Model(tmp, tmp / "calibration.json")
            self.assertEqual(scorer.schema_version, 2)
            rec = _base_rec()
            out = scorer.score([rec])
            self.assertTrue(np.isfinite(out[0]["defect_probability"]))
            self.assertIn(out[0]["tier"], ("audit", "ok"))
            missing = _base_rec()
            missing.pop("taint_signals")
            empty = _base_rec(taint_signals={})
            self.assertEqual(scorer.score([missing])[0]["defect_probability"],
                             scorer.score([empty])[0]["defect_probability"])
            rich = scorer.score([rec])[0]["defect_probability"]
            self.assertNotAlmostEqual(rich, scorer.score([empty])[0]["defect_probability"], places=9)
            v = se.v2_vector(rec)
            self.assertEqual(v.shape, (43,))
            self.assertTrue(np.isfinite(v).all())

    def test_v2_fusion_scoring_callees_taint_and_determinism(self):
        class FakeCross(torch.nn.Module):
            def __init__(self, scale):
                super().__init__()
                self.scale = scale

            def forward(self, input_ids=None, attention_mask=None, **kwargs):
                mask = attention_mask.float() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.float32)
                mean = (input_ids.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
                return (mean - 45.0) * self.scale

        class FakeFusion:
            def __init__(self, alpha):
                self.alpha = alpha

            def predict_proba(self, X):
                z = X[:, 0]
                rest = X[:, 1:].mean(1)
                p = 1.0 / (1.0 + np.exp(-(self.alpha * z + 0.1 * rest)))
                return np.stack([1.0 - p, p], axis=1)

        cross = {
            "tok": FakeTokenizer(), "pad": 0,
            "models": [FakeCross(0.05), FakeCross(0.07)],
            "fusion": [FakeFusion(0.5), FakeFusion(0.3)],
            "max_len": 2048, "device": "cpu",
        }
        cals = [{"kind": "platt", "coef": 1.2, "intercept": -0.3},
                {"kind": "platt", "coef": 0.8, "intercept": 0.1}]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "meta.json").write_text(json.dumps({
                "schema_version": 2, "model": "v2_fusion_test", "bundle_type": "v2_fusion",
                "backbone": "gte", "feature_names": se.V2_FEATURE_NAMES, "max_len": 2048}))
            (tmp / "calibration.json").write_text(json.dumps({
                "calibrators": cals, "tau_audit": 0.5, "tau_block": None}))
            scorer = se.Model(tmp, tmp / "calibration.json", cross_loader=lambda meta, bundle: cross)
            rec = _base_rec()
            pairs = [se.pair_texts_v2(rec)]
            z = se._v2_cross_margins(cross, pairs)
            X = se.v2_vector(rec, se.V2_FEATURE_NAMES)[None]
            probs = []
            for k in range(2):
                Xk = np.hstack([z[k][:, None], X])
                p_raw = np.clip(cross["fusion"][k].predict_proba(Xk)[:, 1], 1e-6, 1 - 1e-6)
                probs.append(se.apply_calibrator(cals[k], np.log(p_raw / (1 - p_raw)))[0])
            expected = float(np.mean(probs))
            out = scorer.score([rec])
            self.assertAlmostEqual(out[0]["defect_probability"], expected, places=6)
            no_callees = rec.copy()
            no_callees["resolved_sut_callees"] = []
            self.assertNotAlmostEqual(scorer.score([no_callees])[0]["defect_probability"], expected, places=6)
            other_taint = _base_rec(taint_signals={"sut_branch_count": 1})
            self.assertNotAlmostEqual(scorer.score([other_taint])[0]["defect_probability"], expected, places=6)
            missing = _base_rec()
            missing.pop("taint_signals")
            empty = _base_rec(taint_signals={})
            self.assertEqual(scorer.score([missing])[0]["defect_probability"],
                             scorer.score([empty])[0]["defect_probability"])
            rec2 = _base_rec(test_id="test_other", test_code_normalized="def test_other():\n    assert compute(2) == 3")
            alone = scorer.score([rec])[0]["defect_probability"]
            batch = scorer.score([rec, rec2])
            self.assertLess(abs(batch[0]["defect_probability"] - alone), 1e-6)
            self.assertLess(abs(batch[1]["defect_probability"] - scorer.score([rec2])[0]["defect_probability"]), 1e-6)

    def test_v2_distilled_bundle_scores_with_base_4m_and_student(self):
        from xgboost import XGBClassifier, XGBRegressor

        rng = np.random.default_rng(2)
        base = XGBClassifier(n_estimators=3, max_depth=2, eval_metric="logloss").fit(
            rng.normal(size=(30, 768 + 33 + 1 + 16)).astype(np.float32), (rng.random(30) < 0.3).astype(int))
        student = XGBRegressor(n_estimators=3, max_depth=2).fit(
            rng.normal(size=(30, 44)).astype(np.float32), rng.normal(size=30))
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            base_dir = bundle / "base_4m"
            base_dir.mkdir(parents=True)
            base.save_model(str(base_dir / "model.ubj"))
            student.save_model(str(bundle / "student.ubj"))
            np.savez(base_dir / "pca.npz", mean=np.zeros(768, np.float32),
                     components=rng.normal(size=(16, 768)).astype(np.float32))
            (base_dir / "meta.json").write_text(json.dumps({"model": "4M_test"}))
            (base_dir / "calibration.json").write_text(json.dumps({"platt_coef": 0.9, "platt_intercept": 0.1}))
            (bundle / "meta.json").write_text(json.dumps({
                "schema_version": 2, "model": "v2_distilled_test", "bundle_type": "v2_distilled",
                "feature_names": se.V2_FEATURE_NAMES, "student_file": "student.ubj", "base_dir": "base_4m"}))
            (bundle / "calibration.json").write_text(json.dumps({
                "calibrator": {"kind": "platt", "coef": 0.7, "intercept": -0.1},
                "tau_audit": 0.5, "tau_block": None}))
            scorer = se.Model(bundle, bundle / "calibration.json", encoder=self._fake_v1_encoder())
            self.assertEqual(scorer.bundle_type, "v2_distilled")
            rec = _base_rec()
            out = scorer.score([rec])
            self.assertTrue(np.isfinite(out[0]["defect_probability"]))
            self.assertIn(out[0]["tier"], ("audit", "ok"))
            rec2 = _base_rec(test_id="test_other", test_code_normalized="def test_other():\n    assert compute(2) == 3")
            batch = scorer.score([rec, rec2])
            self.assertLess(abs(batch[0]["defect_probability"] - out[0]["defect_probability"]), 1e-6)
            self.assertLess(abs(batch[1]["defect_probability"] - scorer.score([rec2])[0]["defect_probability"]), 1e-6)
            missing = _base_rec()
            missing.pop("taint_signals")
            empty = _base_rec(taint_signals={})
            self.assertEqual(scorer.score([missing])[0]["defect_probability"],
                             scorer.score([empty])[0]["defect_probability"])
            self.assertFalse(np.allclose(se.v2_vector(rec), se.v2_vector(empty)))

    def test_v2_direct_xgb_bundle_scores_with_base_4m_and_fold_models(self):
        from xgboost import XGBClassifier

        rng = np.random.default_rng(3)
        base = XGBClassifier(n_estimators=3, max_depth=2, eval_metric="logloss").fit(
            rng.normal(size=(30, 768 + 33 + 1 + 16)).astype(np.float32), (rng.random(30) < 0.3).astype(int))
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            base_dir = bundle / "base_4m"
            mdir = bundle / "models"
            base_dir.mkdir(parents=True)
            mdir.mkdir()
            base.save_model(str(base_dir / "model.ubj"))
            np.savez(base_dir / "pca.npz", mean=np.zeros(768, np.float32),
                     components=rng.normal(size=(16, 768)).astype(np.float32))
            (base_dir / "meta.json").write_text(json.dumps({"model": "4M_test"}))
            (base_dir / "calibration.json").write_text(json.dumps({"platt_coef": 0.9, "platt_intercept": 0.1}))
            for k in range(2):
                clf = XGBClassifier(n_estimators=3, max_depth=2, eval_metric="logloss").fit(
                    rng.normal(size=(30, 44)).astype(np.float32), (rng.random(30) < 0.4).astype(int))
                clf.save_model(str(mdir / f"model{k}.ubj"))
            (bundle / "meta.json").write_text(json.dumps({
                "schema_version": 2, "model": "v2_direct_xgb_test", "bundle_type": "v2_direct_xgb",
                "feature_names": se.V2_FEATURE_NAMES, "base_dir": "base_4m", "models_dir": "models"}))
            cals = [{"kind": "platt", "coef": 0.6, "intercept": -0.2},
                    {"kind": "platt", "coef": 0.8, "intercept": 0.1}]
            (bundle / "calibration.json").write_text(json.dumps({
                "calibrators": cals, "tau_audit": 0.5, "tau_block": None}))
            scorer = se.Model(bundle, bundle / "calibration.json", encoder=self._fake_v1_encoder())
            self.assertEqual(scorer.bundle_type, "v2_direct_xgb")
            rec = _base_rec()
            out = scorer.score([rec])
            self.assertTrue(np.isfinite(out[0]["defect_probability"]))
            rec2 = _base_rec(test_id="test_other", test_code_normalized="def test_other():\n    assert compute(2) == 3")
            batch = scorer.score([rec, rec2])
            self.assertLess(abs(batch[0]["defect_probability"] - out[0]["defect_probability"]), 1e-6)
            self.assertLess(abs(batch[1]["defect_probability"] - scorer.score([rec2])[0]["defect_probability"]), 1e-6)

    def test_validate_records_v2_defaults_and_schema_mismatch(self):
        rec = _base_rec()
        rec.pop("taint_signals")
        rec.pop("resolved_sut_callees")
        rec.pop("schema_version")
        out = se.validate_records([rec], 2)
        self.assertEqual(out[0]["taint_signals"], {})
        self.assertEqual(out[0]["resolved_sut_callees"], [])
        with self.assertRaises(ValueError):
            se.validate_records([_base_rec(schema_version=1)], 2)
        bad = _base_rec()
        bad.pop("language")
        with self.assertRaises(ValueError):
            se.validate_records([bad], 2)


if __name__ == "__main__":
    unittest.main()
