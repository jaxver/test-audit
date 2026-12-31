#!/usr/bin/env python3
"""Unit tests for ml/v3/site_gbdt.py."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V3_DIR = HERE.parent
V2_DIR = V3_DIR.parent / "v2"
for _p in (str(V3_DIR), str(V2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hillclimb  # noqa: E402
import site_gbdt as g  # noqa: E402


def _rec(test_text="assert f(42) == 0", sut_code="", taint=None, language="python"):
    return {
        "language": language,
        "repo_id": "synthetic/repo",
        "test_code_normalized": test_text,
        "resolved_sut": [{"path": "pkg/mod.py", "symbol": "f", "code": sut_code, "line_span": [1, 20]}],
        "taint_signals": taint or {},
    }


class TestRecoverBeforeText(unittest.TestCase):
    def test_log_source(self):
        text, source = g.recover_before_text({"before": "  x > 0  "}, "anything")
        self.assertEqual(text, "  x > 0  ")
        self.assertEqual(source, "log")

    def test_char_span_source(self):
        code = "def f(x):\n    return x + 1\n"
        start = code.index("return x + 1")
        site = {"before": "", "mut_char_span": [start, start + len("return x + 1")]}
        text, source = g.recover_before_text(site, code)
        self.assertEqual(text, "return x + 1")
        self.assertEqual(source, "char_span")

    def test_rel_line_source(self):
        code = "def f(x):\n    x = x + 1\n    return x\n"
        site = {"before": "", "mut_char_span": None, "mut_rel_line": 1}
        text, source = g.recover_before_text(site, code)
        self.assertEqual(text, "x = x + 1")
        self.assertEqual(source, "rel_line")

    def test_empty_source(self):
        text, source = g.recover_before_text(
            {"before": "", "mut_char_span": [0, 99], "mut_rel_line": 99}, "code"
        )
        self.assertEqual(text, "")
        self.assertEqual(source, "empty")
        self.assertEqual(g.recover_before_text({"before": ""}, "")[1], "empty")

    def test_out_of_bounds_span_falls_back(self):
        code = "def f(x):\n    return x\n"
        site = {"before": "", "mut_char_span": [5, 500], "mut_rel_line": 1}
        text, source = g.recover_before_text(site, code)
        self.assertEqual(source, "rel_line")
        self.assertEqual(text, "return x")
        # span with s >= e also falls back
        text2, source2 = g.recover_before_text(
            {"before": "", "mut_char_span": [3, 3], "mut_rel_line": None}, code
        )
        self.assertEqual((text2, source2), ("", "empty"))


class TestExtractSiteFeatures(unittest.TestCase):
    def _feature(self, site, rec=None, sut=""):
        features = g.extract_site_features(site, rec or _rec(sut_code=sut), sut)
        self.assertEqual(set(features), set(g.SITE_GBDT_FEATURE_NAMES))
        for name, value in features.items():
            self.assertIsInstance(value, float, name)
            self.assertTrue(math.isfinite(value), name)
        return features

    def test_witness_deltas(self):
        boundary = self._feature(
            {"before": "x >= 0", "after": "x > 0", "op": "relational-flip", "mut_rel_line": 0}
        )
        self.assertEqual(boundary["op_boundary_relax"], 1.0)
        self.assertEqual(boundary["xmt_priority_tier"], 1.0)

        polarity = self._feature(
            {"before": "a == b", "after": "a != b", "op": "equality-flip", "mut_rel_line": 0}
        )
        self.assertEqual(polarity["op_polarity_flip"], 1.0)

        arith = self._feature(
            {"before": "x + 1", "after": "x - 1", "op": "arith", "mut_rel_line": 0}
        )
        self.assertEqual(arith["op_arith_op"], 1.0)

        ret = self._feature(
            {"before": "return x + 1", "after": "return 0", "op": "return-constant", "mut_rel_line": 0}
        )
        self.assertEqual(ret["op_return_value_replace"], 1.0)
        self.assertEqual(ret["op_literal_other"], 1.0)
        self.assertEqual(ret["xmt_priority_tier"], 0.0)

        delete = self._feature(
            {"before": "foo()", "after": "", "op": "delete-statement", "mut_rel_line": 0}
        )
        self.assertEqual(delete["op_delete_stmt"], 1.0)
        self.assertEqual(delete["xmt_priority_tier"], 3.0)

        bools = self._feature(
            {"before": "return true", "after": "return false", "op": "boolean-flip", "mut_rel_line": 0}
        )
        self.assertEqual(bools["op_bool_const"], 1.0)
        self.assertEqual(bools["token_delta"], 0.0)

    def test_python_block_context(self):
        sut = (
            "def f(x):\n"
            "    if x > 0:\n"
            "        y = x + 1\n"
            "        if y > 5:\n"
            "            y = y - 1\n"
            "        return y\n"
            "    return 0\n"
        )
        rec = _rec(sut_code=sut)
        header = self._feature(
            {"language": "python", "mut_rel_line": 1, "before": "x > 0", "after": "x >= 0", "op": "relational-flip"},
            rec,
            sut,
        )
        self.assertEqual(header["nesting_level"], 1.0)
        self.assertEqual(header["conditional_block_loc"], 4.0)
        self.assertEqual(header["conditional_block_count"], 1.0)
        self.assertEqual(header["occurring_count"], 1.0)
        self.assertGreater(header["rel_line_pos"], 0.0)

        nested = self._feature(
            {"language": "python", "mut_rel_line": 3, "before": "y > 5", "after": "y > 4", "op": "relational-flip"},
            rec,
            sut,
        )
        self.assertEqual(nested["nesting_level"], 2.0)
        self.assertEqual(nested["conditional_block_loc"], 1.0)
        self.assertEqual(nested["conditional_block_count"], 0.0)
        self.assertEqual(nested["occurring_count"], 2.0)

    def test_brace_block_context(self):
        sut = (
            "public int F(int x) {\n"
            "    if (x > 0) {\n"
            "        int y = x + 1;\n"
            "        if (y > 5) {\n"
            "            return y;\n"
            "        }\n"
            "        return y + 1;\n"
            "    }\n"
            "    return 0;\n"
            "}\n"
        )
        rec = _rec(sut_code=sut, language="csharp")
        header = self._feature(
            {"language": "csharp", "mut_rel_line": 1, "before": "x > 0", "after": "x >= 0", "op": "relational-flip"},
            rec,
            sut,
        )
        self.assertEqual(header["nesting_level"], 1.0)
        self.assertEqual(header["conditional_block_loc"], 4.0)
        self.assertEqual(header["conditional_block_count"], 1.0)
        self.assertEqual(header["occurring_count"], 1.0)

        nested = self._feature(
            {"language": "csharp", "mut_rel_line": 3, "before": "y > 5", "after": "y > 4", "op": "relational-flip"},
            rec,
            sut,
        )
        self.assertEqual(nested["nesting_level"], 2.0)
        self.assertEqual(nested["conditional_block_loc"], 1.0)
        self.assertEqual(nested["occurring_count"], 1.0)

    def test_pie_proxies(self):
        test = "def test_f():\n    assert f(42) == 0\n    assert g(x) == -1\n"
        taint = {
            "sut_return_fields": ["alpha", "beta"],
            "observed_return_fields": ["alpha"],
            "sut_ret_value_assert_count": 3,
            "sut_ret_smoke_assert_count": 1,
            "mock_verify_only_oracle": False,
            "mock_passthrough_ratio": 0.25,
            "guarded_or_unawaited_assert_count": 2,
            "delegated_helper_assert_count": 0,
        }
        rec = _rec(test_text=test, taint=taint, sut_code="x > 42\n")
        f = self._feature(
            {"mut_rel_line": 0, "before": "x > 42", "after": "x >= 42", "op": "relational-flip"},
            rec,
            "x > 42\n",
        )
        self.assertEqual(f["mut_literal_in_test"], 1.0)
        self.assertEqual(f["mut_literal_overlap_ratio"], 1.0)
        self.assertEqual(f["test_has_boundary_inputs"], 1.0)
        self.assertEqual(f["mut_ident_in_test_asserts"], 1.0)
        self.assertEqual(f["sut_field_obs_ratio"], 0.5)
        self.assertEqual(f["has_sut_return_fields"], 1.0)
        self.assertEqual(f["mut_feeds_observed_field"], 0.0)
        self.assertEqual(f["mut_feeds_unobserved_field"], 0.0)
        self.assertEqual(f["sut_ret_value_assert_count"], 3.0)
        self.assertEqual(f["mock_verify_only_oracle"], 0.0)
        self.assertEqual(f["mock_passthrough_ratio"], 0.25)

        obs = self._feature(
            {"mut_rel_line": 0, "before": "return alpha", "after": "return beta", "op": "return-constant"},
            rec,
            "return alpha\n",
        )
        self.assertEqual(obs["mut_feeds_observed_field"], 1.0)
        self.assertEqual(obs["mut_feeds_unobserved_field"], 0.0)

        unobs = self._feature(
            {"mut_rel_line": 0, "before": "return beta", "after": "return alpha", "op": "return-constant"},
            rec,
            "return beta\n",
        )
        self.assertEqual(unobs["mut_feeds_observed_field"], 0.0)
        self.assertEqual(unobs["mut_feeds_unobserved_field"], 1.0)

        no_boundary = self._feature(
            {"mut_rel_line": 0, "before": "x > 42", "after": "x >= 42", "op": "relational-flip"},
            _rec(test_text="assert f(55) == 77", sut_code="line\n"),
            "line\n",
        )
        self.assertEqual(no_boundary["test_has_boundary_inputs"], 0.0)
        self.assertEqual(no_boundary["mut_literal_in_test"], 0.0)
        self.assertEqual(no_boundary["mut_literal_overlap_ratio"], 0.0)

    def test_no_language_or_raw_length_features_and_sanitized(self):
        names = list(g.SITE_GBDT_FEATURE_NAMES)
        self.assertEqual(len(names), len(set(names)))
        for name in names:
            self.assertNotIn("language", name)
            self.assertNotIn("lang", name)
            self.assertNotIn("char_len", name)
            self.assertNotIn("sut_len", name)
            self.assertNotIn("sut_code_len", name)
        bad_taint = {
            "sut_ret_value_assert_count": float("nan"),
            "sut_ret_smoke_assert_count": float("inf"),
            "mock_verify_only_oracle": True,
            "mock_passthrough_ratio": "not-a-number",
            "guarded_or_unawaited_assert_count": None,
            "delegated_helper_assert_count": float("-inf"),
            "sut_return_fields": ["alpha"],
            "observed_return_fields": [],
        }
        rec = _rec(test_text="assert True", sut_code="", taint=bad_taint)
        features = self._feature({"before": "", "after": "", "op": None}, rec, "")
        for value in features.values():
            self.assertTrue(math.isfinite(value))
        self.assertEqual(features["mock_verify_only_oracle"], 1.0)
        vec = g.feature_vector({"before": "", "after": "", "op": None}, rec, "")
        self.assertEqual(vec.shape, (len(names),))
        self.assertTrue(np.isfinite(vec).all())


class TestNativeCompactBundle(unittest.TestCase):
    def setUp(self):
        import xgboost as xgb

        self.xgb = xgb
        rng = np.random.default_rng(7)
        self.X = rng.normal(size=(60, 6)).astype(np.float32)
        y = (self.X[:, 0] - 0.3 * self.X[:, 1] > 0).astype(np.float64)
        for i in range(12):
            y[i * 5 : (i + 1) * 5] = [1, 0, 1, 0, 1]
        self.y = y
        self.feature_names = [f"f{i}" for i in range(6)]

    def _assert_matches(self, booster, objective):
        bundle = g.export_compact_bundle(
            booster, feature_names=self.feature_names, objective=objective
        )
        self.assertEqual(bundle["schema_version"], 3)
        self.assertEqual(bundle["kind"], "site_gbdt_native")
        self.assertEqual(bundle["objective"], objective)
        self.assertEqual(bundle["feature_names"], self.feature_names)
        self.assertEqual(len(bundle["models"]), 1)
        model = bundle["models"][0]
        for tree in model["trees"]:
            self.assertEqual(len(tree["left_children"]), len(tree["right_children"]))
            self.assertEqual(len(tree["left_children"]), len(tree["split_indices"]))
            self.assertEqual(len(tree["left_children"]), len(tree["split_conditions"]))
        mine = g.score_compact_bundle(bundle, self.X)
        ref = booster.predict(self.xgb.DMatrix(self.X), output_margin=True)
        self.assertEqual(mine.shape, ref.shape)
        self.assertLess(float(np.max(np.abs(mine - ref))), 1e-5)

    def test_binary_logistic_export_matches_output_margin(self):
        xgb = self.xgb
        d = xgb.DMatrix(self.X, label=self.y)
        booster = xgb.train(
            {"objective": "binary:logistic", "max_depth": 3, "eta": 0.2, "seed": 0, "nthread": 1},
            d,
            num_boost_round=6,
        )
        self._assert_matches(booster, "binary:logistic")

    def test_rank_pairwise_export_matches_output_margin(self):
        xgb = self.xgb
        d = xgb.DMatrix(self.X, label=self.y)
        d.set_group([5] * 12)
        d.set_weight(np.ones(12, dtype=np.float32))
        booster = xgb.train(
            {"objective": "rank:pairwise", "max_depth": 3, "eta": 0.2, "seed": 0, "nthread": 1},
            d,
            num_boost_round=6,
        )
        self._assert_matches(booster, "rank:pairwise")

    def test_base_score_bracket_parse(self):
        self.assertAlmostEqual(g._parse_base_score("[5E-1]"), 0.5)
        self.assertAlmostEqual(g._parse_base_score("0.5"), 0.5)
        self.assertAlmostEqual(g._parse_base_score(0.5), 0.5)

    def test_rank_candidate_sites_gbdt_range_and_order(self):
        names = list(g.SITE_GBDT_FEATURE_NAMES)
        feat_idx = names.index("op_return_value_replace")
        tree = {
            "left_children": [1, -1, -1],
            "right_children": [2, -1, -1],
            "split_indices": [feat_idx, 0, 0],
            "split_conditions": [0.5, -2.0, 2.0],
            "default_left": [0, 0, 0],
            "base_weights": [0.0, 0.0, 0.0],
            "sum_hessian": [0.0, 0.0, 0.0],
        }
        bundle = {
            "schema_version": 3,
            "kind": "site_gbdt_native",
            "objective": "binary:logistic",
            "feature_names": names,
            "models": [{"base_score": 0.5, "base_margin": 0.0, "trees": [tree]}],
        }
        sut = (
            "def f(x):\n"
            "    if x > 0:\n"
            "        return x + 1\n"
            "    return 0\n"
        )
        rec = _rec(test_text="assert f(1) == 2", sut_code=sut)
        candidates = [
            {"op": "return-constant", "before": "return x + 1", "after": "return 0", "mut_rel_line": 2},
            {"op": "relational-flip", "before": "x > 0", "after": "x >= 0", "mut_rel_line": 1},
            {"op": "delete-statement", "before": "y = 1", "after": "", "mut_rel_line": 1},
        ]
        probs = g.rank_candidate_sites_gbdt(bundle, rec, candidates)
        self.assertEqual(len(probs), 3)
        for p in probs:
            self.assertTrue(math.isfinite(p))
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)
        self.assertGreater(probs[0], probs[1])
        self.assertGreater(probs[0], probs[2])
        self.assertEqual(g.rank_candidate_sites_gbdt(bundle, rec, []), [])

        # verify_top_k-style tuple candidates: (walk_index, op, absolute line)
        tuple_probs = g.rank_candidate_sites_gbdt(
            bundle, rec, [(0, "return-constant", 3), (1, "relational-flip", 2)]
        )
        self.assertEqual(len(tuple_probs), 2)
        self.assertGreater(tuple_probs[0], tuple_probs[1])


class TestTrainEndToEnd(unittest.TestCase):
    def test_train_writes_artifacts_and_excludes_oos(self):
        py_sut = (
            "def f(x):\n"
            "    if x > 0:\n"
            "        y = x + 1\n"
            "        return y\n"
            "    return 0\n"
        )
        ts_sut = (
            "function f(x) {\n"
            "    if (x > 0) {\n"
            "        const y = x + 1;\n"
            "        return y;\n"
            "    }\n"
            "    return 0;\n"
            "}\n"
        )
        repos = [
            ("repo_a", "python"),
            ("repo_b", "python"),
            ("repo_c", "python"),
            ("repo_d", "typescript"),
            ("repo_e", "typescript"),
            ("repo_f", "typescript"),
        ]
        meta = [{"repo_id": r, "language": lang, "y": 0} for r, lang in repos]
        climb_mask, _ = hillclimb.partition(meta, canary_frac=0.2, seed=0)
        climb_repos = [meta[i]["repo_id"] for i in range(len(meta)) if bool(climb_mask[i])]
        self.assertGreaterEqual(len(climb_repos), 5)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool_path = root / "pool.jsonl"
            site_path = root / "sites.jsonl"
            out_dir = root / "out"

            rec_by_lang = {
                "python": {
                    "language": "python",
                    "test_code_normalized": "def test_f():\n    assert f(42) == 0\n    assert f(-1) == 0\n",
                    "resolved_sut": [{"path": "m.py", "symbol": "f", "code": py_sut, "line_span": [1, 5]}],
                    "taint_signals": {
                        "sut_return_fields": ["alpha", "beta"],
                        "observed_return_fields": ["alpha"],
                        "sut_ret_value_assert_count": 2,
                    },
                },
                "typescript": {
                    "language": "typescript",
                    "test_code_normalized": "test('f', () => {\n  expect(f(42)).toBe(0);\n  expect(f(-1)).toBe(0);\n});\n",
                    "resolved_sut": [{"path": "m.ts", "symbol": "f", "code": ts_sut, "line_span": [1, 7]}],
                    "taint_signals": {
                        "sut_return_fields": ["alpha"],
                        "observed_return_fields": ["alpha"],
                    },
                },
            }
            lang_of = dict(repos)
            pool_rows = []
            for repo_id, language in repos:
                for suffix in ("0", "1"):
                    rec = dict(rec_by_lang[language])
                    rec["repo_id"] = repo_id
                    pool_rows.append({"id": f"{repo_id}#{suffix}", "y": 0, "record": rec})
            # extra pool rows that only hold excluded site tags
            excluded_repo = climb_repos[0]
            for suffix in ("oos", "equiv"):
                rec = dict(rec_by_lang[lang_of[excluded_repo]])
                rec["repo_id"] = excluded_repo
                pool_rows.append({"id": f"{excluded_repo}#{suffix}", "y": 0, "record": rec})
            with open(pool_path, "w", encoding="utf-8") as fh:
                for row in pool_rows:
                    fh.write(json.dumps(row) + "\n")

            site_rows = []
            expected_kept = 0
            for repo_id in climb_repos:
                language = lang_of[repo_id]
                for suffix in ("0", "1"):
                    row_id = f"{repo_id}#{suffix}"
                    site_rows.extend(
                        [
                            {
                                "row_id": row_id,
                                "repo_id": repo_id,
                                "language": language,
                                "test_id": f"t_{row_id}",
                                "sut_file": "m.py" if language == "python" else "m.ts",
                                "sut_span": [1, 7],
                                "mut_line": 2,
                                "mut_rel_line": 1,
                                "mut_char_span": None,
                                "op": "relational-flip",
                                "before": "x > 0",
                                "after": "x >= 0",
                                "verdict": "SURVIVED",
                                "provenance": "log",
                                "scrub_tag": "TRUE_UNCHECKED_DEFECT",
                            },
                            {
                                "row_id": row_id,
                                "repo_id": repo_id,
                                "language": language,
                                "test_id": f"t_{row_id}",
                                "sut_file": "m.py" if language == "python" else "m.ts",
                                "sut_span": [1, 7],
                                "mut_line": 3,
                                "mut_rel_line": 2,
                                "mut_char_span": None,
                                "op": "delete-statement",
                                "before": "y = x + 1",
                                "after": "",
                                "verdict": "KILLED",
                                "provenance": "log",
                                "scrub_tag": "NA_KILLED",
                            },
                        ]
                    )
                    expected_kept += 2
                oos_row_id = f"{excluded_repo}#oos"
                equiv_row_id = f"{excluded_repo}#equiv"
                if repo_id == excluded_repo:
                    site_rows.append(
                        {
                            "row_id": oos_row_id,
                            "repo_id": repo_id,
                            "language": language,
                            "test_id": oos_row_id,
                            "sut_file": "m.py" if language == "python" else "m.ts",
                            "sut_span": [1, 7],
                            "mut_line": 4,
                            "mut_rel_line": 3,
                            "mut_char_span": None,
                            "op": "return-constant",
                            "before": "return y",
                            "after": "return 0",
                            "verdict": "SURVIVED",
                            "provenance": "log",
                            "scrub_tag": "OUT_OF_SCOPE_FOCUSED_TEST",
                        }
                    )
                    site_rows.append(
                        {
                            "row_id": equiv_row_id,
                            "repo_id": repo_id,
                            "language": language,
                            "test_id": equiv_row_id,
                            "sut_file": "m.py" if language == "python" else "m.ts",
                            "sut_span": [1, 7],
                            "mut_line": 4,
                            "mut_rel_line": 3,
                            "mut_char_span": None,
                            "op": "return-constant",
                            "before": "return y",
                            "after": "return 0",
                            "verdict": "SURVIVED",
                            "provenance": "log",
                            "scrub_tag": "EQUIVALENT_OR_BENIGN",
                        }
                    )
            with open(site_path, "w", encoding="utf-8") as fh:
                for row in site_rows:
                    fh.write(json.dumps(row) + "\n")

            rc = g.main(
                [
                    "--mode",
                    "train",
                    "--site-pool",
                    str(site_path),
                    "--pool",
                    str(pool_path),
                    "--out",
                    str(out_dir),
                    "--objective",
                    "both",
                    "--n-estimators",
                    "30",
                ]
            )
            self.assertEqual(rc, 0)

            metrics_path = out_dir / "site_gbdt_metrics.json"
            bundle_path = out_dir / "site_gbdt_native_bundle.json"
            oof_path = out_dir / "oof_site_scores.json"
            for path in (metrics_path, bundle_path, oof_path):
                self.assertTrue(path.is_file(), path)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
            oof = json.loads(oof_path.read_text(encoding="utf-8"))

            self.assertTrue(metrics["exclude_oos"])
            self.assertEqual(metrics["before_recovery_stats"]["log"], expected_kept)
            self.assertEqual(metrics["before_recovery_stats"]["empty"], 0)
            self.assertIn("binary", metrics["candidates"])
            self.assertIn("rank_pairwise", metrics["candidates"])
            for key in ("hit@1", "hit@3", "mrr", "probes_to_first_survivor"):
                self.assertIn(key, metrics["model"])
                self.assertTrue(math.isfinite(metrics["model"][key]))
                self.assertIn(key, metrics["xmt"])
            self.assertTrue(math.isfinite(metrics["latency_ms_per_site"]))
            self.assertIn(metrics["objective"], ("binary", "rank_pairwise"))

            self.assertEqual(bundle["schema_version"], 3)
            self.assertEqual(bundle["kind"], "site_gbdt_native")
            self.assertIn(bundle["objective"], ("binary:logistic", "rank:pairwise"))
            self.assertEqual(bundle["feature_names"], list(g.SITE_GBDT_FEATURE_NAMES))
            self.assertEqual(len(bundle["models"]), 5)

            sites = oof["sites"]
            self.assertEqual(len(sites), expected_kept)
            oof_row_ids = {entry["row_id"] for entry in sites}
            self.assertNotIn(f"{excluded_repo}#oos", oof_row_ids)
            self.assertNotIn(f"{excluded_repo}#equiv", oof_row_ids)
            for entry in sites:
                self.assertIn(entry["row_id"], {f"{r}#0" for r in climb_repos} | {f"{r}#1" for r in climb_repos})
                self.assertTrue(0.0 <= entry["prob"] <= 1.0)
                self.assertTrue(math.isfinite(entry["logit"]))
                self.assertIn("mixed_row", entry)


class TestWitnessExtendedFeatures(unittest.TestCase):
    def _feature(self, site, rec=None, sut=""):
        features = g.extract_site_features(site, rec or _rec(sut_code=sut), sut)
        self.assertEqual(set(features), set(g.SITE_GBDT_FEATURE_NAMES))
        for name, value in features.items():
            self.assertIsInstance(value, float, name)
            self.assertTrue(math.isfinite(value), name)
        return features

    def test_new_witness_features_values(self):
        sut = (
            "def f(x):\n"
            "    if x > 0:\n"
            "        return x + 1\n"
            "    return 0\n"
        )
        taint = {
            "sut_branch_count": 2,
            "test_distinct_sut_calls": 3,
            "sut_stateful_observer_assert_count": 1,
            "sut_ret_value_assert_count": 4,
            "sut_return_fields": ["alpha", "beta"],
            "observed_return_fields": ["alpha"],
            "passthrough_return_fields": ["alpha"],
            "sut_field_slice_lines": {"alpha": [2, 3], "beta": [1]},
        }
        rec = _rec(test_text="assert f(42) == 0", sut_code=sut, taint=taint)
        header = self._feature(
            {
                "mut_rel_line": 1,
                "before": "x > 0",
                "after": "x >= 0",
                "op": "relational-flip",
                "hits_number": 5,
            },
            rec,
            sut,
        )
        self.assertEqual(header["sut_branch_count"], 2.0)
        self.assertEqual(header["test_distinct_sut_calls"], 3.0)
        self.assertEqual(header["sut_stateful_observer_assert_count"], 1.0)
        self.assertEqual(header["assertions_per_sut_loc"], 1.0)
        self.assertEqual(header["assertions_per_branch"], 2.0)
        self.assertEqual(header["skel_cmp_to_cmp"], 1.0)
        self.assertEqual(header["skel_cond_to_const"], 0.0)
        self.assertEqual(header["stmt_is_if"], 1.0)
        self.assertEqual(header["parent_is_branch"], 1.0)
        self.assertEqual(header["hits_number"], 5.0)
        self.assertEqual(header["is_outside_method_site"], 0.0)

        const = self._feature(
            {"mut_rel_line": 1, "before": "x > 0", "after": "true", "op": "boolean-flip"},
            rec,
            sut,
        )
        self.assertEqual(const["skel_cond_to_const"], 1.0)

        ret = self._feature(
            {
                "mut_rel_line": 2,
                "before": "return x + 1",
                "after": "return alpha",
                "op": "return-constant",
            },
            rec,
            sut,
        )
        self.assertEqual(ret["stmt_is_return"], 1.0)
        self.assertEqual(ret["has_field_slice_hit"], 1.0)
        self.assertEqual(ret["mut_feeds_passthrough_field"], 0.0)

        feed = self._feature(
            {
                "mut_rel_line": 2,
                "before": "return alpha",
                "after": "return beta",
                "op": "return-constant",
            },
            rec,
            sut,
        )
        self.assertEqual(feed["mut_feeds_passthrough_field"], 1.0)
        self.assertEqual(feed["has_field_slice_hit"], 1.0)

    def test_structural_context_features(self):
        loop_sut = "def f(x):\n    for i in x:\n        helper(i)\n"
        loop = self._feature(
            {"mut_rel_line": 2, "before": "helper(i)", "after": "helper(0)", "op": "literal"},
            _rec(sut_code=loop_sut),
            loop_sut,
        )
        self.assertEqual(loop["parent_is_loop"], 1.0)
        self.assertEqual(loop["stmt_is_call"], 1.0)

        try_sut = (
            "def f(x):\n"
            "    try:\n"
            "        y = x + 1\n"
            "    except ValueError:\n"
            "        return 0\n"
            "    return y\n"
        )
        in_try = self._feature(
            {"mut_rel_line": 2, "before": "y = x + 1", "after": "y = x - 1", "op": "arith"},
            _rec(sut_code=try_sut),
            try_sut,
        )
        self.assertEqual(in_try["parent_is_try"], 1.0)
        self.assertEqual(in_try["stmt_is_assign"], 1.0)

        guard_sut = "def f(x):\n    if not x:\n        return 0\n    return x\n"
        guard = self._feature(
            {"mut_rel_line": 2, "before": "return 0", "after": "return 1", "op": "return-constant"},
            _rec(sut_code=guard_sut),
            guard_sut,
        )
        self.assertEqual(guard["is_early_guard_line"], 1.0)

        top_sut = "CONST = 1\ndef f(x):\n    return x\n"
        outside = self._feature(
            {"mut_rel_line": 0, "before": "CONST = 1", "after": "CONST = 2", "op": "literal"},
            _rec(sut_code=top_sut),
            top_sut,
        )
        self.assertEqual(outside["is_outside_method_site"], 1.0)

        brace_sut = (
            "public class C {\n"
            "    int X;\n"
            "    public int F(int x) {\n"
            "        if (x > 0) {\n"
            "            return x;\n"
            "        }\n"
            "        return 0;\n"
            "    }\n"
            "}\n"
        )
        field = self._feature(
            {
                "language": "csharp",
                "mut_rel_line": 1,
                "before": "int X;",
                "after": "int X = 1;",
                "op": "literal",
            },
            _rec(sut_code=brace_sut, language="csharp"),
            brace_sut,
        )
        self.assertEqual(field["is_outside_method_site"], 1.0)
        branch = self._feature(
            {
                "language": "csharp",
                "mut_rel_line": 4,
                "before": "return x;",
                "after": "return 0;",
                "op": "return-constant",
            },
            _rec(sut_code=brace_sut, language="csharp"),
            brace_sut,
        )
        self.assertEqual(branch["is_outside_method_site"], 0.0)
        self.assertEqual(branch["parent_is_branch"], 1.0)

    def test_new_features_finite_under_bad_taint(self):
        bad_taint = {
            "sut_branch_count": "nan",
            "test_distinct_sut_calls": float("inf"),
            "sut_stateful_observer_assert_count": None,
            "passthrough_return_fields": "not-a-list",
            "sut_field_slice_lines": {"alpha": ["bad", 3]},
            "observed_return_fields": ["alpha"],
        }
        rec = _rec(sut_code="line\n", taint=bad_taint)
        f = self._feature(
            {
                "mut_rel_line": 0,
                "before": "line",
                "after": "line2",
                "op": "literal",
                "hits_number": "oops",
            },
            rec,
            "line\n",
        )
        self.assertEqual(f["has_field_slice_hit"], 0.0)
        for name, value in f.items():
            self.assertTrue(math.isfinite(value), name)


class TestNegativeControls(unittest.TestCase):
    @staticmethod
    def _items(leak: bool):
        items = []
        for i in range(10):
            fold = i % 5
            rid = f"row{i}"
            ys = [1, 0] if i % 2 == 0 else [0, 1]
            for y in ys:
                before = "" if (leak and y == 1) else "x = 1"
                items.append(
                    {
                        "row_id": rid,
                        "fold": fold,
                        "y": y,
                        "op": "relational-flip",
                        "before": before,
                        "after": "x",
                        "mut_char_span": [0, 5],
                        "language": "python",
                    }
                )
        return items

    def test_negative_controls_detect_before_empty_leak(self):
        leak = g.evaluate_negative_controls(self._items(leak=True), seed=0)
        for name in ("random", "xmt_heuristic", "op_freq_only", "span_len_only",
                     "before_empty_only", "record_only"):
            self.assertIn(name, leak)
            for key in ("hit@1", "hit@3", "mrr", "probes_to_first_survivor"):
                self.assertTrue(math.isfinite(leak[name][key]), (name, key))
        gate = leak["provenance_gate"]
        self.assertFalse(gate["passed"])
        self.assertTrue(any("before_empty" in f for f in gate["failures"]), gate["failures"])
        self.assertIn("warning", gate)

    def test_negative_controls_pass_clean_balanced_pool(self):
        clean = g.evaluate_negative_controls(self._items(leak=False), seed=0)
        gate = clean["provenance_gate"]
        self.assertTrue(gate["passed"], gate["failures"])
        self.assertEqual(gate["failures"], [])
        # op/span parity clean on the synthetic balanced pool
        self.assertGreaterEqual(gate["parity"]["op_jaccard"], 0.70)
        self.assertGreaterEqual(gate["parity"]["span_len_ratio"], 0.7)
        # record-only within-SUT features are identical per row -> ~random
        self.assertLessEqual(clean["before_empty_only"]["mrr"], clean["random"]["mrr"] + 0.02)

    def test_tie_aware_controls_pass_clean_all_survivor_first_pool(self):
        items = []
        for i in range(10):
            fold = i % 5
            rid = f"row{i}"
            for y in (1, 0):
                items.append(
                    {
                        "row_id": rid,
                        "fold": fold,
                        "y": y,
                        "op": "relational-flip",
                        "before": "x = 1",
                        "after": "x",
                        "mut_char_span": [0, 5],
                        "language": "python",
                    }
                )
        clean = g.evaluate_negative_controls(items, seed=0)
        gate = clean["provenance_gate"]
        self.assertTrue(gate["passed"], gate["failures"])
        self.assertEqual(gate["failures"], [])
        self.assertAlmostEqual(clean["random"]["mrr"], 0.75, places=6)
        self.assertAlmostEqual(clean["before_empty_only"]["mrr"], clean["random"]["mrr"], places=6)
        self.assertAlmostEqual(clean["record_only"]["mrr"], clean["random"]["mrr"], places=6)


class TestRegimeAndSiblingEvaluation(unittest.TestCase):
    def test_all_regime_calibration(self):
        rows = [
            {"row_id": "kill", "y": 0, "prob": 0.1},
            {"row_id": "kill", "y": 0, "prob": 0.2},
            {"row_id": "surv", "y": 1, "prob": 0.9},
            {"row_id": "surv", "y": 1, "prob": 0.8},
            {"row_id": "mix", "y": 1, "prob": 0.7},
            {"row_id": "mix", "y": 0, "prob": 0.3},
        ]
        cal = g.all_regime_calibration(rows)
        self.assertEqual(cal["n_sites"], 6)
        self.assertEqual(cal["n_rows"], 3)
        self.assertEqual(cal["n_mixed"], 1)
        self.assertEqual(cal["n_all_kill"], 1)
        self.assertEqual(cal["n_all_survive"], 1)
        self.assertTrue(0.0 <= cal["auroc"] <= 1.0)
        self.assertTrue(math.isfinite(cal["brier"]))
        self.assertAlmostEqual(cal["mean_y"], 0.5)
        self.assertAlmostEqual(cal["mean_pred"], (0.1 + 0.2 + 0.9 + 0.8 + 0.7 + 0.3) / 6.0)

        cross = g.cross_regime_calibration(rows)
        self.assertEqual(set(cross), {"mixed", "all_kill", "all_survive"})
        self.assertEqual(cross["mixed"]["n_mixed"], 1)
        self.assertEqual(cross["all_kill"]["n_all_kill"], 1)
        self.assertEqual(cross["all_survive"]["n_all_survive"], 1)

    def _killer_bundle(self):
        names = list(g.SITE_GBDT_FEATURE_NAMES)
        feat_idx = names.index("sut_ret_value_assert_count")
        tree = {
            "left_children": [1, -1, -1],
            "right_children": [2, -1, -1],
            "split_indices": [feat_idx, 0, 0],
            "split_conditions": [0.5, 2.0, -2.0],
            "default_left": [0, 0, 0],
            "base_weights": [0.0, 0.0, 0.0],
            "sum_hessian": [0.0, 0.0, 0.0],
        }
        return {
            "schema_version": 3,
            "kind": "site_gbdt_native",
            "objective": "binary:logistic",
            "feature_names": names,
            "models": [{"base_score": 0.5, "base_margin": 0.0, "trees": [tree]}],
        }

    def test_evaluate_sibling_test_ordering(self):
        sut = "def f(x):\n    if x > 0:\n        return x + 1\n    return 0\n"
        killer_rec = _rec(test_text="assert f(1) == 2", sut_code=sut,
                          taint={"sut_ret_value_assert_count": 1})
        other_rec = _rec(test_text="assert f(1) == 2", sut_code=sut,
                         taint={"sut_ret_value_assert_count": 0})
        bundle = self._killer_bundle()
        site = {
            "op": "relational-flip",
            "before": "x > 0",
            "after": "x >= 0",
            "mut_rel_line": 1,
        }
        result = g.evaluate_sibling_test_ordering(
            bundle,
            {"m1": {"site": site, "kill_test_ids": ["t_kill"]}},
            {"t_slow": other_rec, "t_kill": killer_rec},
            lambda rec, _site: 1.0 if rec is other_rec else 0.0,
        )
        self.assertEqual(result["n_mutants"], 1)
        self.assertEqual(result["site_gbdt_native"]["probes_to_first_assert_kill"], 1.0)
        self.assertEqual(result["site_gbdt_native"]["mrr"], 1.0)
        self.assertEqual(result["sapient_affinity"]["probes_to_first_assert_kill"], 2.0)
        self.assertEqual(result["sapient_affinity"]["mrr"], 0.5)
        self.assertEqual(len(result["per_mutant"]), 1)


class TestKeepRealE1RegimeMetrics(unittest.TestCase):
    def test_keep_real_e1_retains_oos_and_reports_regime_metrics(self):
        py_sut = (
            "def f(x):\n"
            "    if x > 0:\n"
            "        y = x + 1\n"
            "        return y\n"
            "    return 0\n"
        )
        ts_sut = (
            "function f(x) {\n"
            "    if (x > 0) {\n"
            "        const y = x + 1;\n"
            "        return y;\n"
            "    }\n"
            "    return 0;\n"
            "}\n"
        )
        repos = [
            ("repo_a", "python"),
            ("repo_b", "python"),
            ("repo_c", "python"),
            ("repo_d", "typescript"),
            ("repo_e", "typescript"),
            ("repo_f", "typescript"),
        ]
        meta = [{"repo_id": r, "language": lang, "y": 0} for r, lang in repos]
        climb_mask, _ = hillclimb.partition(meta, canary_frac=0.2, seed=0)
        climb_repos = [meta[i]["repo_id"] for i in range(len(meta)) if bool(climb_mask[i])]
        lang_of = dict(repos)
        rec_by_lang = {
            "python": {
                "language": "python",
                "test_code_normalized": "def test_f():\n    assert f(42) == 0\n",
                "resolved_sut": [{"path": "m.py", "symbol": "f", "code": py_sut, "line_span": [1, 5]}],
                "taint_signals": {"sut_return_fields": ["alpha"], "observed_return_fields": ["alpha"]},
            },
            "typescript": {
                "language": "typescript",
                "test_code_normalized": "test('f', () => { expect(f(42)).toBe(0); });\n",
                "resolved_sut": [{"path": "m.ts", "symbol": "f", "code": ts_sut, "line_span": [1, 7]}],
                "taint_signals": {"sut_return_fields": ["alpha"], "observed_return_fields": ["alpha"]},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool_path = root / "pool.jsonl"
            site_path = root / "sites.jsonl"
            out_dir = root / "out"
            pool_rows = []
            oos_repo = climb_repos[0]
            for repo_id, _language in repos:
                for suffix in ("0", "1"):
                    rec = dict(rec_by_lang[lang_of[repo_id]])
                    rec["repo_id"] = repo_id
                    pool_rows.append({"id": f"{repo_id}#{suffix}", "y": 0, "record": rec})
            rec_oos = dict(rec_by_lang[lang_of[oos_repo]])
            rec_oos["repo_id"] = oos_repo
            pool_rows.append({"id": f"{oos_repo}#oos", "y": 0, "record": rec_oos})
            with open(pool_path, "w", encoding="utf-8") as fh:
                for row in pool_rows:
                    fh.write(json.dumps(row) + "\n")

            site_rows = []
            for repo_id in climb_repos:
                language = lang_of[repo_id]
                for suffix in ("0", "1"):
                    row_id = f"{repo_id}#{suffix}"
                    site_rows.append(
                        {
                            "row_id": row_id,
                            "repo_id": repo_id,
                            "language": language,
                            "mut_line": 2,
                            "mut_rel_line": 1,
                            "mut_char_span": None,
                            "op": "relational-flip",
                            "before": "x > 0",
                            "after": "x >= 0",
                            "verdict": "SURVIVED",
                            "provenance": "real_survivor",
                            "scrub_tag": "TRUE_UNCHECKED_DEFECT",
                        }
                    )
                    site_rows.append(
                        {
                            "row_id": row_id,
                            "repo_id": repo_id,
                            "language": language,
                            "mut_line": 3,
                            "mut_rel_line": 2,
                            "mut_char_span": None,
                            "op": "delete-statement",
                            "before": "y = x + 1",
                            "after": "",
                            "verdict": "KILLED",
                            "provenance": "real_assert_kill",
                            "scrub_tag": "NA_KILLED",
                        }
                    )
            site_rows.append(
                {
                    "row_id": f"{oos_repo}#oos",
                    "repo_id": oos_repo,
                    "language": lang_of[oos_repo],
                    "mut_line": 4,
                    "mut_rel_line": 3,
                    "mut_char_span": None,
                    "op": "return-constant",
                    "before": "return y",
                    "after": "return 0",
                    "verdict": "SURVIVED",
                    "provenance": "real_survivor",
                    "scrub_tag": "OUT_OF_SCOPE_FOCUSED_TEST",
                }
            )
            equiv_repo = climb_repos[-1]
            equiv_row_id = f"{equiv_repo}#1"
            site_rows.append(
                {
                    "row_id": equiv_row_id,
                    "repo_id": equiv_repo,
                    "language": lang_of[equiv_repo],
                    "mut_line": 2,
                    "mut_rel_line": 1,
                    "mut_char_span": None,
                    "op": "relational-flip",
                    "before": "x > 0",
                    "after": "x >= 0",
                    "verdict": "SURVIVED",
                    "provenance": "real_survivor",
                    "scrub_tag": "EQUIVALENT_OR_BENIGN",
                }
            )
            with open(site_path, "w", encoding="utf-8") as fh:
                for row in site_rows:
                    fh.write(json.dumps(row) + "\n")

            rc = g.main(
                [
                    "--mode", "train",
                    "--site-pool", str(site_path),
                    "--pool", str(pool_path),
                    "--out", str(out_dir),
                    "--objective", "binary",
                    "--n-estimators", "10",
                    "--keep-real-e1",
                    "--no-controls",
                    "--eval-all-regimes",
                ]
            )
            self.assertEqual(rc, 0)
            metrics = json.loads((out_dir / "site_gbdt_metrics.json").read_text(encoding="utf-8"))
            oof = json.loads((out_dir / "oof_site_scores.json").read_text(encoding="utf-8"))
            self.assertTrue(metrics["keep_real_e1"])
            self.assertFalse(metrics["exclude_oos"])
            self.assertIn("regime_metrics", metrics)
            for regime in ("raw_e1", "equiv_scrubbed"):
                self.assertIn(regime, metrics["regime_metrics"])
                self.assertIn("model", metrics["regime_metrics"][regime])
                self.assertIn("xmt", metrics["regime_metrics"][regime])
            expected_sites = len(climb_repos) * 4 + 2
            self.assertEqual(metrics["regime_metrics"]["raw_e1"]["n_sites"], expected_sites)
            self.assertEqual(
                metrics["regime_metrics"]["equiv_scrubbed"]["n_sites"], expected_sites - 1
            )
            oof_row_ids = {entry["row_id"] for entry in oof["sites"]}
            self.assertIn(f"{oos_repo}#oos", oof_row_ids)
            self.assertEqual(
                sum(1 for entry in oof["sites"] if entry["row_id"] == equiv_row_id), 3
            )
            for key in ("n_sites", "n_rows", "n_mixed", "n_all_kill", "n_all_survive",
                        "auroc", "brier", "mean_pred", "mean_y"):
                self.assertIn(key, metrics["all_regime_calibration"])
            self.assertEqual(set(metrics["cross_regime"]), {"mixed", "all_kill", "all_survive"})


class TestBlendedSiteRankerBundle(unittest.TestCase):
    def test_frozen_bundle_schema_blend_and_unseen_op_fallback(self):
        bundle_path = Path(__file__).resolve().parents[3] / "models" / "v3_site_ranker_bundle.json"
        self.assertTrue(bundle_path.is_file(), f"missing frozen bundle: {bundle_path}")
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        self.assertEqual(bundle["schema_version"], 3)
        self.assertEqual(bundle["kind"], "site_gbdt_native")
        self.assertEqual(bundle["blend_gbdt_weight"], 0.25)
        self.assertEqual(bundle["blend_op_weight"], 0.75)
        self.assertIn("op_survival_priors", bundle)
        self.assertIn("global_op_prior", bundle)
        self.assertEqual(len(bundle["feature_names"]), 53)

        rec = {
            "language": "python",
            "resolved_sut": [{"code": "def f(x):\n    if x >= 10:\n        return x\n    return 0\n"}],
            "sut_line_span": [1, 4],
            "test_code_normalized": "def test_f():\n    assert f(10) == 10\n",
            "taint_signals": {},
        }
        cands = [
            {"op": "boolean-flip", "line": 2, "before": "and", "after": "or"},
            {"op": "return-constant", "line": 3, "before": "x", "after": "None"},
            {"op": "completely-unseen-op", "line": 4, "before": "0", "after": "1"},
        ]
        blended = g.rank_candidate_sites_gbdt(bundle, rec, cands)
        self.assertEqual(len(blended), 3)
        no_prior_bundle = {k: v for k, v in bundle.items() if k != "op_survival_priors"}
        raw_probs = g.rank_candidate_sites_gbdt(no_prior_bundle, rec, cands)
        for p_b, p_r, cand in zip(blended, raw_probs, cands):
            prior = bundle["op_survival_priors"].get(cand["op"], bundle["global_op_prior"])
            expected = 0.25 * p_r + 0.75 * prior
            self.assertAlmostEqual(p_b, expected, places=12)


if __name__ == "__main__":
    unittest.main()
