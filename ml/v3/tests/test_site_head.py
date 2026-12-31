#!/usr/bin/env python3
"""Unit tests for anchored_768 segment RoPE and the span-level site-survival head."""

import glob
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V3_DIR = HERE.parent
V2_DIR = V3_DIR.parent / "v2"
for _p in (str(V3_DIR), str(V2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import site_head as sh  # noqa: E402
from backbones.nomic_bert_fast import NomicBertConfig, NomicBertModel  # noqa: E402


def tiny_config(n_positions=8192, n_embd=64, n_head=4, n_layer=2, n_inner=128, vocab_size=128):
    return NomicBertConfig(
        vocab_size=vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        n_inner=n_inner,
        n_positions=n_positions,
        type_vocab_size=2,
        embd_pdrop=0.0,
        resid_pdrop=0.0,
        attn_pdrop=0.0,
    )


def find_tokenizer():
    hub = os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
    found = glob.glob(f"{hub}/models--nomic-ai--CodeRankEmbed/snapshots/*")
    if not found:
        return None
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(found[0], trust_remote_code=False)


def synthetic_rec(test_text, sut_code, language="python"):
    return {
        "language": language,
        "repo_id": "synthetic/repo",
        "test_code_normalized": test_text,
        "inlined_helpers": [],
        "resolved_sut": [{"path": "pkg/mod.py", "symbol": "f", "code": sut_code, "line_span": [1, 20]}],
        "resolved_sut_callees": [],
        "taint_signals": {},
    }


class TestNomicFastCompat(unittest.TestCase):
    def test_default_path_bitwise_identical(self):
        torch.manual_seed(0)
        model = NomicBertModel(tiny_config()).eval()
        ids = torch.randint(1, 120, (2, 16))
        mask = torch.ones_like(ids)
        mask[1, 12:] = 0
        with torch.no_grad():
            a = model(input_ids=ids, attention_mask=mask).last_hidden_state
            b = model(input_ids=ids, attention_mask=mask, position_ids=None, extra_emb=None).last_hidden_state
            c = model(ids, mask, None, None, None).last_hidden_state
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(a, c))

    def test_custom_position_ids_and_extra_emb_forward_backward(self):
        torch.manual_seed(1)
        model = NomicBertModel(tiny_config()).train()
        ids = torch.randint(1, 120, (2, 16))
        mask = torch.ones_like(ids)
        pos = torch.arange(16).unsqueeze(0).expand(2, 16).clamp(max=14).clone()
        extra = torch.randn(2, 16, 64, requires_grad=True)
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, extra_emb=extra)
        self.assertEqual(tuple(out.last_hidden_state.shape), (2, 16, 64))
        self.assertTrue(torch.isfinite(out.last_hidden_state).all())
        out.last_hidden_state.sum().backward()
        self.assertIsNotNone(extra.grad)
        self.assertTrue(torch.isfinite(extra.grad).all())
        self.assertTrue(any(p.grad is not None for p in model.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters()))

    def test_explicit_default_positions_match_default(self):
        torch.manual_seed(2)
        model = NomicBertModel(tiny_config()).eval()
        ids = torch.randint(1, 120, (2, 16))
        pos = torch.arange(16).unsqueeze(0).expand(2, 16)
        with torch.no_grad():
            a = model(input_ids=ids).last_hidden_state
            b = model(input_ids=ids, position_ids=pos).last_hidden_state
        self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-6))


class TestAnchoredPositions(unittest.TestCase):
    def test_disjoint_and_invariant_under_test_length(self):
        short = sh.build_position_ids(10, 30, "anchored_768")
        test_pos = short[:10]
        sut_pos = short[10:]
        self.assertLess(int(test_pos.max().item()), 768)
        self.assertGreaterEqual(int(sut_pos.min().item()), 768)
        self.assertLess(int(sut_pos.max().item()), 2048)

        long = sh.build_position_ids(50, 70, "anchored_768")
        self.assertTrue(torch.equal(sut_pos, long[50:]))
        self.assertLess(int(long[:50].max().item()), 768)
        self.assertGreaterEqual(int(long[50:].min().item()), 768)

        cont = sh.build_position_ids(10, 30, "continuous")
        self.assertTrue(torch.equal(cont, torch.arange(30)))

    def test_encoded_segments_respect_caps_and_invariance(self):
        tok = find_tokenizer()
        if tok is None:
            self.skipTest("CodeRankEmbed tokenizer snapshot unavailable")
        sut_code = "def f(a, b):\n    if a > b:\n        return a + b\n    return a - b\n"
        short_rec = synthetic_rec("def test():\n    assert f(1, 2) == 3\n", sut_code)
        long_rec = synthetic_rec("def test_other():\n    " + "x = 1; " * 200 + "\n    assert f(2, 1) == 1\n", sut_code)
        span = [sut_code.index("a > b"), sut_code.index("a > b") + len("a > b")]
        sites = [{"mut_char_span": span, "op": "operator_flip"}]
        enc_s, map_s = sh.encode_row_with_sites(tok, short_rec, sites, rope_mode="anchored_768")
        enc_l, map_l = sh.encode_row_with_sites(tok, long_rec, sites, rope_mode="anchored_768")
        self.assertEqual(len(map_s), 1)
        self.assertEqual(len(map_l), 1)
        self.assertLessEqual(enc_s["sep_idx"], 768)
        self.assertLessEqual(enc_l["sep_idx"], 768)
        self.assertGreater(enc_l["sep_idx"], enc_s["sep_idx"])
        sut_len = min(enc_s["length"] - enc_s["sep_idx"], enc_l["length"] - enc_l["sep_idx"])
        pos_s = sh.build_position_ids(enc_s["sep_idx"], enc_s["length"])
        pos_l = sh.build_position_ids(enc_l["sep_idx"], enc_l["length"])
        self.assertTrue(torch.equal(pos_s[enc_s["sep_idx"]:enc_s["sep_idx"] + sut_len],
                                    pos_l[enc_l["sep_idx"]:enc_l["sep_idx"] + sut_len]))
        self.assertLess(int(pos_s[:enc_s["sep_idx"]].max().item()), 768)
        self.assertGreaterEqual(int(pos_s[enc_s["sep_idx"]].item()), 768)
        self.assertLess(int(pos_s.max().item()), 2048)
        self.assertLess(int(pos_l.max().item()), 2048)

    def test_long_sut_anchor_stays_below_2048(self):
        tok = find_tokenizer()
        if tok is None:
            self.skipTest("CodeRankEmbed tokenizer snapshot unavailable")
        sut_code = "\n".join(f"    x{i} = {i}" for i in range(3000)) + "\n"
        rec = synthetic_rec("def test():\n    pass\n", sut_code)
        enc, mapped = sh.encode_row_with_sites(tok, rec, [{"mut_char_span": [4, 7], "op": "literal_flip"}],
                                               rope_mode="anchored_768")
        self.assertLessEqual(enc["length"], 2048)
        pos = sh.build_position_ids(enc["sep_idx"], enc["length"])
        self.assertLess(int(pos.max().item()), 2048)
        if mapped:
            self.assertLess(int(pos.max().item()), 2048)


class TestESutZeroInit(unittest.TestCase):
    def test_step0_matches_zero_extra_emb_bitwise(self):
        torch.manual_seed(3)
        backbone = NomicBertModel(tiny_config()).eval()
        model = sh.SiteSurvivalModel(backbone, rope_mode="anchored_768").eval()
        self.assertTrue(torch.equal(model.E_sut.detach(), torch.zeros_like(model.E_sut)))
        ids = torch.randint(1, 100, (2, 16))
        mask = torch.ones_like(ids)
        mask[1, 12:] = 0
        sep = torch.tensor([6, 8])
        with torch.no_grad():
            h_model = model.encode_sequences(ids, mask, sep)
            pos = sh.build_position_ids(sep, 16, "anchored_768")
            h_none = backbone(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state
            h_zero = backbone(input_ids=ids, attention_mask=mask, position_ids=pos,
                              extra_emb=torch.zeros(2, 16, 64)).last_hidden_state
            spans = [(0, 6, 10, "return_replace"), (1, 8, 12, "operator_flip")]
            logits_model = model.score_spans(h_model, spans)
            logits_none = model.score_spans(h_none, spans)
        self.assertTrue(torch.equal(h_model, h_none))
        self.assertTrue(torch.equal(h_model, h_zero))
        self.assertTrue(torch.equal(logits_model, logits_none))

    def test_e_sut_receives_gradient(self):
        torch.manual_seed(4)
        backbone = NomicBertModel(tiny_config()).train()
        model = sh.SiteSurvivalModel(backbone, rope_mode="anchored_768").train()
        ids = torch.randint(1, 100, (1, 12))
        sep = torch.tensor([4])
        h = model.encode_sequences(ids, None, sep)
        logits = model.score_spans(h, [(0, 4, 8, "return_replace"), (0, 8, 10, "operator_flip")])
        loss = sh.pairwise_ranking_loss(logits[:1], logits[1:])
        loss.backward()
        self.assertIsNotNone(model.E_sut.grad)
        self.assertTrue(torch.isfinite(model.E_sut.grad).all())


class TestSpanAlignment(unittest.TestCase):
    def test_map_char_span_fake_offsets(self):
        offsets = [(0, 0), (0, 5), (0, 0), (0, 3), (3, 4), (5, 6), (0, 0)]
        self.assertEqual(sh.map_char_span(offsets, 2, [1, 4], 0, 7), (3, 5))
        self.assertEqual(sh.map_char_span(offsets, 2, [5, 6], 0, 7), (5, 6))
        self.assertIsNone(sh.map_char_span(offsets, 2, [4, 5], 0, 7))
        self.assertIsNone(sh.map_char_span(offsets, 2, [10, 12], 0, 7))
        self.assertIsNone(sh.map_char_span(offsets, 2, [0, 2], 10, 7))
        self.assertIsNone(sh.map_char_span(offsets, 2, None, 0, 7))

    def test_fast_tokenizer_alignment_synthetic(self):
        tok = find_tokenizer()
        if tok is None:
            self.skipTest("CodeRankEmbed tokenizer snapshot unavailable")
        sut_code = "def add(a, b):\n    if a > b:\n        return a + b\n    return a - b\n"
        rec = synthetic_rec("def test_add():\n    assert add(1, 2) == 3\n", sut_code)
        cmp_text = "a > b"
        add_text = "a + b"
        cmp_start = sut_code.index(cmp_text)
        add_start = sut_code.index(add_text)
        sites = [
            {"mut_char_span": [cmp_start, cmp_start + len(cmp_text)], "op": "operator_flip", "tag": "cmp"},
            {"mut_char_span": [add_start, add_start + len(add_text)], "op": "return_replace", "tag": "add"},
        ]
        enc, mapped = sh.encode_row_with_sites(tok, rec, sites, rope_mode="anchored_768")
        self.assertEqual(len(mapped), 2)
        ids = enc["input_ids"].tolist()
        for m in mapped:
            self.assertGreaterEqual(m["tok_start"], enc["sep_idx"])
            self.assertLess(m["tok_start"], m["tok_end"])
            self.assertLessEqual(m["tok_end"], len(ids))
            decoded = tok.decode(ids[m["tok_start"]:m["tok_end"]]).strip()
            if m["site"]["tag"] == "cmp":
                self.assertEqual(decoded.replace(" ", ""), "a>b")
            else:
                self.assertEqual(decoded.replace(" ", ""), "a+b")

    def test_rank_candidate_sites_api(self):
        tok = find_tokenizer()
        if tok is None:
            self.skipTest("CodeRankEmbed tokenizer snapshot unavailable")
        torch.manual_seed(5)
        cfg = tiny_config(vocab_size=30528, n_embd=32, n_head=2, n_layer=1, n_inner=64)
        model = sh.SiteSurvivalModel(NomicBertModel(cfg), rope_mode="anchored_768").eval()
        sut_code = "def add(a, b):\n    if a > b:\n        return a + b\n    return a - b\n"
        rec = synthetic_rec("def test_add():\n    assert add(1, 2) == 3\n", sut_code)
        add_start = sut_code.index("a + b")
        cands = [
            {"line": 2, "op": "operator_flip"},
            {"mut_char_span": [add_start, add_start + len("a + b")], "op": "return_replace"},
            {"line": 999, "op": "other"},
        ]
        probs = sh.rank_candidate_sites(model, tok, rec, cands, device="cpu")
        self.assertEqual(len(probs), 3)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
        self.assertEqual(probs[2], 0.5)
        probs2 = sh.rank_candidate_sites(model, tok, rec, cands, device="cpu")
        self.assertEqual(probs, probs2)
        self.assertEqual(sh.rank_candidate_sites(model, tok, rec, [], device="cpu"), [])

    def test_alignment_skips_truncated_tail(self):
        tok = find_tokenizer()
        if tok is None:
            self.skipTest("CodeRankEmbed tokenizer snapshot unavailable")
        sut_code = "def f(a):\n" + "".join(f"    x{i} = a + {i}\n" for i in range(80)) + "    return a + 999\n"
        rec = synthetic_rec("def test():\n    pass\n", sut_code)
        early = sut_code.index("a + 0")
        late = sut_code.index("a + 999")
        sites = [
            {"mut_char_span": [early, early + len("a + 0")], "op": "operator_flip", "tag": "early"},
            {"mut_char_span": [late, late + len("a + 999")], "op": "return_replace", "tag": "late"},
        ]
        _, mapped = sh.encode_row_with_sites(tok, rec, sites, rope_mode="anchored_768", max_len=64)
        tags = [m["site"]["tag"] for m in mapped]
        self.assertNotIn("late", tags)


class TestPairwiseRankingLoss(unittest.TestCase):
    def test_loss_decreases_on_gradients(self):
        logits = torch.nn.Parameter(torch.zeros(3))
        labels = [0, 1, 0]
        pos_idx = [i for i, y in enumerate(labels) if y == 1]
        neg_idx = [i for i, y in enumerate(labels) if y == 0]
        opt = torch.optim.SGD([logits], lr=0.5)
        losses = []
        for _ in range(30):
            opt.zero_grad()
            loss = sh.pairwise_ranking_loss(logits[pos_idx], logits[neg_idx])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        self.assertLess(losses[-1], losses[0])
        with torch.no_grad():
            self.assertGreater(float(logits[pos_idx[0]]), float(logits[neg_idx[0]]))
            self.assertGreater(float(logits[pos_idx[0]]), float(logits[neg_idx[1]]))

    def test_within_sut_aggregation(self):
        logits = torch.tensor([1.0, 0.0, 2.0, 0.5], requires_grad=True)
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
        row_sizes = [2, 2]
        loss = sh.within_sut_pair_loss(logits, labels, row_sizes)
        expected = (torch.nn.functional.softplus(-(logits[0] - logits[1])) +
                    torch.nn.functional.softplus(-(logits[2] - logits[3]))) / 2
        self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=6)
        self.assertEqual(float(sh.within_sut_pair_loss(logits.detach(), torch.tensor([0.0, 0.0, 0.0, 0.0]), row_sizes)), 0.0)


class TestRankingMetrics(unittest.TestCase):
    def test_metric_math(self):
        m = sh.ranking_metrics([1, 0, 0], [0.9, 0.2, 0.1])
        self.assertEqual(m["hit@1"], 1.0)
        self.assertEqual(m["hit@3"], 1.0)
        self.assertEqual(m["mrr"], 1.0)
        self.assertEqual(m["probes_to_first_survivor"], 1.0)
        m = sh.ranking_metrics([0, 1, 0], [0.9, 0.2, 0.1])
        self.assertEqual(m["hit@1"], 0.0)
        self.assertEqual(m["hit@3"], 1.0)
        self.assertAlmostEqual(m["mrr"], 0.5)
        self.assertEqual(m["probes_to_first_survivor"], 2.0)
        m = sh.ranking_metrics([0, 0, 1], [0.5, 0.4, 0.3])
        self.assertEqual(m["hit@1"], 0.0)
        self.assertEqual(m["hit@3"], 1.0)
        self.assertAlmostEqual(m["mrr"], 1.0 / 3.0)
        self.assertEqual(m["probes_to_first_survivor"], 3.0)
        m = sh.ranking_metrics([0, 0, 0, 1], [0.5, 0.4, 0.3, 0.2])
        self.assertEqual(m["hit@1"], 0.0)
        self.assertEqual(m["hit@3"], 0.0)
        self.assertAlmostEqual(m["mrr"], 0.25)
        self.assertEqual(m["probes_to_first_survivor"], 4.0)

    def test_aggregate_metrics(self):
        rows = [
            sh.ranking_metrics([1, 0], [0.9, 0.1]),
            sh.ranking_metrics([0, 1], [0.9, 0.1]),
        ]
        agg = sh.aggregate_metrics(rows)
        self.assertAlmostEqual(agg["hit@1"], 0.5)
        self.assertAlmostEqual(agg["mrr"], 0.75)
        self.assertAlmostEqual(agg["probes_to_first_survivor"], 1.5)
        self.assertEqual(sh.aggregate_metrics([])["hit@1"], 0.0)

    def test_xmt_heuristic_ordering(self):
        self.assertEqual(sh.canonical_op("FnValue"), "fnvalue")
        self.assertEqual(sh.canonical_op("return_replace"), "return")
        self.assertEqual(sh.canonical_op("ConditionalExpression"), "branch")
        self.assertEqual(sh.canonical_op("operator_flip"), "flip")
        self.assertEqual(sh.canonical_op("negate-condition"), "negate")
        self.assertEqual(sh.canonical_op("string_empty"), "other")
        self.assertEqual(sh.canonical_op("never-seen-op"), "<unk>")
        ops = ["delete", "string_empty", "negate-condition", "return_replace", "fnvalue", "ConditionalExpression"]
        scores = [-float(sh.xmt_priority(op)) for op in ops]
        order = sorted(range(len(ops)), key=lambda i: (-scores[i], i))
        ordered_ops = [ops[i] for i in order]
        self.assertEqual(set(ordered_ops[:2]), {"return_replace", "fnvalue"})
        self.assertEqual(set(ordered_ops[2:4]), {"negate-condition", "ConditionalExpression"})
        self.assertEqual(ordered_ops[4], "string_empty")
        self.assertEqual(ordered_ops[5], "delete")
        self.assertEqual(order, [3, 4, 2, 5, 1, 0])

    def test_repo_folds_are_repo_disjoint(self):
        repo_langs = {f"repo{i}": ["python", "csharp", "typescript", "rust"][i % 4] for i in range(20)}
        folds = sh.assign_repo_folds(repo_langs, n_folds=5, seed=0)
        self.assertEqual(set(folds), set(repo_langs))
        self.assertTrue(set(folds.values()) <= {0, 1, 2, 3, 4})


class TestScopeExclusion(unittest.TestCase):
    def test_site_excluded_rules(self):
        self.assertTrue(sh._site_excluded({"scrub_tag": "EQUIVALENT_OR_BENIGN"}))
        self.assertTrue(sh._site_excluded({"scrub_tag": "equivalent_or_benign"}, exclude_oos=False))
        self.assertTrue(sh._site_excluded({"scrub_tag": "OUT_OF_SCOPE_FOCUSED_TEST"}))
        self.assertFalse(sh._site_excluded({"scrub_tag": "OUT_OF_SCOPE_FOCUSED_TEST"}, exclude_oos=False))
        self.assertFalse(sh._site_excluded({"scrub_tag": None}))
        self.assertFalse(sh._site_excluded({}))

    def test_build_dataset_excludes_oos_by_default(self):
        tok = find_tokenizer()
        if tok is None:
            self.skipTest("CodeRankEmbed tokenizer snapshot unavailable")
        sut_code = "def add(a, b):\n    if a > b:\n        return a + b\n    return a - b\n"
        rec = synthetic_rec("def test_add():\n    assert add(1, 2) == 3\n", sut_code)
        start = sut_code.index("a + b")
        base_site = {"mut_char_span": [start, start + len("a + b")], "op": "return_replace",
                     "verdict": "SURVIVED"}
        site_rows = [
            {"row_id": "keep", "repo_id": "synthetic/repo", "scrub_tag": None, **base_site},
            {"row_id": "oos", "repo_id": "synthetic/repo", "scrub_tag": "OUT_OF_SCOPE_FOCUSED_TEST", **base_site},
            {"row_id": "equiv", "repo_id": "synthetic/repo", "scrub_tag": "EQUIVALENT_OR_BENIGN", **base_site},
        ]
        pool = {
            rid: {"id": rid, "repo_id": "synthetic/repo", "language": "python", "record": rec}
            for rid in ("keep", "oos", "equiv")
        }
        ds_default = sh.build_dataset(tok, site_rows, pool, "anchored_768")
        self.assertEqual([r["row_id"] for r in ds_default], ["keep"])
        ds_all = sh.build_dataset(tok, site_rows, pool, "anchored_768", exclude_oos=False)
        self.assertEqual(sorted(r["row_id"] for r in ds_all), ["keep", "oos"])


class TestEvaluateRowsScopeAndLanguage(unittest.TestCase):
    def _toy_model(self):
        torch.manual_seed(6)
        return sh.SiteSurvivalModel(NomicBertModel(tiny_config()), rope_mode="anchored_768").eval()

    @staticmethod
    def _row(row_id, language, sites, length=8, sep=2):
        return {
            "row_id": row_id,
            "repo_id": "repo/" + row_id,
            "language": language,
            "input_ids": np.ones(length, dtype=np.int64),
            "token_type_ids": np.zeros(length, dtype=np.int64),
            "sep_idx": sep,
            "length": length,
            "sites": sites,
        }

    @staticmethod
    def _site(start, y, tag=None):
        return {"tok_start": start, "tok_end": start + 2, "op": "return_replace", "y": int(y),
                "scrub_tag": tag}

    def test_filters_oos_preserves_four_values_and_groups_language(self):
        model = self._toy_model()
        rows = [
            self._row("r1", "python", [self._site(2, 1), self._site(4, 0)]),
            self._row("r2", "python", [self._site(2, 1, "OUT_OF_SCOPE_FOCUSED_TEST"), self._site(4, 0)]),
            self._row("r3", "csharp", [self._site(2, 0, "EQUIVALENT_OR_BENIGN"),
                                       self._site(4, 1), self._site(6, 0)]),
        ]
        out = sh.evaluate_rows(model, rows, "cpu", max_len=8, fold=0, exclude_oos=True)
        self.assertEqual(len(out), 4)
        fold_metrics, oof, model_rows, xmt_rows = out
        self.assertEqual(fold_metrics["n_mixed_suts"], 2)
        self.assertEqual(set(fold_metrics["by_language"]), {"python", "csharp"})
        self.assertEqual(fold_metrics["by_language"]["python"]["n_mixed_suts"], 1)
        self.assertEqual(fold_metrics["by_language"]["csharp"]["n_mixed_suts"], 1)
        for entry in fold_metrics["by_language"].values():
            self.assertEqual(set(entry["model"]), {"hit@1", "hit@3", "mrr", "probes_to_first_survivor"})
        r3_oof = [o for o in oof if o["row_id"] == "r3"]
        self.assertEqual(len(r3_oof), 2)
        self.assertEqual(len(model_rows), len(xmt_rows))

        out_all = sh.evaluate_rows(model, rows, "cpu", max_len=8, fold=0, exclude_oos=False)
        fold_all, oof_all, _, _ = out_all
        self.assertEqual(fold_all["n_mixed_suts"], 3)
        self.assertEqual(fold_all["by_language"]["python"]["n_mixed_suts"], 2)
        self.assertEqual(len([o for o in oof_all if o["row_id"] == "r3"]), 2)

    def test_by_language_metrics_helper(self):
        model_rows = [{"hit@1": 1.0, "hit@3": 1.0, "mrr": 1.0, "probes_to_first_survivor": 1.0,
                       "language": "python"}]
        xmt_rows = [{"hit@1": 0.0, "hit@3": 0.0, "mrr": 0.5, "probes_to_first_survivor": 2.0,
                     "language": "python"}]
        grouped = sh._by_language_metrics(model_rows, xmt_rows)
        self.assertEqual(grouped["python"]["n_mixed_suts"], 1)
        self.assertEqual(grouped["python"]["model"]["mrr"], 1.0)
        self.assertEqual(grouped["python"]["xmt"]["mrr"], 0.5)


class TestTrainScopeAndLanguageMetrics(unittest.TestCase):
    def _run_train(self, out_dir, extra_args):
        repos = [f"repo{i}" for i in range(5)]
        langs = ["python", "csharp", "typescript", "rust", "python"]
        pool_rows = [{"id": f"r{i}", "repo_id": repos[i]} for i in range(5)]
        dataset = []
        for i, repo in enumerate(repos):
            dataset.append({
                "row_id": f"r{i}",
                "repo_id": repo,
                "language": langs[i],
                "input_ids": np.ones(8, dtype=np.int64),
                "token_type_ids": np.zeros(8, dtype=np.int64),
                "sep_idx": 2,
                "length": 8,
                "sites": [
                    {"tok_start": 2, "tok_end": 4, "op": "return_replace", "y": 1, "scrub_tag": None},
                    {"tok_start": 4, "tok_end": 6, "op": "flip", "y": 0, "scrub_tag": None},
                ],
            })
        site_pool_path = Path(out_dir) / "sites.jsonl"
        site_pool_path.write_text(json.dumps({"repo_id": "repo0", "row_id": "r0"}) + "\n",
                                  encoding="utf-8")
        dataset_calls = []

        def fake_build_dataset(tok, site_rows, pool_by_id, rope_mode, **kwargs):
            dataset_calls.append(kwargs)
            return dataset

        argv = ["--site-pool", str(site_pool_path), "--pool", "unused", "--out", str(out_dir),
                "--epochs", "0", "--device", "cpu"] + list(extra_args)
        args = sh.build_arg_parser().parse_args(argv)
        torch.manual_seed(7)
        backbone_cfg = tiny_config()
        with mock.patch.object(sh.hillclimb, "block_holdout"), \
                mock.patch.object(sh.hillclimb, "load_pool", return_value=pool_rows), \
                mock.patch.object(sh.hillclimb, "partition",
                                  return_value=(np.ones(len(pool_rows), dtype=bool),
                                                np.zeros(len(pool_rows), dtype=bool))), \
                mock.patch.object(sh, "load_tokenizer", return_value=object()), \
                mock.patch.object(sh, "build_dataset", side_effect=fake_build_dataset), \
                mock.patch.object(sh, "load_backbone",
                                  side_effect=lambda *a, **k: NomicBertModel(backbone_cfg)), \
                mock.patch.object(sh, "assign_repo_folds",
                                  return_value={r: i for i, r in enumerate(repos)}), \
                mock.patch.object(sh, "save_site_model"):
            rc = sh.train(args)
        self.assertEqual(rc, 0)
        return dataset_calls, json.loads((Path(out_dir) / "site_metrics.json").read_text(encoding="utf-8"))

    def test_train_excludes_oos_by_default_and_logs_by_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls, metrics = self._run_train(tmp, [])
            self.assertTrue(calls[0]["exclude_oos"])
            self.assertIn("by_language", metrics["overall"])
            self.assertIn("python", metrics["overall"]["by_language"])
            self.assertIn("csharp", metrics["overall"]["by_language"])
            for fold_metrics in metrics["folds"].values():
                self.assertIn("by_language", fold_metrics)

    def test_train_include_oos_flag_disables_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls, _ = self._run_train(tmp, ["--include-oos"])
            self.assertFalse(calls[0]["exclude_oos"])


if __name__ == "__main__":
    unittest.main()
