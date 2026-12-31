import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import contrastive_loss as cl  # noqa: E402
import contrastive_pairs as cp  # noqa: E402


class TestWeakenPython(unittest.TestCase):
    def test_assert_compare_and_multiline(self):
        src = (
            "def test_x(self):\n"
            "    self.assertEqual(compute(a, b), 3)\n"
            "    assert foo(\n"
            "        a,\n"
            "        b,\n"
            "    ) == bar(c)\n"
            "    assert other != 5\n"
            "    assert ok is not None\n"
        )
        out, edits = cp.weaken_test_code(src, "python")
        ast.parse(out)
        self.assertIn("self.assertIsNotNone(compute(a, b))", out)
        self.assertIn("assert (foo(", out)
        self.assertIn(") is not None", out)
        self.assertIn("assert other is not None", out)
        self.assertIn("assert ok is not None", out)
        self.assertNotIn("==", out)
        self.assertNotIn("!=", out)
        self.assertEqual(len(edits), 3)
        for e in edits:
            self.assertTrue({"line", "op", "before", "after"} <= set(e))
            self.assertIsInstance(e["line"], int)

    def test_skips_weak_and_non_compare(self):
        src = "def test_y(self):\n    assert isinstance(x, int)\n    assert flag\n    assert x is None\n"
        out, edits = cp.weaken_test_code(src, "python")
        self.assertEqual(out, src)
        self.assertEqual(edits, [])

    def test_assert_in_list_operators(self):
        src = "def test_z(self):\n    assert item in items\n    assert item not in items\n"
        out, edits = cp.weaken_test_code(src, "python")
        ast.parse(out)
        self.assertEqual(len(edits), 2)
        self.assertIn("assert item is not None", out)


class TestWeakenTS(unittest.TestCase):
    def test_balanced_parens_and_not_skip(self):
        code = (
            "expect(fn(a, (b + c), g(d, e))).toEqual({ k: [1, 2] });\n"
            "expect(x).not.toBe(y);\n"
            "expect(z).not.toEqual(w);\n"
            "expect(arr).toHaveLength(3);\n"
            "expect(a).toBeCloseTo(b, 4);\n"
        )
        out, edits = cp.weaken_test_code(code, "typescript")
        self.assertIn("expect(fn(a, (b + c), g(d, e))).toBeDefined();", out)
        self.assertIn("expect(x).not.toBe(y);", out)
        self.assertIn("expect(z).not.toEqual(w);", out)
        self.assertIn("expect(arr).toBeDefined();", out)
        self.assertIn("expect(a).toBeDefined();", out)
        self.assertEqual(len(edits), 3)
        self.assertNotIn("toEqual({", out)
        self.assertNotIn("toHaveLength", out)


class TestWeakenCSharp(unittest.TestCase):
    def test_xunit_nunit_fluent_shouldly_and_value_types(self):
        code = (
            "Assert.Equal(Expected(a, b), Actual(c, d));\n"
            "Assert.AreEqual(1, Compute(2, 3));\n"
            "Assert.AreEqual(\"Repository\", doc.OperationName);\n"
            "Assert.IsTrue(flag);\n"
            "StringAssert.Contains(output, \"ok\");\n"
            "Assert.That(result, Is.EqualTo(42));\n"
            "Assert.That(expectedEnergy, Is.EqualTo(Math.Round(energy, 2)));\n"
            "result.Should().Be(42);\n"
            "items.Should().HaveCount(3);\n"
            "collection.Should().BeEquivalentTo(new[] { 1, 2 });\n"
            "name.ShouldBe(\"alice\");\n"
            "sut.Should().NotBeNull();\n"
        )
        out, edits = cp.weaken_test_code(code, "csharp")
        self.assertIn("Assert.NotNull(Actual(c, d));", out)
        self.assertIn("_ = Compute(2, 3);", out)
        self.assertIn("Assert.NotNull(doc.OperationName);", out)
        self.assertIn("_ = flag;", out)
        self.assertIn("Assert.NotNull(output);", out)
        self.assertIn("_ = result;", out)
        self.assertIn("_ = Math.Round(energy, 2);", out)
        self.assertIn("_ = result.Should();", out)
        self.assertIn("_ = items.Should();", out)
        self.assertIn("collection.Should().NotBeNull();", out)
        self.assertIn("_ = name;", out)
        self.assertIn("sut.Should().NotBeNull();", out)
        self.assertNotIn(";;", out)
        self.assertNotIn("Assert.Equal", out)
        self.assertNotIn("Assert.That", out)
        self.assertNotIn("BeEquivalentTo", out)
        self.assertNotIn("ShouldBe(", out)
        self.assertNotIn("Assert.NotNull(expectedEnergy)", out)
        self.assertEqual(len(edits), 11)


class TestWeakenRust(unittest.TestCase):
    def test_nested_macros_tuples_msg_args_and_match_arm(self):
        code = (
            'assert_eq!(0, compute(a, (b, c)));\n'
            'assert_ne!(x, y, "msg {} {}", a, b);\n'
            'match r { Ok(v) => assert_eq!(v, 1), Err(_) => panic!() }\n'
            'assert!(ok);\n'
        )
        out, edits = cp.weaken_test_code(code, "rust")
        self.assertIn("let _ = compute(a, (b, c));", out)
        self.assertIn("let _ = x;", out)
        self.assertIn("Ok(v) => { let _ = v; }", out)
        self.assertIn("assert!(ok);", out)
        self.assertNotIn(";;", out)
        self.assertNotIn("assert!(true)", out)
        self.assertNotIn("(&(", out)
        self.assertEqual(len(edits), 3)
        self.assertNotIn("assert_eq!", out)
        self.assertNotIn("assert_ne!", out)


class TestGenerateTwins(unittest.TestCase):
    def _row(self, i, y, a_count, lang, code, repo="repoA"):
        return {
            "id": f"p{i}", "label": "DEFECT" if y else "OK", "language": lang,
            "repo_id": repo, "sac_counts": {"A": a_count},
            "record": {
                "repo_id": repo, "language": lang, "module_id": f"m{i}",
                "resolved_sut": ["sym"], "resolved_sut_callees": [], "inlined_helpers": [],
                "test_code_normalized": code,
                "taint_signals": {"sut_ret_value_assert_count": 2, "sut_ret_smoke_assert_count": 0},
            },
        }

    def test_forbidden_paths_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "canary_dev.jsonl"
            p.write_text("")
            with self.assertRaises(SystemExit):
                cp.generate_contrastive_twins(p, Path(d) / "out.jsonl")
            with self.assertRaises(SystemExit):
                cp.generate_contrastive_twins(Path(d) / "v2_holdout.jsonl", Path(d) / "out.jsonl")
            with self.assertRaises(SystemExit):
                cp.generate_contrastive_twins(Path(d) / "in.jsonl", Path(d) / "holdout_out.jsonl")

    def test_twin_selection_and_fields(self):
        rows = [
            self._row(1, 0, 2, "python", "def test_a(self):\n    assert f(x) == 1\n"),
            self._row(2, 0, 1, "python", "def test_b(self):\n    assert g(x) == 1\n"),
            self._row(3, 1, 5, "python", "def test_c(self):\n    assert h(x) == 1\n"),
            self._row(4, 0, 3, "rust", "fn t() { assert_eq!(a, b); }"),
        ]
        with tempfile.TemporaryDirectory() as d:
            pool = Path(d) / "pool.jsonl"
            out = Path(d) / "twins.jsonl"
            pool.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            summary = cp.generate_contrastive_twins(pool, out)
            twins = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual(summary["total_scanned"], 4)
            self.assertEqual(summary["eligible_ok"], 2)
            self.assertEqual(summary["twins_emitted"], 2)
            self.assertEqual(dict(summary["by_language"]), {"python": 1, "rust": 1})
            by_parent = {t["parent_id"]: t for t in twins}
            self.assertIn("p1", by_parent)
            self.assertIn("p4", by_parent)
            t = by_parent["p1"]
            self.assertEqual(t["id"], "p1::weak_twin")
            self.assertEqual(t["y"], 1)
            self.assertEqual(t["label"], "DEFECT")
            self.assertTrue(t["is_contrastive_twin"])
            self.assertEqual(t["sampling_slice"], "contrastive_twin")
            self.assertEqual(t["repo_id"], "repoA")
            self.assertEqual(t["module_id"], "m1")
            self.assertEqual(t["resolved_sut"], ["sym"])
            self.assertIn("is not None", t["record"]["test_code_normalized"])
            self.assertTrue(t["weakening_edits"])
            self.assertEqual(summary["before_mean_ret_value"], 2.0)
            self.assertEqual(summary["after_mean_ret_value"], 2.0)

    def test_relaxed_csharp_eligibility_only(self):
        rows = [
            {
                "id": "cs_s0_a1", "label": "OK", "language": "csharp", "repo_id": "r1",
                "sac_counts": {"S": 0, "A": 1},
                "record": {"repo_id": "r1", "language": "csharp", "test_code_normalized": "Assert.Equal(\"a\", sut.Name);",
                           "taint_signals": {"sut_ret_value_assert_count": 1}},
            },
            {
                "id": "cs_s1_a1", "label": "OK", "language": "csharp", "repo_id": "r1",
                "sac_counts": {"S": 1, "A": 1},
                "record": {"repo_id": "r1", "language": "csharp", "test_code_normalized": "Assert.Equal(\"a\", sut.Name);",
                           "taint_signals": {"sut_ret_value_assert_count": 1}},
            },
            {
                "id": "py_s0_a1", "label": "OK", "language": "python", "repo_id": "r1",
                "sac_counts": {"S": 0, "A": 1},
                "record": {"repo_id": "r1", "language": "python", "test_code_normalized": "assert sut() == 1",
                           "taint_signals": {"sut_ret_value_assert_count": 1}},
            },
        ]
        with tempfile.TemporaryDirectory() as d:
            pool = Path(d) / "pool.jsonl"
            out = Path(d) / "twins.jsonl"
            pool.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            summary = cp.generate_contrastive_twins(pool, out)
            twins = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual(summary["twins_emitted"], 1)
            self.assertEqual([t["parent_id"] for t in twins], ["cs_s0_a1"])


class TestSelectTwins(unittest.TestCase):
    def test_strict_isolation(self):
        train_rows = [
            {"id": "p1", "repo_id": "repoA"},
            {"id": "p2", "repo_id": "repoB"},
        ]
        twins = [
            {"id": "p1::weak_twin", "parent_id": "p1", "repo_id": "repoA"},
            {"id": "p2::weak_twin", "parent_id": "p2", "repo_id": "repoB"},
            {"id": "p3::weak_twin", "parent_id": "p3", "repo_id": "repoA"},
            {"id": "p1b::weak_twin", "parent_id": "p1", "repo_id": "repoVal"},
        ]
        kept = cl.select_train_twins_for_fold(train_rows, twins, {"repoB", "repoVal"})
        self.assertEqual([t["id"] for t in kept], ["p1::weak_twin"])


class _MiniBlock(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        return self.proj(x)


class _NomicBertLike(nn.Module):
    def __init__(self, n_layers=12, dim=8):
        super().__init__()
        self.embeddings = nn.Linear(dim, dim)
        self.emb_ln = nn.LayerNorm(dim)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([_MiniBlock(dim) for _ in range(n_layers)])

    def forward(self, x):
        return x


class _ModernBertInner(nn.Module):
    def __init__(self, n_layers=12, dim=8):
        super().__init__()
        self.embeddings = nn.Embedding(4, dim)
        self.layers = nn.ModuleList([_MiniBlock(dim) for _ in range(n_layers)])


class _ModernBertLike(nn.Module):
    def __init__(self, n_layers=12, dim=8):
        super().__init__()
        self.model = _ModernBertInner(n_layers, dim)
        self.head = nn.Linear(dim, 1)


class TestFreezeBottomLayers(unittest.TestCase):
    def test_nomicbert_style(self):
        model = _NomicBertLike()
        stats = cl.freeze_bottom_layers(model, 6)
        self.assertEqual(stats["total_layers"], 12)
        self.assertEqual(stats["frozen_layers"], 6)
        self.assertFalse(model.embeddings.weight.requires_grad)
        self.assertFalse(model.emb_ln.weight.requires_grad)
        for i, layer in enumerate(model.encoder.layers):
            want = i >= 6
            for p in layer.parameters():
                self.assertEqual(p.requires_grad, want, f"layer {i}")
        frozen_sum = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable_sum = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(stats["frozen_params"], frozen_sum)
        self.assertEqual(stats["trainable_params"], trainable_sum)
        self.assertGreater(stats["frozen_params"], 0)
        self.assertGreater(stats["trainable_params"], 0)

    def test_modernbert_style_and_wrapper(self):
        inner = _ModernBertLike()
        wrapper = nn.Module()
        wrapper.backbone = inner
        wrapper.head = nn.Linear(8, 1)
        stats = cl.freeze_bottom_layers(wrapper, 6)
        self.assertEqual(stats["total_layers"], 12)
        self.assertEqual(stats["frozen_layers"], 6)
        self.assertFalse(inner.model.embeddings.weight.requires_grad)
        for i, layer in enumerate(inner.model.layers):
            want = i >= 6
            for p in layer.parameters():
                self.assertEqual(p.requires_grad, want, f"layer {i}")
        self.assertTrue(wrapper.head.weight.requires_grad)
        self.assertTrue(any(p.requires_grad for p in wrapper.parameters()))

    def test_invalid_args(self):
        with self.assertRaises(ValueError):
            cl.freeze_bottom_layers(_NomicBertLike(), -1)
        empty = nn.Module()
        empty.fc = nn.Linear(2, 2)
        with self.assertRaises(ValueError):
            cl.freeze_bottom_layers(empty, 3)
        stats = cl.freeze_bottom_layers(empty, 0)
        self.assertEqual(stats["total_layers"], 0)
        self.assertEqual(stats["frozen_layers"], 0)


class TestPairwiseMarginLoss(unittest.TestCase):
    def test_exact_value_and_grads(self):
        z_weak = torch.tensor([0.2, 0.5], requires_grad=True)
        z_strong = torch.tensor([0.7, 0.1], requires_grad=True)
        margin = 1.0
        loss = cl.pairwise_margin_loss(z_weak, z_strong, margin)
        expected = (((margin - (z_weak - z_strong)).clamp(min=0)).mean())
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)
        # first pair diff -0.5 -> 1.5; second diff 0.4 -> 0.6 -> mean 1.05
        self.assertAlmostEqual(loss.item(), 1.05, places=6)
        loss.backward()
        self.assertTrue(torch.all(z_weak.grad < 0))
        self.assertTrue(torch.all(z_strong.grad > 0))

    def test_satisfied_margin_zero_grad(self):
        z_weak = torch.tensor([2.0, 3.0], requires_grad=True)
        z_strong = torch.tensor([0.0, 0.0], requires_grad=True)
        loss = cl.pairwise_margin_loss(z_weak, z_strong, 1.0)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.all(z_weak.grad == 0))
        self.assertTrue(torch.all(z_strong.grad == 0))

    def test_shape_and_empty_errors(self):
        with self.assertRaises(ValueError):
            cl.pairwise_margin_loss(torch.zeros(2), torch.zeros(3))
        with self.assertRaises(ValueError):
            cl.pairwise_margin_loss(torch.zeros(0), torch.zeros(0))


class TestContrastivePairSampler(unittest.TestCase):
    def _setup(self):
        train_rows = [
            {"id": f"r{i}", "repo_id": f"repo{i % 3}", "y": 0} for i in range(6)
        ]
        twins = [
            {"id": f"r{i}::weak_twin", "parent_id": f"r{i}", "repo_id": f"repo{i % 3}", "y": 1}
            for i in (0, 2, 4)
        ]
        return train_rows, twins

    def test_same_batch_pairs_deterministic_and_cover(self):
        train_rows, twins = self._setup()
        sampler = cl.ContrastivePairSampler(train_rows, twins, batch_size=4, seed=0, pairs_per_batch=1)
        batches = list(sampler)
        self.assertEqual(len(batches), len(sampler))
        seen_parents = []
        for b in batches:
            self.assertEqual(len(b["rows"]), 4)
            self.assertEqual(len(b["pair_positions"]), 1)
            sp, wp = b["pair_positions"][0]
            strong = b["rows"][sp]
            weak = b["rows"][wp]
            self.assertEqual(weak["parent_id"], strong["id"])
            self.assertEqual(weak["id"], strong["id"] + "::weak_twin")
            self.assertTrue(weak.get("is_contrastive_twin", True))
            seen_parents.append(strong["id"])
            ids = [r.get("id") for r in b["rows"]]
            self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(seen_parents), {"r0", "r2", "r4"})
        again = list(sampler)
        self.assertEqual([[r["id"] for r in b["rows"]] for b in batches],
                         [[r["id"] for r in b["rows"]] for b in again])
        sampler.set_epoch(1)
        ep1 = list(sampler)
        self.assertTrue(all(len(b["pair_positions"]) == 1 for b in ep1))
        self.assertTrue(all(b["rows"][p[1]]["parent_id"] == b["rows"][p[0]]["id"]
                            for b in ep1 for p in b["pair_positions"]))

    def test_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            cl.ContrastivePairSampler([], [], 0)


class TestStratifiedTwinPairBatcherAndLossIsolation(unittest.TestCase):
    def test_round_robin_language_balance(self):
        train_rows = [
            {"id": "ts1", "language": "typescript", "repo_id": "r1", "y": 0},
            {"id": "ts2", "language": "typescript", "repo_id": "r1", "y": 0},
            {"id": "ts3", "language": "typescript", "repo_id": "r1", "y": 0},
            {"id": "cs1", "language": "csharp", "repo_id": "r2", "y": 0},
        ]
        twins = [
            {"id": "ts1::weak_twin", "parent_id": "ts1", "language": "typescript", "repo_id": "r1", "y": 1},
            {"id": "ts2::weak_twin", "parent_id": "ts2", "language": "typescript", "repo_id": "r1", "y": 1},
            {"id": "ts3::weak_twin", "parent_id": "ts3", "language": "typescript", "repo_id": "r1", "y": 1},
            {"id": "cs1::weak_twin", "parent_id": "cs1", "language": "csharp", "repo_id": "r2", "y": 1},
        ]
        batcher = cl.StratifiedTwinPairBatcher(train_rows, twins, seed=0, pairs_per_batch=1)
        batcher.set_epoch(0)
        langs = []
        for _ in range(4):
            s_rows, w_rows = batcher.next_pairs()
            self.assertEqual(len(s_rows), 1)
            self.assertEqual(w_rows[0]["parent_id"], s_rows[0]["id"])
            langs.append(w_rows[0]["language"])
        self.assertEqual(langs.count("csharp"), 2)
        self.assertEqual(langs.count("typescript"), 2)

    def test_train_steps_dual_loss_excludes_twins_and_extra_parents(self):
        import numpy as np
        import train_cross_student as tcs

        class _FakeTok:
            pad_token_id = 0

        class _TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(16, 4)
                self.head = nn.Linear(4, 1)

            def forward(self, input_ids, attention_mask=None, token_type_ids=None):
                return self.head(self.emb(input_ids).mean(dim=1)).squeeze(-1)

        rows = [
            {"id": f"r{i}", "language": "csharp" if i == 0 else "typescript", "repo_id": f"repo{i}",
             "y": int(i % 2), "assert_kill_rate": 0.9 if i % 2 == 0 else 0.1, "record": {}}
            for i in range(4)
        ]
        twins = [
            {"id": "r0::weak_twin", "parent_id": "r0", "language": "csharp", "repo_id": "repo0",
             "y": 1, "assert_kill_rate": 0.0, "record": {}},
        ]
        enc = [{"input_ids": np.array([1, 2, 3, 4], dtype=np.int32), "attention_mask": np.array([1, 1, 1, 1], dtype=np.int32)} for _ in rows]
        tw_enc = [{"input_ids": np.array([1, 2, 3, 5], dtype=np.int32), "attention_mask": np.array([1, 1, 1, 1], dtype=np.int32)}]
        seen_dual_y = []
        orig_dual = tcs.dual_loss

        def _spy(logits, y, kill_rate=None, **kw):
            seen_dual_y.append(y.detach().tolist())
            return orig_dual(logits, y, kill_rate, **kw)

        tcs.dual_loss = _spy
        try:
            model = _TinyModel()
            losses = tcs.train_steps(
                model, _FakeTok(), rows, torch.device("cpu"), steps=2, batch=4, lr=1e-2,
                seed=0, log_every=0, encoded=enc, fold_twins=twins, twin_encoded=tw_enc,
                margin_weight=0.2, pairs_per_batch=1,
            )
        finally:
            tcs.dual_loss = orig_dual
        self.assertEqual(len(losses), 2)
        # Exactly the 4 real rows (2 pos, 2 neg) per step; zero synthetic twins or extra resampled parents.
        for ys in seen_dual_y:
            self.assertEqual(len(ys), 4)
            self.assertEqual(sum(ys), 2.0)

    def test_parent_id_parity_with_hillclimb_load_pool(self):
        import hillclimb

        raw_rows = [
            {
                "label": "OK", "language": "python", "repo_id": "repoA",
                "sac_counts": {"A": 2, "S": 0},
                "record": {
                    "repo_id": "repoA", "language": "python", "module_id": "m1",
                    "test_id": "tests/a.py::test_one", "file_path": "tests/a.py",
                    "test_code_normalized": "def test_one():\n    assert sut() == 1\n",
                    "taint_signals": {"sut_ret_value_assert_count": 1, "sut_ret_smoke_assert_count": 0},
                },
            },
            {
                "label": "OK", "language": "csharp", "repo_id": "repoB",
                "sac_counts": {"A": 1, "S": 0},
                "record": {
                    "repo_id": "repoB", "language": "csharp", "module_id": "m2",
                    "test_id": "FooTests::Bar", "file_path": "FooTests.cs",
                    "test_code_normalized": "Assert.Equal(\"x\", sut.Name);",
                    "taint_signals": {"sut_ret_value_assert_count": 1, "sut_ret_smoke_assert_count": 0},
                },
            },
        ]
        with tempfile.TemporaryDirectory() as d:
            pool = Path(d) / "pool.jsonl"
            out = Path(d) / "twins.jsonl"
            pool.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n")
            loaded = hillclimb.load_pool(pool)
            self.assertEqual([r["id"] for r in loaded], ["0", "1"])
            cp.generate_contrastive_twins(pool, out)
            twins = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual([t["parent_id"] for t in twins], ["0", "1"])
            kept = cl.select_train_twins_for_fold(loaded, twins, set())
            self.assertEqual(len(kept), 2)
            # Also verify fallback matching via parent_test_id when legacy twin has non-numeric parent_id
            legacy_twins = [dict(twins[0], parent_id="tests/a.py::test_one")]
            kept_fb = cl.select_train_twins_for_fold(loaded, legacy_twins, set())
            self.assertEqual(len(kept_fb), 1)
            self.assertEqual(kept_fb[0]["parent_id"], "0")

    def test_llrd_param_groups_and_lang_balanced_weights(self):
        import numpy as np
        import train_cross_student as tcs

        bb = _NomicBertLike(n_layers=12, dim=8)
        wrapper = nn.Module()
        wrapper.backbone = bb
        wrapper.head = nn.Linear(8, 1)
        groups = tcs.build_optimizer_param_groups(wrapper, lr=3e-5, llrd=0.85, head_lr=1e-4)
        all_ids = [id(p) for g in groups for p in g["params"]]
        trainable_ids = [id(p) for p in wrapper.parameters() if p.requires_grad]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(set(all_ids), set(trainable_ids))
        lr_by_param = {id(p): g["lr"] for g in groups for p in g["params"]}
        self.assertAlmostEqual(lr_by_param[id(wrapper.head.weight)], 1e-4, places=10)
        self.assertAlmostEqual(lr_by_param[id(bb.encoder.layers[11].proj.weight)], 3e-5, places=10)
        self.assertAlmostEqual(lr_by_param[id(bb.encoder.layers[0].proj.weight)], 3e-5 * (0.85 ** 11), places=10)
        self.assertAlmostEqual(lr_by_param[id(bb.embeddings.weight)], 3e-5 * (0.85 ** 12), places=10)

        rows = [{"language": "typescript", "repo_id": f"r{i}"} for i in range(9)] + [
            {"language": "csharp", "repo_id": "rc"}
        ]
        w = tcs.training_row_weights(rows, lang_balanced_weight=True)
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=6)
        self.assertGreater(w[-1], w[0] * 2.5)


if __name__ == "__main__":
    unittest.main()
