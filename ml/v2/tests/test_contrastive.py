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
        self.assertIn("assert (other) is not None", out)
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
        self.assertIn("assert (item) is not None", out)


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
    def test_xunit_nunit_fluent(self):
        code = (
            "Assert.Equal(Expected(a, b), Actual(c, d));\n"
            "Assert.AreEqual(1, Compute(2, 3));\n"
            "Assert.That(result, Is.EqualTo(42));\n"
            "result.Should().Be(42);\n"
            "collection.Should().BeEquivalentTo(new[] { 1, 2 });\n"
            "sut.Should().NotBeNull();\n"
        )
        out, edits = cp.weaken_test_code(code, "csharp")
        self.assertIn("Assert.NotNull(Actual(c, d));", out)
        self.assertIn("Assert.NotNull(Compute(2, 3));", out)
        self.assertIn("Assert.NotNull(result);", out)
        self.assertIn("result.Should().NotBeNull();", out)
        self.assertIn("collection.Should().NotBeNull();", out)
        self.assertIn("sut.Should().NotBeNull();", out)
        self.assertEqual(len(edits), 5)
        self.assertNotIn("Assert.Equal", out)
        self.assertNotIn("Assert.That", out)
        self.assertNotIn("BeEquivalentTo", out)


class TestWeakenRust(unittest.TestCase):
    def test_nested_macros_tuples_msg_args(self):
        code = (
            'assert_eq!(compute(a, (b, c)), foo!(bar(1, 2)));\n'
            'assert_ne!(x, y, "msg {} {}", a, b);\n'
            'assert!(ok);\n'
        )
        out, edits = cp.weaken_test_code(code, "rust")
        self.assertIn("let _ = (&(compute(a, (b, c))), &(foo!(bar(1, 2)))); assert!(true);", out)
        self.assertIn("let _ = (&(x), &(y)); assert!(true);", out)
        self.assertIn("assert!(ok);", out)
        self.assertEqual(len(edits), 2)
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


if __name__ == "__main__":
    unittest.main()
