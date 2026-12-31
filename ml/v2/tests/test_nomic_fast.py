"""Parity, sampler, collation, and static-graph tests for nomic_bert_fast."""
import argparse
import glob
import json
import os
import tempfile
import subprocess
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent
ML_DIR = V2_DIR.parent
for _p in (str(V2_DIR), str(ML_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbones.nomic_bert_fast import (  # noqa: E402
    LengthBucketBatchSampler,
    NomicBertConfig,
    NomicBertModel,
    collate_encoded_batch,
)
import v2_features  # noqa: E402

POOL_DEFAULT = os.environ.get("NOMIC_FAST_POOL", str(Path(tempfile.gettempdir()) / "test-audit-work" / "v2_train_pool_v21.jsonl"))


def snapshot(repo_id="nomic-ai/CodeRankEmbed"):
    hub = os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
    found = glob.glob(f"{hub}/models--{repo_id.replace('/', '--')}/snapshots/*")
    if not found:
        raise FileNotFoundError(f"missing snapshot for {repo_id} under {hub}")
    return found[0]


def cap_head_tail(tok, text, cap=768):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= cap:
        return text
    half = cap // 2
    return tok.decode(ids[:half], skip_special_tokens=False) + "\n...\n" + tok.decode(ids[-half:], skip_special_tokens=False)


def encode_pair_item(tok, record, max_len=2048, test_cap=768):
    left, right = v2_features.pair_texts_assertion_first(record)
    left = cap_head_tail(tok, left, cap=test_cap)
    enc = tok(left if left.strip() else " ", right if right.strip() else " ",
              add_special_tokens=True, truncation="only_second", max_length=max_len)
    return {k: np.asarray(v, dtype=np.int32) for k, v in enc.items() if isinstance(v, list)}


def load_real_items(tok, pool, n=32, max_len=2048, min_len=128):
    items = []
    lengths = []
    with open(pool) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            item = encode_pair_item(tok, row.get("record", row), max_len=max_len)
            length = len(item["input_ids"])
            if length < min_len or length > max_len:
                continue
            items.append(item)
            lengths.append(length)
            if len(items) >= n:
                break
    if len(items) < n:
        raise RuntimeError(f"pool produced only {len(items)} usable pairs")
    return items, lengths


def legacy_sdpa_attention_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                                  output_attentions=False, use_cache=False, is_padded_inputs=True,
                                  cu_seqlens=None, max_seq_len=None):
    past_len = past_key_value[1] if past_key_value is not None else 0
    qkv = self.Wqkv(hidden_states)
    qkv = qkv.reshape(hidden_states.shape[0], hidden_states.shape[1], 3, self.num_heads, self.head_dim)
    if self.rotary_emb_dim > 0:
        if self.rotary_head_dim:
            qkv = qkv.permute(0, 3, 2, 1, 4)
        qkv = self.rotary_emb(qkv, seqlen_offset=past_len)
        if self.rotary_head_dim:
            qkv = qkv.permute(0, 3, 2, 1, 4)
    query, key, value = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    query, key, value = query.permute(0, 2, 1, 3), key.permute(0, 2, 1, 3), value.permute(0, 2, 1, 3)
    mask = attention_mask
    if mask is not None and mask.dtype != query.dtype:
        mask = mask.to(dtype=query.dtype)
    attn = F.scaled_dot_product_attention(query, key, value, attn_mask=mask,
                                          dropout_p=self.drop.p if self.training else 0.0,
                                          is_causal=self.causal)
    attn = attn.permute(0, 2, 1, 3).reshape(hidden_states.shape[0], hidden_states.shape[1], self.embed_dim)
    return self.out_proj(attn)


def clear_rotary_cache(model):
    for sub in model.modules():
        if hasattr(sub, "_seq_len_cached"):
            sub._seq_len_cached = 0
            sub._cos_cached = None
            sub._sin_cached = None
            sub._cos_k_cached = None
            sub._sin_k_cached = None


def load_reference(snap, dtype, device):
    from transformers import AutoModel
    ref = AutoModel.from_pretrained(snap, trust_remote_code=True)

    def geam(self, attention_mask, input_shape, dtype_=None):
        if attention_mask is None:
            return None
        if attention_mask.dim() == 3:
            ext = attention_mask[:, None, :, :]
        elif attention_mask.dim() == 2:
            ext = attention_mask[:, None, None, :]
        else:
            ext = attention_mask
        dt = dtype_ or self.dtype
        return (1.0 - ext.to(dt)) * torch.finfo(dt).min

    ref.get_extended_attention_mask = types.MethodType(geam, ref)
    ref.get_head_mask = types.MethodType(lambda self, head_mask, n, is_attention_chunked=False: [None] * n, ref)
    for sub in ref.modules():
        if hasattr(sub, "Wqkv") and hasattr(sub, "rotary_emb_dim"):
            sub.forward = types.MethodType(legacy_sdpa_attention_forward, sub)
    return ref.to(device=device, dtype=dtype).eval()


def load_backbone_state(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu")
    prefix = "backbone."
    backbone = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not backbone:
        backbone = {k: v for k, v in state.items() if not k.startswith("head.")}
    model.load_state_dict(backbone, strict=True)
    head = None
    if "head.weight" in state and "head.bias" in state:
        head = (state["head.weight"].float(), state["head.bias"].float())
    return head


def make_head():
    torch.manual_seed(0)
    return nn.Linear(768, 1)


def apply_head(cls_ref, cls_fast, head):
    w, b = (head.weight.float(), head.bias.float()) if not isinstance(head, tuple) else head
    a = F.linear(cls_ref.float().cpu(), w, b).reshape(-1)
    c = F.linear(cls_fast.float().cpu(), w, b).reshape(-1)
    return a, c


def build_batches(items, pad_to_multiple):
    mixed = []
    for start in range(0, len(items), 4):
        chunk = items[start:start + 4]
        if len(chunk) < 2:
            continue
        mixed.append(collate_encoded_batch(chunk, pad_token_id=0, pad_to_multiple=pad_to_multiple, max_len=2048))
    eq_src = items[:8]
    width = min(512, min(len(it["input_ids"]) for it in eq_src))
    if pad_to_multiple and pad_to_multiple > 1:
        width = max(pad_to_multiple, (width // pad_to_multiple) * pad_to_multiple)
    eq_items = [{k: np.asarray(v[:width], dtype=np.int32) for k, v in it.items()} for it in eq_src]
    unpadded = collate_encoded_batch(eq_items, pad_token_id=0, pad_to_multiple=pad_to_multiple, max_len=2048)
    return mixed, unpadded


def parity_fp32(snap, pool, checkpoint=None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=False)
    items, lengths = load_real_items(tok, pool)
    ref = load_reference(snap, torch.float32, "cpu")
    fast = NomicBertModel.from_pretrained(snap, dtype=torch.float32, device="cpu", log_backend=False)
    head = make_head()
    if checkpoint:
        ckpt_head = load_backbone_state(fast, checkpoint)
        load_backbone_state(ref, checkpoint)
        if ckpt_head is not None:
            head = ckpt_head
    mixed, unpadded = build_batches(items, pad_to_multiple=1)
    assert any(b["attention_mask"] is not None for b in mixed)
    assert unpadded["attention_mask"] is None
    max_diff = 0.0
    max_cls = 0.0
    with torch.no_grad():
        for batch in mixed + [unpadded]:
            ref_feeds = {k: v for k, v in batch.items()}
            clear_rotary_cache(ref)
            a = ref(**ref_feeds).last_hidden_state
            b = fast(**batch).last_hidden_state
            if ref_feeds["attention_mask"] is None:
                valid = torch.ones_like(a, dtype=torch.bool)
            else:
                valid = ref_feeds["attention_mask"].bool().unsqueeze(-1).expand_as(a)
            max_diff = max(max_diff, float((a - b)[valid].abs().max().item()))
            max_cls = max(max_cls, float((a[:, 0] - b[:, 0]).abs().max().item()))
            la, lb = apply_head(a[:, 0], b[:, 0], head)
            logit_diff = float((la - lb).abs().max().item())
    if not (max_diff < 1e-5 and max_cls < 1e-5 and logit_diff < 2e-3):
        raise AssertionError(f"fp32 parity failed max_diff={max_diff} cls={max_cls} logit={logit_diff}")
    return {"max_abs_diff": max_diff, "cls_max_abs_diff": max_cls, "head_logit_max_abs_diff": logit_diff,
            "lengths": lengths[:8]}


def parity_bf16(snap, pool, checkpoint=None):
    if not torch.cuda.is_available():
        raise AssertionError("CUDA required for bf16 parity gate")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=False)
    items, lengths = load_real_items(tok, pool)
    ref = load_reference(snap, torch.bfloat16, "cuda")
    fast = NomicBertModel.from_pretrained(snap, dtype=torch.bfloat16, device="cuda", log_backend=False)
    head = make_head()
    if checkpoint:
        load_backbone_state(fast, checkpoint)
        head = load_backbone_state(ref, checkpoint) or head
    mixed, unpadded = build_batches(items, pad_to_multiple=64)
    assert any(b["attention_mask"] is not None for b in mixed)
    assert unpadded["attention_mask"] is None
    min_cos = 1.0
    max_logit = 0.0
    with torch.no_grad():
        for batch in mixed + [unpadded]:
            batch = {k: (v.cuda() if v is not None else None) for k, v in batch.items()}
            clear_rotary_cache(ref)
            a = ref(**batch).last_hidden_state
            b = fast(**batch).last_hidden_state
            cos = F.cosine_similarity(a[:, 0].float(), b[:, 0].float(), dim=-1)
            min_cos = min(min_cos, float(cos.min().item()))
            la, lb = apply_head(a[:, 0], b[:, 0], head)
            max_logit = max(max_logit, float((la - lb).abs().max().item()))
    if not (min_cos > 0.99999 and max_logit < 2e-3):
        raise AssertionError(f"bf16 parity failed min_cos={min_cos} head_logit_max_abs_diff={max_logit}")
    return {"min_cls_cosine": min_cos, "head_logit_max_abs_diff": max_logit, "lengths": lengths[:8]}


@unittest.skipUnless(
    Path(POOL_DEFAULT).exists(),
    f"optional pool fixture missing: {POOL_DEFAULT}",
)
class TestNomicFastParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.snap = snapshot()
        except Exception as exc:
            raise unittest.SkipTest(f"offline HF snapshot unavailable: {exc}") from exc
        cls.pool = POOL_DEFAULT
        if not Path(cls.pool).exists():
            raise unittest.SkipTest(f"optional pool fixture missing: {cls.pool}")

    def test_no_einops_and_no_remote_code(self):
        script = (
            "import builtins, sys\n"
            "real = builtins.__import__\n"
            "def blocked(name, *a, **k):\n"
            "    root = name.split('.')[0]\n"
            "    if root in ('einops', 'transformers_modules') or 'modeling_hf_nomic_bert' in name:\n"
            "        raise ImportError('blocked ' + name)\n"
            "    return real(name, *a, **k)\n"
            "builtins.__import__ = blocked\n"
            f"sys.path.insert(0, {str(V2_DIR)!r})\n"
            "import torch\n"
            "from backbones.nomic_bert_fast import NomicBertModel\n"
            f"m = NomicBertModel.from_pretrained({self.snap!r}, dtype=torch.float32, device='cpu', log_backend=False)\n"
            "assert 'einops' not in sys.modules\n"
            "assert not any(k.startswith('transformers_modules') for k in sys.modules)\n"
            "print('ok')\n"
        )
        out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
        self.assertIn("ok", out.stdout)

    def test_fp32_parity_variable_lengths(self):
        metrics = parity_fp32(self.snap, self.pool)
        self.assertLess(metrics["max_abs_diff"], 1e-5)
        self.assertLess(metrics["cls_max_abs_diff"], 1e-5)
        self.assertEqual(len(metrics["lengths"]), 8)

    def test_bf16_gpu_parity(self):
        metrics = parity_bf16(self.snap, self.pool)
        self.assertGreater(metrics["min_cls_cosine"], 0.99999)
        self.assertLess(metrics["head_logit_max_abs_diff"], 2e-3)


class TestSamplerAndCollate(unittest.TestCase):
    def test_sampler_deterministic_and_epochs(self):
        lengths = [50, 10, 80, 20, 60, 30, 70, 40] * 5
        s0 = LengthBucketBatchSampler(lengths, batch_size=4, seed=7)
        s0b = LengthBucketBatchSampler(lengths, batch_size=4, seed=7)
        b0 = [list(b) for b in s0]
        b0b = [list(b) for b in s0b]
        self.assertEqual(b0, b0b)
        s0.set_epoch(1)
        b1 = [list(b) for b in s0]
        self.assertNotEqual(b0, b1)
        for batches in (b0, b1):
            flat = [i for b in batches for i in b]
            self.assertEqual(sorted(flat), list(range(len(lengths))))
            self.assertEqual(len(flat), len(set(flat)))

    def test_sampler_eval_sorted_and_bucketed(self):
        lengths = [50, 10, 80, 20, 60, 30, 70, 40]
        s = LengthBucketBatchSampler(lengths, batch_size=2, shuffle=False)
        batches = [list(b) for b in s]
        self.assertEqual(len(batches), 4)
        flat = [i for b in batches for i in b]
        self.assertEqual(sorted(flat), list(range(len(lengths))))
        maxima = [max(lengths[i] for i in b) for b in batches]
        self.assertEqual(maxima, sorted(maxima))

    def test_collate_padding_and_unpadded_fast_path(self):
        items = [
            {"input_ids": np.arange(10, dtype=np.int32) + 1, "token_type_ids": np.zeros(10, dtype=np.int32)},
            {"input_ids": np.arange(70, dtype=np.int32) + 1, "token_type_ids": np.zeros(70, dtype=np.int32)},
            {"input_ids": np.arange(130, dtype=np.int32) + 1, "token_type_ids": np.zeros(130, dtype=np.int32)},
        ]
        batch = collate_encoded_batch(items, pad_token_id=0, pad_to_multiple=64, max_len=2048)
        self.assertEqual(batch["input_ids"].shape, (3, 192))
        self.assertEqual(batch["input_ids"].shape[1] % 64, 0)
        self.assertIsNotNone(batch["attention_mask"])
        self.assertEqual(int(batch["attention_mask"].sum().item()), 10 + 70 + 130)
        self.assertEqual(int(batch["input_ids"][0, 10:].abs().sum().item()), 0)
        equal_items = [
            {"input_ids": np.arange(128, dtype=np.int32) + 1, "token_type_ids": np.zeros(128, dtype=np.int32)},
            {"input_ids": np.arange(128, dtype=np.int32) + 1, "token_type_ids": np.zeros(128, dtype=np.int32)},
        ]
        equal_batch = collate_encoded_batch(equal_items, pad_token_id=0, pad_to_multiple=64, max_len=2048)
        self.assertEqual(equal_batch["input_ids"].shape, (2, 128))
        self.assertIsNone(equal_batch["attention_mask"])
        capped = collate_encoded_batch([{"input_ids": np.arange(300, dtype=np.int32)}], pad_to_multiple=64, max_len=256)
        self.assertEqual(capped["input_ids"].shape, (1, 256))
        self.assertIsNone(capped["attention_mask"])


class TestStaticGraph(unittest.TestCase):
    def test_jit_trace_masked_and_unmasked(self):
        cfg = NomicBertConfig(vocab_size=128, n_embd=64, n_head=4, n_layer=2, n_inner=256, type_vocab_size=2)
        model = NomicBertModel(cfg).eval()
        ids = torch.randint(1, 127, (2, 16))
        ids[1, 12:] = 0
        mask = (ids != 0).long()
        class MaskedWrap(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, input_ids, attention_mask):
                return self.inner(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        class UnmaskedWrap(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, input_ids):
                return self.inner(input_ids=input_ids, attention_mask=None).last_hidden_state

        with torch.no_grad():
            expected = model(input_ids=ids, attention_mask=mask).last_hidden_state
            traced = torch.jit._trace.trace(MaskedWrap(model), (ids, mask))
            got = traced(ids, mask)
            self.assertTrue(torch.allclose(expected, got, atol=1e-5, rtol=1e-5))
            expected_u = model(input_ids=ids, attention_mask=None).last_hidden_state
            traced_u = torch.jit._trace.trace(UnmaskedWrap(model), (ids,))
            got_u = traced_u(ids)
            self.assertTrue(torch.allclose(expected_u, got_u, atol=1e-5, rtol=1e-5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pool", default=POOL_DEFAULT)
    ap.add_argument("--skip-bf16", action="store_true")
    args = ap.parse_args()
    snap = snapshot()
    out = {"checkpoint": args.checkpoint}
    out["fp32"] = parity_fp32(snap, args.pool, checkpoint=args.checkpoint)
    if not args.skip_bf16 and torch.cuda.is_available():
        out["bf16"] = parity_bf16(snap, args.pool, checkpoint=args.checkpoint)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
