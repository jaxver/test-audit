#!/usr/bin/env python3
"""Stage 3b: fixed-anchor segment RoPE and span-level site-survival ranker.

Formats each SUT/test pair as [TEST] [SEP] [SUT], maps per-site mut_char_span into token
spans via fast-tokenizer offsets, and scores each candidate mutation site with a span-pooled
head trained on within-SUT pairwise ranking loss + language-balanced site BCE.

usage: site_head.py --mode train --site-pool SITES.jsonl --pool POOL.jsonl --out DIR
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import sys
from collections import Counter
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent / "v2"
for _p in (str(HERE), str(V2_DIR), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hillclimb  # noqa: E402
import v2_features  # noqa: E402
from backbones.nomic_bert_fast import (  # noqa: E402
    LengthBucketBatchSampler,
    NomicBertConfig,
    NomicBertModel,
    collate_encoded_batch,
)

TEST_CAP = 768
MAX_LEN = 2048
SUT_ANCHOR = 768
CODERANK_REPO = "nomic-ai/CodeRankEmbed"

OP_VOCAB = ["<unk>", "return", "fnvalue", "branch", "flip", "negate", "other", "delete"]

_OP_ALIASES = {
    "return_replace": "return",
    "return_constant": "return",
    "return_default": "return",
    "return_bool_flip": "return",
    "fnvalue": "fnvalue",
    "conditionalexpression": "branch",
    "conditional_expression": "branch",
    "branch": "branch",
    "operator_flip": "flip",
    "relational_flip": "flip",
    "literal_flip": "flip",
    "boolean_flip": "flip",
    "relational_logical_flip": "flip",
    "equalityoperator": "flip",
    "logicaloperator": "flip",
    "binaryoperator": "flip",
    "unaryoperator": "flip",
    "updateoperator": "flip",
    "assignmentoperator": "flip",
    "bitwiseoperator": "flip",
    "negate_condition": "negate",
    "remove_not": "negate",
    "delete": "delete",
    "remove_statement": "delete",
    "literal_inc": "other",
    "string_empty": "other",
    "objectliteral": "other",
    "methodexpression": "other",
    "optionalchaining": "other",
    "arraydeclaration": "other",
    "callexpression": "other",
    "arrowfunction": "other",
    "regex": "other",
    "matcharm": "other",
    "matcharmguard": "other",
    "structfield": "other",
}


def canonical_op(op: Any) -> str:
    """Map a mutation op string to the canonical op vocabulary (<unk> fallback)."""
    key = str(op or "").strip().lower().replace("-", "_").replace(" ", "_")
    return _OP_ALIASES.get(key, "<unk>")


def xmt_priority(op: Any) -> int:
    """Deterministic XMT heuristic ordering: return*/fnvalue -> branch/flip/negate -> other -> delete."""
    norm = str(op or "").strip().lower().replace("-", "_").replace(" ", "_")
    if norm.startswith("return") or norm.startswith("fnvalue"):
        return 0
    canon = canonical_op(op)
    if canon in ("branch", "flip", "negate"):
        return 1
    if "delete" in norm or canon == "delete":
        return 3
    return 2


def pairwise_ranking_loss(pos_logits, neg_logits):
    """Mean softplus(-(z_pos - z_neg)) across all within-SUT (y=1, y=0) pairs."""
    if pos_logits.numel() == 0 or neg_logits.numel() == 0:
        return pos_logits.sum() * 0.0 + neg_logits.sum() * 0.0
    return F.softplus(-(pos_logits[:, None] - neg_logits[None, :])).mean()


def within_sut_pair_loss(logits, labels, row_sizes):
    """Global mean pairwise ranking loss over per-SUT row slices."""
    total = logits.sum() * 0.0
    n_pairs = 0
    offset = 0
    for size in row_sizes:
        seg = logits[offset:offset + size]
        lab = labels[offset:offset + size]
        offset += size
        pos = seg[lab == 1]
        neg = seg[lab == 0]
        if pos.numel() and neg.numel():
            pairs = int(pos.numel() * neg.numel())
            total = total + pairwise_ranking_loss(pos, neg) * pairs
            n_pairs += pairs
    if n_pairs == 0:
        return total
    return total / n_pairs


def ranking_metrics(labels, scores) -> dict[str, float]:
    """Within-SUT ranking metrics; higher score means higher survival rank."""
    labels = [int(y) for y in labels]
    scores = [float(s) for s in scores]
    assert len(labels) == len(scores), "labels/scores length mismatch"
    n = len(labels)
    if n == 0:
        return {"hit@1": 0.0, "hit@3": 0.0, "mrr": 0.0, "probes_to_first_survivor": float("inf")}
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    ranked = [labels[i] for i in order]
    first = None
    for rank, lab in enumerate(ranked, start=1):
        if lab == 1:
            first = rank
            break
    hit1 = 1.0 if ranked[0] == 1 else 0.0
    hit3 = 1.0 if any(lab == 1 for lab in ranked[:3]) else 0.0
    if first is None:
        return {"hit@1": hit1, "hit@3": hit3, "mrr": 0.0, "probes_to_first_survivor": float(n + 1)}
    return {"hit@1": hit1, "hit@3": hit3, "mrr": 1.0 / first, "probes_to_first_survivor": float(first)}


def aggregate_metrics(per_row: list[dict[str, float]]) -> dict[str, float]:
    keys = ("hit@1", "hit@3", "mrr", "probes_to_first_survivor")
    if not per_row:
        return {k: 0.0 for k in keys}
    return {k: float(np.mean([row[k] for row in per_row])) for k in keys}


_REAL_OUTCOME_PROVENANCES = frozenset({"real_survivor", "real_assert_kill"})


def _is_real_e1_pool(site_rows: list[dict]) -> bool:
    provs = {str(s.get("provenance") or "").strip() for s in site_rows if isinstance(s, dict)}
    return bool(provs) and provs <= _REAL_OUTCOME_PROVENANCES


def compute_regime_metrics(oof_rows: list[dict]) -> dict[str, dict]:
    """raw_e1 (exclude nothing) vs equiv_scrubbed (exclude only EQUIVALENT_OR_BENIGN)."""

    def _agg(exclude_tags: set[str]) -> dict:
        rows = [
            r
            for r in oof_rows
            if str(r.get("scrub_tag") or "").strip().upper() not in exclude_tags
        ]
        grouped: dict[str, list[dict]] = {}
        for r in rows:
            grouped.setdefault(str(r.get("row_id") or ""), []).append(r)
        model_rows: list[dict[str, float]] = []
        xmt_rows: list[dict[str, float]] = []
        for items in grouped.values():
            labels = [int(r["y"]) for r in items]
            if 0 in labels and 1 in labels:
                model_rows.append(
                    ranking_metrics(labels, [float(r.get("logit", 0.0)) for r in items])
                )
                xmt_rows.append(
                    ranking_metrics(
                        labels, [-float(xmt_priority(r.get("op") or "")) for r in items]
                    )
                )
        return {
            "n_sites": len(rows),
            "n_rows": len(grouped),
            "n_mixed_suts": len(model_rows),
            "model": aggregate_metrics(model_rows),
            "xmt": aggregate_metrics(xmt_rows),
        }

    return {
        "raw_e1": _agg(set()),
        "equiv_scrubbed": _agg({"EQUIVALENT_OR_BENIGN"}),
    }


def _by_language_metrics(model_rows: list[dict], xmt_rows: list[dict]) -> dict[str, dict]:
    model_by_lang: dict[str, list[dict[str, float]]] = {}
    xmt_by_lang: dict[str, list[dict[str, float]]] = {}
    for m, x in zip(model_rows, xmt_rows):
        lang = str(m.get("language") or "unknown")
        model_by_lang.setdefault(lang, []).append(m)
        xmt_by_lang.setdefault(lang, []).append(x)
    return {
        lang: {
            "n_mixed_suts": len(model_by_lang[lang]),
            "model": aggregate_metrics(model_by_lang[lang]),
            "xmt": aggregate_metrics(xmt_by_lang[lang]),
        }
        for lang in sorted(model_by_lang)
    }


def _snapshot(repo_id: str = CODERANK_REPO) -> str:
    hub = os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
    found = glob.glob(f"{hub}/models--{repo_id.replace('/', '--')}/snapshots/*")
    if not found:
        raise FileNotFoundError(f"missing local snapshot for {repo_id} under {hub}")
    return found[0]


def load_tokenizer(path: str | None = None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path or _snapshot(), trust_remote_code=False)


def load_backbone(init_student: str | None = None, device: str | torch.device = "cpu") -> NomicBertModel:
    """Load backbone from CrossStudent checkpoint ('backbone.' prefix stripped, strict keys) or pretrained."""
    if init_student:
        model = NomicBertModel(NomicBertConfig())
        state = torch.load(init_student, map_location="cpu")
        prefix = "backbone."
        backbone = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if not backbone:
            raise KeyError(f"no '{prefix}*' tensors in {init_student}")
        expected = set(model.state_dict().keys())
        got = set(backbone.keys())
        if got != expected:
            raise KeyError(f"backbone key mismatch missing={sorted(expected - got)[:5]} unexpected={sorted(got - expected)[:5]}")
        model.load_state_dict(backbone, strict=True)
        return model.to(device=device)
    snap = _snapshot()
    return NomicBertModel.from_pretrained(snap, dtype=None, device=device, log_backend=False)


def _autocast(device):
    dev = torch.device(device)
    if dev.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _first_sut_code(rec: dict) -> str:
    entries = rec.get("resolved_sut") or []
    if entries and isinstance(entries[0], dict):
        return str(entries[0].get("code") or "")
    return ""


def format_segments(rec: dict) -> tuple[str, str, int]:
    """Return (test_text, sut_text, char offset of resolved_sut[0].code inside sut_text)."""
    first, second = v2_features.pair_texts_assertion_first(rec)
    sut_code = _first_sut_code(rec)
    sut_base = second.find(sut_code) if sut_code else -1
    return str(first or ""), str(second or ""), sut_base


def _cap_head_tail(tok, text: str, cap: int) -> str:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= cap:
        return text
    half = max(1, cap // 2)
    return tok.decode(ids[:half], skip_special_tokens=False) + "\n...\n" + tok.decode(ids[-half:], skip_special_tokens=False)


def _find_sep_idx(ids: list[int], tok) -> int:
    sep_id = getattr(tok, "sep_token_id", None)
    if sep_id is not None and sep_id in ids[1:]:
        return ids.index(sep_id, 1)
    raise ValueError("tokenizer output has no separator token")


def map_char_span(offsets, sep_idx: int, char_span, sut_base: int, seq_len: int):
    """Map a [start, end] char span inside sut_code to [tok_start, tok_end) in the encoded pair."""
    if char_span is None or sut_base is None or sut_base < 0:
        return None
    try:
        s, e = int(char_span[0]), int(char_span[1])
    except (TypeError, ValueError, IndexError):
        return None
    if s < 0 or e <= s:
        return None
    target_s = sut_base + s
    target_e = sut_base + e
    second = []
    covered_end = 0
    for idx in range(sep_idx, min(seq_len, len(offsets))):
        off = offsets[idx]
        if not off or len(off) < 2:
            continue
        a, b = int(off[0]), int(off[1])
        if b <= a:
            continue
        second.append((idx, a, b))
        if b > covered_end:
            covered_end = b
    if not second or target_s >= covered_end or target_e > covered_end:
        return None
    overlap = [idx for idx, a, b in second if b > target_s and a < target_e]
    if not overlap:
        return None
    tok_start, tok_end = min(overlap), max(overlap) + 1
    if tok_end > seq_len:
        return None
    return tok_start, tok_end


def encode_row_with_sites(tok, rec: dict, sites: list[dict], rope_mode: str = "anchored_768",
                          max_len: int = MAX_LEN, test_cap: int = TEST_CAP):
    """Encode one record as [CLS] TEST [SEP] SUT [SEP] and map sites to token spans.

    Returns (encoded, mapped) where mapped entries carry the original site dict and tok_start/tok_end.
    """
    test_raw, sut_text, sut_base = format_segments(rec)
    if not sut_text.strip():
        sut_text = " "
    empty_ids = tok("", add_special_tokens=True)["input_ids"]
    first_prefix = max(0, len(empty_ids) - 1)
    cap_content = max(1, test_cap - first_prefix)

    enc = None
    ids = None
    sep_idx = None
    max_length = max_len
    for _ in range(4):
        test_text = _cap_head_tail(tok, test_raw if test_raw.strip() else " ", cap_content)
        n_test = len(tok(test_text, add_special_tokens=False)["input_ids"])
        sep_est = first_prefix + n_test
        if rope_mode == "anchored_768":
            max_length = min(max_len, sep_est + (MAX_LEN - SUT_ANCHOR))
        else:
            max_length = max_len
        enc = tok(
            test_text,
            sut_text,
            add_special_tokens=True,
            truncation="only_second",
            max_length=max_length,
            return_offsets_mapping=True,
        )
        ids = enc["input_ids"]
        sep_idx = _find_sep_idx(ids, tok)
        if rope_mode != "anchored_768" or sep_idx <= SUT_ANCHOR or cap_content <= 1:
            break
        cap_content = max(1, cap_content - (sep_idx - SUT_ANCHOR) - 1)

    offsets = enc["offset_mapping"]
    tt = enc.get("token_type_ids")
    if tt is None:
        tt = [0] * len(ids)
    seq_len = len(ids)
    mapped = []
    for pos, site in enumerate(sites):
        span = site.get("mut_char_span")
        tok_span = map_char_span(offsets, sep_idx, span, sut_base, seq_len)
        if tok_span is None:
            continue
        mapped.append({"site": site, "orig_index": pos, "tok_start": tok_span[0], "tok_end": tok_span[1]})

    encoded = {
        "input_ids": np.asarray(ids, dtype=np.int32),
        "token_type_ids": np.asarray(tt, dtype=np.int32),
        "sep_idx": int(sep_idx),
        "length": int(seq_len),
    }
    return encoded, mapped


def build_position_ids(sep_idx, seq_len: int, rope_mode: str = "anchored_768") -> torch.Tensor:
    """Segment-anchored position ids: [TEST] -> 0..sep-1, [SUT] -> 768 + local index."""
    sep = torch.as_tensor(sep_idx, dtype=torch.long)
    idx = torch.arange(seq_len, dtype=torch.long, device=sep.device)
    if rope_mode == "continuous":
        return idx
    if sep.dim() == 0:
        return torch.where(idx < sep, idx, SUT_ANCHOR + (idx - sep))
    idx2 = idx.unsqueeze(0)
    sep2 = sep.view(-1, 1)
    return torch.where(idx2 < sep2, idx2, SUT_ANCHOR + (idx2 - sep2))


class SiteSurvivalModel(nn.Module):
    """Span-pooled site survival head over a NomicBert backbone with segment-anchored RoPE."""

    def __init__(self, backbone, op_vocab=None, rope_mode: str = "anchored_768",
                 op_dim: int = 64, head_hidden: int = 256, test_cap: int = TEST_CAP, max_len: int = MAX_LEN):
        super().__init__()
        self.backbone = backbone
        self.rope_mode = rope_mode
        vocab = list(op_vocab or OP_VOCAB)
        if "<unk>" not in vocab:
            vocab = ["<unk>"] + vocab
        self.op_vocab = vocab
        self.op_to_idx = {op: i for i, op in enumerate(vocab)}
        self.op_dim = int(op_dim)
        self.head_hidden = int(head_hidden)
        self.test_cap = int(test_cap)
        self.max_len = int(max_len)
        hidden = int(backbone.config.n_embd)
        self.E_sut = nn.Parameter(torch.zeros(hidden))
        self.op_embedding = nn.Embedding(len(vocab), self.op_dim)
        self.head_ln = nn.LayerNorm(2 * hidden + self.op_dim, eps=backbone.config.layer_norm_epsilon)
        self.w1 = nn.Linear(2 * hidden + self.op_dim, self.head_hidden)
        self.w2 = nn.Linear(self.head_hidden, 1)

    def op_index(self, op: Any) -> int:
        return self.op_to_idx.get(canonical_op(op), self.op_to_idx.get("<unk>", 0))

    def encode_sequences(self, input_ids, attention_mask=None, sep_idx=None, token_type_ids=None):
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        idx = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
        if sep_idx is None:
            sep = torch.zeros(bsz, dtype=torch.long, device=device)
        else:
            sep = torch.as_tensor(sep_idx, dtype=torch.long, device=device).view(bsz)
        position_ids = build_position_ids(sep, seq_len, self.rope_mode).to(device=device)
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0).expand(bsz, seq_len)
        position_ids = position_ids.clamp(min=0, max=self.backbone.config.n_positions - 1)
        extra_emb = None
        if self.rope_mode == "anchored_768":
            if attention_mask is not None:
                lengths = attention_mask.long().sum(dim=1).view(bsz, 1)
            else:
                lengths = torch.full((bsz, 1), seq_len, dtype=torch.long, device=device)
            sut_mask = (idx >= sep.view(bsz, 1)) & (idx < lengths)
            extra_emb = sut_mask.to(self.E_sut.dtype).unsqueeze(-1) * self.E_sut
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            extra_emb=extra_emb,
        )
        return out.last_hidden_state

    def score_spans(self, hidden_states, spans):
        """Score (batch_idx, tok_start, tok_end, op) spans with pooled span + CLS + op embedding."""
        if not spans:
            return hidden_states.new_zeros((0,))
        pooled = []
        cls_vecs = []
        op_ids = []
        for b, s, e, op in spans:
            h = hidden_states[int(b)]
            pooled.append(h[int(s):int(e)].mean(dim=0))
            cls_vecs.append(h[0])
            op_ids.append(self.op_index(op))
        pool = torch.stack(pooled)
        cls_stack = torch.stack(cls_vecs)
        op_tensor = torch.tensor(op_ids, dtype=torch.long, device=hidden_states.device)
        e_op = self.op_embedding(op_tensor)
        h = self.head_ln(torch.cat([pool, cls_stack, e_op], dim=-1))
        return self.w2(F.silu(self.w1(h))).squeeze(-1)


def _candidate_char_span(rec: dict, cand: dict):
    span = cand.get("mut_char_span")
    if span is not None:
        try:
            if len(span) == 2:
                return [int(span[0]), int(span[1])]
        except (TypeError, ValueError):
            return None
        return None
    if cand.get("line") is None:
        return None
    sut_code = _first_sut_code(rec)
    if not sut_code:
        return None
    lines = sut_code.splitlines(keepends=True)
    if not lines:
        return None
    offsets = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)
    try:
        line_no = int(cand["line"])
    except (TypeError, ValueError):
        return None
    entries = rec.get("resolved_sut") or []
    span_entry = entries[0].get("line_span") if entries and isinstance(entries[0], dict) else None
    rel = None
    if span_entry and len(span_entry) == 2 and span_entry[0] is not None:
        r = line_no - int(span_entry[0])
        if 0 <= r < len(lines):
            rel = r
    if rel is None and 0 <= line_no < len(lines):
        rel = line_no
    if rel is None:
        return None
    body = lines[rel].rstrip("\r\n")
    if not body:
        return None
    start = offsets[rel]
    end = start + len(body)
    return [start, end]


def rank_candidate_sites(model, tok, rec: dict, candidates: list[dict], device: str = "cpu") -> list[float]:
    """Return survival probabilities (0..1) aligned with candidates ([mut_char_span] or [line])."""
    if not candidates:
        return []
    neutral = 0.5
    probs = [neutral] * len(candidates)
    spans = []
    sites = []
    for i, cand in enumerate(candidates):
        span = _candidate_char_span(rec, cand)
        if span is None:
            continue
        spans.append(span)
        sites.append({"mut_char_span": span, "op": cand.get("op", ""), "_candidate_index": i})
    if not sites:
        return probs
    was_training = model.training
    model.eval()
    try:
        encoded, mapped = encode_row_with_sites(
            tok, rec, sites, rope_mode=model.rope_mode,
            max_len=model.max_len, test_cap=model.test_cap,
        )
        if not mapped:
            return probs
        dev = torch.device(device)
        input_ids = torch.from_numpy(encoded["input_ids"]).unsqueeze(0).to(dev)
        tt = torch.from_numpy(encoded["token_type_ids"]).unsqueeze(0).to(dev)
        sep = torch.tensor([encoded["sep_idx"]], dtype=torch.long, device=dev)
        with torch.no_grad(), _autocast(dev):
            hidden = model.encode_sequences(input_ids, None, sep, tt)
            batched_spans = [(0, m["tok_start"], m["tok_end"], m["site"]["op"]) for m in mapped]
            logits = model.score_spans(hidden, batched_spans).float()
        for m, logit in zip(mapped, logits.cpu().tolist()):
            idx = int(m["site"]["_candidate_index"])
            probs[idx] = float(1.0 / (1.0 + math.exp(-max(min(float(logit), 50.0), -50.0))))
        return probs
    finally:
        model.train(was_training)


def _site_excluded(site: dict, exclude_oos: bool = True, keep_real_e1: bool = False) -> bool:
    if keep_real_e1:
        return False
    tag = str(site.get("scrub_tag") or "").strip().upper()
    if tag == "EQUIVALENT_OR_BENIGN":
        return True
    return bool(exclude_oos) and tag == "OUT_OF_SCOPE_FOCUSED_TEST"


def _load_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assign_repo_folds(repo_languages: dict[str, str], n_folds: int = 5, seed: int = 0) -> dict[str, int]:
    """Deterministic repo-disjoint folds stratified by language."""
    from sklearn.model_selection import StratifiedGroupKFold
    repos = sorted(repo_languages)
    if len(repos) < n_folds:
        raise ValueError(f"need at least {n_folds} repos for {n_folds}-fold CV, got {len(repos)}")
    y = [repo_languages[r] for r in repos]
    fold_of: dict[str, int] = {}
    try:
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for k, (_, te) in enumerate(splitter.split(np.zeros(len(repos)), y, repos)):
            for i in te:
                fold_of[repos[i]] = int(k)
        if len(fold_of) != len(repos):
            fold_of = {}
    except ValueError:
        fold_of = {}
    if not fold_of:
        # fallback: round-robin over language-sorted repos so each fold sees all languages
        order = sorted(repos, key=lambda r: (str(repo_languages[r]), r))
        for i, repo in enumerate(order):
            fold_of[repo] = i % n_folds
    return fold_of


def build_dataset(tok, site_rows: list[dict], pool_rows_by_id: dict[str, dict], rope_mode: str,
                  test_cap: int = TEST_CAP, max_len: int = MAX_LEN, exclude_oos: bool = True,
                  keep_real_e1: bool = False):
    grouped: dict[str, list[dict]] = {}
    for site in site_rows:
        if _site_excluded(site, exclude_oos, keep_real_e1):
            continue
        verdict = str(site.get("verdict") or "").strip().upper()
        if verdict not in ("SURVIVED", "KILLED"):
            continue
        grouped.setdefault(str(site.get("row_id")), []).append(site)

    dataset = []
    for row_id, sites in grouped.items():
        if row_id not in pool_rows_by_id:
            raise KeyError(f"site row_id {row_id} missing from pool")
        pool_row = pool_rows_by_id[row_id]
        rec = pool_row.get("record") if isinstance(pool_row.get("record"), dict) else pool_row
        encoded, mapped = encode_row_with_sites(
            tok, rec, sites, rope_mode=rope_mode, max_len=max_len, test_cap=test_cap,
        )
        if not mapped:
            continue
        mapped_sites = []
        for m in mapped:
            site = m["site"]
            y = 1 if str(site.get("verdict") or "").strip().upper() == "SURVIVED" else 0
            mapped_sites.append({
                "tok_start": int(m["tok_start"]),
                "tok_end": int(m["tok_end"]),
                "op": str(site.get("op") or ""),
                "y": int(y),
                "scrub_tag": site.get("scrub_tag"),
                "mut_char_span": site.get("mut_char_span"),
                "before": str(site.get("before") or ""),
                "after": str(site.get("after") or ""),
            })
        dataset.append({
            "row_id": row_id,
            "repo_id": str(pool_row.get("repo_id") or rec.get("repo_id") or ""),
            "language": str(pool_row.get("language") or rec.get("language") or "unknown").lower(),
            "input_ids": encoded["input_ids"],
            "token_type_ids": encoded["token_type_ids"],
            "sep_idx": encoded["sep_idx"],
            "length": encoded["length"],
            "sites": mapped_sites,
        })
    return dataset


def _pad_multiple(device) -> int:
    return 64 if torch.device(device).type == "cuda" else 1


def _encode_batch(model, batch: list[dict], device, max_len: int, pad_multiple: int):
    items = [{"input_ids": r["input_ids"], "token_type_ids": r["token_type_ids"]} for r in batch]
    enc = collate_encoded_batch(items, pad_token_id=0, pad_to_multiple=pad_multiple, max_len=max_len)
    input_ids = enc["input_ids"].to(device)
    tt = enc["token_type_ids"].to(device)
    attn = enc.get("attention_mask")
    attn = attn.to(device) if attn is not None else None
    sep = torch.tensor([r["sep_idx"] for r in batch], dtype=torch.long, device=device)
    return input_ids, attn, sep, tt


def compute_batch_loss(model, batch: list[dict], lang_weights: dict[str, float], args, device,
                       keep_real_e1: bool = False):
    input_ids, attn, sep, tt = _encode_batch(model, batch, device, args.max_len, _pad_multiple(device))
    with _autocast(device):
        hidden = model.encode_sequences(input_ids, attn, sep, tt)
    spans = []
    labels = []
    weights = []
    row_sizes = []
    for bi, row in enumerate(batch):
        for site in row["sites"]:
            spans.append((bi, site["tok_start"], site["tok_end"], site["op"]))
            labels.append(int(site["y"]))
            w = float(lang_weights.get(row["language"], 1.0))
            bypass_oos_weight = bool(keep_real_e1) or bool(getattr(args, "keep_real_e1", False))
            if (
                not bypass_oos_weight
                and str(site.get("scrub_tag") or "").strip().upper() == "OUT_OF_SCOPE_FOCUSED_TEST"
            ):
                w *= float(args.oos_weight)
            weights.append(w)
        row_sizes.append(len(row["sites"]))
    logits = model.score_spans(hidden, spans).float()
    labels_t = torch.tensor(labels, dtype=torch.float32, device=device)
    weights_t = torch.tensor(weights, dtype=torch.float32, device=device)
    bce_per = F.binary_cross_entropy_with_logits(logits, labels_t, reduction="none")
    bce = (bce_per * weights_t).sum() / weights_t.sum().clamp_min(1e-6)
    pair = within_sut_pair_loss(logits, labels_t, row_sizes)
    return float(args.pair_loss_weight) * pair + float(args.bce_weight) * bce, float(pair.detach()), float(bce.detach())


def score_rows(model, rows: list[dict], device, max_len: int, batch_rows: int = 8, pad_token_id: int = 0):
    if not rows:
        return []
    model.eval()
    out = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: rows[i]["length"])
    pad_multiple = _pad_multiple(device)
    for start in range(0, len(order), batch_rows):
        idxs = order[start:start + batch_rows]
        batch = [rows[i] for i in idxs]
        input_ids, attn, sep, tt = _encode_batch(model, batch, device, max_len, pad_multiple)
        with torch.no_grad(), _autocast(device):
            hidden = model.encode_sequences(input_ids, attn, sep, tt)
            spans = []
            for bi, row in enumerate(batch):
                for site in row["sites"]:
                    spans.append((bi, site["tok_start"], site["tok_end"], site["op"]))
            logits = model.score_spans(hidden, spans).float().cpu().tolist()
        offset = 0
        for i, row in zip(idxs, batch):
            n = len(row["sites"])
            out[i] = logits[offset:offset + n]
            offset += n
    return out


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(min(float(z), 50.0), -50.0))))


def evaluate_rows(model, rows: list[dict], device, max_len: int, fold: int, exclude_oos: bool = True,
                  keep_real_e1: bool = False):
    kept = []
    for row in rows:
        sites = [s for s in row["sites"] if not _site_excluded(s, exclude_oos, keep_real_e1)]
        if not sites:
            continue
        kept.append(row if len(sites) == len(row["sites"]) else {**row, "sites": sites})
    rows = kept
    logits_all = score_rows(model, rows, device, max_len=max_len)
    model_per_row = []
    xmt_per_row = []
    oof = []
    for row, logits in zip(rows, logits_all):
        labels = [int(s["y"]) for s in row["sites"]]
        has_pos = any(y == 1 for y in labels)
        has_neg = any(y == 0 for y in labels)
        mixed = bool(has_pos and has_neg)
        for site, z in zip(row["sites"], logits):
            oof.append({
                "row_id": row["row_id"],
                "repo_id": row["repo_id"],
                "language": row["language"],
                "fold": int(fold),
                "op": site["op"],
                "mut_char_span": site.get("mut_char_span"),
                "tok_start": site["tok_start"],
                "tok_end": site["tok_end"],
                "verdict": "SURVIVED" if site["y"] == 1 else "KILLED",
                "y": int(site["y"]),
                "logit": float(z),
                "prob": _sigmoid(z),
                "mixed_row": mixed,
                "scrub_tag": site.get("scrub_tag"),
            })
        if mixed:
            mm = ranking_metrics(labels, logits)
            mm["language"] = row["language"]
            model_per_row.append(mm)
            xmt_scores = [-float(xmt_priority(s["op"])) for s in row["sites"]]
            xm = ranking_metrics(labels, xmt_scores)
            xm["language"] = row["language"]
            xmt_per_row.append(xm)
    fold_metrics = {
        "n_val_rows": len(rows),
        "n_mixed_suts": len(model_per_row),
        "model": aggregate_metrics(model_per_row),
        "xmt": aggregate_metrics(xmt_per_row),
        "by_language": _by_language_metrics(model_per_row, xmt_per_row),
    }
    return fold_metrics, oof, model_per_row, xmt_per_row


def _make_optimizer(model: SiteSurvivalModel, lr: float, head_lr: float):
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    groups = [
        {"params": backbone_params, "lr": float(lr)},
        {"params": head_params, "lr": float(head_lr)},
    ]
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.01)


def save_site_model(model: SiteSurvivalModel, path: str | os.PathLike[str]) -> None:
    ckpt = {
        "model": model.state_dict(),
        "meta": {
            "rope_mode": model.rope_mode,
            "op_vocab": list(model.op_vocab),
            "op_dim": int(model.op_dim),
            "head_hidden": int(model.head_hidden),
            "test_cap": int(model.test_cap),
            "max_len": int(model.max_len),
            "config": {f.name: getattr(model.backbone.config, f.name) for f in dataclass_fields(NomicBertConfig)},
        },
    }
    torch.save(ckpt, path)


def load_site_model(path: str | os.PathLike[str], device: str | torch.device = "cpu") -> SiteSurvivalModel:
    ckpt = torch.load(path, map_location="cpu")
    meta = ckpt.get("meta") or {}
    state = ckpt.get("model", ckpt)
    cfg = NomicBertConfig(**meta["config"]) if meta.get("config") else NomicBertConfig()
    backbone = NomicBertModel(cfg)
    model = SiteSurvivalModel(
        backbone,
        op_vocab=meta.get("op_vocab"),
        rope_mode=meta.get("rope_mode", "anchored_768"),
        op_dim=int(meta.get("op_dim", 64)),
        head_hidden=int(meta.get("head_hidden", 256)),
        test_cap=int(meta.get("test_cap", TEST_CAP)),
        max_len=int(meta.get("max_len", MAX_LEN)),
    )
    model.load_state_dict(state, strict=True)
    return model.to(device=device).eval()


def train(args) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    hillclimb.block_holdout(args.site_pool)
    rows = hillclimb.load_pool(args.pool)
    by_id = {str(r["id"]): r for r in rows}
    climb_mask, canary_mask = hillclimb.partition(rows, canary_frac=args.canary_frac, seed=args.seed)
    climb_repos = {rows[i]["repo_id"] for i in range(len(rows)) if bool(climb_mask[i])}
    canary_repos = {rows[i]["repo_id"] for i in range(len(rows)) if bool(canary_mask[i])}
    assert not (climb_repos & canary_repos), "repo leak between climb_cv and canary_dev"

    site_rows = _load_jsonl(args.site_pool)
    site_repos = {str(s.get("repo_id") or "") for s in site_rows}
    assert not (site_repos & canary_repos), f"site pool leaks canary repos: {sorted(site_repos & canary_repos)[:5]}"
    assert site_repos <= climb_repos, f"site pool repos outside climb_cv: {sorted(site_repos - climb_repos)[:5]}"

    tok = load_tokenizer()
    exclude_oos = not bool(args.include_oos)
    keep_real_e1 = bool(getattr(args, "keep_real_e1", False)) or (
        (not bool(args.include_oos)) and _is_real_e1_pool(site_rows)
    )
    dataset = build_dataset(tok, site_rows, by_id, args.rope_mode, test_cap=args.test_cap,
                            max_len=args.max_len, exclude_oos=exclude_oos,
                            keep_real_e1=keep_real_e1)
    assert dataset, "no mapped site rows"
    for row in dataset:
        assert row["repo_id"] in climb_repos, f"leak repo {row['repo_id']}"

    repo_lang: dict[str, str] = {}
    for row in dataset:
        repo_lang.setdefault(row["repo_id"], row["language"])
    fold_of = assign_repo_folds(repo_lang, n_folds=5, seed=args.seed)
    for row in dataset:
        row["fold"] = int(fold_of[row["repo_id"]])

    fold_list = [int(args.fold_only)] if args.fold_only is not None else list(range(5))
    for k in fold_list:
        if k < 0 or k >= 5:
            raise ValueError(f"--fold-only must be in 0..4, got {k}")
        va_repos = {r["repo_id"] for r in dataset if r["fold"] == k}
        tr_repos = {r["repo_id"] for r in dataset if r["fold"] != k}
        assert not (va_repos & tr_repos), "repo leak across folds"
        assert not (va_repos & canary_repos) and not (tr_repos & canary_repos), "canary repo leak"

    metrics: dict[str, Any] = {
        "rope_mode": args.rope_mode,
        "folds": {},
    }
    all_oof: list[dict] = []
    all_model_rows: list[dict[str, float]] = []
    all_xmt_rows: list[dict[str, float]] = []

    for k in fold_list:
        train_rows = [r for r in dataset if r["fold"] != k]
        val_rows = [r for r in dataset if r["fold"] == k]
        lang_counts = Counter()
        for r in train_rows:
            lang_counts[r["language"]] += len(r["sites"])
        raw_lw = {lang: 1.0 / math.sqrt(max(1, c)) for lang, c in lang_counts.items()}
        all_raw = [raw_lw[r["language"]] for r in train_rows for _ in r["sites"]]
        mean_raw = float(np.mean(all_raw)) if all_raw else 1.0
        lang_weights = {lang: (v / mean_raw if mean_raw > 0 else v) for lang, v in raw_lw.items()}

        backbone = load_backbone(args.init_student, device="cpu")
        model = SiteSurvivalModel(
            backbone,
            op_vocab=OP_VOCAB,
            rope_mode=args.rope_mode,
            test_cap=args.test_cap,
            max_len=args.max_len,
        ).to(device)
        optimizer = _make_optimizer(model, args.lr, args.head_lr)
        lengths = [r["length"] for r in train_rows]

        for epoch in range(int(args.epochs)):
            model.train()
            sampler = LengthBucketBatchSampler(lengths, batch_size=args.batch_rows, seed=args.seed, shuffle=True)
            sampler.set_epoch(epoch)
            epoch_loss = 0.0
            n_batches = 0
            for batch_idx in sampler:
                batch = [train_rows[i] for i in batch_idx]
                loss, _, _ = compute_batch_loss(
                    model, batch, lang_weights, args, device, keep_real_e1=keep_real_e1
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += float(loss.detach()) if isinstance(loss, torch.Tensor) else float(loss)
                n_batches += 1
            print(
                f"fold={k} epoch={epoch} loss={epoch_loss / max(1, n_batches):.5f} batches={n_batches}",
                flush=True,
            )

        model.eval()
        fold_metrics, fold_oof, model_rows, xmt_rows = evaluate_rows(
            model, val_rows, device, max_len=args.max_len, fold=k, exclude_oos=exclude_oos,
            keep_real_e1=keep_real_e1,
        )
        save_site_model(model, out_dir / f"site_fold{k}.pt")
        metrics["folds"][str(k)] = fold_metrics
        all_oof.extend(fold_oof)
        all_model_rows.extend(model_rows)
        all_xmt_rows.extend(xmt_rows)
        print(
            f"fold={k} mixed={fold_metrics['n_mixed_suts']} "
            f"model={fold_metrics['model']} xmt={fold_metrics['xmt']}",
            flush=True,
        )
        del model, backbone, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics["overall"] = {
        "n_mixed_suts": len(all_model_rows),
        "model": aggregate_metrics(all_model_rows),
        "xmt": aggregate_metrics(all_xmt_rows),
        "by_language": _by_language_metrics(all_model_rows, all_xmt_rows),
    }
    metrics["keep_real_e1"] = bool(keep_real_e1)
    if keep_real_e1:
        metrics["regime_metrics"] = compute_regime_metrics(all_oof)
    (out_dir / "site_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out_dir / "oof_site_scores.json").write_text(
        json.dumps({"rope_mode": args.rope_mode, "sites": all_oof}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"saved out={out_dir} mixed_overall={metrics['overall']['n_mixed_suts']}", flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("train",), default="train")
    ap.add_argument("--site-pool", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--init-student", default=None)
    ap.add_argument("--rope-mode", choices=("anchored_768", "continuous"), default="anchored_768")
    ap.add_argument("--fold-only", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=2e-4)
    ap.add_argument("--batch-rows", type=int, default=4)
    ap.add_argument("--pair-loss-weight", type=float, default=1.0)
    ap.add_argument("--bce-weight", type=float, default=0.5)
    ap.add_argument("--oos-weight", type=float, default=0.5)
    ap.add_argument("--include-oos", action="store_true",
                    help="include OUT_OF_SCOPE_FOCUSED_TEST sites (downweighted by --oos-weight)")
    ap.add_argument("--keep-real-e1", action="store_true",
                    help="keep all E=1 sites incl. OUT_OF_SCOPE and report raw_e1/equiv_scrubbed")
    ap.add_argument("--test-cap", type=int, default=TEST_CAP)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--canary-frac", type=float, default=0.2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
