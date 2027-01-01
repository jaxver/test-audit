#!/usr/bin/env python3
"""Multi-task v3.2 cross-encoder student trainer and Safetensors exporter.

Trains a single NomicBert (CodeRankEmbed, 137M, MIT) backbone jointly with:
  - Head A (`head.{weight,bias}`): defect logit trained with inverse-language-sqrt *
    inverse-repo-sqrt weighted BCE (plus KD SmoothL1 in `--mode distill`) and isolated
    contrastive twin margin loss (synthetic twins never enter BCE).
  - Head B (`op_embedding`, `span_head`): span-pooled mutation-site survival ranker
    trained on within-SUT pairwise ranking loss over `E=1` Stage-3 site labels.

Inputs use boilerplate-pruned AST spans formatted as:
  first:  [LANG=<lang>] [TEST]\n<pruned_test>(\n[HELPERS]\n<pruned_helpers>)?
  second: [SUT]\n<sut + 1-hop callees>
with `anchored_768` position IDs (segment 0: 0..seg0-1, segment 1: sut_anchor..).

Exports a bundle with:
  - `student.safetensors`: exact 114 Head-A tensors (`backbone.*`, `head.{weight,bias}`)
  - `span_head.safetensors` + `span_head_meta.json`: Head-B weights and `(lang, op)` priors
  - `fusion_compact.json`: 52-feature (`z_student` + V32_CLEAN_FEATURE_NAMES) XGBoost + Platt + EB offsets
  - `config.json`, `tokenizer.json`, `manifest.json`, `student_v32_parity.json`
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
V2_DIR = HERE.parent / "v2"
V3_DIR = HERE.parent / "v3"
for _p in (str(HERE), str(V2_DIR), str(V3_DIR), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibrate  # noqa: E402
import contrastive_loss  # noqa: E402
import distill_cross_5to1 as dc  # noqa: E402
import export_student_safetensors as es  # noqa: E402
import hillclimb  # noqa: E402
import site_head as sh  # noqa: E402
import train_cross_student as tc  # noqa: E402
import v2_features  # noqa: E402
from backbones.nomic_bert_fast import (  # noqa: E402
    LengthBucketBatchSampler,
    NomicBertConfig,
    NomicBertModel,
    collate_encoded_batch,
)

VERSION = "v3.2"
PAIR_ORDER = "v32_pruned_anchored_768"
OP_VOCAB = list(sh.OP_VOCAB)
OP_EMB_DIM = 16
SPAN_HIDDEN = 128
FUSION_MAX_BIN = 64
FUSION_Z_JITTER_SIGMA = 0.008
GUARDED_BLOCK_LANGUAGES = frozenset({"rust", "csharp", "python", "typescript"})

_RE_CSHARP_USING = re.compile(r"^(?:global\s+)?using\s+(?:static\s+)?[A-Za-z0-9_.\s=]+;\s*$")
_RE_RUST_USE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?use\s+[^;]+;\s*$")
_RE_PY_TS_IMPORT = re.compile(
    r"^(?:from\s+[A-Za-z0-9_.]+\s+import\s+.+|"
    r"import\s+(?:type\s+)?(?:.+\s+from\s+['\"][^'\"]+['\"]|"
    r"['\"][^'\"]+['\"]|"
    r"[A-Za-z0-9_.,*{}\s]+);?)\s*$"
)
_RE_MOCK_SETUP = re.compile(r"Mock<|Substitute\.For|MagicMock|AsyncMock|vi\.fn|jest\.fn")
_RE_ASSERTION = re.compile(r"assert|expect|Assert\.|Should\(")
_RE_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BLANK_RUN = re.compile(r"\n{3,}")


def _extract_sut_symbols(rec: dict[str, Any]) -> set[str]:
    symbols: set[str] = set()
    for key in ("resolved_sut", "resolved_sut_callees"):
        for entry in rec.get(key) or []:
            if not isinstance(entry, dict):
                continue
            raw = str(entry.get("symbol") or "").strip()
            if not raw:
                continue
            for part in re.split(r"::|\.|/", raw):
                tok = part.strip().split("<", 1)[0].split("(", 1)[0]
                if len(tok) >= 2:
                    symbols.add(tok)
    return symbols


def _is_standalone_import(stripped: str, language: str) -> bool:
    if not stripped:
        return False
    lang = language.lower()
    if lang in ("csharp", "cs"):
        return bool(_RE_CSHARP_USING.match(stripped))
    if lang in ("rust", "rs"):
        return bool(_RE_RUST_USE.match(stripped))
    if lang in ("python", "py", "typescript", "ts", "tsx", "javascript", "js"):
        return bool(_RE_PY_TS_IMPORT.match(stripped))
    return bool(
        _RE_CSHARP_USING.match(stripped)
        or _RE_RUST_USE.match(stripped)
        or _RE_PY_TS_IMPORT.match(stripped)
    )


def _line_references_sut(line: str, sut_symbols: set[str]) -> bool:
    if not sut_symbols:
        return False
    for ident in _RE_IDENT.findall(line):
        if ident in sut_symbols:
            return True
    return False


def prune_boilerplate(code: str, language: str, sut_symbols: set[str] | None = None) -> str:
    """Strip standalone import lines and untainted repetitive mock-setup lines."""
    if not code:
        return ""
    symbols = set(sut_symbols or ())
    lang = str(language or "").lower()
    kept: list[str] = []
    for line in code.splitlines():
        stripped = line.strip()
        if _is_standalone_import(stripped, lang):
            continue
        if (
            _RE_MOCK_SETUP.search(line)
            and not _RE_ASSERTION.search(line)
            and not _line_references_sut(line, symbols)
        ):
            continue
        kept.append(line)
    out = _BLANK_RUN.sub("\n\n", "\n".join(kept)).strip()
    return out if out else code.strip()


def format_v32_pruned_pair(rec: dict[str, Any]) -> tuple[str, str]:
    """Return boilerplate-pruned `(first, second)` pair for v3.2 cross-encoder input."""
    lang = str(rec.get("language") or "unknown").lower()
    sut_symbols = _extract_sut_symbols(rec)
    pruned_test = prune_boilerplate(str(rec.get("test_code_normalized") or ""), lang, sut_symbols)
    raw_helpers = "\n".join(str(h) for h in (rec.get("inlined_helpers") or []) if h)
    helpers = prune_boilerplate(raw_helpers, lang, sut_symbols) if raw_helpers.strip() else ""
    first = f"[LANG={lang}] [TEST]\n{pruned_test}" + (f"\n[HELPERS]\n{helpers}" if helpers else "")
    second = f"[SUT]\n{v2_features.sut_block(rec)}"
    return first, second


def build_anchored_position_ids(
    token_type_ids: list[int] | np.ndarray,
    sut_anchor: int = 768,
    max_positions: int = 8192,
) -> list[int]:
    """Segment 0 -> 0..seg0-1, segment 1 -> sut_anchor + local offset (clamped)."""
    pos_max = max(0, int(max_positions) - 1)
    anchor = int(sut_anchor)
    seg0_pos = 0
    seg1_pos = 0
    out: list[int] = []
    for tt in token_type_ids:
        if int(tt) == 0:
            out.append(min(seg0_pos, pos_max))
            seg0_pos += 1
        else:
            out.append(min(anchor + seg1_pos, pos_max))
            seg1_pos += 1
    return out


def _map_span_with_sequence_ids(
    offsets,
    sequence_ids,
    sep_idx: int,
    char_span,
    sut_base: int,
    seq_len: int,
) -> tuple[int | None, int | None]:
    """Map `[start, end]` char span inside `resolved_sut[0].code` to `[tok_start, tok_end)`."""
    if char_span is None or sut_base is None or sut_base < 0:
        return (None, None)
    try:
        s, e = int(char_span[0]), int(char_span[1])
    except (TypeError, ValueError, IndexError):
        return (None, None)
    if s < 0 or e <= s:
        return (None, None)
    target_s = sut_base + s
    target_e = sut_base + e
    second = []
    covered_end = 0
    limit = min(seq_len, len(offsets))
    for idx in range(limit):
        if sequence_ids is not None:
            if sequence_ids[idx] != 1:
                continue
        elif idx < sep_idx:
            continue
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
        return (None, None)
    overlap = [idx for idx, a, b in second if b > target_s and a < target_e]
    if not overlap:
        return (None, None)
    tok_start, tok_end = min(overlap), max(overlap) + 1
    if tok_end > seq_len:
        return (None, None)
    return (tok_start, tok_end)


def _site_to_char_span(rec: dict[str, Any], site: dict[str, Any]):
    span = site.get("mut_char_span")
    if isinstance(span, (list, tuple)) and len(span) == 2:
        try:
            s, e = int(span[0]), int(span[1])
            if s >= 0 and e > s:
                return [s, e]
        except (TypeError, ValueError):
            pass
    line_val = site.get("mut_line") if site.get("mut_line") is not None else site.get("line")
    if line_val is None:
        return None
    return sh._candidate_char_span(rec, {"line": line_val})


def _resolve_site_span_and_base(
    rec: dict[str, Any],
    second_in: str,
    site: dict[str, Any],
    default_base: int,
) -> tuple[list[int] | None, int]:
    span = site.get("mut_char_span")
    if isinstance(span, (list, tuple)) and len(span) == 2:
        try:
            s, e = int(span[0]), int(span[1])
            if s >= 0 and e > s:
                return [s, e], default_base
        except (TypeError, ValueError):
            pass
    line_val = site.get("mut_line") if site.get("mut_line") is not None else site.get("line")
    if line_val is not None:
        try:
            ln = int(line_val)
        except (TypeError, ValueError):
            return None, default_base
        site_file = _norm_rel_path(site.get("sut_file"))
        for entry in rec.get("resolved_sut") or []:
            if not isinstance(entry, dict):
                continue
            code = str(entry.get("code") or "")
            sp = entry.get("line_span")
            ep = _norm_rel_path(entry.get("path"))
            if not code or not isinstance(sp, (list, tuple)) or len(sp) != 2:
                continue
            if site_file and ep and ep != site_file and not ep.endswith("/" + site_file) and not site_file.endswith("/" + ep):
                continue
            lo, hi = int(sp[0]), int(sp[1])
            if lo <= ln <= hi:
                lines = code.splitlines(keepends=True)
                rel_idx = ln - lo
                if 0 <= rel_idx < len(lines):
                    start = sum(len(x) for x in lines[:rel_idx])
                    end = start + len(lines[rel_idx].rstrip("\r\n"))
                    if end > start:
                        base = second_in.find(code)
                        if base >= 0:
                            return [start, end], base
    return _site_to_char_span(rec, site), default_base


def encode_anchored_pair(
    tok,
    rec: dict[str, Any],
    max_len: int = 2048,
    test_cap: int = 768,
    sut_anchor: int = 768,
    max_positions: int = 8192,
    sites: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Encode `(first, second)` with head/tail capping and exact `anchored_768` position IDs."""
    raw_first, second = format_v32_pruned_pair(rec)
    first_in = raw_first if raw_first.strip() else " "
    second_in = second if second.strip() else " "

    empty_ids = tok("", add_special_tokens=True)["input_ids"]
    first_prefix = max(0, len(empty_ids) - 1)
    cap_content = max(1, min(int(test_cap), int(sut_anchor)) - first_prefix)

    enc = None
    ids: list[int] = []
    first_capped = first_in
    sep_idx = 0
    for _ in range(4):
        first_capped = sh._cap_head_tail(tok, first_in, cap_content)
        enc = tok(
            first_capped,
            second_in,
            add_special_tokens=True,
            truncation="only_second",
            max_length=int(max_len),
            return_offsets_mapping=True,
            padding=False,
        )
        ids = [int(x) for x in enc["input_ids"]]
        try:
            sep_idx = sh._find_sep_idx(ids, tok)
        except ValueError:
            sep_idx = len(ids)
        seg0_len = sep_idx + 1
        if seg0_len <= int(sut_anchor) or cap_content <= 1:
            break
        cap_content = max(1, cap_content - (seg0_len - int(sut_anchor)))

    seq_ids = enc.sequence_ids(0) if hasattr(enc, "sequence_ids") else None
    raw_tt = enc.get("token_type_ids")
    if raw_tt is not None:
        token_type_ids = [int(x) for x in raw_tt]
    else:
        token_type_ids = [0 if i <= sep_idx else 1 for i in range(len(ids))]

    position_ids = build_anchored_position_ids(
        token_type_ids, sut_anchor=int(sut_anchor), max_positions=int(max_positions)
    )
    offsets = enc["offset_mapping"]
    sut_code = sh._first_sut_code(rec)
    sut_base = second_in.find(sut_code) if sut_code else -1

    mapped_sites: list[dict[str, Any]] = []
    if sites:
        for pos, site in enumerate(sites):
            char_span, site_base = _resolve_site_span_and_base(rec, second_in, site, sut_base)
            tok_start, tok_end = _map_span_with_sequence_ids(
                offsets, seq_ids, sep_idx, char_span, site_base, len(ids)
            )
            if tok_start is None or tok_end is None:
                continue
            mapped_sites.append({
                "site": site,
                "orig_index": pos,
                "tok_start": int(tok_start),
                "tok_end": int(tok_end),
            })

    return {
        "input_ids": np.asarray(ids, dtype=np.int32),
        "token_type_ids": np.asarray(token_type_ids, dtype=np.int32),
        "position_ids": np.asarray(position_ids, dtype=np.int32),
        "sep_idx": int(sep_idx),
        "length": int(len(ids)),
        "first": raw_first,
        "first_capped": first_capped,
        "second": second_in,
        "sut_base": int(sut_base),
        "mapped_sites": mapped_sites,
    }


def compute_lang_op_priors(site_rows: list[dict[str, Any]]) -> dict[str, float]:
    """Empirical log-odds prior per `(lang, canonical_op)` from training site outcomes."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in site_rows:
        lang = str(row.get("language") or "unknown").lower()
        for site in row.get("sites") or []:
            op = sh.canonical_op(site.get("op"))
            y = int(site["y"])
            key = f"{lang}::{op}"
            if y == 1:
                counts[key][1] += 1
            else:
                counts[key][0] += 1
    return {
        k: float(math.log((pos + 1.0) / (neg + 1.0)))
        for k, (neg, pos) in sorted(counts.items())
    }


class MultiTaskStudentV32(nn.Module):
    """NomicBert backbone with exact Head-A keys (`head.*`) and Head-B span ranker."""

    def __init__(
        self,
        backbone: NomicBertModel,
        op_vocab: list[str] | None = None,
        op_dim: int = OP_EMB_DIM,
        span_hidden: int = SPAN_HIDDEN,
        prior_table: dict[str, float] | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        hidden = int(backbone.config.n_embd)
        # Head A: exact names `head.weight`, `head.bias` for direct candle loading.
        self.head = nn.Linear(hidden, 1)
        # Head B: span-pooled site-survival ranker.
        vocab = list(op_vocab or OP_VOCAB)
        if "<unk>" not in vocab:
            vocab = ["<unk>"] + vocab
        self.op_vocab = vocab
        self.op_to_idx = {op: i for i, op in enumerate(vocab)}
        self.op_dim = int(op_dim)
        self.span_hidden = int(span_hidden)
        self.op_embedding = nn.Embedding(len(vocab), self.op_dim)
        self.span_head = nn.Sequential(
            nn.Linear(hidden + self.op_dim + 1, self.span_hidden),
            nn.GELU(),
            nn.Linear(self.span_hidden, 1),
        )
        self.prior_table: dict[str, float] = dict(prior_table or {})

    def op_index(self, op: Any) -> int:
        return self.op_to_idx.get(sh.canonical_op(op), self.op_to_idx.get("<unk>", 0))

    def prior_logit(self, language: str, op: Any) -> float:
        key = f"{str(language or 'unknown').lower()}::{sh.canonical_op(op)}"
        return float(self.prior_table.get(key, 0.0))

    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
        )
        return out.last_hidden_state

    def score_head_a(self, hidden_states: torch.Tensor) -> torch.Tensor:
        cls_h = hidden_states[:, 0].to(dtype=self.head.weight.dtype)
        return self.head(cls_h).squeeze(-1).float()

    def score_spans(self, hidden_states: torch.Tensor, spans: list[tuple[int, int, int, Any, str]]) -> torch.Tensor:
        """Score `(batch_idx, tok_start, tok_end, op, language)` spans via Head B."""
        if not spans:
            return hidden_states.new_zeros((0,), dtype=torch.float32)
        pooled = []
        op_ids = []
        priors = []
        for b, s, e, op, lang in spans:
            h_row = hidden_states[int(b)]
            s_idx = max(0, min(int(s), h_row.shape[0] - 1))
            e_idx = max(s_idx + 1, min(int(e), h_row.shape[0]))
            pooled.append(h_row[s_idx:e_idx].mean(dim=0))
            op_ids.append(self.op_index(op))
            priors.append(self.prior_logit(lang, op))
        pool = torch.stack(pooled).to(dtype=self.op_embedding.weight.dtype)
        op_t = torch.tensor(op_ids, dtype=torch.long, device=hidden_states.device)
        e_op = self.op_embedding(op_t)
        prior_t = torch.tensor(priors, dtype=pool.dtype, device=hidden_states.device).unsqueeze(-1)
        feat = torch.cat([pool, e_op, prior_t], dim=-1)
        return self.span_head(feat).squeeze(-1).float()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.encode_hidden(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
        )
        return self.score_head_a(hidden)

    def head_a_state_dict(self, target_dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        """Strictly extract the 114 Head-A tensors (`backbone.*`, `head.{weight,bias}`)."""
        expected = es.expected_tensor_keys(self.backbone.config.n_layer)
        out: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if k in expected:
                t = v.detach().cpu()
                if target_dtype is not None and t.is_floating_point():
                    t = t.to(dtype=target_dtype)
                out[k] = t.contiguous()
        if set(out.keys()) != expected:
            missing = sorted(expected - set(out.keys()))
            raise RuntimeError(f"Head-A state dict missing keys: {missing[:5]}")
        return out

    def head_b_state_dict(self, target_dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        """Extract Head-B tensors (`op_embedding.*`, `span_head.*`)."""
        out: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if k.startswith("op_embedding.") or k.startswith("span_head."):
                t = v.detach().cpu()
                if target_dtype is not None and t.is_floating_point():
                    t = t.to(dtype=target_dtype)
                out[k] = t.contiguous()
        return out


def build_multitask_param_groups(
    model: MultiTaskStudentV32,
    lr: float,
    llrd: float = 0.85,
    head_lr: float = 2e-4,
) -> list[dict[str, Any]]:
    """LLRD over backbone layers, `head_lr` for Head A + Head B parameters."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    layers = contrastive_loss._find_layers(model.backbone)
    if not layers or llrd >= 1.0 or llrd <= 0.0:
        return [{"params": trainable, "lr": float(lr)}]

    seen: set[int] = set()

    def _collect(params):
        res = []
        for p in params:
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                res.append(p)
        return res

    groups: list[dict[str, Any]] = []
    head_params = _collect(
        list(model.head.parameters())
        + list(model.op_embedding.parameters())
        + list(model.span_head.parameters())
    )
    if head_params:
        groups.append({"params": head_params, "lr": float(head_lr)})

    num_layers = len(layers)
    for i in range(num_layers - 1, -1, -1):
        lp = _collect(layers[i].parameters())
        if lp:
            groups.append({"params": lp, "lr": float(lr) * (float(llrd) ** (num_layers - 1 - i))})

    rem = _collect(model.parameters())
    if rem:
        groups.append({"params": rem, "lr": float(lr) * (float(llrd) ** num_layers)})
    return groups


def _autocast(device: torch.device, dtype_name: str, *, for_train: bool = False):
    if device.type != "cuda":
        return contextlib.nullcontext()
    if dtype_name == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if dtype_name == "fp16":
        if for_train and torch.cuda.is_bf16_supported():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _pad_multiple(device: torch.device) -> int:
    return 64 if device.type == "cuda" else 1


def _collate_items(items: list[dict[str, Any]], pad_id: int, pad_mult: int, max_len: int, device: torch.device):
    slim = [
        {
            "input_ids": it["input_ids"],
            "token_type_ids": it["token_type_ids"],
            "position_ids": it["position_ids"],
        }
        for it in items
    ]
    batch = collate_encoded_batch(slim, pad_token_id=pad_id, pad_to_multiple=pad_mult, max_len=max_len)
    return {k: (v.to(device) if v is not None else None) for k, v in batch.items()}


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _encode_dataset(tok, rows, max_len, test_cap, sut_anchor, max_positions):
    return [
        encode_anchored_pair(
            tok,
            r["record"],
            max_len=max_len,
            test_cap=test_cap,
            sut_anchor=sut_anchor,
            max_positions=max_positions,
        )
        for r in rows
    ]


def _encode_twins(tok, twins, max_len, test_cap, sut_anchor, max_positions):
    out: dict[str, dict[str, Any]] = {}
    for t in twins:
        tid = str(t.get("id"))
        rec = t.get("record") if isinstance(t.get("record"), dict) else t
        out[tid] = encode_anchored_pair(
            tok, rec, max_len=max_len, test_cap=test_cap, sut_anchor=sut_anchor, max_positions=max_positions
        )
    return out


_RE_TRAILING_SITE_SUFFIX = re.compile(r"::m_\d+$")


def _norm_rel_path(path: str | None) -> str:
    return str(path or "").replace("\\", "/").lstrip("./")


def _build_site_dataset(
    tok,
    site_rows,
    pool_rows_or_by_id,
    max_len,
    test_cap,
    sut_anchor,
    max_positions,
    *,
    smoke: bool = False,
    stats_out: dict[str, Any] | None = None,
):
    if isinstance(pool_rows_or_by_id, dict):
        pool_rows = list(pool_rows_or_by_id.values())
        by_id: dict[str, dict[str, Any]] = {str(k): v for k, v in pool_rows_or_by_id.items()}
    else:
        pool_rows = list(pool_rows_or_by_id)
        by_id = {str(r["id"]): r for r in pool_rows if r.get("id") is not None}

    by_repo_sel: dict[tuple[str, str], dict[str, Any]] = {}
    by_repo_sut_span: dict[tuple[str, str, tuple[int, int]], dict[str, Any]] = {}
    by_repo_sut_sym: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _has_sut_code(r: dict[str, Any]) -> bool:
        rec = r.get("record") or {}
        return any(str(s.get("code") or "").strip() for s in (rec.get("resolved_sut") or []) if isinstance(s, dict))

    def _prefer_put(table: dict, key, row: dict[str, Any]) -> None:
        cur = table.get(key)
        if cur is None or (not _has_sut_code(cur) and _has_sut_code(row)):
            table[key] = row

    for r in pool_rows:
        rec = r.get("record") if isinstance(r.get("record"), dict) else {}
        repo_lo = str(r.get("repo_id") or rec.get("repo_id") or "").lower()
        if not repo_lo:
            continue
        for raw_k in (rec.get("test_selector"), rec.get("test_id"), r.get("test_id")):
            ks = str(raw_k or "").strip()
            if ks:
                _prefer_put(by_repo_sel, (repo_lo, ks), r)
        sut_file = _norm_rel_path(rec.get("sut_file_path"))
        sp = rec.get("sut_line_span")
        if sut_file and isinstance(sp, (list, tuple)) and len(sp) == 2:
            span_key = (int(sp[0]), int(sp[1]))
            _prefer_put(by_repo_sut_span, (repo_lo, sut_file, span_key), r)
        for s_entry in rec.get("resolved_sut") or []:
            if not isinstance(s_entry, dict):
                continue
            sp_path = _norm_rel_path(s_entry.get("path")) or sut_file
            sp_s = s_entry.get("line_span")
            if sp_path and isinstance(sp_s, (list, tuple)) and len(sp_s) == 2:
                _prefer_put(by_repo_sut_span, (repo_lo, sp_path, (int(sp_s[0]), int(sp_s[1]))), r)
            sym = str(s_entry.get("symbol") or "").strip()
            if sp_path and sym:
                _prefer_put(by_repo_sut_sym, (repo_lo, sp_path, sym), r)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    keep_real = sh._is_real_e1_pool(site_rows)
    for site in site_rows:
        if sh._site_excluded(site, exclude_oos=True, keep_real_e1=keep_real):
            continue
        verdict = str(site.get("verdict") or "").strip().upper()
        if verdict not in ("SURVIVED", "KILLED"):
            continue
        gid = str(site.get("sut_group_id") or site.get("row_id"))
        grouped[gid].append(site)

    dataset: list[dict[str, Any]] = []
    matched_sites_by_lang: Counter[str] = Counter()
    matched_groups = 0
    mixed_groups = 0
    for gid, sites in grouped.items():
        pool_row = None
        for site in sites:
            raw_rid = str(site.get("row_id") or "")
            if raw_rid in by_id:
                pool_row = by_id[raw_rid]
                break
        if pool_row is None:
            for site in sites:
                repo_lo = str(site.get("repo_id") or "").lower()
                if not repo_lo:
                    continue
                stripped_rid = _RE_TRAILING_SITE_SUFFIX.sub("", str(site.get("row_id") or ""))
                for cand in (site.get("test_id"), stripped_rid):
                    cs = str(cand or "").strip()
                    if not cs:
                        continue
                    if (repo_lo, cs) in by_repo_sel:
                        pool_row = by_repo_sel[(repo_lo, cs)]
                        break
                    if "::" in cs:
                        tail = cs.split("::", 1)[1]
                        if (repo_lo, tail) in by_repo_sel:
                            pool_row = by_repo_sel[(repo_lo, tail)]
                            break
                if pool_row is not None:
                    break
        if pool_row is None:
            for site in sites:
                repo_lo = str(site.get("repo_id") or "").lower()
                sf = _norm_rel_path(site.get("sut_file"))
                sp = site.get("sut_span")
                if repo_lo and sf and isinstance(sp, (list, tuple)) and len(sp) == 2:
                    key = (repo_lo, sf, (int(sp[0]), int(sp[1])))
                    if key in by_repo_sut_span:
                        pool_row = by_repo_sut_span[key]
                        break
                sym = str(site.get("sut_symbol") or "").strip()
                if repo_lo and sf and sym and (repo_lo, sf, sym) in by_repo_sut_sym:
                    pool_row = by_repo_sut_sym[(repo_lo, sf, sym)]
                    break
        if pool_row is None:
            continue

        rec = pool_row["record"]
        enc = encode_anchored_pair(
            tok,
            rec,
            max_len=max_len,
            test_cap=test_cap,
            sut_anchor=sut_anchor,
            max_positions=max_positions,
            sites=sites,
        )
        if not enc["mapped_sites"]:
            continue
        mapped = []
        for m in enc["mapped_sites"]:
            site = m["site"]
            y = 1 if str(site.get("verdict") or "").strip().upper() == "SURVIVED" else 0
            mapped.append({
                "tok_start": m["tok_start"],
                "tok_end": m["tok_end"],
                "op": str(site.get("op") or ""),
                "y": y,
            })
        lang = str(pool_row["language"]).lower()
        ys = {m["y"] for m in mapped}
        is_mixed = (0 in ys and 1 in ys)
        matched_groups += 1
        matched_sites_by_lang[lang] += len(mapped)
        if is_mixed:
            mixed_groups += 1
        if not is_mixed and not (smoke and len(mapped) >= 2):
            continue
        dataset.append({
            "row_id": gid,
            "repo_id": pool_row["repo_id"],
            "language": lang,
            "input_ids": enc["input_ids"],
            "token_type_ids": enc["token_type_ids"],
            "position_ids": enc["position_ids"],
            "length": enc["length"],
            "sites": mapped,
        })
    if stats_out is not None:
        stats_out["matched_groups"] = matched_groups
        stats_out["mixed_groups"] = mixed_groups
        stats_out["matched_sites_total"] = int(sum(matched_sites_by_lang.values()))
        stats_out["matched_sites_by_lang"] = dict(sorted(matched_sites_by_lang.items()))
    return dataset


def _make_smoke_site_dataset(encoded_rows, train_rows):
    """Build tiny in-memory dummy site spans solely for `--smoke` backward-pass verification."""
    out = []
    for enc, row in zip(encoded_rows, train_rows):
        seq_len = int(enc["length"])
        sep = int(enc["sep_idx"])
        if sep + 2 >= seq_len:
            continue
        s0 = sep + 1
        mid = min(seq_len - 1, s0 + max(1, (seq_len - s0) // 2))
        s1 = min(seq_len - 1, mid)
        e1 = min(seq_len, s1 + 1)
        out.append({
            "row_id": str(row["id"]),
            "repo_id": str(row["repo_id"]),
            "language": str(row["language"]).lower(),
            "input_ids": enc["input_ids"],
            "token_type_ids": enc["token_type_ids"],
            "position_ids": enc["position_ids"],
            "length": seq_len,
            "sites": [
                {"tok_start": s0, "tok_end": max(s0 + 1, mid), "op": "return", "y": 1},
                {"tok_start": s1, "tok_end": e1, "op": "branch", "y": 0},
            ],
        })
    return out


def _score_head_a_items(model: MultiTaskStudentV32, encoded_items, device, dtype_name, batch_size, pad_id, max_len):
    if not encoded_items:
        return np.zeros(0, dtype=np.float32)
    model.eval()
    pad_mult = _pad_multiple(device)
    order = sorted(range(len(encoded_items)), key=lambda i: int(encoded_items[i]["length"]))
    scores = np.zeros(len(encoded_items), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), max(1, int(batch_size))):
            idxs = order[start:start + max(1, int(batch_size))]
            enc = _collate_items([encoded_items[i] for i in idxs], pad_id, pad_mult, max_len, device)
            with _autocast(device, dtype_name):
                z = model(**enc)
            vals = z.detach().float().cpu().numpy()
            for i, v in zip(idxs, vals):
                scores[i] = float(v)
    return scores


def _build_config(bb_cfg: NomicBertConfig, args) -> dict[str, Any]:
    return {
        "vocab_size": int(bb_cfg.vocab_size),
        "n_embd": int(bb_cfg.n_embd),
        "n_head": int(bb_cfg.n_head),
        "n_layer": int(bb_cfg.n_layer),
        "n_inner": int(bb_cfg.n_inner),
        "type_vocab_size": int(bb_cfg.type_vocab_size),
        "layer_norm_epsilon": float(bb_cfg.layer_norm_epsilon),
        "rotary_emb_base": float(bb_cfg.rotary_emb_base),
        "max_len": int(args.max_len),
        "test_cap": int(args.test_cap),
        "sut_anchor": int(args.sut_anchor),
        "pair_order": PAIR_ORDER,
        "dtype": str(args.dtype),
    }


def _export_xgb_trees(xgb) -> tuple[float, list[dict[str, Any]]]:
    raw_model = json.loads(xgb.get_booster().save_raw(raw_format="json"))
    learner = raw_model["learner"]
    base_score = es.parse_base_score(learner["learner_model_param"]["base_score"])
    trees = [
        {
            "left_children": [int(v) for v in tr["left_children"]],
            "right_children": [int(v) for v in tr["right_children"]],
            "split_indices": [int(v) for v in tr["split_indices"]],
            "split_conditions": [float(v) for v in tr["split_conditions"]],
            "default_left": [int(v) for v in tr["default_left"]],
            "base_weights": [float(v) for v in tr["base_weights"]],
            "sum_hessian": [float(v) for v in tr["sum_hessian"]],
        }
        for tr in learner["gradient_booster"]["model"]["trees"]
    ]
    return float(base_score), trees


def _binary_metrics_dict(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=np.float64)
    if len(y) == 0:
        return {"n": 0, "pos": 0, "pr_auc": None, "roc_auc": None, "brier": None}
    pos = int(y.sum())
    return {
        "n": int(len(y)),
        "pos": pos,
        "prevalence": float(pos / len(y)),
        "mean_p": float(np.mean(p)),
        "pr_auc": float(average_precision_score(y, p)) if 0 < pos < len(y) else None,
        "roc_auc": float(roc_auc_score(y, p)) if 0 < pos < len(y) else None,
        "brier": float(np.mean((p - y) ** 2)),
    }


def _fit_cascade_config_from_oof(
    rows: list[dict[str, Any]],
    direct_p: np.ndarray,
    fusion_p: np.ndarray,
    tau_block: float | None,
    tau_audit: float | None,
    tau_by_lang: dict[str, dict[str, float | None]],
) -> dict[str, Any]:
    y = np.asarray([int(r["y"]) for r in rows], dtype=int)
    langs = [str(r["language"]) for r in rows]
    direct_p = np.asarray(direct_p, dtype=np.float64)
    fusion_p = np.asarray(fusion_p, dtype=np.float64)

    def _effective_tau(lang: str) -> tuple[float | None, float | None]:
        lt = tau_by_lang.get(lang) or {}
        tb = lt.get("tau_block")
        ta = lt.get("tau_audit")
        return (tb if tb is not None else tau_block), (ta if ta is not None else tau_audit)

    is_block_tp = np.zeros(len(rows), dtype=bool)
    is_audit_tp = np.zeros(len(rows), dtype=bool)
    for i, lang in enumerate(langs):
        if y[i] != 1:
            continue
        tb, ta = _effective_tau(lang)
        if tb is not None and fusion_p[i] >= tb:
            is_block_tp[i] = True
        if ta is not None and fusion_p[i] >= ta:
            is_audit_tp[i] = True

    total_block_tp = int(is_block_tp.sum())
    total_audit_tp = int(is_audit_tp.sum())

    tau_route_audit = 0.05
    audit_stats = {"routed_frac": 1.0, "routed_n": len(rows), "total_n": len(rows), "ta_tp": total_audit_tp, "ta_total": total_audit_tp, "tp_retention": 1.0}
    for cand in [round(0.05 * k, 2) for k in range(1, 11)]:
        routed = direct_p >= cand
        kept = int((routed & is_audit_tp).sum())
        ret = (kept / total_audit_tp) if total_audit_tp > 0 else 1.0
        if ret >= 0.97:
            tau_route_audit = float(cand)
            audit_stats = {
                "routed_frac": round(float(routed.mean()), 4),
                "routed_n": int(routed.sum()),
                "total_n": int(len(rows)),
                "ta_tp": kept,
                "ta_total": total_audit_tp,
                "tp_retention": round(float(ret), 4),
            }

    tau_route_block = 0.10
    block_stats = {"routed_frac": 1.0, "routed_n": len(rows), "total_n": len(rows), "tb_tp": total_block_tp, "tb_total": total_block_tp, "tp_retention": 1.0}
    for cand in [round(0.05 * k, 2) for k in range(2, 17)]:
        routed = direct_p >= cand
        kept = int((routed & is_block_tp).sum())
        ret = (kept / total_block_tp) if total_block_tp > 0 else 1.0
        if ret >= 0.99:
            tau_route_block = float(cand)
            block_stats = {
                "routed_frac": round(float(routed.mean()), 4),
                "routed_n": int(routed.sum()),
                "total_n": int(len(rows)),
                "tb_tp": kept,
                "tb_total": total_block_tp,
                "tp_retention": round(float(ret), 4),
            }

    return {
        "schema_version": 2,
        "extractor_version": "3.2",
        "source": "climb_cv OOF only (never tuned on canary_dev, holdout_v2, or v1_holdout)",
        "tau_route_block": tau_route_block,
        "tau_route_block_climb_stats": block_stats,
        "tau_route_audit": tau_route_audit,
        "tau_route_audit_climb_stats": audit_stats,
    }


def _fit_oof_fusion_bundle(
    rows: list[dict[str, Any]],
    z_student_oof: np.ndarray,
    folds: np.ndarray,
    n_folds: int,
    *,
    direct_oof_p: np.ndarray | None = None,
    seed: int = 0,
    max_bin: int = FUSION_MAX_BIN,
    z_jitter_sigma: float = FUSION_Z_JITTER_SIGMA,
    smoke: bool = False,
):
    """Fit nested 5-fold OOF 52-feature fusion GBDT + per-fold Platt + EB offsets + safe thresholds."""
    import train_gbdt_v32 as tg
    from xgboost import XGBClassifier

    feature_names = ["z_student"] + list(v2_features.V32_CLEAN_FEATURE_NAMES)
    assert len(feature_names) == 52, f"expected 52 feature names, got {len(feature_names)}"
    z_arr = np.asarray(z_student_oof, dtype=np.float32)
    X = np.array(
        [[float(zf)] + v2_features.v32_clean_vector(r["record"]).tolist() for zf, r in zip(z_arr, rows)],
        dtype=np.float32,
    )
    y = np.asarray([int(r["y"]) for r in rows], dtype=int)
    folds = np.asarray(folds, dtype=int)

    if smoke:
        xgb_base = dict(
            n_estimators=8, max_depth=3, learning_rate=0.1, subsample=1.0,
            colsample_bytree=0.5, reg_lambda=10.0, min_child_weight=1,
            max_bin=int(max_bin), tree_method="hist", eval_metric="logloss", device="cpu",
        )
    else:
        xgb_base = dict(
            n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.5, reg_lambda=10.0, min_child_weight=10,
            max_bin=int(max_bin), tree_method="hist", eval_metric="logloss", device="cpu",
        )

    models_out: list[dict[str, Any]] = []
    cals_out: list[dict[str, Any]] = []
    margins_all = np.zeros((n_folds, len(rows)), dtype=np.float64)
    tree_max_diff = 0.0

    for k in range(n_folds):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        tr_rows = [rows[i] for i in tr_idx]
        y_tr = y[tr_idx]
        w_tr = tc.training_row_weights(tr_rows, repo_balanced_weight=True, lang_balanced_weight=True).astype(np.float32)

        X_tr = X[tr_idx].copy()
        if z_jitter_sigma > 0.0:
            rng = np.random.default_rng(int(seed) + k)
            X_tr[:, 0] = X_tr[:, 0] + rng.normal(0.0, float(z_jitter_sigma), size=len(X_tr)).astype(np.float32)

        xgb = XGBClassifier(**{**xgb_base, "random_state": int(seed) + k})
        xgb.fit(X_tr, y_tr, sample_weight=w_tr)
        base_score, trees = _export_xgb_trees(xgb)
        model_entry = {"base_score": base_score, "trees": trees}

        # Parity check against compact tree evaluation across full matrix
        xgb_probs = xgb.predict_proba(X)[:, 1].astype(np.float64)
        margins_k = np.array([es.eval_compact_margin(model_entry, X[i]) for i in range(len(X))], dtype=np.float64)
        compact_probs = np.array([es._sigmoid(m) for m in margins_k], dtype=np.float64)
        diff_k = float(np.max(np.abs(xgb_probs - compact_probs)))
        tree_max_diff = max(tree_max_diff, diff_k)
        if diff_k >= 1e-6:
            raise SystemExit(f"OOF fusion fold {k} compact parity failed: max_abs_diff={diff_k:.3e} >= 1e-6")

        y_va = y[va_idx]
        if len(va_idx) >= 2 and len(set(y_va.tolist())) >= 2:
            cal_k = calibrate.fit_platt(margins_k[va_idx], y_va)
        else:
            cal_k = {"kind": "platt", "coef": 1.0, "intercept": 0.0}

        models_out.append(model_entry)
        cals_out.append({
            "kind": "platt",
            "coef": float(cal_k["coef"]),
            "intercept": float(cal_k["intercept"]),
        })
        margins_all[k] = margins_k

    per_fold_p = np.stack([calibrate.apply_calibrator(cals_out[k], margins_all[k]) for k in range(n_folds)])
    oof_p_raw = np.asarray([per_fold_p[folds[i], i] for i in range(len(rows))], dtype=np.float64)

    eb_rows = [{**r, "lang_norm": str(r["language"]).lower()} for r in rows]
    offsets, offsets_detail = tg._empirical_bayes_offsets(eb_rows, oof_p_raw, prior_strength=30.0)
    oof_p_cal = np.asarray(
        [
            tg._sigmoid_raw(tg._logit(float(oof_p_raw[i])) + float(offsets.get(str(rows[i]["language"]).lower(), 0.0)))
            for i in range(len(rows))
        ],
        dtype=np.float64,
    )

    th_global = calibrate.thresholds_for_oof({"p": oof_p_cal, "y": y, "fold": folds})
    tau_block = es.threshold_value(th_global.get("tau_block"))
    tau_audit = es.threshold_value(th_global.get("tau_audit"))

    tau_by_lang: dict[str, dict[str, float | None]] = {}
    reach_by_lang: dict[str, dict[str, Any]] = {}
    metrics_by_lang: dict[str, dict[str, Any]] = {}
    for lang in sorted({str(r["language"]).lower() for r in rows}):
        mask = np.asarray([str(r["language"]).lower() == lang for r in rows], dtype=bool)
        th_l = calibrate.thresholds_for_oof({"p": oof_p_cal[mask], "y": y[mask], "fold": folds[mask]})
        tb_l = es.threshold_value(th_l.get("tau_block"))
        ta_l = es.threshold_value(th_l.get("tau_audit"))
        fallback_guarded = False
        max_p_l = float(np.max(oof_p_cal[mask])) if mask.any() else 0.0
        # Guard languages to model-audit + --verify instead of hard static model-block.
        if lang in GUARDED_BLOCK_LANGUAGES:
            tb_l = 1.01
            fallback_guarded = True
        # Fallback-block safety guard: tier_for falls back to global tau_block when lang tau_block is None.
        elif tb_l is None and tau_block is not None and max_p_l >= tau_block:
            fb_sel = oof_p_cal[mask] >= tau_block
            fb_n = int(fb_sel.sum())
            fb_tp = int(y[mask][fb_sel].sum())
            fb_prec = (fb_tp / fb_n) if fb_n > 0 else 0.0
            if fb_prec < 0.90:
                tb_l = 1.01
                fallback_guarded = True
        tau_by_lang[lang] = {"tau_block": tb_l, "tau_audit": ta_l}
        n_aud = int(np.sum(oof_p_cal[mask] >= (ta_l if ta_l is not None else (tau_audit if tau_audit is not None else 2.0))))
        tp_aud = int(np.sum(y[mask][oof_p_cal[mask] >= (ta_l if ta_l is not None else (tau_audit if tau_audit is not None else 2.0))])) if n_aud else 0
        eff_tb = tb_l if tb_l is not None else tau_block
        n_blk = int(np.sum(oof_p_cal[mask] >= eff_tb)) if eff_tb is not None else 0
        tp_blk = int(np.sum(y[mask][oof_p_cal[mask] >= eff_tb])) if n_blk else 0
        reach_by_lang[lang] = {
            "n": int(mask.sum()),
            "max_p": round(max_p_l, 4),
            "tau_audit": ta_l,
            "n_audit": n_aud,
            "tp_audit": tp_aud,
            "audit_prec": round(tp_aud / n_aud, 4) if n_aud else None,
            "tau_block": tb_l,
            "fallback_guarded": fallback_guarded,
            "n_block": n_blk,
            "tp_block": tp_blk,
            "block_prec": round(tp_blk / n_blk, 4) if n_blk else None,
        }
        metrics_by_lang[lang] = {
            "raw_oof": _binary_metrics_dict(y[mask], oof_p_raw[mask]),
            "calibrated_oof": _binary_metrics_dict(y[mask], oof_p_cal[mask]),
            "z_student_oof_pr_auc": _binary_metrics_dict(y[mask], np.array([es._sigmoid(float(v)) for v in z_arr[mask]]))["pr_auc"],
            "eb_offset": offsets.get(lang, 0.0),
        }

    cascade_cfg = _fit_cascade_config_from_oof(
        rows=rows,
        direct_p=direct_oof_p if direct_oof_p is not None else oof_p_cal,
        fusion_p=oof_p_cal,
        tau_block=tau_block,
        tau_audit=tau_audit,
        tau_by_lang=tau_by_lang,
    )

    bundle = {
        "schema_version": VERSION,
        "kind": "student_fusion",
        "feature_names": feature_names,
        "calibrators": cals_out,
        "per_language_offsets": {str(k): float(v) for k, v in offsets.items()},
        "tau_block": tau_block,
        "tau_audit": tau_audit,
        "tau_by_language": tau_by_lang,
        "tau_route_audit": float(cascade_cfg["tau_route_audit"]),
        "tau_route_block": float(cascade_cfg["tau_route_block"]),
        "fusion_max_bin": int(max_bin),
        "fusion_z_jitter_sigma": float(z_jitter_sigma),
        "models": models_out,
    }
    report = {
        "n_rows": len(rows),
        "n_folds": n_folds,
        "compact_vs_xgb_max_diff": float(tree_max_diff),
        "z_student_oof_only": _binary_metrics_dict(y, np.array([es._sigmoid(float(v)) for v in z_arr])),
        "raw_oof": _binary_metrics_dict(y, oof_p_raw),
        "calibrated_oof": _binary_metrics_dict(y, oof_p_cal),
        "tau_block": tau_block,
        "tau_audit": tau_audit,
        "tau_by_language": tau_by_lang,
        "per_language_offsets": offsets,
        "per_language_offsets_detail": offsets_detail,
        "reachability_by_language": reach_by_lang,
        "by_language": metrics_by_lang,
        "cascade_config": cascade_cfg,
    }
    return bundle, oof_p_raw, oof_p_cal, cascade_cfg, report


def _fit_fusion_bundle(
    rows: list[dict[str, Any]],
    z_student: np.ndarray,
    row_weights: np.ndarray,
    cascade_cfg: dict[str, Any] | None = None,
    smoke: bool = False,
    max_bin: int = FUSION_MAX_BIN,
    z_jitter_sigma: float = FUSION_Z_JITTER_SIGMA,
    jitter_seed: int = 0,
):
    feature_names = ["z_student"] + list(v2_features.V32_CLEAN_FEATURE_NAMES)
    assert len(feature_names) == 52, f"expected 52 feature names, got {len(feature_names)}"
    X = np.array(
        [[float(zf)] + v2_features.v32_clean_vector(r["record"]).tolist() for zf, r in zip(z_student, rows)],
        dtype=np.float32,
    )
    y = np.asarray([int(r["y"]) for r in rows], dtype=int)
    if len(set(y.tolist())) < 2:
        raise SystemExit("cannot fit fusion XGBoost: pool rows contain only a single label class")

    X_fit = X.copy()
    if z_jitter_sigma > 0.0:
        rng = np.random.default_rng(int(jitter_seed))
        X_fit[:, 0] = X_fit[:, 0] + rng.normal(0.0, float(z_jitter_sigma), size=len(X_fit)).astype(np.float32)

    from xgboost import XGBClassifier
    if smoke:
        xgb = XGBClassifier(
            n_estimators=8,
            max_depth=3,
            learning_rate=0.1,
            subsample=1.0,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            max_bin=int(max_bin),
            tree_method="hist",
            eval_metric="logloss",
            random_state=0,
            device="cpu",
        )
        xgb.fit(X_fit, y, sample_weight=row_weights)
    else:
        xgb = XGBClassifier(**{**dc.FUSION_PARAMS, "max_bin": int(max_bin), "device": "cpu"})
        xgb.fit(X_fit, y, sample_weight=row_weights)

    raw_model = json.loads(xgb.get_booster().save_raw(raw_format="json"))
    learner = raw_model["learner"]
    base_score = es.parse_base_score(learner["learner_model_param"]["base_score"])
    trees = [
        {
            "left_children": [int(v) for v in tr["left_children"]],
            "right_children": [int(v) for v in tr["right_children"]],
            "split_indices": [int(v) for v in tr["split_indices"]],
            "split_conditions": [float(v) for v in tr["split_conditions"]],
            "default_left": [int(v) for v in tr["default_left"]],
            "base_weights": [float(v) for v in tr["base_weights"]],
            "sum_hessian": [float(v) for v in tr["sum_hessian"]],
        }
        for tr in learner["gradient_booster"]["model"]["trees"]
    ]

    margins = np.array([es.eval_compact_margin({"base_score": base_score, "trees": trees}, X[i]) for i in range(len(X))])
    xgb_probs = xgb.predict_proba(X)[:, 1].astype(np.float64)
    compact_probs = np.array([es._sigmoid(m) for m in margins], dtype=np.float64)
    max_diff = float(np.max(np.abs(xgb_probs - compact_probs)))
    if max_diff >= 1e-6:
        raise SystemExit(f"compact fusion parity failed: max_abs_diff={max_diff:.3e} >= 1e-6")

    cal = calibrate.fit_platt(margins, y, sample_weight=row_weights)
    p_platt = calibrate.apply_calibrator(cal, margins)
    offsets, _ = dc.empirical_bayes_language_offsets(rows, p_platt)
    p_cal = dc.apply_language_offsets(p_platt, [r["language"] for r in rows], offsets)

    tau_audit_info = calibrate.choose_threshold(y, p_cal, 0.65, lcb_conf=0.80, min_tp=10, sample_weight=row_weights)
    tau_block_info = calibrate.choose_threshold(
        y, p_cal, 0.80, lcb_conf=0.90, min_tp=10, sample_weight=row_weights, min_point_precision=0.90
    )
    tau_by_lang = {}
    for lang in hillclimb.LANGUAGES:
        mask = np.array([str(r["language"]) == lang for r in rows], bool)
        if mask.sum() == 0 or y[mask].sum() == 0:
            tau_by_lang[lang] = {"tau_block": None, "tau_audit": None}
            continue
        ta = calibrate.choose_threshold(
            y[mask], p_cal[mask], 0.65, lcb_conf=0.80, min_tp=10, sample_weight=row_weights[mask]
        )
        tb = calibrate.choose_threshold(
            y[mask], p_cal[mask], 0.80, lcb_conf=0.90, min_tp=10, sample_weight=row_weights[mask],
            min_point_precision=0.90,
        )
        tau_by_lang[lang] = {
            "tau_block": es.threshold_value(tb),
            "tau_audit": es.threshold_value(ta),
        }

    cfg = cascade_cfg or {}
    bundle = {
        "schema_version": VERSION,
        "kind": "student_fusion",
        "feature_names": feature_names,
        "calibrators": [{
            "kind": "platt",
            "coef": float(cal["coef"]),
            "intercept": float(cal["intercept"]),
        }],
        "per_language_offsets": {str(k): float(v) for k, v in offsets.items()},
        "tau_block": es.threshold_value(tau_block_info),
        "tau_audit": es.threshold_value(tau_audit_info),
        "tau_by_language": tau_by_lang,
        "tau_route_audit": float(cfg["tau_route_audit"]) if cfg.get("tau_route_audit") is not None else None,
        "tau_route_block": float(cfg["tau_route_block"]) if cfg.get("tau_route_block") is not None else None,
        "fusion_max_bin": int(max_bin),
        "fusion_z_jitter_sigma": float(z_jitter_sigma),
        "models": [{"base_score": float(base_score), "trees": trees}],
    }
    return bundle, xgb, X, max_diff


def _select_parity_rows(rows, encoded_items, per_lang: int = 8, max_total: int = 32):
    by_lang: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_lang[str(r.get("language") or "unknown").lower()].append(i)
    chosen: list[int] = []
    for lang in sorted(by_lang):
        pool = sorted(by_lang[lang], key=lambda i: (int(encoded_items[i]["length"]), str(rows[i]["id"])))
        k = min(per_lang, len(pool))
        if k == 0:
            continue
        idxs = np.linspace(0, len(pool) - 1, k)
        used = set()
        for fidx in idxs:
            j = int(round(float(fidx)))
            while j in used and j + 1 < len(pool):
                j += 1
            while j in used and j - 1 >= 0:
                j -= 1
            used.add(j)
            chosen.append(pool[j])
    return chosen[:max_total]


def export_v32_bundle(
    model: MultiTaskStudentV32,
    tok,
    hf_snap: Path,
    out_dir: Path,
    args,
    fusion_rows: list[dict[str, Any]],
    fusion_encoded: list[dict[str, Any]],
    fusion_weights: np.ndarray,
    device: torch.device,
    smoke: bool = False,
    locked_fusion_bundle: dict[str, Any] | None = None,
    locked_cascade_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit 52-feature fusion GBDT, export Safetensors bundle, manifest, and parity fixture."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target_dtype = es.DTYPE_MAP[args.dtype]

    # 1. Head A -> student.safetensors (exact 114 tensors for candle)
    student_out = out_dir / "student.safetensors"
    head_a = model.head_a_state_dict(target_dtype=target_dtype)
    expected_count = es.EXPECTED_TENSOR_COUNT
    if len(head_a) != expected_count:
        raise RuntimeError(f"expected {expected_count} Head-A tensors, got {len(head_a)}")
    save_file(head_a, str(student_out))

    # 2. Head B -> span_head.safetensors + metadata JSON
    span_out = out_dir / "span_head.safetensors"
    head_b = model.head_b_state_dict(target_dtype=torch.float32)
    save_file(head_b, str(span_out))
    span_meta_out = out_dir / "span_head_meta.json"
    span_meta_out.write_text(
        json.dumps({
            "version": VERSION,
            "op_vocab": list(model.op_vocab),
            "op_dim": int(model.op_dim),
            "span_hidden": int(model.span_hidden),
            "prior_table": dict(model.prior_table),
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3. Config + tokenizer
    config_out = out_dir / "config.json"
    config_out.write_text(json.dumps(_build_config(model.backbone.config, args), indent=2) + "\n", encoding="utf-8")
    tok_out = out_dir / "tokenizer.json"
    shutil.copyfile(hf_snap / "tokenizer.json", tok_out)

    # 4. Reload quantized student.safetensors (exact exported weights) before fitting fusion & parity oracle.
    from safetensors.torch import load_file as load_safetensors
    orig_device = next(model.parameters()).device
    orig_dtype = next(model.parameters()).dtype
    q_state = load_safetensors(str(student_out), device="cpu")
    q_model_cpu = MultiTaskStudentV32(
        backbone=NomicBertModel(model.backbone.config),
        op_vocab=model.op_vocab,
        op_dim=model.op_dim,
        span_hidden=model.span_hidden,
        prior_table=model.prior_table,
    )
    missing_q, unexpected_q = q_model_cpu.load_state_dict(q_state, strict=False)
    if unexpected_q:
        raise RuntimeError(f"unexpected keys reloading student.safetensors: {unexpected_q}")
    bad_missing = [k for k in missing_q if k.startswith(("backbone.", "head."))]
    if bad_missing:
        raise RuntimeError(f"missing Head-A keys reloading student.safetensors: {bad_missing}")

    pad_id = int(tok.pad_token_id or 0)
    fp16_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    q_eval = q_model_cpu.to(device=fp16_dev, dtype=target_dtype).eval()

    if locked_fusion_bundle is not None:
        fusion_bundle = dict(locked_fusion_bundle)
        tree_max_diff = 0.0
    else:
        z_all = _score_head_a_items(q_eval, fusion_encoded, fp16_dev, args.dtype, args.batch, pad_id, args.max_len)
        cascade_cfg = None
        if args.cascade_config and Path(args.cascade_config).is_file():
            cascade_cfg = json.loads(Path(args.cascade_config).read_text(encoding="utf-8"))
        fusion_bundle, _xgb_model, _, tree_max_diff = _fit_fusion_bundle(
            fusion_rows, z_all, fusion_weights, cascade_cfg=cascade_cfg, smoke=smoke
        )
    fusion_out = out_dir / "fusion_compact.json"
    fusion_out.write_text(json.dumps(fusion_bundle, separators=(",", ":")), encoding="utf-8")

    if locked_cascade_cfg is not None:
        (out_dir / "v32_cascade_config.json").write_text(
            json.dumps(locked_cascade_cfg, indent=2) + "\n", encoding="utf-8"
        )

    # 5. Manifest (SHA-256 digests of the 4 core runtime artifacts)
    manifest_files = {}
    for p in (student_out, fusion_out, tok_out, config_out):
        manifest_files[p.name] = {"sha256": es.sha256_file(p), "bytes": p.stat().st_size}
    aux_files = {
        span_out.name: {"sha256": es.sha256_file(span_out), "bytes": span_out.stat().st_size},
        span_meta_out.name: {"sha256": es.sha256_file(span_meta_out), "bytes": span_meta_out.stat().st_size},
    }
    manifest = {
        "version": VERSION,
        "license": "MIT",
        "dtype": str(args.dtype),
        "tensor_count": len(head_a),
        "pair_order": PAIR_ORDER,
        "files": manifest_files,
        "aux_files": aux_files,
    }
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 6. Parity fixture against the reloaded student.safetensors weights (separating cast rounding from runtime).
    parity_idxs = _select_parity_rows(fusion_rows, fusion_encoded, per_lang=2 if smoke else 8, max_total=8 if smoke else 32)
    parity_items = [fusion_encoded[i] for i in parity_idxs]

    q_fp16_scores = _score_head_a_items(q_eval, parity_items, fp16_dev, "fp16", 4, pad_id, args.max_len)
    q_cpu_fp32 = q_model_cpu.to(device=torch.device("cpu"), dtype=torch.float32).eval()
    z_fp32 = _score_head_a_items(q_cpu_fp32, parity_items, torch.device("cpu"), "fp32", 4, pad_id, args.max_len)
    z_fp16 = q_fp16_scores

    model.to(device=orig_device, dtype=orig_dtype)

    parity_entries = []
    for k, idx in enumerate(parity_idxs):
        row = fusion_rows[idx]
        enc = fusion_encoded[idx]
        x_row = [float(z_fp32[k])] + v2_features.v32_clean_vector(row["record"]).tolist()
        p_cal = es.eval_fusion_calibrated(fusion_bundle, x_row, row["language"])
        parity_entries.append({
            "id": str(row["id"]),
            "language": str(row["language"]),
            "token_len": int(enc["length"]),
            "record": row["record"],
            "first": enc["first"],
            "second": enc["second"],
            "input_ids": [int(v) for v in enc["input_ids"]],
            "token_type_ids": [int(v) for v in enc["token_type_ids"]],
            "position_ids": [int(v) for v in enc["position_ids"]],
            "z_student_fp32": float(z_fp32[k]),
            "z_student_fp16": float(z_fp16[k]),
            "p_fusion_calibrated": float(p_cal),
            "tier": es.tier_for(fusion_bundle, row["language"], p_cal),
        })
    parity_out = out_dir / "student_v32_parity.json"
    parity_out.write_text(json.dumps(parity_entries, indent=2) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "version": VERSION,
        "dtype": str(args.dtype),
        "tensor_count": len(head_a),
        "trees": len(fusion_bundle["models"][0]["trees"]),
        "feature_count": len(fusion_bundle["feature_names"]),
        "compact_vs_xgb_max_diff": float(tree_max_diff),
        "parity_rows": len(parity_entries),
        "parity_out": str(parity_out),
        "fp32_vs_fp16_max_diff": float(np.max(np.abs(z_fp32 - z_fp16))) if len(parity_entries) else 0.0,
        "files": manifest_files,
        "aux_files": aux_files,
    }


def _train_loop(
    model: MultiTaskStudentV32,
    tok,
    train_rows: list[dict[str, Any]],
    encoded_rows: list[dict[str, Any]],
    row_weights: np.ndarray,
    args,
    device: torch.device,
    z_teacher: np.ndarray | None = None,
    twins: list[dict[str, Any]] | None = None,
    twin_enc_by_id: dict[str, dict[str, Any]] | None = None,
    site_dataset: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(
        build_multitask_param_groups(model, lr=args.lr, llrd=args.llrd, head_lr=args.head_lr),
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )
    pad_id = int(tok.pad_token_id or 0)
    pad_mult = _pad_multiple(device)
    enc_by_id = {str(r["id"]): e for r, e in zip(train_rows, encoded_rows)}
    valid_twins = [
        t for t in (twins or [])
        if str(t.get("parent_id")) in enc_by_id and str(t.get("id")) in (twin_enc_by_id or {})
    ]
    twins_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in valid_twins:
        t_lang = str(t.get("language") or "unknown").lower()
        twins_by_lang[t_lang].append(t)
    twin_langs = sorted(twins_by_lang)
    twin_cursors = {l: 0 for l in twin_langs}
    twin_lang_idx = 0
    rng = np.random.default_rng(int(args.seed))
    for l in twin_langs:
        rng.shuffle(twins_by_lang[l])
    site_list = list(site_dataset or [])
    y_all = np.asarray([int(r["y"]) for r in train_rows], dtype=np.float32)

    lengths = [int(e["length"]) for e in encoded_rows]
    sampler = LengthBucketBatchSampler(lengths, batch_size=max(1, int(args.batch)), seed=args.seed, shuffle=True)

    model.train()
    global_step = 0
    loss_a_hist: list[float] = []
    loss_c_hist: list[float] = []
    loss_b_hist: list[float] = []
    site_cursor = 0
    max_steps = int(args.max_steps)
    log_every = max(1, int(getattr(args, "log_every", 25)))

    for epoch in range(max(1, int(args.epochs))):
        sampler.set_epoch(epoch)
        for batch_idxs in sampler:
            if max_steps > 0 and global_step >= max_steps:
                break
            idxs = np.asarray(batch_idxs, dtype=int)
            enc = _collate_items([encoded_rows[i] for i in idxs], pad_id, pad_mult, args.max_len, device)
            yb = torch.tensor(y_all[idxs], dtype=torch.float32, device=device)
            wb = torch.tensor(row_weights[idxs], dtype=torch.float32, device=device)

            optimizer.zero_grad()
            with _autocast(device, args.dtype, for_train=True):
                hidden = model.encode_hidden(**enc)
            z = model.score_head_a(hidden)

            if z_teacher is not None:
                zt = torch.tensor(z_teacher[idxs], dtype=torch.float32, device=device)
                loss_a = dc.kd_loss(z, zt, yb, alpha_kd=args.alpha_kd, sample_weight=wb)
            else:
                bce_per = torch.nn.functional.binary_cross_entropy_with_logits(z, yb, reduction="none")
                loss_a = (bce_per * wb).sum() / wb.sum().clamp_min(1e-6)

            total_loss = loss_a
            loss_c_val = 0.0
            if twin_langs and args.margin_weight > 0.0:
                lang_pick = twin_langs[twin_lang_idx % len(twin_langs)]
                twin_lang_idx += 1
                pool_l = twins_by_lang[lang_pick]
                cur_l = twin_cursors[lang_pick]
                if cur_l >= len(pool_l):
                    rng.shuffle(pool_l)
                    cur_l = 0
                twin = pool_l[cur_l]
                twin_cursors[lang_pick] = cur_l + 1
                pair_items = [enc_by_id[str(twin["parent_id"])], twin_enc_by_id[str(twin["id"])]]
                pair_enc = _collate_items(pair_items, pad_id, pad_mult, args.max_len, device)
                with _autocast(device, args.dtype, for_train=True):
                    z_pair = model(**pair_enc)
                loss_c = contrastive_loss.pairwise_margin_loss(z_pair[1:2], z_pair[0:1], margin=1.0)
                total_loss = total_loss + float(args.margin_weight) * loss_c
                loss_c_val = float(loss_c.detach())

            loss_b_val = 0.0
            if site_list and args.site_weight > 0.0:
                site_row = site_list[site_cursor % len(site_list)]
                site_cursor += 1
                s_enc = _collate_items([site_row], pad_id, pad_mult, args.max_len, device)
                with _autocast(device, args.dtype, for_train=True):
                    s_hidden = model.encode_hidden(**s_enc)
                spans = [
                    (0, s["tok_start"], s["tok_end"], s["op"], site_row["language"])
                    for s in site_row["sites"]
                ]
                s_logits = model.score_spans(s_hidden, spans)
                s_labels = torch.tensor([s["y"] for s in site_row["sites"]], dtype=torch.float32, device=device)
                loss_b = sh.within_sut_pair_loss(s_logits, s_labels, [len(site_row["sites"])])
                total_loss = total_loss + float(args.site_weight) * loss_b
                loss_b_val = float(loss_b.detach())

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_a_hist.append(float(loss_a.detach()))
            loss_c_hist.append(loss_c_val)
            loss_b_hist.append(loss_b_val)
            global_step += 1
            if global_step == 1 or global_step % log_every == 0:
                print(
                    f"epoch={epoch} step={global_step} loss_a={loss_a_hist[-1]:.5f} "
                    f"loss_c={loss_c_val:.5f} loss_b={loss_b_val:.5f}",
                    flush=True,
                )
        if max_steps > 0 and global_step >= max_steps:
            break

    return {
        "steps": global_step,
        "loss_a_mean": float(np.mean(loss_a_hist)) if loss_a_hist else 0.0,
        "loss_c_mean": float(np.mean(loss_c_hist)) if loss_c_hist else 0.0,
        "loss_b_mean": float(np.mean(loss_b_hist)) if loss_b_hist else 0.0,
    }


def _select_smoke_subset(rows: list[dict[str, Any]], max_rows: int = 8) -> list[dict[str, Any]]:
    pos = [r for r in rows if int(r["y"]) == 1]
    neg = [r for r in rows if int(r["y"]) == 0]
    chosen: list[dict[str, Any]] = []
    half = max(1, max_rows // 2)
    chosen.extend(pos[:half])
    chosen.extend(neg[:half])
    for r in rows:
        if len(chosen) >= max_rows:
            break
        if r not in chosen:
            chosen.append(r)
    return chosen


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("train", "oof", "distill", "smoke"), default="train")
    ap.add_argument("--stage1-pool", required=True)
    ap.add_argument("--twins", default=None)
    ap.add_argument("--site-pool", default=None)
    ap.add_argument("--teacher-oof", default=None)
    ap.add_argument("--direct-oof", default=None)
    ap.add_argument("--locked-fusion", default=None)
    ap.add_argument("--locked-cascade-config", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hf-snapshot", default=None)
    ap.add_argument("--cascade-config", default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=2e-4)
    ap.add_argument("--llrd", type=float, default=0.85)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--test-cap", type=int, default=768)
    ap.add_argument("--sut-anchor", type=int, default=768)
    ap.add_argument("--alpha-kd", type=float, default=0.7)
    ap.add_argument("--margin-weight", type=float, default=0.25)
    ap.add_argument("--site-weight", type=float, default=0.5)
    ap.add_argument("--canary-frac", type=float, default=0.2)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--full-pool", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    is_smoke = bool(args.smoke) or args.mode == "smoke"
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    hillclimb.block_holdout(args.stage1_pool)
    if args.twins:
        hillclimb.block_holdout(args.twins)
    if args.site_pool:
        hillclimb.block_holdout(args.site_pool)
    if args.teacher_oof:
        hillclimb.block_holdout(args.teacher_oof)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    hf_snap = es.resolve_hf_snapshot(args.hf_snapshot)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(hf_snap), trust_remote_code=False)

    def _load_stage1_binary(path: str | Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                y_val = raw.get("y")
                if y_val is None:
                    label = str(raw.get("label") or "").strip().upper()
                    if label == "DEFECT":
                        y_val = 1
                    elif label == "OK":
                        y_val = 0
                    else:
                        continue
                rec = raw.get("record") if isinstance(raw.get("record"), dict) else raw
                rid = str(raw.get("id") or rec.get("id") or rec.get("test_selector") or len(out))
                repo = str(raw.get("repo_id") or rec.get("repo_id") or "")
                lang = str(raw.get("language") or rec.get("language") or "").lower()
                out.append({
                    "id": rid,
                    "repo_id": repo,
                    "language": lang,
                    "fold": raw.get("fold"),
                    "slice": str(raw.get("slice") or "v32_compiled"),
                    "y": int(y_val),
                    "record": rec,
                })
        return out

    all_rows = _load_stage1_binary(args.stage1_pool)
    if args.mode == "oof":
        import train_gbdt_v32 as tg
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in all_rows:
            r["lang_norm"] = str(r["language"]).lower()
        folds, n_folds = tg._assign_stage1_folds(all_rows, max_folds=int(args.n_folds), seed=int(args.seed))
        bb_cfg = NomicBertConfig.from_pretrained(hf_snap)
        max_pos = int(bb_cfg.n_positions)
        encoded_all = _encode_dataset(tok, all_rows, args.max_len, args.test_cap, args.sut_anchor, max_pos)
        raw_twins = _load_jsonl(args.twins) if args.twins else []
        oof_path = out_dir / "z_student_oof.json"
        z_oof = np.full(len(all_rows), np.nan, dtype=np.float32)
        completed_folds: set[int] = set()
        if oof_path.is_file():
            prev = json.loads(oof_path.read_text(encoding="utf-8"))
            if prev.get("ids") == [r["id"] for r in all_rows] and len(prev.get("z_oof", [])) == len(all_rows):
                z_prev = np.asarray(prev["z_oof"], dtype=np.float32)
                for k in prev.get("completed_folds") or []:
                    m = folds == int(k)
                    if m.any() and np.all(np.isfinite(z_prev[m])):
                        z_oof[m] = z_prev[m]
                        completed_folds.add(int(k))
                print(f"[oof] resumed completed_folds={sorted(completed_folds)}", flush=True)

        pad_id = int(tok.pad_token_id or 0)
        for k in range(n_folds):
            if k in completed_folds:
                print(f"[oof] fold {k}/{n_folds} already complete, skipping", flush=True)
                continue
            tr_idx = np.where(folds != k)[0]
            va_idx = np.where(folds == k)[0]
            tr_rows = [all_rows[i] for i in tr_idx]
            va_rows = [all_rows[i] for i in va_idx]
            dc.assert_disjoint_canary(tr_rows, va_rows)
            tr_enc = [encoded_all[i] for i in tr_idx]
            va_enc = [encoded_all[i] for i in va_idx]
            tr_w = tc.training_row_weights(tr_rows, repo_balanced_weight=True, lang_balanced_weight=True).astype(np.float32)
            tr_twins = dc.select_climb_only_twins(tr_rows, raw_twins, canary_rows=va_rows) if raw_twins else []
            tr_twin_enc = _encode_twins(tok, tr_twins, args.max_len, args.test_cap, args.sut_anchor, max_pos) if tr_twins else {}
            print(f"[oof] fold {k}/{n_folds} train={len(tr_rows)} val={len(va_rows)} twins={len(tr_twins)}", flush=True)

            torch.manual_seed(int(args.seed) + k)
            backbone = NomicBertModel.from_pretrained(hf_snap, dtype=None, device=device, log_backend=False)
            model = MultiTaskStudentV32(backbone=backbone, op_vocab=OP_VOCAB, op_dim=OP_EMB_DIM, span_hidden=SPAN_HIDDEN).to(device)
            import time as _time
            t0_f = _time.perf_counter()
            stats_f = _train_loop(
                model=model, tok=tok, train_rows=tr_rows, encoded_rows=tr_enc, row_weights=tr_w,
                args=args, device=device, z_teacher=None, twins=tr_twins, twin_enc_by_id=tr_twin_enc, site_dataset=[],
            )
            model.eval()
            z_va = _score_head_a_items(model, va_enc, device, args.dtype, max(8, args.batch), pad_id, args.max_len)
            z_oof[va_idx] = z_va
            completed_folds.add(k)
            oof_path.write_text(
                json.dumps({
                    "ids": [r["id"] for r in all_rows],
                    "repo_ids": [r["repo_id"] for r in all_rows],
                    "languages": [r["lang_norm"] for r in all_rows],
                    "slices": [r["slice"] for r in all_rows],
                    "folds": [int(f) for f in folds],
                    "y": [int(r["y"]) for r in all_rows],
                    "completed_folds": sorted(completed_folds),
                    "z_oof": [float(v) if np.isfinite(v) else None for v in z_oof],
                    "z_student_oof": [float(v) if np.isfinite(v) else None for v in z_oof],
                }, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            elapsed_f = _time.perf_counter() - t0_f
            y_va = np.asarray([int(r["y"]) for r in va_rows], dtype=int)
            m_va = _binary_metrics_dict(y_va, np.array([es._sigmoid(float(v)) for v in z_va]))
            print(f"[oof] fold {k}/{n_folds} done in {elapsed_f:.1f}s stats={stats_f} val_z={m_va}", flush=True)
            del model, backbone
            if device.type == "cuda":
                torch.cuda.empty_cache()

        assert np.all(np.isfinite(z_oof)), "incomplete z_student_oof after OOF loop"
        direct_oof_p = None
        if args.direct_oof and Path(args.direct_oof).is_file():
            d_doc = json.loads(Path(args.direct_oof).read_text(encoding="utf-8"))
            d_map = dict(zip(d_doc["ids"], d_doc["oof_p_cal"]))
            direct_oof_p = np.asarray([float(d_map[str(r["id"])]) for r in all_rows], dtype=np.float64)

        fusion_bundle, oof_p_raw, oof_p_cal, cascade_cfg, fusion_report = _fit_oof_fusion_bundle(
            rows=all_rows, z_student_oof=z_oof, folds=folds, n_folds=n_folds,
            direct_oof_p=direct_oof_p, seed=int(args.seed), smoke=is_smoke,
        )
        (out_dir / "fusion_compact.json").write_text(json.dumps(fusion_bundle, separators=(",", ":")), encoding="utf-8")
        (out_dir / "v32_cascade_config.json").write_text(json.dumps(cascade_cfg, indent=2) + "\n", encoding="utf-8")
        (out_dir / "oof_fusion_preds.json").write_text(
            json.dumps({
                "ids": [r["id"] for r in all_rows],
                "languages": [r["lang_norm"] for r in all_rows],
                "folds": [int(f) for f in folds],
                "y": [int(r["y"]) for r in all_rows],
                "z_student_oof": [float(v) for v in z_oof],
                "oof_p_raw": [float(v) for v in oof_p_raw],
                "oof_p_cal": [float(v) for v in oof_p_cal],
            }, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        (out_dir / "oof_fusion_report.json").write_text(json.dumps(fusion_report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(fusion_report, indent=2), flush=True)
        return 0

    if is_smoke:
        train_rows = _select_smoke_subset(all_rows, max_rows=8)
        canary_rows: list[dict[str, Any]] = []
        args.epochs = 1
        args.max_steps = min(args.max_steps, 2) if args.max_steps > 0 else 2
        args.batch = min(args.batch, 2)
    elif args.full_pool:
        train_rows = list(all_rows)
        canary_rows = []
    else:
        climb_mask, canary_mask = hillclimb.partition(all_rows, canary_frac=args.canary_frac, seed=args.seed)
        train_rows = [r for r, keep in zip(all_rows, climb_mask) if keep]
        canary_rows = [r for r, is_c in zip(all_rows, canary_mask) if is_c]
        dc.assert_disjoint_canary(train_rows, canary_rows)

    bb_cfg = NomicBertConfig.from_pretrained(hf_snap)
    max_pos = int(bb_cfg.n_positions)
    encoded_rows = _encode_dataset(tok, train_rows, args.max_len, args.test_cap, args.sut_anchor, max_pos)
    row_weights = tc.training_row_weights(
        train_rows, repo_balanced_weight=True, lang_balanced_weight=True
    ).astype(np.float32)

    z_teacher: np.ndarray | None = None
    if args.mode == "distill":
        if not args.teacher_oof:
            raise SystemExit("--mode distill requires --teacher-oof")
        oof_map = dc.load_teacher_oof(args.teacher_oof)
        missing = [str(r["id"]) for r in train_rows if str(r["id"]) not in oof_map]
        if missing:
            raise SystemExit(f"teacher-oof missing {len(missing)} training IDs (first: {missing[:3]})")
        z_teacher = np.asarray([oof_map[str(r["id"])] for r in train_rows], dtype=np.float32)

    twins_kept: list[dict[str, Any]] = []
    twin_enc_by_id: dict[str, dict[str, Any]] = {}
    if args.twins:
        raw_twins = _load_jsonl(args.twins)
        twins_kept = dc.select_climb_only_twins(train_rows, raw_twins, canary_rows=canary_rows)
        if is_smoke:
            twins_kept = twins_kept[:2]
        twin_enc_by_id = _encode_twins(tok, twins_kept, args.max_len, args.test_cap, args.sut_anchor, max_pos)

    site_dataset: list[dict[str, Any]] = []
    site_stats: dict[str, Any] = {}
    if args.site_pool:
        raw_sites = _load_jsonl(args.site_pool)
        train_repos = {str(r["repo_id"]).lower() for r in train_rows}
        # Include MIXED (y=None) rows strictly from train_repos for full SUT-level Head-B matching (never canary_repos).
        all_raw_stage1 = _load_jsonl(args.stage1_pool)
        site_match_rows = [
            {
                "id": str(raw.get("id") or (raw.get("record") or {}).get("id") or ""),
                "test_id": str(raw.get("test_id") or (raw.get("record") or {}).get("test_id") or ""),
                "repo_id": str(raw.get("repo_id") or (raw.get("record") or {}).get("repo_id") or ""),
                "language": str(raw.get("language") or (raw.get("record") or {}).get("language") or "").lower(),
                "record": raw.get("record") if isinstance(raw.get("record"), dict) else raw,
            }
            for raw in all_raw_stage1
            if str(raw.get("repo_id") or (raw.get("record") or {}).get("repo_id") or "").lower() in train_repos
        ]
        site_dataset = _build_site_dataset(
            tok,
            raw_sites,
            site_match_rows,
            args.max_len,
            args.test_cap,
            args.sut_anchor,
            max_pos,
            smoke=is_smoke,
            stats_out=site_stats,
        )
        print(
            f"[site-join] matched_sites={site_stats.get('matched_sites_total', 0)} "
            f"by_lang={site_stats.get('matched_sites_by_lang', {})} "
            f"matched_groups={site_stats.get('matched_groups', 0)} "
            f"mixed_groups={site_stats.get('mixed_groups', 0)}",
            flush=True,
        )
        if not is_smoke and site_stats.get("matched_sites_total", 0) < 3000:
            raise SystemExit(
                f"Head-B site join too low: matched_sites_total={site_stats.get('matched_sites_total', 0)} < 3000"
            )
        if is_smoke:
            site_dataset = site_dataset[:2]
    elif is_smoke:
        site_dataset = _make_smoke_site_dataset(encoded_rows, train_rows)[:2]

    prior_table = compute_lang_op_priors(site_dataset)
    backbone = NomicBertModel.from_pretrained(hf_snap, dtype=None, device=device, log_backend=False)
    model = MultiTaskStudentV32(
        backbone=backbone,
        op_vocab=OP_VOCAB,
        op_dim=OP_EMB_DIM,
        span_hidden=SPAN_HIDDEN,
        prior_table=prior_table,
    ).to(device)

    train_stats = _train_loop(
        model=model,
        tok=tok,
        train_rows=train_rows,
        encoded_rows=encoded_rows,
        row_weights=row_weights,
        args=args,
        device=device,
        z_teacher=z_teacher,
        twins=twins_kept,
        twin_enc_by_id=twin_enc_by_id,
        site_dataset=site_dataset,
    )

    locked_fusion = json.loads(Path(args.locked_fusion).read_text(encoding="utf-8")) if args.locked_fusion else None
    locked_cascade = json.loads(Path(args.locked_cascade_config).read_text(encoding="utf-8")) if args.locked_cascade_config else None
    out_dir = Path(args.out_dir)
    export_summary = export_v32_bundle(
        model=model,
        tok=tok,
        hf_snap=hf_snap,
        out_dir=out_dir,
        args=args,
        fusion_rows=train_rows,
        fusion_encoded=encoded_rows,
        fusion_weights=row_weights,
        device=device,
        smoke=is_smoke,
        locked_fusion_bundle=locked_fusion,
        locked_cascade_cfg=locked_cascade,
    )
    lang_counts = dict(Counter(str(r.get("language") or "unknown").lower() for r in train_rows))
    summary = {
        "mode": "smoke" if is_smoke else args.mode,
        "train_rows": len(train_rows),
        "canary_rows": len(canary_rows),
        "twins_used": len(twins_kept),
        "site_rows_used": len(site_dataset),
        "site_join_stats": site_stats,
        "languages": lang_counts,
        "train": train_stats,
        "export": export_summary,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
