#!/usr/bin/env python3
"""WITNESS + PIE site-survival GBDT ranker with compact native bundle export.

Trains a shallow XGBoost ranker on mutation-site features (before/after WITNESS
deltas, local block context, and PIE infection/propagation proxies) using
repo-disjoint 5-fold CV on reached-scope sites.  Exports trees in the compact
JSON layout consumed by src/native_xgb.rs.

usage: site_gbdt.py --mode train --site-pool SITES.jsonl --pool POOL.jsonl --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent / "v2"
for _p in (str(HERE), str(V2_DIR), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hillclimb  # noqa: E402
from site_head import (  # noqa: E402
    aggregate_metrics,
    assign_repo_folds,
    canonical_op,
    ranking_metrics,
    xmt_priority,
)

SITE_GBDT_FEATURE_NAMES: tuple[str, ...] = (
    "op_boundary_relax",
    "op_polarity_flip",
    "op_arith_op",
    "op_return_value_replace",
    "op_bool_const",
    "op_delete_stmt",
    "op_literal_other",
    "before_token_count",
    "after_token_count",
    "token_delta",
    "abs_token_delta",
    "before_after_jaccard",
    "xmt_priority_tier",
    "nesting_level",
    "conditional_block_loc",
    "conditional_block_count",
    "occurring_count",
    "rel_line_pos",
    "in_return_stmt",
    "mut_literal_in_test",
    "mut_literal_overlap_ratio",
    "mut_ident_in_test_asserts",
    "test_has_boundary_inputs",
    "mut_feeds_observed_field",
    "mut_feeds_unobserved_field",
    "sut_field_obs_ratio",
    "has_sut_return_fields",
    "sut_ret_value_assert_count",
    "sut_ret_smoke_assert_count",
    "mock_verify_only_oracle",
    "mock_passthrough_ratio",
    "guarded_or_unawaited_assert_count",
    "delegated_helper_assert_count",
)

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|==|!=|<=|>=|&&|\|\||[^\s]")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUM_LIT_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
_STR_LIT_RE = re.compile(r"\"[^\"\n]*\"|'[^'\n]*'")
_BOOL_RE = re.compile(r"\b(?:true|false|True|False)\b")
_RETURN_RE = re.compile(r"\breturn\b")
_BOUNDARY_OPS = frozenset({">=", ">", "<=", "<"})
_POLARITY_OPS = frozenset({"==", "!=", "&&", "||", "and", "or", "!", "not"})
_ARITH_OPS = frozenset({"+", "-", "*", "/", "%"})
_HEADER_RE = re.compile(r"^(if|elif|else\s+if|else|for|while|match|case|switch)\b")
_ASSERT_RE = re.compile(r"assert|expect|should", re.IGNORECASE)
_KEYWORDS = frozenset(
    """
    false true none null undefined nil and or not in is if elif else for while do
    match case switch default break continue return yield pass raise try except finally
    with as def class lambda import from global nonlocal async await delete new typeof
    instanceof this super function var let const void static public private protected
    internal struct enum trait impl use mod fn mut pub self crate type where ref move
    unsafe where bool byte char decimal double float int long short string object
    foreach using namespace lock checked unchecked sealed override virtual abstract
    assert
    """.split()
)


def _finite(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0


def _num(v: Any) -> float:
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if v is None:
        return 0.0
    return _finite(v)


def _sut_code_of(rec: dict[str, Any] | None) -> str:
    rec = rec or {}
    for entry in rec.get("resolved_sut") or []:
        if isinstance(entry, dict) and isinstance(entry.get("code"), str) and entry["code"]:
            return entry["code"]
    return ""


def recover_before_text(site: dict[str, Any], sut_code: str | None) -> tuple[str, str]:
    """Recover the original (before) AST text, returning (text, source)."""
    before = site.get("before")
    if isinstance(before, str) and before.strip():
        return before, "log"
    code = sut_code if isinstance(sut_code, str) else ""
    if code:
        span = site.get("mut_char_span")
        if isinstance(span, list | tuple) and len(span) == 2:
            try:
                s, e = int(span[0]), int(span[1])
                if 0 <= s < e <= len(code):
                    return code[s:e], "char_span"
            except (TypeError, ValueError):
                pass
        rel = site.get("mut_rel_line")
        lines = code.splitlines()
        try:
            idx = int(rel)
        except (TypeError, ValueError):
            idx = None
        if idx is not None and 0 <= idx < len(lines):
            return lines[idx].strip(), "rel_line"
    return "", "empty"


def _ops_set(tokens: list[str], vocab: frozenset[str]) -> set[str]:
    return {t for t in tokens if t in vocab}


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text or "")


def _literals(text: str) -> list[str]:
    return _NUM_LIT_RE.findall(text or "") + _STR_LIT_RE.findall(text or "")


def _indent_cols(line: str) -> int:
    expanded = line.expandtabs(4)
    return len(expanded) - len(expanded.lstrip(" "))


def _is_header_line(line: str) -> bool:
    stripped = line.strip().lstrip("}").strip()
    if not _HEADER_RE.match(stripped):
        return False
    return any(ch in stripped for ch in (":", "(", "{"))


def _is_code_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and s.strip("{}").strip() != ""


def _is_python(language: str, sut_code: str) -> bool:
    lang = (language or "").lower()
    if "python" in lang or lang in ("py", "py3"):
        return True
    if not lang:
        return "{" not in sut_code
    return False


def _py_block_range(lines: list[str], indents: list[int], h: int) -> tuple[int, int]:
    base = indents[h]
    last = h
    for j in range(h + 1, len(lines)):
        if not lines[j].strip():
            continue
        if indents[j] <= base:
            break
        last = j
    return h + 1, last


def _brace_block_range(
    lines: list[str], kept: list[str], starts: list[int], sut_code: str, h: int
) -> tuple[int, int] | None:
    open_pos = -1
    open_line = h
    for j in range(h, min(len(lines), h + 4)):
        seg = kept[j] if j < len(kept) else lines[j]
        idx = seg.find("{")
        if idx >= 0:
            open_pos = starts[j] + idx
            open_line = j
            break
        if ";" in seg:
            return None
    if open_pos < 0:
        return None
    depth = 0
    close_pos = None
    for p in range(open_pos, len(sut_code)):
        ch = sut_code[p]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                close_pos = p
                break
    if close_pos is None:
        close_line = len(lines) - 1
    else:
        close_line = open_line
        for idx, st in enumerate(starts):
            if st <= close_pos:
                close_line = idx
            else:
                break
    return open_line, close_line


def _block_idents(before_text: str, mut_line: str) -> list[str]:
    src = before_text.strip() or mut_line
    ids = [t for t in _IDENT_RE.findall(src) if t.lower() not in _KEYWORDS]
    return list(dict.fromkeys(ids))


def _count_occurrences(lines_slice: list[str], idents: list[str]) -> float:
    if not idents or not lines_slice:
        return 0.0
    text = "\n".join(lines_slice)
    total = 0
    for ident in idents:
        total += len(
            re.findall(
                r"(?<![A-Za-z0-9_])" + re.escape(ident) + r"(?![A-Za-z0-9_])", text
            )
        )
    return float(total)


def _block_context(
    site: dict[str, Any],
    rec: dict[str, Any],
    sut_code: str,
    before_text: str,
    mut_line: str,
) -> dict[str, float]:
    out = {
        "nesting_level": 0.0,
        "conditional_block_loc": 0.0,
        "conditional_block_count": 0.0,
        "occurring_count": 0.0,
        "rel_line_pos": 0.0,
        "in_return_stmt": 0.0,
    }
    lines = sut_code.splitlines() if sut_code and isinstance(sut_code, str) else []
    rel = None
    try:
        cand_rel = int(site.get("mut_rel_line"))
        if 0 <= cand_rel < len(lines):
            rel = cand_rel
    except (TypeError, ValueError):
        rel = None

    ret = bool(_RETURN_RE.search(mut_line) or _RETURN_RE.search(before_text))
    if not ret and rel is not None and mut_line.strip():
        stripped = mut_line.strip()
        first = re.match(r"([A-Za-z_]+)", stripped)
        first_word = first.group(1) if first else ""
        looks_decl = first_word.lower() not in _KEYWORDS and "=" in stripped and "==" not in stripped
        if not _is_header_line(stripped) and not _RETURN_RE.search(stripped) and not looks_decl:
            if _is_python(str(site.get("language") or rec.get("language") or ""), sut_code):
                if rel == len(lines) - 1 or _indent_cols(lines[rel]) > 0:
                    # implicit tail expression: last code line of a def body
                    indents = [_indent_cols(line) for line in lines]
                    last_in_def = True
                    for j in range(rel + 1, len(lines)):
                        if not lines[j].strip():
                            continue
                        if indents[j] > indents[rel]:
                            last_in_def = False
                            break
                    if last_in_def and any(
                        re.match(r"^\s*def\b", lines[j]) and indents[j] < indents[rel]
                        for j in range(0, rel)
                    ):
                        ret = True
            else:
                nxt = next((lines[j].strip() for j in range(rel + 1, len(lines)) if lines[j].strip()), "")
                if nxt.startswith("}") and not stripped.endswith((";", "{", "}")):
                    ret = True
    out["in_return_stmt"] = 1.0 if ret else 0.0

    if rel is None or not lines:
        return out

    out["rel_line_pos"] = float(min(1.0, max(0.0, rel / max(1, len(lines)))))
    language = str(site.get("language") or rec.get("language") or "")

    if _is_python(language, sut_code):
        indents = [_indent_cols(line) for line in lines]
        out["nesting_level"] = float(indents[rel] // 4)
        headers = [
            i
            for i in range(len(lines))
            if lines[i].strip().endswith(":") and _is_header_line(lines[i])
        ]
        chosen = None
        if rel in headers:
            chosen = rel
        else:
            for h in reversed(headers):
                if h >= rel or indents[h] >= indents[rel]:
                    continue
                start, end = _py_block_range(lines, indents, h)
                if start <= rel <= end:
                    chosen = h
                    break
        if chosen is not None:
            start, end = _py_block_range(lines, indents, chosen)
            body = [j for j in range(start, end + 1) if lines[j].strip()]
            out["conditional_block_loc"] = float(len(body))
            out["conditional_block_count"] = float(
                sum(1 for j in body if _is_header_line(lines[j]))
            )
            downstream = [lines[j] for j in body if j > rel]
            out["occurring_count"] = _count_occurrences(
                downstream, _block_idents(before_text, mut_line)
            )
        return out

    # Brace-aware context.
    kept = sut_code.splitlines(keepends=True)
    starts = []
    pos = 0
    for kline in kept:
        starts.append(pos)
        pos += len(kline)
    while len(starts) < len(lines):
        starts.append(pos)
        pos += len(lines[len(starts) - 1]) + 1
    depths = []
    depth = 0
    for line in lines:
        clean = re.sub(r"\"[^\"\n]*\"|'[^'\n]*'", "", line)
        depths.append(depth)
        depth += clean.count("{") - clean.count("}")
    out["nesting_level"] = float(depths[rel]) if rel < len(depths) else 0.0

    chosen_h = None
    block = None
    header_candidates = [rel] + list(range(rel - 1, -1, -1))
    for h in header_candidates:
        if not _is_header_line(lines[h]):
            continue
        rng = _brace_block_range(lines, kept, starts, sut_code, h)
        if rng is None:
            continue
        open_line, close_line = rng
        if h == rel or (open_line <= rel <= close_line):
            chosen_h = h
            block = (open_line, close_line)
            break
    if chosen_h is not None and block is not None:
        open_line, close_line = block
        body = [
            j
            for j in range(open_line + 1, close_line)
            if _is_code_line(lines[j])
        ]
        out["conditional_block_loc"] = float(len(body))
        out["conditional_block_count"] = float(
            sum(1 for j in body if _is_header_line(lines[j]))
        )
        downstream = [lines[j] for j in body if j > rel]
        out["occurring_count"] = _count_occurrences(
            downstream, _block_idents(before_text, mut_line)
        )
    return out


def _literal_in_test(lit: str, test_text: str) -> bool:
    if lit and lit[0] in ("\"", "'") and len(lit) >= 2:
        inner = lit[1:-1]
        if lit in test_text:
            return True
        return bool(inner) and inner in test_text
    return bool(
        re.search(r"(?<![\w.])" + re.escape(lit) + r"(?![\w.])", test_text)
    )


def _has_boundary_inputs(test_text: str) -> bool:
    patterns = (
        r"(?<![\w.])0(?![\w.])",
        r"(?<![\w.])1(?![\w.])",
        r"(?<![\w.])-1(?![\w.])",
        r"\"\"",
        r"''",
        r"\[\s*\]",
        r"\{\s*\}",
        r"\bnull\b",
        r"\bNone\b",
        r"\bnil\b",
        r"\bundefined\b",
    )
    return any(re.search(p, test_text) for p in patterns)


def _field_set(raw: Any) -> set[str]:
    if isinstance(raw, dict):
        return {str(k) for k in raw.keys() if str(k).strip()}
    if isinstance(raw, list | tuple | set):
        return {str(x) for x in raw if str(x).strip()}
    if isinstance(raw, str) and raw.strip():
        return {raw}
    return set()


def _references_any(text: str, fields: set[str]) -> bool:
    for f in fields:
        if re.search(r"(?<![A-Za-z0-9_])" + re.escape(f) + r"(?![A-Za-z0-9_])", text):
            return True
    return False


def extract_site_features(
    site: dict[str, Any], rec: dict[str, Any], sut_code: str | None = None
) -> dict[str, float]:
    """Deterministic WITNESS + PIE feature extractor; every value is a finite float."""
    rec = rec or {}
    if sut_code is None:
        sut_code = _sut_code_of(rec)
    before_text, _source = recover_before_text(site, sut_code)
    after_text = str(site.get("after") or "")
    op = site.get("op")
    canon = canonical_op(op)

    lines = sut_code.splitlines() if sut_code else []
    mut_line = ""
    if lines:
        try:
            rel_idx = int(site.get("mut_rel_line"))
            if 0 <= rel_idx < len(lines):
                mut_line = lines[rel_idx]
        except (TypeError, ValueError):
            mut_line = ""

    tok_b = _tokens(before_text)
    tok_a = _tokens(after_text)
    set_b, set_a = set(tok_b), set(tok_a)
    union = set_b | set_a
    jaccard = 1.0 if not union else len(set_b & set_a) / len(union)

    bnd_b, bnd_a = _ops_set(tok_b, _BOUNDARY_OPS), _ops_set(tok_a, _BOUNDARY_OPS)
    pol_b, pol_a = _ops_set(tok_b, _POLARITY_OPS), _ops_set(tok_a, _POLARITY_OPS)
    ari_b, ari_a = _ops_set(tok_b, _ARITH_OPS), _ops_set(tok_a, _ARITH_OPS)
    bool_b, bool_a = set(_BOOL_RE.findall(before_text)), set(_BOOL_RE.findall(after_text))
    lit_b, lit_a = set(_literals(before_text)), set(_literals(after_text))

    op_flags = {
        "op_boundary_relax": 1.0 if bnd_b != bnd_a and (bnd_b or bnd_a) else 0.0,
        "op_polarity_flip": 1.0 if pol_b != pol_a and (pol_b or pol_a) else 0.0,
        "op_arith_op": 1.0 if ari_b != ari_a and (ari_b or ari_a) else 0.0,
        "op_return_value_replace": 1.0
        if canon in ("return", "fnvalue")
        or bool(_RETURN_RE.search(before_text) or _RETURN_RE.search(after_text) or _RETURN_RE.search(mut_line))
        else 0.0,
        "op_bool_const": 1.0 if bool_b != bool_a and (bool_b or bool_a) else 0.0,
        "op_delete_stmt": 1.0
        if canon == "delete"
        or "delete" in str(op or "").lower()
        or (before_text.strip() and not after_text.strip())
        else 0.0,
        "op_literal_other": 1.0 if lit_b != lit_a and (lit_b or lit_a) else 0.0,
    }

    block = _block_context(site, rec, sut_code or "", before_text, mut_line)

    test_text = str(rec.get("test_code_normalized") or "")
    source_text = mut_line + "\n" + before_text
    lits = list(dict.fromkeys(_literals(source_text)))
    hits = sum(1 for lit in lits if _literal_in_test(lit, test_text))
    lit_ratio = (hits / len(lits)) if lits else 0.0
    lit_in_test = 1.0 if hits else 0.0

    idents = list(
        dict.fromkeys(
            t for t in _IDENT_RE.findall(source_text) if t.lower() not in _KEYWORDS
        )
    )
    assert_lines = [
        line for line in test_text.splitlines() if _ASSERT_RE.search(line)
    ]
    assert_text = "\n".join(assert_lines)
    if idents and assert_text:
        present = sum(
            1
            for ident in idents
            if re.search(
                r"(?<![A-Za-z0-9_])" + re.escape(ident) + r"(?![A-Za-z0-9_])", assert_text
            )
        )
        ident_ratio = present / len(idents)
    else:
        ident_ratio = 0.0
    boundary = 1.0 if _has_boundary_inputs(test_text) else 0.0

    ts = rec.get("taint_signals")
    if not isinstance(ts, dict):
        ts = {}
    sut_ret = _field_set(ts.get("sut_return_fields"))
    obs = _field_set(ts.get("observed_return_fields"))
    unobs = sut_ret - obs
    ref_text = source_text + "\n" + str(site.get("lhs") or "")
    feeds_obs = 1.0 if obs and _references_any(ref_text, obs) else 0.0
    feeds_unobs = 1.0 if unobs and _references_any(ref_text, unobs) else 0.0
    sut_ratio = (len(obs & sut_ret) / max(1, len(sut_ret))) if sut_ret else 0.0
    has_sut_ret = 1.0 if sut_ret else 0.0

    feats: dict[str, Any] = {}
    feats.update(op_flags)
    feats.update(
        {
            "before_token_count": float(len(tok_b)),
            "after_token_count": float(len(tok_a)),
            "token_delta": float(len(tok_a) - len(tok_b)),
            "abs_token_delta": float(abs(len(tok_a) - len(tok_b))),
            "before_after_jaccard": jaccard,
            "xmt_priority_tier": float(xmt_priority(op)),
        }
    )
    feats.update(block)
    feats.update(
        {
            "mut_literal_in_test": lit_in_test,
            "mut_literal_overlap_ratio": lit_ratio,
            "mut_ident_in_test_asserts": ident_ratio,
            "test_has_boundary_inputs": boundary,
            "mut_feeds_observed_field": feeds_obs,
            "mut_feeds_unobserved_field": feeds_unobs,
            "sut_field_obs_ratio": sut_ratio,
            "has_sut_return_fields": has_sut_ret,
            "sut_ret_value_assert_count": _num(ts.get("sut_ret_value_assert_count")),
            "sut_ret_smoke_assert_count": _num(ts.get("sut_ret_smoke_assert_count")),
            "mock_verify_only_oracle": _num(ts.get("mock_verify_only_oracle")),
            "mock_passthrough_ratio": _num(ts.get("mock_passthrough_ratio")),
            "guarded_or_unawaited_assert_count": _num(
                ts.get("guarded_or_unawaited_assert_count")
            ),
            "delegated_helper_assert_count": _num(ts.get("delegated_helper_assert_count")),
        }
    )
    return {name: _finite(feats.get(name, 0.0)) for name in SITE_GBDT_FEATURE_NAMES}


def feature_vector(
    site: dict[str, Any], rec: dict[str, Any], sut_code: str | None = None
) -> np.ndarray:
    feats = extract_site_features(site, rec, sut_code)
    return np.asarray([feats[name] for name in SITE_GBDT_FEATURE_NAMES], dtype=np.float64)


def _parse_base_score(raw: Any) -> float:
    if isinstance(raw, int | float):
        return float(raw)
    s = str(raw).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    s = s.strip()
    if "," in s:
        s = s.split(",")[0].strip()
    return float(s)


def _base_margin(base_score: float, objective: str) -> float:
    if "rank" in objective:
        return float(base_score)
    if 0.0 < base_score < 1.0:
        return math.log(base_score / (1.0 - base_score))
    return 0.0


def _feature_index(split: Any, feature_names: list[str]) -> int:
    if isinstance(split, str):
        if split in feature_names:
            return feature_names.index(split)
        if split.startswith("f") and split[1:].lstrip("-").isdigit():
            return int(split[1:])
    return int(split)


def _parse_dump_tree(root: dict[str, Any], feature_names: list[str]) -> dict[str, list]:
    nodes: dict[int, dict[str, Any]] = {}

    def walk(node: dict[str, Any]) -> None:
        nid = int(node["nodeid"])
        if "leaf" in node:
            nodes[nid] = {
                "left": -1,
                "right": -1,
                "split": 0,
                "cond": float(node["leaf"]),
                "default_left": 0,
            }
            return
        yes = int(node["yes"])
        no = int(node["no"])
        missing = int(node.get("missing", no))
        nodes[nid] = {
            "left": yes,
            "right": no,
            "split": _feature_index(node.get("split"), feature_names),
            "cond": float(node["split_condition"]),
            "default_left": 1 if missing == yes else 0,
        }
        for child in node.get("children", []) or []:
            walk(child)

    walk(root)
    n = (max(nodes) + 1) if nodes else 0
    left = [-1] * n
    right = [-1] * n
    split_indices = [0] * n
    split_conditions = [0.0] * n
    default_left = [0] * n
    for nid, vals in nodes.items():
        left[nid] = vals["left"]
        right[nid] = vals["right"]
        split_indices[nid] = vals["split"]
        split_conditions[nid] = vals["cond"]
        default_left[nid] = vals["default_left"]
    return {
        "left_children": left,
        "right_children": right,
        "split_indices": split_indices,
        "split_conditions": split_conditions,
        "default_left": default_left,
        "base_weights": [0.0] * n,
        "sum_hessian": [0.0] * n,
    }


def export_compact_bundle(
    boosters: Any,
    feature_names: list[str] | tuple[str, ...] | None = None,
    objective: str | None = None,
) -> dict[str, Any]:
    """Export one or more XGBoost boosters into the compact native tree JSON."""
    if not isinstance(boosters, list | tuple):
        boosters = [boosters]
    names = list(feature_names) if feature_names is not None else list(SITE_GBDT_FEATURE_NAMES)
    models = []
    obj_out = objective
    for bst in boosters:
        cfg = json.loads(bst.save_config())
        learner = cfg.get("learner", {})
        lmp = learner.get("learner_model_param", {})
        base_score = _parse_base_score(lmp.get("base_score", "0.5"))
        model_obj = None
        objective_cfg = learner.get("objective")
        if isinstance(objective_cfg, dict):
            model_obj = objective_cfg.get("name")
        elif isinstance(objective_cfg, str):
            model_obj = objective_cfg
        effective_obj = objective or model_obj or "binary:logistic"
        if obj_out is None:
            obj_out = model_obj or "binary:logistic"
        trees = [
            _parse_dump_tree(json.loads(dump), names)
            for dump in bst.get_dump(dump_format="json")
        ]
        models.append(
            {
                "base_score": base_score,
                "base_margin": _base_margin(base_score, effective_obj),
                "trees": trees,
            }
        )
    return {
        "schema_version": 3,
        "kind": "site_gbdt_native",
        "objective": str(obj_out or "binary:logistic"),
        "feature_names": names,
        "models": models,
    }


def score_compact_bundle(bundle: dict[str, Any], X: Any) -> np.ndarray:
    """Return the mean margin across bundle models for each row of X."""
    X32 = np.asarray(X, dtype=np.float32)
    if X32.ndim == 1:
        X32 = X32.reshape(1, -1)
    n = X32.shape[0]
    models = bundle.get("models") or []
    if not models:
        return np.zeros(n, dtype=np.float64)
    objective = str(bundle.get("objective") or "binary:logistic")
    totals = np.zeros((len(models), n), dtype=np.float64)
    for mi, model in enumerate(models):
        bm = model.get("base_margin")
        if bm is None:
            bm = _base_margin(_parse_base_score(model.get("base_score", 0.5)), objective)
        total = np.full(n, float(bm), dtype=np.float64)
        for tree in model.get("trees") or []:
            left = np.asarray(tree["left_children"], dtype=np.int64)
            right = np.asarray(tree["right_children"], dtype=np.int64)
            split_idx = np.asarray(tree["split_indices"], dtype=np.int64)
            split_cond = np.asarray(tree["split_conditions"], dtype=np.float64)
            default_left = np.asarray(tree.get("default_left", []), dtype=np.int64)
            if len(left) == 0:
                continue
            split_cond32 = split_cond.astype(np.float32)
            node = np.zeros(n, dtype=np.int64)
            active = np.ones(n, dtype=bool)
            while active.any():
                ai = np.where(active)[0]
                nd = node[ai]
                is_leaf = left[nd] == -1
                if is_leaf.any():
                    leaf_rows = ai[is_leaf]
                    total[leaf_rows] += split_cond[nd[is_leaf]]
                    active[leaf_rows] = False
                inner = ~is_leaf
                if inner.any():
                    ii = ai[inner]
                    inner_nd = nd[inner]
                    feats = split_idx[inner_nd]
                    vals = X32[ii, feats]
                    thr = split_cond32[inner_nd]
                    dl = default_left[inner_nd] != 0 if len(default_left) else np.zeros(len(ii), dtype=bool)
                    go_left = np.where(np.isnan(vals), dl, vals < thr)
                    node[ii] = np.where(go_left, left[inner_nd], right[inner_nd])
        totals[mi] = total
    return totals.mean(axis=0)


def _rel_line_from_rec(rec: dict[str, Any], line: Any) -> int | None:
    code = _sut_code_of(rec)
    lines = code.splitlines() if code else []
    try:
        line_no = int(line)
    except (TypeError, ValueError):
        return None
    entries = rec.get("resolved_sut") or []
    span_entry = entries[0].get("line_span") if entries and isinstance(entries[0], dict) else None
    if isinstance(span_entry, list | tuple) and len(span_entry) == 2 and span_entry[0] is not None:
        try:
            rel = line_no - int(span_entry[0])
            if 0 <= rel < len(lines):
                return rel
        except (TypeError, ValueError):
            pass
    if 0 <= line_no < len(lines):
        return line_no
    return None


def _candidate_site(cand: Any, rec: dict[str, Any]) -> dict[str, Any]:
    site: dict[str, Any] = {
        "language": rec.get("language"),
        "repo_id": rec.get("repo_id"),
    }
    line = None
    if isinstance(cand, dict):
        site["op"] = cand.get("op") or cand.get("genre") or cand.get("mutator") or ""
        for key in (
            "before",
            "after",
            "mut_char_span",
            "mut_rel_line",
            "mut_line",
            "lhs",
            "scrub_tag",
            "verdict",
        ):
            if key in cand:
                site[key] = cand.get(key)
        line = cand.get("line", cand.get("mut_line"))
    elif isinstance(cand, list | tuple):
        site["op"] = str(cand[1]) if len(cand) > 1 else ""
        line = cand[2] if len(cand) > 2 else None
    else:
        site["op"] = str(getattr(cand, "op", "") or "")
        line = getattr(cand, "line", None)
        for key in ("before", "after", "mut_char_span", "mut_rel_line"):
            if hasattr(cand, key):
                site[key] = getattr(cand, key)
    if site.get("mut_rel_line") is None and line is not None:
        site["mut_rel_line"] = _rel_line_from_rec(rec, line)
    return site


def rank_candidate_sites_gbdt(
    bundle: dict[str, Any], rec: dict[str, Any], candidates: list[Any]
) -> list[float]:
    """Return survival probabilities aligned with candidates (sigmoid of mean margin)."""
    if not candidates:
        return []
    rec = rec or {}
    sut_code = _sut_code_of(rec)
    names = list(bundle.get("feature_names") or SITE_GBDT_FEATURE_NAMES)
    rows = []
    for cand in candidates:
        site = _candidate_site(cand, rec)
        feats = extract_site_features(site, rec, sut_code)
        rows.append([feats.get(name, 0.0) for name in names])
    X = np.asarray(rows, dtype=np.float32)
    margins = score_compact_bundle(bundle, X)
    clipped = np.clip(np.asarray(margins, dtype=np.float64), -50.0, 50.0)
    probs = 1.0 / (1.0 + np.exp(-clipped))
    return [float(p) for p in probs]


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _objective_export(name: str) -> str:
    return "rank:pairwise" if name == "rank_pairwise" else "binary:logistic"


def _train_candidate(
    objective: str, dataset: list[dict[str, Any]], args: argparse.Namespace
) -> dict[str, Any]:
    import xgboost as xgb

    folds: dict[str, Any] = {}
    all_oof: list[dict[str, Any]] = []
    all_model: list[dict[str, float]] = []
    all_xmt: list[dict[str, float]] = []
    by_lang_model: dict[str, list[dict[str, float]]] = {}
    by_lang_xmt: dict[str, list[dict[str, float]]] = {}
    boosters = []

    for k in range(5):
        train_sites = [r for r in dataset if r["fold"] != k]
        val_sites = [r for r in dataset if r["fold"] == k]
        if not train_sites:
            raise ValueError(f"fold {k} has no training sites")
        lang_counts = Counter(r["language"] for r in train_sites)
        raw_lw = {lang: 1.0 / math.sqrt(max(1, c)) for lang, c in lang_counts.items()}
        mean_raw = float(np.mean([raw_lw[r["language"]] for r in train_sites]))
        lang_weight = {
            lang: (v / mean_raw if mean_raw > 0 else v) for lang, v in raw_lw.items()
        }
        X_tr = np.asarray([r["x"] for r in train_sites], dtype=np.float32)
        y_tr = np.asarray([r["y"] for r in train_sites], dtype=np.float64)
        w_tr = np.asarray([lang_weight[r["language"]] for r in train_sites], dtype=np.float64)

        params = {
            "objective": _objective_export(objective),
            "max_depth": int(args.max_depth),
            "eta": float(args.learning_rate),
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "seed": int(args.seed),
            "nthread": 1,
            "verbosity": 0,
        }
        if objective == "binary":
            params["eval_metric"] = "logloss"
            dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr, nthread=1)
        else:
            order = sorted(range(len(train_sites)), key=lambda i: train_sites[i]["row_id"])
            X_sorted = X_tr[order]
            y_sorted = y_tr[order]
            w_sorted = w_tr[order]
            rids = [train_sites[i]["row_id"] for i in order]
            group_sizes = []
            group_weights = []
            i = 0
            while i < len(rids):
                j = i + 1
                while j < len(rids) and rids[j] == rids[i]:
                    j += 1
                group_sizes.append(j - i)
                group_weights.append(float(np.mean(w_sorted[i:j])))
                i = j
            dtr = xgb.DMatrix(X_sorted, label=y_sorted, nthread=1)
            dtr.set_group(group_sizes)
            dtr.set_weight(np.asarray(group_weights, dtype=np.float32))
        bst = xgb.train(params, dtr, num_boost_round=int(args.n_estimators))
        boosters.append(bst)

        if val_sites:
            X_val = np.asarray([r["x"] for r in val_sites], dtype=np.float32)
            margins = np.asarray(
                bst.predict(xgb.DMatrix(X_val, nthread=1), output_margin=True),
                dtype=np.float64,
            ).reshape(-1)
        else:
            margins = np.zeros(0, dtype=np.float64)

        grouped: dict[str, list[tuple[dict[str, Any], float]]] = {}
        for row, margin in zip(val_sites, margins):
            grouped.setdefault(row["row_id"], []).append((row, float(margin)))

        fold_model: list[dict[str, float]] = []
        fold_xmt: list[dict[str, float]] = []
        for _row_id, items in grouped.items():
            labels = [r["y"] for r, _ in items]
            mixed = 0 in labels and 1 in labels
            scores = [m for _, m in items]
            if mixed:
                mm = ranking_metrics(labels, scores)
                xm = ranking_metrics(
                    labels, [-float(xmt_priority(r["op"])) for r, _ in items]
                )
                fold_model.append(mm)
                fold_xmt.append(xm)
                all_model.append(mm)
                all_xmt.append(xm)
                lang = items[0][0]["language"]
                by_lang_model.setdefault(lang, []).append(mm)
                by_lang_xmt.setdefault(lang, []).append(xm)
            for r, margin in items:
                all_oof.append(
                    {
                        "row_id": r["row_id"],
                        "repo_id": r["repo_id"],
                        "language": r["language"],
                        "fold": int(k),
                        "op": r["op"],
                        "mut_char_span": r["mut_char_span"],
                        "mut_rel_line": r["mut_rel_line"],
                        "verdict": "SURVIVED" if r["y"] == 1 else "KILLED",
                        "y": int(r["y"]),
                        "logit": float(margin),
                        "prob": float(1.0 / (1.0 + math.exp(-max(min(margin, 50.0), -50.0)))),
                        "mixed_row": bool(mixed),
                    }
                )
        folds[str(k)] = {
            "n_val_rows": len(val_sites),
            "n_mixed_suts": len(fold_model),
            "model": aggregate_metrics(fold_model),
            "xmt": aggregate_metrics(fold_xmt),
        }
        print(
            f"objective={objective} fold={k} val_rows={len(val_sites)} "
            f"mixed={len(fold_model)} mrr={folds[str(k)]['model']['mrr']:.4f}",
            flush=True,
        )

    by_language = {
        lang: {
            "n_mixed_suts": len(by_lang_model.get(lang, [])),
            "model": aggregate_metrics(by_lang_model.get(lang, [])),
            "xmt": aggregate_metrics(by_lang_xmt.get(lang, [])),
        }
        for lang in sorted(by_lang_model)
    }
    summary = {
        "n_mixed_suts": len(all_model),
        "model": aggregate_metrics(all_model),
        "xmt": aggregate_metrics(all_xmt),
        "by_language": by_language,
    }
    return {
        "summary": summary,
        "folds": folds,
        "oof": all_oof,
        "boosters": boosters,
    }


def train(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    hillclimb.block_holdout(args.site_pool)
    rows = hillclimb.load_pool(args.pool)
    by_id = {str(r["id"]): r for r in rows}
    climb_mask, canary_mask = hillclimb.partition(
        rows, canary_frac=args.canary_frac, seed=args.seed
    )
    climb_repos = {rows[i]["repo_id"] for i in range(len(rows)) if bool(climb_mask[i])}
    canary_repos = {rows[i]["repo_id"] for i in range(len(rows)) if bool(canary_mask[i])}
    assert not (climb_repos & canary_repos), "repo leak between climb_cv and canary_dev"

    site_rows = _load_jsonl(args.site_pool)
    site_repos = {str(s.get("repo_id") or "") for s in site_rows}
    assert not (site_repos & canary_repos), (
        f"site pool leaks canary repos: {sorted(site_repos & canary_repos)[:5]}"
    )
    assert site_repos <= climb_repos, (
        f"site pool repos outside climb_cv: {sorted(site_repos - climb_repos)[:5]}"
    )

    exclude_oos = not args.include_oos
    before_stats = {"log": 0, "char_span": 0, "rel_line": 0, "empty": 0}
    dataset: list[dict[str, Any]] = []
    for site in site_rows:
        verdict = str(site.get("verdict") or "").strip().upper()
        if verdict not in ("SURVIVED", "KILLED"):
            continue
        tag = str(site.get("scrub_tag") or "").strip().upper()
        if tag == "EQUIVALENT_OR_BENIGN":
            continue
        if exclude_oos and tag == "OUT_OF_SCOPE_FOCUSED_TEST":
            continue
        row_id = str(site.get("row_id") or "")
        pool_row = by_id.get(row_id)
        if pool_row is None:
            continue
        rec = pool_row.get("record") or {}
        repo_id = str(site.get("repo_id") or pool_row.get("repo_id") or rec.get("repo_id") or "")
        language = str(site.get("language") or pool_row.get("language") or rec.get("language") or "")
        sut_code = _sut_code_of(rec)
        _before_text, source = recover_before_text(site, sut_code)
        before_stats[source] += 1
        feats = extract_site_features(site, rec, sut_code)
        x = np.asarray([feats[name] for name in SITE_GBDT_FEATURE_NAMES], dtype=np.float64)
        dataset.append(
            {
                "row_id": row_id,
                "repo_id": repo_id,
                "language": language,
                "y": 1 if verdict == "SURVIVED" else 0,
                "op": str(site.get("op") or ""),
                "mut_char_span": site.get("mut_char_span"),
                "mut_rel_line": site.get("mut_rel_line"),
                "x": x,
                "before_source": source,
            }
        )
    assert dataset, "no site rows available for training"

    repo_lang: dict[str, str] = {}
    for row in dataset:
        repo_lang.setdefault(row["repo_id"], row["language"])
    fold_of = assign_repo_folds(repo_lang, n_folds=5, seed=args.seed)
    for row in dataset:
        row["fold"] = int(fold_of[row["repo_id"]])

    objectives = (
        ["binary", "rank_pairwise"] if args.objective == "both" else [args.objective]
    )
    candidates = {}
    for obj in objectives:
        candidates[obj] = _train_candidate(obj, dataset, args)
    if len(objectives) == 1:
        winner = objectives[0]
    else:
        winner = max(
            objectives,
            key=lambda o: (
                candidates[o]["summary"]["model"]["mrr"],
                candidates[o]["summary"]["model"]["hit@1"],
            ),
        )
    chosen = candidates[winner]
    bundle = export_compact_bundle(
        chosen["boosters"],
        feature_names=SITE_GBDT_FEATURE_NAMES,
        objective=_objective_export(winner),
    )

    X_all = np.asarray([row["x"] for row in dataset], dtype=np.float32)
    t0 = time.perf_counter()
    _ = score_compact_bundle(bundle, X_all)
    elapsed = time.perf_counter() - t0
    latency_ms_per_site = float(elapsed * 1000.0 / max(1, X_all.shape[0]))

    summary = chosen["summary"]
    candidates_metrics = {
        obj: {
            "model": cand["summary"]["model"],
            "xmt": cand["summary"]["xmt"],
            "n_mixed_suts": cand["summary"]["n_mixed_suts"],
            "by_language": cand["summary"]["by_language"],
            "folds": cand["folds"],
        }
        for obj, cand in candidates.items()
    }
    metrics = {
        "objective": winner,
        "objective_export": _objective_export(winner),
        "feature_names": list(SITE_GBDT_FEATURE_NAMES),
        "n_mixed_suts": summary["n_mixed_suts"],
        "model": summary["model"],
        "xmt": summary["xmt"],
        "overall": {
            "n_mixed_suts": summary["n_mixed_suts"],
            "model": summary["model"],
            "xmt": summary["xmt"],
        },
        "by_language": summary["by_language"],
        "before_recovery_stats": before_stats,
        "exclude_oos": bool(exclude_oos),
        "latency_ms_per_site": latency_ms_per_site,
        "folds": chosen["folds"],
        "candidates": candidates_metrics,
    }
    (out_dir / "site_gbdt_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "site_gbdt_native_bundle.json").write_text(
        json.dumps(bundle, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    (out_dir / "oof_site_scores.json").write_text(
        json.dumps({"objective": winner, "sites": chosen["oof"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"saved out={out_dir} winner={winner} mixed={summary['n_mixed_suts']} "
        f"mrr={summary['model']['mrr']:.4f}",
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("train",), default="train")
    ap.add_argument("--site-pool", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--objective", choices=("binary", "rank_pairwise", "both"), default="both"
    )
    ap.add_argument("--include-oos", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--canary-frac", type=float, default=0.2)
    ap.add_argument("--n-estimators", type=int, default=250)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
