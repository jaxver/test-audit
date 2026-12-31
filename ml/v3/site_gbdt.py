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
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - optional for pure-stdlib inference
    np = None  # type: ignore[assignment]

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent / "v2"
for _p in (str(HERE), str(V2_DIR), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_OP_ALIASES: dict[str, str] = {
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


def _load_training_deps() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Lazily import training/eval helpers (which pull in sklearn/torch)."""
    import hillclimb as _hillclimb
    from extract_site_pool import audit_provenance_parity as _audit_parity
    from site_head import (
        aggregate_metrics as _agg,
        assign_repo_folds as _assign,
        compute_regime_metrics as _regime,
        ranking_metrics as _ranking,
    )

    return _hillclimb, _audit_parity, _agg, _assign, _regime, _ranking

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
    "sut_branch_count",
    "test_distinct_sut_calls",
    "sut_stateful_observer_assert_count",
    "skel_cond_to_const",
    "skel_cmp_to_cmp",
    "stmt_is_if",
    "stmt_is_loop",
    "stmt_is_assign",
    "stmt_is_return",
    "stmt_is_call",
    "parent_is_branch",
    "parent_is_loop",
    "parent_is_try",
    "assertions_per_sut_loc",
    "assertions_per_branch",
    "is_outside_method_site",
    "is_early_guard_line",
    "hits_number",
    "mut_feeds_passthrough_field",
    "has_field_slice_hit",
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


_IF_RE = re.compile(r"^(?:if|elif|else\s+if)\b")
_LOOP_RE = re.compile(r"^(?:for|while|foreach|loop|do)\b")
_TRY_RE = re.compile(r"^(?:try|except|catch|finally)\b")
_BRANCH_RE = re.compile(r"^(?:if|elif|else\s+if|else|switch|match|case)\b")
_ASSIGN_STMT_RE = re.compile(r"(?<![=!<>])(?:[+\-*/%&|^]?=)(?!=)")
_CALL_STMT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\(")
_DECL_RE = re.compile(
    r"^(?:@|def\b|async\s+def\b|class\b|function\b|fn\b|func\b|interface\b|struct\b|"
    r"enum\b|public\b|private\b|protected\b|internal\b|static\b|async\b|export\b|let\b|var\b|const\b)"
)
_CONTROL_RE = re.compile(
    r"^(?:if|elif|else|for|while|switch|match|case|catch|foreach|using|return|throw|raise|assert|await|new)\b"
)
_CMP_OPS = _BOUNDARY_OPS | frozenset({"==", "!=", "===", "!=="})
_FUNC_DECL_RE = re.compile(
    r"\b(?:def|function|fn|func)\b"
    r"|\b(?:public|private|protected|internal|static|async|virtual|override|export)\b[^;{}]*\("
    r"|\b(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)"
    r"\s*(?::\s*[^=;]+?)?=>"
    r"|\b[A-Za-z_$][\w$]*\s*=\s*(?:async\s*)?\([^)]*\)\s*(?::\s*[^=;]+?)?=>"
    r"|^\s*(?:async\s+)?[A-Za-z_$][\w$]*\s*\([^;]*\)\s*(?::\s*[^{;]+)?\{\s*$"
)
_BOOL_CONSTS = ("true", "false", "True", "False")


def _classify_keyword(text: str) -> tuple[bool, bool, bool]:
    stripped = text.strip().lstrip("}").strip()
    if not stripped:
        return False, False, False
    branch = bool(_BRANCH_RE.match(stripped)) or bool(re.search(r"\?(?![.?])[^:?]*:", stripped))
    loop = bool(_LOOP_RE.match(stripped))
    is_try = bool(_TRY_RE.match(stripped))
    return branch, loop, is_try


def _python_structural(lines: list[str], indents: list[int], rel: int) -> tuple[bool, bool, bool, bool, bool]:
    stripped = lines[rel].strip()
    rel_indent = indents[rel]
    parent_text = ""
    for j in range(rel - 1, -1, -1):
        if not lines[j].strip():
            continue
        if indents[j] < rel_indent:
            parent_text = lines[j]
            break
    branch, loop, is_try = _classify_keyword(stripped)
    pb, pl, pt = _classify_keyword(parent_text)
    branch, loop, is_try = branch or pb, loop or pl, is_try or pt
    func_start = None
    for j in range(rel, -1, -1):
        if not lines[j].strip():
            continue
        if re.match(r"^\s*(?:async\s+)?def\b", lines[j]) and indents[j] < rel_indent:
            func_start = j
            break
    own_def = bool(re.match(r"^\s*(?:async\s+)?def\b", stripped))
    outside = own_def or stripped.startswith("@") or bool(re.match(r"^class\b", stripped))
    if not outside and func_start is None:
        outside = True
    early = False
    if func_start is not None:
        body = func_start + 1
        while body < len(lines) and not lines[body].strip():
            body += 1
        if body <= rel <= body + 5:
            prev = ""
            for j in range(rel - 1, func_start, -1):
                if lines[j].strip():
                    prev = lines[j]
                    break
            nxt = ""
            for j in range(rel + 1, len(lines)):
                if lines[j].strip():
                    nxt = lines[j]
                    break
            exited = bool(re.search(r"\b(?:return|throw|raise)\b", stripped))
            prev_if = bool(re.match(r"^(?:if|elif|else\s+if)\b", prev.strip()))
            own_if = bool(_IF_RE.match(stripped))
            next_exits = bool(re.search(r"\b(?:return|throw|raise)\b", nxt))
            if (exited and (prev_if or own_if)) or (own_if and next_exits):
                early = True
    return branch, loop, is_try, outside, early


def _brace_function_ranges(lines: list[str], depths: list[int]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if _BRANCH_RE.match(stripped) or _LOOP_RE.match(stripped) or _TRY_RE.match(stripped):
            continue
        if not _FUNC_DECL_RE.search(stripped):
            continue
        j = i
        while j < len(lines) and j <= i + 3 and "{" not in lines[j]:
            if ";" in lines[j] and "(" not in lines[j]:
                break
            j += 1
        if j >= len(lines) or "{" not in lines[j]:
            continue
        start_depth = depths[i]
        end = j

        def _post_depth(idx: int, clean_line: str) -> int:
            return depths[idx] + clean_line.count("{") - clean_line.count("}")

        clean_j = re.sub(r"\"[^\"\n]*\"|'[^'\n]*'", "", lines[j])
        if _post_depth(j, clean_j) <= start_depth and "}" in clean_j:
            ranges.append((i, end))
            continue
        for k in range(j + 1, len(lines)):
            end = k
            clean = re.sub(r"\"[^\"\n]*\"|'[^'\n]*'", "", lines[k])
            if _post_depth(k, clean) <= start_depth and "}" in clean:
                break
        ranges.append((i, end))
    return ranges


def _brace_structural(lines: list[str], depths: list[int], rel: int) -> tuple[bool, bool, bool, bool, bool]:
    stripped = lines[rel].strip()
    branch, loop, is_try = _classify_keyword(stripped)
    rel_depth = depths[rel] if rel < len(depths) else 0
    parent_text = ""
    for j in range(rel - 1, -1, -1):
        if not lines[j].strip():
            continue
        clean = re.sub(r"\"[^\"\n]*\"|'[^'\n]*'", "", lines[j])
        opens = clean.count("{") > clean.count("}")
        same_line_reopen = clean.rstrip().endswith("{") and clean.lstrip().startswith("}")
        if (opens and depths[j] < rel_depth) or (same_line_reopen and depths[j] == rel_depth):
            parent_text = lines[j]
            if lines[j].strip() == "{":
                for k in range(j - 1, -1, -1):
                    if lines[k].strip():
                        parent_text = lines[k]
                        break
            break
    pb, pl, pt = _classify_keyword(parent_text)
    branch, loop, is_try = branch or pb, loop or pl, is_try or pt
    ranges = _brace_function_ranges(lines, depths)
    func_start = None
    for start, end in ranges:
        if start < rel <= end:
            func_start = start
            break
    outside = func_start is None or stripped.startswith("@") or (
        bool(_FUNC_DECL_RE.search(stripped)) and "{" in stripped
    )
    early = False
    if func_start is not None and rel - func_start <= 6:
        prev = ""
        for j in range(rel - 1, func_start - 1, -1):
            if lines[j].strip():
                prev = lines[j]
                break
        nxt = ""
        for j in range(rel + 1, len(lines)):
            if lines[j].strip():
                nxt = lines[j]
                break
        exited = bool(re.search(r"\b(?:return|throw|raise)\b", stripped))
        prev_if = bool(re.match(r"^(?:if|elif|else\s+if)\b", prev.strip()))
        own_if = bool(_IF_RE.match(stripped))
        next_exits = bool(re.search(r"\b(?:return|throw|raise)\b", nxt))
        if (exited and (prev_if or own_if)) or (own_if and next_exits):
            early = True
    return branch, loop, is_try, outside, early


def _structural_features(
    language: str, sut_code: str, lines: list[str], rel: int | None, mut_line: str, before_text: str
) -> dict[str, float]:
    out = {
        "stmt_is_if": 0.0,
        "stmt_is_loop": 0.0,
        "stmt_is_assign": 0.0,
        "stmt_is_return": 0.0,
        "stmt_is_call": 0.0,
        "parent_is_branch": 0.0,
        "parent_is_loop": 0.0,
        "parent_is_try": 0.0,
        "is_outside_method_site": 0.0,
        "is_early_guard_line": 0.0,
    }
    stmt = (mut_line or "").strip() or (before_text or "").strip()
    if stmt:
        out["stmt_is_if"] = 1.0 if _IF_RE.match(stmt) else 0.0
        out["stmt_is_loop"] = 1.0 if _LOOP_RE.match(stmt) else 0.0
        out["stmt_is_return"] = 1.0 if _RETURN_RE.search(stmt) else 0.0
        out["stmt_is_assign"] = (
            1.0
            if _ASSIGN_STMT_RE.search(stmt) and not out["stmt_is_if"] and not out["stmt_is_loop"]
            else 0.0
        )
        out["stmt_is_call"] = (
            1.0
            if (not _DECL_RE.match(stmt) and not _CONTROL_RE.match(stmt)
                and _CALL_STMT_RE.search(stmt) and not stmt.endswith("{"))
            else 0.0
        )
    if rel is None or not lines or not (0 <= rel < len(lines)):
        return out
    if _is_python(language, sut_code):
        indents = [_indent_cols(line) for line in lines]
        branch, loop, is_try, outside, early = _python_structural(lines, indents, rel)
    else:
        depths: list[int] = []
        depth = 0
        for line in lines:
            clean = re.sub(r"\"[^\"\n]*\"|'[^'\n]*'", "", line)
            depths.append(depth)
            depth += clean.count("{") - clean.count("}")
        branch, loop, is_try, outside, early = _brace_structural(lines, depths, rel)
    out["parent_is_branch"] = 1.0 if branch else 0.0
    out["parent_is_loop"] = 1.0 if loop else 0.0
    out["parent_is_try"] = 1.0 if is_try else 0.0
    out["is_outside_method_site"] = 1.0 if outside else 0.0
    out["is_early_guard_line"] = 1.0 if early else 0.0
    return out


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
    rel_idx: int | None = None
    try:
        cand_rel = int(site.get("mut_rel_line"))
    except (TypeError, ValueError):
        cand_rel = None
    if cand_rel is not None and 0 <= cand_rel < len(lines):
        rel_idx = cand_rel
        mut_line = lines[rel_idx]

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

    language = str(site.get("language") or rec.get("language") or "")
    structural = _structural_features(language, sut_code or "", lines, rel_idx, mut_line, before_text)
    structural["stmt_is_return"] = max(
        structural["stmt_is_return"], block.get("in_return_stmt", 0.0)
    )

    skel_b, skel_a = before_text.strip(), after_text.strip()
    skel_cond_to_const = (
        1.0
        if (
            skel_a in _BOOL_CONSTS
            and skel_b
            and skel_b not in _BOOL_CONSTS
            and (bool(bnd_b) or bool(pol_b) or bool(ari_b) or len(tok_b) >= 2)
        )
        else 0.0
    )
    cmp_b = _ops_set(tok_b, _CMP_OPS)
    cmp_a = _ops_set(tok_a, _CMP_OPS)
    skel_cmp_to_cmp = 1.0 if (cmp_b and cmp_a and cmp_b != cmp_a) else 0.0

    sut_branch_count = _num(ts.get("sut_branch_count"))
    ret_asserts = _num(ts.get("sut_ret_value_assert_count"))
    sut_loc = _num(ts.get("sut_loc"))
    if sut_loc <= 0.0:
        sut_loc = float(sum(1 for line in lines if line.strip()))
    assertions_per_sut_loc = ret_asserts / max(1.0, sut_loc)
    assertions_per_branch = ret_asserts / max(1.0, sut_branch_count)
    passthrough = _field_set(ts.get("passthrough_return_fields"))
    feeds_passthrough = 1.0 if (passthrough and _references_any(ref_text, passthrough)) else 0.0
    has_field_slice_hit = 0.0
    field_slices = ts.get("sut_field_slice_lines")
    if rel_idx is not None and isinstance(field_slices, dict):
        targets = {int(rel_idx)}
        for field in obs:
            raw_lines = field_slices.get(field)
            if not isinstance(raw_lines, list | tuple | set):
                continue
            for ln in raw_lines:
                try:
                    if int(ln) in targets:
                        has_field_slice_hit = 1.0
                        break
                except (TypeError, ValueError):
                    continue
            if has_field_slice_hit:
                break
    hits_number = _num(site.get("hits_number"))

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
            "sut_branch_count": sut_branch_count,
            "test_distinct_sut_calls": _num(ts.get("test_distinct_sut_calls")),
            "sut_stateful_observer_assert_count": _num(
                ts.get("sut_stateful_observer_assert_count")
            ),
            "skel_cond_to_const": skel_cond_to_const,
            "skel_cmp_to_cmp": skel_cmp_to_cmp,
            "assertions_per_sut_loc": assertions_per_sut_loc,
            "assertions_per_branch": assertions_per_branch,
            "hits_number": hits_number,
            "mut_feeds_passthrough_field": feeds_passthrough,
            "has_field_slice_hit": has_field_slice_hit,
        }
    )
    feats.update(structural)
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
            "hits_number",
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
        for key in ("before", "after", "mut_char_span", "mut_rel_line", "hits_number"):
            if hasattr(cand, key):
                site[key] = getattr(cand, key)
    if site.get("mut_rel_line") is None and line is not None:
        site["mut_rel_line"] = _rel_line_from_rec(rec, line)
    return site


def _lookup_op_prior(bundle: dict[str, Any], op: Any) -> float | None:
    priors = bundle.get("op_survival_priors")
    if not isinstance(priors, dict):
        return None
    fallback = float(bundle.get("global_op_prior", 0.5))
    key = str(op or "")
    if key in priors:
        return float(priors[key])
    low = key.lower()
    if low in priors:
        return float(priors[low])
    for pk, pv in priors.items():
        if str(pk).lower() == low:
            return float(pv)
    return fallback


def _f32(val: float) -> float:
    """Round a Python float through IEEE-754 float32 for exact Rust/XGBoost parity."""
    return struct.unpack("<f", struct.pack("<f", float(val)))[0]


def _score_compact_bundle_stdlib(bundle: dict[str, Any], rows: list[list[float]]) -> list[float]:
    """Pure-stdlib tree walker matching src/site_ranker.rs with zero numpy/sklearn."""
    n = len(rows)
    models = bundle.get("models") or []
    if not models or n == 0:
        return [0.0] * n
    objective = str(bundle.get("objective") or "binary:logistic")
    totals = [0.0] * n
    for model in models:
        bm = model.get("base_margin")
        if bm is None:
            bm = _base_margin(_parse_base_score(model.get("base_score", 0.5)), objective)
        bm_f = float(bm)
        trees = model.get("trees") or []
        for i, raw_x in enumerate(rows):
            x32 = [_f32(v) for v in raw_x]
            m = bm_f
            for tree in trees:
                left = tree["left_children"]
                if not left:
                    continue
                right = tree["right_children"]
                split_idx = tree["split_indices"]
                split_cond = tree["split_conditions"]
                default_left = tree.get("default_left") or []
                node = 0
                while True:
                    lc = int(left[node])
                    rc = int(right[node])
                    if lc == -1 and rc == -1:
                        m += float(split_cond[node])
                        break
                    fi = int(split_idx[node])
                    if fi < 0 or fi >= len(x32):
                        nxt = lc
                    else:
                        v = x32[fi]
                        if math.isnan(v):
                            dl = int(default_left[node]) if node < len(default_left) else 1
                            nxt = lc if dl != 0 else rc
                        elif v < _f32(float(split_cond[node])):
                            nxt = lc
                        else:
                            nxt = rc
                    if nxt < 0:
                        m += float(split_cond[node])
                        break
                    node = nxt
            totals[i] += m
    denom = float(len(models))
    return [t / denom for t in totals]


def rank_candidate_sites_gbdt(
    bundle: dict[str, Any], rec: dict[str, Any], candidates: list[Any]
) -> list[float]:
    """Return blended survival scores aligned with candidates (0.25*GBDT + 0.75*op_prior when priors present)."""
    if not candidates:
        return []
    rec = rec or {}
    sut_code = _sut_code_of(rec)
    names = list(bundle.get("feature_names") or SITE_GBDT_FEATURE_NAMES)
    rows: list[list[float]] = []
    ops: list[str] = []
    for cand in candidates:
        site = _candidate_site(cand, rec)
        ops.append(str(site.get("op") or ""))
        feats = extract_site_features(site, rec, sut_code)
        rows.append([float(feats.get(name, 0.0)) for name in names])
    margins = _score_compact_bundle_stdlib(bundle, rows)
    probs = [1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(m))))) for m in margins]
    if isinstance(bundle.get("op_survival_priors"), dict):
        w_gbdt = float(bundle.get("blend_gbdt_weight", 0.25))
        w_op = float(bundle.get("blend_op_weight", 0.75))
        out: list[float] = []
        for p, op in zip(probs, ops):
            prior = _lookup_op_prior(bundle, op)
            assert prior is not None
            out.append(float(w_gbdt * float(p) + w_op * prior))
        return out
    return [float(p) for p in probs]


RECORD_TAINT_FEATURE_NAMES: tuple[str, ...] = (
    "sut_branch_count",
    "test_distinct_sut_calls",
    "sut_stateful_observer_assert_count",
    "sut_ret_value_assert_count",
    "sut_ret_smoke_assert_count",
    "mock_verify_only_oracle",
    "mock_passthrough_ratio",
    "guarded_or_unawaited_assert_count",
    "delegated_helper_assert_count",
    "assertions_per_branch",
    "sut_field_obs_ratio",
    "has_sut_return_fields",
)

_REAL_OUTCOME_PROVENANCES = frozenset({"real_survivor", "real_assert_kill"})


def _is_real_e1_pool(site_rows: list[dict[str, Any]]) -> bool:
    provs = {
        str(s.get("provenance") or "").strip()
        for s in site_rows
        if isinstance(s, dict)
    }
    return bool(provs) and provs <= _REAL_OUTCOME_PROVENANCES


def record_level_features(ts: Any) -> dict[str, float]:
    if not isinstance(ts, dict):
        ts = {}
    sut_ret = _field_set(ts.get("sut_return_fields"))
    obs = _field_set(ts.get("observed_return_fields"))
    ret_asserts = _num(ts.get("sut_ret_value_assert_count"))
    branch = _num(ts.get("sut_branch_count"))
    ratio = (len(obs & sut_ret) / max(1, len(sut_ret))) if sut_ret else 0.0
    return {
        "sut_branch_count": branch,
        "test_distinct_sut_calls": _num(ts.get("test_distinct_sut_calls")),
        "sut_stateful_observer_assert_count": _num(
            ts.get("sut_stateful_observer_assert_count")
        ),
        "sut_ret_value_assert_count": ret_asserts,
        "sut_ret_smoke_assert_count": _num(ts.get("sut_ret_smoke_assert_count")),
        "mock_verify_only_oracle": _num(ts.get("mock_verify_only_oracle")),
        "mock_passthrough_ratio": _num(ts.get("mock_passthrough_ratio")),
        "guarded_or_unawaited_assert_count": _num(
            ts.get("guarded_or_unawaited_assert_count")
        ),
        "delegated_helper_assert_count": _num(ts.get("delegated_helper_assert_count")),
        "assertions_per_branch": ret_asserts / max(1.0, branch),
        "sut_field_obs_ratio": ratio,
        "has_sut_return_fields": 1.0 if sut_ret else 0.0,
    }


def _shallow_gbdt_oof_scores(fold_items: list[dict[str, Any]], feature_fn: Any, seed: int) -> list[float]:
    scores = [0.0] * len(fold_items)
    for k in sorted({it["fold"] for it in fold_items}):
        tr = [it for it in fold_items if it["fold"] != k]
        va_idx = [i for i, it in enumerate(fold_items) if it["fold"] == k]
        if not va_idx:
            continue
        if not tr:
            continue
        train_y = [it["y"] for it in tr]
        mean_y = float(np.mean(train_y))
        if len(set(train_y)) < 2:
            for i in va_idx:
                scores[i] = mean_y
            continue
        X_tr = np.asarray([feature_fn(it) for it in tr], dtype=np.float32)
        X_va = np.asarray([feature_fn(fold_items[i]) for i in va_idx], dtype=np.float32)
        try:
            import xgboost as xgb

            dtr = xgb.DMatrix(X_tr, label=np.asarray(train_y, dtype=np.float32), nthread=1)
            params = {
                "objective": "binary:logistic",
                "max_depth": 2,
                "eta": 0.1,
                "subsample": 0.9,
                "colsample_bytree": 1.0,
                "min_child_weight": 1,
                "seed": int(seed),
                "nthread": 1,
                "verbosity": 0,
            }
            bst = xgb.train(params, dtr, num_boost_round=20)
            pred = bst.predict(xgb.DMatrix(X_va, nthread=1))
            for i, p in zip(va_idx, np.asarray(pred, dtype=np.float64).reshape(-1)):
                scores[i] = float(p)
        except Exception:
            for i in va_idx:
                scores[i] = mean_y
    return scores


def _expected_ranking_metrics(labels: list[int], scores: list[float]) -> dict[str, float]:
    """Tie-aware exact expected metrics over uniform random tie-break permutations."""
    groups: dict[float, list[int]] = {}
    for y, s in zip(labels, scores):
        groups.setdefault(round(float(s), 12), []).append(int(y))
    tiers = [(len(groups[s]), sum(groups[s])) for s in sorted(groups, reverse=True)]
    n = len(labels)
    if sum(k for _, k in tiers) == 0:
        return {"hit@1": 0.0, "hit@3": 0.0, "mrr": 0.0, "probes_to_first_survivor": float(n + 1)}

    def _q(m: int) -> float:
        if m <= 0:
            return 1.0
        prob = 1.0
        rem = m
        for ng, kg in tiers:
            if rem <= 0:
                break
            d = min(rem, ng)
            if ng - kg < d:
                return 0.0
            prob *= math.comb(ng - kg, d) / math.comb(ng, d)
            rem -= d
        return prob

    hit1 = tiers[0][1] / tiers[0][0]
    hit3 = 1.0 - _q(3)
    mrr = 0.0
    probes = 0.0
    prev_q = 1.0
    for r in range(1, n + 1):
        q = _q(r)
        p = prev_q - q
        mrr += p / r
        probes += p * r
        prev_q = q
    return {"hit@1": hit1, "hit@3": hit3, "mrr": mrr, "probes_to_first_survivor": probes}


def evaluate_negative_controls(
    fold_items: list[dict[str, Any]], seed: int = 0
) -> dict[str, Any]:
    """OOF negative controls + provenance-leak gate on the same mixed SUTs."""
    _hc, audit_provenance_parity, aggregate_metrics, _assign, _reg, _rank = _load_training_deps()
    items: list[dict[str, Any]] = []
    for raw in fold_items or []:
        if not isinstance(raw, dict):
            continue
        if raw.get("y") is None:
            y = 1 if str(raw.get("verdict") or "").strip().upper() == "SURVIVED" else 0
        else:
            y = 1 if int(raw.get("y", 0)) == 1 else 0
        row_id = str(raw.get("row_id") or "")
        fold = int(raw.get("fold", 0))
        op = str(raw.get("op") or "")
        before = str(raw.get("before") if "before" in raw else raw.get("before_raw") or "")
        after = str(raw.get("after") if "after" in raw else raw.get("after_raw") or "")
        span = raw.get("mut_char_span")
        if raw.get("span_len") is not None:
            span_len = _num(raw.get("span_len"))
        elif isinstance(span, list | tuple) and len(span) == 2:
            try:
                span_len = _finite(abs(int(span[1]) - int(span[0])))
            except (TypeError, ValueError):
                span_len = 0.0
        else:
            span_len = 0.0
        rec_feats = raw.get("record_feats")
        if not isinstance(rec_feats, dict):
            rec_feats = record_level_features(raw.get("taint_signals"))
        rec_vec = [_finite(rec_feats.get(n, 0.0)) for n in RECORD_TAINT_FEATURE_NAMES]
        site = raw.get("site")
        if not isinstance(site, dict):
            site = {
                "row_id": row_id,
                "verdict": "SURVIVED" if y == 1 else "KILLED",
                "op": op,
                "mut_char_span": span,
                "scrub_tag": raw.get("scrub_tag"),
                "language": raw.get("language"),
            }
        items.append(
            {
                "_idx": len(items),
                "row_id": row_id,
                "fold": fold,
                "y": y,
                "op": op,
                "before": before,
                "span_len": span_len,
                "before_token_count": float(len(_tokens(before))),
                "after_token_count": float(len(_tokens(after))),
                "record_vec": rec_vec,
                "site": site,
            }
        )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        grouped.setdefault(it["row_id"], []).append(it)
    mixed_groups = [
        (rid, grp)
        for rid, grp in grouped.items()
        if 0 in {it["y"] for it in grp} and 1 in {it["y"] for it in grp}
    ]

    def _aggregate(scores: list[float]) -> dict[str, float]:
        per_row = []
        for _rid, grp in mixed_groups:
            labels = [it["y"] for it in grp]
            s = [float(scores[it["_idx"]]) for it in grp]
            per_row.append(_expected_ranking_metrics(labels, s))
        return aggregate_metrics(per_row)

    def _random_expectation(n: int, k: int) -> dict[str, float]:
        total = math.comb(n, k)
        hit1 = k / n
        if n <= 3:
            hit3 = 1.0
        else:
            hit3 = 1.0 - (math.comb(n - k, 3) / math.comb(n, 3) if n - k >= 3 else 0.0)
        mrr = 0.0
        probes = 0.0
        for r in range(1, n + 1):
            if n - r < k - 1:
                break
            p = math.comb(n - r, k - 1) / total
            mrr += p / r
            probes += p * r
        return {
            "hit@1": hit1,
            "hit@3": hit3,
            "mrr": mrr,
            "probes_to_first_survivor": probes,
        }

    if mixed_groups:
        per_row_random = [
            _random_expectation(len(grp), sum(it["y"] for it in grp))
            for _rid, grp in mixed_groups
        ]
        random_metrics = {
            k: float(np.mean([row[k] for row in per_row_random]))
            for k in ("hit@1", "hit@3", "mrr", "probes_to_first_survivor")
        }
    else:
        random_metrics = aggregate_metrics([])

    xmt_scores = [-float(xmt_priority(it["op"])) for it in items]

    op_scores = [0.0] * len(items)
    be_scores = [0.0] * len(items)
    for k in sorted({it["fold"] for it in items}):
        tr = [it for it in items if it["fold"] != k]
        global_mean = float(np.mean([it["y"] for it in tr])) if tr else 0.0
        op_sum: dict[str, float] = {}
        op_cnt: dict[str, int] = {}
        buckets: dict[bool, list[float]] = {True: [0.0, 0], False: [0.0, 0]}
        for it in tr:
            op_sum[it["op"]] = op_sum.get(it["op"], 0.0) + it["y"]
            op_cnt[it["op"]] = op_cnt.get(it["op"], 0) + 1
            key = not it["before"].strip()
            buckets[key][0] += it["y"]
            buckets[key][1] += 1
        for it in items:
            if it["fold"] != k:
                continue
            op_scores[it["_idx"]] = (op_sum.get(it["op"], 0.0) + global_mean) / (
                op_cnt.get(it["op"], 0) + 1.0
            )
            key = not it["before"].strip()
            s, c = buckets[key]
            be_scores[it["_idx"]] = (s + global_mean) / (c + 1.0)

    span_scores = _shallow_gbdt_oof_scores(
        items,
        lambda it: [it["span_len"], it["before_token_count"], it["after_token_count"]],
        seed,
    )
    record_scores = _shallow_gbdt_oof_scores(
        items, lambda it: list(it["record_vec"]), seed
    )

    results: dict[str, Any] = {
        "random": random_metrics,
        "xmt_heuristic": _aggregate(xmt_scores),
        "op_freq_only": _aggregate(op_scores),
        "span_len_only": _aggregate(span_scores),
        "before_empty_only": _aggregate(be_scores),
        "record_only": _aggregate(record_scores),
    }

    parity = audit_provenance_parity([it["site"] for it in items])
    failures: list[str] = []
    op_j = float(parity.get("op_jaccard", 0.0))
    if op_j < 0.70:
        failures.append(f"op_jaccard={op_j:.4f} < 0.70")
    ratio = float(parity.get("span_len_ratio", 0.0))
    if not (0.7 <= ratio <= 1.4):
        failures.append(f"span_len_ratio={ratio:.4f} outside [0.7, 1.4]")
    be_mrr = float(results["before_empty_only"]["mrr"])
    rand_mrr = float(results["random"]["mrr"])
    if be_mrr > rand_mrr + 0.02:
        failures.append(
            f"before_empty_only_mrr={be_mrr:.4f} > random_mrr={rand_mrr:.4f} + 0.02"
        )
    gate: dict[str, Any] = {
        "passed": not failures,
        "failures": failures,
        "parity": parity,
        "random_mrr": rand_mrr,
        "before_empty_only_mrr": be_mrr,
    }
    if failures:
        gate["warning"] = "PROVENANCE LEAK WARNING: " + "; ".join(failures)
    results["provenance_gate"] = gate
    results["n_mixed_suts"] = len(mixed_groups)
    results["n_sites"] = len(items)
    return results


def _auroc(labels: list[int], probs: list[float]) -> float:
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(len(probs)), key=lambda i: probs[i])
    ranks = [0.0] * len(probs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and probs[order[j + 1]] == probs[order[i]]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    rank_sum_pos = sum(r for r, y in zip(ranks, labels) if y == 1)
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _normalize_calibration_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        try:
            y = 1 if int(r.get("y", 0)) == 1 else 0
        except (TypeError, ValueError):
            continue
        p = r.get("prob") if r.get("prob") is not None else r.get("pred")
        items.append({"row_id": str(r.get("row_id") or ""), "y": y, "prob": _finite(p)})
    return items


def all_regime_calibration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    items = _normalize_calibration_rows(rows)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        grouped.setdefault(it["row_id"], []).append(it)
    n_mixed = n_all_kill = n_all_survive = 0
    for grp in grouped.values():
        labels = {it["y"] for it in grp}
        if 0 in labels and 1 in labels:
            n_mixed += 1
        elif 1 in labels:
            n_all_survive += 1
        else:
            n_all_kill += 1
    labels_all = [it["y"] for it in items]
    probs_all = [it["prob"] for it in items]
    brier = (
        float(np.mean([(p - y) ** 2 for p, y in zip(probs_all, labels_all)]))
        if items
        else 0.0
    )
    return {
        "n_sites": len(items),
        "n_rows": len(grouped),
        "n_mixed": n_mixed,
        "n_all_kill": n_all_kill,
        "n_all_survive": n_all_survive,
        "auroc": _auroc(labels_all, probs_all),
        "brier": brier,
        "mean_pred": float(np.mean(probs_all)) if items else 0.0,
        "mean_y": float(np.mean(labels_all)) if items else 0.0,
    }


def cross_regime_calibration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    items = _normalize_calibration_rows(rows)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        grouped.setdefault(it["row_id"], []).append(it)
    regime_of: dict[str, str] = {}
    for rid, grp in grouped.items():
        labels = {it["y"] for it in grp}
        if 0 in labels and 1 in labels:
            regime_of[rid] = "mixed"
        elif 1 in labels:
            regime_of[rid] = "all_survive"
        else:
            regime_of[rid] = "all_kill"
    return {
        regime: all_regime_calibration([it for it in items if regime_of[it["row_id"]] == regime])
        for regime in ("mixed", "all_kill", "all_survive")
    }


def _first_kill_rank(order: list[int], test_ids: list[str], killer_ids: set[str]) -> int:
    for rank, idx in enumerate(order, start=1):
        if test_ids[idx] in killer_ids:
            return rank
    return len(test_ids) + 1


def evaluate_sibling_test_ordering(
    bundle: dict[str, Any],
    site_records_by_mutant: dict[str, Any],
    test_records: dict[str, Any],
    affinity_fn: Any = None,
) -> dict[str, Any]:
    """Compare site_gbdt_native vs SAPIENT affinity sibling-test kill ordering."""
    if not callable(affinity_fn):
        def affinity_fn(test_rec: dict[str, Any], site: dict[str, Any]) -> float:
            return 0.0

    killer_keys = ("assert_kill_test_ids", "kill_test_ids", "assert_killed_by", "killed_by")
    per_mutant: list[dict[str, Any]] = []
    gbdt_probes: list[float] = []
    aff_probes: list[float] = []
    gbdt_mrr: list[float] = []
    aff_mrr: list[float] = []
    tests = test_records or {}

    def _is_kill(sub: dict[str, Any]) -> bool:
        if sub.get("y") is not None:
            try:
                return int(sub.get("y")) == 0
            except (TypeError, ValueError):
                return False
        return str(sub.get("verdict") or "").strip().upper() == "KILLED"

    for mutant_id, entry in (site_records_by_mutant or {}).items():
        killer_ids: set[str] = set()
        site: Any = None
        sibling_ids: Any = None
        site_by_test: dict[str, dict[str, Any]] = {}

        def _site_of(sub: dict[str, Any]) -> dict[str, Any]:
            nested = sub.get("site")
            return nested if isinstance(nested, dict) else sub

        if isinstance(entry, dict):
            for key in killer_keys:
                raw = entry.get(key)
                if isinstance(raw, list | tuple | set):
                    killer_ids |= {str(x) for x in raw}
            site = entry.get("site") if isinstance(entry.get("site"), dict) else entry
            sibling_ids = entry.get("sibling_test_ids")
            if not killer_ids and tests and all(
                isinstance(v, dict) and k in tests for k, v in entry.items()
            ) and entry:
                sibling_ids = list(entry.keys())
                for tid, sub in entry.items():
                    site_by_test[str(tid)] = _site_of(sub)
                    if _is_kill(sub):
                        killer_ids.add(str(tid))
                site = next(iter(site_by_test.values()))
        elif isinstance(entry, list | tuple):
            for sub in entry:
                if not isinstance(sub, dict):
                    continue
                tid = sub.get("test_id") or sub.get("row_id") or sub.get("id")
                sub_site = _site_of(sub)
                if tid is not None:
                    site_by_test[str(tid)] = sub_site
                if site is None:
                    site = sub_site
                if tid is not None and _is_kill(sub):
                    killer_ids.add(str(tid))
            if site_by_test:
                sibling_ids = [t for t in site_by_test if t in tests]
        if not isinstance(site, dict):
            continue
        if isinstance(sibling_ids, list | tuple) and sibling_ids:
            test_ids = [str(t) for t in sibling_ids if str(t) in tests]
        else:
            test_ids = [str(t) for t in tests]
        test_ids = [t for t in test_ids if t in tests]
        killer_ids &= set(test_ids)
        if not test_ids or not killer_ids:
            continue
        gbdt_scores: list[float] = []
        aff_scores: list[float] = []
        for tid in test_ids:
            trec = tests[tid]
            cand_site = site_by_test.get(tid, site)
            try:
                surv = float(rank_candidate_sites_gbdt(bundle, trec, [cand_site])[0])
            except Exception:
                surv = 0.5
            gbdt_scores.append(surv)
            try:
                aff = float(affinity_fn(trec, cand_site))
            except Exception:
                aff = 0.0
            aff_scores.append(aff if math.isfinite(aff) else 0.0)
        gbdt_order = sorted(range(len(test_ids)), key=lambda i: (gbdt_scores[i], i))
        aff_order = sorted(range(len(test_ids)), key=lambda i: (-aff_scores[i], i))
        g_probe = _first_kill_rank(gbdt_order, test_ids, killer_ids)
        a_probe = _first_kill_rank(aff_order, test_ids, killer_ids)
        g_mrr = 1.0 / g_probe if g_probe <= len(test_ids) else 0.0
        a_mrr = 1.0 / a_probe if a_probe <= len(test_ids) else 0.0
        gbdt_probes.append(float(g_probe))
        aff_probes.append(float(a_probe))
        gbdt_mrr.append(g_mrr)
        aff_mrr.append(a_mrr)
        per_mutant.append(
            {
                "mutant_id": str(mutant_id),
                "n_tests": len(test_ids),
                "site_gbdt_native": {
                    "probes_to_first_assert_kill": float(g_probe),
                    "mrr": g_mrr,
                },
                "sapient_affinity": {
                    "probes_to_first_assert_kill": float(a_probe),
                    "mrr": a_mrr,
                },
            }
        )

    def _mean(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    return {
        "n_mutants": len(per_mutant),
        "site_gbdt_native": {
            "probes_to_first_assert_kill": _mean(gbdt_probes),
            "mrr": _mean(gbdt_mrr),
        },
        "sapient_affinity": {
            "probes_to_first_assert_kill": _mean(aff_probes),
            "mrr": _mean(aff_mrr),
        },
        "affinity_baseline": {
            "probes_to_first_assert_kill": _mean(aff_probes),
            "mrr": _mean(aff_mrr),
        },
        "per_mutant": per_mutant,
    }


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

    _hc, _audit, aggregate_metrics, _assign, _reg, ranking_metrics = _load_training_deps()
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
                        "scrub_tag": r.get("scrub_tag"),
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
    hillclimb, _audit, _agg, assign_repo_folds, compute_regime_metrics, _rank = _load_training_deps()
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
    keep_real_e1 = bool(getattr(args, "keep_real_e1", False)) or (
        (not args.include_oos) and _is_real_e1_pool(site_rows)
    )
    before_stats = {"log": 0, "char_span": 0, "rel_line": 0, "empty": 0}
    dataset: list[dict[str, Any]] = []
    for site in site_rows:
        verdict = str(site.get("verdict") or "").strip().upper()
        if verdict not in ("SURVIVED", "KILLED"):
            continue
        tag = str(site.get("scrub_tag") or "").strip().upper()
        if not keep_real_e1:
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
                "scrub_tag": str(site.get("scrub_tag") or ""),
                "provenance": str(site.get("provenance") or ""),
                "before_raw": str(site.get("before") or ""),
                "after_raw": str(site.get("after") or ""),
                "record_feats": record_level_features(rec.get("taint_signals")),
                "site_stub": {
                    "row_id": row_id,
                    "verdict": verdict,
                    "op": str(site.get("op") or ""),
                    "mut_char_span": site.get("mut_char_span"),
                    "scrub_tag": str(site.get("scrub_tag") or ""),
                    "language": language,
                },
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
        "exclude_oos": bool(exclude_oos and not keep_real_e1),
        "keep_real_e1": bool(keep_real_e1),
        "latency_ms_per_site": latency_ms_per_site,
        "folds": chosen["folds"],
        "candidates": candidates_metrics,
        "all_regime_calibration": all_regime_calibration(chosen["oof"]),
    }
    if keep_real_e1:
        metrics["regime_metrics"] = compute_regime_metrics(chosen["oof"])
    if getattr(args, "eval_all_regimes", False):
        metrics["cross_regime"] = cross_regime_calibration(chosen["oof"])
    gate_passed = True
    if getattr(args, "controls", True):
        fold_items = [
            {
                "row_id": r["row_id"],
                "fold": int(r["fold"]),
                "y": int(r["y"]),
                "op": r.get("op") or "",
                "before": r.get("before_raw", ""),
                "after": r.get("after_raw", ""),
                "mut_char_span": r.get("mut_char_span"),
                "record_feats": r.get("record_feats") or {},
                "scrub_tag": r.get("scrub_tag"),
                "language": r.get("language"),
                "site": r.get("site_stub"),
            }
            for r in dataset
        ]
        controls = evaluate_negative_controls(fold_items, seed=args.seed)
        gate = controls.pop("provenance_gate", {})
        gate_passed = bool(gate.get("passed", False))
        metrics["negative_controls"] = controls
        metrics["provenance_gate"] = gate
        if gate.get("warning"):
            print(gate["warning"], file=sys.stderr, flush=True)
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
    if getattr(args, "enforce_parity_gate", False) and not gate_passed:
        print("ERROR: provenance parity gate failed", file=sys.stderr, flush=True)
        return 1
    return 0


def fit_full_site_ranker_bundle(
    site_pool_path: str | Path,
    pool_path: str | Path,
    out_path: str | Path,
    *,
    blend_gbdt_weight: float = 0.25,
    blend_op_weight: float = 0.75,
    op_prior_smoothing: float = 5.0,
    max_depth: int = 4,
    n_estimators: int = 250,
    learning_rate: float = 0.05,
    seed: int = 0,
    canary_frac: float = 0.2,
) -> dict[str, Any]:
    """Fit full-pool rank:pairwise GBDT + empirical-Bayes op_survival_priors bundle."""
    import xgboost as xgb

    hillclimb, _audit, _agg, _assign, _reg, _rank = _load_training_deps()
    hillclimb.block_holdout(site_pool_path)
    rows = hillclimb.load_pool(pool_path)
    by_id = {str(r["id"]): r for r in rows}
    climb_mask, canary_mask = hillclimb.partition(
        rows, canary_frac=canary_frac, seed=seed
    )
    climb_repos = {rows[i]["repo_id"] for i in range(len(rows)) if bool(climb_mask[i])}
    canary_repos = {rows[i]["repo_id"] for i in range(len(rows)) if bool(canary_mask[i])}
    assert not (climb_repos & canary_repos), "repo leak between climb_cv and canary_dev"

    site_rows = _load_jsonl(site_pool_path)
    site_repos = {str(s.get("repo_id") or "") for s in site_rows}
    assert not (site_repos & canary_repos), "site pool leaks canary repos"
    assert site_repos <= climb_repos, "site pool repos outside climb_cv"

    dataset: list[dict[str, Any]] = []
    op_total: Counter[str] = Counter()
    op_pos: Counter[str] = Counter()
    distinct_rows: set[str] = set()
    for site in site_rows:
        verdict = str(site.get("verdict") or "").strip().upper()
        if verdict not in ("SURVIVED", "KILLED"):
            continue
        row_id = str(site.get("row_id") or "")
        pool_row = by_id.get(row_id)
        if pool_row is None:
            continue
        rec = pool_row.get("record") or {}
        language = str(site.get("language") or pool_row.get("language") or rec.get("language") or "")
        sut_code = _sut_code_of(rec)
        feats = extract_site_features(site, rec, sut_code)
        x = np.asarray([feats[name] for name in SITE_GBDT_FEATURE_NAMES], dtype=np.float32)
        op = str(site.get("op") or "")
        y = 1 if verdict == "SURVIVED" else 0
        op_total[op] += 1
        op_pos[op] += y
        distinct_rows.add(row_id)
        dataset.append({"row_id": row_id, "language": language, "op": op, "y": y, "x": x})
    assert dataset, "no site rows available for full bundle fit"

    lang_counts = Counter(r["language"] for r in dataset)
    raw_lw = {lang: 1.0 / math.sqrt(max(1, c)) for lang, c in lang_counts.items()}
    mean_raw = float(np.mean([raw_lw[r["language"]] for r in dataset]))
    lang_weight = {lang: (v / mean_raw if mean_raw > 0 else v) for lang, v in raw_lw.items()}

    order = sorted(range(len(dataset)), key=lambda i: dataset[i]["row_id"])
    X_sorted = np.asarray([dataset[i]["x"] for i in order], dtype=np.float32)
    y_sorted = np.asarray([dataset[i]["y"] for i in order], dtype=np.float64)
    w_sorted = np.asarray([lang_weight[dataset[i]["language"]] for i in order], dtype=np.float64)
    rids = [dataset[i]["row_id"] for i in order]
    group_sizes: list[int] = []
    group_weights: list[float] = []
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
    params = {
        "objective": "rank:pairwise",
        "max_depth": int(max_depth),
        "eta": float(learning_rate),
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "seed": int(seed),
        "nthread": 1,
        "verbosity": 0,
    }
    bst = xgb.train(params, dtr, num_boost_round=int(n_estimators))
    bundle = export_compact_bundle(
        [bst],
        feature_names=SITE_GBDT_FEATURE_NAMES,
        objective="rank:pairwise",
    )
    total_count = sum(op_total.values())
    total_pos = sum(op_pos.values())
    global_prior = float(total_pos / max(1, total_count))
    smoothing = float(op_prior_smoothing)
    priors = {
        op: round(float((op_pos[op] + smoothing * global_prior) / (op_total[op] + smoothing)), 8)
        for op in sorted(op_total)
    }
    bundle["op_survival_priors"] = priors
    bundle["global_op_prior"] = round(global_prior, 8)
    bundle["op_prior_smoothing"] = smoothing
    bundle["blend_gbdt_weight"] = float(blend_gbdt_weight)
    bundle["blend_op_weight"] = float(blend_op_weight)
    bundle["trained_on_sites"] = int(len(dataset))
    bundle["trained_on_rows"] = int(len(distinct_rows))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, separators=(",", ":")) + "\n", encoding="utf-8")
    return bundle


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("train",), default="train")
    ap.add_argument("--site-pool", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fit-full-bundle", default=None, help="Export full-pool blended Stage-3 JSON bundle")
    ap.add_argument("--blend-gbdt-weight", type=float, default=0.25)
    ap.add_argument("--blend-op-weight", type=float, default=0.75)
    ap.add_argument("--op-prior-smoothing", type=float, default=5.0)
    ap.add_argument(
        "--objective", choices=("binary", "rank_pairwise", "both"), default="both"
    )
    ap.add_argument("--include-oos", action="store_true")
    ap.add_argument("--keep-real-e1", action="store_true")
    ap.add_argument("--controls", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--enforce-parity-gate", action="store_true")
    ap.add_argument("--eval-all-regimes", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--canary-frac", type=float, default=0.2)
    ap.add_argument("--n-estimators", type=int, default=250)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.fit_full_bundle:
        bundle = fit_full_site_ranker_bundle(
            args.site_pool,
            args.pool,
            args.fit_full_bundle,
            blend_gbdt_weight=args.blend_gbdt_weight,
            blend_op_weight=args.blend_op_weight,
            op_prior_smoothing=args.op_prior_smoothing,
            max_depth=min(int(args.max_depth), 4) if args.max_depth == 5 else int(args.max_depth),
            n_estimators=int(args.n_estimators),
            learning_rate=float(args.learning_rate),
            seed=int(args.seed),
            canary_frac=float(args.canary_frac),
        )
        size_kb = Path(args.fit_full_bundle).stat().st_size / 1024.0
        print(
            f"wrote {args.fit_full_bundle} ({size_kb:.1f} KiB) "
            f"sites={bundle['trained_on_sites']} rows={bundle['trained_on_rows']} "
            f"ops={len(bundle['op_survival_priors'])} global={bundle['global_op_prior']:.4f}",
            flush=True,
        )
        return 0
    if not args.out:
        raise SystemExit("--out is required unless --fit-full-bundle is set")
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
