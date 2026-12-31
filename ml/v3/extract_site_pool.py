#!/usr/bin/env python3
"""Stage 3a: leak-guarded per-mutant site dataset extractor + equivalence pre-audit.

Reads a v2 pool, keeps only climb_cv rows (repo-disjoint from canary_dev), emits per-mutant
site records for logged surviving mutants and inferred S==0 kill sites, and writes an
equivalence-risk audit for survivor diffs.

usage: extract_site_pool.py --pool POOL.jsonl --out v3_site_pool_raw.jsonl --audit-out audit.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ML_DIR = HERE.parent

SITE_KEYS = (
    "row_id", "repo_id", "language", "test_id", "sut_file", "sut_span",
    "mut_line", "mut_rel_line", "mut_char_span", "op", "before", "after",
    "verdict", "provenance", "sut_s_count", "sut_a_count", "sut_c_count",
    "scrub_tag",
)

EQUIV_BUCKETS = (
    "capacity_hint",
    "logging_telemetry",
    "idempotent_clamp",
    "formatting_whitespace",
    "early_guard_negative_test",
    "boundary_zero_equiv",
    "likely_true_behavioral",
)

SCRUB_TAGS = ("EQUIVALENT_OR_BENIGN", "OUT_OF_SCOPE_FOCUSED_TEST", "TRUE_UNCHECKED_DEFECT")
SCRUB_EQUIV_BUCKETS = {
    "capacity_hint", "logging_telemetry", "idempotent_clamp",
    "formatting_whitespace", "boundary_zero_equiv",
}
_NEG_TEST_RE = re.compile(
    r"raises|ShouldThrow|toThrow|should_panic|returns_none|invalid|garbage|empty",
    re.IGNORECASE,
)

LANG_ALIASES = {"cs": "csharp", "c#": "csharp", "ts": "typescript", "py": "python", "rs": "rust"}


def _norm_lang(language: str | None) -> str:
    lang = str(language or "").strip().lower()
    return LANG_ALIASES.get(lang, lang)


# ---------------------------------------------------------------------------
# zero-leakage guard
# ---------------------------------------------------------------------------

def _row_id_of(item: dict[str, Any]) -> str:
    if not isinstance(item, dict):
        return ""
    rec = item.get("record") if isinstance(item.get("record"), dict) else {}
    for key in ("row_id", "id", "test_id"):
        val = item.get(key)
        if val is None and key in rec:
            val = rec.get(key)
        if val not in (None, ""):
            s = str(val)
            # site row ids may be suffixed; compare base id too
            return s.split("#", 1)[0]
    return ""


def _repo_id_of(item: dict[str, Any]) -> str:
    if not isinstance(item, dict):
        return ""
    rec = item.get("record") if isinstance(item.get("record"), dict) else {}
    for val in (item.get("repo_id"), rec.get("repo_id")):
        if val not in (None, ""):
            return str(val)
    return ""


def assert_zero_leakage(kept: list[dict[str, Any]], canary_dev: list[dict[str, Any]], exclude_repos: Any = ()) -> None:
    """Raise AssertionError if kept rows share id/repo with canary_dev or excluded repos."""
    kept_ids = {_row_id_of(r) for r in kept} - {""}
    canary_ids = {_row_id_of(r) for r in canary_dev} - {""}
    kept_repos = {_repo_id_of(r) for r in kept} - {""}
    canary_repos = {_repo_id_of(r) for r in canary_dev} - {""}
    excl = {str(x) for x in (exclude_repos or ()) if str(x)}

    id_overlap = kept_ids & canary_ids
    assert not id_overlap, f"canary_dev id leak: {sorted(id_overlap)[:5]}"
    repo_overlap = kept_repos & canary_repos
    assert not repo_overlap, f"canary_dev repo_id leak: {sorted(repo_overlap)[:5]}"
    excl_overlap = kept_repos & excl
    assert not excl_overlap, f"exclude-repos leak: {sorted(excl_overlap)[:5]}"


def load_exclude_repos(path: str | os.PathLike[str] | None) -> set[str]:
    """Read repo_ids from a text file or JSONL file (read-only)."""
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"exclude-repos not found: {p}")
    repos: set[str] = set()
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{") or line.startswith("["):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            items = obj if isinstance(obj, list) else [obj]
            for it in items:
                if isinstance(it, str):
                    repos.add(it)
                elif isinstance(it, dict):
                    repo = it.get("repo_id") or (it.get("record") or {}).get("repo_id")
                    if repo:
                        repos.add(str(repo))
        else:
            repos.add(line)
    return repos


# ---------------------------------------------------------------------------
# char-span alignment
# ---------------------------------------------------------------------------

def align_mut_char_span(
    sut_code: str,
    sut_line_span: list[int] | tuple[int, int] | None,
    mut_line: int | None,
    before: str | None = None,
    after: str | None = None,
    col_span: list[int] | tuple[int, int] | None = None,
) -> list[int] | None:
    """Map a mutant line/token to [start_char, end_char] inside sut_code.

    Primary: relative line offset (mut_line - sut_line_span[0]) and the exact before token
    on that line. Fallback: unique before.strip() substring inside sut_code. Returns None
    when the site cannot be aligned rather than guessing.
    """
    if not isinstance(sut_code, str) or not sut_code:
        return None
    lines = sut_code.splitlines(keepends=True)
    if not lines:
        lines = [sut_code]
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)

    needle = str(before or "").strip()
    rel = None
    if sut_line_span and len(sut_line_span) == 2 and sut_line_span[0] not in (None, "") and mut_line not in (None, ""):
        try:
            rel = int(mut_line) - int(sut_line_span[0])
        except (TypeError, ValueError):
            rel = None

    if rel is not None and 0 <= rel < len(lines) and isinstance(col_span, list | tuple) and len(col_span) == 2:
        try:
            cs, ce = int(col_span[0]), int(col_span[1])
        except (TypeError, ValueError):
            cs, ce = -1, -1
        cs0, ce0 = cs - 1, ce - 1
        line_text = lines[rel].rstrip("\r\n")
        if 0 <= cs0 < ce0 <= len(line_text):
            base = offsets[rel]
            return [base + cs0, base + ce0]

    if rel is not None and 0 <= rel < len(lines):
        line = lines[rel]
        base = offsets[rel]
        if needle:
            idx = line.find(needle)
            if idx >= 0 and line.count(needle) == 1:
                return [base + idx, base + idx + len(needle)]
        else:
            stripped = line.strip()
            if stripped:
                idx = line.find(stripped)
                return [base + idx, base + idx + len(stripped)]

    if needle:
        first = sut_code.find(needle)
        if first >= 0 and sut_code.find(needle, first + 1) < 0:
            return [first, first + len(needle)]
    return None


# ---------------------------------------------------------------------------
# inferred S==0 kill sites
# ---------------------------------------------------------------------------

_CMP_FLIP = {
    "==": "!=", "!=": "==", "<=": "<", "<": "<=", ">=": ">", ">": ">=",
    "===": "!==", "!==": "===", "&&": "||", "||": "&&", "and": "or", "or": "and",
}
_BOOL_FLIP = {"True": "False", "False": "True", "true": "false", "false": "true"}
_RETURN_DEFAULT = {"python": "None", "csharp": "null", "typescript": "undefined", "rust": "None"}

_CMP_RE = {
    "python": re.compile(r"==|!=|<=|>=|<|>|\b(?:and|or)\b"),
    "csharp": re.compile(r"===|!==|==|!=|<=|>=|&&|\|\||<|>"),
    "typescript": re.compile(r"===|!==|==|!=|<=|>=|&&|\|\||<|>"),
    "rust": re.compile(r"===|!==|==|!=|<=|>=|&&|\|\||<|>"),
}
_RETURN_RE = re.compile(r"\breturn\b(?:\s+([^\n;]+))?")
_BOOL_RE = re.compile(r"\b(?:True|False|true|false)\b")
_NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
_STR_RE = re.compile(r"\"[^\"\n]*\"|'[^'\n]*'")


def _strip_comments(code: str, language: str) -> list[str]:
    """Return code lines with comment text removed, preserving column indices."""
    lang = _norm_lang(language)
    out: list[str] = []
    in_block = False
    in_triple = False
    for line in code.splitlines():
        stripped = line.strip()
        if lang == "python":
            # skip triple-quoted docstring lines; strip trailing # comments
            if stripped.startswith(('"""', "'''")):
                quote = stripped[:3]
                in_triple = not (stripped.endswith(quote) and len(stripped) > 3)
                out.append("")
                continue
            if in_triple:
                if '"""' in line or "'''" in line:
                    in_triple = False
                out.append("")
                continue
            hash_idx = line.find("#")
            out.append(line[:hash_idx] if hash_idx >= 0 else line)
            continue
        # c-style comments: // and /* ... */
        if in_block:
            end = line.find("*/")
            if end < 0:
                out.append("")
                continue
            line = " " * (end + 2) + line[end + 2:]
            in_block = False
        start = 0
        while True:
            b = line.find("/*", start)
            s = line.find("//", start)
            candidates = [x for x in (b, s) if x >= 0]
            if not candidates:
                break
            idx = min(candidates)
            if line.startswith("/*", idx):
                end = line.find("*/", idx + 2)
                if end < 0:
                    line = line[:idx]
                    in_block = True
                    break
                line = line[:idx] + " " * (end + 2 - idx) + line[end + 2:]
                start = idx + 2
            else:
                line = line[:idx]
                break
        out.append(line)
    return out


def _enumerate_kill_candidates(sut_code: str, language: str) -> list[dict[str, Any]]:
    """Enumerate deterministic non-comment mutation candidate sites, prioritized."""
    if not isinstance(sut_code, str) or not sut_code:
        return []
    lang = _norm_lang(language)
    cmp_re = _CMP_RE.get(lang, _CMP_RE["typescript"])
    default = _RETURN_DEFAULT.get(lang, "None")
    lines = sut_code.splitlines(keepends=True)
    clean_lines = _strip_comments(sut_code, lang)
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)

    candidates: list[tuple[int, int, dict[str, Any]]] = []

    def add(priority: int, start: int, end: int, line_no: int, op: str, before: str, after: str) -> None:
        if end <= start or start < 0 or end > len(sut_code):
            return
        candidates.append((priority, start, {
            "mut_rel_line": line_no,
            "mut_char_span": [start, end],
            "op": op,
            "before": before,
            "after": after,
        }))

    for i, cline in enumerate(clean_lines):
        if not cline.strip():
            continue
        base = offsets[i] if i < len(offsets) else 0

        # 1) return statements
        for m in _RETURN_RE.finditer(cline):
            expr = m.group(1)
            if expr is None:
                continue
            expr_body = expr.strip()
            if not expr_body or expr_body == default:
                continue
            expr_start_in_line = m.start(1) + (len(expr) - len(expr.lstrip()))
            start = base + expr_start_in_line
            end = start + len(expr_body)
            if sut_code[start:end] != expr_body:
                continue
            add(0, start, end, i, "return_replace", expr_body, default)

        # 2) comparison / boolean operators
        for m in cmp_re.finditer(cline):
            tok = m.group(0)
            after = _CMP_FLIP.get(tok)
            if not after:
                continue
            s_idx, e_idx = m.start(), m.end()
            if tok in ("<", ">"):
                prev_ch = cline[s_idx - 1] if s_idx > 0 else ""
                next_ch = cline[e_idx] if e_idx < len(cline) else ""
                if prev_ch in ("=", "-") or (prev_ch.isalpha() and next_ch.isalpha()):
                    continue
            start, end = base + s_idx, base + e_idx
            if sut_code[start:end] != tok:
                continue
            add(1, start, end, i, "operator_flip", tok, after)

        # 3) boolean literals
        for m in _BOOL_RE.finditer(cline):
            tok = m.group(0)
            after = _BOOL_FLIP[tok]
            start, end = base + m.start(), base + m.end()
            if sut_code[start:end] != tok:
                continue
            add(2, start, end, i, "literal_flip", tok, after)

        # 4) numeric literals
        for m in _NUM_RE.finditer(cline):
            tok = m.group(0)
            try:
                after = str(float(tok) + 1.0) if "." in tok else str(int(tok) + 1)
            except ValueError:
                continue
            start, end = base + m.start(), base + m.end()
            if sut_code[start:end] != tok:
                continue
            add(3, start, end, i, "literal_inc", tok, after)

        # 5) string literals -> empty string
        for m in _STR_RE.finditer(cline):
            tok = m.group(0)
            quote = tok[0]
            after = quote + quote
            if tok == after:
                continue
            start, end = base + m.start(), base + m.end()
            if sut_code[start:end] != tok:
                continue
            add(4, start, end, i, "string_empty", tok, after)

    candidates.sort(key=lambda c: (c[0], c[1]))
    return [site for _, _, site in candidates]


def extract_inferred_kill_sites(
    sut_code: str,
    language: str,
    max_sites: int = 1,
) -> list[dict[str, Any]]:
    """Deterministically extract candidate behavioral kill sites from clean SUT code."""
    if not isinstance(sut_code, str) or not sut_code or int(max_sites or 0) <= 0:
        return []
    selected: list[dict[str, Any]] = []
    taken: list[tuple[int, int]] = []
    for site in _enumerate_kill_candidates(sut_code, language):
        if len(selected) >= max_sites:
            break
        s, e = site["mut_char_span"]
        if any(not (e <= ts or s >= te) for ts, te in taken):
            continue
        selected.append(site)
        taken.append((s, e))
    return selected


# ---------------------------------------------------------------------------
# equivalence-risk classification
# ---------------------------------------------------------------------------

_CAPACITY_RE = re.compile(
    r"with_capacity|\.reserve\s*\(|EnsureCapacity|capacity|new\s+\w+\s*<[^>]*>\s*\(\s*[A-Za-z0-9_]+\s*\)",
    re.IGNORECASE,
)
_LOGGING_RE = re.compile(
    r"(?:\blog\.|\blogger\b|tracing::|\bdebug!|\binfo!|\bwarn!|ILogger|Console\.Write|console\.log|\bprint\s*\()"
)
_CLAMP_RE = re.compile(r"\bclamp\b|Math\.Min|Math\.Max|\.min\s*\(|\.max\s*\(|\bmin\s*\(|\bmax\s*\(")
_OPS_RE = re.compile(r"===|!==|==|!=|<=|>=|<|>")
_ZEROISH_RE = re.compile(r"(?<![A-Za-z0-9_])0(?:\.0+)?(?![A-Za-z0-9_])|\"\"|''")
_NEG_AFTER_RE = re.compile(
    r"^(?:None|null|undefined|false|default|empty(?:\s*\(\s*\))?|\[\]|\{\}|\"\"|''|Err\s*\(.*\))$",
    re.DOTALL,
)


def _is_string_literal(text: str) -> bool:
    t = text.strip()
    if len(t) < 2:
        return False
    for prefix in ("f", "r", "b", "$", "@"):
        if t.startswith(prefix) and len(t) > len(prefix) + 1:
            t = t[len(prefix):]
    return (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'"))


def _ops(text: str) -> list[str]:
    return _OPS_RE.findall(text or "")


def _strict_boundary_flip(before: str, after: str) -> bool:
    b_ops, a_ops = _ops(before), _ops(after)
    if not b_ops and not a_ops:
        return False
    pairs = {("<=", "<"), ("<", "<="), (">=", ">"), (">", ">=")}
    if len(b_ops) == len(a_ops) and b_ops != a_ops:
        if all((x, y) in pairs for x, y in zip(b_ops, a_ops)):
            return True
    return False


def classify_equivalence_bucket(site: dict[str, Any], sut_code: str | None = None) -> str:
    """Classify a site/diff into one of 7 deterministic equivalence-risk buckets."""
    before = str(site.get("before") or "")
    after = str(site.get("after") or "")
    op = str(site.get("op") or "").lower()
    text = f"{before} {after}"
    s_count = site.get("sut_s_count", site.get("S", site.get("s_count")))

    if _CAPACITY_RE.search(text):
        return "capacity_hint"
    if _LOGGING_RE.search(text):
        return "logging_telemetry"
    if _CLAMP_RE.search(text):
        return "idempotent_clamp"

    # whitespace-only / format string or message value changes
    if before != after:
        if before.strip() != after.strip() and re.sub(r"\s+", "", before) == re.sub(r"\s+", "", after):
            return "formatting_whitespace"
        if _is_string_literal(before) and _is_string_literal(after):
            return "formatting_whitespace"
        if op in ("format", "whitespace", "message", "string_message"):
            return "formatting_whitespace"

    norm_after = after.strip().rstrip(";").strip()
    norm_after = re.sub(r"^(?:return\s+)+", "", norm_after).strip()
    try:
        s_is_one = s_count is not None and int(s_count) == 1
    except (TypeError, ValueError):
        s_is_one = False
    if s_is_one and norm_after and _NEG_AFTER_RE.match(norm_after) and len(before.strip()) <= 80:
        return "early_guard_negative_test"

    if before != after:
        if (_ZEROISH_RE.search(before) or _ZEROISH_RE.search(after)) and _ops(before) != _ops(after):
            return "boundary_zero_equiv"

    return "likely_true_behavioral"


def _norm_code_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().rstrip(";").strip()


def _diff_leaves_code_identical(site: dict[str, Any], sut_code: str | None = None) -> bool:
    """True when the mutation text normalizes to the same code (incl. empty before diffs)."""
    before = str(site.get("before") or "")
    after = str(site.get("after") or "")
    if _norm_code_text(before) == _norm_code_text(after):
        return True
    if not isinstance(sut_code, str) or not sut_code:
        return False
    lines = sut_code.splitlines()
    rel = site.get("mut_rel_line")
    if rel is None and site.get("mut_line") is not None and site.get("sut_span"):
        try:
            rel = int(site["mut_line"]) - int(site["sut_span"][0])
        except (TypeError, ValueError, IndexError):
            rel = None
    if isinstance(rel, int) and 0 <= rel < len(lines):
        window = "\n".join(lines[max(0, rel - 1):min(len(lines), rel + 2)])
    else:
        window = sut_code
    n_window = _norm_code_text(window)
    n_before, n_after = _norm_code_text(before), _norm_code_text(after)
    if not n_before and n_after:
        return n_after in n_window
    if n_before and not n_after:
        return n_before not in n_window
    if n_before and n_after:
        return n_before not in n_window and n_after in n_window
    return False


def _test_text_of(row: dict[str, Any] | None, rec: dict[str, Any] | None, site: dict[str, Any] | None = None) -> str:
    parts: list[str] = []
    for src in (site or {}, rec or {}, row or {}):
        for key in ("test_id", "test_selector", "test_name", "test_code", "test_code_normalized", "test_source"):
            val = src.get(key)
            if isinstance(val, str) and val:
                parts.append(val)
    rec = rec or {}
    helpers = rec.get("inlined_helpers")
    if isinstance(helpers, list):
        parts.extend(str(h) for h in helpers if isinstance(h, str))
    return "\n".join(parts)


def _early_guard_return_lines(sut_code: str | None, language: str | None) -> list[int]:
    if not isinstance(sut_code, str) or not sut_code:
        return []
    clean = _strip_comments(sut_code, _norm_lang(language or ""))
    out: list[int] = []
    prev_nonempty: list[str] = []
    for i, line in enumerate(clean):
        s = line.strip()
        if not s:
            continue
        if re.search(r"\breturn\b", s):
            context = " ".join(prev_nonempty[-2:] + [s])
            if re.search(r"\bif\b", context) or re.search(r"\bif\b", s):
                out.append(i)
        prev_nonempty.append(s)
    return out


def classify_scrub_tag(
    site: dict[str, Any],
    sut_code: str | None = None,
    row: dict[str, Any] | None = None,
) -> str:
    """Deterministic 3-way scrub tag for a site record."""
    if str(site.get("verdict") or "").upper() != "SURVIVED":
        return "NA_KILLED"
    bucket = classify_equivalence_bucket(site, sut_code)
    if bucket in SCRUB_EQUIV_BUCKETS or _diff_leaves_code_identical(site, sut_code):
        return "EQUIVALENT_OR_BENIGN"
    if bucket == "early_guard_negative_test":
        return "OUT_OF_SCOPE_FOCUSED_TEST"
    rec = (row or {}).get("record") if isinstance((row or {}).get("record"), dict) else {}
    test_text = _test_text_of(row, rec, site)
    rel = site.get("mut_rel_line")
    lang = _norm_lang(site.get("language") or rec.get("language") or (row or {}).get("language") or "")
    guards = _early_guard_return_lines(sut_code, lang)
    try:
        mut_rel = int(rel) if rel is not None else None
    except (TypeError, ValueError):
        mut_rel = None
    post_guard = mut_rel is not None and any(mut_rel > g for g in guards)
    try:
        s_is_one = int(site.get("sut_s_count")) == 1
    except (TypeError, ValueError):
        s_is_one = False
    early_guard_flip = s_is_one and str(site.get("op") or "") == "return_replace" and mut_rel in guards
    if _NEG_TEST_RE.search(test_text):
        if post_guard or early_guard_flip:
            return "OUT_OF_SCOPE_FOCUSED_TEST"
    if early_guard_flip:
        return "OUT_OF_SCOPE_FOCUSED_TEST"
    return "TRUE_UNCHECKED_DEFECT"


# ---------------------------------------------------------------------------
# pool loading + site pool builder
# ---------------------------------------------------------------------------

def _import_hillclimb():
    v2_dir = str(ML_DIR / "v2")
    if v2_dir not in sys.path:
        sys.path.insert(0, v2_dir)
    import hillclimb  # type: ignore
    return hillclimb


def load_pool_with_stats(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Load pool via hillclimb.load_pool and attach raw stats/sac_counts/label."""
    hillclimb = _import_hillclimb()
    rows = hillclimb.load_pool(str(path))
    raw = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if len(raw) != len(rows):
        raise ValueError(f"pool row mismatch raw={len(raw)} loaded={len(rows)}")
    for row, src in zip(rows, raw):
        sac = dict(src.get("sac_counts") or {})
        stats = src.get("stats") or {}
        for key in ("S", "A", "C", "vb_valid", "ret_valid", "ret_survived", "del_assert_kills", "assert_kill_rate"):
            if key not in sac and key in stats:
                sac[key] = stats[key]
        row["sac_counts"] = sac
        row["stats"] = stats
        label = src.get("label") or src.get("verdict")
        if label is None:
            label = "DEFECT" if row.get("y") else "OK"
        row["label"] = str(label).upper()
    return rows


def _sac_counts(row: dict[str, Any]) -> dict[str, int]:
    sac = dict(row.get("sac_counts") or {})
    rec = row.get("record") if isinstance(row.get("record"), dict) else {}
    stats = row.get("stats") or rec.get("stats") or {}
    for key in ("S", "A", "C", "vb_valid", "ret_valid", "ret_survived"):
        if key not in sac and key in stats:
            sac[key] = stats[key]
    return {key: int(sac.get(key) or 0) for key in ("S", "A", "C", "vb_valid", "ret_valid", "ret_survived")}


def _norm_rel_path(path: Any) -> str:
    p = str(path or "").replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p


def _match_sut_entry(
    sut_entries: list[dict[str, Any]],
    mut_file: str,
    mut_line: int | None = None,
) -> dict[str, Any] | None:
    """Match a mutant file/line to a resolved_sut entry (suffix-tolerant, line-span aware)."""
    if not sut_entries:
        return None
    target = _norm_rel_path(mut_file)
    if target:
        matches = [
            entry for entry in sut_entries
            if (epath := _norm_rel_path(entry.get("path") or ""))
            and (epath == target or epath.endswith("/" + target) or target.endswith("/" + epath))
        ]
        if matches:
            if mut_line not in (None, ""):
                try:
                    mn = int(mut_line)
                except (TypeError, ValueError):
                    mn = None
                if mn is not None:
                    for entry in matches:
                        span = entry.get("line_span")
                        if isinstance(span, list | tuple) and len(span) == 2:
                            try:
                                lo, hi = int(span[0]), int(span[1])
                            except (TypeError, ValueError):
                                continue
                            if lo <= mn <= hi:
                                return entry
            return matches[0]
    if len(sut_entries) == 1:
        return sut_entries[0]
    return None


def _sut_span_of(rec: dict[str, Any], sut_entries: list[dict[str, Any]]) -> list[int] | None:
    for cand in (rec.get("sut_line_span"), (sut_entries[0].get("line_span") if sut_entries else None)):
        if isinstance(cand, list | tuple) and len(cand) == 2:
            try:
                lo, hi = int(cand[0]), int(cand[1])
                if lo > 0 and hi >= lo:
                    return [lo, hi]
            except (TypeError, ValueError):
                pass
    return None


def _site_record(
    row: dict[str, Any],
    *,
    sut_file: str,
    sut_span: list[int] | None,
    mut_line: int | None,
    mut_rel_line: int | None,
    mut_char_span: list[int] | None,
    op: str,
    before: str,
    after: str,
    verdict: str,
    provenance: str,
    test_id_override: str | None = None,
    sut_code: str | None = None,
) -> dict[str, Any]:
    rec = row.get("record") if isinstance(row.get("record"), dict) else {}
    sac = _sac_counts(row)
    test_id = test_id_override or rec.get("test_id") or rec.get("test_selector") or row.get("id") or ""
    site = {
        "row_id": str(row.get("id", "")),
        "repo_id": str(rec.get("repo_id") or row.get("repo_id") or ""),
        "language": _norm_lang(rec.get("language") or row.get("language") or ""),
        "test_id": str(test_id),
        "sut_file": str(sut_file or ""),
        "sut_span": list(sut_span) if sut_span else None,
        "mut_line": int(mut_line) if mut_line not in (None, "") else None,
        "mut_rel_line": int(mut_rel_line) if mut_rel_line is not None else None,
        "mut_char_span": list(mut_char_span) if mut_char_span else None,
        "op": str(op or "mutate"),
        "before": str(before or ""),
        "after": str(after or ""),
        "verdict": verdict,
        "provenance": provenance,
        "sut_s_count": sac["S"],
        "sut_a_count": sac["A"],
        "sut_c_count": sac["C"],
    }
    site["scrub_tag"] = (
        classify_scrub_tag(site, sut_code, row) if verdict == "SURVIVED" else "NA_KILLED"
    )
    return site


def _audit_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in EQUIV_BUCKETS}
    for site in entries:
        bucket = classify_equivalence_bucket(site)
        buckets[bucket].append(site)
    total = len(entries)
    out: dict[str, Any] = {"total": total, "buckets": {}}
    for bucket in EQUIV_BUCKETS:
        items = buckets[bucket]
        samples: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for site in sorted(items, key=lambda s: (str(s.get("row_id")), str(s.get("sut_file")), int(s.get("mut_rel_line") or 0))):
            sig = (str(site.get("op")), str(site.get("before")), str(site.get("after")))
            if sig in seen:
                continue
            seen.add(sig)
            samples.append({
                "row_id": site.get("row_id"),
                "language": site.get("language"),
                "sut_file": site.get("sut_file"),
                "mut_rel_line": site.get("mut_rel_line"),
                "op": site.get("op"),
                "before": str(site.get("before") or "")[:160],
                "after": str(site.get("after") or "")[:160],
                "sut_s_count": site.get("sut_s_count"),
                "provenance": site.get("provenance"),
                "equivalence_bucket": bucket,
            })
            if len(samples) >= 5:
                break
        out["buckets"][bucket] = {
            "count": len(items),
            "pct": round(100.0 * len(items) / total, 2) if total else 0.0,
            "samples": samples,
        }
    return out


def _load_contrastive_twin_rows(src: Any) -> list[dict[str, Any]]:
    if src in (None, "", []):
        return []
    if isinstance(src, (str, os.PathLike)):
        p = Path(src)
        if not p.exists():
            raise FileNotFoundError(f"contrastive-twins not found: {p}")
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [dict(t) for t in src if isinstance(t, dict)]


def _twin_parent_id(twin: dict[str, Any]) -> str:
    pid = twin.get("parent_id")
    if pid not in (None, ""):
        return str(pid)
    tid = str(twin.get("id") or "")
    return tid.split("::", 1)[0] if "::" in tid else tid


def audit_provenance_parity(sites: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure op/span provenance parity between SURVIVED (y=1) and KILLED (y=0) on mixed rows."""
    by_row: dict[str, dict[str, Any]] = {}
    for site in sites:
        if not isinstance(site, dict):
            continue
        rid = str(site.get("row_id") or "")
        verdict = str(site.get("verdict") or "").upper()
        if not rid or verdict not in ("SURVIVED", "KILLED"):
            continue
        tag = str(site.get("scrub_tag") or "")
        if tag in ("EQUIVALENT_OR_BENIGN", "OUT_OF_SCOPE_FOCUSED_TEST"):
            continue
        grp = by_row.setdefault(rid, {"verdicts": set(), "ops": {"SURVIVED": set(), "KILLED": set()},
                                      "spans": {"SURVIVED": [], "KILLED": []}, "items": [], "language": ""})
        grp["verdicts"].add(verdict)
        grp["ops"][verdict].add(str(site.get("op") or ""))
        grp["language"] = grp["language"] or _norm_lang(site.get("language") or "")
        grp["items"].append((verdict, str(site.get("op") or "")))
        span = site.get("mut_char_span")
        if isinstance(span, list | tuple) and len(span) == 2:
            try:
                length = int(span[1]) - int(span[0])
            except (TypeError, ValueError):
                length = 0
            if length > 0:
                grp["spans"][verdict].append(length)

    mixed = {rid: g for rid, g in by_row.items() if "SURVIVED" in g["verdicts"] and "KILLED" in g["verdicts"]}
    ops_y1: set[str] = set()
    ops_y0: set[str] = set()
    spans_y1: list[int] = []
    spans_y0: list[int] = []
    site_total = 0
    site_shared = 0
    by_language: dict[str, int] = defaultdict(int)
    for g in mixed.values():
        ops_y1 |= g["ops"]["SURVIVED"]
        ops_y0 |= g["ops"]["KILLED"]
        spans_y1.extend(g["spans"]["SURVIVED"])
        spans_y0.extend(g["spans"]["KILLED"])
        if g["language"]:
            by_language[g["language"]] += 1
    shared_ops = ops_y1 & ops_y0
    union = ops_y1 | ops_y0
    for g in mixed.values():
        for _verdict, op in g["items"]:
            site_total += 1
            if op in shared_ops:
                site_shared += 1
    med_y1 = float(statistics.median(spans_y1)) if spans_y1 else 0.0
    med_y0 = float(statistics.median(spans_y0)) if spans_y0 else 0.0
    return {
        "n_mixed_suts": len(mixed),
        "n_mixed_suts_by_language": dict(sorted(by_language.items())),
        "ops_y1": sorted(ops_y1),
        "ops_y0": sorted(ops_y0),
        "op_jaccard": round(len(shared_ops) / len(union), 6) if union else 0.0,
        "shared_op_site_frac": round(site_shared / site_total, 6) if site_total else 0.0,
        "median_span_len_y1": med_y1,
        "median_span_len_y0": med_y0,
        "span_len_ratio": round(med_y1 / med_y0, 6) if med_y0 else 0.0,
    }


def build_site_pool(
    rows: list[dict[str, Any]],
    *,
    canary_rows: list[dict[str, Any]] | None = None,
    exclude_repos: Any = (),
    include_inferred_kills: bool = True,
    contrastive_twins: Any = None,
    real_outcomes_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build per-mutant site records and equivalence audit from climb_cv pool rows."""
    excl = {str(x) for x in (exclude_repos or ()) if str(x)}
    kept_rows = [r for r in rows if _repo_id_of(r) not in excl]
    assert_zero_leakage(kept_rows, canary_rows or [], excl)

    sites: list[dict[str, Any]] = []
    audit_entries: list[dict[str, Any]] = []
    audit_entries_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    s1_defect_entries: list[dict[str, Any]] = []

    for row in kept_rows:
        rec = row.get("record") if isinstance(row.get("record"), dict) else {}
        label = str(row.get("label") or ("DEFECT" if row.get("y") else "OK")).upper()
        sac = _sac_counts(row)
        stats = row.get("stats") or rec.get("stats") or {}
        sut_entries = [s for s in (rec.get("resolved_sut") or []) if isinstance(s, dict)]
        sut_code = str(sut_entries[0].get("code") or "") if sut_entries else ""
        sut_span = _sut_span_of(rec, sut_entries)
        sut_path = str((sut_entries[0].get("path") if sut_entries else "") or "")
        sut_file_default = str(rec.get("sut_file_path") or sut_path or "")
        language = _norm_lang(rec.get("language") or row.get("language") or "")

        if real_outcomes_only:
            raw_outcomes = stats.get("all_mutant_outcomes")
            if raw_outcomes is None:
                raw_outcomes = (rec.get("stats") or {}).get("all_mutant_outcomes")
            for item in raw_outcomes or []:
                if not isinstance(item, dict):
                    continue
                raw_verdict = str(item.get("verdict") or "").upper()
                if raw_verdict not in ("SURVIVED", "ASSERT_KILL"):
                    continue
                mut_file = str(item.get("file") or "")
                entry = _match_sut_entry(sut_entries, mut_file, item.get("line"))
                entry_code = str((entry or {}).get("code") or sut_code)
                entry_span = (_sut_span_of({}, [entry]) or sut_span) if entry is not None else sut_span
                mut_line = item.get("line")
                try:
                    mut_line_int = int(mut_line) if mut_line not in (None, "") else None
                except (TypeError, ValueError):
                    mut_line_int = None
                before = str(item.get("before") or "")
                after = str(item.get("after") or "")
                rel = (mut_line_int - entry_span[0]) if (mut_line_int is not None and entry_span) else None
                span = align_mut_char_span(
                    entry_code, entry_span, mut_line_int, before, after, col_span=item.get("col_span")
                )
                is_survived = raw_verdict == "SURVIVED"
                site = _site_record(
                    row,
                    sut_file=_norm_rel_path(mut_file) or _norm_rel_path((entry or {}).get("path") or sut_file_default),
                    sut_span=entry_span,
                    mut_line=mut_line_int,
                    mut_rel_line=rel,
                    mut_char_span=span,
                    op=str(item.get("op") or "mutate"),
                    before=before,
                    after=after,
                    verdict="SURVIVED" if is_survived else "KILLED",
                    provenance="real_survivor" if is_survived else "real_assert_kill",
                    sut_code=entry_code,
                )
                sites.append(site)
                if is_survived:
                    audit_entries.append(site)
                    audit_entries_by_lang[language].append(site)
            continue

        # Source 1: logged surviving mutants
        raw_diffs = list(stats.get("surviving_diffs") or [])
        diffs = [d for d in raw_diffs if isinstance(d, dict)]
        logged_abs_lines: set[int] = set()
        logged_rel_lines: set[int] = set()
        for diff in diffs:
            line = diff.get("line")
            try:
                line_int = int(line) if line not in (None, "") else None
            except (TypeError, ValueError):
                line_int = None
            if line_int is not None:
                logged_abs_lines.add(line_int)
                if sut_span:
                    logged_rel_lines.add(line_int - sut_span[0])

        for diff in diffs:
            mut_line = diff.get("line")
            try:
                mut_line_int = int(mut_line) if mut_line not in (None, "") else None
            except (TypeError, ValueError):
                mut_line_int = None
            before = str(diff.get("before") or "")
            after = str(diff.get("after") or diff.get("replacement") or "")
            op = str(diff.get("op") or diff.get("genre") or diff.get("mutator") or "mutate")
            rel = (mut_line_int - sut_span[0]) if (mut_line_int is not None and sut_span) else None
            span = align_mut_char_span(sut_code, sut_span, mut_line_int, before=before) if sut_code else None
            site = _site_record(
                row,
                sut_file=str(diff.get("file") or sut_file_default),
                sut_span=sut_span,
                mut_line=mut_line_int,
                mut_rel_line=rel,
                mut_char_span=span,
                op=op,
                before=before,
                after=after,
                verdict="SURVIVED",
                provenance="logged_survivor",
                sut_code=sut_code,
            )
            sites.append(site)
            audit_entries.append(site)
            audit_entries_by_lang[language].append(site)
            if language in ("csharp", "rust") and sac["S"] == 1 and label == "DEFECT":
                s1_defect_entries.append(site)

        # Source 2: inferred S==0 kill sites
        if include_inferred_kills and sac["S"] == 0 and sac["A"] >= 1 and sut_code:
            cap = min(sac["A"], sac["vb_valid"] if sac["vb_valid"] > 0 else sac["A"])
            if cap > 0:
                for inferred in extract_inferred_kill_sites(sut_code, language, cap):
                    rel = inferred.get("mut_rel_line")
                    mut_line = (sut_span[0] + int(rel)) if (sut_span and rel is not None) else None
                    site = _site_record(
                        row,
                        sut_file=sut_file_default,
                        sut_span=sut_span,
                        mut_line=mut_line,
                        mut_rel_line=rel,
                        mut_char_span=inferred.get("mut_char_span"),
                        op=str(inferred.get("op") or "inferred"),
                        before=str(inferred.get("before") or ""),
                        after=str(inferred.get("after") or ""),
                        verdict="KILLED",
                        provenance="inferred_s0_kill",
                        sut_code=sut_code,
                    )
                    sites.append(site)
                    # inferred kills are not survivor diffs for equivalence audit

        def _ret_value_asserted() -> bool:
            for src in (rec, row, stats):
                taint = src.get("taint_signals") if isinstance(src, dict) else None
                if isinstance(taint, dict):
                    try:
                        if int(taint.get("sut_ret_value_assert_count") or 0) > 0:
                            return True
                    except (TypeError, ValueError):
                        pass
                if isinstance(src, dict):
                    try:
                        if int(src.get("sut_ret_value_assert_count") or 0) > 0:
                            return True
                    except (TypeError, ValueError):
                        pass
            return False

        # Source 3: intra-SUT mixed-row y=0 recovery
        if include_inferred_kills and sac["S"] >= 1 and sac["A"] >= 1 and sut_code:
            candidates = _enumerate_kill_candidates(sut_code, language)
            mixed_taken_spans: list[tuple[int, int]] = []
            mixed_covered_abs: set[int] = set(logged_abs_lines)
            mixed_covered_rel: set[int] = set(logged_rel_lines)

            def cand_abs_line(cand: dict[str, Any]) -> int | None:
                rel = cand.get("mut_rel_line")
                if rel is None:
                    return None
                return (sut_span[0] + int(rel)) if sut_span else int(rel)

            def is_logged(cand: dict[str, Any]) -> bool:
                a = cand_abs_line(cand)
                r = cand.get("mut_rel_line")
                return (a is not None and a in logged_abs_lines) or (
                    r is not None and int(r) in logged_rel_lines
                )

            def emit_mixed(cand: dict[str, Any], provenance: str) -> None:
                rel = cand.get("mut_rel_line")
                mut_line = (sut_span[0] + int(rel)) if (sut_span and rel is not None) else None
                site = _site_record(
                    row,
                    sut_file=sut_file_default,
                    sut_span=sut_span,
                    mut_line=mut_line,
                    mut_rel_line=rel,
                    mut_char_span=cand.get("mut_char_span"),
                    op=str(cand.get("op") or "inferred"),
                    before=str(cand.get("before") or ""),
                    after=str(cand.get("after") or ""),
                    verdict="KILLED",
                    provenance=provenance,
                    sut_code=sut_code,
                )
                sites.append(site)

            if sac["C"] == 0 and len(diffs) == sac["S"]:
                counts_match = len(candidates) == sac["S"] + sac["A"]
                ret_asserted = _ret_value_asserted()
                mixed_count = 0
                for cand in candidates:
                    if mixed_count >= sac["A"]:
                        break
                    if is_logged(cand):
                        continue
                    if not counts_match and not (ret_asserted and str(cand.get("op") or "") == "return_replace"):
                        continue
                    s, e = cand["mut_char_span"]
                    if any(not (e <= ts or s >= te) for ts, te in mixed_taken_spans):
                        continue
                    emit_mixed(cand, "inferred_mixed_kill")
                    mixed_taken_spans.append((s, e))
                    a = cand_abs_line(cand)
                    if a is not None:
                        mixed_covered_abs.add(a)
                    mixed_covered_rel.add(int(cand["mut_rel_line"]))
                    mixed_count += 1

            ret_gap = max(0, sac["ret_valid"] - sac["ret_survived"])
            if ret_gap > 0:
                ret_count = 0
                for cand in candidates:
                    if ret_count >= ret_gap:
                        break
                    if str(cand.get("op") or "") != "return_replace":
                        continue
                    if is_logged(cand):
                        continue
                    a = cand_abs_line(cand)
                    rel = cand.get("mut_rel_line")
                    if (a is not None and a in mixed_covered_abs) or (
                        rel is not None and int(rel) in mixed_covered_rel
                    ):
                        continue
                    s, e = cand["mut_char_span"]
                    if any(not (e <= ts or s >= te) for ts, te in mixed_taken_spans):
                        continue
                    emit_mixed(cand, "inferred_mixed_kill_ret")
                    mixed_taken_spans.append((s, e))
                    if a is not None:
                        mixed_covered_abs.add(a)
                    mixed_covered_rel.add(int(cand["mut_rel_line"]))
                    ret_count += 1

    # Source 4: optional contrastive twin flips (strictly climb_cv parents only)
    twin_rows = [] if real_outcomes_only else _load_contrastive_twin_rows(contrastive_twins)
    if twin_rows:
        climb_by_id = {_row_id_of(r): r for r in kept_rows if _row_id_of(r)}
        climb_repos = {_repo_id_of(r) for r in kept_rows if _repo_id_of(r)}
        twin_checks: list[dict[str, Any]] = []
        for twin in twin_rows:
            pid = _twin_parent_id(twin)
            rid = _repo_id_of(twin)
            twin_checks.append({"id": pid, "repo_id": rid})
            tid = _row_id_of(twin)
            if tid and tid != pid:
                twin_checks.append({"id": tid, "repo_id": rid})
        assert_zero_leakage(twin_checks, canary_rows or [], excl)

        for twin in twin_rows:
            pid = _twin_parent_id(twin)
            rid = _repo_id_of(twin)
            if pid not in climb_by_id or rid not in climb_repos:
                continue
            parent_row = climb_by_id[pid]
            parent_rec = parent_row.get("record") if isinstance(parent_row.get("record"), dict) else {}
            twin_rec = twin.get("record") if isinstance(twin.get("record"), dict) else {}
            raw_sut = (
                twin_rec.get("resolved_sut")
                or twin.get("resolved_sut")
                or parent_rec.get("resolved_sut")
                or []
            )
            sut_entries = [s for s in raw_sut if isinstance(s, dict)]
            if not sut_entries:
                continue
            sut_code = str(sut_entries[0].get("code") or "")
            language = _norm_lang(
                twin_rec.get("language")
                or twin.get("language")
                or parent_rec.get("language")
                or parent_row.get("language")
                or ""
            )
            candidates = extract_inferred_kill_sites(sut_code, language, 1)
            if not candidates:
                continue
            primary = candidates[0]
            twin_span = _sut_span_of(twin_rec, sut_entries) or _sut_span_of(parent_rec, sut_entries)
            sut_path = str(sut_entries[0].get("path") or "")
            twin_path = str(twin_rec.get("sut_file_path") or sut_path or parent_rec.get("sut_file_path") or "")
            parent_path = str(parent_rec.get("sut_file_path") or sut_path or twin_path)
            rel = primary.get("mut_rel_line")
            mut_line = (twin_span[0] + int(rel)) if (twin_span and rel is not None) else None
            parent_rec_tid = str(parent_rec.get("test_id") or parent_rec.get("test_selector") or "")
            parent_test_id = str(twin.get("parent_test_id") or parent_rec_tid or pid)
            twin_rec_tid = str(twin_rec.get("test_id") or twin_rec.get("test_selector") or "")
            twin_top_tid = str(twin.get("test_id") or "")
            if twin_top_tid:
                twin_test_id = twin_top_tid
            elif twin_rec_tid and twin_rec_tid != parent_test_id:
                twin_test_id = twin_rec_tid
            else:
                twin_test_id = str(twin.get("id") or twin_rec_tid or parent_test_id)
            common = {
                "sut_span": twin_span,
                "mut_line": mut_line,
                "mut_rel_line": rel,
                "mut_char_span": primary.get("mut_char_span"),
                "op": str(primary.get("op") or "return_replace"),
                "before": str(primary.get("before") or ""),
                "after": str(primary.get("after") or ""),
                "provenance": "contrastive_twin_flip",
                "sut_code": sut_code,
            }
            sites.append(_site_record(
                parent_row,
                sut_file=parent_path,
                verdict="KILLED",
                test_id_override=parent_test_id,
                **common,
            ))
            sites.append(_site_record(
                twin,
                sut_file=twin_path,
                verdict="SURVIVED",
                test_id_override=twin_test_id,
                **common,
            ))

    assert_zero_leakage(sites, canary_rows or [], excl)

    # deterministic audit extras
    scrub_overall = {tag: 0 for tag in SCRUB_TAGS}
    scrub_by_lang: dict[str, dict[str, int]] = {}
    for site in sites:
        if site.get("provenance") not in ("logged_survivor", "real_survivor"):
            continue
        tag = str(site.get("scrub_tag") or "")
        if tag not in scrub_overall:
            tag = "TRUE_UNCHECKED_DEFECT"
        scrub_overall[tag] += 1
        lang = str(site.get("language") or "")
        scrub_by_lang.setdefault(lang, {t: 0 for t in SCRUB_TAGS})[tag] += 1

    row_labels: dict[tuple[str, str], set[str]] = defaultdict(set)
    line_labels: dict[tuple[str, Any], set[str]] = defaultdict(set)
    line_rows: dict[tuple[str, Any], set[tuple[str, str]]] = defaultdict(set)
    row_lang: dict[tuple[str, str], str] = {}
    line_lang: dict[tuple[str, Any], str] = {}
    prov_lang_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for site in sites:
        lang = str(site.get("language") or "")
        prov = str(site.get("provenance") or "")
        prov_lang_counts[prov][lang] += 1
        label = str(site.get("verdict") or "")
        rk = (str(site.get("sut_file") or ""), str(site.get("row_id") or ""))
        row_labels[rk].add(label)
        row_lang[rk] = lang
        rel = site.get("mut_rel_line")
        lk = (str(site.get("sut_file") or ""), rel if rel is not None else str(site.get("row_id") or ""))
        line_labels[lk].add(label)
        line_lang[lk] = lang
        line_rows[lk].add(rk)
    dual_row_keys = {rk for rk, labs in row_labels.items() if "SURVIVED" in labs and "KILLED" in labs}
    dual_by_lang: dict[str, int] = defaultdict(int)
    for rk in dual_row_keys:
        dual_by_lang[row_lang[rk]] += 1
    for lk, labs in line_labels.items():
        if "SURVIVED" in labs and "KILLED" in labs and not (line_rows[lk] & dual_row_keys):
            dual_by_lang[line_lang[lk]] += 1
    prov_lang_out = {p: dict(sorted(d.items())) for p, d in sorted(prov_lang_counts.items())}
    dual_counts = {
        "overall": sum(dual_by_lang.values()),
        "by_language": dict(sorted(dual_by_lang.items())),
        "counts_by_provenance_and_language": prov_lang_out,
    }

    audit = {
        "schema": "v3_site_equiv_audit_v1",
        "overall": _audit_summary(audit_entries),
        "by_language": {lang: _audit_summary(items) for lang, items in sorted(audit_entries_by_lang.items())},
        "csharp_rust_s1_defects": _audit_summary(s1_defect_entries),
        "scrub_tag_counts": {
            "overall": scrub_overall,
            "by_language": {lang: scrub_by_lang[lang] for lang in sorted(scrub_by_lang)},
        },
        "dual_label_sut_counts": dual_counts,
        "counts_by_provenance_and_language": prov_lang_out,
        "provenance_parity": audit_provenance_parity(sites),
    }
    return sites, audit


def write_site_pool(path: str | os.PathLike[str], sites: list[dict[str, Any]]) -> None:
    p = Path(path)
    if p.parent:
        p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for site in sites:
            fh.write(json.dumps({k: site.get(k) for k in SITE_KEYS}, ensure_ascii=False) + "\n")


def write_audit(path: str | os.PathLike[str], audit: dict[str, Any]) -> None:
    p = Path(path)
    if p.parent:
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, help="v2 pool jsonl")
    ap.add_argument("--out", default="v3_site_pool_raw.jsonl", help="output site pool jsonl")
    ap.add_argument("--audit-out", default=None, help="equivalence pre-audit json path")
    ap.add_argument("--exclude-repos", default=None, help="text file or JSONL of forbidden repo_ids")
    ap.add_argument("--contrastive-twins", default=None, help="optional contrastive twins jsonl")
    ap.add_argument("--include-inferred-kills", dest="include_inferred_kills", action="store_true", default=True)
    ap.add_argument("--no-inferred-kills", dest="include_inferred_kills", action="store_false")
    ap.add_argument("--real-outcomes-only", action="store_true", help="emit only real mutator outcomes")
    ap.add_argument("--canary-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    hillclimb = _import_hillclimb()
    rows = load_pool_with_stats(args.pool)
    climb_mask, canary_mask = hillclimb.partition(rows, canary_frac=args.canary_frac, seed=args.seed)
    climb_rows = [r for r, m in zip(rows, climb_mask) if bool(m)]
    canary_rows = [r for r, m in zip(rows, canary_mask) if bool(m)]
    exclude_repos = load_exclude_repos(args.exclude_repos)

    assert_zero_leakage(climb_rows, canary_rows, ())
    sites, audit = build_site_pool(
        climb_rows,
        canary_rows=canary_rows,
        exclude_repos=exclude_repos,
        include_inferred_kills=args.include_inferred_kills,
        contrastive_twins=args.contrastive_twins,
        real_outcomes_only=args.real_outcomes_only,
    )
    write_site_pool(args.out, sites)
    if args.audit_out:
        write_audit(args.audit_out, audit)
    print(
        f"sites={len(sites)} logged_survivor={sum(s['provenance']=='logged_survivor' for s in sites)} "
        f"inferred_s0_kill={sum(s['provenance']=='inferred_s0_kill' for s in sites)} "
        f"inferred_mixed_kill={sum(s['provenance']=='inferred_mixed_kill' for s in sites)} "
        f"inferred_mixed_kill_ret={sum(s['provenance']=='inferred_mixed_kill_ret' for s in sites)} "
        f"contrastive_twin_flip={sum(s['provenance']=='contrastive_twin_flip' for s in sites)} "
        f"audit_total={audit['overall']['total']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
