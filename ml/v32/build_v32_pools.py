#!/usr/bin/env python3
"""Build leak-firewalled v3.2 ML training pools across Python, TypeScript, C#, and Rust.

Emits under --out-dir:
  - v32_stage1_pool.jsonl       Unified 4-language test-level records with v3.2 vector check
  - v32_contrastive_twins.jsonl Weakened-assertion DEFECT twins paired with OK Stage-1 parents
  - v32_site_pool_e1.jsonl      E=1 reached-only mutant site pool (Py/TS base + C#/Rust harvest)
  - v32_matrices_bench.jsonl    Multi-test (sibling_count >= 2) kill-matrix benchmark rows
  - v32_pool_summary.json       Counts, firewall audit, and before_empty_only leak audit

All emitted files strictly exclude blocked repos/owners/SHA-256 digests and the locked
hillclimb canary_dev partition (seed=0, canary_frac=0.2).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ML_DIR = HERE.parent
REPO_ROOT = ML_DIR.parent
V2_DIR = ML_DIR / "v2"
MINING_DIR = ML_DIR / "mining"
for _p in (str(V2_DIR), str(MINING_DIR), str(ML_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import catalog_v32_compiled as cat  # noqa: E402
import contrastive_pairs as cp  # noqa: E402
import hillclimb  # noqa: E402
import v2_features  # noqa: E402

LANG_ALIASES = {
    "py": "python",
    "python": "python",
    "cs": "csharp",
    "c#": "csharp",
    "csharp": "csharp",
    "ts": "typescript",
    "tsx": "typescript",
    "js": "typescript",
    "jsx": "typescript",
    "typescript": "typescript",
    "javascript": "typescript",
    "rs": "rust",
    "rust": "rust",
}

EXPECTED_FEATURE_DIM = 51
DEFAULT_MANIFEST = ML_DIR / "splits" / "v2_holdout_manifest.json"

_CANNOT_FAIL_PATTERNS = (
    re.compile(r"\bassert!\s*\(\s*true\s*(?:,|\))", re.IGNORECASE),
    re.compile(r"\bAssert\.(?:True|IsTrue)\s*\(\s*true\s*(?:,|\))", re.IGNORECASE),
    re.compile(r"\bAssert\.(?:False|IsFalse)\s*\(\s*false\s*(?:,|\))", re.IGNORECASE),
    re.compile(r"(?m)^\s*assert\s+True\s*(?:,.*)?$"),
    re.compile(r"\bexpect\s*\(\s*true\s*\)\s*\.\s*toBe\s*\(\s*true\s*\)"),
)


def norm_lang(value: Any) -> str:
    raw = str(value or "").strip().lower()
    return LANG_ALIASES.get(raw, raw)


def norm_repo(value: Any) -> str:
    return cat.normalize_repo_id(str(value or "")).strip()


def norm_repo_lower(value: Any) -> str:
    return norm_repo(value).lower()


def owner_fold(repo_id: str, n_folds: int = 5) -> int:
    low = norm_repo_lower(repo_id)
    owner = low.split("/", 1)[0] if "/" in low else low
    digest = hashlib.sha256(owner.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % n_folds


def _resolve_fold(
    repo_id: str,
    repo_folds: dict[str, int],
    explicit_fold: Any = None,
    n_folds: int = 5,
) -> int:
    low = norm_repo_lower(repo_id)
    if low in repo_folds:
        return repo_folds[low]
    if explicit_fold is not None and explicit_fold != "":
        try:
            fv = int(explicit_fold)
            if 0 <= fv < n_folds:
                repo_folds[low] = fv
                return fv
        except (TypeError, ValueError):
            pass
    fv = owner_fold(repo_id, n_folds=n_folds)
    repo_folds[low] = fv
    return fv


def _blocked_reason_strict(repo_id: str, blocked: cat.BlockedSets) -> str | None:
    """Check owner, repo, and SHA-256 disjointness without generic repo-name false positives."""
    low = norm_repo_lower(repo_id)
    if not low:
        return "empty_repo_id"
    if low in blocked.repos:
        return "blocked_repo"
    if cat.sha256_hex(low) in blocked.repo_sha256:
        return "blocked_repo_sha256"
    if "/" in low:
        owner = low.split("/", 1)[0]
        if owner in blocked.owners:
            return "blocked_owner"
        if cat.sha256_hex(owner) in blocked.owner_sha256:
            return "blocked_owner_sha256"
    else:
        if low in blocked.owners:
            return "blocked_owner"
        if cat.sha256_hex(low) in blocked.owner_sha256:
            return "blocked_owner_sha256"
    return None


def load_blocked_sets(
    *,
    holdout_manifest: Path | None = None,
    holdout_eval_dir: Path | None = None,
    blocked_owners_file: Path | None = None,
) -> cat.BlockedSets:
    """Load blocked repos, owners, and SHA-256 digests from configured firewall sources."""
    return cat.load_blocked_sets(
        manifest_path=holdout_manifest,
        holdout_eval_dir=holdout_eval_dir,
        blocked_owners_file=blocked_owners_file,
    )


def assert_disjoint(
    rows: list[dict[str, Any]],
    blocked: cat.BlockedSets,
    canary_repos: set[str],
    canary_ids: set[str],
    dataset_name: str,
) -> dict[str, int]:
    """Hard-assert zero owner, repo, SHA-256, or canary_dev overlap."""
    blocked_hits = 0
    canary_repo_hits = 0
    canary_id_hits = 0
    for row in rows:
        repo = row.get("repo_id") or (row.get("record") or {}).get("repo_id") or ""
        low = norm_repo_lower(repo)
        reason = _blocked_reason_strict(repo, blocked)
        if reason is not None:
            blocked_hits += 1
            raise RuntimeError(f"firewall violation in {dataset_name}: repo={low} reason={reason}")
        if low and low in canary_repos:
            canary_repo_hits += 1
            raise RuntimeError(f"canary repo leak in {dataset_name}: repo={low}")
        for key in ("id", "parent_id", "row_id"):
            val = row.get(key)
            if val is not None and str(val) in canary_ids:
                canary_id_hits += 1
                raise RuntimeError(f"canary id leak in {dataset_name}: {key}={val}")
    return {
        "blocked_overlap": blocked_hits,
        "canary_repo_overlap": canary_repo_hits,
        "canary_id_overlap": canary_id_hits,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".tmp.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(tmp_name, path)
        tmp_name = ""
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _batch_reextract(
    rows: list[dict[str, Any]],
    reextract_bin: Path,
    *,
    chunk_size: int = 500,
) -> list[dict[str, Any]]:
    """Re-extract record static/taint signals in chunks via `test-audit --reextract-records`."""
    if not rows:
        return []
    out_rows: list[dict[str, Any]] = []
    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        payload = "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in chunk
        )
        proc = subprocess.run(
            [str(reextract_bin), "--reextract-records"],
            input=payload,
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"reextract failed rc={proc.returncode}: {proc.stderr[:500]}"
            )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if len(lines) != len(chunk):
            raise RuntimeError(
                f"reextract row count mismatch in={len(chunk)} out={len(lines)}"
            )
        for orig, ln in zip(chunk, lines):
            parsed = json.loads(ln)
            new_rec = parsed.get("record") if isinstance(parsed.get("record"), dict) else parsed
            merged = dict(orig)
            merged["record"] = new_rec
            out_rows.append(merged)
    return out_rows


def _verify_v32_vectors(rows: list[dict[str, Any]], dataset_name: str) -> int:
    dim = len(v2_features.V32_CLEAN_FEATURE_NAMES)
    if dim != EXPECTED_FEATURE_DIM:
        raise RuntimeError(f"expected {EXPECTED_FEATURE_DIM} v32 features, got {dim}")
    checked = 0
    for idx, row in enumerate(rows):
        rec = row.get("record") or row
        vec = v2_features.v32_clean_vector(rec)
        if vec.shape != (EXPECTED_FEATURE_DIM,):
            raise RuntimeError(
                f"{dataset_name}[{idx}] vector shape {vec.shape} != ({EXPECTED_FEATURE_DIM},)"
            )
        if not np.all(np.isfinite(vec)):
            raise RuntimeError(
                f"{dataset_name}[{idx}] id={row.get('id')} has non-finite v32 feature value"
            )
        checked += 1
    return checked


def _has_cannot_fail_pattern(code: str) -> bool:
    return any(pat.search(code) for pat in _CANNOT_FAIL_PATTERNS)


def _fallback_weaken_csharp(code: str) -> tuple[str, list[dict[str, Any]]]:
    """Fallback weakening for C# FluentAssertions Should().Be / Should().BeEquivalentTo."""
    replacements = []
    i = 0
    while i < len(code):
        idx = code.find(".Should()", i)
        if idx < 0:
            break
        j = idx + len(".Should()")
        while j < len(code) and code[j].isspace():
            j += 1
        matched = None
        for method in ("BeEquivalentTo", "Be"):
            if code.startswith("." + method + "(", j):
                matched = method
                break
        if matched is None:
            i = idx + len(".Should()")
            continue
        open_idx = j + 1 + len(matched)
        end = cp._scan_balanced(code, open_idx)
        if end is None:
            i = open_idx
            continue
        after = ".Should().NotBeNull()"
        replacements.append(
            (
                idx,
                end,
                after,
                {
                    "line": code[:idx].count("\n") + 1,
                    "op": f"cs_fallback_should_{matched}_to_notnull",
                    "before": code[idx:end],
                    "after": after,
                },
            )
        )
        i = end
    if not replacements:
        return code, []
    return cp._apply_nonoverlapping_replacements(code, replacements)


def _fallback_weaken_rust(code: str) -> tuple[str, list[dict[str, Any]]]:
    """Fallback weakening for Rust assert_eq!/assert_ne! macros with whitespace or formatting."""
    replacements = []
    pat = re.compile(r"\b(assert_eq|assert_ne)\s*!\s*\(")
    pos = 0
    while True:
        m = pat.search(code, pos)
        if not m:
            break
        name = m.group(1)
        start = m.start()
        open_idx = m.end() - 1
        end = cp._scan_balanced(code, open_idx)
        if end is None:
            pos = m.end()
            continue
        args = cp._split_top_args(code[open_idx + 1 : end - 1])
        if len(args) >= 2:
            actual = cp._pick_rust_actual(args[0], args[1])
            rep_end, has_semi = cp._consume_trailing_semi(code, end)
            after = f"let _ = {actual};" if has_semi else f"{{ let _ = {actual}; }}"
            replacements.append(
                (
                    start,
                    rep_end,
                    after,
                    {
                        "line": code[:start].count("\n") + 1,
                        "op": f"rs_fallback_{name}_to_let_discard",
                        "before": code[start:rep_end],
                        "after": after,
                    },
                )
            )
        pos = end
    if not replacements:
        return code, []
    return cp._apply_nonoverlapping_replacements(code, replacements)


def _weaken_with_fallbacks(code: str, language: str) -> tuple[str, list[dict[str, Any]]]:
    weakened, edits = cp.weaken_test_code(code, language)
    if edits and weakened != code:
        return weakened, edits
    lang = norm_lang(language)
    if lang == "csharp":
        return _fallback_weaken_csharp(code)
    if lang == "rust":
        return _fallback_weaken_rust(code)
    return code, []


def _extract_sut_code_index(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[tuple[int, int, str]]]:
    """Build (repo_lower, path) -> [(line_start, line_end, code), ...] lookup from records."""
    index: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    seen: set[tuple[str, str, int, int]] = set()
    for row in rows:
        rec = row.get("record") or row
        if not isinstance(rec, dict):
            continue
        repo_low = norm_repo_lower(row.get("repo_id") or rec.get("repo_id") or "")
        for entry in (rec.get("resolved_sut") or []) + (rec.get("resolved_sut_callees") or []):
            if not isinstance(entry, dict):
                continue
            code = entry.get("code")
            path = str(entry.get("path") or rec.get("sut_file_path") or "").strip()
            span = entry.get("line_span") or rec.get("sut_line_span")
            if not isinstance(code, str) or not code or not path or not isinstance(span, list) or len(span) != 2:
                continue
            try:
                ls, le = int(span[0]), int(span[1])
            except (TypeError, ValueError):
                continue
            key = (repo_low, path, ls, le)
            if key in seen:
                continue
            seen.add(key)
            index[(repo_low, path)].append((ls, le, code))
    return index


def _recover_before_line(
    sut_index: dict[tuple[str, str], list[tuple[int, int, str]]],
    repo_id: str,
    sut_file: str,
    mut_line: Any,
    sut_span: Any = None,
) -> str:
    if mut_line is None:
        return ""
    try:
        line_no = int(mut_line)
    except (TypeError, ValueError):
        return ""
    repo_low = norm_repo_lower(repo_id)
    candidates = sut_index.get((repo_low, sut_file)) or []
    span_pair = None
    if isinstance(sut_span, (list, tuple)) and len(sut_span) == 2:
        try:
            span_pair = (int(sut_span[0]), int(sut_span[1]))
        except (TypeError, ValueError):
            span_pair = None
    ordered = sorted(
        candidates,
        key=lambda item: (0 if span_pair and (item[0], item[1]) == span_pair else 1, item[0]),
    )
    for ls, le, code in ordered:
        if ls <= line_no <= le:
            lines = code.splitlines()
            rel = line_no - ls
            if 0 <= rel < len(lines):
                return lines[rel].strip()
    return ""


def _roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC with average tie handling (Mann-Whitney U)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[order[j]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def audit_before_empty_leak(sites: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit whether `before == ''` leaks the y_survived label."""
    if not sites:
        return {"auc": None, "n_empty": 0, "n_nonempty": 0, "pass": True, "reason": "empty_pool"}
    flags = np.array([1.0 if not str(s.get("before") or "").strip() else 0.0 for s in sites])
    ys = np.array([int(s["y_survived"]) for s in sites], dtype=np.int64)
    n_empty = int(np.sum(flags == 1.0))
    n_nonempty = int(np.sum(flags == 0.0))
    n_pos = int(np.sum(ys == 1))
    n_neg = int(np.sum(ys == 0))
    if n_empty == 0 or n_nonempty == 0 or n_pos == 0 or n_neg == 0:
        return {
            "auc": None,
            "n_empty": n_empty,
            "n_nonempty": n_nonempty,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pass": True,
            "reason": "insufficient_strata",
        }
    auc = float(_roc_auc_binary(ys, flags))
    return {
        "auc": round(auc, 6),
        "n_empty": n_empty,
        "n_nonempty": n_nonempty,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pass": bool(abs(auc - 0.5) < 0.05),
        "reason": "ok" if abs(auc - 0.5) < 0.05 else "before_empty_leak_detected",
    }


def _extract_sac_counts(row: dict[str, Any]) -> dict[str, Any]:
    rec = row.get("record") or {}
    raw = row.get("sac_counts") or row.get("stats") or rec.get("stats") or {}
    s_val = int(raw.get("S", 0) or 0)
    s_nb = int(raw.get("S_non_benign", s_val) or 0)
    a_val = int(raw.get("A", 0) or 0)
    c_val = int(raw.get("C", 0) or 0)
    kr = raw.get("assert_kill_rate")
    if kr is None and (s_nb + a_val) > 0:
        kr = round(a_val / (s_nb + a_val), 6)
    return {
        "S": s_val,
        "S_non_benign": s_nb,
        "A": a_val,
        "C": c_val,
        "assert_kill_rate": kr,
    }


def _normalize_span(span: Any) -> list[int]:
    if isinstance(span, (list, tuple)) and len(span) == 2:
        try:
            return [int(span[0]), int(span[1])]
        except (TypeError, ValueError):
            pass
    return []


def _rel_line(mut_line: Any, sut_span: list[int]) -> int | None:
    if mut_line is None or len(sut_span) != 2:
        return None
    try:
        ml = int(mut_line)
    except (TypeError, ValueError):
        return None
    if ml >= sut_span[0]:
        return ml - sut_span[0] + 1
    return None


def _count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    c = Counter(str(r.get(key)) for r in rows)
    return {k: c[k] for k in sorted(c)}


def _count_lang_fold(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        out[str(r.get("language") or "unknown")][str(r.get("fold"))] += 1
    return {lang: {f: cnt[f] for f in sorted(cnt)} for lang, cnt in sorted(out.items())}


def build_pools(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir).resolve()
    holdout_manifest = Path(args.holdout_manifest) if args.holdout_manifest else None
    holdout_eval_dir = Path(args.holdout_eval_dir) if args.holdout_eval_dir else None
    blocked_owners_file = Path(args.blocked_owners_file) if args.blocked_owners_file else None
    reextract_bin = Path(args.reextract_bin) if args.reextract_bin else None
    if reextract_bin is not None and not reextract_bin.is_file():
        raise SystemExit(f"--reextract-bin not found: {reextract_bin}")

    blocked = load_blocked_sets(
        holdout_manifest=holdout_manifest,
        holdout_eval_dir=holdout_eval_dir,
        blocked_owners_file=blocked_owners_file,
    )

    canary_repos: set[str] = set()
    canary_ids: set[str] = set()
    repo_folds: dict[str, int] = {}
    blocked_dropped = Counter()
    canary_dropped = Counter()

    # 1. Load base pool and strictly exclude locked canary_dev partition (seed=0, frac=0.2).
    raw_base_rows: list[dict[str, Any]] = []
    if args.base_pool:
        base_path = Path(args.base_pool)
        if base_path.is_file():
            raw_base_rows = _read_jsonl(base_path)
            part_inputs = []
            for idx, r in enumerate(raw_base_rows):
                rec = r.get("record") or r
                rid = norm_repo_lower(r.get("repo_id") or rec.get("repo_id") or "")
                part_inputs.append(
                    {
                        "id": str(r.get("id") or r.get("test_id") or idx),
                        "repo_id": rid,
                    }
                )
            if part_inputs:
                _climb_mask, canary_mask = hillclimb.partition(part_inputs, canary_frac=0.2, seed=0)
                for p_row, is_canary in zip(part_inputs, canary_mask):
                    if is_canary:
                        canary_repos.add(p_row["repo_id"])
                        canary_ids.add(p_row["id"])

    stage1_rows: list[dict[str, Any]] = []
    stage1_seen: dict[tuple[str, str, str], int] = {}
    all_sut_source_rows: list[dict[str, Any]] = []

    def _add_stage1(entry: dict[str, Any]) -> None:
        rec = entry["record"]
        selector = str(rec.get("test_selector") or rec.get("test_id") or entry["id"])
        key = (norm_repo_lower(entry["repo_id"]), entry["language"], selector)
        if key in stage1_seen:
            stage1_rows[stage1_seen[key]] = entry
        else:
            stage1_seen[key] = len(stage1_rows)
            stage1_rows.append(entry)

    for idx, r in enumerate(raw_base_rows):
        rec = copy.deepcopy(r.get("record") if isinstance(r.get("record"), dict) else r)
        repo_id = norm_repo(r.get("repo_id") or rec.get("repo_id") or "")
        repo_low = repo_id.lower()
        row_id = str(r.get("id") or r.get("test_id") or f"{repo_low}::{idx}")
        if _blocked_reason_strict(repo_id, blocked) is not None:
            blocked_dropped["base_pool"] += 1
            continue
        if repo_low in canary_repos or row_id in canary_ids:
            canary_dropped["base_pool"] += 1
            continue
        lang = norm_lang(r.get("language") or rec.get("language"))
        rec["language"] = lang
        rec["repo_id"] = repo_id
        fold = _resolve_fold(repo_id, repo_folds, r.get("fold", rec.get("fold")))
        sac = _extract_sac_counts(r)
        if "y" in r and r["y"] is not None:
            y_val: int | None = int(r["y"])
        else:
            lbl = str(r.get("label") or "").upper()
            y_val = 1 if lbl == "DEFECT" else 0 if lbl == "OK" else None
        raw_slice = str(
            r.get("slice") or r.get("sampling_slice") or r.get("selection_slice") or "random_control"
        )
        slice_name = "suspicious" if raw_slice == "suspicious" else (
            "random_control" if raw_slice in ("random_control", "dev_pool") else raw_slice
        )
        entry = {
            "id": row_id,
            "repo_id": repo_id,
            "language": lang,
            "fold": fold,
            "y": y_val,
            "slice": slice_name,
            "sac_counts": sac,
            "record": rec,
        }
        if r.get("is_mixed_sut"):
            entry["is_mixed_sut"] = True
            entry["assert_kill_rate"] = sac.get("assert_kill_rate")
        all_sut_source_rows.append(entry)
        _add_stage1(entry)

    # 2. Load harvested C#/Rust pairs JSONLs.
    pair_files = [Path(p) for p in (args.cs_pairs or []) + (args.rs_pairs or [])]
    harvested_pair_rows: list[dict[str, Any]] = []
    for pf in pair_files:
        if not pf.is_file():
            raise SystemExit(f"pairs file not found: {pf}")
        for idx, r in enumerate(_read_jsonl(pf)):
            rec = copy.deepcopy(r.get("record"))
            if not isinstance(rec, dict):
                continue
            repo_id = norm_repo(r.get("repo_id") or rec.get("repo_id") or "")
            repo_low = repo_id.lower()
            selector = str(r.get("test_selector") or rec.get("test_selector") or rec.get("test_id") or idx)
            row_id = str(r.get("id") or f"{repo_id}::{norm_lang(r.get('language') or rec.get('language'))}::{selector}")
            if _blocked_reason_strict(repo_id, blocked) is not None:
                blocked_dropped["harvest_pairs"] += 1
                continue
            if repo_low in canary_repos or row_id in canary_ids:
                canary_dropped["harvest_pairs"] += 1
                continue
            lang = norm_lang(r.get("language") or rec.get("language"))
            rec["language"] = lang
            rec["repo_id"] = repo_id
            fold = _resolve_fold(repo_id, repo_folds, r.get("fold"))
            sac = _extract_sac_counts(r)
            label = str(r.get("label") or "").upper()
            is_mixed = bool(r.get("is_mixed_sut")) or label == "MIXED"
            harvested_pair_rows.append(
                {
                    "raw": r,
                    "repo_id": repo_id,
                    "language": lang,
                    "fold": fold,
                    "selector": selector,
                    "sac_counts": sac,
                    "record": rec,
                    "label": label,
                    "is_mixed_sut": is_mixed,
                }
            )
            all_sut_source_rows.append({"repo_id": repo_id, "record": rec})

            if label == "OK":
                y_val = 0
            elif label == "DEFECT":
                y_val = 1
            elif label == "MIXED":
                y_val = 1 if sac["S_non_benign"] >= 2 else None
            else:
                continue

            entry = {
                "id": row_id,
                "repo_id": repo_id,
                "language": lang,
                "fold": fold,
                "y": y_val,
                "slice": "v32_compiled",
                "sac_counts": sac,
                "record": rec,
            }
            if label == "MIXED" or is_mixed:
                entry["is_mixed_sut"] = True
                entry["assert_kill_rate"] = sac.get("assert_kill_rate")
            _add_stage1(entry)

    # Optionally re-extract Stage-1 records with v3.2 binary.
    if reextract_bin is not None and stage1_rows:
        stage1_rows = _batch_reextract(stage1_rows, reextract_bin)

    stage1_vec_checked = _verify_v32_vectors(stage1_rows, "v32_stage1_pool")

    # 3. Generate contrastive twins from verified OK (S == 0 && A >= 1) Stage-1 parents.
    twins: list[dict[str, Any]] = []
    twin_stats = {
        "eligible_parents": 0,
        "skipped_unchanged": 0,
        "skipped_cannot_fail": 0,
        "capped_by_limit": 0,
        "cannot_fail_after_reextract": 0,
        "by_weakening_kind": Counter(),
    }
    candidates_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in stage1_rows:
        if bool(((row.get("record") or {}).get("static_signals") or {}).get("cannot_fail")):
            continue
        sac = row.get("sac_counts") or {}
        if row.get("y") == 0 and int(sac.get("S", 0) or 0) == 0 and int(sac.get("A", 0) or 0) >= 1:
            candidates_by_lang[row["language"]].append(row)

    max_twins = int(args.max_twins_per_lang or 0)
    for lang in sorted(candidates_by_lang):
        cands = candidates_by_lang[lang]
        cands.sort(
            key=lambda r: hashlib.sha256(f"{args.seed}:{r['id']}".encode("utf-8")).hexdigest()
        )
        emitted_lang = 0
        for parent in cands:
            if max_twins > 0 and emitted_lang >= max_twins:
                twin_stats["capped_by_limit"] += 1
                continue
            twin_stats["eligible_parents"] += 1
            code = str((parent.get("record") or {}).get("test_code_normalized") or "")
            if not code.strip():
                twin_stats["skipped_unchanged"] += 1
                continue
            weakened, edits = _weaken_with_fallbacks(code, lang)
            if not edits or weakened == code:
                twin_stats["skipped_unchanged"] += 1
                continue
            if _has_cannot_fail_pattern(weakened):
                twin_stats["skipped_cannot_fail"] += 1
                continue
            twin_rec = copy.deepcopy(parent["record"])
            twin_rec["test_code_normalized"] = weakened
            ops = sorted({str(e.get("op") or "unknown") for e in edits})
            weak_kind = "+".join(ops)
            twin_stats["by_weakening_kind"][weak_kind] += 1
            twin = {
                "id": f"{parent['id']}::weak_twin",
                "parent_id": parent["id"],
                "repo_id": parent["repo_id"],
                "language": lang,
                "fold": parent["fold"],
                "record": twin_rec,
                "parent_y": 0,
                "twin_y": 1,
                "weakening_kind": weak_kind,
                "weakening_edits": edits,
            }
            twins.append(twin)
            emitted_lang += 1

    if reextract_bin is not None and twins:
        twins = _batch_reextract(twins, reextract_bin)
        cf_hits = [
            t["id"]
            for t in twins
            if bool(((t.get("record") or {}).get("static_signals") or {}).get("cannot_fail"))
        ]
        twin_stats["cannot_fail_after_reextract"] = len(cf_hits)
        if cf_hits:
            raise RuntimeError(
                f"cannot_fail==True detected in {len(cf_hits)} weakened twins after reextract: {cf_hits[:5]}"
            )

    twins_vec_checked = _verify_v32_vectors(twins, "v32_contrastive_twins")

    # 4. Build SUT code index for `before` line recovery.
    sut_index = _extract_sut_code_index(all_sut_source_rows)

    # 5. Build E=1 reached-only site pool (Py/TS base + C#/Rust pairs & matrices).
    site_dedup: dict[tuple[str, str, str, tuple[int, ...], int, str, str], dict[str, Any]] = {}
    site_outcome_sets: dict[tuple[str, str, str, tuple[int, ...], int, str, str], dict[str, int]] = defaultdict(
        lambda: {"survived": 0, "killed": 0}
    )

    def _register_site(site: dict[str, Any]) -> None:
        sut_span = _normalize_span(site.get("sut_span"))
        mut_line = int(site.get("mut_line")) if site.get("mut_line") is not None else -1
        dedup_key = (
            str(site["sut_group_id"]),
            norm_repo_lower(site["repo_id"]),
            str(site.get("sut_file") or ""),
            tuple(sut_span),
            mut_line,
            str(site.get("op") or ""),
            str(site.get("after") or ""),
        )
        y_surv = int(site["y_survived"])
        if y_surv == 1:
            site_outcome_sets[dedup_key]["survived"] += 1
        else:
            site_outcome_sets[dedup_key]["killed"] += 1

        existing = site_dedup.get(dedup_key)
        if existing is None:
            site_dedup[dedup_key] = site
            return
        # Prefer non-empty `before` text when merging duplicate site observations.
        if not str(existing.get("before") or "").strip() and str(site.get("before") or "").strip():
            existing["before"] = site["before"]
        # Order-independent resolution: ASSERT_KILL wins if any test killed this mutant.
        counts = site_outcome_sets[dedup_key]
        if counts["killed"] > 0:
            existing["y_survived"] = 0
            existing["outcome"] = "ASSERT_KILL"
            existing["verdict"] = "KILLED"
            existing["scrub_tag"] = "NA_KILLED"
            existing["provenance"] = "real_assert_kill"

    # 5a. Optional base Py/TS real site pool.
    if args.base_site_pool:
        base_site_path = Path(args.base_site_pool)
        if base_site_path.is_file():
            for r in _read_jsonl(base_site_path):
                repo_id = norm_repo(r.get("repo_id") or "")
                repo_low = repo_id.lower()
                if _blocked_reason_strict(repo_id, blocked) is not None:
                    blocked_dropped["base_site_pool"] += 1
                    continue
                if repo_low in canary_repos or str(r.get("row_id") or "") in canary_ids:
                    canary_dropped["base_site_pool"] += 1
                    continue
                if r.get("benign_tag") is not None:
                    continue
                scrub = str(r.get("scrub_tag") or "").upper()
                if scrub in ("EQUIVALENT_OR_BENIGN", "OUT_OF_SCOPE_FOCUSED_TEST"):
                    continue
                raw_verdict = str(r.get("verdict") or "").upper()
                if raw_verdict == "SURVIVED":
                    y_surv = 1
                    outcome = "TRUE_UNCHECKED_DEFECT"
                    verdict_norm = "SURVIVED"
                elif raw_verdict in ("KILLED", "ASSERT_KILL"):
                    y_surv = 0
                    outcome = "ASSERT_KILL"
                    verdict_norm = "KILLED"
                else:
                    continue
                sut_file = str(r.get("sut_file") or "")
                sut_span = _normalize_span(r.get("sut_span"))
                mut_line = r.get("mut_line")
                before = str(r.get("before") or "")
                if not before.strip():
                    before = _recover_before_line(sut_index, repo_id, sut_file, mut_line, sut_span)
                fold = _resolve_fold(repo_id, repo_folds, r.get("fold"))
                site = dict(r)
                site["repo_id"] = repo_id
                site["language"] = norm_lang(r.get("language"))
                site["fold"] = fold
                site["sut_file"] = sut_file
                site["sut_span"] = sut_span
                site["before"] = before
                site["verdict"] = verdict_norm
                site["outcome"] = outcome
                site["y_survived"] = y_surv
                site["sut_group_id"] = f"{repo_low}::{sut_file}::{sut_span}"
                _register_site(site)

    # 5b. Harvested C#/Rust pairs -> stats.all_mutant_outcomes.
    for p in harvested_pair_rows:
        raw = p["raw"]
        repo_id = p["repo_id"]
        repo_low = repo_id.lower()
        lang = p["language"]
        fold = p["fold"]
        rec = p["record"]
        sac = p["sac_counts"]
        default_sut_file = str(rec.get("sut_file_path") or "")
        default_sut_span = _normalize_span(rec.get("sut_line_span"))
        for out in (raw.get("stats") or {}).get("all_mutant_outcomes") or []:
            if not isinstance(out, dict):
                continue
            if out.get("benign_tag") is not None:
                continue
            raw_verdict = str(out.get("verdict") or "").upper()
            if raw_verdict == "SURVIVED":
                y_surv = 1
                outcome = "TRUE_UNCHECKED_DEFECT"
                verdict_norm = "SURVIVED"
                scrub_tag = "TRUE_UNCHECKED_DEFECT"
                provenance = "real_survivor"
            elif raw_verdict == "ASSERT_KILL":
                y_surv = 0
                outcome = "ASSERT_KILL"
                verdict_norm = "KILLED"
                scrub_tag = "NA_KILLED"
                provenance = "real_assert_kill"
            else:
                continue
            sut_file = str(out.get("file") or default_sut_file)
            mut_line = out.get("line")
            before = str(out.get("before") or "")
            if not before.strip():
                before = _recover_before_line(sut_index, repo_id, sut_file, mut_line, default_sut_span)
            site = {
                "repo_id": repo_id,
                "language": lang,
                "fold": fold,
                "row_id": f"{repo_id}::{p['selector']}::{out.get('site_id') or mut_line}",
                "test_id": str(rec.get("test_id") or p["selector"]),
                "sut_file": sut_file,
                "sut_span": default_sut_span,
                "sut_group_id": f"{repo_low}::{sut_file}::{default_sut_span}",
                "mut_line": int(mut_line) if mut_line is not None else None,
                "mut_rel_line": _rel_line(mut_line, default_sut_span),
                "mut_char_span": out.get("mut_char_span") or [],
                "op": str(out.get("op") or ""),
                "before": before,
                "after": str(out.get("after") or ""),
                "verdict": verdict_norm,
                "outcome": outcome,
                "y_survived": y_surv,
                "scrub_tag": scrub_tag,
                "provenance": provenance,
                "sut_s_count": sac["S"],
                "sut_a_count": sac["A"],
                "sut_c_count": sac["C"],
            }
            _register_site(site)

    # 6. Load harvested C#/Rust matrices -> site pool (E=1 reached cells) AND matrices bench.
    matrix_files = [Path(p) for p in (args.cs_matrices or []) + (args.rs_matrices or [])]
    matrices_bench: list[dict[str, Any]] = []
    matrices_seen: set[tuple[str, str, str, tuple[int, ...]]] = set()

    for mf in matrix_files:
        if not mf.is_file():
            raise SystemExit(f"matrices file not found: {mf}")
        for m in _read_jsonl(mf):
            repo_id = norm_repo(m.get("repo_id") or "")
            repo_low = repo_id.lower()
            if _blocked_reason_strict(repo_id, blocked) is not None:
                blocked_dropped["harvest_matrices"] += 1
                continue
            if repo_low in canary_repos:
                canary_dropped["harvest_matrices"] += 1
                continue
            lang = norm_lang(m.get("language"))
            fold = _resolve_fold(repo_id, repo_folds, m.get("fold"))
            sut_file = str(m.get("sut_file_path") or "")
            sut_span = _normalize_span(m.get("sut_line_span"))
            sibling_count = int(m.get("sibling_count") or 0)
            kill_matrix = m.get("kill_matrix") or {}
            mutants = m.get("mutants") or []
            mat_counts = kill_matrix.get("counts") or {}

            # Emit clean matrices benchmark rows (sibling_count >= 2).
            if sibling_count >= 2 and isinstance(kill_matrix, dict) and kill_matrix.get("matrix"):
                mkey = (repo_low, lang, sut_file, tuple(sut_span))
                if mkey not in matrices_seen:
                    matrices_seen.add(mkey)
                    matrices_bench.append(
                        {
                            "repo_id": repo_id,
                            "fold": fold,
                            "language": lang,
                            "sut_file_path": sut_file,
                            "sut_line_span": sut_span,
                            "sibling_count": sibling_count,
                            "kill_matrix": kill_matrix,
                            "mutants": mutants,
                            "is_mixed_sut": bool(m.get("is_mixed_sut")),
                        }
                    )

            # Extract reached E=1 cells from kill_matrix.
            mut_by_id = {
                str(mu.get("site_id")): mu
                for mu in mutants
                if isinstance(mu, dict) and mu.get("site_id") is not None
            }
            matrix_map = kill_matrix.get("matrix") if isinstance(kill_matrix, dict) else None
            if not isinstance(matrix_map, dict):
                continue
            for test_sel, cells in matrix_map.items():
                if not isinstance(cells, dict):
                    continue
                for site_id, raw_verdict in cells.items():
                    mu = mut_by_id.get(str(site_id))
                    if mu is None or mu.get("benign_tag") is not None:
                        continue
                    v_up = str(raw_verdict or "").upper()
                    if v_up == "SURVIVED":
                        y_surv = 1
                        outcome = "TRUE_UNCHECKED_DEFECT"
                        verdict_norm = "SURVIVED"
                        scrub_tag = "TRUE_UNCHECKED_DEFECT"
                        provenance = "real_survivor"
                    elif v_up == "ASSERT_KILL":
                        y_surv = 0
                        outcome = "ASSERT_KILL"
                        verdict_norm = "KILLED"
                        scrub_tag = "NA_KILLED"
                        provenance = "real_assert_kill"
                    else:
                        continue
                    mut_line = mu.get("line")
                    before = str(mu.get("before") or "")
                    if not before.strip():
                        before = _recover_before_line(sut_index, repo_id, sut_file, mut_line, sut_span)
                    site = {
                        "repo_id": repo_id,
                        "language": lang,
                        "fold": fold,
                        "row_id": f"{repo_id}::{test_sel}::{site_id}",
                        "test_id": str(test_sel),
                        "sut_file": sut_file,
                        "sut_span": sut_span,
                        "sut_group_id": f"{repo_low}::{sut_file}::{sut_span}",
                        "mut_line": int(mut_line) if mut_line is not None else None,
                        "mut_rel_line": _rel_line(mut_line, sut_span),
                        "mut_char_span": mu.get("mut_char_span") or [],
                        "op": str(mu.get("op") or ""),
                        "before": before,
                        "after": str(mu.get("after") or ""),
                        "verdict": verdict_norm,
                        "outcome": outcome,
                        "y_survived": y_surv,
                        "scrub_tag": scrub_tag,
                        "provenance": provenance,
                        "sut_s_count": int(mat_counts.get("SURVIVED", 0) or 0),
                        "sut_a_count": int(mat_counts.get("ASSERT_KILL", 0) or 0),
                        "sut_c_count": int(mat_counts.get("CRASH_OR_TIMEOUT", 0) or 0),
                    }
                    _register_site(site)

    # Finalize site_pool_e1 with per-SUT mixed labels and test counts.
    sites_by_group: dict[str, set[int]] = defaultdict(set)
    site_pool: list[dict[str, Any]] = []
    for dkey in sorted(site_dedup):
        s = site_dedup[dkey]
        counts = site_outcome_sets[dkey]
        s["n_tests_survived"] = counts["survived"]
        s["n_tests_killed"] = counts["killed"]
        s["n_tests_reached"] = counts["survived"] + counts["killed"]
        sites_by_group[s["sut_group_id"]].add(int(s["y_survived"]))
        site_pool.append(s)

    for s in site_pool:
        ys = sites_by_group[s["sut_group_id"]]
        s["is_mixed_sut"] = bool(0 in ys and 1 in ys)

    leak_audit = audit_before_empty_leak(site_pool)

    # 7. Hard firewall assertions on every emitted dataset before writing.
    fw_stage1 = assert_disjoint(stage1_rows, blocked, canary_repos, canary_ids, "v32_stage1_pool")
    fw_twins = assert_disjoint(twins, blocked, canary_repos, canary_ids, "v32_contrastive_twins")
    fw_sites = assert_disjoint(site_pool, blocked, canary_repos, canary_ids, "v32_site_pool_e1")
    fw_mats = assert_disjoint(matrices_bench, blocked, canary_repos, canary_ids, "v32_matrices_bench")

    _write_jsonl_atomic(out_dir / "v32_stage1_pool.jsonl", stage1_rows)
    _write_jsonl_atomic(out_dir / "v32_contrastive_twins.jsonl", twins)
    _write_jsonl_atomic(out_dir / "v32_site_pool_e1.jsonl", site_pool)
    _write_jsonl_atomic(out_dir / "v32_matrices_bench.jsonl", matrices_bench)

    summary = {
        "schema_version": "v3.2",
        "seed": args.seed,
        "out_dir": str(out_dir),
        "stage1": {
            "total": len(stage1_rows),
            "by_language": _count_by(stage1_rows, "language"),
            "by_language_fold": _count_lang_fold(stage1_rows),
            "by_y": _count_by(stage1_rows, "y"),
            "by_slice": _count_by(stage1_rows, "slice"),
            "mixed_sut_rows": sum(1 for r in stage1_rows if r.get("is_mixed_sut")),
            "unique_repos": len({norm_repo_lower(r["repo_id"]) for r in stage1_rows}),
        },
        "contrastive_twins": {
            "total": len(twins),
            "by_language": _count_by(twins, "language"),
            "by_language_fold": _count_lang_fold(twins),
            "eligible_parents": twin_stats["eligible_parents"],
            "skipped_unchanged": twin_stats["skipped_unchanged"],
            "skipped_cannot_fail": twin_stats["skipped_cannot_fail"],
            "capped_by_limit": twin_stats["capped_by_limit"],
            "cannot_fail_after_reextract": twin_stats["cannot_fail_after_reextract"],
            "by_weakening_kind": dict(sorted(twin_stats["by_weakening_kind"].items())),
        },
        "site_pool_e1": {
            "total": len(site_pool),
            "by_language": _count_by(site_pool, "language"),
            "by_language_fold": _count_lang_fold(site_pool),
            "by_y_survived": _count_by(site_pool, "y_survived"),
            "by_outcome": _count_by(site_pool, "outcome"),
            "mixed_sut_sites": sum(1 for s in site_pool if s.get("is_mixed_sut")),
            "mixed_sut_groups": sum(1 for ys in sites_by_group.values() if 0 in ys and 1 in ys),
            "total_sut_groups": len(sites_by_group),
        },
        "matrices_bench": {
            "total": len(matrices_bench),
            "by_language": _count_by(matrices_bench, "language"),
            "by_language_fold": _count_lang_fold(matrices_bench),
            "mixed_sut_matrices": sum(1 for m in matrices_bench if m.get("is_mixed_sut")),
        },
        "feature_vector_check": {
            "feature_dim": EXPECTED_FEATURE_DIM,
            "all_finite": True,
            "stage1_checked": stage1_vec_checked,
            "twins_checked": twins_vec_checked,
        },
        "firewall": {
            "pass": True,
            "blocked_sources": blocked.sources,
            "blocked_repos_count": len(blocked.repos),
            "blocked_owners_count": len(blocked.owners),
            "blocked_sha256_count": len(blocked.owner_sha256 | blocked.repo_sha256),
            "canary_repos_count": len(canary_repos),
            "canary_ids_count": len(canary_ids),
            "blocked_dropped": dict(sorted(blocked_dropped.items())),
            "canary_dropped": dict(sorted(canary_dropped.items())),
            "overlap_checks": {
                "v32_stage1_pool": fw_stage1,
                "v32_contrastive_twins": fw_twins,
                "v32_site_pool_e1": fw_sites,
                "v32_matrices_bench": fw_mats,
            },
        },
        "before_empty_only_leak_audit": leak_audit,
    }
    (out_dir / "v32_pool_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build leak-firewalled v3.2 ML pools.")
    ap.add_argument("--base-pool", default=None, help="Existing 4-language v2_train_pool JSONL")
    ap.add_argument("--base-site-pool", default=None, help="Existing real Py/TS site pool JSONL")
    ap.add_argument("--cs-pairs", action="append", default=[], help="Harvested C# pairs JSONL")
    ap.add_argument("--cs-matrices", action="append", default=[], help="Harvested C# matrices JSONL")
    ap.add_argument("--rs-pairs", action="append", default=[], help="Harvested Rust pairs JSONL")
    ap.add_argument("--rs-matrices", action="append", default=[], help="Harvested Rust matrices JSONL")
    ap.add_argument("--reextract-bin", default=None, help="Path to v3.2 test-audit binary")
    ap.add_argument(
        "--holdout-manifest",
        default=str(DEFAULT_MANIFEST),
        help="Holdout manifest JSON path",
    )
    ap.add_argument("--holdout-eval-dir", default=None, help="Optional holdout eval dir (read-only)")
    ap.add_argument(
        "--blocked-owners-file",
        default=None,
        help="Optional plain or 64-hex SHA-256 owner/repo blocklist file",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for v3.2 pool artifacts")
    ap.add_argument(
        "--max-twins-per-lang",
        type=int,
        default=0,
        help="Optional cap on contrastive twins per language (0 = unlimited)",
    )
    ap.add_argument("--seed", type=int, default=0, help="Deterministic seed")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = build_pools(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
