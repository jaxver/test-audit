#!/usr/bin/env python3
"""Stage 3 targeted micro-mutation prover (reuses ml/mining/* (S, A, C) engines).

Reads DumpRecord JSONL lines from stdin (or --records), picks the top-K highest-suspicion
candidates (inline defect_probability > --scores JSONL > taint_suspicion_score), runs
targeted mutations strictly inside an isolated temp copy of --root, and emits a single
JSON object on stdout: {"verified": [...], "skipped": [...], "elapsed_s": float}.
All progress/warnings go to stderr; the live --root tree is never mutated.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import posixpath
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_MINING_DIR = Path(__file__).resolve().parent / "mining"
if str(_MINING_DIR) not in sys.path:
    sys.path.insert(0, str(_MINING_DIR))

from sac_verdict import classify_sac, taint_suspicion_score  # noqa: E402

_COPY_IGNORES = shutil.ignore_patterns(
    ".git",
    "target",
    "bin",
    "obj",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".stryker-tmp",
    "node_modules",
)


def _log(msg: str) -> None:
    print(f"[verify] {msg}", file=sys.stderr, flush=True)


def _normalize_diffs(raw_diffs: list[dict[str, Any]], work_root: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for d in raw_diffs:
        rel = str(d.get("file") or "")
        line = int(d.get("line") or 0)
        op = str(d.get("op") or d.get("genre") or d.get("mutator") or "mutation")
        after = str(d.get("after") if "after" in d else (d.get("replacement") or ""))
        before = str(d.get("before") or "")
        if not before and rel and line > 0:
            fp = work_root / rel
            if fp.is_file():
                try:
                    lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                    if 1 <= line <= len(lines):
                        before = lines[line - 1].strip()[:160]
                except OSError:
                    pass
        out.append({"file": rel, "line": line, "op": op, "before": before[:160], "after": after[:160]})
    return out


def _map_verdict(label: str | None, stats: dict[str, Any] | None = None) -> tuple[str, str | None]:
    """Map SAC outcome into verifier verdict; require non-benign SURVIVED >= 1 for verified_defect."""
    s_cnt = int((stats or {}).get("S") or 0)
    a_cnt = int((stats or {}).get("A") or 0)
    c_cnt = int((stats or {}).get("C") or 0)
    del_ak = int((stats or {}).get("del_assert_kills") or 0)
    if label == "DEFECT":
        if stats is None or s_cnt >= 1:
            return "verified_defect", None
        if a_cnt == 0 and del_ak == 0 and c_cnt >= 1:
            return "verify_crash_only", "CRASH_ONLY_NO_SURVIVOR"
        return "verified_inconclusive", "NO_SURVIVING_MUTANT"
    if label == "OK":
        return "verified_ok", None
    if s_cnt == 0 and a_cnt == 0 and del_ak == 0 and c_cnt >= 1:
        return "verify_crash_only", "CRASH_ONLY_NO_SURVIVOR"
    return "verified_inconclusive", None


_XMT_RETURN = frozenset({"return-constant", "return-default", "fnvalue", "return-none", "return-empty"})
_XMT_BRANCH = frozenset({"negate-condition", "boolean-flip", "relational-flip", "remove-not", "branch-flip", "condition"})
_XMT_DELETE = frozenset({"delete-statement", "delete"})


def _mutant_op(m: Any) -> str:
    if isinstance(m, dict):
        return str(m.get("op") or m.get("genre") or m.get("mutator") or "").lower()
    if isinstance(m, tuple | list) and len(m) > 1:
        return str(m[1]).lower()
    return str(getattr(m, "op", "") or "").lower()


def _xmt_tier(m: Any) -> int:
    op = _mutant_op(m)
    if op in _XMT_RETURN or op.startswith("return-") or "fnvalue" in op:
        return 0
    if op in _XMT_BRANCH:
        return 1
    if op in _XMT_DELETE:
        return 3
    return 2


def order_mutants_xmt(cands: list[Any], lang: str = "python") -> list[Any]:
    """Extreme-first ordering: coarsest return replacements, branch flips, other ops, deletions."""
    _ = lang
    return sorted(cands, key=_xmt_tier)


def order_mutants_with_site_model(
    cands: list[Any],
    rec: dict[str, Any],
    site_scorer: Any = None,
    lang: str = "python",
) -> tuple[list[Any], str]:
    """Order candidates with an optional site_head / site_gbdt_native scorer, else fall back to XMT."""
    if site_scorer is not None:
        try:
            try:
                raw = site_scorer(cands, rec)
            except TypeError:
                raw = site_scorer(cands)
            scores = [float(x) for x in raw]
            if len(scores) == len(cands) and all(math.isfinite(s) for s in scores):
                order = sorted(
                    range(len(cands)),
                    key=lambda i: (scores[i], -_xmt_tier(cands[i])),
                    reverse=True,
                )
                source = str(getattr(site_scorer, "order_source", "site_head") or "site_head")
                return [cands[i] for i in order], source
        except Exception:
            pass
    return order_mutants_xmt(cands, lang=lang), "xmt_heuristic"


def _default_site_bundle_path() -> str | None:
    env_override = os.environ.get("TEST_AUDIT_SITE_BUNDLE")
    if env_override is not None:
        val = env_override.strip()
        if val.lower() in ("", "none", "off", "0", "false"):
            return None
        return val if Path(val).is_file() else None
    models_dir = Path(__file__).resolve().parent.parent / "models"
    for name in ("v32_site_ranker_bundle.json", "v3_site_ranker_bundle.json"):
        candidate = models_dir / name
        if candidate.is_file():
            return str(candidate)
    return None


def _load_site_scorer(path: str | None) -> Any:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        _log(f"site model not found: {path}; falling back to xmt_heuristic")
        return None
    try:
        if p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            import torch  # type: ignore

            data = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(data, dict) and data.get("kind") == "site_gbdt_native":
            repo_root = str(Path(__file__).resolve().parent.parent)
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from ml.v3.site_gbdt import rank_candidate_sites_gbdt

            def gbdt_scorer(cands: list[Any], rec: dict[str, Any]) -> list[float]:
                return rank_candidate_sites_gbdt(data, rec, cands)

            gbdt_scorer.order_source = "site_gbdt_native"  # type: ignore[attr-defined]
            return gbdt_scorer
        if isinstance(data, dict) and isinstance(data.get("scores"), dict):
            data = data["scores"]
        if not isinstance(data, dict):
            raise ValueError("unsupported site model payload")
        scores = {str(k): float(v) for k, v in data.items()}

        def scorer(cands: list[Any], rec: dict[str, Any]) -> list[float]:
            out: list[float] = []
            for m in cands:
                if isinstance(m, (tuple, list)) and len(m) > 2:
                    line = m[2]
                elif isinstance(m, dict):
                    line = m.get("line")
                else:
                    line = getattr(m, "line", None)
                op = _mutant_op(m)
                out.append(scores.get(f"{op}:{line}", scores.get(str(line), 0.0)))
            return out

        return scorer
    except Exception as exc:
        _log(f"failed to load site model {path}: {exc}; falling back to xmt_heuristic")
        return None


def _norm_sut_path(p: Any) -> str:
    s = posixpath.normpath(str(p or "").replace("\\", "/"))
    while s.startswith("./"):
        s = s[2:]
    return "" if s == "." else s


def _diff_site_id(d: dict[str, Any]) -> str:
    if d.get("site_id"):
        return str(d["site_id"])
    return f"{_norm_sut_path(d.get('file') or '')}:{int(d.get('line') or 0)}:{str(d.get('op') or 'mutation')}"


def _is_guard_diff(d: dict[str, Any]) -> bool:
    if d.get("is_guard_fallthrough") or d.get("guard_fallthrough"):
        return True
    op = str(d.get("op") or "").lower()
    return "guard" in op or "fallthrough" in op


_VALID_MUTANT_OUTCOMES = frozenset({"SURVIVED", "ASSERT_KILL", "CRASH_KILL"})


def _normalize_mutant_outcomes(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return out
    for d in raw:
        if not isinstance(d, dict):
            continue
        outcome = str(d.get("outcome") or "").upper()
        if outcome not in _VALID_MUTANT_OUTCOMES:
            continue
        file = _norm_sut_path(d.get("file") or "")
        line = int(d.get("line") or 0)
        op = str(d.get("op") or "mutation")
        sid = str(d.get("site_id") or f"{file}:{line}:{op}")
        out.append({"site_id": sid, "file": file, "line": line, "op": op, "outcome": outcome})
    return out


def _site_from_site_id(sid: str) -> dict[str, Any]:
    parts = str(sid).rsplit(":", 2)
    if len(parts) == 3:
        file, line_s, op = parts
        try:
            line = int(line_s)
        except ValueError:
            line = 0
        return {"site_id": str(sid), "file": _norm_sut_path(file), "line": line, "op": op or "mutation"}
    return {"site_id": str(sid), "file": "", "line": 0, "op": "mutation"}


def aggregate_sut_matrix(
    verified_items: list[dict[str, Any]],
    records: list[dict[str, Any]],
    matrix_enabled: bool = True,
) -> dict[str, Any]:
    """Build per-SUT tests x mutant-site matrices and evaluate redundancy/unchecked sites."""
    from schemata_v3 import (  # noqa: E402
        OUTCOME_NOT_REACHED,
        OUTCOME_SURVIVED,
        OUTCOME_UNPROBED,
        FaultMatrix,
        MutantSite,
        evaluate_matrix,
    )

    rec_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in records or []:
        if isinstance(rec, dict):
            rec_by_key[(str(rec.get("file_path") or ""), str(rec.get("test_id") or ""))] = rec

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in verified_items or []:
        if not isinstance(item, dict):
            continue
        rec = rec_by_key.get((str(item.get("file_path") or ""), str(item.get("test_id") or "")), {})
        sut_path = _norm_sut_path(item.get("sut_file_path") or rec.get("sut_file_path") or "")
        resolved = item.get("resolved_sut") or rec.get("resolved_sut") or []
        symbol = ""
        if isinstance(resolved, list) and resolved and isinstance(resolved[0], dict):
            symbol = str(resolved[0].get("symbol") or "")
        if not symbol:
            symbol = str(item.get("sut_symbol") or rec.get("sut_symbol") or "")
        groups.setdefault((sut_path, symbol), []).append(item)

    all_redundant: list[str] = []
    all_unchecked: list[str] = []
    summaries: list[dict[str, Any]] = []
    for (sut_path, symbol), items in groups.items():
        tests = [str(it.get("test_id") or it.get("test_selector") or "") for it in items]
        if not matrix_enabled or len(items) < 2:
            summaries.append({
                "sut_file_path": sut_path, "symbol": symbol, "tests": tests, "evaluated": False,
                "redundant_tests": [], "unchecked_outcomes": [],
                "marginal_unique_assert_kills": None,
                "redundancy_valid": False, "matrix_complete": False,
                "redundancy_status": "suppressed_incomplete",
            })
            continue
        site_diffs: dict[str, dict[str, Any]] = {}
        item_meta: list[dict[str, Any]] = []
        for it in items:
            surv: set[str] = set()
            for d in it.get("surviving_diffs") or []:
                if not isinstance(d, dict):
                    continue
                sid = _diff_site_id(d)
                surv.add(sid)
                site_diffs.setdefault(sid, d)
            for d in it.get("mutant_sites") or it.get("sites") or []:
                if isinstance(d, dict):
                    site_diffs.setdefault(_diff_site_id(d), d)
            stats = it.get("stats") or {}
            raw_outcomes = it.get("mutant_outcomes")
            if raw_outcomes is None:
                raw_outcomes = it.get("all_mutant_outcomes")
            if raw_outcomes is None:
                raw_outcomes = stats.get("mutant_outcomes")
            if raw_outcomes is None:
                raw_outcomes = stats.get("all_mutant_outcomes")
            normalized = _normalize_mutant_outcomes(raw_outcomes)
            has_recorded = bool(normalized)
            recorded: dict[str, str] = {}
            for d in normalized:
                sid = _diff_site_id(d)
                site_diffs.setdefault(sid, {"file": d["file"], "line": d["line"], "op": d["op"]})
                recorded[sid] = d["outcome"]
            covered_raw = it.get("covered_sites")
            if covered_raw is None:
                covered_raw = stats.get("covered_sites")
            covered = {str(s) for s in (covered_raw or [])}
            for sid in covered:
                if sid not in site_diffs:
                    site_diffs[sid] = _site_from_site_id(sid)
            counts = it.get("sac_counts") or stats
            item_meta.append({
                "surv": surv,
                "recorded": recorded,
                "has_recorded": has_recorded,
                "covered": covered,
                "early": bool(it.get("early_exit", stats.get("early_exit", False))),
                "a": int(counts.get("A") or 0),
                "c": int(counts.get("C") or 0),
                "del_ak": int(counts.get("del_assert_kills") or 0),
            })

        return_sites = [
            sid for sid, d in site_diffs.items() if "return" in str(d.get("op") or "").lower()
        ]
        guard_returns: dict[str, str | None] = {}
        for sid, d in site_diffs.items():
            if not _is_guard_diff(d):
                continue
            explicit = d.get("guard_return_site_id")
            if explicit:
                guard_returns[sid] = str(explicit)
            else:
                f = _norm_sut_path(d.get("file") or "")
                same = [r for r in return_sites if _norm_sut_path(site_diffs[r].get("file") or "") == f]
                guard_returns[sid] = same[0] if same else None

        sites = [
            MutantSite(
                site_id=sid,
                file=_norm_sut_path(d.get("file") or ""),
                line=int(d.get("line") or 0),
                op=str(d.get("op") or "mutation"),
                is_guard_fallthrough=sid in guard_returns,
                guard_return_site_id=guard_returns.get(sid),
            )
            for sid, d in site_diffs.items()
        ]
        matrix = FaultMatrix(sites)
        for idx in range(len(items)):
            test_key = tests[idx] or f"item_{idx}"
            if test_key in matrix.tests():
                test_key = f"{test_key}#{idx}"
            matrix.register_test(test_key)
            meta = item_meta[idx]
            for sid in site_diffs:
                if sid in meta["surv"]:
                    outc = OUTCOME_SURVIVED
                elif sid in meta["recorded"]:
                    outc = meta["recorded"][sid]
                elif meta["early"] or sid in meta["covered"]:
                    outc = OUTCOME_UNPROBED
                elif meta["has_recorded"]:
                    outc = OUTCOME_NOT_REACHED
                elif meta["a"] > 0 or meta["c"] > 0 or meta["del_ak"] > 0:
                    outc = OUTCOME_UNPROBED
                else:
                    outc = OUTCOME_NOT_REACHED
                matrix.record(test_key, sid, outc)
        forced_incomplete = any(
            m["early"] and not m["covered"] for m in item_meta
        ) or (
            not site_diffs
            and any(
                (not m["has_recorded"])
                and (m["a"] > 0 or m["c"] > 0 or m["del_ak"] > 0)
                for m in item_meta
            )
        )
        result = evaluate_matrix(matrix)
        redundancy_valid = bool(result["redundancy_valid"]) and not forced_incomplete
        summary = {
            "sut_file_path": sut_path, "symbol": symbol, "tests": tests, "evaluated": True,
            "redundant_tests": result["redundant_tests"] if redundancy_valid else [],
            "unchecked_outcomes": result["unchecked_outcomes"],
            "marginal_unique_assert_kills": (
                result["marginal_unique_assert_kills"] if redundancy_valid else None
            ),
            "redundancy_valid": redundancy_valid,
            "matrix_complete": bool(result["complete"]) and not forced_incomplete,
            "redundancy_status": "verified" if redundancy_valid else "suppressed_incomplete",
        }
        summaries.append(summary)
        all_redundant.extend(summary["redundant_tests"])
        all_unchecked.extend(summary["unchecked_outcomes"])

    evaluated_groups = [g for g in summaries if g["evaluated"]]
    top_valid = bool(evaluated_groups) and all(g["redundancy_valid"] for g in evaluated_groups)
    top_complete = bool(evaluated_groups) and all(g["matrix_complete"] for g in evaluated_groups)
    return {
        "redundant_tests": all_redundant,
        "unchecked_outcomes": all_unchecked,
        "redundancy_valid": top_valid,
        "matrix_complete": top_complete,
        "redundancy_status": "verified" if top_valid else "suppressed_incomplete",
        "groups": summaries,
    }


def _link_or_copy(src: str, dst: str) -> str:
    try:
        os.link(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst)


def _write_detached_bytes(path: Path, data: bytes) -> None:
    try:
        if path.exists() and path.stat().st_nlink > 1:
            path.unlink()
    except OSError:
        pass
    path.write_bytes(data)


def _write_detached_text(path: Path, text: str) -> None:
    _write_detached_bytes(path, text.encode("utf-8"))


def _copy_isolated(root: Path, prefix: str = "testaudit-verify-") -> Path:
    tmp = Path(tempfile.mkdtemp(prefix=prefix))
    dest = tmp / "repo"
    shutil.copytree(root, dest, symlinks=True, ignore=_COPY_IGNORES, copy_function=_link_or_copy)
    # Symlink node_modules instead of copying GBs for TS/Vitest Stryker runs
    nm = root / "node_modules"
    if nm.is_dir() and not (dest / "node_modules").exists():
        (dest / "node_modules").symlink_to(nm.resolve())
    return tmp


def _module_available(py: str, module: str) -> bool:
    try:
        probe = subprocess.run([py, "-c", f"import {module}"], capture_output=True, check=False, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def _python_bin(root: Path) -> str:
    for cand in (root / ".venv/bin/python", root / "venv/bin/python"):
        if cand.is_file():
            return str(cand)
    sys_py = shutil.which("python3")
    candidates = [sys.executable]
    if sys_py and sys_py != sys.executable:
        candidates.append(sys_py)
    for py in candidates:
        if _module_available(py, "coverage") and _module_available(py, "pytest"):
            return py
    return sys.executable


def _verify_python(rec: dict[str, Any], root: Path, work: Path, timeout_sec: int, max_mutants: int, fail_fast: bool = True, site_scorer: Any = None) -> dict[str, Any] | str:
    import py_mutator as pm

    py = _python_bin(root)
    if not _module_available(py, "coverage"):
        return "missing_tool:coverage"
    if not _module_available(py, "pytest"):
        return "missing_tool:pytest"
    rel_test = str(rec.get("file_path") or "")
    test_id = str(rec.get("test_id") or "")
    sut_file = str(rec.get("sut_file_path") or "")
    if not sut_file or not (work / sut_file).is_file():
        return "unresolved_sut"
    if not pm.is_production(sut_file):
        return "non_prod_sut"

    py_path_parts = [str(work)]
    if (work / "src").is_dir():
        py_path_parts.insert(0, str(work / "src"))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(py_path_parts)}
    test_arg = f"{rel_test}::{test_id}" if "::" not in test_id and test_id else (test_id or rel_test)
    if rel_test and test_id and not test_arg.startswith(rel_test):
        test_arg = f"{rel_test}::{test_id}"

    # 1. Single-test coverage over sut_file
    with tempfile.TemporaryDirectory(prefix="pycov_") as cov_tmp:
        cov_file = Path(cov_tmp) / ".coverage"
        cov_json = Path(cov_tmp) / "cov.json"
        cov_env = {**env, "COVERAGE_FILE": str(cov_file)}
        try:
            cp = subprocess.run(
                [py, "-m", "coverage", "run", "--include", str(work / sut_file), "-m", "pytest", "-q", "--no-header", test_arg],
                cwd=work, env=cov_env, capture_output=True, text=True, timeout=timeout_sec, check=False,
            )
        except subprocess.TimeoutExpired:
            return "baseline_timeout"
        if cp.returncode != 0:
            return "baseline_failed"
        subprocess.run([py, "-m", "coverage", "json", "-o", str(cov_json)], cwd=work, env=cov_env, capture_output=True, timeout=30, check=False)
        covered: set[int] = set()
        if cov_json.is_file():
            data = json.loads(cov_json.read_text(encoding="utf-8"))
            sut_abs = str((work / sut_file).resolve())
            for fpath, info in (data.get("files") or {}).items():
                if str((work / fpath).resolve()) == sut_abs or fpath.endswith(sut_file):
                    covered.update(int(x) for x in (info.get("executed_lines") or []))

    target = work / sut_file
    orig_bytes = target.read_bytes()
    orig_src = orig_bytes.decode("utf-8", errors="replace")
    tree = ast.parse(orig_src)
    span = rec.get("sut_line_span")
    if span and len(span) == 2 and int(span[0]) > 0:
        span_lines = set(range(int(span[0]), int(span[1]) + 1))
        cov_in_span = covered & span_lines
        if cov_in_span:
            covered = cov_in_span
    blines = pm.body_lines(tree) & covered
    cands = pm.candidates(tree, blines)
    fallback_idxs = pm.or_fallback_indices(tree)
    primary_cands = [c for c in cands if not (c[1] == "boolean-flip" and c[0] in fallback_idxs)]
    fallback_cands = [c for c in cands if c[1] == "boolean-flip" and c[0] in fallback_idxs]
    # Extreme-first / site-ranked on primary branch/comparison/return mutations;
    # deprioritize `x or default()` fallback expressions behind them.
    if primary_cands:
        ordered_primary, order_source = order_mutants_with_site_model(primary_cands, rec, site_scorer=site_scorer)
        ordered = ordered_primary + order_mutants_xmt(fallback_cands, lang="python")
    else:
        ordered, order_source = order_mutants_with_site_model(cands, rec, site_scorer=site_scorer)
    chosen = ordered[:max_mutants]
    if fail_fast and chosen:
        # Ensure at least one covered tier-0 return mutant runs first in fail-fast mode
        # so narrow-guard tests refute rapidly while preserving site_gbdt_native order for probes 2..K.
        ret_idx = next((i for i, c in enumerate(ordered) if _xmt_tier(c) == 0), None)
        if ret_idx is not None and ret_idx != 0:
            promoted = ordered[ret_idx]
            rest = [c for c in chosen if c is not promoted]
            chosen = [promoted] + rest[: max(0, max_mutants - 1)]
    if not chosen:
        return "no_covered_mutants"

    s_cnt = a_cnt = c_cnt = invalid = vb_valid = ret_valid = ret_surv = del_ak = 0
    non_benign_s = 0
    surviving_diffs: list[dict[str, Any]] = []
    mutant_outcomes: list[dict[str, Any]] = []
    covered_sites = [
        f"{_norm_sut_path(sut_file)}:{int(line)}:{op}" for _idx, op, line in ordered
    ]
    mutants_run = 0
    early_exit = False
    runner: Any = None
    if sys.platform.startswith("linux"):
        try:
            import py_fork_runner as pfr
            runner = pfr.ForkPytestRunner(py, work, env).start()
        except Exception:
            runner = None
    try:
        for idx, op, line in chosen:
            try:
                mut_src, before, after = pm.apply_mutant(tree, idx, op)
            except Exception:
                invalid += 1
                continue
            mutants_run += 1
            _write_detached_text(target, mut_src)
            raw = None
            if runner is not None:
                try:
                    rp_out = runner.run_mutant(str(target), mut_src, test_arg, timeout_sec)
                    raw = "caught-crash" if rp_out["returncode"] in (124, 137) else pm._classify_raw(rp_out["returncode"], rp_out["stdout"], rp_out["stderr"], test_file=rel_test)
                except Exception:
                    runner.close()
                    runner = None
            if raw is None:
                try:
                    rp = subprocess.run(
                        [py, "-m", "pytest", "-q", "--no-header", "-x", test_arg],
                        cwd=work, env=env, capture_output=True, text=True, timeout=timeout_sec, check=False,
                    )
                    raw = "caught-crash" if rp.returncode in (124, 137) else pm._classify_raw(rp.returncode, rp.stdout, rp.stderr, test_file=rel_test)
                except subprocess.TimeoutExpired:
                    raw = "caught-crash"
            if raw == "invalid":
                invalid += 1
                continue
            outcome_name = {
                "survived": "SURVIVED",
                "caught-assert": "ASSERT_KILL",
                "caught-crash": "CRASH_KILL",
            }.get(raw)
            if outcome_name:
                mutant_outcomes.append({
                    "site_id": f"{_norm_sut_path(sut_file)}:{line}:{op}",
                    "file": _norm_sut_path(sut_file),
                    "line": int(line),
                    "op": op,
                    "outcome": outcome_name,
                })
            is_vb = op in pm.VALUE_BRANCH_OPS
            is_ret = op == "return-constant"
            is_fallback = op == "boolean-flip" and idx in fallback_idxs
            if is_vb:
                vb_valid += 1
                if is_ret:
                    ret_valid += 1
                if raw == "survived":
                    if not is_fallback:
                        s_cnt += 1
                        non_benign_s += 1
                        if is_ret:
                            ret_surv += 1
                        surviving_diffs.append({"file": sut_file, "line": line, "op": op, "before": before, "after": after})
                elif raw == "caught-assert":
                    a_cnt += 1
                    if fail_fast:
                        early_exit = True
                        break
                else:
                    c_cnt += 1
            else:
                if raw == "caught-assert":
                    del_ak += 1
                elif raw == "caught-crash":
                    c_cnt += 1
    finally:
        if runner is not None:
            runner.close()
        _write_detached_bytes(target, orig_bytes)

    label, reason, stats = classify_sac(
        s=s_cnt, a=a_cnt, c=c_cnt, invalid=invalid,
        valid_behavioral=vb_valid, ret_valid=ret_valid, ret_survived=ret_surv,
        del_assert_kills=del_ak, surviving_diffs=surviving_diffs,
        rec=rec, test_selector=test_arg,
    )
    stats["mutants_run"] = mutants_run
    stats["mutants_skipped_early"] = len(chosen) - mutants_run
    stats["early_exit"] = early_exit
    stats["probe_order_source"] = order_source
    stats["mutant_outcomes"] = mutant_outcomes
    stats["all_mutant_outcomes"] = mutant_outcomes
    stats["covered_sites"] = covered_sites
    stats["non_benign_survived"] = non_benign_s
    if early_exit:
        label, reason = "OK", "FAST_ASSERT_KILL"
    elif label == "DEFECT" and non_benign_s == 0:
        label = None
        reason = "CRASH_ONLY_NO_SURVIVOR" if (a_cnt == 0 and del_ak == 0 and c_cnt >= 1) else "NO_NON_BENIGN_SURVIVOR"
    return {"label": label, "reason": reason, "stats": stats}


def _verify_rust(rec: dict[str, Any], work: Path, timeout_sec: int, max_mutants: int) -> dict[str, Any] | str:
    import rust_mutator as rm
    import rust_schemata as rs

    if not shutil.which("cargo") or not rm.has_cargo_subcommand("mutants") or not rm.has_cargo_subcommand("llvm-cov"):
        return "missing_tool:cargo-mutants/llvm-cov"
    sut_file = str(rec.get("sut_file_path") or "")
    test_sel = str(rec.get("test_selector") or rec.get("test_id") or "")
    if not sut_file or not (work / sut_file).is_file():
        return "unresolved_sut"
    crate_info = rs.detect_crate_root(work, sut_file)
    pkg = rs.crate_package_name(crate_info[0]) if crate_info else None
    cov = rm.collect_llvm_cov_lines(work, test_sel, build_jobs=2, sandbox_docker=False, package_name=pkg)
    if not cov:
        return "coverage_failed"
    cmd = rm.build_cargo_mutants_cmd(sut_file, None, test_sel, str(work / "mutants.out"), list_only=True, package_name=pkg)
    lp = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=120, check=False)
    if lp.returncode != 0:
        return "list_mutants_failed"
    try:
        listed = json.loads(lp.stdout) if lp.stdout.strip().startswith("[") else [json.loads(x) for x in lp.stdout.splitlines() if x.strip().startswith("{")]
    except json.JSONDecodeError:
        return "list_mutants_parse_failed"
    sut_spans = {}
    span = rec.get("sut_line_span")
    if span and len(span) == 2 and int(span[0]) > 0:
        sut_spans[sut_file] = [(int(span[0]), int(span[1]))]
    if isinstance(listed, list) and all(isinstance(m, dict) for m in listed):
        listed = order_mutants_xmt(listed, lang="rust")
    ok_sch, outcomes, filt_cnt, _note = rs.run_schemata_for_test(
        work, sut_file, test_sel, cov, listed,
        build_jobs=2, per_mutant_timeout=timeout_sec, sandbox_docker=False,
        max_arms=max_mutants, sut_spans=sut_spans or None,
    )
    if not ok_sch or outcomes is None:
        return "schemata_failed"
    label, reason, stats = rm.parse_schemata_outcomes(outcomes, filt_cnt, rec=rec)
    return {"label": label, "reason": reason, "stats": stats}


def _verify_csharp(rec: dict[str, Any], work: Path, timeout_sec: int, max_mutants: int, fail_fast: bool = True) -> dict[str, Any] | str:
    import csharp_mutator as cm

    if not shutil.which("dotnet"):
        return "missing_tool:dotnet"
    test_rel = str(rec.get("file_path") or "")
    sut_file = str(rec.get("sut_file_path") or "")
    test_sel = str(rec.get("test_selector") or rec.get("test_id") or "")
    if not sut_file or not (work / sut_file).is_file():
        return "unresolved_sut"
    proj = cm._find_project_for_test(work, test_rel)
    if proj is None:
        return "missing_csproj"
    tfm = cm.pick_linux_tfm(proj)
    tfm_args = ["-f", tfm] if tfm else []
    sut_path = work / sut_file
    orig_src = sut_path.read_text(encoding="utf-8", errors="replace")
    scoped_span, _ = cm._select_cs_sut_span(rec)
    mutants = order_mutants_xmt(cm.generate_cs_mutants(orig_src, scoped_span), lang="csharp")[:max_mutants]
    if not mutants:
        return "no_mutants"
    schemata_src, entries = cm.generate_cs_schemata(orig_src, mutants)
    if not entries:
        return "no_schemata_mutants"
    flt = f"FullyQualifiedName~{test_sel.split('::')[-1]}"
    s_cnt = a_cnt = c_cnt = invalid = vb_valid = ret_valid = ret_surv = del_ak = 0
    surviving_diffs: list[dict[str, Any]] = []
    try:
        _write_detached_text(sut_path, schemata_src)
        bp = cm._run_dotnet(["dotnet", "build", str(proj), *tfm_args, "--nologo", "-v", "q", *cm.MSBUILD_FAST_FLAGS], cwd=work, timeout_sec=180)
        if bp.returncode != 0:
            return "schemata_build_failed"
        with tempfile.TemporaryDirectory(prefix="cscov_") as tmp:
            cov_file = Path(tmp) / "cov.txt"
            cp = cm._run_dotnet(
                ["dotnet", "test", str(proj), *tfm_args, "--no-build", "--nologo", "-v", "n", "--filter", flt],
                cwd=work, timeout_sec=timeout_sec, extra_env={cm.MUTANT_ENV_VAR: "-1", cm.COV_FILE_ENV_VAR: str(cov_file)},
            )
            if not cm._dotnet_test_passed(cp.stdout + cp.stderr, cp.returncode):
                return "coverage_probe_failed"
            cov_lines = {int(x.strip()) for x in cov_file.read_text(encoding="utf-8").splitlines() if x.strip().isdigit()} if cov_file.is_file() else set()
        covered = order_mutants_xmt([m for m in entries if int(m["line"]) in cov_lines], lang="csharp")
        if not covered:
            return "no_covered_mutants"
        cs_run = 0
        cs_early = False
        for m in covered:
            cs_run += 1
            try:
                mp = cm._run_dotnet(
                    ["dotnet", "test", str(proj), *tfm_args, "--no-build", "--nologo", "-v", "n", "--filter", flt],
                    cwd=work, timeout_sec=timeout_sec, extra_env={cm.MUTANT_ENV_VAR: str(m["slot"])},
                )
                outc = cm.classify_dotnet_outcome(mp.returncode, mp.stdout + mp.stderr, test_file=test_rel, test_span=rec.get("span"))
            except subprocess.TimeoutExpired:
                outc = "C"
            if outc == "invalid":
                invalid += 1
                continue
            if m.get("is_vb"):
                vb_valid += 1
                if m.get("op") == "return-default":
                    ret_valid += 1
                if outc == "S":
                    s_cnt += 1
                    if m.get("op") == "return-default":
                        ret_surv += 1
                    surviving_diffs.append({"file": sut_file, "line": int(m["line"]), "op": str(m.get("op") or "mutate"), "before": str(m.get("before") or ""), "after": str(m.get("after") or "")})
                elif outc == "A":
                    a_cnt += 1
                    if fail_fast:
                        cs_early = True
                        break
                else:
                    c_cnt += 1
            else:
                if outc == "A":
                    del_ak += 1
                elif outc == "C":
                    c_cnt += 1
    finally:
        _write_detached_text(sut_path, orig_src)

    label, reason, stats = classify_sac(
        s=s_cnt, a=a_cnt, c=c_cnt, invalid=invalid,
        valid_behavioral=vb_valid, ret_valid=ret_valid, ret_survived=ret_surv,
        del_assert_kills=del_ak, surviving_diffs=surviving_diffs,
        rec=rec, test_selector=test_sel,
    )
    stats["mutants_run"] = cs_run
    stats["mutants_skipped_early"] = len(covered) - cs_run
    stats["early_exit"] = cs_early
    if cs_early:
        label, reason = "OK", "FAST_ASSERT_KILL"
    return {"label": label, "reason": reason, "stats": stats}


def _verify_ts(rec: dict[str, Any], work: Path, timeout_sec: int) -> dict[str, Any] | str:
    import vitest_mutator as vm

    if not (work / "node_modules/.bin/stryker").exists():
        return "missing_tool:stryker"
    sut_file = str(rec.get("sut_file_path") or "")
    if not sut_file or not (work / sut_file).is_file():
        return "unresolved_sut"
    span = rec.get("sut_line_span")
    with tempfile.TemporaryDirectory(prefix="stryker_") as tmp:
        tmp_p = Path(tmp)
        report_p = tmp_p / "report.json"
        cfg_p = tmp_p / "stryker.config.json"
        cfg = vm.build_stryker_config(str(report_p), concurrency=1)
        cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
        argv = vm.build_stryker_cmd(str(cfg_p), sut_file, span, concurrency=1)
        sp = vm._run_stryker(argv, work, tmp_p, sandbox_docker=False, timeout_sec=timeout_sec)
        if sp.returncode != 0 or not report_p.is_file():
            return "stryker_failed"
        rep = json.loads(report_p.read_text(encoding="utf-8"))
    sel = str(rec.get("test_selector") or rec.get("test_id") or "")
    rows = vm.parse_stryker_report(rep, str(rec.get("repo_id") or ""), {sel: rec})
    for row in rows:
        if row.get("test_selector") == sel or row.get("record", {}).get("test_id") == rec.get("test_id"):
            return {"label": row.get("label"), "reason": row.get("verdict_reason") or "", "stats": row.get("stats") or {}}
    return "test_not_in_stryker_report"


def _load_scores(path: Path | None) -> dict[tuple[str, str], tuple[float, str]]:
    out: dict[tuple[str, str], tuple[float, str]] = {}
    if not path or not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        fp = str(d.get("file_path") or "")
        tid = str(d.get("test_id") or d.get("test_selector") or "")
        prob = float(d.get("defect_probability") or 0.0)
        tier = str(d.get("tier") or "")
        if fp and tid:
            out[(fp, tid)] = (prob, tier)
    return out


def _rank_key(rec: dict[str, Any], scores: dict[tuple[str, str], tuple[float, str]]) -> tuple[int, float]:
    fp = str(rec.get("file_path") or "")
    tid = str(rec.get("test_id") or "")

    def tier_rank(t: Any) -> int:
        return {"block": 3, "audit": 2, "ok": 1}.get(str(t or ""), 0)

    if rec.get("defect_probability") is not None:
        return (tier_rank(rec.get("tier")), float(rec["defect_probability"]))
    sc = scores.get((fp, tid)) or scores.get((fp, str(rec.get("test_selector") or "")))
    if sc is not None:
        return (tier_rank(sc[1]), sc[0])
    return (0, float(taint_suspicion_score(rec)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3 targeted micro-mutation prover")
    ap.add_argument("--root", required=True)
    ap.add_argument("--records", default=None, help="JSONL records file (defaults to stdin)")
    ap.add_argument("--scores", default=None, help="Optional pre-scored JSONL")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--max-mutants", type=int, default=5)
    ap.add_argument("--fail-fast", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--site-model", default=None, help="Optional site_head checkpoint for probe ordering")
    ap.add_argument("--matrix-mode", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--base-ref", default=None, help="Optional git base ref for downstream differential context")
    args = ap.parse_args()
    site_model_path = args.site_model if args.site_model else _default_site_bundle_path()
    site_scorer = _load_site_scorer(site_model_path)

    t0 = time.monotonic()
    root = Path(args.root).resolve()
    raw_lines = Path(args.records).read_text(encoding="utf-8").splitlines() if args.records else sys.stdin.read().splitlines()
    records = [json.loads(l) for l in raw_lines if l.strip()]
    scores = _load_scores(Path(args.scores) if args.scores else None)

    ranked = sorted(records, key=lambda r: _rank_key(r, scores), reverse=True)
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for r in ranked:
        if not r.get("sut_file_path"):
            skipped.append({"file_path": str(r.get("file_path") or ""), "test_id": str(r.get("test_id") or ""), "reason": "unresolved_sut"})
            continue
        if len(selected) < args.top_k:
            selected.append(r)

    verified: list[dict[str, Any]] = []
    tmp_root: Path | None = None

    def _cleanup(*_a: Any) -> None:
        if tmp_root and tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        raise SystemExit(130)

    old_int = signal.signal(signal.SIGINT, _cleanup)
    old_term = signal.signal(signal.SIGTERM, _cleanup)
    try:
        if selected:
            tmp_root = _copy_isolated(root)
            work = tmp_root / "repo"
            grouped: dict[tuple[str, str], Any] = {}
            cs_items = [r for r in selected if str(r.get("language") or "").lower() in ("csharp", "c#")]
            rust_items = [r for r in selected if str(r.get("language") or "").lower() == "rust"]
            try:
                import schemata_batch as sb
                if len(cs_items) >= 2:
                    grouped.update(sb.group_verify_csharp(cs_items, work, args.timeout, args.max_mutants, fail_fast=args.fail_fast))
                if len(rust_items) >= 2:
                    grouped.update(sb.group_verify_rust(rust_items, work, args.timeout, args.max_mutants, fail_fast=args.fail_fast))
            except Exception as exc:
                _log(f"grouped verify failed, falling back: {exc}")
            for r in selected:
                lang = str(r.get("language") or "").lower()
                fp = str(r.get("file_path") or "")
                tid = str(r.get("test_id") or "")
                ts_start = time.monotonic()
                try:
                    res = grouped.get((fp, tid))
                    if res is not None:
                        pass
                    elif lang == "python":
                        res = _verify_python(r, root, work, args.timeout, args.max_mutants, fail_fast=args.fail_fast, site_scorer=site_scorer)
                    elif lang == "rust":
                        res = _verify_rust(r, work, args.timeout, args.max_mutants)
                    elif lang in ("csharp", "c#"):
                        res = _verify_csharp(r, work, args.timeout, args.max_mutants, fail_fast=args.fail_fast)
                    elif lang in ("typescript", "ts", "tsx", "javascript"):
                        res = _verify_ts(r, work, args.timeout)
                    else:
                        res = f"unsupported_lang:{lang}"
                except Exception as exc:
                    _log(f"{fp}::{tid} failed: {exc}")
                    res = f"error:{type(exc).__name__}"
                dt = round(time.monotonic() - ts_start, 3)
                if isinstance(res, str):
                    skipped.append({"file_path": fp, "test_id": tid, "reason": res})
                    continue
                stats = res.get("stats") or {}
                diffs = _normalize_diffs(stats.get("surviving_diffs") or [], work)
                span = r.get("span") or [1, 1]
                resolved_sut = r.get("resolved_sut") or []
                sut_symbol = ""
                if isinstance(resolved_sut, list) and resolved_sut and isinstance(resolved_sut[0], dict):
                    sut_symbol = str(resolved_sut[0].get("symbol") or "")
                verdict_str, reason_override = _map_verdict(res.get("label"), stats)
                verified.append({
                    "file_path": fp,
                    "test_id": tid,
                    "test_selector": str(r.get("test_selector") or tid),
                    "language": lang,
                    "line": int(span[0]) if span else 1,
                    "verdict": verdict_str,
                    "verdict_reason": reason_override or str(res.get("reason") or ""),
                    "sac_counts": {
                        "S": int(stats.get("S") or 0),
                        "A": int(stats.get("A") or 0),
                        "C": int(stats.get("C") or 0),
                        "vb_valid": int(stats.get("vb_valid") or 0),
                        "ret_valid": int(stats.get("ret_valid") or 0),
                        "del_assert_kills": int(stats.get("del_assert_kills") or 0),
                        "assert_kill_rate": stats.get("assert_kill_rate"),
                        "invalid": int(stats.get("invalid") or 0),
                    },
                    "surviving_diffs": diffs,
                    "mutants_run": int(stats.get("mutants_run") or 0),
                    "early_exit": bool(stats.get("early_exit", False)),
                    "mutant_outcomes": _normalize_mutant_outcomes(
                        stats.get("all_mutant_outcomes") or stats.get("mutant_outcomes") or []
                    ),
                    "covered_sites": [str(s) for s in (stats.get("covered_sites") or [])],
                    "elapsed_s": dt,
                    "probe_order_source": str(stats.get("probe_order_source") or "xmt_heuristic"),
                    "unchecked_outcomes": [],
                    "sut_file_path": str(r.get("sut_file_path") or ""),
                    "sut_symbol": sut_symbol,
                })
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        if tmp_root and tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)

    matrix_summary = aggregate_sut_matrix(verified, records, matrix_enabled=args.matrix_mode)
    unchecked_by_test: dict[str, list[str]] = {}
    for grp in matrix_summary["groups"]:
        for tid in grp["tests"]:
            unchecked_by_test[tid] = list(grp["unchecked_outcomes"])
    for item in verified:
        tid = str(item.get("test_id") or "")
        item["unchecked_outcomes"] = list(unchecked_by_test.get(tid, []))

    out_obj: dict[str, Any] = {
        "verified": verified,
        "skipped": skipped,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "redundant_tests": matrix_summary["redundant_tests"],
        "unchecked_outcomes": matrix_summary["unchecked_outcomes"],
        "redundancy_valid": matrix_summary["redundancy_valid"],
        "matrix_complete": matrix_summary["matrix_complete"],
        "redundancy_status": matrix_summary["redundancy_status"],
    }
    if args.base_ref:
        out_obj["metadata"] = {"base_ref": args.base_ref}
    print(json.dumps(out_obj))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
