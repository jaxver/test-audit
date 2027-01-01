#!/usr/bin/env python3
"""Train v3.2 Stage-1 GBDT, Stage-3 hierarchical site ranker, and SAPIENT benchmark.

Produces:
- direct_v32_mono_lang_bundle.json   (51-feature Stage-1 native XGBoost bundle)
- native_xgb_v32_parity.json         (up to 32 parity rows matching src/native_xgb.rs)
- v32_site_ranker_bundle.json        (53-feature Stage-3 rank:pairwise + hierarchical priors)
- site_ranker_v32_parity.json        (up to 64 parity rows matching src/site_ranker.rs)
- gbdt_v32_report.json               (Stage-1, Stage-3, blend, prior, and SAPIENT metrics)
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier, XGBRanker

HERE = Path(__file__).resolve().parent
ML_DIR = HERE.parent
V2_DIR = ML_DIR / "v2"
V3_DIR = ML_DIR / "v3"
for _p in (str(V2_DIR), str(V3_DIR), str(ML_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibrate  # noqa: E402
import export_native_bundle  # noqa: E402
import site_gbdt  # noqa: E402
import v2_features  # noqa: E402
from site_head import aggregate_metrics, assign_repo_folds, ranking_metrics  # noqa: E402

EB_PRIOR_STRENGTH = 20.0
DEFAULT_BLEND_GBDT_WEIGHT = 0.25
DEFAULT_BLEND_OP_WEIGHT = 0.75
CANONICAL_LANGS = ("python", "csharp", "typescript", "rust")
GUARDED_BLOCK_LANGUAGES = frozenset({"rust", "csharp", "python", "typescript"})
STAGE1_PARITY_LIMIT = 32
SITE_PARITY_LIMIT = 64
BLEND_GRID = tuple(round(i * 0.1, 1) for i in range(11))


def _block_holdout(path: str | Path | None) -> None:
    if path is not None and "holdout" in str(path).lower():
        raise SystemExit(f"refusing holdout path: {path}")


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _f32(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(val)))[0]


def _parse_base_score(raw: Any) -> float:
    if isinstance(raw, int | float) and not isinstance(raw, bool):
        return float(raw)
    s = str(raw).strip().strip("[]").strip()
    if "," in s:
        s = s.split(",")[0].strip()
    return float(s)


def _sigmoid(x: float) -> float:
    c = max(-50.0, min(50.0, float(x)))
    return 1.0 / (1.0 + math.exp(-c))


def _sigmoid_raw(x: float) -> float:
    c = max(-700.0, min(700.0, float(x)))
    return 1.0 / (1.0 + math.exp(-c))


def _logit(p: float) -> float:
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _parse_binary_y(row: dict[str, Any]) -> int | None:
    if "y" in row:
        val = row.get("y")
        if val is None or isinstance(val, bool):
            return int(val) if isinstance(val, bool) else None
        try:
            iv = int(val)
        except (TypeError, ValueError):
            return None
        if iv in (0, 1) and float(val) == float(iv):
            return iv
        return None
    label = str(row.get("label") or "").strip().upper()
    if label == "DEFECT":
        return 1
    if label in ("OK", "CLEAN", "STRONG", "NON_DEFECT", "NONDEFECT", "GOOD", "PASS"):
        return 0
    return None


def _parse_site_y(site: dict[str, Any]) -> int | None:
    if "y_survived" in site and site.get("y_survived") is not None:
        return _parse_binary_y({"y": site.get("y_survived")})
    if "y" in site and site.get("y") is not None:
        return _parse_binary_y(site)
    verdict = str(site.get("verdict") or "").strip().upper()
    if verdict == "SURVIVED":
        return 1
    if verdict in ("KILLED", "ASSERT_KILL", "CRASH_KILL", "CRASH_OR_TIMEOUT"):
        return 0
    return None


def _normalize_lang(lang: Any) -> str:
    raw = str(lang or "").strip().lower()
    if raw in ("py", "py3"):
        return "python"
    if raw in ("cs",):
        return "csharp"
    if raw in ("ts", "tsx"):
        return "typescript"
    if raw in ("rs",):
        return "rust"
    return raw


def _stratified_sample(items: list[Any], limit: int, lang_fn: Any) -> list[Any]:
    if len(items) <= limit:
        return list(items)
    by_lang: dict[str, list[Any]] = {}
    for item in items:
        by_lang.setdefault(_normalize_lang(lang_fn(item)), []).append(item)
    picked: list[Any] = []
    idx = 0
    langs = sorted(by_lang)
    while len(picked) < limit:
        added = False
        for lang in langs:
            bucket = by_lang[lang]
            if idx < len(bucket):
                picked.append(bucket[idx])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        idx += 1
    return picked


def _assign_stage1_folds(rows: list[dict[str, Any]], max_folds: int = 5, seed: int = 0) -> tuple[np.ndarray, int]:
    repos = sorted({r["repo_id"] for r in rows})
    n_folds = min(max_folds, len(repos))
    if n_folds <= 1:
        return np.zeros(len(rows), dtype=int), 1
    groups = np.asarray([r["repo_id"] for r in rows])
    strata = np.asarray([f"{r['lang_norm']}::{r['y']}" for r in rows])
    fold = np.full(len(rows), -1, dtype=int)
    try:
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for k, (_, te) in enumerate(splitter.split(np.zeros(len(rows)), strata, groups)):
            fold[te] = k
        if not (fold >= 0).all():
            fold.fill(-1)
    except ValueError:
        fold.fill(-1)
    if not (fold >= 0).all():
        repo_lang: dict[str, str] = {}
        for r in rows:
            repo_lang.setdefault(r["repo_id"], r["lang_norm"])
        ordered = sorted(repos, key=lambda rp: (repo_lang[rp], rp))
        repo_fold = {rp: i % n_folds for i, rp in enumerate(ordered)}
        fold = np.asarray([repo_fold[r["repo_id"]] for r in rows], dtype=int)
    return fold, n_folds


def _assign_site_folds(dataset: list[dict[str, Any]], max_folds: int = 5, seed: int = 0) -> tuple[int, bool]:
    repo_lang: dict[str, str] = {}
    for row in dataset:
        repo_lang.setdefault(row["repo_id"], row["language"])
    repos = sorted(repo_lang)
    n_folds = min(max_folds, len(repos))
    if n_folds <= 1:
        for row in dataset:
            row["fold"] = 0
        return 1, False
    if n_folds == max_folds:
        fold_of = assign_repo_folds(repo_lang, n_folds=n_folds, seed=seed)
        for row in dataset:
            row["fold"] = int(fold_of[row["repo_id"]])
        return n_folds, True
    try:
        fold_of = assign_repo_folds(repo_lang, n_folds=n_folds, seed=seed)
    except ValueError:
        ordered = sorted(repos, key=lambda rp: (repo_lang[rp], rp))
        fold_of = {rp: i % n_folds for i, rp in enumerate(ordered)}
    for row in dataset:
        row["fold"] = int(fold_of[row["repo_id"]])
    return n_folds, True


def _stage1_sample_weights(rows: list[dict[str, Any]]) -> np.ndarray:
    repo_counts = Counter(r["repo_id"] for r in rows)
    lang_counts = Counter(r["lang_norm"] for r in rows)
    w = np.asarray(
        [
            (1.0 / math.sqrt(max(1, repo_counts[r["repo_id"]])))
            * (1.0 / math.sqrt(max(1, lang_counts[r["lang_norm"]])))
            for r in rows
        ],
        dtype=np.float64,
    )
    mean_w = float(w.mean()) if len(w) else 1.0
    if mean_w > 0.0:
        w = w / mean_w
    return w


def _dummy_stage1_model(prior_p: float) -> dict[str, Any]:
    bs = max(1e-4, min(1.0 - 1e-4, float(prior_p)))
    return {
        "base_score": bs,
        "trees": [
            {
                "left_children": [-1],
                "right_children": [-1],
                "split_indices": [0],
                "split_conditions": [0.0],
                "default_left": [0],
                "base_weights": [0.0],
                "sum_hessian": [1.0],
            }
        ],
    }


def _dummy_site_ranker_model() -> dict[str, Any]:
    return {
        "base_score": 0.0,
        "base_margin": 0.0,
        "trees": [
            {
                "left_children": [-1],
                "right_children": [-1],
                "split_indices": [0],
                "split_conditions": [0.0],
                "default_left": [0],
                "base_weights": [0.0],
                "sum_hessian": [0.0],
            }
        ],
    }


def _export_xgb_classifier_model(clf: XGBClassifier) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "model.json"
        clf.save_model(str(jp))
        learner = json.loads(jp.read_text(encoding="utf-8"))["learner"]
    bs = _parse_base_score(learner["learner_model_param"]["base_score"])
    bs = max(1e-7, min(1.0 - 1e-7, bs))
    trees = []
    for tr in learner["gradient_booster"]["model"]["trees"]:
        trees.append(
            {
                "left_children": [int(x) for x in tr["left_children"]],
                "right_children": [int(x) for x in tr["right_children"]],
                "split_indices": [int(x) for x in tr["split_indices"]],
                "split_conditions": [float(x) for x in tr["split_conditions"]],
                "default_left": [int(x) for x in tr["default_left"]],
                "base_weights": [float(x) for x in tr["base_weights"]],
                "sum_hessian": [float(x) for x in tr["sum_hessian"]],
            }
        )
    return {"base_score": bs, "trees": trees}


def _eval_native_tree_margin(trees: list[dict[str, Any]], x32: np.ndarray, base_margin: float) -> float:
    total = float(base_margin)
    for t in trees:
        left = t["left_children"]
        right = t["right_children"]
        split_idx = t["split_indices"]
        split_cond = t["split_conditions"]
        default_left = t["default_left"]
        if not left:
            continue
        node = 0
        while left[node] != -1:
            feat = int(split_idx[node])
            val = float(x32[feat])
            if math.isnan(val):
                go_left = default_left[node] != 0
            else:
                go_left = val < _f32(split_cond[node])
            node = int(left[node] if go_left else right[node])
        total += float(split_cond[node])
    return total


def _score_stage1_bundle_row(bundle: dict[str, Any], x32: np.ndarray, language: str) -> float:
    b_lang = float((bundle.get("per_language_offsets") or {}).get(language, 0.0))
    total = 0.0
    models = bundle["models"]
    cals = bundle["calibrators"]
    for model, cal in zip(models, cals):
        bs = float(model["base_score"])
        bm = math.log(bs / (1.0 - bs))
        margin = _eval_native_tree_margin(model["trees"], x32, bm)
        z = float(cal["coef"]) * margin + float(cal["intercept"]) + b_lang
        total += _sigmoid_raw(z)
    return total / float(len(models))


def _tier_for(bundle: dict[str, Any], language: str, p: float) -> str:
    lt = (bundle.get("tau_by_language") or {}).get(language)
    tb = bundle.get("tau_block")
    ta = bundle.get("tau_audit")
    if isinstance(lt, dict):
        if lt.get("tau_block") is not None:
            tb = lt.get("tau_block")
        if lt.get("tau_audit") is not None:
            ta = lt.get("tau_audit")
    if tb is not None and p >= float(tb):
        return "block"
    if ta is not None and p >= float(ta):
        return "audit"
    return "ok"


def _empirical_bayes_offsets(
    rows: list[dict[str, Any]],
    oof_p: np.ndarray,
    prior_strength: float = EB_PRIOR_STRENGTH,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    y = np.asarray([int(r["y"]) for r in rows], dtype=int)
    langs_raw = sorted({str(r["language"]) for r in rows})
    has_rc = any(r.get("slice") == "random_control" for r in rows)
    offsets: dict[str, float] = {}
    detail: dict[str, dict[str, Any]] = {}
    for lang in langs_raw:
        if has_rc:
            mask = np.asarray(
                [str(r["language"]) == lang and r.get("slice") == "random_control" for r in rows],
                dtype=bool,
            )
        else:
            mask = np.asarray([str(r["language"]) == lang for r in rows], dtype=bool)
        n = int(mask.sum())
        if n == 0:
            offsets[lang] = 0.0
            detail[lang] = {"n": 0, "raw": 0.0, "offset": 0.0, "used_random_control": has_rc}
            continue
        mean_y = float(y[mask].mean())
        mean_p = float(oof_p[mask].mean())
        raw = _logit(mean_y) - _logit(mean_p)
        offset = raw * float(n) / (float(n) + float(prior_strength))
        offsets[lang] = float(offset)
        detail[lang] = {
            "n": n,
            "mean_y": mean_y,
            "mean_p": mean_p,
            "raw": float(raw),
            "offset": float(offset),
            "used_random_control": has_rc,
        }
    return offsets, detail


def _binary_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    n = int(len(y))
    pos = int(y.sum()) if n else 0
    if n == 0:
        return {"n": 0, "pos": 0, "pr_auc": None, "roc_auc": None, "brier": None}
    brier = float(np.mean((p - y) ** 2))
    pr_auc = float(average_precision_score(y, p)) if 0 < pos < n else None
    roc_auc = float(roc_auc_score(y, p)) if 0 < pos < n else None
    return {
        "n": n,
        "pos": pos,
        "prevalence": float(pos / n),
        "mean_p": float(np.mean(p)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier": brier,
    }


def _threshold_float(v: Any) -> float | None:
    return export_native_bundle.threshold(v)


def _train_stage1(
    stage1_pool_path: Path,
    out_dir: Path,
    *,
    smoke: bool,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float], dict[str, dict[str, Any]]]:
    raw_rows = _load_jsonl(stage1_pool_path)
    pool_by_id: dict[str, dict[str, Any]] = {}
    short_counts: dict[tuple[str, str], int] = defaultdict(int)
    short_candidates: dict[tuple[str, str], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    skipped_ambiguous = 0
    for idx, r in enumerate(raw_rows):
        rec = r.get("record") if isinstance(r.get("record"), dict) else r
        tid = str(r.get("test_id") or rec.get("test_id") or r.get("id") or f"row_{idx}")
        rid = str(r.get("id") or tid)
        sel = str(rec.get("test_selector") or "")
        repo_id = str(r.get("repo_id") or rec.get("repo_id") or "")
        repo_lo = repo_id.lower()
        for key in (rid, tid, sel):
            if key:
                pool_by_id.setdefault(key, rec)
        if repo_id:
            for key in (tid, sel):
                if key:
                    pool_by_id[f"{repo_id}::{key}"] = rec
                    pool_by_id[f"{repo_lo}::{key}"] = rec
        if repo_lo and sel:
            short = sel.replace("/", ".").rsplit("::", 1)[-1].rsplit(".", 1)[-1]
            if short:
                short_counts[(repo_lo, short)] += 1
                short_candidates[(repo_lo, short)] = rec
        y = _parse_binary_y(r)
        if y is None:
            skipped_ambiguous += 1
            continue
        language = str(rec.get("language") or r.get("language") or "")
        slice_name = str(r.get("sampling_slice") or r.get("slice") or r.get("selection_slice") or "")
        rows.append(
            {
                "id": rid,
                "test_id": tid,
                "test_selector": sel,
                "repo_id": repo_id,
                "language": language,
                "lang_norm": _normalize_lang(language),
                "slice": slice_name,
                "y": int(y),
                "record": rec,
            }
        )
    for (repo_lo, short), cnt in short_counts.items():
        if cnt == 1:
            pool_by_id.setdefault(f"{repo_lo}::__short__::{short}", short_candidates[(repo_lo, short)])
    if not rows:
        raise ValueError(f"no binary-labeled rows found in {stage1_pool_path}")

    feature_names = list(v2_features.V32_CLEAN_FEATURE_NAMES)
    assert len(feature_names) == 51, f"expected 51 v3.2 features, got {len(feature_names)}"
    X = np.stack([v2_features.v32_clean_vector(r["record"]) for r in rows]).astype(np.float32)
    y = np.asarray([r["y"] for r in rows], dtype=int)
    fold, n_folds = _assign_stage1_folds(rows, max_folds=5, seed=seed)

    xgb_params = {
        "tree_method": "hist",
        "device": "cpu",
        "eval_metric": "logloss",
        "n_estimators": 25 if smoke else 300,
        "max_depth": 3 if smoke else 5,
        "learning_rate": 0.05 if smoke else 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "reg_lambda": 5.0,
        "random_state": int(seed),
    }

    t0 = time.perf_counter()
    models_out: list[dict[str, Any]] = []
    cals_out: list[dict[str, Any]] = []
    margins_all = np.zeros((n_folds, len(rows)), dtype=np.float64)

    for k in range(n_folds):
        if n_folds == 1:
            tr_idx = np.arange(len(rows))
            va_idx = np.arange(len(rows))
        else:
            tr_idx = np.where(fold != k)[0]
            va_idx = np.where(fold == k)[0]
        if len(tr_idx) == 0:
            tr_idx = va_idx
        tr_rows = [rows[i] for i in tr_idx]
        y_tr = y[tr_idx]
        if len(set(y_tr.tolist())) < 2:
            prior_p = float(y_tr.mean()) if len(y_tr) else 0.5
            model_json = _dummy_stage1_model(prior_p)
            bs = float(model_json["base_score"])
            margins_k = np.full(len(rows), math.log(bs / (1.0 - bs)), dtype=np.float64)
            cal_k = {"kind": "platt", "coef": 0.0, "intercept": _logit(prior_p)}
        else:
            w_tr = _stage1_sample_weights(tr_rows)
            clf = XGBClassifier(**xgb_params)
            clf.fit(X[tr_idx], y_tr, sample_weight=w_tr)
            model_json = _export_xgb_classifier_model(clf)
            margins_k = clf.predict(X, output_margin=True).astype(np.float64)
            y_va = y[va_idx]
            if len(va_idx) >= 2 and len(set(y_va.tolist())) >= 2:
                cal_k = calibrate.fit_platt(margins_k[va_idx], y_va)
            else:
                cal_k = {"kind": "platt", "coef": 1.0, "intercept": 0.0}
        models_out.append(model_json)
        cals_out.append(
            {
                "kind": "platt",
                "coef": float(cal_k["coef"]),
                "intercept": float(cal_k["intercept"]),
            }
        )
        margins_all[k] = margins_k

    per_fold_p = np.stack(
        [calibrate.apply_calibrator(cals_out[k], margins_all[k]) for k in range(n_folds)]
    )
    oof_p_raw = np.asarray([per_fold_p[fold[i], i] for i in range(len(rows))], dtype=np.float64)
    offsets, offsets_detail = _empirical_bayes_offsets(rows, oof_p_raw, prior_strength=EB_PRIOR_STRENGTH)
    oof_p = np.asarray(
        [
            _sigmoid_raw(_logit(float(oof_p_raw[i])) + float(offsets.get(rows[i]["language"], 0.0)))
            for i in range(len(rows))
        ],
        dtype=np.float64,
    )

    th_global = calibrate.thresholds_for_oof({"p": oof_p, "y": y, "fold": fold})
    tau_block = _threshold_float(th_global.get("tau_block"))
    tau_audit = _threshold_float(th_global.get("tau_audit"))
    tau_by_lang: dict[str, dict[str, float | None]] = {}
    metrics_by_lang: dict[str, dict[str, Any]] = {}
    for lang in sorted({r["language"] for r in rows}):
        mask = np.asarray([r["language"] == lang for r in rows], dtype=bool)
        if not mask.any():
            continue
        th_l = calibrate.thresholds_for_oof({"p": oof_p[mask], "y": y[mask], "fold": fold[mask]})
        tb_l = 1.01 if _normalize_lang(lang) in GUARDED_BLOCK_LANGUAGES else _threshold_float(th_l.get("tau_block"))
        tau_by_lang[lang] = {
            "tau_block": tb_l,
            "tau_audit": _threshold_float(th_l.get("tau_audit")),
        }
        metrics_by_lang[lang] = {
            "raw_oof": _binary_metrics(y[mask], oof_p_raw[mask]),
            "calibrated_oof": _binary_metrics(y[mask], oof_p[mask]),
            "eb_offset": offsets.get(lang, 0.0),
        }

    bundle = {
        "schema_version": "v3.2",
        "feature_names": feature_names,
        "calibrators": cals_out,
        "tau_block": tau_block,
        "tau_audit": tau_audit,
        "tau_by_language": tau_by_lang,
        "per_language_offsets": offsets,
        "models": models_out,
    }
    bundle_path = out_dir / "direct_v32_mono_lang_bundle.json"
    bundle_path.write_text(json.dumps(bundle, separators=(",", ":")) + "\n", encoding="utf-8")

    # Build parity fixture using exact float32 compact-tree scoring matching src/native_xgb.rs.
    parity_indices = _stratified_sample(
        list(range(len(rows))),
        STAGE1_PARITY_LIMIT,
        lambda i: rows[i]["language"],
    )
    parity_rows = []
    for i in parity_indices:
        rec = rows[i]["record"]
        lang = str(rec.get("language") or "")
        x32 = v2_features.v32_clean_vector(rec)
        p_exact = _score_stage1_bundle_row(bundle, x32, lang)
        tier = _tier_for(bundle, lang, p_exact)
        parity_rows.append(
            {
                "record": rec,
                "expected_prob": float(p_exact),
                "expected_tier": tier,
            }
        )
    parity_path = out_dir / "native_xgb_v32_parity.json"
    parity_path.write_text(json.dumps(parity_rows, separators=(",", ":")) + "\n", encoding="utf-8")

    oof_p_by_test: dict[str, float] = {}
    short_p_counts: dict[tuple[str, str], int] = defaultdict(int)
    short_p_vals: dict[tuple[str, str], float] = {}
    for i, r in enumerate(rows):
        pv = float(oof_p[i])
        sel = r.get("test_selector") or ""
        repo_id = r["repo_id"]
        repo_lo = repo_id.lower()
        for key in (r["id"], r["test_id"], sel):
            if key:
                oof_p_by_test[key] = pv
        if repo_id:
            for key in (r["test_id"], sel):
                if key:
                    oof_p_by_test[f"{repo_id}::{key}"] = pv
                    oof_p_by_test[f"{repo_lo}::{key}"] = pv
        if repo_lo and sel:
            short = sel.replace("/", ".").rsplit("::", 1)[-1].rsplit(".", 1)[-1]
            if short:
                short_p_counts[(repo_lo, short)] += 1
                short_p_vals[(repo_lo, short)] = pv
    for (repo_lo, short), cnt in short_p_counts.items():
        if cnt == 1:
            oof_p_by_test.setdefault(f"{repo_lo}::__short__::{short}", short_p_vals[(repo_lo, short)])

    # Save Stage-1 OOF for internal canary comparison vs neural student.
    stage1_oof_path = out_dir / "stage1_oof.json"
    stage1_oof_path.write_text(
        json.dumps(
            {
                "ids": [r["id"] for r in rows],
                "repo_ids": [r["repo_id"] for r in rows],
                "languages": [r["lang_norm"] for r in rows],
                "slices": [r["slice"] for r in rows],
                "y": [int(v) for v in y],
                "oof_p_raw": [float(v) for v in oof_p_raw],
                "oof_p_cal": [float(v) for v in oof_p],
            },
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )

    # Post-EB-offset reachability diagnostics at global and per-language thresholds.
    reach_overall = {
        "n_audit": int(np.sum(oof_p >= tau_audit)) if tau_audit is not None else 0,
        "n_block": int(np.sum(oof_p >= tau_block)) if tau_block is not None else 0,
    }
    reach_by_lang: dict[str, dict[str, Any]] = {}
    for lang in sorted({r["lang_norm"] for r in rows}):
        mask = np.array([r["lang_norm"] == lang for r in rows], dtype=bool)
        tl = tau_by_lang.get(lang) or {}
        ta_l = tl.get("tau_audit")
        tb_l = tl.get("tau_block")
        reach_by_lang[lang] = {
            "n": int(mask.sum()),
            "n_audit": int(np.sum(oof_p[mask] >= ta_l)) if ta_l is not None else 0,
            "n_block": int(np.sum(oof_p[mask] >= tb_l)) if tb_l is not None else 0,
            "max_p": float(np.max(oof_p[mask])) if mask.any() else 0.0,
        }

    elapsed = time.perf_counter() - t0
    metrics = {
        "n_rows": len(rows),
        "n_skipped_ambiguous": skipped_ambiguous,
        "n_repos": len({r["repo_id"] for r in rows}),
        "n_folds": n_folds,
        "n_features": len(feature_names),
        "xgb_params": xgb_params,
        "raw_oof": _binary_metrics(y, oof_p_raw),
        "calibrated_oof": _binary_metrics(y, oof_p),
        "tau_block": tau_block,
        "tau_audit": tau_audit,
        "tau_by_language": tau_by_lang,
        "post_eb_reachability": {"overall": reach_overall, "by_language": reach_by_lang},
        "per_language_offsets": offsets,
        "per_language_offsets_detail": offsets_detail,
        "eb_prior_strength": EB_PRIOR_STRENGTH,
        "by_language": metrics_by_lang,
        "parity_rows": len(parity_rows),
        "bundle_path": str(bundle_path),
        "parity_path": str(parity_path),
        "oof_path": str(stage1_oof_path),
        "train_seconds": round(elapsed, 3),
    }
    return bundle, metrics, oof_p_by_test, pool_by_id


def compute_hierarchical_op_priors(
    sites: list[dict[str, Any]],
    m_global: float = 5.0,
    m_lang: float = 15.0,
) -> tuple[float, dict[str, float], dict[str, dict[str, float]]]:
    """Compute hierarchical empirical-Bayes survival priors (global -> op -> (lang, op))."""
    if not sites:
        return 0.5, {}, {}
    total = 0
    total_pos = 0
    op_n: Counter[str] = Counter()
    op_k: Counter[str] = Counter()
    lang_op_n: dict[str, Counter[str]] = {}
    lang_op_k: dict[str, Counter[str]] = {}
    for s in sites:
        y_raw = s.get("y") if s.get("y") is not None else s.get("y_survived", 0)
        y = 1 if int(y_raw) == 1 else 0
        op = str(s.get("op") or "").strip().lower()
        lang = _normalize_lang(s.get("language"))
        total += 1
        total_pos += y
        op_n[op] += 1
        op_k[op] += y
        lang_op_n.setdefault(lang, Counter())[op] += 1
        lang_op_k.setdefault(lang, Counter())[op] += y
    global_rate = float(total_pos / total) if total > 0 else 0.5
    mg = float(m_global)
    ml = float(m_lang)
    op_priors: dict[str, float] = {
        op: float((op_k[op] + mg * global_rate) / (op_n[op] + mg))
        for op in sorted(op_n)
    }
    lang_op_priors: dict[str, dict[str, float]] = {}
    for lang in sorted(lang_op_n):
        lang_op_priors[lang] = {
            op: float((lang_op_k[lang][op] + ml * op_priors[op]) / (lang_op_n[lang][op] + ml))
            for op in sorted(lang_op_n[lang])
        }
    return global_rate, op_priors, lang_op_priors


def _lookup_hier_prior(
    global_rate: float,
    op_priors: dict[str, float],
    lang_op_priors: dict[str, dict[str, float]],
    lang: str,
    op: str,
) -> float:
    l_key = _normalize_lang(lang)
    o_key = str(op or "").strip().lower()
    lang_map = lang_op_priors.get(l_key)
    if lang_map is not None and o_key in lang_map:
        return float(lang_map[o_key])
    if o_key in op_priors:
        return float(op_priors[o_key])
    return float(global_rate)


def _lookup_bundle_op_prior(bundle: dict[str, Any], lang: str, op: str) -> float:
    fallback = float(bundle.get("global_op_prior", 0.5))
    by_lang = bundle.get("lang_op_survival_priors")
    if isinstance(by_lang, dict):
        ops = by_lang.get(lang)
        if isinstance(ops, dict) and op in ops:
            return float(ops[op])
        l_low = lang.lower()
        o_low = op.lower()
        for lk, lv in by_lang.items():
            if str(lk).lower() == l_low and isinstance(lv, dict):
                for ok, ov in lv.items():
                    if str(ok).lower() == o_low:
                        return float(ov)
    priors = bundle.get("op_survival_priors")
    if isinstance(priors, dict):
        if op in priors:
            return float(priors[op])
        o_low = op.lower()
        for ok, ov in priors.items():
            if str(ok).lower() == o_low:
                return float(ov)
    return fallback


def _lookup_bundle_blend(bundle: dict[str, Any], lang: str) -> tuple[float, float]:
    by_lang = bundle.get("blend_by_language")
    if isinstance(by_lang, dict):
        l_low = lang.lower()
        for lk, lv in by_lang.items():
            if str(lk).lower() == l_low and isinstance(lv, dict):
                return float(lv["gbdt_weight"]), float(lv["op_weight"])
    return (
        float(bundle.get("blend_gbdt_weight", DEFAULT_BLEND_GBDT_WEIGHT)),
        float(bundle.get("blend_op_weight", DEFAULT_BLEND_OP_WEIGHT)),
    )


def _score_site_ranker_bundle_row(
    bundle: dict[str, Any],
    x32: list[float],
    op: str,
    lang: str,
) -> float:
    models = bundle.get("models") or []
    if not models:
        m_avg = 0.0
    else:
        total = 0.0
        for model in models:
            bm = model.get("base_margin")
            if bm is None:
                bs = float(model.get("base_score", 0.0))
                obj = str(bundle.get("objective") or "rank:pairwise")
                if obj in ("rank:pairwise", "reg:squarederror", "reg:linear"):
                    bm = bs
                else:
                    p = max(1e-7, min(1.0 - 1e-7, bs))
                    bm = math.log(p / (1.0 - p))
            m = float(bm)
            for tree in model.get("trees") or []:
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
                        val = _f32(x32[fi])
                        if math.isnan(val):
                            dl = int(default_left[node]) if node < len(default_left) else 1
                            nxt = lc if dl != 0 else rc
                        elif val < _f32(float(split_cond[node])):
                            nxt = lc
                        else:
                            nxt = rc
                    if nxt < 0:
                        m += float(split_cond[node])
                        break
                    node = nxt
            total += m
        m_avg = total / float(len(models))
    p_gbdt = _sigmoid(m_avg)
    has_priors = isinstance(bundle.get("op_survival_priors"), dict) or isinstance(
        bundle.get("lang_op_survival_priors"), dict
    )
    if has_priors:
        w_gbdt, w_op = _lookup_bundle_blend(bundle, lang)
        prior = _lookup_bundle_op_prior(bundle, lang, op)
        return float(w_gbdt * p_gbdt + w_op * prior)
    return float(p_gbdt)


def _group_mixed_rows(items: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        grouped.setdefault(it["row_id"], []).append(it)
    return [
        (rid, grp)
        for rid, grp in sorted(grouped.items())
        if {it["y"] for it in grp} == {0, 1}
    ]


def _fit_xgb_ranker(
    mixed_groups: list[tuple[str, list[dict[str, Any]]]],
    *,
    smoke: bool,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray | None, Any]:
    if len(mixed_groups) < 2:
        return _dummy_site_ranker_model(), None, None
    all_lang_counts = Counter(
        it["language"] for _rid, grp in mixed_groups for it in grp
    )
    raw_lw = {lang: 1.0 / math.sqrt(max(1, c)) for lang, c in all_lang_counts.items()}
    mean_raw = float(
        np.mean([raw_lw[it["language"]] for _rid, grp in mixed_groups for it in grp])
    )
    norm_lw = {lang: (v / mean_raw if mean_raw > 0 else v) for lang, v in raw_lw.items()}

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    qids: list[int] = []
    group_weights: list[float] = []
    for qi, (_rid, grp) in enumerate(mixed_groups):
        for it in grp:
            X_list.append(it["x"])
            y_list.append(int(it["y"]))
            qids.append(qi)
        group_weights.append(float(np.mean([norm_lw[it["language"]] for it in grp])))

    X_tr = np.asarray(X_list, dtype=np.float32)
    y_tr = np.asarray(y_list, dtype=np.int32)
    qid_tr = np.asarray(qids, dtype=np.int32)
    w_tr = np.asarray(group_weights, dtype=np.float32)

    ranker = XGBRanker(
        objective="rank:pairwise",
        tree_method="hist",
        device="cpu",
        n_estimators=20 if smoke else 250,
        max_depth=3 if smoke else 4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2 if smoke else 5,
        random_state=int(seed),
    )
    ranker.fit(X_tr, y_tr, qid=qid_tr, sample_weight=w_tr)
    exported = site_gbdt.export_compact_bundle(
        [ranker.get_booster()],
        feature_names=site_gbdt.SITE_GBDT_FEATURE_NAMES,
        objective="rank:pairwise",
    )
    return exported["models"][0], X_tr, ranker


def _eval_blend_groups(
    groups: list[tuple[str, list[dict[str, Any]]]],
    oof_p_gbdt: dict[int, float],
    oof_prior: dict[int, float],
    w_gbdt: float,
) -> dict[str, float]:
    w_op = 1.0 - w_gbdt
    per_row = []
    for _rid, grp in groups:
        labels = [int(it["y"]) for it in grp]
        scores = [
            float(w_gbdt * oof_p_gbdt[it["_idx"]] + w_op * oof_prior[it["_idx"]])
            for it in grp
        ]
        per_row.append(ranking_metrics(labels, scores))
    return aggregate_metrics(per_row)


def _train_stage3(
    site_pool_path: Path,
    pool_by_id: dict[str, dict[str, Any]],
    out_dir: Path,
    *,
    smoke: bool,
    seed: int,
    m_global: float,
    m_lang: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_sites = _load_jsonl(site_pool_path)
    dataset: list[dict[str, Any]] = []
    skipped = 0
    for site in raw_sites:
        y = _parse_site_y(site)
        if y is None:
            skipped += 1
            continue
        raw_test_id = str(site.get("test_id") or "")
        row_id = str(site.get("sut_group_id") or site.get("row_id") or raw_test_id or site.get("id") or "")
        repo_id = str(site.get("repo_id") or "")
        rec = site.get("record") if isinstance(site.get("record"), dict) else None
        if rec is None and repo_id and raw_test_id:
            rec = pool_by_id.get(f"{repo_id}::{raw_test_id}")
        if rec is None and raw_test_id:
            rec = pool_by_id.get(raw_test_id)
        if rec is None and site.get("row_id"):
            rec = pool_by_id.get(str(site["row_id"]))
        if rec is None:
            rec = site
        repo_id = str(repo_id or rec.get("repo_id") or "")
        language = _normalize_lang(site.get("language") or rec.get("language") or "")
        sut_code = site_gbdt._sut_code_of(rec)
        x = site_gbdt.feature_vector(site, rec, sut_code).astype(np.float32)
        op = str(site.get("op") or "").strip().lower()
        dataset.append(
            {
                "_idx": len(dataset),
                "row_id": row_id or f"row_{len(dataset)}",
                "repo_id": repo_id,
                "language": language,
                "op": op,
                "y": int(y),
                "x": x,
            }
        )
    if not dataset:
        raise ValueError(f"no valid site rows found in {site_pool_path}")

    t0 = time.perf_counter()
    n_folds, use_oof = _assign_site_folds(dataset, max_folds=5, seed=seed)
    oof_p_gbdt: dict[int, float] = {}
    oof_prior: dict[int, float] = {}
    fold_stats: dict[str, dict[str, Any]] = {}

    for k in range(n_folds):
        if use_oof:
            tr_sites = [r for r in dataset if r["fold"] != k]
            va_sites = [r for r in dataset if r["fold"] == k]
        else:
            tr_sites = list(dataset)
            va_sites = list(dataset)
        tr_mixed = _group_mixed_rows(tr_sites)
        g_rate, op_p, lang_op_p = compute_hierarchical_op_priors(
            tr_sites, m_global=m_global, m_lang=m_lang
        )
        _model_k, _x_k, ranker_k = _fit_xgb_ranker(tr_mixed, smoke=smoke, seed=seed + k)
        if va_sites:
            if ranker_k is None:
                margins = np.zeros(len(va_sites), dtype=np.float64)
            else:
                X_va = np.asarray([r["x"] for r in va_sites], dtype=np.float32)
                margins = np.asarray(ranker_k.predict(X_va), dtype=np.float64).reshape(-1)
            for r, m in zip(va_sites, margins):
                oof_p_gbdt[r["_idx"]] = _sigmoid(float(m))
                oof_prior[r["_idx"]] = _lookup_hier_prior(
                    g_rate, op_p, lang_op_p, r["language"], r["op"]
                )
        va_mixed = _group_mixed_rows(va_sites)
        fold_stats[str(k)] = {
            "n_train_sites": len(tr_sites),
            "n_train_mixed_suts": len(tr_mixed),
            "n_val_sites": len(va_sites),
            "n_val_mixed_suts": len(va_mixed),
            "used_dummy_fallback": ranker_k is None,
        }

    all_mixed = _group_mixed_rows(dataset)
    by_lang_mixed: dict[str, list[tuple[str, list[dict[str, Any]]]]] = {}
    for rid, grp in all_mixed:
        by_lang_mixed.setdefault(grp[0]["language"], []).append((rid, grp))

    blend_by_language: dict[str, dict[str, float]] = {}
    per_lang_metrics: dict[str, dict[str, Any]] = {}
    for lang in sorted(set(by_lang_mixed) | {r["language"] for r in dataset}):
        groups = by_lang_mixed.get(lang, [])
        if not groups:
            blend_by_language[lang] = {
                "gbdt_weight": DEFAULT_BLEND_GBDT_WEIGHT,
                "op_weight": DEFAULT_BLEND_OP_WEIGHT,
            }
            per_lang_metrics[lang] = {"n_mixed_suts": 0}
            continue
        best_key = None
        best_w = DEFAULT_BLEND_GBDT_WEIGHT
        best_m = None
        for wg in BLEND_GRID:
            metrics_w = _eval_blend_groups(groups, oof_p_gbdt, oof_prior, wg)
            key = (
                metrics_w["mrr"],
                -metrics_w["probes_to_first_survivor"],
                -abs(wg - DEFAULT_BLEND_GBDT_WEIGHT),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_w = wg
                best_m = metrics_w
        w_gbdt = round(float(best_w), 10)
        w_op = round(1.0 - w_gbdt, 10)
        blend_by_language[lang] = {"gbdt_weight": w_gbdt, "op_weight": w_op}
        xmt_m = aggregate_metrics(
            [
                ranking_metrics(
                    [int(it["y"]) for it in grp],
                    [-float(site_gbdt.xmt_priority(it["op"])) for it in grp],
                )
                for _rid, grp in groups
            ]
        )
        per_lang_metrics[lang] = {
            "n_mixed_suts": len(groups),
            "gbdt_only": _eval_blend_groups(groups, oof_p_gbdt, oof_prior, 1.0),
            "op_prior_only": _eval_blend_groups(groups, oof_p_gbdt, oof_prior, 0.0),
            "default_blend": _eval_blend_groups(groups, oof_p_gbdt, oof_prior, DEFAULT_BLEND_GBDT_WEIGHT),
            "tuned_blend": best_m,
            "tuned_weights": {"gbdt_weight": w_gbdt, "op_weight": w_op},
            "xmt": xmt_m,
        }

    # Aggregate OOF metrics across all mixed SUTs using each language's tuned weights.
    tuned_rows = []
    default_rows = []
    gbdt_rows = []
    prior_rows = []
    xmt_rows = []
    for _rid, grp in all_mixed:
        lang = grp[0]["language"]
        wb = blend_by_language[lang]
        labels = [int(it["y"]) for it in grp]
        tuned_rows.append(
            ranking_metrics(
                labels,
                [wb["gbdt_weight"] * oof_p_gbdt[it["_idx"]] + wb["op_weight"] * oof_prior[it["_idx"]] for it in grp],
            )
        )
        default_rows.append(
            ranking_metrics(
                labels,
                [
                    DEFAULT_BLEND_GBDT_WEIGHT * oof_p_gbdt[it["_idx"]]
                    + DEFAULT_BLEND_OP_WEIGHT * oof_prior[it["_idx"]]
                    for it in grp
                ],
            )
        )
        gbdt_rows.append(ranking_metrics(labels, [oof_p_gbdt[it["_idx"]] for it in grp]))
        prior_rows.append(ranking_metrics(labels, [oof_prior[it["_idx"]] for it in grp]))
        xmt_rows.append(ranking_metrics(labels, [-float(site_gbdt.xmt_priority(it["op"])) for it in grp]))

    # Final full-pool priors + ranker model.
    global_rate, op_priors, lang_op_priors = compute_hierarchical_op_priors(
        dataset, m_global=m_global, m_lang=m_lang
    )
    final_model, _final_x, final_ranker = _fit_xgb_ranker(all_mixed, smoke=smoke, seed=seed)

    bundle = {
        "schema_version": 3,
        "kind": "site_gbdt_native",
        "objective": "rank:pairwise",
        "feature_names": list(site_gbdt.SITE_GBDT_FEATURE_NAMES),
        "models": [final_model],
        "op_survival_priors": {k: round(float(v), 12) for k, v in op_priors.items()},
        "lang_op_survival_priors": {
            lk: {ok: round(float(ov), 12) for ok, ov in lv.items()}
            for lk, lv in lang_op_priors.items()
        },
        "global_op_prior": round(float(global_rate), 12),
        "blend_gbdt_weight": DEFAULT_BLEND_GBDT_WEIGHT,
        "blend_op_weight": DEFAULT_BLEND_OP_WEIGHT,
        "blend_by_language": blend_by_language,
    }
    bundle_path = out_dir / "v32_site_ranker_bundle.json"
    bundle_path.write_text(json.dumps(bundle, separators=(",", ":")) + "\n", encoding="utf-8")

    # Emit exact float32-matched parity fixture for src/site_ranker.rs::score_feature_rows_with_lang.
    parity_indices = _stratified_sample(
        list(range(len(dataset))),
        SITE_PARITY_LIMIT,
        lambda i: dataset[i]["language"],
    )
    parity_rows = []
    for i in parity_indices:
        row = dataset[i]
        x32 = [_f32(float(v)) for v in row["x"]]
        expected = _score_site_ranker_bundle_row(bundle, x32, row["op"], row["language"])
        parity_rows.append(
            {
                "x": x32,
                "op": row["op"],
                "lang": row["language"],
                "expected": float(expected),
            }
        )
    parity_path = out_dir / "site_ranker_v32_parity.json"
    parity_path.write_text(json.dumps(parity_rows, separators=(",", ":")) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    metrics = {
        "n_sites": len(dataset),
        "n_skipped_sites": skipped,
        "n_mixed_suts": len(all_mixed),
        "n_folds": n_folds,
        "used_oof": use_oof,
        "m_global": float(m_global),
        "m_lang": float(m_lang),
        "global_op_prior": float(global_rate),
        "n_ops": len(op_priors),
        "n_lang_ops": sum(len(v) for v in lang_op_priors.values()),
        "used_final_dummy_fallback": final_ranker is None,
        "overall": {
            "gbdt_only": aggregate_metrics(gbdt_rows),
            "op_prior_only": aggregate_metrics(prior_rows),
            "default_blend": aggregate_metrics(default_rows),
            "tuned_blend": aggregate_metrics(tuned_rows),
            "xmt": aggregate_metrics(xmt_rows),
        },
        "by_language": per_lang_metrics,
        "blend_by_language": blend_by_language,
        "folds": fold_stats,
        "parity_rows": len(parity_rows),
        "bundle_path": str(bundle_path),
        "parity_path": str(parity_path),
        "train_seconds": round(elapsed, 3),
    }
    return bundle, metrics


def _iter_matrix_mutants(matrices: list[dict[str, Any]]) -> list[tuple[str, str, dict[str, str], str]]:
    """Return list of (language, mutant_id, {test_id: outcome}, repo_id)."""
    out: list[tuple[str, str, dict[str, str], str]] = []
    for entry in matrices:
        lang = _normalize_lang(entry.get("language") or "unknown")
        repo_id = str(entry.get("repo_id") or "")
        # Format A0: build_v32_pools.py {"kill_matrix": {"matrix": {test_id: {mutant_id: outcome}}}}
        nested_km = entry.get("kill_matrix")
        matrix_obj = None
        if isinstance(nested_km, dict) and isinstance(nested_km.get("matrix"), dict):
            matrix_obj = nested_km["matrix"]
        elif isinstance(entry.get("matrix"), dict):
            matrix_obj = entry["matrix"]
        # Format A: {"matrix": {test_id: {mutant_id: outcome}}}
        if matrix_obj is not None:
            by_mutant: dict[str, dict[str, str]] = {}
            for tid, mut_map in matrix_obj.items():
                if not isinstance(mut_map, dict):
                    continue
                for mid, outcome in mut_map.items():
                    if outcome is None:
                        continue
                    cell = str(outcome).strip().upper()
                    if not cell or cell in ("UNREACHED", "NOT_REACHED", "SKIPPED"):
                        continue
                    by_mutant.setdefault(str(mid), {})[str(tid)] = cell
            for mid, cells in sorted(by_mutant.items()):
                out.append((lang, mid, cells, repo_id))
            continue
        # Format B: {"mutants": {mutant_id: {test_id: outcome}}}
        if isinstance(entry.get("mutants"), dict):
            for mid, test_map in sorted(entry["mutants"].items()):
                if not isinstance(test_map, dict):
                    continue
                cells = {
                    str(tid): str(oc).strip().upper()
                    for tid, oc in test_map.items()
                    if oc is not None and str(oc).strip().upper() not in ("", "UNREACHED", "NOT_REACHED", "SKIPPED")
                }
                out.append((lang, str(mid), cells, repo_id))
            continue
        # Format C: {"mutant_id": ..., "cells": {test_id: outcome} | [{test_id, mutant_id, verdict}]}
        raw_cells = entry.get("cells")
        if isinstance(raw_cells, dict) and entry.get("mutant_id") is not None:
            cells = {
                str(tid): str(oc).strip().upper()
                for tid, oc in raw_cells.items()
                if oc is not None and str(oc).strip().upper() not in ("", "UNREACHED", "NOT_REACHED", "SKIPPED")
            }
            out.append((lang, str(entry["mutant_id"]), cells, repo_id))
        elif isinstance(raw_cells, list):
            by_mutant_c: dict[str, dict[str, str]] = {}
            for cell in raw_cells:
                if not isinstance(cell, dict):
                    continue
                mid = cell.get("mutant_id")
                tid = cell.get("test_id")
                verdict = cell.get("verdict") or cell.get("outcome")
                if mid is None or tid is None or verdict is None:
                    continue
                v = str(verdict).strip().upper()
                if not v or v in ("UNREACHED", "NOT_REACHED", "SKIPPED"):
                    continue
                by_mutant_c.setdefault(str(mid), {})[str(tid)] = v
            for mid, cells in sorted(by_mutant_c.items()):
                out.append((lang, mid, cells, repo_id))
    return out


def _first_assert_kill_probe(order: list[str], cells: dict[str, str]) -> int:
    for rank, tid in enumerate(order, start=1):
        if cells.get(tid) == "ASSERT_KILL":
            return rank
    return len(order) + 1


def _summarize_sapient(rows: list[dict[str, float]]) -> dict[str, Any]:
    if not rows:
        return {
            "n_mutants": 0,
            "mean_covering_tests": 0.0,
            "mean_assert_kills": 0.0,
            "sapient_mean_probes": 0.0,
            "alphabetical_mean_probes": 0.0,
            "random_expected_mean_probes": 0.0,
            "pct_reduction_vs_random": 0.0,
            "pct_reduction_vs_alphabetical": 0.0,
        }
    sap = float(np.mean([r["sapient_probes"] for r in rows]))
    alp = float(np.mean([r["alpha_probes"] for r in rows]))
    rnd = float(np.mean([r["random_expected"] for r in rows]))
    return {
        "n_mutants": len(rows),
        "mean_covering_tests": float(np.mean([r["n_tests"] for r in rows])),
        "mean_assert_kills": float(np.mean([r["n_assert_kills"] for r in rows])),
        "sapient_mean_probes": sap,
        "alphabetical_mean_probes": alp,
        "random_expected_mean_probes": rnd,
        "pct_reduction_vs_random": float((rnd - sap) / rnd * 100.0) if rnd > 0 else 0.0,
        "pct_reduction_vs_alphabetical": float((alp - sap) / alp * 100.0) if alp > 0 else 0.0,
    }


def evaluate_sapient_ordering(
    matrices: list[dict[str, Any]],
    p_defect_by_test: dict[str, float],
    *,
    stage1_bundle: dict[str, Any] | None = None,
    pool_by_id: dict[str, dict[str, Any]] | None = None,
    min_match_coverage: float = 0.0,
) -> dict[str, Any]:
    """Benchmark SAPIENT sibling-test kill ordering using ascending p_defect(T_i)."""
    p_cache = dict(p_defect_by_test)
    n_scored_by_bundle = 0
    n_missing_default = 0
    n_matched_lookups = 0
    n_total_lookups = 0
    seen_selectors: set[tuple[str, str]] = set()
    matched_selectors: set[tuple[str, str]] = set()

    def _candidate_keys(tid: str, repo_id: str) -> list[str]:
        repo_lo = repo_id.lower()
        norm_tid = tid.replace("\\", "/").lstrip("./")
        keys: list[str] = []
        if repo_id:
            keys.append(f"{repo_id}::{tid}")
            keys.append(f"{repo_lo}::{tid}")
            if norm_tid != tid:
                keys.append(f"{repo_lo}::{norm_tid}")
        keys.append(tid)
        if norm_tid != tid:
            keys.append(norm_tid)
        # Fallback for C# Namespace.Class.Method vs path::Method and Rust module paths.
        short = norm_tid.replace("/", ".").rsplit("::", 1)[-1].rsplit(".", 1)[-1]
        if repo_lo and short:
            keys.append(f"{repo_lo}::__short__::{short}")
        return keys

    def _resolve_p(tid: str, repo_id: str) -> float:
        nonlocal n_scored_by_bundle, n_missing_default, n_matched_lookups, n_total_lookups
        n_total_lookups += 1
        sel_key = (repo_id.lower(), tid)
        seen_selectors.add(sel_key)
        cands = _candidate_keys(tid, repo_id)
        for key in cands:
            if key and key in p_cache:
                n_matched_lookups += 1
                matched_selectors.add(sel_key)
                return float(p_cache[key])
        if stage1_bundle is not None and pool_by_id is not None:
            rec = None
            for key in cands:
                if key and key in pool_by_id:
                    rec = pool_by_id[key]
                    break
            if rec is not None:
                x32 = v2_features.v32_clean_vector(rec)
                pv = _score_stage1_bundle_row(stage1_bundle, x32, str(rec.get("language") or ""))
                p_cache[tid] = pv
                if repo_id:
                    p_cache[f"{repo_id}::{tid}"] = pv
                    p_cache[f"{repo_id.lower()}::{tid}"] = pv
                n_scored_by_bundle += 1
                n_matched_lookups += 1
                matched_selectors.add(sel_key)
                return pv
        n_missing_default += 1
        return 0.5

    # Build lookup of which matrix entries are strictly mixed SUTs.
    all_rows: list[dict[str, float]] = []
    mixed_rows: list[dict[str, float]] = []
    by_lang: dict[str, list[dict[str, float]]] = {}
    mixed_by_lang: dict[str, list[dict[str, float]]] = {}
    for entry in matrices:
        entry_is_mixed = bool(entry.get("is_mixed_sut"))
        for lang, _mid, cells, repo_id in _iter_matrix_mutants([entry]):
            covering = sorted(cells)
            n = len(covering)
            k = sum(1 for tid in covering if cells[tid] == "ASSERT_KILL")
            if n < 2 or k < 1:
                continue
            p_map = {tid: _resolve_p(tid, repo_id) for tid in covering}
            sapient_order = sorted(covering, key=lambda t: (p_map[t], t))
            alpha_order = covering
            row = {
                "n_tests": float(n),
                "n_assert_kills": float(k),
                "sapient_probes": float(_first_assert_kill_probe(sapient_order, cells)),
                "alpha_probes": float(_first_assert_kill_probe(alpha_order, cells)),
                "random_expected": float((n + 1.0) / (k + 1.0)),
            }
            all_rows.append(row)
            by_lang.setdefault(lang, []).append(row)
            if entry_is_mixed or k < n:
                mixed_rows.append(row)
                mixed_by_lang.setdefault(lang, []).append(row)

    match_coverage = (n_matched_lookups / n_total_lookups) if n_total_lookups > 0 else 1.0
    selector_coverage = (len(matched_selectors) / len(seen_selectors)) if seen_selectors else 1.0
    if min_match_coverage > 0.0 and n_total_lookups > 0 and match_coverage < min_match_coverage:
        raise RuntimeError(
            f"SAPIENT selector match coverage {match_coverage:.4f} ({n_matched_lookups}/{n_total_lookups}) "
            f"< required {min_match_coverage:.2f}"
        )

    return {
        "overall": _summarize_sapient(all_rows),
        "mixed_matrices_only": _summarize_sapient(mixed_rows),
        "by_language": {lang: _summarize_sapient(rows) for lang, rows in sorted(by_lang.items())},
        "mixed_by_language": {lang: _summarize_sapient(rows) for lang, rows in sorted(mixed_by_lang.items())},
        "n_scored_by_bundle": n_scored_by_bundle,
        "n_missing_default": n_missing_default,
        "n_matched_lookups": n_matched_lookups,
        "n_total_lookups": n_total_lookups,
        "match_coverage": round(match_coverage, 6),
        "n_matched_selectors": len(matched_selectors),
        "n_total_selectors": len(seen_selectors),
        "selector_coverage": round(selector_coverage, 6),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1-pool", required=True, help="JSONL pool from build_v32_pools.py")
    ap.add_argument("--site-pool", default=None, help="Optional site-level JSONL from build_v32_pools.py")
    ap.add_argument("--matrices", default=None, help="Optional kill-matrix JSONL from build_v32_pools.py")
    ap.add_argument("--out-dir", required=True, help="Output directory for bundles, parity fixtures, and report")
    ap.add_argument("--native-bin", default=None, help="Optional test-audit binary path recorded in report")
    ap.add_argument("--smoke", action="store_true", help="Fast small-estimator mode for smoke verification")
    ap.add_argument("--m-lang", type=float, default=15.0, help="Hierarchical (lang, op) smoothing weight")
    ap.add_argument("--m-global", type=float, default=5.0, help="Global op smoothing weight")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    for p in (args.stage1_pool, args.site_pool, args.matrices):
        _block_holdout(p)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage1_bundle, stage1_metrics, oof_p_by_test, pool_by_id = _train_stage1(
        Path(args.stage1_pool), out_dir, smoke=bool(args.smoke), seed=int(args.seed)
    )
    print(
        f"stage1 done: rows={stage1_metrics['n_rows']} folds={stage1_metrics['n_folds']} "
        f"pr_auc={stage1_metrics['calibrated_oof']['pr_auc']}",
        flush=True,
    )

    stage3_metrics: dict[str, Any] | None = None
    if args.site_pool:
        _site_bundle, stage3_metrics = _train_stage3(
            Path(args.site_pool),
            pool_by_id,
            out_dir,
            smoke=bool(args.smoke),
            seed=int(args.seed),
            m_global=float(args.m_global),
            m_lang=float(args.m_lang),
        )
        print(
            f"stage3 done: sites={stage3_metrics['n_sites']} mixed={stage3_metrics['n_mixed_suts']} "
            f"tuned_mrr={stage3_metrics['overall']['tuned_blend']['mrr']:.4f}",
            flush=True,
        )

    sapient_metrics: dict[str, Any] | None = None
    if args.matrices:
        matrices = _load_jsonl(args.matrices)
        # Allow matrix rows to supply embedded test records for out-of-pool tests.
        for entry in matrices:
            t_recs = entry.get("test_records") or entry.get("records")
            if isinstance(t_recs, dict):
                repo_id = str(entry.get("repo_id") or "")
                for tid, rec in t_recs.items():
                    if isinstance(rec, dict):
                        pool_by_id.setdefault(str(tid), rec)
                        if repo_id:
                            pool_by_id.setdefault(f"{repo_id}::{tid}", rec)
        sapient_metrics = evaluate_sapient_ordering(
            matrices,
            oof_p_by_test,
            stage1_bundle=stage1_bundle,
            pool_by_id=pool_by_id,
            min_match_coverage=0.0 if args.smoke else 0.80,
        )
        print(
            f"sapient selectors={sapient_metrics['n_matched_selectors']}/{sapient_metrics['n_total_selectors']} "
            f"({sapient_metrics['selector_coverage']:.3f}) "
            f"lookups={sapient_metrics['n_matched_lookups']}/{sapient_metrics['n_total_lookups']} "
            f"({sapient_metrics['match_coverage']:.3f})",
            flush=True,
        )
        print(
            f"sapient done: mutants={sapient_metrics['overall']['n_mutants']} "
            f"sapient_probes={sapient_metrics['overall']['sapient_mean_probes']:.3f} "
            f"vs_random={sapient_metrics['overall']['pct_reduction_vs_random']:.1f}% | "
            f"mixed_only mutants={sapient_metrics['mixed_matrices_only']['n_mutants']} "
            f"vs_random={sapient_metrics['mixed_matrices_only']['pct_reduction_vs_random']:.1f}%",
            flush=True,
        )

    native_info = None
    if args.native_bin:
        nb = Path(args.native_bin)
        native_info = {"path": str(nb), "exists": nb.is_file()}

    report = {
        "schema_version": "v3.2",
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "native_bin": native_info,
        "stage1": stage1_metrics,
        "stage3": stage3_metrics,
        "sapient": sapient_metrics,
    }
    report_path = out_dir / "gbdt_v32_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
