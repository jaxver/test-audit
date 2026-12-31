#!/usr/bin/env python3
"""Leak-free direct-label XGBClassifier candidate over [logit(p_4m), 43 v2 features].

No teacher pseudo-labels: each of 5 fold classifiers fits binary labels y directly.
Deployment averages per-fold calibrated probabilities (outside the 5-fold training pool).
Calibrators are fitted with propensity/stratum weights plus a Bayes prior-odds shift toward the
random_control stratum prevalence; tau_block stays null unless the weighted precision/LCB guard passes.
"""
import argparse, json, shutil, sys
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
ML = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import calibrate
import hillclimb
import train_cross_student as tc
import v2_features as vf

XGB_PARAMS = dict(n_estimators=300, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.3,
                  reg_lambda=5.0, tree_method="hist", device="cpu", random_state=0, eval_metric="logloss")


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).astype(np.float32)


def language_balance_weights(rows):
    langs = np.array([r.get("language") for r in rows])
    uniq, counts = np.unique(langs, return_counts=True)
    by_lang = dict(zip(uniq, counts))
    w = np.array([1.0 / np.sqrt(float(by_lang[r.get("language")])) for r in rows], float)
    return w / w.mean() if w.mean() > 0 else w


def repo_balance_weights(rows):
    repos = np.array([r.get("repo_id") for r in rows])
    uniq, counts = np.unique(repos.astype(str), return_counts=True)
    by_repo = dict(zip(uniq, counts))
    w = np.array([1.0 / np.sqrt(float(by_repo[str(r.get("repo_id"))])) for r in rows], float)
    return w / w.mean() if w.mean() > 0 else w


def training_sample_weights(rows, lang_balance_weight=False, repo_balanced_weight=False, downweight_vb_ret=False):
    w = np.ones(len(rows), float)
    if lang_balance_weight:
        w *= language_balance_weights(rows)
    if repo_balanced_weight:
        w *= repo_balance_weights(rows)
    if downweight_vb_ret:
        for i, r in enumerate(rows):
            sac = r.get("sac_counts") or {}
            if int(sac.get("vb_valid", 0) or 0) == 1 and int(sac.get("ret_valid", 0) or 0) == 0:
                w[i] *= 0.5
    return w


def prior_diagnostics(climb_rows, y, sample_weight):
    y = np.asarray(y, int)
    pi_mined = float(y.mean()) if len(y) else 0.0
    rc_mask = np.array([r.get("slice") == "random_control" for r in climb_rows], bool)
    pi_rc = float(y[rc_mask].mean()) if rc_mask.any() else None
    pi_mined_weighted = float(calibrate.weighted_prevalence(y, sample_weight))
    delta = calibrate.bayes_prior_shift(pi_mined_weighted, pi_rc)
    return {
        "pi_mined": pi_mined,
        "pi_mined_weighted": pi_mined_weighted,
        "pi_random_control": pi_rc,
        "pi_nat": pi_rc,
        "prior_shift_bayes_intercept": float(delta),
        "prior_shift_applied": bool(delta != 0.0),
    }


def train_direct_xgb(pool_path, incumbent_score_path, out_dir, base_4m_dir, base_cal_path, canary_frac=0.2, seed=0,
                     lang_balance_weight=False, include_logit_p4=False, feature_set="v2_43",
                     downweight_vb_ret=False, repo_balanced_weight=False):
    out_dir = Path(out_dir)
    rows = tc.load_pool_enriched(pool_path)
    climb, canary = hillclimb.partition(rows, canary_frac=canary_frac, seed=seed)
    ci = np.where(climb)[0]
    cani = np.where(canary)[0]
    climb_rows = [rows[i] for i in ci]
    y = np.array([r["y"] for r in climb_rows], int)
    fold = hillclimb.assign_folds(climb_rows, seed=seed)
    vec_fn = lambda rec: vf.vector_for(rec, feature_set)
    feature_names = vf.feature_names_for(feature_set)
    X43 = np.array([vec_fn(r["record"]) for r in rows], np.float32)
    if include_logit_p4:
        inc = json.load(open(incumbent_score_path))
        inc_p = np.asarray(inc["p"], float)
        if len(inc_p) != len(rows):
            raise SystemExit(f"incumbent score length {len(inc_p)} != pool rows {len(rows)}")
        p4 = np.clip(inc_p, 1e-6, 1 - 1e-6)
        X = np.hstack([logit(p4)[:, None], X43]).astype(np.float32)
    else:
        X = X43.astype(np.float32)
    Xc = X[ci]
    train_w = training_sample_weights(climb_rows, lang_balance_weight=lang_balance_weight,
                                      repo_balanced_weight=repo_balanced_weight,
                                      downweight_vb_ret=downweight_vb_ret)
    if not (lang_balance_weight or repo_balanced_weight or downweight_vb_ret):
        train_w = None
    margins_climb = np.zeros((5, len(ci)), np.float32)
    margins_can = np.zeros((5, len(cani)), np.float32)
    models = []
    for k in range(5):
        tr = fold != k
        clf = XGBClassifier(**XGB_PARAMS)
        if train_w is None:
            clf.fit(Xc[tr], y[tr])
        else:
            clf.fit(Xc[tr], y[tr], sample_weight=train_w[tr])
        models.append(clf)
        margins_climb[k] = clf.predict(Xc, output_margin=True).astype(np.float32)
        if len(cani):
            margins_can[k] = clf.predict(X[cani], output_margin=True).astype(np.float32)
    w_climb = hillclimb.propensity_weights(climb_rows)
    prior = prior_diagnostics(climb_rows, y, w_climb)
    oof_p, ens_climb, cals = calibrate.calibrate_ensemble(
        margins_climb, y, fold, method="platt", sample_weight=w_climb, pi_nat=None,
    )
    rc_check = calibrate.random_control_check(y, oof_p, climb_rows, tol=0.015)
    if not rc_check["pass"]:
        raise AssertionError(f"random_control calibration check failed: {rc_check}")
    rc_by_lang = calibrate.random_control_by_language(y, oof_p, climb_rows, tol=0.015)
    tail_check = calibrate.reliability_tail(y, oof_p, threshold=0.70)
    thresholds = calibrate.thresholds_for_oof({"p": oof_p, "y": y, "fold": fold, "sample_weight": w_climb})
    thresholds.update({
        "pi_mined": prior["pi_mined"],
        "pi_mined_weighted": prior["pi_mined_weighted"],
        "pi_random_control": prior["pi_random_control"],
        "prior_shift_bayes_intercept": prior["prior_shift_bayes_intercept"],
        "prior_shift_applied": False,
        "prior_shift_diagnostic_only": True,
        "prior_shift_reason": "weighted Platt already calibrates random_control slice; applying candidate shift fails random_control ±0.015 check",
        "random_control_check": rc_check,
        "random_control_mean_p": rc_check["mean_p"],
        "random_control_gap": rc_check["gap"],
        "pi_random_control_by_language": rc_by_lang,
        "tail_gt_070": tail_check,
        "sample_weighted_platt": True,
        "language_balance_weight": bool(lang_balance_weight),
        "repo_balanced_weight": bool(repo_balanced_weight),
        "downweight_vb_ret": bool(downweight_vb_ret),
        "feature_set": feature_set,
        "include_logit_p4": bool(include_logit_p4),
    })
    metrics = tc.report_block("direct_xgb_oof", climb_rows, oof_p, y)
    p_full = np.zeros(len(rows), np.float64)
    p_full[ci] = oof_p
    if len(cani):
        per = [calibrate.apply_calibrator(cals[k], margins_can[k]) for k in range(5)]
        p_full[cani] = np.mean(per, axis=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = out_dir / "bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    if include_logit_p4:
        base_dir = bundle / "base_4m"
        base_dir.mkdir()
        shutil.copy2(Path(base_4m_dir) / "model.ubj", base_dir / "model.ubj")
        shutil.copy2(Path(base_4m_dir) / "pca.npz", base_dir / "pca.npz")
        shutil.copy2(Path(base_4m_dir) / "meta.json", base_dir / "meta.json")
        shutil.copy2(Path(base_cal_path), base_dir / "calibration.json")
    mdir = bundle / "models"
    mdir.mkdir()
    for k, clf in enumerate(models):
        clf.save_model(str(mdir / f"model{k}.ubj"))
    bmeta = {
        "schema_version": 2, "model": "v2_direct_xgb_4m", "backbone": "direct_xgb",
        "bundle_type": "v2_direct_xgb", "feature_set": feature_set,
        "feature_names": feature_names, "max_len": 2048,
        "base_dir": "base_4m" if include_logit_p4 else None,
        "models_dir": "models", "model_glob": "model*.ubj",
        "include_logit_p4": bool(include_logit_p4),
        "metrics": metrics, "gate4": None,
    }
    (bundle / "meta.json").write_text(json.dumps(bmeta, indent=1))
    calibration = {
        "method": "platt", "calibrators": cals,
        "sample_weighted_platt": True,
        "pi_mined": prior["pi_mined"],
        "pi_mined_weighted": prior["pi_mined_weighted"],
        "pi_random_control": prior["pi_random_control"],
        "pi_nat": prior["pi_nat"],
        "prior_shift_bayes_intercept": prior["prior_shift_bayes_intercept"],
        "prior_shift_applied": False,
        "prior_shift_diagnostic_only": True,
        "prior_shift_reason": thresholds.get("prior_shift_reason"),
        "random_control_check": thresholds.get("random_control_check"),
        "random_control_mean_p": thresholds.get("random_control_mean_p"),
        "random_control_gap": thresholds.get("random_control_gap"),
        "pi_random_control_by_language": thresholds.get("pi_random_control_by_language"),
        "tail_gt_070": thresholds.get("tail_gt_070"),
        "tau_block": thresholds.get("tau_block"),
        "tau_audit": thresholds.get("tau_audit"),
        "tier": thresholds.get("tier"),
        "weighted_precision": thresholds.get("weighted_precision"),
        "weighted_wilson_lcb": thresholds.get("weighted_wilson_lcb"),
        "n_eff": thresholds.get("n_eff"),
        "tau_block_rule": thresholds.get("tau_block_rule"),
        "active_threshold": thresholds.get("active_threshold"),
        "tau_block_weighted_precision": thresholds.get("tau_block_weighted_precision"),
        "tau_block_weighted_wilson_lcb": thresholds.get("tau_block_weighted_wilson_lcb"),
        "tau_block_n_eff": thresholds.get("tau_block_n_eff"),
        "tau_audit_weighted_precision": thresholds.get("tau_audit_weighted_precision"),
        "tau_audit_weighted_wilson_lcb": thresholds.get("tau_audit_weighted_wilson_lcb"),
        "random_control_mean_p": thresholds.get("random_control_mean_p"),
        "random_control_gap": thresholds.get("random_control_gap"),
        "tail_gt_070": thresholds.get("tail_gt_070"),
        "include_logit_p4": bool(include_logit_p4),
        "feature_set": feature_set,
        "repo_balanced_weight": bool(repo_balanced_weight),
        "downweight_vb_ret": bool(downweight_vb_ret),
        "wilson_only": True,
        "fitted_on": "climb_cv OOF propensity-weighted Platt without extra prior shift",
    }
    (bundle / "calibration.json").write_text(json.dumps(calibration, indent=1))
    (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=1))
    (out_dir / "score.json").write_text(json.dumps({"p": p_full.tolist()}))
    (out_dir / "oof.json").write_text(json.dumps({
        "ids": [rows[i]["id"] for i in ci], "p": oof_p.tolist(), "y": y.tolist(),
        "fold": fold.tolist(), "method": "platt", "sample_weight": w_climb.tolist(),
        "pi_mined": prior["pi_mined"], "pi_mined_weighted": prior["pi_mined_weighted"],
        "pi_random_control": prior["pi_random_control"],
        "prior_shift_bayes_intercept": prior["prior_shift_bayes_intercept"]}))
    meta = {
        "backbone": "direct_xgb", "hidden": None, "pool": str(pool_path),
        "rows": len(rows), "climb_rows": len(ci), "canary_rows": len(cani),
        "epochs": 0, "steps": 0, "head_steps": 0, "lr": 0, "batch": 0, "seed": seed,
        "canary_frac": canary_frac, "calibration": "platt", "fold_seconds": [],
        "stage_a": None, "metrics": metrics, "thresholds": thresholds,
        "calibration_diagnostics": calibration,
        "gate4": None, "peak_vram_gb": 0.0, "gates": None,
        "pool_ids": [r["id"] for r in rows], "features": feature_names,
        "direct_xgb": {"incumbent_score": str(incumbent_score_path) if include_logit_p4 else None, "models": 5,
                       "max_depth": XGB_PARAMS["max_depth"],
                       "lang_balance_weight": bool(lang_balance_weight),
                       "repo_balanced_weight": bool(repo_balanced_weight),
                       "downweight_vb_ret": bool(downweight_vb_ret),
                       "feature_set": feature_set,
                       "training_weight_sum": float(train_w.sum()) if train_w is not None else float(len(climb_rows)),
                       "downweighted_rows": int(sum(1 for r in climb_rows if downweight_vb_ret and
                           int((r.get("sac_counts") or {}).get("vb_valid", 0) or 0) == 1 and
                           int((r.get("sac_counts") or {}).get("ret_valid", 0) or 0) == 0)),
                       "include_logit_p4": bool(include_logit_p4)},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"direct_xgb trained oof PR-AUC={metrics['pr_auc']:.4f} tier={thresholds['tier']}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--incumbent-score", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--canary-frac", type=float, default=0.2)
    ap.add_argument("--lang-balance-weight", action="store_true")
    ap.add_argument("--repo-balanced-weight", action="store_true")
    ap.add_argument("--downweight-vb-ret", action="store_true")
    ap.add_argument("--feature-set", choices=("v2_43", "v21_clean", "v22_clean"), default="v2_43")
    ap.add_argument("--include-logit-p4", action="store_true")
    args = ap.parse_args()
    if "holdout" in args.pool.lower():
        raise SystemExit("refusing holdout pool")
    if args.include_logit_p4 and not args.incumbent_score:
        raise SystemExit("--incumbent-score required when --include-logit-p4 is set")
    train_direct_xgb(args.pool, args.incumbent_score, args.out_dir, ML / "final_4m", ML / "calibration.json",
                     canary_frac=args.canary_frac, lang_balance_weight=args.lang_balance_weight,
                     include_logit_p4=args.include_logit_p4, feature_set=args.feature_set,
                     downweight_vb_ret=args.downweight_vb_ret, repo_balanced_weight=args.repo_balanced_weight)


if __name__ == "__main__":
    main()
