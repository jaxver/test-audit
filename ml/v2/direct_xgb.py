#!/usr/bin/env python3
"""Leak-free direct-label XGBClassifier candidate over [logit(p_4m), 43 v2 features].

No teacher pseudo-labels: each of 5 fold classifiers fits binary labels y directly.
Deployment averages per-fold calibrated probabilities (outside the 5-fold training pool).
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


def train_direct_xgb(pool_path, incumbent_score_path, out_dir, base_4m_dir, base_cal_path, canary_frac=0.2, seed=0):
    out_dir = Path(out_dir)
    rows = hillclimb.load_pool(pool_path)
    climb, canary = hillclimb.partition(rows, canary_frac=canary_frac, seed=seed)
    ci = np.where(climb)[0]
    cani = np.where(canary)[0]
    climb_rows = [rows[i] for i in ci]
    inc = json.load(open(incumbent_score_path))
    inc_p = np.asarray(inc["p"], float)
    if len(inc_p) != len(rows):
        raise SystemExit(f"incumbent score length {len(inc_p)} != pool rows {len(rows)}")
    y = np.array([r["y"] for r in climb_rows], int)
    fold = hillclimb.assign_folds(climb_rows, seed=seed)
    X43 = np.array([vf.vector(r["record"]) for r in rows], np.float32)
    p4 = np.clip(inc_p, 1e-6, 1 - 1e-6)
    X = np.hstack([logit(p4)[:, None], X43]).astype(np.float32)
    Xc = X[ci]
    margins_climb = np.zeros((5, len(ci)), np.float32)
    margins_can = np.zeros((5, len(cani)), np.float32)
    models = []
    for k in range(5):
        tr = fold != k
        clf = XGBClassifier(**XGB_PARAMS).fit(Xc[tr], y[tr])
        models.append(clf)
        margins_climb[k] = clf.predict(Xc, output_margin=True).astype(np.float32)
        if len(cani):
            margins_can[k] = clf.predict(X[cani], output_margin=True).astype(np.float32)
    oof_p, ens_climb, cals = calibrate.calibrate_ensemble(margins_climb, y, fold, method="platt")
    thresholds = calibrate.thresholds_for_oof({"p": oof_p, "y": y, "fold": fold})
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
        "bundle_type": "v2_direct_xgb", "feature_names": list(vf.FEATURE_NAMES), "max_len": 2048,
        "base_dir": "base_4m", "models_dir": "models", "model_glob": "model*.ubj",
        "metrics": metrics, "gate4": None,
    }
    (bundle / "meta.json").write_text(json.dumps(bmeta, indent=1))
    calibration = {"method": "platt", "calibrators": cals, "tau_block": thresholds.get("tau_block"),
                   "tau_audit": thresholds.get("tau_audit"), "wilson_only": True,
                   "fitted_on": "climb_cv OOF direct_xgb"}
    (bundle / "calibration.json").write_text(json.dumps(calibration, indent=1))
    (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=1))
    (out_dir / "score.json").write_text(json.dumps({"p": p_full.tolist()}))
    (out_dir / "oof.json").write_text(json.dumps({
        "ids": [rows[i]["id"] for i in ci], "p": oof_p.tolist(), "y": y.tolist(),
        "fold": fold.tolist(), "method": "platt"}))
    meta = {
        "backbone": "direct_xgb", "hidden": None, "pool": str(pool_path),
        "rows": len(rows), "climb_rows": len(ci), "canary_rows": len(cani),
        "epochs": 0, "steps": 0, "head_steps": 0, "lr": 0, "batch": 0, "seed": seed,
        "canary_frac": canary_frac, "calibration": "platt", "fold_seconds": [],
        "stage_a": None, "metrics": metrics, "thresholds": thresholds,
        "gate4": None, "peak_vram_gb": 0.0, "gates": None,
        "pool_ids": [r["id"] for r in rows], "features": list(vf.FEATURE_NAMES),
        "direct_xgb": {"incumbent_score": str(incumbent_score_path), "models": 5},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"direct_xgb trained oof PR-AUC={metrics['pr_auc']:.4f}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--incumbent-score", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--canary-frac", type=float, default=0.2)
    args = ap.parse_args()
    if "holdout" in args.pool.lower():
        raise SystemExit("refusing holdout pool")
    train_direct_xgb(args.pool, args.incumbent_score, args.out_dir, ML / "final_4m", ML / "calibration.json",
                     canary_frac=args.canary_frac)


if __name__ == "__main__":
    main()
