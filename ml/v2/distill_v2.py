#!/usr/bin/env python3
"""Distilled 4M_coderank + v2-features student candidate for the v2 pipeline.

Student input: [logit(p_4m), 43 v2 scalar features]; target: logit(teacher OOF probability).
WARNING: legacy candidate has 2nd-order cross-fold target leakage (teacher OOF targets for fold k come from models
trained with fold k labels); keep for audit only, do not deploy. run_v2_pipeline defaults --distill off.
OOF predictions on climb_cv use 5-fold cross-fitting; deployment model trains on all climb_cv rows.
"""
import argparse, json, os, shutil, sys
from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
ML = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import calibrate
import hillclimb
import train_cross_student as tc
import v2_features as vf

XGB_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.3,
                  reg_lambda=5.0, tree_method="hist", device="cpu", random_state=0)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).astype(np.float32)


def train_distilled(teacher_run, pool_path, incumbent_score_path, out_dir, base_4m_dir, base_cal_path):
    teacher_run = Path(teacher_run)
    out_dir = Path(out_dir)
    teacher_meta = json.load(open(teacher_run / "meta.json"))
    oof = json.load(open(teacher_run / "oof.json"))
    rows = hillclimb.load_pool(pool_path)
    inc = json.load(open(incumbent_score_path))
    inc_p = np.asarray(inc["p"], float)
    if len(inc_p) != len(rows):
        raise SystemExit(f"incumbent score length {len(inc_p)} != pool rows {len(rows)}")
    id_to_idx = {r["id"]: i for i, r in enumerate(rows)}
    climb_idx = np.array([id_to_idx[str(i)] for i in oof["ids"]], int)
    climb_set = set(climb_idx.tolist())
    canary_idx = np.array([i for i in range(len(rows)) if i not in climb_set], int)
    climb_rows = [rows[i] for i in climb_idx]
    y = np.asarray(oof["y"], int)
    fold = np.asarray(oof["fold"], int)
    teacher_p = np.asarray(oof["p"], float)
    X_v2 = np.array([vf.vector(r["record"]) for r in rows], np.float32)
    p4 = np.clip(inc_p, 1e-6, 1 - 1e-6)
    X = np.hstack([logit(p4)[:, None], X_v2]).astype(np.float32)
    Xc = X[climb_idx]
    target = logit(teacher_p)
    raw_oof = np.zeros(len(climb_rows), np.float32)
    for k in range(5):
        tr, te = fold != k, fold == k
        m = XGBRegressor(**XGB_PARAMS).fit(Xc[tr], target[tr])
        raw_oof[te] = m.predict(Xc[te]).astype(np.float32)
    cal = calibrate.fit_platt(raw_oof, y)
    oof_p = calibrate.apply_calibrator(cal, raw_oof)
    thresholds = calibrate.thresholds_for_oof({"p": oof_p, "y": y, "fold": fold})
    metrics = tc.report_block("distilled_oof", climb_rows, oof_p, y)
    full = XGBRegressor(**XGB_PARAMS).fit(Xc, target)
    raw_all = full.predict(X).astype(np.float32)
    p_all = calibrate.apply_calibrator(cal, raw_all)
    p_full = np.zeros(len(rows), np.float64)
    p_full[climb_idx] = oof_p
    if len(canary_idx):
        p_full[canary_idx] = p_all[canary_idx]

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
    full.save_model(str(bundle / "student.ubj"))
    bmeta = {
        "schema_version": 2, "model": "v2_distilled_4m", "backbone": "distilled",
        "bundle_type": "v2_distilled", "feature_names": list(vf.FEATURE_NAMES), "max_len": 2048,
        "student_file": "student.ubj", "base_dir": "base_4m",
        "teacher_backbone": teacher_meta.get("backbone"), "teacher_run": str(teacher_run),
        "metrics": metrics, "gate4": None,
    }
    (bundle / "meta.json").write_text(json.dumps(bmeta, indent=1))
    calibration = {"method": "platt", "calibrator": cal, "tau_block": thresholds.get("tau_block"),
                   "tau_audit": thresholds.get("tau_audit"), "wilson_only": True,
                   "fitted_on": "climb_cv OOF distilled"}
    (bundle / "calibration.json").write_text(json.dumps(calibration, indent=1))
    (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=1))
    (out_dir / "score.json").write_text(json.dumps({"p": p_full.tolist()}))
    (out_dir / "oof.json").write_text(json.dumps({
        "ids": [rows[i]["id"] for i in climb_idx], "p": oof_p.tolist(), "y": y.tolist(),
        "fold": fold.tolist(), "margins": [raw_oof.tolist()], "method": "platt",
        "teacher_ids": list(oof["ids"]), "teacher_p": teacher_p.tolist()}))
    meta = {
        "backbone": "distilled", "teacher_backbone": teacher_meta.get("backbone"),
        "teacher_run": str(teacher_run), "hidden": None, "pool": str(pool_path),
        "rows": len(rows), "climb_rows": len(climb_idx), "canary_rows": len(canary_idx),
        "epochs": 0, "steps": 0, "head_steps": 0, "lr": 0, "batch": 0, "seed": 0,
        "canary_frac": teacher_meta.get("canary_frac"), "calibration": "platt", "fold_seconds": [],
        "stage_a": teacher_meta.get("stage_a"), "metrics": metrics, "thresholds": thresholds,
        "gate4": None, "peak_vram_gb": 0.0, "gates": None,
        "pool_ids": [r["id"] for r in rows], "features": list(vf.FEATURE_NAMES),
        "student": {"incumbent_score": str(incumbent_score_path), "teacher_pr_auc": float(metrics["pr_auc"]),
                    "raw_oof_mean": float(raw_oof.mean()), "raw_oof_std": float(raw_oof.std())},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"distilled student trained teacher={teacher_meta.get('backbone')} oof PR-AUC={metrics['pr_auc']:.4f}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-run", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--incumbent-score", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if "holdout" in args.pool.lower():
        raise SystemExit("refusing holdout pool")
    train_distilled(args.teacher_run, args.pool, args.incumbent_score, args.out_dir, ML / "final_4m", ML / "calibration.json")


if __name__ == "__main__":
    main()
