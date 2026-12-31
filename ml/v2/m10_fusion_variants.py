#!/usr/bin/env python3
"""M10 strictly-nested v2.1 fusion variants from saved coderank OOF cross margins."""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ML = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import calibrate
import hillclimb
import m10_analyze as ma
import train_cross_student as tc


def run_variant(rows, y, fold, z_oof, feature_set, row_weight=None):
    f_margins, _, models = tc.fusion_fold_margins(
        rows, z_oof, y, fold, device="cpu", feature_set=feature_set, row_weight=row_weight,
    )
    w = hillclimb.propensity_weights(rows)
    oof_p, ens_p, cals = calibrate.calibrate_ensemble(
        f_margins, y, fold, method="platt", sample_weight=w, pi_nat=None,
    )
    rc = calibrate.random_control_check(y, oof_p, rows, tol=0.015)
    if not rc["pass"]:
        raise AssertionError(f"random_control calibration check failed: {rc}")
    return oof_p, f_margins, cals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--coderank-oof", required=True)
    ap.add_argument("--feature-set", default="v21_clean")
    ap.add_argument("--feature-sets", default="v21_clean,v2_43")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows, y, fold, p_main, oof = ma.load_oof(args.pool, args.coderank_oof)
    if "z_oof" not in oof:
        raise SystemExit("coderank oof.json missing z_oof")
    z_oof = np.asarray(oof["z_oof"], np.float64)
    result = {}
    variants = [
        ("baseline_no_weights", {}),
        ("downweight_vb_ret", {"downweight_vb_ret": True}),
        ("repo_balanced", {"repo_balanced_weight": True}),
        ("downweight_vb_ret_plus_repo_balanced", {"downweight_vb_ret": True, "repo_balanced_weight": True}),
    ]
    feature_sets = [s.strip() for s in args.feature_sets.split(",") if s.strip()]
    for feature_set in feature_sets:
        result[feature_set] = {}
        for label, opts in variants:
            rw = tc.training_row_weights(rows, **opts) if opts else None
            p, fm, cals = run_variant(rows, y, fold, z_oof, feature_set, row_weight=rw)
            ev = ma.evaluate(rows, y, p, fold)
            ev14 = ma.evaluate(rows, y, p, fold, subset_folds=[1, 2, 3, 4])
            result[feature_set][label] = {
                "feature_set": feature_set,
                "options": opts,
                "training_weight_sum": float(rw.sum()) if rw is not None else float(len(rows)),
                "downweighted_rows": int(sum(1 for r in rows if opts.get("downweight_vb_ret") and
                    int((r.get("sac_counts") or {}).get("vb_valid", 0) or 0) == 1 and
                    int((r.get("sac_counts") or {}).get("ret_valid", 0) or 0) == 0)),
                "all_folds": ma.summarize_candidate(f"{feature_set}:{label}", ev),
                "folds_1_4": ma.summarize_candidate(f"{feature_set}:{label}", ev14),
                "p": p.tolist(),
            }
            print(feature_set, label, "prop PR-AUC", round(ev["metrics"]["propensity_weighted"]["pr_auc"], 4),
                  "unweighted", round(ev["metrics"]["unweighted"]["pr_auc"], 4), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
