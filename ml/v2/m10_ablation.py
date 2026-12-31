#!/usr/bin/env python3
"""M10 feature ablation: raw v2.1 43 features vs shortcut-cleaned 36 features on climb_cv."""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ML = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import direct_xgb
import hillclimb
import m10_analyze as ma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--incumbent-score", default=str(HERE / "v2_pipeline_out" / "m8" / "current_incumbent" / "score.json"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for label, fset in (("raw_v21_43", "v2_43"), ("shortcut_clean_36", "v21_clean")):
        run_dir = out_dir / label
        meta = direct_xgb.train_direct_xgb(
            args.pool, args.incumbent_score, run_dir, ML / "final_4m", ML / "calibration.json",
            canary_frac=0.2, seed=0, feature_set=fset,
        )
        rows, y, fold, p, oof = ma.load_oof(args.pool, run_dir / "oof.json")
        ev = ma.evaluate(rows, y, p, fold)
        ev14 = ma.evaluate(rows, y, p, fold, subset_folds=[1, 2, 3, 4])
        result[label] = {
            "feature_set": fset, "n_features": len(meta["features"]),
            "features": meta["features"],
            "all_folds": ma.summarize_candidate(label, ev),
            "folds_1_4": ma.summarize_candidate(label, ev14),
        }
        print(label, "prop PR-AUC", round(ev["metrics"]["propensity_weighted"]["pr_auc"], 4),
              "unweighted", round(ev["metrics"]["unweighted"]["pr_auc"], 4),
              "rc", ev["random_control_check"], flush=True)
    (out_dir / "ablation.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
