#!/usr/bin/env python3
"""M8 decision 2: ablate logit(p_4m) input column on current depth-5 direct_xgb climb_cv OOF."""
import argparse, json, os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ML = HERE.parent
V3 = Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(ML.parent / ".scanner-validation" / "v3")))
ART = Path(os.environ.get("TEST_AUDIT_ML_ARTIFACTS", str(V3 / "ml")))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import direct_xgb
import hillclimb
import m8_lang_balance as mb
import overlap_audit


def summarize(rows, y, p, w_prop, non_v1_mask):
    langs = np.array([r["language"] for r in rows])
    out = {
        "overall": {
            "propensity": mb.metric_block(y, p, w_prop),
            "unweighted": mb.metric_block(y, p, np.ones(len(y))),
        },
        "non_v1_aidev": {
            "n": int(non_v1_mask.sum()), "pos": int(y[non_v1_mask].sum()),
            "repos": len({rows[i]["repo_id"] for i in np.where(non_v1_mask)[0]}),
            "propensity": mb.metric_block(y[non_v1_mask], p[non_v1_mask], w_prop[non_v1_mask]),
            "unweighted": mb.metric_block(y[non_v1_mask], p[non_v1_mask], np.ones(int(non_v1_mask.sum()))),
        },
        "by_language_propensity": {},
    }
    for lang in ("python", "csharp", "typescript", "rust"):
        mask = langs == lang
        if not mask.any() or int(y[mask].sum()) == 0:
            continue
        out["by_language_propensity"][lang] = mb.metric_block(y[mask], p[mask], w_prop[mask])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(V3 / "mined_v2" / "v2_train_pool.jsonl"))
    ap.add_argument("--incumbent-score", default=str(HERE / "v2_pipeline_out" / "m8" / "current_incumbent" / "score.json"))
    ap.add_argument("--out-dir", default=str(HERE / "v2_pipeline_out" / "m8" / "logit_ablation"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_all = hillclimb.load_pool(args.pool)
    climb, canary = hillclimb.partition(rows_all, canary_frac=0.2, seed=0)
    climb_rows = [r for r, m in zip(rows_all, climb) if m]
    w_prop = hillclimb.propensity_weights(climb_rows)
    idx = overlap_audit.load_r2_index(ML)
    non_v1_mask = np.array([r["repo_id"] not in idx.repo_set for r in climb_rows], bool)
    out = {"non_v1_repo_count_in_r2": len(idx.repo_set), "climb_rows": len(climb_rows),
           "non_v1_aidev_rows": int(non_v1_mask.sum()), "models": {}}
    for label, inc in (("with_logit_p4", True), ("without_logit_p4", False)):
        meta = direct_xgb.train_direct_xgb(
            args.pool, args.incumbent_score, out_dir / label, ART / "final_4m", ART / "calibration.json",
            canary_frac=0.2, seed=0, lang_balance_weight=False, include_logit_p4=inc,
        )
        oof = json.load(open(out_dir / label / "oof.json"))
        y = np.asarray(oof["y"], int)
        p = np.asarray(oof["p"], float)
        out["models"][label] = {
            "include_logit_p4": inc,
            "metrics": summarize(climb_rows, y, p, w_prop, non_v1_mask),
            "thresholds": meta.get("thresholds"),
            "calibration": {k: meta.get("calibration_diagnostics", {}).get(k) for k in
                            ("pi_mined", "pi_mined_weighted", "pi_random_control",
                             "prior_shift_bayes_intercept", "prior_shift_applied",
                             "random_control_mean_p", "random_control_gap", "pi_random_control_by_language", "tail_gt_070",
                             "weighted_precision", "weighted_wilson_lcb", "n_eff",
                             "tau_block", "tau_audit", "tier", "active_threshold")},
        }
    (out_dir / "results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
