#!/usr/bin/env python3
"""Milestone 8: square-root language-balance weight test on depth-5 direct_xgb climb_cv OOF."""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent
ML = HERE.parent
V3 = Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(ML.parent / ".scanner-validation" / "v3")))
ART = Path(os.environ.get("TEST_AUDIT_ML_ARTIFACTS", str(V3 / "ml")))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import calibrate
import direct_xgb
import hillclimb


def metric_block(y, p, w):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    w = np.asarray(w, float)
    total_pos_w = float(np.sum(w * y))
    order = np.argsort(-p, kind="stable")
    yw = y[order] * w[order]
    ww = w[order]
    rec = np.cumsum(yw) / max(total_pos_w, 1e-12)
    prec = np.cumsum(yw) / np.maximum(np.cumsum(ww), 1e-12)
    hit = np.where(rec >= 0.25)[0]
    k = max(1, int(round(0.10 * len(y))))
    top = order[:k]
    tw = w[top]
    ty = y[top]
    top_prec = float(np.sum(tw * ty) / max(np.sum(tw), 1e-12))
    n_eff = float(np.sum(tw) ** 2 / max(np.sum(tw * tw), 1e-12))
    return {
        "n": int(len(y)), "pos": int(y.sum()),
        "pr_auc": float(ap(y, p, sample_weight=w)) if 0 < y.sum() < len(y) else float("nan"),
        "p_at_r25": float(prec[hit[0]]) if len(hit) else 0.0,
        "wilson_lcb_top10": float(calibrate.wilson_lcb(top_prec * n_eff, n_eff, 0.90)),
        "brier": float(np.average((p - y) ** 2, weights=w)),
    }


def evaluate(rows, y, p, w_prop):
    langs = np.array([r["language"] for r in rows])
    out = {"unweighted": metric_block(y, p, np.ones(len(y))), "propensity_weighted": metric_block(y, p, w_prop), "by_language": {}}
    for lang in ("python", "csharp", "typescript", "rust"):
        mask = langs == lang
        if not mask.any() or int(y[mask].sum()) == 0:
            continue
        out["by_language"][lang] = {
            "unweighted": metric_block(y[mask], p[mask], np.ones(int(mask.sum()))),
            "propensity_weighted": metric_block(y[mask], p[mask], w_prop[mask]),
        }
    return out


def main():
    ap_cli = argparse.ArgumentParser()
    ap_cli.add_argument("--pool", default=str(V3 / "mined_v2" / "v2_train_pool.jsonl"))
    ap_cli.add_argument("--incumbent-score", default=str(HERE / "v2_pipeline_out" / "m8" / "current_incumbent" / "score.json"))
    ap_cli.add_argument("--out-dir", default=str(HERE / "v2_pipeline_out" / "m8" / "lang_balance"))
    args = ap_cli.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_all = hillclimb.load_pool(args.pool)
    climb, canary = hillclimb.partition(rows_all, canary_frac=0.2, seed=0)
    climb_rows = [r for r, m in zip(rows_all, climb) if m]
    w_prop = hillclimb.propensity_weights(climb_rows)
    result = {}
    for label, lb in (("unweighted", False), ("sqrt_lang_balanced", True)):
        run_dir = out_dir / label
        meta = direct_xgb.train_direct_xgb(
            args.pool, args.incumbent_score, run_dir, ART / "final_4m", ART / "calibration.json",
            canary_frac=0.2, seed=0, lang_balance_weight=lb,
        )
        oof = json.load(open(run_dir / "oof.json"))
        y = np.asarray(oof["y"], int)
        p = np.asarray(oof["p"], float)
        result[label] = {
            "lang_balance_weight": lb,
            "metrics": evaluate(climb_rows, y, p, w_prop),
            "thresholds": meta.get("thresholds"),
            "calibration": {k: meta.get("calibration_diagnostics", {}).get(k) for k in
                            ("pi_mined", "pi_random_control", "prior_shift_bayes_intercept",
                             "tau_block", "tau_audit", "tier", "weighted_precision",
                             "weighted_wilson_lcb", "n_eff")},
        }
        print(label, json.dumps(result[label]["metrics"]["unweighted"]), flush=True)
    (out_dir / "results.json").write_text(json.dumps(result, indent=1))
    print("wrote", out_dir / "results.json")


if __name__ == "__main__":
    main()
