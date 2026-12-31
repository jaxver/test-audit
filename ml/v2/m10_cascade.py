#!/usr/bin/env python3
"""M10 offline OOF evaluation of a 2-stage direct_xgb -> coderank cascade."""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ML = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import hillclimb
import m10_analyze as ma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--direct-oof", required=True)
    ap.add_argument("--coderank-oof", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows, y, fold, p_direct, oof_d = ma.load_oof(args.pool, args.direct_oof)
    rows_c, yc, fold_c, p_cross, oof_c = ma.load_oof(args.pool, args.coderank_oof)
    if [r["id"] for r in rows] != [r["id"] for r in rows_c]:
        raise SystemExit("direct and coderank oof rows differ")
    langs = np.asarray([r["language"] for r in rows])
    base = ma.evaluate(rows, y, p_direct, fold)
    cross_ev = ma.evaluate(rows, y, p_cross, fold)
    rules = []
    specs = [
        ("coderank_all", lambda: np.ones(len(rows), bool)),
        ("csharp_rust_only", lambda: np.isin(langs, ["csharp", "rust"])),
        ("uncertain_0.15_0.85", lambda: (p_direct >= 0.15) & (p_direct <= 0.85)),
        ("uncertain_0.10_0.90", lambda: (p_direct >= 0.10) & (p_direct <= 0.90)),
        ("uncertain_0.30_0.70", lambda: (p_direct >= 0.30) & (p_direct <= 0.70)),
        ("csharp_rust_plus_uncertain_0.15_0.85", lambda: ((p_direct >= 0.15) & (p_direct <= 0.85)) | np.isin(langs, ["csharp", "rust"])),
        ("csharp_rust_plus_uncertain_0.10_0.90", lambda: ((p_direct >= 0.10) & (p_direct <= 0.90)) | np.isin(langs, ["csharp", "rust"])),
        ("csharp_rust_plus_uncertain_0.20_0.80", lambda: ((p_direct >= 0.20) & (p_direct <= 0.80)) | np.isin(langs, ["csharp", "rust"])),
    ]
    for frac in (0.10, 0.15, 0.20, 0.30):
        cutoff = float(np.quantile(p_direct, 1.0 - frac))
        pct = int(round(frac * 100))
        specs.append((f"top_{pct}pct_p_direct_{cutoff:.4f}", lambda c=cutoff: p_direct >= c))
        specs.append((f"top_{pct}pct_plus_csharp_rust", lambda c=cutoff: (p_direct >= c) | np.isin(langs, ["csharp", "rust"])))
    for label, make_route in specs:
        route = make_route()
        lo, hi, include_cs_rs = 0.0, 0.0, False
        p_final = np.where(route, p_cross, p_direct)
        ev = ma.evaluate(rows, y, p_final, fold)
        ev14 = ma.evaluate(rows, y, p_final, fold, subset_folds=[1, 2, 3, 4])
        rules.append({
            "rule": label, "lo": lo, "hi": hi, "include_csharp_rust": include_cs_rs,
            "routed_rows": int(route.sum()), "routed_pos": int(y[route].sum()),
            "routed_fraction": float(route.mean()),
            "routed_by_lang": {lang: int(((langs == lang) & route).sum()) for lang in ("python", "csharp", "typescript", "rust")},
            "all_folds": ma.summarize_candidate(label, ev),
            "folds_1_4": ma.summarize_candidate(label, ev14),
        })
        print(label, "routed", int(route.sum()), "prop PR-AUC", round(ev["metrics"]["propensity_weighted"]["pr_auc"], 4),
              "unweighted", round(ev["metrics"]["unweighted"]["pr_auc"], 4), flush=True)
    result = {
        "direct_xgb": ma.summarize_candidate("direct_xgb", base),
        "coderank_fusion": ma.summarize_candidate("coderank_fusion", cross_ev),
        "cascade_rules": rules,
    }
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
