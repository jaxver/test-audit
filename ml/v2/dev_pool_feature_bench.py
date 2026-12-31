"""Pure-feature v2 lift on the schema_version 2 dev_pool (never opens holdout).
Compares incumbent 4M_coderank OOF with XGB over r2 33 scalars and v2 43 scalars (r2 + 10 taint_signals)."""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
import hillclimb  # noqa: E402
import r2_features as R  # noqa: E402
import v2_features as V  # noqa: E402

ML = HERE.parent
PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.3,
              reg_lambda=5.0, tree_method="hist", eval_metric="logloss", random_state=0, device="cpu")


def main():
    from xgboost import XGBClassifier
    r2 = [json.loads(l) for l in open(ML / "r2_rows.jsonl")]
    by_id = {r["id"]: i for i, r in enumerate(r2)}
    v2 = [json.loads(l) for l in open(HERE / "data" / "dev_pool_v2.jsonl")]
    hold_keys = set()
    for line in open(ML / "pairs.jsonl"):
        r = json.loads(line)
        if r["split"] == "holdout":
            x = r["record"]
            hold_keys.add((x["repo_id"], x["file_path"], x["test_id"]))
    sel = []
    for r in v2:
        rid = f"dev:{r['id']}"
        assert rid in by_id, rid
        rec = r["record"]
        assert (rec["repo_id"], rec["file_path"], rec["test_id"]) not in hold_keys
        sel.append((r2[by_id[rid]], rec))
    ids = [row["id"] for row, _ in sel]
    y = np.array([row["y"] for row, _ in sel], int)
    for line in open(ML / "label_overrides.jsonl"):
        o = json.loads(line)
        if o.get("changed") and f"dev:{o['id']}" in ids:
            y[ids.index(f"dev:{o['id']}")] = int(o["adjudicated"] == "DEFECT")
    fold = np.array([row["fold"] for row, _ in sel], int)
    recs = [rec for _, rec in sel]
    old = np.array([R.vector(rec) for rec in recs], np.float32)
    new = np.array([V.vector(rec) for rec in recs], np.float32)
    taint = new[:, len(R.V2_COLS):]
    print(f"dev_pool rows={len(recs)} pos={int(y.sum())} folds={sorted(set(fold.tolist()))} "
          f"callees={sum(bool(r.get('resolved_sut_callees')) for r in recs)} "
          f"resolved_sut={sum(bool(r.get('resolved_sut')) for r in recs)}", flush=True)

    def oof(X):
        p = np.zeros(len(X))
        for k in range(5):
            tr, te = fold != k, fold == k
            m = XGBClassifier(**PARAMS).fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        return p

    o = json.load(open(ML / "r2_oof.json"))
    out = {}
    runs = {"incumbent_4M_coderank": np.array(o["runs"]["4M_coderank"]["xgb"]["p"], float)[
                [by_id[i] for i in ids]],
            "old_33_scalars": oof(old), "v2_43_scalars": oof(new), "taint_10_only": oof(taint)}
    print(f"note: incumbent p pow2 adjusted by label overrides={int(sum(1 for i in range(len(y)) if y[i] != [row['y'] for row, _ in sel][i]))}")
    for name, p in runs.items():
        res = {"pr_auc": float(ap(y, p)),
               "p_at_r25": hillclimb.precision_at_recall(y, p, 0.25),
               "p_at_r50": hillclimb.precision_at_recall(y, p, 0.50),
               "by_language": {}}
        for lang in ("python", "csharp"):
            mask = np.array([r["language"] == lang for r in recs])
            if y[mask].sum():
                res["by_language"][lang] = float(ap(y[mask], p[mask]))
        out[name] = res
        print(f"{name:24} PR-AUC={res['pr_auc']:.4f} P@R25={res['p_at_r25']:.3f} P@R50={res['p_at_r50']:.3f} "
              f"py={res['by_language'].get('python', float('nan')):.4f} cs={res['by_language'].get('csharp', float('nan')):.4f}", flush=True)
    out["delta_v2_vs_old_33"] = out["v2_43_scalars"]["pr_auc"] - out["old_33_scalars"]["pr_auc"]
    out["delta_v2_vs_incumbent"] = out["v2_43_scalars"]["pr_auc"] - out["incumbent_4M_coderank"]["pr_auc"]
    (HERE / "data" / "dev_pool_feature_bench.json").write_text(json.dumps(out, indent=1))
    print("deltas:", json.dumps({k: out[k] for k in ("delta_v2_vs_old_33", "delta_v2_vs_incumbent")}))


if __name__ == "__main__":
    main()
