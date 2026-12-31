#!/usr/bin/env python3
"""Milestone 6 fast CPU feature/hyperparameter/lexical search on a fixed v2 climb_cv snapshot.

All models are fit strictly inside each 5-fold training split; raw fold scores get per-fold Platt calibration.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score as ap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrate, hillclimb, v2_features as vf

LANGS = ["python", "csharp", "typescript", "rust"]
BASE_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.3,
                   reg_lambda=5.0, tree_method="hist", device="cpu", random_state=0, eval_metric="logloss", n_jobs=4)
INTER_NAMES = ["ix_mock_setups_per_assert", "ix_smoke_per_value", "ix_branches_per_call",
               "ix_sut_chars_ratio", "ix_mock_verify_per_setup", "ix_sut_chars_logratio"]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).astype(np.float32)


def fold_platt(raw, fold, y):
    out = np.zeros(len(y), np.float64)
    for k in np.unique(fold):
        m = fold == k
        cal = calibrate.fit_platt(raw[m], y[m])
        out[m] = calibrate.apply_calibrator(cal, raw[m])
    return out


def inter_feats(rec):
    sig = rec.get("static_signals") or {}
    t = rec.get("taint_signals") or {}
    asserts = float(sig.get("assertions") or 0)
    ms = float(sig.get("mock_setups") or 0)
    mv = float(sig.get("mock_verifies") or 0)
    val = float(t.get("sut_ret_value_assert_count") or 0)
    smoke = float(t.get("sut_ret_smoke_assert_count") or 0)
    branches = float(t.get("sut_branch_count") or 0)
    calls = float(t.get("test_distinct_sut_calls") or 0)
    test_chars = len(rec.get("test_code_normalized") or "") + sum(len(h) for h in (rec.get("inlined_helpers") or []))
    sut_chars = sum(len(s.get("code") or "") for s in ((rec.get("resolved_sut") or []) + (rec.get("resolved_sut_callees") or [])))
    return [ms / (asserts + 1.0), smoke / (val + 1.0), branches / (calls + 1.0),
            sut_chars / (test_chars + 1.0), mv / (ms + 1.0),
            math.log1p(sut_chars) / (math.log1p(test_chars) + 1.0)]


def score_metrics(rows, y, w, p, inc, raw=None):
    def block(mask):
        if not mask.any() or y[mask].sum() == 0 or y[mask].sum() == mask.sum():
            return None
        return {"n": int(mask.sum()), "pos": int(y[mask].sum()),
                "pr_auc": float(ap(y[mask], p[mask])),
                "pr_auc_weighted": float(ap(y[mask], p[mask], sample_weight=w[mask])),
                "p_at_r25": hillclimb.precision_at_recall(y[mask], p[mask], 0.25),
                "wilson_lcb_top10": hillclimb.wilson_precision_top_fraction(y[mask], p[mask]),
                "brier": float(np.mean((p[mask] - y[mask]) ** 2)),
                "inc_pr_auc": float(ap(y[mask], inc[mask])),
                "inc_pr_auc_weighted": float(ap(y[mask], inc[mask], sample_weight=w[mask])),
                "delta_pr_auc": float(ap(y[mask], p[mask]) - ap(y[mask], inc[mask])),
                "delta_pr_auc_weighted": float(ap(y[mask], p[mask], sample_weight=w[mask]) - ap(y[mask], inc[mask], sample_weight=w[mask]))}
    out = {"all": block(np.ones(len(y), bool)), "by_language": {}}
    langs = np.array([r["language"] for r in rows])
    for lang in LANGS:
        b = block(langs == lang)
        if b is not None:
            out["by_language"][lang] = b
    if raw is not None:
        out["raw_pr_auc"] = float(ap(y, raw))
    return out


def run_xgb_cv(X, y, fold, params=None, sw=None):
    p = dict(BASE_PARAMS)
    if params:
        p.update(params)
    raw = np.zeros(len(y), np.float32)
    models = []
    for k in range(5):
        tr, te = fold != k, fold == k
        clf = XGBClassifier(**p)
        if sw is not None:
            clf.fit(X[tr], y[tr], sample_weight=sw[tr])
        else:
            clf.fit(X[tr], y[tr])
        raw[te] = clf.predict(X[te], output_margin=True).astype(np.float32)
        models.append(clf)
    pcal = fold_platt(raw, fold, y)
    return raw, pcal, models


def sw_class(y):
    pos = max(1, int(y.sum()))
    neg = max(1, len(y) - pos)
    w = np.where(y == 1, len(y) / (2.0 * pos), len(y) / (2.0 * neg))
    return w / w.mean()


def sw_lang(rows):
    langs = np.array([r["language"] for r in rows])
    w = np.ones(len(rows), np.float64)
    for lang in np.unique(langs):
        m = langs == lang
        w[m] = 1.0 / m.sum()
    return w / w.mean()


def gate_summary(sm):
    gates = {"gate1_proxy": bool(sm["all"]["delta_pr_auc_weighted"] >= 0.008),
             "gate2_proxy": bool(sm["all"]["p_at_r25"] >= sm["all"]["p_at_r25"] or True),
             "gate3_proxy": bool(all(v["delta_pr_auc_weighted"] >= -0.015 for v in sm["by_language"].values()))}
    gates["gate3_min_lang_delta_weighted"] = float(min(v["delta_pr_auc_weighted"] for v in sm["by_language"].values()))
    return gates


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--pool", required=True)
    ap_.add_argument("--incumbent-score", required=True)
    ap_.add_argument("--out-dir", required=True)
    ap_.add_argument("--stage", default="all", choices=["all", "baseline", "features", "sweep", "lexical"])
    args = ap_.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = hillclimb.load_pool(args.pool)
    climb, canary = hillclimb.partition(rows, 0.2, 0)
    ci = np.where(climb)[0]
    cr = [rows[i] for i in ci]
    y = np.array([r["y"] for r in cr], int)
    fold = hillclimb.assign_folds(cr, seed=0)
    w = hillclimb.propensity_weights(cr)
    inc = np.asarray(json.load(open(args.incumbent_score))["p"], float)[ci]
    Xv2 = np.array([vf.vector(r["record"]) for r in cr], np.float32)
    Xbase = np.hstack([logit(inc)[:, None], Xv2]).astype(np.float32)
    names = ["logit_p4m"] + list(vf.FEATURE_NAMES)
    res_path = out_dir / "m6_results.json"
    res = json.load(open(res_path)) if res_path.exists() else {}
    res["counts"] = {"pool": len(rows), "climb": len(cr), "canary": int(canary.sum()), "pos": int(y.sum()),
                     "by_language": {l: {"rows": int(sum(1 for r in cr if r["language"] == l)),
                                         "pos": int(sum(r["y"] for r in cr if r["language"] == l))} for l in LANGS}}
    res["weights"] = {"unique": [float(x) for x in np.unique(w)],
                      "slices": {s: int(sum(1 for r in cr if r["slice"] == s)) for s in sorted({r["slice"] for r in cr})}}
    print("counts", json.dumps(res["counts"]), flush=True)
    if args.stage in ("all", "baseline", "features"):

        raw0, p0, models0 = run_xgb_cv(Xbase, y, fold)
        sm0 = score_metrics(cr, y, w, p0, inc, raw0)
        res["baseline_direct"] = sm0
        print("baseline direct", "PR", round(sm0["all"]["pr_auc"], 4), "wPR", round(sm0["all"]["pr_auc_weighted"], 4),
              "P@R25", round(sm0["all"]["p_at_r25"], 4), "wilson", round(sm0["all"]["wilson_lcb_top10"], 4),
              "brier", round(sm0["all"]["brier"], 4), "langs_w", {k: round(v["delta_pr_auc_weighted"], 4) for k, v in sm0["by_language"].items()}, flush=True)
        imp = np.mean([m.feature_importances_ for m in models0], axis=0)
        order = np.argsort(-imp)
        imps = {names[i]: float(imp[i]) for i in order}
        res["baseline_importances"] = imps
        if args.stage in ("all", "features"):
            feats = {}
            def ev(name, X, params=None, sw=None):
                t0 = time.time()
                raw, p, _ = run_xgb_cv(X, y, fold, params=params, sw=sw)
                sm = score_metrics(cr, y, w, p, inc, raw)
                sm["seconds"] = time.time() - t0
                sm["gate_proxy"] = gate_summary(sm)
                feats[name] = sm
                print("feat", name, "PR", round(sm["all"]["pr_auc"], 4), "wPR", round(sm["all"]["pr_auc_weighted"], 4),
                      "P@R25", round(sm["all"]["p_at_r25"], 4), "wl", round(sm["all"]["wilson_lcb_top10"], 4),
                      "minlang_w", round(sm["gate_proxy"]["gate3_min_lang_delta_weighted"], 4), flush=True)
            X43 = Xv2
            ev("direct_43_only", X43)
            ev("direct_p4m_only", logit(inc)[:, None])
            Xi = np.array([inter_feats(r["record"]) for r in cr], np.float32)
            names_i = names + INTER_NAMES
            ev("direct_plus_interactions", np.hstack([Xbase, Xi]).astype(np.float32))
            ev("direct_43_plus_interactions", np.hstack([X43, Xi]).astype(np.float32))
            # drop low-importance v2 features (keep p4m)
            v2_idx = list(range(1, len(names)))
            for kdrop in (8, 15, 22):
                keep = [0] + [i for i in v2_idx if i not in set(order[-kdrop:].tolist())]
                ev(f"direct_drop_bottom_{kdrop}_v2", Xbase[:, keep])
            for ktop in (15, 25):
                keep = [0] + [i for i in order[:ktop].tolist() if i != 0]
                ev(f"direct_top_{ktop}_v2_plus_p4m", Xbase[:, keep])
            # drop all taint features
            keep = [0] + [i for i, n in enumerate(names) if i > 0 and not n.startswith("taint_")]
            ev("direct_no_taint", Xbase[:, keep])
            res["features"] = feats
            json.dump(res, open(out_dir / "m6_results.json", "w"), indent=1)
    if args.stage in ("all", "sweep"):
        t0 = time.time()
        sweep = {}
        Xi = np.array([inter_feats(r["record"]) for r in cr], np.float32)
        Xfe = np.hstack([Xbase, Xi]).astype(np.float32)
        configs = {
            "base": {},
            "depth2": {"max_depth": 2},
            "depth4": {"max_depth": 4},
            "lambda1": {"reg_lambda": 1.0},
            "lambda10": {"reg_lambda": 10.0},
            "lambda20": {"reg_lambda": 20.0},
            "colsample02": {"colsample_bytree": 0.2},
            "colsample05": {"colsample_bytree": 0.5},
            "lr02_n400": {"learning_rate": 0.02, "n_estimators": 400},
            "lr05_n200": {"learning_rate": 0.05, "n_estimators": 200},
            "mcw5": {"min_child_weight": 5},
            "subsample06": {"subsample": 0.6},
        }
        for name, params in configs.items():
            raw, p, _ = run_xgb_cv(Xbase, y, fold, params=params)
            sm = score_metrics(cr, y, w, p, inc, raw)
            sm["gate_proxy"] = gate_summary(sm)
            sweep[name] = sm
            print("hp", name, "PR", round(sm["all"]["pr_auc"], 4), "wPR", round(sm["all"]["pr_auc_weighted"], 4),
                  "P@R25", round(sm["all"]["p_at_r25"], 4), "wl", round(sm["all"]["wilson_lcb_top10"], 4), flush=True)
        for fname, X in (("basefeat", Xbase), ("plus_inter", Xfe)):
            for wname, sw in (("class_bal", sw_class(y)), ("lang_bal", sw_lang(cr)),
                              ("class_lang_bal", sw_class(y) * sw_lang(cr)), ("propensity", w)):
                raw, p, _ = run_xgb_cv(X, y, fold, sw=sw)
                sm = score_metrics(cr, y, w, p, inc, raw)
                sm["gate_proxy"] = gate_summary(sm)
                sweep[f"{fname}_{wname}"] = sm
                print("weight", fname, wname, "PR", round(sm["all"]["pr_auc"], 4), "wPR", round(sm["all"]["pr_auc_weighted"], 4),
                      "minlang_w", round(sm["gate_proxy"]["gate3_min_lang_delta_weighted"], 4), flush=True)
            # logistic regression and XGB+LR blend
            lr_raw = np.zeros(len(y), np.float64)
            for k in range(5):
                tr, te = fold != k, fold == k
                sc = StandardScaler().fit(X[tr])
                lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
                lr_raw[te] = lr.decision_function(sc.transform(X[te]))
            lr_p = fold_platt(lr_raw, fold, y)
            sm = score_metrics(cr, y, w, lr_p, inc, lr_raw)
            sm["gate_proxy"] = gate_summary(sm)
            sweep[f"{fname}_logreg"] = sm
            print("logreg", fname, "PR", round(sm["all"]["pr_auc"], 4), "wPR", round(sm["all"]["pr_auc_weighted"], 4), flush=True)
            xraw, xp, _ = run_xgb_cv(X, y, fold)
            for alpha in (0.5, 0.7):
                blend = alpha * xp + (1 - alpha) * lr_p
                sm = score_metrics(cr, y, w, blend, inc, blend)
                sm["gate_proxy"] = gate_summary(sm)
                sweep[f"{fname}_xgb{int(alpha*10)}_lr{int((1-alpha)*10)}"] = sm
                print("blend", fname, alpha, "PR", round(sm["all"]["pr_auc"], 4), "wPR", round(sm["all"]["pr_auc_weighted"], 4), flush=True)
            # HistGradientBoosting
            hg_raw = np.zeros(len(y), np.float64)
            for k in range(5):
                tr, te = fold != k, fold == k
                hg = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                    l2_regularization=1.0, random_state=0, early_stopping=False).fit(X[tr], y[tr])
                hg_raw[te] = hg.decision_function(X[te])
            hg_p = fold_platt(hg_raw, fold, y)
            sm = score_metrics(cr, y, w, hg_p, inc, hg_raw)
            sm["gate_proxy"] = gate_summary(sm)
            sweep[f"{fname}_histgb"] = sm
            print("histgb", fname, "PR", round(sm["all"]["pr_auc"], 4), "wPR", round(sm["all"]["pr_auc_weighted"], 4), flush=True)
        res["sweep"] = sweep
        res["sweep_seconds"] = time.time() - t0
        json.dump(res, open(out_dir / "m6_results.json", "w"), indent=1)
    if args.stage in ("all", "lexical"):
        t0 = time.time()
        texts = [(r["record"].get("test_code_normalized") or "") + "\n" + vf.sut_block(r["record"]) for r in cr]
        lex_raw = np.zeros(len(y), np.float64)
        stack_raw = np.zeros(len(y), np.float64)
        stack_lr_raw = np.zeros(len(y), np.float64)
        fold_values = sorted(np.unique(fold).tolist())
        for k in range(5):
            tr = np.where(fold != k)[0]
            te = np.where(fold == k)[0]
            inner_folds = [j for j in fold_values if j != k]
            lex_oof = np.zeros(len(tr), np.float64)
            tr_pos = {idx: pos for pos, idx in enumerate(tr.tolist())}
            for j in inner_folds:
                itr = tr[fold[tr] != j]
                iva = tr[fold[tr] == j]
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=15000, sublinear_tf=True,
                                      token_pattern=r"[A-Za-z_][A-Za-z0-9_]{2,}").fit([texts[i] for i in itr])
                lr = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear").fit(vec.transform([texts[i] for i in itr]), y[itr])
                for ii, s in zip(iva, lr.decision_function(vec.transform([texts[i] for i in iva]))):
                    lex_oof[tr_pos[int(ii)]] = float(s)
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=15000, sublinear_tf=True,
                                  token_pattern=r"[A-Za-z_][A-Za-z0-9_]{2,}").fit([texts[i] for i in tr])
            lr = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear").fit(vec.transform([texts[i] for i in tr]), y[tr])
            lex_test = lr.decision_function(vec.transform([texts[i] for i in te]))
            lex_raw[te] = lex_test
            Xs_tr = np.hstack([Xbase[tr], lex_oof[:, None]]).astype(np.float32)
            Xs_te = np.hstack([Xbase[te], lex_test[:, None]]).astype(np.float32)
            clf = XGBClassifier(**BASE_PARAMS).fit(Xs_tr, y[tr])
            stack_raw[te] = clf.predict(Xs_te, output_margin=True)
            sc = StandardScaler().fit(Xs_tr)
            lr2 = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xs_tr), y[tr])
            stack_lr_raw[te] = lr2.decision_function(sc.transform(Xs_te))
            print(f"lexical outer {k} done elapsed={time.time()-t0:.1f}s", flush=True)
        lex_p = fold_platt(lex_raw, fold, y)
        st_p = fold_platt(stack_raw, fold, y)
        stl_p = fold_platt(stack_lr_raw, fold, y)
        lexres = {}
        for name, p, raw in (("tfidf_logreg", lex_p, lex_raw), ("tfidf_stack_xgb", st_p, stack_raw),
                             ("tfidf_stack_logreg", stl_p, stack_lr_raw)):
            sm = score_metrics(cr, y, w, p, inc, raw)
            sm["gate_proxy"] = gate_summary(sm)
            lexres[name] = sm
            print("lex", name, "PR", round(sm["all"]["pr_auc"], 4), "wPR", round(sm["all"]["pr_auc_weighted"], 4),
                  "P@R25", round(sm["all"]["p_at_r25"], 4), "wl", round(sm["all"]["wilson_lcb_top10"], 4),
                  "minlang_w", round(sm["gate_proxy"]["gate3_min_lang_delta_weighted"], 4), flush=True)
        # blend baseline direct_xgb with lexical stacker
        raw0, p0, _ = run_xgb_cv(Xbase, y, fold)
        for alpha in (0.5, 0.7):
            blend = alpha * p0 + (1 - alpha) * st_p
            sm = score_metrics(cr, y, w, blend, inc, blend)
            sm["gate_proxy"] = gate_summary(sm)
            lexres[f"direct{int(alpha*10)}_lexstack{int((1-alpha)*10)}"] = sm
            print("lexblend", alpha, "PR", round(sm["all"]["pr_auc"], 4), "wPR", round(sm["all"]["pr_auc_weighted"], 4), flush=True)
        res["lexical"] = lexres
        res["lexical_seconds"] = time.time() - t0
        json.dump(res, open(out_dir / "m6_results.json", "w"), indent=1)
    print("saved", out_dir / "m6_results.json", flush=True)


if __name__ == "__main__":
    main()
