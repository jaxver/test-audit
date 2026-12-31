#!/usr/bin/env python3
"""Build a lexical-stack candidate bundle for Gate1-4 evaluation (not promoted unless it wins)."""
import json, sys, time
from pathlib import Path
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m6_fast_search as m

pool = HERE / "v2_pipeline_out/m6/pool_snapshot.jsonl"
incp = HERE / "v2_pipeline_out/m6/incumbent_4M/score.json"
out = HERE / "v2_pipeline_out/m6/lexical_candidate"
out.mkdir(parents=True, exist_ok=True)
mods_dir = out / "models"; mods_dir.mkdir(exist_ok=True)
rows = m.hillclimb.load_pool(str(pool))
climb, canary = m.hillclimb.partition(rows, 0.2, 0)
ci = np.where(climb)[0]; cani = np.where(canary)[0]
cr = [rows[i] for i in ci]; car = [rows[i] for i in cani]
y = np.array([r["y"] for r in cr], int); fold = m.hillclimb.assign_folds(cr, seed=0)
inc = np.asarray(json.load(open(incp))["p"], float)
X43 = np.array([m.vf.vector(r["record"]) for r in rows], np.float32)
Xbase = np.hstack([m.logit(inc)[:, None], X43]).astype(np.float32)
texts = [(r["record"].get("test_code_normalized") or "") + "\n" + m.vf.sut_block(r["record"]) for r in rows]
texts_c = [texts[i] for i in ci]; texts_can = [texts[i] for i in cani]
Xc = Xbase[ci]; Xcan = Xbase[cani]
t0 = time.time()
raw_stack = np.zeros(len(y), np.float64)
for k in range(5):
    tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
    inner_folds = [j for j in range(5) if j != k]
    lex_oof = np.zeros(len(tr), np.float64)
    tr_pos = {idx: pos for pos, idx in enumerate(tr.tolist())}
    for j in inner_folds:
        itr = tr[fold[tr] != j]; iva = tr[fold[tr] == j]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=15000, sublinear_tf=True,
                              token_pattern=r"[A-Za-z_][A-Za-z0-9_]{2,}").fit([texts_c[i] for i in itr])
        lr = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear").fit(vec.transform([texts_c[i] for i in itr]), y[itr])
        for ii, s in zip(iva, lr.decision_function(vec.transform([texts_c[i] for i in iva]))):
            lex_oof[tr_pos[int(ii)]] = float(s)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=15000, sublinear_tf=True,
                          token_pattern=r"[A-Za-z_][A-Za-z0-9_]{2,}").fit([texts_c[i] for i in tr])
    lr = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear").fit(vec.transform([texts_c[i] for i in tr]), y[tr])
    lex_test = lr.decision_function(vec.transform([texts_c[i] for i in te]))
    Xs_tr = np.hstack([Xc[tr], lex_oof[:, None]]).astype(np.float32)
    Xs_te = np.hstack([Xc[te], lex_test[:, None]]).astype(np.float32)
    clf = XGBClassifier(**m.BASE_PARAMS).fit(Xs_tr, y[tr])
    raw_stack[te] = clf.predict(Xs_te, output_margin=True).astype(np.float64)
    joblib.dump({"vec": vec, "lr": lr, "clf": clf}, mods_dir / f"fold{k}.joblib")
    print("fold", k, "elapsed", round(time.time() - t0, 1), flush=True)
p_oof = m.fold_platt(raw_stack, fold, y)
p_full = np.zeros(len(rows), np.float64)
p_full[ci] = p_oof
if len(cani):
    fold_ps = []
    for k in range(5):
        b = joblib.load(mods_dir / f"fold{k}.joblib")
        lex_can = b["lr"].decision_function(b["vec"].transform(texts_can))
        Xs = np.hstack([Xcan, lex_can[:, None]]).astype(np.float32)
        fold_ps.append(b["clf"].predict_proba(Xs)[:, 1])
    p_full[cani] = np.mean(fold_ps, axis=0)
json.dump({"p": p_full.tolist()}, open(out / "score.json", "w"))
sm = m.score_metrics(cr, y, m.hillclimb.propensity_weights(cr), p_oof, inc[ci], raw_stack)
json.dump(sm, open(out / "metrics.json", "w"), indent=1)
scorer = f"""import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
from pathlib import Path
import numpy as np
import joblib
ML = Path({str(HERE.parent)!r})
V2 = ML / "v2"
sys.path.insert(0, str(V2))
sys.path.insert(0, str(ML))
import serve_endpoint as se
import v2_features as vf
HERE = Path(__file__).resolve().parent
_MODEL = None
_MODS = None
def _state():
    global _MODEL, _MODS
    if _MODEL is None:
        _MODEL = se.Model(ML / "final_4m", ML / "calibration.json", encoder=se.load_encoder("cpu"))
        _MODS = [joblib.load(HERE / "models" / f"fold{{k}}.joblib") for k in range(5)]
    return _MODEL, _MODS
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).astype(np.float32)
def score_records(records, device="cpu"):
    model, mods = _state()
    base_out = model.score(records)
    p4 = np.array([o["defect_probability"] for o in base_out], float)
    X43 = np.array([se.v2_vector(r, se.V2_FEATURE_NAMES) for r in records], np.float32)
    Xbase = np.hstack([_logit(p4)[:, None], X43]).astype(np.float32)
    texts = [(r.get("test_code_normalized") or "") + "\\n" + vf.sut_block(r) for r in records]
    ps = []
    for m in mods:
        lex = m["lr"].decision_function(m["vec"].transform(texts))
        Xs = np.hstack([Xbase, lex[:, None]]).astype(np.float32)
        ps.append(m["clf"].predict_proba(Xs)[:, 1])
    return np.mean(ps, axis=0)
"""
(out / "score_records.py").write_text(scorer)
print("saved", out, "PR", round(sm["all"]["pr_auc"], 4), flush=True)
