"""Fold-ensemble calibration and Wilson-LCB threshold selection for v2.

fit_ensemble / calibrate_ensemble: 5 per-fold models, each with its own Platt (2-param on the raw margin) or isotonic
calibrator fitted on that fold's held-out OOF rows; deployment averages the five calibrated probabilities.
choose_threshold: precision is judged by its one-sided Wilson lower confidence bound, never the point estimate.
Optional sample_weight fits weighted Platt calibrators and uses Kish effective sample size for weighted Wilson bounds."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

Z_ONE_SIDED = {0.80: 0.8416212335729143, 0.90: 1.2815515655446004, 0.95: 1.6448536269514722}


def wilson_lcb(k, n, conf=0.90):
    if n == 0:
        return 0.0
    z = Z_ONE_SIDED[conf]
    ph = k / n
    return (ph + z * z / (2 * n) - z * math_sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def math_sqrt(x):
    return float(np.sqrt(max(0.0, x)))


def _weights(n, sample_weight):
    if sample_weight is None:
        return None
    w = np.asarray(sample_weight, float)
    if w.shape != (n,):
        raise ValueError(f"sample_weight shape {w.shape} != ({n},)")
    return w


def _logit(p):
    p = float(np.clip(p, 1e-9, 1.0 - 1e-9))
    return float(np.log(p / (1.0 - p)))


def bayes_prior_shift(pi_mined, pi_nat):
    if pi_mined is None or pi_nat is None:
        return 0.0
    if not (0.0 < float(pi_mined) < 1.0 and 0.0 < float(pi_nat) < 1.0):
        return 0.0
    return _logit(pi_nat) - _logit(pi_mined)


def weighted_prevalence(y, sample_weight=None):
    y = np.asarray(y, float)
    w = _weights(len(y), sample_weight)
    if w is None:
        return float(y.mean()) if len(y) else 0.0
    total = float(w.sum())
    return float(np.sum(w * y) / total) if total > 0 else 0.0


def fit_platt(margins, y, sample_weight=None):
    m = np.asarray(margins, float)
    yy = np.asarray(y, int)
    w = _weights(len(yy), sample_weight)
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    if w is None:
        lr.fit(m[:, None], yy)
    else:
        lr.fit(m[:, None], yy, sample_weight=w)
    return {"kind": "platt", "coef": float(lr.coef_[0][0]), "intercept": float(lr.intercept_[0])}


def fit_isotonic(margins, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(np.asarray(margins, float), np.asarray(y, int))
    return {"kind": "isotonic", "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def apply_calibrator(cal, margins):
    m = np.asarray(margins, float)
    if cal["kind"] == "platt":
        return 1.0 / (1.0 + np.exp(-(cal["coef"] * m + cal["intercept"])))
    return np.interp(m, cal["x"], cal["y"])


def random_control_check(y, p, rows, tol=0.015):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    mask = np.array([r.get("slice") == "random_control" for r in rows], bool)
    if not mask.any():
        return {"n": 0, "mean_p": None, "mean_y": None, "gap": None, "tolerance": tol, "pass": False}
    mean_p = float(p[mask].mean())
    mean_y = float(y[mask].mean())
    gap = mean_p - mean_y
    return {"n": int(mask.sum()), "mean_p": mean_p, "mean_y": mean_y, "gap": gap,
            "tolerance": tol, "pass": bool(abs(gap) <= tol)}


def random_control_by_language(y, p, rows, tol=0.015):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    out = {}
    for lang in ("python", "csharp", "typescript", "rust"):
        mask = np.array([r.get("language") == lang and r.get("slice") == "random_control" for r in rows], bool)
        if not mask.any():
            out[lang] = {"n": 0, "pos": 0, "mean_y": None, "mean_p": None, "gap": None,
                         "tolerance": tol, "pass": False}
            continue
        mean_y = float(y[mask].mean())
        mean_p = float(p[mask].mean())
        gap = mean_p - mean_y
        out[lang] = {"n": int(mask.sum()), "pos": int(y[mask].sum()), "mean_y": mean_y,
                     "mean_p": mean_p, "gap": gap, "tolerance": tol, "pass": bool(abs(gap) <= tol)}
    return out


def reliability_tail(y, p, threshold=0.70, n_bins=5):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    mask = p > threshold
    if not mask.any():
        return {"threshold": threshold, "n": 0, "mean_p": None, "mean_y": None,
                "abs_gap": None, "ece": None, "bins": []}
    yt, pt = y[mask], p[mask]
    edges = np.linspace(threshold, 1.0 + 1e-9, n_bins + 1)
    bins = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        bm = (pt >= lo) & (pt < hi) if i < n_bins - 1 else (pt >= lo) & (pt <= hi)
        if not bm.any():
            continue
        mp, my = float(pt[bm].mean()), float(yt[bm].mean())
        w = float(bm.sum()) / float(len(pt))
        ece += w * abs(mp - my)
        bins.append({"lo": float(lo), "hi": float(hi), "n": int(bm.sum()),
                     "mean_p": mp, "mean_y": my, "abs_gap": abs(mp - my)})
    return {"threshold": threshold, "n": int(len(pt)), "mean_p": float(pt.mean()),
            "mean_y": float(yt.mean()), "abs_gap": float(abs(pt.mean() - yt.mean())),
            "ece": float(ece), "bins": bins}


def fit_fold_calibrators(margins, y, fold, method="platt", sample_weight=None):
    """margins[k]: margin of fold-k model on every row. Calibrator k is fitted only on fold k rows."""
    y, fold = np.asarray(y, int), np.asarray(fold, int)
    w = _weights(len(y), sample_weight)
    cals = []
    for k in range(5):
        mask = fold == k
        wk = None if w is None else w[mask]
        cals.append(fit_platt(margins[k][mask], y[mask], sample_weight=wk) if method == "platt"
                    else fit_isotonic(margins[k][mask], y[mask]))
    return cals


def calibrate_ensemble(margins, y, fold, method="platt", sample_weight=None, pi_nat=None,
                       apply_prior_shift=False):
    """Returns (oof_p, ensemble_p, cals). oof_p[i] is fold(i)'s calibrated probability (OOF aligned);
    ensemble_p is the mean of the five calibrated probabilities for every row."""
    margins = [np.asarray(m, float) for m in margins]
    y, fold = np.asarray(y, int), np.asarray(fold, int)
    n = len(margins[0])
    w = _weights(n, sample_weight)
    cals = fit_fold_calibrators(margins, y, fold, method, sample_weight=w)
    if apply_prior_shift and pi_nat is not None and method == "platt":
        source_prev = weighted_prevalence(y, w) if w is not None else (float(y.mean()) if len(y) else 0.0)
        delta = bayes_prior_shift(source_prev, pi_nat)
        if delta != 0.0:
            cals = [dict(cal, intercept=cal["intercept"] + delta) if cal["kind"] == "platt" else cal for cal in cals]
    per = np.stack([apply_calibrator(c, m) for c, m in zip(cals, margins)])
    ensemble = per.mean(0)
    oof = np.array([per[fold[i], i] for i in range(n)])
    return oof, ensemble, cals


def choose_threshold(y, p, min_precision, lcb_conf=0.90, min_tp=10, sample_weight=None, min_point_precision=0.0):
    """Lowest threshold whose flagged set meets Wilson-LCB precision >= min_precision with >= min_tp raw true positives.
    With sample_weight, n_eff is the Kish effective sample size, weighted precision is sum(w*y)/sum(w), and the
    Wilson bound is wilson_lcb(weighted_precision * n_eff, n_eff, lcb_conf)."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    w = _weights(len(y), sample_weight)
    if w is None:
        w = np.ones(len(y), float)
    order = np.argsort(-p, kind="stable")
    ys, ps, ws = y[order], p[order], w[order]
    tps = np.cumsum(ys)
    wsum = np.cumsum(ws)
    wtp = np.cumsum(ws * ys)
    w2sum = np.cumsum(ws * ws)
    n_eff = np.where(wsum > 0, (wsum * wsum) / np.maximum(w2sum, 1e-12), 0.0)
    p_hat = np.where(wsum > 0, wtp / np.maximum(wsum, 1e-12), 0.0)
    lcb = np.array([wilson_lcb(float(p_hat[i] * n_eff[i]), float(n_eff[i]), lcb_conf) for i in range(len(ys))])
    ok = np.where((lcb >= min_precision) & (tps >= min_tp) & (p_hat >= min_point_precision))[0]
    if len(ok) == 0:
        return None
    i = ok[-1]
    return {
        "threshold": float(ps[i]), "tp": int(tps[i]), "flagged": int(i + 1),
        "precision": float(tps[i] / (i + 1)), "wilson_lcb": float(lcb[i]), "lcb_conf": lcb_conf,
        "recall": float(tps[i] / max(1, ys.sum())),
        "weighted_precision": float(p_hat[i]), "weighted_wilson_lcb": float(lcb[i]),
        "n_eff": float(n_eff[i]), "weighted_tp": float(wtp[i]), "weighted_flagged": float(wsum[i]),
        "sample_weighted": sample_weight is not None,
    }


def thresholds_for_oof(oof):
    """oof: dict with p/y/fold (and optional margins list per fold). Returns tau_block and tau_audit, Wilson-LCB only."""
    sample_weight = oof.get("sample_weight")
    if "margins" in oof:
        oof_p, ens, cals = calibrate_ensemble(
            oof["margins"], oof["y"], oof["fold"], oof.get("method", "platt"),
            sample_weight=sample_weight, pi_nat=oof.get("pi_nat"),
            apply_prior_shift=oof.get("apply_prior_shift", False),
        )
        probs = ens if oof.get("use_ensemble", False) else oof_p
    else:
        probs = np.asarray(oof["p"], float)
    y = np.asarray(oof["y"], int)
    tau_audit = choose_threshold(y, probs, 0.65, lcb_conf=0.80, min_tp=10, sample_weight=sample_weight)
    tau_block = choose_threshold(
        y, probs, 0.80, lcb_conf=0.90, min_tp=10, sample_weight=sample_weight, min_point_precision=0.90,
    )
    if tau_block is not None:
        if not (tau_block["weighted_precision"] >= 0.90 and tau_block["weighted_wilson_lcb"] >= 0.80
                and tau_block["tp"] >= 10):
            tau_block = None
    out = {
        "tau_block": tau_block, "tau_audit": tau_audit, "wilson_only": True,
        "tier": "audit" if tau_block is None else "block",
        "tau_block_rule": "weighted_precision>=0.90 & weighted_wilson_lcb>=0.80 & raw_tp>=10",
    }
    for key in ("pi_mined", "pi_random_control", "prior_shift_bayes_intercept"):
        if key in oof:
            out[key] = oof[key]
    active = tau_block if tau_block is not None else tau_audit
    if active is not None:
        out["weighted_precision"] = active["weighted_precision"]
        out["weighted_wilson_lcb"] = active["weighted_wilson_lcb"]
        out["n_eff"] = active["n_eff"]
    else:
        out["weighted_precision"] = None
        out["weighted_wilson_lcb"] = None
        out["n_eff"] = 0.0
    out["active_threshold"] = "tau_block" if tau_block is not None else "tau_audit"
    out["tau_block_weighted_precision"] = tau_block["weighted_precision"] if tau_block else None
    out["tau_block_weighted_wilson_lcb"] = tau_block["weighted_wilson_lcb"] if tau_block else None
    out["tau_block_n_eff"] = tau_block["n_eff"] if tau_block else None
    out["tau_audit_weighted_precision"] = tau_audit["weighted_precision"] if tau_audit else None
    out["tau_audit_weighted_wilson_lcb"] = tau_audit["weighted_wilson_lcb"] if tau_audit else None
    return out


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="threshold selection on OOF predictions (Wilson-LCB precision)")
    ap.add_argument("--oof", required=True, help="json with p, y, fold (and optionally margins: list of 5 arrays)")
    args = ap.parse_args()
    oof = json.load(open(args.oof))
    print(json.dumps(thresholds_for_oof(oof), indent=1))
