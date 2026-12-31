"""Fold-ensemble calibration and Wilson-LCB threshold selection for v2.

fit_ensemble / calibrate_ensemble: 5 per-fold models, each with its own Platt (2-param on the raw margin) or isotonic
calibrator fitted on that fold's held-out OOF rows; deployment averages the five calibrated probabilities.
choose_threshold: precision is judged by its one-sided Wilson lower confidence bound, never the point estimate."""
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


def fit_platt(margins, y):
    lr = LogisticRegression(C=1e6, solver="lbfgs").fit(np.asarray(margins, float)[:, None], np.asarray(y, int))
    return {"kind": "platt", "coef": float(lr.coef_[0][0]), "intercept": float(lr.intercept_[0])}


def fit_isotonic(margins, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(np.asarray(margins, float), np.asarray(y, int))
    return {"kind": "isotonic", "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def apply_calibrator(cal, margins):
    m = np.asarray(margins, float)
    if cal["kind"] == "platt":
        return 1.0 / (1.0 + np.exp(-(cal["coef"] * m + cal["intercept"])))
    return np.interp(m, cal["x"], cal["y"])


def fit_fold_calibrators(margins, y, fold, method="platt"):
    """margins[k]: margin of fold-k model on every row. Calibrator k is fitted only on fold k rows."""
    y, fold = np.asarray(y, int), np.asarray(fold, int)
    cals = []
    for k in range(5):
        mask = fold == k
        cals.append(fit_platt(margins[k][mask], y[mask]) if method == "platt" else fit_isotonic(margins[k][mask], y[mask]))
    return cals


def calibrate_ensemble(margins, y, fold, method="platt"):
    """Returns (oof_p, ensemble_p, cals). oof_p[i] is fold(i)'s calibrated probability (OOF aligned);
    ensemble_p is the mean of the five calibrated probabilities for every row."""
    margins = [np.asarray(m, float) for m in margins]
    y, fold = np.asarray(y, int), np.asarray(fold, int)
    n = len(margins[0])
    cals = fit_fold_calibrators(margins, y, fold, method)
    per = np.stack([apply_calibrator(c, m) for c, m in zip(cals, margins)])
    ensemble = per.mean(0)
    oof = np.array([per[fold[i], i] for i in range(n)])
    return oof, ensemble, cals


def choose_threshold(y, p, min_precision, lcb_conf=0.90, min_tp=10):
    """Lowest threshold whose flagged set meets Wilson-LCB precision >= min_precision with >= min_tp true positives.
    Returns None when no threshold qualifies."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    tps = np.cumsum(ys)
    npred = np.arange(1, len(ys) + 1)
    lcb = np.array([wilson_lcb(int(k), int(m), lcb_conf) for k, m in zip(tps, npred)])
    ok = np.where((lcb >= min_precision) & (tps >= min_tp))[0]
    if len(ok) == 0:
        return None
    i = ok[-1]
    return {"threshold": float(ps[i]), "tp": int(tps[i]), "flagged": int(npred[i]),
            "precision": float(tps[i] / npred[i]), "wilson_lcb": float(lcb[i]), "lcb_conf": lcb_conf,
            "recall": float(tps[i] / max(1, ys.sum()))}


def thresholds_for_oof(oof):
    """oof: dict with p/y/fold (and optional margins list per fold). Returns tau_block and tau_audit, Wilson-LCB only."""
    if "margins" in oof:
        oof_p, ens, cals = calibrate_ensemble(oof["margins"], oof["y"], oof["fold"],
                                               oof.get("method", "platt"))
        probs = ens if oof.get("use_ensemble", False) else oof_p
    else:
        probs = np.asarray(oof["p"], float)
    y = np.asarray(oof["y"], int)
    return {
        "tau_block": choose_threshold(y, probs, 0.90, lcb_conf=0.90, min_tp=10),
        "tau_audit": choose_threshold(y, probs, 0.65, lcb_conf=0.80, min_tp=10),
        "wilson_only": True,
    }


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="threshold selection on OOF predictions (Wilson-LCB precision)")
    ap.add_argument("--oof", required=True, help="json with p, y, fold (and optionally margins: list of 5 arrays)")
    args = ap.parse_args()
    oof = json.load(open(args.oof))
    print(json.dumps(thresholds_for_oof(oof), indent=1))
