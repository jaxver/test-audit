#!/usr/bin/env python3
"""M10 OOF analysis helpers: metrics, calibration diagnostics, per-language tau_block."""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ML = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import calibrate
import hillclimb
import m8_lang_balance as mb


def load_oof(pool_path, oof_path, canary_frac=0.2, seed=0):
    rows = hillclimb.load_pool(pool_path)
    raw = [json.loads(line) for line in open(pool_path) if line.strip()]
    if len(raw) == len(rows):
        for row, source in zip(rows, raw):
            sac = dict(source.get("sac_counts") or {})
            stats = source.get("stats") or {}
            for key in ("S", "A", "C", "vb_valid", "ret_valid", "del_assert_kills", "assert_kill_rate"):
                if key not in sac and key in stats:
                    sac[key] = stats[key]
            row["sac_counts"] = sac
            row["stats"] = stats
    climb, _ = hillclimb.partition(rows, canary_frac=canary_frac, seed=seed)
    climb_rows = [r for r, m in zip(rows, climb) if m]
    oof = json.load(open(oof_path))
    by_id = {str(r["id"]): r for r in climb_rows}
    if sorted(by_id) != sorted(str(i) for i in oof["ids"]):
        raise SystemExit(f"oof ids do not match climb_cv rows for {oof_path}")
    matched = [by_id[str(i)] for i in oof["ids"]]
    y = np.asarray(oof["y"], int)
    if not np.array_equal(y, np.asarray([r["y"] for r in matched], int)):
        raise SystemExit("oof y mismatch with pool rows")
    fold = np.asarray(oof["fold"], int)
    p = np.asarray(oof["p"], float)
    return matched, y, fold, p, oof


def threshold_block(rows, y, p, fold):
    w = hillclimb.propensity_weights(rows)
    th = calibrate.thresholds_for_oof({"p": p, "y": y, "fold": fold, "sample_weight": w})
    return th


def per_language_tau(rows, y, p, fold):
    langs = np.asarray([r["language"] for r in rows])
    out = {}
    for lang in ("python", "csharp", "typescript", "rust"):
        mask = langs == lang
        if not mask.any() or int(y[mask].sum()) == 0:
            continue
        rl = [r for r, m in zip(rows, mask) if m]
        yl, pl, fl = y[mask], p[mask], fold[mask]
        wl = hillclimb.propensity_weights(rl)
        th = calibrate.thresholds_for_oof({"p": pl, "y": yl, "fold": fl, "sample_weight": wl})
        active = th.get("tau_block") or th.get("tau_audit")
        if active:
            flagged = pl >= active["threshold"]
            out[lang] = {
                "n": int(len(yl)), "pos": int(yl.sum()),
                "tau_block": th.get("tau_block"), "tau_audit": th.get("tau_audit"),
                "tier": th.get("tier"), "active_threshold": active["threshold"],
                "flagged": int(flagged.sum()), "raw_tp": int(yl[flagged].sum()),
                "raw_fp": int(flagged.sum() - yl[flagged].sum()),
                "weighted_precision": active.get("weighted_precision"),
                "weighted_wilson_lcb": active.get("weighted_wilson_lcb"),
                "n_eff": active.get("n_eff"),
            }
        else:
            out[lang] = {"n": int(len(yl)), "pos": int(yl.sum()), "tau_block": None,
                         "tau_audit": None, "tier": th.get("tier"), "flagged": 0}
    return out


def evaluate(rows, y, p, fold, subset_folds=None):
    if subset_folds is not None:
        mask = np.isin(fold, list(subset_folds))
        rows = [r for r, m in zip(rows, mask) if m]
        y, p, fold = y[mask], p[mask], fold[mask]
    w = hillclimb.propensity_weights(rows)
    metrics = mb.evaluate(rows, y, p, w)
    rc = calibrate.random_control_check(y, p, rows, tol=0.015)
    rc_lang = calibrate.random_control_by_language(y, p, rows, tol=0.015)
    tail = calibrate.reliability_tail(y, p, threshold=0.70)
    th = threshold_block(rows, y, p, fold)
    return {
        "n": int(len(y)), "pos": int(y.sum()),
        "metrics": metrics,
        "random_control_check": rc,
        "random_control_by_language": rc_lang,
        "tail_gt_070": tail,
        "thresholds": th,
        "tau_block_by_language": per_language_tau(rows, y, p, fold),
    }


def _lang_metric(block, lang, key="pr_auc", weighted=True):
    v = (block.get("metrics", {}).get("by_language") or {}).get(lang)
    if not v:
        return None
    return v["propensity_weighted" if weighted else "unweighted"][key]


def summarize_candidate(name, ev):
    m = ev["metrics"]
    out = {
        "name": name, "n": ev["n"], "pos": ev["pos"],
        "unweighted": m["unweighted"], "propensity_weighted": m["propensity_weighted"],
        "random_control_check": ev["random_control_check"],
        "random_control_by_language": ev["random_control_by_language"],
        "tail_gt_070": ev["tail_gt_070"],
        "thresholds": ev["thresholds"],
        "tau_block_by_language": ev["tau_block_by_language"],
    }
    out["by_language"] = {}
    for lang, vals in m["by_language"].items():
        out["by_language"][lang] = {
            "unweighted": vals["unweighted"], "propensity_weighted": vals["propensity_weighted"],
            "tau_block": ev["tau_block_by_language"].get(lang),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--oof", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    rows, y, fold, p, _ = load_oof(args.pool, args.oof)
    ev_all = evaluate(rows, y, p, fold)
    ev_14 = evaluate(rows, y, p, fold, subset_folds=[1, 2, 3, 4])
    res = {"all_folds": summarize_candidate("all_folds", ev_all),
           "folds_1_4": summarize_candidate("folds_1_4", ev_14)}
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"all_prop_pr_auc": res["all_folds"]["propensity_weighted"]["pr_auc"],
                      "all_unw_pr_auc": res["all_folds"]["unweighted"]["pr_auc"],
                      "folds14_prop_pr_auc": res["folds_1_4"]["propensity_weighted"]["pr_auc"],
                      "rc_check": res["all_folds"]["random_control_check"]}, indent=1))


if __name__ == "__main__":
    main()
