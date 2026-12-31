"""Locked anti-overfitting referee for v2 hillclimbing.

Splits the v2 training pool by repo_id into 80% climb_cv (5-fold StratifiedGroupKFold groups repo::module) and 20%
canary_dev (repo-disjoint drift guard, checkable once every 5 accepted commits). Any path containing "holdout" is
refused. A candidate replaces the incumbent only when all four gates pass on 2,000 repo_id-cluster bootstrap resamples:
  1. propensity-weighted PR-AUC delta >= +0.008 and one-sided bootstrap p < 0.05;
  2. P@R25 and Wilson-LCB precision at top-10% flagged volume regress by no more than 0.005;
  3. per-language PR-AUC regresses by no more than 0.015 on each present language;
  4. single-file determinism holds and CPU latency <= 1.15x incumbent.
Ledger: hillclimb_ledger.jsonl (append only).
usage: hillclimb.py --smoke | --pool v2_train_pool.jsonl --incumbent A.json --candidate B.json [--ledger PATH]"""
import argparse, hashlib, json, math, os, sys, tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import StratifiedGroupKFold

LANGUAGES = ("python", "csharp", "typescript", "rust")
DEFAULT_WEIGHTS = {"random_control": 1.0, "dev_pool": 1.0, "m1_top": 0.1, "mock_ratio": 0.1,
                   "suspicious": 0.15, "backlog_readjudicated": 0.15}
Z90 = 1.2815515655446004


def block_holdout(path):
    if "holdout" in str(path).lower():
        raise SystemExit(f"refusing holdout path: {path}")


def load_pool(path):
    block_holdout(path)
    rows = []
    with open(path) as f:
        lines = list(f)
    for line in lines:
        r = json.loads(line)
        rec = r.get("record", r)
        label = r.get("label")
        y = int(r["y"]) if "y" in r else int(str(label).upper() == "DEFECT")
        slice_name = (r.get("sampling_slice") or r.get("slice") or r.get("selection_slice")
                      or ("dev_pool" if not r.get("source") else r["source"]))
        kill_rate = (r.get("sac_counts") or {}).get("assert_kill_rate")
        if kill_rate is None:
            kill_rate = (r.get("stats") or {}).get("assert_kill_rate")
        rows.append({"id": str(r.get("id") or r.get("test_id") or len(rows)),
                     "repo_id": rec["repo_id"], "module_id": rec.get("module_id") or rec.get("file_path", ""),
                     "file_path": rec.get("file_path", ""), "language": rec["language"], "y": y,
                     "slice": slice_name, "assert_kill_rate": kill_rate, "record": rec})
    assert rows, "empty pool"
    return rows


def partition(rows, canary_frac=0.2, seed=0):
    repos = sorted({r["repo_id"] for r in rows})
    repos.sort(key=lambda repo: hashlib.sha256(f"{seed}:{repo}".encode()).hexdigest())
    n_canary = max(1, int(round(canary_frac * len(repos)))) if canary_frac > 0 and len(repos) > 1 else 0
    canary_repos = set(repos[:n_canary])
    canary = np.array([r["repo_id"] in canary_repos for r in rows])
    climb = ~canary
    climb_repos = {r["repo_id"] for r, c in zip(rows, climb) if c}
    assert not (canary_repos & climb_repos), "repo leak between climb_cv and canary_dev"
    return climb, canary


def assign_folds(rows, seed=0):
    fold = np.full(len(rows), -1)
    strata = np.array([f"{r['language']}::{r['y']}" for r in rows])
    groups = np.array([f"{r['repo_id']}::{r['module_id']}" for r in rows])
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(rows, strata, groups)):
        fold[te] = k
    assert (fold >= 0).all()
    return fold


def propensity_weights(rows, weights=None):
    w_map = dict(DEFAULT_WEIGHTS)
    if weights:
        w_map.update(weights)
    w = np.array([float(w_map.get(r.get("slice", "random_control"), 1.0)) for r in rows])
    return w / w.mean() if w.mean() > 0 else w


def wilson_lcb(k, n, conf=0.90):
    if n == 0:
        return 0.0
    z = Z90 if conf == 0.90 else 0.8416212335729143
    ph = k / n
    return (ph + z * z / (2 * n) - z * math.sqrt(max(0.0, ph * (1 - ph) / n + z * z / (4 * n * n)))) / (1 + z * z / n)


def precision_at_recall(y, p, recall):
    order = np.argsort(-np.asarray(p), kind="stable")
    tp = np.cumsum(np.asarray(y)[order])
    rec = tp / max(1, np.sum(y))
    prec = tp / np.arange(1, len(y) + 1)
    hit = np.where(rec >= recall)[0]
    return float(prec[hit[0]]) if len(hit) else 0.0


def wilson_precision_top_fraction(y, p, frac=0.10, conf=0.90):
    k = max(1, int(round(frac * len(y))))
    top = np.argsort(-np.asarray(p), kind="stable")[:k]
    hits = int(np.sum(np.asarray(y)[top]))
    return wilson_lcb(hits, k, conf)


def cluster_boot(y, p_inc, p_cand, w, repos, B, seed):
    uniq = sorted(set(repos))
    rng = np.random.default_rng(seed)
    by_repo = {r: np.where(np.asarray(repos) == r)[0] for r in uniq}
    deltas = []
    base = ap(y, p_inc, sample_weight=w)
    cand = ap(y, p_cand, sample_weight=w)
    point = cand - base
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([by_repo[uniq[j]] for j in pick])
        yt = y[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        deltas.append(ap(yt, p_cand[idx], sample_weight=w[idx]) - ap(yt, p_inc[idx], sample_weight=w[idx]))
    deltas = np.array(deltas)
    p_value = float(np.mean(deltas <= 0)) if len(deltas) else 1.0
    lo, hi = (np.percentile(deltas, [2.5, 97.5]) if len(deltas) else (0.0, 0.0))
    return point, p_value, float(lo), float(hi)


def evaluate_gates(rows, incumbent, candidate, weights=None, B=2000, seed=0, alpha=0.05, min_delta=0.008, gate4=None):
    y = np.array([r["y"] for r in rows])
    repos = np.array([r["repo_id"] for r in rows])
    langs = np.array([r["language"] for r in rows])
    w = propensity_weights(rows, weights)
    p_inc, p_cand = np.asarray(incumbent["p"], float), np.asarray(candidate["p"], float)
    point, p_value, lo, hi = cluster_boot(y, p_inc, p_cand, w, repos, B, seed)
    g1 = bool(point >= min_delta and p_value < alpha)
    d_r25 = precision_at_recall(y, p_cand, 0.25) - precision_at_recall(y, p_inc, 0.25)
    d_lcb = wilson_precision_top_fraction(y, p_cand) - wilson_precision_top_fraction(y, p_inc)
    g2 = bool(d_r25 >= -0.005 and d_lcb >= -0.005)
    lang_detail = {}
    g3 = True
    for lang in LANGUAGES:
        mask = langs == lang
        if not mask.any() or y[mask].sum() == 0:
            continue
        d = float(ap(y[mask], p_cand[mask], sample_weight=w[mask]) - ap(y[mask], p_inc[mask], sample_weight=w[mask]))
        lang_detail[lang] = d
        if d < -0.015:
            g3 = False
    g4 = bool(gate4 is not None and gate4.get("pass", False))
    detail = {
        "delta_pr_auc": point, "ci95": [lo, hi], "p_one_sided": p_value,
        "delta_p_at_r25": d_r25, "delta_wilson_lcb_top10pct": d_lcb,
        "delta_by_language": lang_detail,
        "gate4": gate4,
    }
    gates = {"gate1_pr_auc": g1, "gate2_precision": g2, "gate3_per_language": g3, "gate4_determinism_latency": g4}
    return {"pass": bool(all(gates.values())), "gates": gates, "detail": detail}


def single_file_determinism(scorer, records, probe=0):
    """Gate 4 check: scoring one record alone equals scoring it inside the whole list (no repo context)."""
    alone = np.asarray(scorer([records[probe]]))
    whole = np.asarray(scorer(records))
    return bool(np.allclose(alone[0], whole[probe], rtol=0, atol=1e-6))


def measure_cpu_latency(scorer, records, n=128, repeat=1):
    """Seconds per scored test on CPU for a micro-batch timing sample."""
    import time
    sample = records[:n]
    scorer(sample)
    t0 = time.perf_counter()
    for _ in range(repeat):
        scorer(sample)
    return (time.perf_counter() - t0) / repeat / max(1, len(sample))


def verify_scorer(scorer, rows, incumbent_scorer=None, bench_n=128, tolerance=1e-6):
    """Gate 4 measured by executing the scorer directly, never from self-reported JSON fields.
    Determinism: a 1-test slice equals the same test inside its surrounding repo slice."""
    records = [r["record"] for r in rows]
    by_repo = {}
    for i, r in enumerate(rows):
        by_repo.setdefault(r["repo_id"], []).append(i)
    candidates = [v for v in by_repo.values() if len(v) >= 2]
    repo_idx = min(candidates, key=len) if candidates else list(range(len(rows)))
    probe_pos = 0
    probe_i = repo_idx[probe_pos]
    whole = np.asarray(scorer([records[i] for i in repo_idx]), float)
    alone = np.asarray(scorer([records[probe_i]]), float)
    diff = abs(float(alone[0]) - float(whole[probe_pos])) if len(alone) and len(whole) == len(repo_idx) else float("inf")
    det = bool(len(alone) == 1 and len(whole) == len(repo_idx) and diff < tolerance)
    sample = records[:max(1, min(bench_n, len(records)))]
    latency_s = measure_cpu_latency(scorer, sample, n=len(sample), repeat=1)
    out = {"deterministic": det, "score_diff": float(diff), "latency_s": float(latency_s),
           "bench_n": len(sample), "tolerance": tolerance}
    if incumbent_scorer is not None:
        inc = verify_scorer(incumbent_scorer, rows, None, bench_n=bench_n, tolerance=tolerance)
        ratio = latency_s / inc["latency_s"] if inc["latency_s"] > 0 else float("inf")
        out["incumbent_latency_s"] = inc["latency_s"]
        out["incumbent_deterministic"] = inc["deterministic"]
        out["latency_ratio"] = float(ratio)
        out["pass"] = bool(det and ratio <= 1.15)
    else:
        out["pass"] = bool(det)
    return out


def load_scorer(spec):
    """Callable Gate-4 scorer: 'path/to/module.py[::score_records]' (fn(records, device='cpu')), or a shell
    command reading a JSON list of records on stdin and writing a JSON list of scores on stdout."""
    if spec.endswith(".py") or "::" in spec:
        import importlib.util
        path_part, _, fn_name = spec.partition("::")
        path = Path(path_part).resolve()
        mod_spec = importlib.util.spec_from_file_location("hillclimb_scorer", str(path))
        if mod_spec is None or mod_spec.loader is None:
            raise SystemExit(f"cannot load scorer module: {path}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        fn = getattr(mod, fn_name or "score_records")
        def scorer(records):
            return np.asarray(fn(records, device="cpu"), float)
        return scorer
    import subprocess
    def scorer(records):
        proc = subprocess.run(spec, shell=True, input=json.dumps(records), capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f"scorer command failed ({proc.returncode}): {proc.stderr[-500:]}")
        return np.asarray(json.loads(proc.stdout), float)
    return scorer


def ledger_state(path):
    if not Path(path).exists():
        return {"incumbent": None, "accepted_since_canary": 0, "accepted_total": 0}
    with open(path) as f:
        accepted = [json.loads(l) for l in f if json.loads(l).get("accepted")]
    last = accepted[-1]["candidate"] if accepted else None
    last_canary = 0
    for i, e in enumerate(accepted):
        if e.get("canary_checked"):
            last_canary = i + 1
    return {"incumbent": last, "accepted_since_canary": len(accepted) - last_canary, "accepted_total": len(accepted)}


def canary_allowed(state):
    return state["accepted_since_canary"] >= 5


def record_ledger(path, entry):
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def decide(path, rows, incumbent_name, candidate_name, result, canary_eval=None):
    st = ledger_state(path)
    accepted = bool(result["pass"])
    if canary_eval is not None:
        if not canary_allowed(st):
            raise SystemExit("canary_dev may only be checked after 5 accepted commits")
        if not canary_eval["pass"]:
            accepted = False
    record_ledger(path, {"candidate": candidate_name, "incumbent_before": incumbent_name, "accepted": accepted,
                         "gates": result["gates"], "detail": result["detail"],
                         "canary_checked": canary_eval is not None, "canary_pass": None if canary_eval is None else canary_eval["pass"]})
    return accepted


def smoke():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(100):
        lang = ("python", "python", "python", "csharp", "typescript", "rust")[i % 6]
        rows.append({"id": f"s{i}", "repo_id": f"repo{i % 10}", "module_id": f"mod{i % 4}", "file_path": f"t{i}.py",
                     "language": lang, "y": int(i % 7 == 0),
                     "slice": ("m1_top" if i % 5 == 0 else "random_control"), "record": {"idx": i}})
    climb, canary = partition(rows)
    print(f"smoke rows={len(rows)} climb={climb.sum()} canary={canary.sum()} "
          f"climb_repos={len({r['repo_id'] for r, c in zip(rows, climb) if c})} canary_repos={len({r['repo_id'] for r, c in zip(rows, canary) if c})}")
    assert not any(r["repo_id"] in {x["repo_id"] for x, c in zip(rows, canary) if c} for r, c in zip(rows, climb) if c)
    try:
        block_holdout("v2_holdout.jsonl")
        raise AssertionError("holdout not blocked")
    except SystemExit:
        print("holdout path blocked: ok")
    y = np.array([r["y"] for r in rows])
    base = 0.3 + 0.05 * rng.standard_normal(len(rows))
    good = base + 0.35 * y + 0.1 * rng.standard_normal(len(rows))
    def scorer_for(p, slow=False, leaky=False):
        def score(records):
            out = []
            for r in records:
                x = int(r["idx"]) % 7
                for _ in range(800 if slow else 200):
                    x = (x * 3 + 1) % 1000003
                v = float(p[int(r["idx"])]) + 1e-9 * x
                if leaky and len(records) > 1:
                    v += 0.01
                out.append(v)
            return np.array(out, float)
        return score
    inc = {"p": base}
    inc_scorer = scorer_for(base)
    small = base + 0.002 * rng.standard_normal(len(rows))
    lang_reg = np.where(np.array([r["language"] for r in rows]) == "csharp", 1.0 - base, base + 0.35 * y)
    cases = {
        "cand_pass": {"p": good, "scorer": scorer_for(good)},
        "cand_small_gain": {"p": small, "scorer": scorer_for(small)},
        "cand_lang_regress": {"p": lang_reg, "scorer": scorer_for(lang_reg)},
        "cand_nondet": {"p": good, "scorer": scorer_for(good, leaky=True)},
        "cand_slow": {"p": good, "scorer": scorer_for(good, slow=True)},
    }
    results = {}
    for name, cand in cases.items():
        g4 = verify_scorer(cand["scorer"], rows, incumbent_scorer=inc_scorer)
        res = evaluate_gates(rows, inc, cand, B=300, gate4=g4)
        results[name] = res
        print(f"{name:20} pass={res['pass']} gates={res['gates']} delta={res['detail']['delta_pr_auc']:+.3f} p={res['detail']['p_one_sided']:.3f}")
    assert results["cand_pass"]["pass"]
    assert not results["cand_small_gain"]["pass"] and not results["cand_small_gain"]["gates"]["gate1_pr_auc"]
    assert not results["cand_lang_regress"]["pass"] and not results["cand_lang_regress"]["gates"]["gate3_per_language"]
    assert not results["cand_nondet"]["pass"] and not results["cand_nondet"]["gates"]["gate4_determinism_latency"]
    assert not results["cand_slow"]["pass"] and not results["cand_slow"]["gates"]["gate4_determinism_latency"]
    sneaky = {"p": good, "latency_s": 0.0001, "deterministic": True}
    assert not evaluate_gates(rows, inc, sneaky, B=50)["gates"]["gate4_determinism_latency"]
    with tempfile.TemporaryDirectory() as tmp:
        ledger = Path(tmp) / "hillclimb_ledger.jsonl"
        for j in range(5):
            assert decide(ledger, rows, "inc", f"c{j}", results["cand_pass"])
        st = ledger_state(ledger)
        assert st["accepted_since_canary"] == 5 and canary_allowed(st)
        canary_rows = [r for r, m in zip(rows, canary) if m]
        canary_inc = {"p": base[canary]}
        canary_cand = {"p": good[canary]}
        g4_canary = verify_scorer(scorer_for(good), canary_rows, incumbent_scorer=scorer_for(base))
        canary_res = evaluate_gates(canary_rows, canary_inc, canary_cand, B=50, gate4=g4_canary)
        assert decide(ledger, rows, "c4", "c5", results["cand_pass"], canary_eval=canary_res)
        st = ledger_state(ledger)
        assert st["accepted_since_canary"] == 0
        # five more accepted commits unlock the next canary check
        for j in range(4):
            decide(ledger, rows, "c5", f"c{6 + j}", results["cand_pass"])
        assert not canary_allowed(ledger_state(ledger))
        decide(ledger, rows, "c9", "c10", results["cand_pass"])
        assert canary_allowed(ledger_state(ledger))
        # rollback path: a good climb candidate fails the canary check -> not accepted, incumbent stays c10
        bad_canary = {"pass": False}
        assert not decide(ledger, rows, "c10", "c11", results["cand_pass"], canary_eval=bad_canary)
        assert ledger_state(ledger)["incumbent"] == "c10"
        # failed canary entry does not consume an accepted commit; canary check is still due
        assert ledger_state(ledger)["accepted_since_canary"] == 5 and canary_allowed(ledger_state(ledger))
    print("smoke ok")


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--smoke", action="store_true")
    ap_.add_argument("--pool")
    ap_.add_argument("--incumbent")
    ap_.add_argument("--candidate")
    ap_.add_argument("--ledger", default="hillclimb_ledger.jsonl")
    ap_.add_argument("--bootstrap", type=int, default=2000)
    ap_.add_argument("--scorer-cmd", help="python module file[::score_records] or shell command (JSON stdin/stdout)")
    ap_.add_argument("--incumbent-scorer-cmd", help="scorer for the incumbent; required for Gate 4")
    ap_.add_argument("--bench-n", type=int, default=128)
    args = ap_.parse_args()
    if args.smoke:
        smoke()
        return
    if not (args.pool and args.incumbent and args.candidate):
        raise SystemExit("need --pool, --incumbent, --candidate (or --smoke)")
    block_holdout(args.ledger)
    rows = load_pool(args.pool)
    climb, _ = partition(rows)
    idx = np.where(climb)[0]
    sub = [rows[i] for i in idx]
    inc = {"p": np.asarray(json.load(open(args.incumbent))["p"], float)[idx]}
    cand = {"p": np.asarray(json.load(open(args.candidate))["p"], float)[idx]}
    if args.scorer_cmd and args.incumbent_scorer_cmd:
        gate4 = verify_scorer(load_scorer(args.scorer_cmd), sub,
                              incumbent_scorer=load_scorer(args.incumbent_scorer_cmd), bench_n=args.bench_n)
    else:
        gate4 = {"pass": False, "error": "Gate 4 requires --scorer-cmd and --incumbent-scorer-cmd; "
                                          "self-reported latency/determinism JSON is ignored"}
    res = evaluate_gates(sub, inc, cand, B=args.bootstrap, gate4=gate4)
    print(json.dumps(res, indent=1))
    decide(args.ledger, sub, Path(args.incumbent).stem, Path(args.candidate).stem, res)
    print("accepted" if res["pass"] else "rejected")


if __name__ == "__main__":
    main()
