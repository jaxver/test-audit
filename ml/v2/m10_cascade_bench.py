#!/usr/bin/env python3
"""M10 128-row CPU latency benchmark for direct_xgb and direct_xgb -> coderank cascade (1 or 5 checkpoints)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ML = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import hillclimb
import serve_endpoint as se
import train_cross_student as tc


def sample_rows(pool_path, n, mode):
    rows = hillclimb.load_pool(pool_path)
    if mode == "first":
        return rows[:n]
    climb, _ = hillclimb.partition(rows, canary_frac=0.2, seed=0)
    rows = [r for r, m in zip(rows, climb) if m]
    if mode == "climb_head":
        return rows[:n]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    return [rows[i] for i in sorted(idx)]


def load_coderank_models(run_dir, fold_arg, all_folds, device):
    folds_dir = Path(run_dir) / "folds"
    if all_folds:
        paths = sorted(folds_dir.glob("fold*.pt"), key=lambda p: int(p.stem.replace("fold", "")))
    else:
        paths = [folds_dir / f"fold{fold_arg}.pt"]
    if not paths or any(not p.is_file() for p in paths):
        raise SystemExit(f"missing coderank checkpoints in {folds_dir}: {[str(p) for p in paths]}")
    tok, bb, dtype = tc.load_backbone("coderank", device)
    models = []
    for path in paths:
        model = tc.CrossStudent(bb, bb.config.hidden_size, dtype).to(device)
        state = torch.load(path, map_location="cpu")
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()})
        model.eval()
        models.append(model)
    return tok, models, [p.name for p in paths]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--direct-bundle", required=True)
    ap.add_argument("--direct-calibration", required=True)
    ap.add_argument("--coderank-run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench-n", type=int, default=128)
    ap.add_argument("--sample-mode", default="first", choices=("first", "climb_head", "climb_sample"))
    ap.add_argument("--lo", type=float, default=0.15)
    ap.add_argument("--hi", type=float, default=0.85)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--route-mode", default="band_or_csr",
                    choices=("band_or_csr", "band_only", "csr_only", "top_p", "top_p_or_csr", "band_or_csr_top_p"))
    ap.add_argument("--top-frac", type=float, default=0.15)
    ap.add_argument("--p-cutoff", type=float, default=None)
    ap.add_argument("--skip-cross", action="store_true")
    args = ap.parse_args()
    rows = sample_rows(args.pool, args.bench_n, args.sample_mode)
    records = [r["record"] for r in rows]
    out = {"bench_n": len(rows), "sample_mode": args.sample_mode, "pool": str(args.pool),
           "route_mode": args.route_mode, "all_folds": bool(args.all_folds), "n_folds_scored": 0}

    direct_model = se.Model(Path(args.direct_bundle), Path(args.direct_calibration))
    def score_direct(recs):
        return [float(x["defect_probability"]) for x in direct_model.score(recs)]

    score_direct(records[:2])
    t0 = time.perf_counter()
    p_direct = np.asarray(score_direct(records), float)
    t_direct = time.perf_counter() - t0
    out["direct_xgb"] = {"seconds": t_direct, "seconds_per_test": t_direct / len(records),
                         "tests_per_s": len(records) / t_direct if t_direct > 0 else None,
                         "score_min": float(p_direct.min()), "score_max": float(p_direct.max())}

    cutoff = args.p_cutoff
    if args.route_mode in ("top_p", "top_p_or_csr", "band_or_csr_top_p") and cutoff is None:
        all_rows = hillclimb.load_pool(args.pool)
        all_p = np.asarray(score_direct([r["record"] for r in all_rows]), float)
        cutoff = float(np.quantile(all_p, 1.0 - args.top_frac))
        out["top_p_cutoff_source"] = f"pool_quantile_top_{args.top_frac}"
    if cutoff is not None:
        out["p_cutoff"] = float(cutoff)

    if not args.skip_cross:
        device = torch.device("cpu")
        tok, models, fold_files = load_coderank_models(args.coderank_run, args.fold, args.all_folds, device)
        out["n_folds_scored"] = len(models)
        out["fold_files"] = fold_files
        langs = np.asarray([r["language"] for r in rows])
        csr = np.isin(langs, ["csharp", "rust"])
        band = (p_direct >= args.lo) & (p_direct <= args.hi)
        top = p_direct >= cutoff if cutoff is not None else np.zeros(len(records), bool)
        if args.route_mode == "band_or_csr":
            route = band | csr
        elif args.route_mode == "band_only":
            route = band
        elif args.route_mode == "csr_only":
            route = csr
        elif args.route_mode == "top_p":
            route = top
        elif args.route_mode == "top_p_or_csr":
            route = top | csr
        else:
            route = band | csr | top
        routed_idx = np.where(route)[0]
        def score_cross_one(rec):
            enc = tc.encode(tok, [rec])
            return float(np.mean([float(tc.margin_of(m, enc)[0]) for m in models]))
        if len(routed_idx):
            score_cross_one(records[int(routed_idx[0])])
        t0 = time.perf_counter()
        p_cross = {}
        for i in routed_idx:
            p_cross[int(i)] = score_cross_one(records[int(i)])
        t_cross = time.perf_counter() - t0
        t_total = t_direct + t_cross
        p_final = p_direct.copy()
        for i, val in p_cross.items():
            p_final[i] = 1.0 / (1.0 + float(np.exp(-val)))
        out["cascade"] = {
            "lo": args.lo, "hi": args.hi, "route_mode": args.route_mode,
            "routed_rows": int(len(routed_idx)), "routed_fraction": float(len(routed_idx) / len(records)),
            "routed_by_language": {lang: int(np.sum(route & (langs == lang))) for lang in ("python", "csharp", "typescript", "rust")},
            "cross_seconds": t_cross, "total_seconds": t_total,
            "total_seconds_per_test": t_total / len(records),
            "tests_per_s": len(records) / t_total if t_total > 0 else None,
            "direct_share_seconds": t_direct, "cross_share_seconds": t_cross,
            "score_min": float(p_final.min()), "score_max": float(p_final.max()),
        }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
