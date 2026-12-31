#!/usr/bin/env python3
"""M10 128-row CPU latency benchmark for direct_xgb and direct_xgb -> coderank cascade."""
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
    ap.add_argument("--skip-cross", action="store_true")
    args = ap.parse_args()
    rows = sample_rows(args.pool, args.bench_n, args.sample_mode)
    records = [r["record"] for r in rows]
    out = {"bench_n": len(rows), "sample_mode": args.sample_mode, "pool": str(args.pool)}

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

    if not args.skip_cross:
        device = torch.device("cpu")
        tok, bb, dtype = tc.load_backbone("coderank", device)
        model = tc.CrossStudent(bb, bb.config.hidden_size, dtype).to(device)
        state_path = Path(args.coderank_run) / "folds" / f"fold{args.fold}.pt"
        state = torch.load(state_path, map_location="cpu")
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()})
        model.eval()
        langs = np.asarray([r["language"] for r in rows])
        route = ((p_direct >= args.lo) & (p_direct <= args.hi)) | np.isin(langs, ["csharp", "rust"])
        routed_idx = np.where(route)[0]
        def score_cross_one(rec):
            enc = tc.encode(tok, [rec])
            return float(tc.margin_of(model, enc)[0])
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
            "lo": args.lo, "hi": args.hi, "include_csharp_rust": True,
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
