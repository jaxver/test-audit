"""Deployment comparison for a v2 Stage B run: CPU latency (s/test), peak RSS, PR-AUC deltas.
Variants: 5-model fp32 max_len 2048, 1-model fp32, 5-model fp32 max_len 1024, 5-model dynamic int8,
distilled single-student (4M_coderank score + v2 43 features predicting the teacher), plus 4M_coderank baseline.
Parent runs GPU OOF scoring for full-pool single/max_len variants and spawns isolated child processes for CPU
latency/memory/sample scoring."""
import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent
ML = HERE.parent
V3 = Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(ML.parent / ".scanner-validation" / "v3")))
ART = Path(os.environ.get("TEST_AUDIT_ML_ARTIFACTS", str(V3 / "ml")))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
sys.path.insert(0, os.environ.get("TEST_AUDIT_ML_DIR", str(ML)))
import calibrate  # noqa: E402
import hillclimb  # noqa: E402
import run_v2_pipeline as pipe  # noqa: E402
sys.path.insert(0, os.environ.get("TEST_AUDIT_ML_DIR", str(ML)))
import serve_endpoint as se  # noqa: E402
import train_cross_student as tc  # noqa: E402

FOURM_DIR = ART / "final_4m"
FOURM_CAL = ART / "calibration.json"
XGB_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.3,
                  reg_lambda=5.0, tree_method="hist", device="cpu", random_state=0)


def _sample_records(pool, n_neg, n_pos, seed=0):
    rng = np.random.default_rng(seed)
    pos = [r for r in pool if r["y"] == 1]
    neg = [r for r in pool if r["y"] == 0]
    pick_pos = [pos[i] for i in rng.choice(len(pos), min(n_pos, len(pos)), replace=False)]
    pick_neg = [neg[i] for i in rng.choice(len(neg), min(n_neg, len(neg)), replace=False)]
    return [r["record"] for r in pick_pos + pick_neg]


def _metric(y, p):
    return {"n": int(len(y)), "pos": int(np.sum(y)), "pr_auc": float(ap(y, p)) if 0 < np.sum(y) < len(y) else float("nan"),
            "brier": float(np.mean((np.asarray(p, float) - np.asarray(y, int)) ** 2))}


def child_main(args):
    import torch
    from xgboost import XGBClassifier
    bundle = Path(args.bundle)
    cal = json.load(open(bundle / "calibration.json"))
    meta = json.load(open(bundle / "meta.json"))
    rows = hillclimb.load_pool(args.pool)
    bench_n = args.bench_n
    rich = [r for r in rows if r["record"].get("resolved_sut") and len(r["record"].get("test_code_normalized", "")) >= 200]
    bench_rows = (rich or rows)[:bench_n]
    bench_records = [r["record"] for r in bench_rows]
    sample_rows = []
    if args.mode in ("full_fp32", "int8"):
        rng = np.random.default_rng(1)
        pos = [r for r in rows if r["y"] == 1]
        neg = [r for r in rows if r["y"] == 0]
        pick_pos = [pos[i] for i in rng.choice(len(pos), min(args.sample_pos, len(pos)), replace=False)]
        pick_neg = [neg[i] for i in rng.choice(len(neg), min(args.sample_neg, len(neg)), replace=False)]
        sample_rows = pick_pos + pick_neg
    if args.mode == "fourm":
        model = se.Model(FOURM_DIR, FOURM_CAL)
        scorer = lambda recs: [x["defect_probability"] for x in model.score(recs)]
    else:
        model = se.Model(bundle, bundle / "calibration.json")
        if args.mode == "single_fp32":
            model.cross["models"] = model.cross["models"][:1]
            model.cross["fusion"] = model.cross["fusion"][:1]
            model.calibrators = model.calibrators[:1]
        elif args.mode == "maxlen1024":
            model.cross["max_len"] = 1024
        elif args.mode == "int8":
            qmodels = []
            for m in model.cross["models"]:
                q = copy.deepcopy(m)
                q.backbone = torch.ao.quantization.quantize_dynamic(q.backbone, {torch.nn.Linear}, dtype=torch.qint8)
                q.eval()
                qmodels.append(q)
            model.cross["models"] = qmodels
        scorer = lambda recs: [x["defect_probability"] for x in model.score(recs)]
    t0 = time.perf_counter()
    _ = scorer(bench_records)
    warm = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = scorer(bench_records)
    latency_s = (time.perf_counter() - t0) / max(1, len(bench_records))
    sample_probs = None
    if sample_rows:
        sample_probs = scorer([r["record"] for r in sample_rows])
    rss_kb = 0
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            rss_kb = int(line.split()[1])
    out = {"mode": args.mode, "latency_s": float(latency_s), "warmup_s": float(warm),
           "peak_rss_gib": rss_kb / (1024 * 1024), "bench_n": bench_n,
           "sample_ids": [r["id"] for r in sample_rows] if sample_rows else [],
           "sample_y": [r["y"] for r in sample_rows] if sample_rows else [],
           "sample_probs": [float(x) for x in sample_probs] if sample_probs is not None else None}
    Path(args.out).write_text(json.dumps(out, indent=1))
    return out


def gpu_oof_variant(run_dir, pool, max_len=2048, only_fold=None):
    import torch
    meta = json.load(open(run_dir / "meta.json"))
    oof = json.load(open(run_dir / "oof.json"))
    cal = json.load(open(run_dir / "bundle" / "calibration.json"))
    by_id = {str(r["id"]): r for r in hillclimb.load_pool(str(pool))}
    climb_rows = [by_id[str(i)] for i in oof["ids"]]
    y = np.array(oof["y"], int)
    fold = np.array(oof["fold"], int)
    from xgboost import XGBClassifier
    fusion = []
    for k in range(5):
        x = XGBClassifier()
        x.load_model(str(run_dir / "fusion" / f"fusion{k}.json"))
        fusion.append(x)
    p = np.full(len(climb_rows), np.nan, np.float32)
    folds = [only_fold] if only_fold is not None else list(range(5))
    device = torch.device("cuda")
    for k in folds:
        mask = np.where(fold == k)[0]
        if len(mask) == 0:
            continue
        state = torch.load(run_dir / "folds" / f"fold{k}.pt", map_location="cpu")
        tok, bb, dtype = tc.load_backbone(meta["backbone"], device)
        model = tc.CrossStudent(bb, bb.config.hidden_size, dtype).to(device)
        model.load_state_dict({kk: v.to(device) for kk, v in state.items()})
        model.eval()
        recs = [climb_rows[i]["record"] for i in mask]
        z = tc.margins_all(model, tok, recs, device, batch=16, max_len=max_len)
        X43 = np.array([tc.v2_features.vector(r) for r in recs], np.float32)
        Xk = np.hstack([z[:, None].astype(np.float32), X43])
        p_raw = np.clip(fusion[k].predict_proba(Xk)[:, 1], 1e-6, 1 - 1e-6)
        m = np.log(p_raw / (1 - p_raw)).astype(np.float32)
        p[mask] = calibrate.apply_calibrator(cal["calibrators"][k], m)
        del model, bb
    mask = ~np.isnan(p)
    return _metric(y[mask], p[mask]), p, y, fold


def distilled_student(run_dir, pool):
    from xgboost import XGBRegressor
    oof = json.load(open(run_dir / "oof.json"))
    rows = hillclimb.load_pool(str(pool))
    by_id = {str(r["id"]): r for r in rows}
    y = np.array(oof["y"], int)
    fold = np.array(oof["fold"], int)
    teacher_p = np.asarray(oof["p"], float)
    r2 = [json.loads(l) for l in open(ART / "r2_rows.jsonl")]
    p4m_by_id = {}
    o = json.load(open(ART / "r2_oof.json"))
    p4m = np.asarray(o["runs"]["4M_coderank"]["xgb"]["p"], float)
    for i, row in enumerate(r2):
        if str(row["id"]).startswith("dev:"):
            p4m_by_id[str(row["id"])[4:]] = p4m[i]
    ids = [str(i) for i in oof["ids"]]
    X43 = np.array([tc.v2_features.vector(by_id[i]["record"]) for i in ids], np.float32)
    p4 = np.array([p4m_by_id[i] for i in ids], np.float32)
    p4l = np.log(np.clip(p4, 1e-6, 1 - 1e-6) / (1 - np.clip(p4, 1e-6, 1 - 1e-6)))[:, None]
    X = np.hstack([p4l, X43])
    t = np.log(np.clip(teacher_p, 1e-6, 1 - 1e-6) / (1 - np.clip(teacher_p, 1e-6, 1 - 1e-6)))
    student = np.zeros(len(y), np.float32)
    for k in range(5):
        tr, te = fold != k, fold == k
        m = XGBRegressor(**XGB_PARAMS).fit(X[tr], t[tr])
        student[te] = m.predict(X[te])
    return {"student_pr_auc": float(ap(y, student)),
            "teacher_pr_auc": float(ap(y, teacher_p)),
            "fourm_pr_auc": float(ap(y, p4)),
            "delta_vs_teacher": float(ap(y, student) - ap(y, teacher_p)),
            "delta_vs_fourm": float(ap(y, student) - ap(y, p4)),
            "n": int(len(y)), "pos": int(y.sum())}


def run_child(python, script, bundle, pool, mode, out, bench_n, sample_pos=6, sample_neg=6):
    cmd = [python, str(script), "--child", "--run-dir", str(bundle.parent), "--mode", mode, "--bundle", str(bundle), "--pool", str(pool),
           "--out", str(out), "--bench-n", str(bench_n), "--sample-pos", str(sample_pos),
           "--sample-neg", str(sample_neg)]
    if out.exists():
        try:
            return json.load(open(out))
        except Exception:
            pass
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise SystemExit(f"child {mode} failed: {proc.stderr[-800:]}")
    return json.load(open(out))


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--run-dir", required=True)
    ap_.add_argument("--pool", default=str(HERE / "data" / "dev_pool_v2.jsonl"))
    ap_.add_argument("--out-dir", default=None)
    ap_.add_argument("--bench-n", type=int, default=4)
    ap_.add_argument("--skip-gpu", action="store_true")
    ap_.add_argument("--child", action="store_true")
    ap_.add_argument("--mode")
    ap_.add_argument("--bundle")
    ap_.add_argument("--out")
    ap_.add_argument("--sample-pos", type=int, default=6)
    ap_.add_argument("--sample-neg", type=int, default=6)
    args = ap_.parse_args()
    if args.child:
        child_main(args)
        return
    run_dir = Path(args.run_dir)
    pool = Path(args.pool)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(run_dir / "meta.json"))
    if not (run_dir / "bundle" / "calibration.json").exists():
        pipe.write_bundle(run_dir, meta)
    bundle = run_dir / "bundle"
    script = Path(__file__).resolve()
    python = sys.executable
    res = {"backbone": meta["backbone"], "run_dir": str(run_dir), "variants": {},
           "pool_metrics": meta["metrics"]}
    children = {}
    for mode in ("fourm", "full_fp32", "single_fp32", "maxlen1024", "int8"):
        out = out_dir / f"bench_child_{mode}.json"
        children[mode] = run_child(python, script, bundle, pool, mode, out, args.bench_n,
                                   args.sample_pos, args.sample_neg)
    res["children"] = children
    full = children["full_fp32"]
    int8 = children["int8"]
    if full["sample_probs"] and int8["sample_probs"]:
        y = np.array(full["sample_y"], int)
        res["variants"]["int8"] = {
            "metric": _metric(y, int8["sample_probs"]),
            "fp32_sample_pr_auc": float(ap(y, full["sample_probs"])),
            "delta_pr_auc_sample": float(ap(y, int8["sample_probs"]) - ap(y, full["sample_probs"])),
            "latency_s": int8["latency_s"], "peak_rss_gib": int8["peak_rss_gib"]}
    if not args.skip_gpu:
        base_oof = json.load(open(run_dir / "oof.json"))
        y_all = np.array(base_oof["y"], int)
        fold_all = np.array(base_oof["fold"], int)
        p_base = np.asarray(base_oof["p"], float)
        m20, p20, _, _ = gpu_oof_variant(run_dir, pool, max_len=2048, only_fold=None)
        m10, p10, _, _ = gpu_oof_variant(run_dir, pool, max_len=1024, only_fold=None)
        m1, p1, _, _ = gpu_oof_variant(run_dir, pool, max_len=2048, only_fold=0)
        mask0 = fold_all == 0
        res["variants"]["full_2048"] = {
            "metric_oof": _metric(y_all, p_base), "metric_gpu_replay": m20,
            "latency_s": full["latency_s"], "peak_rss_gib": full["peak_rss_gib"]}
        res["variants"]["single_fp32"] = {
            "metric_fold0": m1, "full_fold0_pr_auc": float(ap(y_all[mask0], p_base[mask0])),
            "delta_pr_auc_fold0": float(m1["pr_auc"] - ap(y_all[mask0], p_base[mask0])),
            "latency_s": children["single_fp32"]["latency_s"], "peak_rss_gib": children["single_fp32"]["peak_rss_gib"]}
        res["variants"]["maxlen1024"] = {
            "metric_oof": m10, "delta_pr_auc": float(m10["pr_auc"] - m20["pr_auc"]),
            "latency_s": children["maxlen1024"]["latency_s"], "peak_rss_gib": children["maxlen1024"]["peak_rss_gib"]}
    else:
        res["variants"]["full_2048"] = {"latency_s": full["latency_s"], "peak_rss_gib": full["peak_rss_gib"],
                                        "metric_oof": meta["metrics"]}
        res["variants"]["single_fp32"] = {"latency_s": children["single_fp32"]["latency_s"],
                                          "peak_rss_gib": children["single_fp32"]["peak_rss_gib"]}
        res["variants"]["maxlen1024"] = {"latency_s": children["maxlen1024"]["latency_s"],
                                         "peak_rss_gib": children["maxlen1024"]["peak_rss_gib"]}
    res["distilled"] = distilled_student(run_dir, pool)
    fourm_lat = children["fourm"]["latency_s"]
    fourm_rss = children["fourm"]["peak_rss_gib"]
    res["fourm"] = {"latency_s": fourm_lat, "peak_rss_gib": fourm_rss}
    res["allowed_latency_s"] = 1.15 * fourm_lat
    res["distilled"]["student_latency_est_s"] = fourm_lat + 0.002
    recs = []
    for name, v in res["variants"].items():
        recs.append(f"{name}: latency={v.get('latency_s', float('nan')):.3f}s/test peak_rss={v.get('peak_rss_gib', float('nan')):.2f}GiB "
                    f"delta_pr={v.get('delta_pr_auc', v.get('delta_pr_auc_fold0', v.get('delta_pr_auc_sample', float('nan')))):.4f}")
    res["summary_lines"] = recs
    (out_dir / "deployment_bench.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("backbone", "fourm", "allowed_latency_s", "variants", "distilled",
                                           "summary_lines")}, indent=1))


if __name__ == "__main__":
    main()
