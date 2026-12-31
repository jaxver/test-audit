#!/usr/bin/env python3
"""Milestone 9 Breakthrough A: fast Fold-0 probe on climb_cv only (canary/holdout untouched)."""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
ML = HERE.parent
V3 = Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(ML.parent / ".scanner-validation" / "v3")))
ART = Path(os.environ.get("TEST_AUDIT_ML_ARTIFACTS", str(V3 / "ml")))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import direct_xgb
import hillclimb
import m8_lang_balance as mb
import train_cross_student as tc
import v2_features as vf


def block(y, p, rows, w):
    langs = np.array([r["language"] for r in rows])
    out = {
        "overall": {
            "unweighted": mb.metric_block(y, p, np.ones(len(y))),
            "propensity": mb.metric_block(y, p, w),
        },
        "by_language": {},
    }
    for lang in ("python", "csharp", "typescript", "rust"):
        mask = langs == lang
        if not mask.any() or int(y[mask].sum()) == 0:
            continue
        out["by_language"][lang] = {
            "unweighted": mb.metric_block(y[mask], p[mask], np.ones(int(mask.sum()))),
            "propensity": mb.metric_block(y[mask], p[mask], w[mask]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(V3 / "mined_v2" / "v2_train_pool.jsonl"))
    ap.add_argument("--out-dir", default=str(HERE / "v2_pipeline_out" / "m9" / "fold0_probe"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--candidates", default="direct_xgb,gte_pretrained,coderank,gte_cls")
    args = ap.parse_args()
    if "holdout" in str(args.pool).lower():
        raise SystemExit("refusing holdout pool")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = hillclimb.load_pool(args.pool)
    climb, canary = hillclimb.partition(rows, canary_frac=0.2, seed=args.seed)
    climb_rows = [r for r, m in zip(rows, climb) if m]
    fold = hillclimb.assign_folds(climb_rows, seed=args.seed)
    train_rows = [r for r, f in zip(climb_rows, fold) if f != 0]
    test_rows = [r for r, f in zip(climb_rows, fold) if f == 0]
    y_train = np.array([r["y"] for r in train_rows], int)
    y_test = np.array([r["y"] for r in test_rows], int)
    w_test = hillclimb.propensity_weights(test_rows)
    print(f"device={device} pool={len(rows)} climb={len(climb_rows)} fold0_train={len(train_rows)} "
          f"fold0_test={len(test_rows)} pos_train={int(y_train.sum())} pos_test={int(y_test.sum())}", flush=True)
    result = {
        "pool": str(args.pool), "pool_rows": len(rows), "climb_rows": len(climb_rows),
        "fold0_train_rows": len(train_rows), "fold0_test_rows": len(test_rows),
        "fold0_train_pos": int(y_train.sum()), "fold0_test_pos": int(y_test.sum()),
        "steps": args.steps, "batch": args.batch, "eval_batch": args.eval_batch, "lr": args.lr,
        "truncation": {"test_first_cap_tokens": 768, "max_len": tc.MAX_LEN,
                       "truncation": "only_second", "test_plus_helpers_first": True},
        "candidates": {},
    }
    preds = {"ids": [r["id"] for r in test_rows], "y": y_test.tolist()}
    names = [x.strip() for x in args.candidates.split(",") if x.strip()]
    if "direct_xgb" in names:
        t0 = time.time()
        X = np.array([vf.vector(r["record"]) for r in climb_rows], np.float32)
        tr = np.array([f != 0 for f in fold])
        te = ~tr
        clf = XGBClassifier(**direct_xgb.XGB_PARAMS)
        clf.fit(X[tr], np.array([r["y"] for r in climb_rows], int)[tr])
        p = clf.predict_proba(X[te])[:, 1].astype(np.float64)
        result["candidates"]["direct_xgb_pure43"] = {
            "include_logit_p4": False, "steps": 0, "seconds": time.time() - t0,
            "metrics": block(y_test, p, test_rows, w_test),
        }
        preds["direct_xgb_pure43"] = p.tolist()
        print("direct_xgb_pure43 done", round(time.time() - t0, 1), flush=True)
    cfg = {
        "gte_pretrained": ("gte", "pretrained"),
        "gte_cls": ("gte", "cls"),
        "coderank": ("coderank", "cls"),
    }
    for label in names:
        if label == "direct_xgb":
            continue
        if label not in cfg:
            raise SystemExit(f"unknown candidate {label}")
        backbone, head_mode = cfg[label]
        torch.manual_seed(args.seed)
        torch.cuda.empty_cache()
        t0 = time.time()
        tok, bb, dtype = tc.load_backbone(backbone, device, head_mode=head_mode)
        model = tc.CrossStudent(bb, bb.config.hidden_size, dtype).to(device)
        loaded_s = time.time() - t0
        t1 = time.time()
        losses = tc.train_steps(model, tok, train_rows, device, steps=args.steps, batch=args.batch,
                                lr=args.lr, head_only=False, seed=args.seed,
                                log_every=max(1, args.steps // 4))
        train_s = time.time() - t1
        t2 = time.time()
        margins = tc.margins_all(model, tok, [r["record"] for r in test_rows], device,
                                 batch=args.eval_batch, max_len=tc.MAX_LEN)
        eval_s = time.time() - t2
        result["candidates"][label] = {
            "backbone": backbone, "head_mode": head_mode,
            "model_class": type(bb).__name__, "classifier_head": bool(hasattr(bb, "classifier")),
            "steps": args.steps, "batch": args.batch, "lr": args.lr,
            "loss_first": float(losses[0]), "loss_last": float(losses[-1]),
            "load_s": loaded_s, "train_s": train_s, "eval_s": eval_s,
            "seconds": loaded_s + train_s + eval_s,
            "margin_mean": float(np.mean(margins)), "margin_std": float(np.std(margins)),
            "metrics": block(y_test, margins, test_rows, w_test),
        }
        preds[label] = margins.tolist()
        print(f"{label} done load={loaded_s:.1f}s train={train_s:.1f}s eval={eval_s:.1f}s "
              f"loss={losses[-1]:.4f}", flush=True)
        del model, bb, tok
        torch.cuda.empty_cache()
    (out_dir / "results.json").write_text(json.dumps(result, indent=1))
    (out_dir / "predictions.json").write_text(json.dumps(preds))
    print("saved ->", out_dir / "results.json", flush=True)


if __name__ == "__main__":
    main()
