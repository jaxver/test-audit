#!/usr/bin/env python3
"""5-to-1 cross-encoder self-distillation and CPU cascade benchmark for schema_version 2.

The teacher is the OOF margin bundle of a 5-fold cross-encoder run (--teacher-oof: ids + z_oof).
A single cross-encoder student is self-distilled from those OOF margins (KD SmoothL1 + weighted BCE,
plus an optional margin loss on climb_cv-only contrastive twins). Fusion GBDTs combine the student
margin with the v22_clean scalar features and are calibrated on climb_cv with a weighted global
Platt sigmoid, empirical-Bayes per-language offsets, and a fixed Stage-1 cascade threshold tau_route.

Split discipline: hillclimb.partition(pool, canary_frac=0.2, seed=0) creates repo-disjoint climb_cv
and canary_dev. Every student/fusion/calibration/threshold fit uses climb_cv rows only, and we assert
zero id and repo_id overlap with canary_dev.

modes:
  train        fit the distilled student, fusion GBDTs, calibration and tau_route
  bench-cpu    compare FP32 default threads, FP32 threads=10 and BF16 autocast threads=10
  eval-parity  score provided holdout JSONLs read-only and compare against teacher predictions
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import calibrate  # noqa: E402
import contrastive_loss  # noqa: E402
import hillclimb  # noqa: E402
import train_cross_student as tc  # noqa: E402
import v2_features  # noqa: E402
from backbones.nomic_bert_fast import collate_encoded_batch  # noqa: E402

MAX_LEN = 2048
TEST_CAP = 768
TAU_ROUTE_GRID = (0.10, 0.15, 0.20, 0.25, 0.30)
FUSION_OVERRIDES = dict(n_estimators=300, max_depth=5, learning_rate=0.03, subsample=0.8,
                        colsample_bytree=0.5, reg_lambda=5.0)
FUSION_PARAMS = {**FUSION_OVERRIDES, "tree_method": "hist", "eval_metric": "logloss", "random_state": 0}
EB_PRIOR_STRENGTH = 20.0


def _row_id(row):
    return str(row.get("id", (row.get("record") or {}).get("id", "")))


def _row_repo(row):
    return str(row.get("repo_id") or (row.get("record") or {}).get("repo_id") or "")


def assert_disjoint_canary(train_rows, canary_rows):
    """Assert training rows share neither id nor repo_id with canary_dev rows."""
    train_ids = {_row_id(r) for r in train_rows}
    canary_ids = {_row_id(r) for r in canary_rows}
    overlap_ids = sorted(train_ids & canary_ids)
    assert not overlap_ids, f"id leak between train and canary_dev: {overlap_ids[:5]}"
    train_repos = {_row_repo(r) for r in train_rows}
    canary_repos = {_row_repo(r) for r in canary_rows}
    overlap_repos = sorted(train_repos & canary_repos)
    assert not overlap_repos, f"repo leak between train and canary_dev: {overlap_repos[:5]}"
    return True


def kd_loss(z_student, z_teacher, y, alpha_kd=0.7, sample_weight=None):
    """alpha_kd * SmoothL1(z_student, z_teacher) + (1 - alpha_kd) * weighted BCE(z_student, y)."""
    z_student = z_student.float()
    z_teacher = z_teacher.detach().float().to(z_student.device)
    y = y.float().to(z_student.device)
    kd = F.smooth_l1_loss(z_student, z_teacher, reduction="none")
    bce = F.binary_cross_entropy_with_logits(z_student, y, reduction="none")
    alpha = float(alpha_kd)
    per = alpha * kd + (1.0 - alpha) * bce
    if sample_weight is None:
        return per.mean()
    w = sample_weight.float().to(per.device)
    return (per * w).sum() / w.sum().clamp_min(1e-6)


def select_climb_only_twins(climb_rows, twins, canary_rows=None):
    """Keep twins whose parent, twin id and twin repo are strictly inside climb_cv."""
    climb_repo_by_id = {_row_id(r): _row_repo(r) for r in climb_rows}
    climb_repos = set(climb_repo_by_id.values())
    canary_ids = {_row_id(r) for r in (canary_rows or [])}
    canary_repos = {_row_repo(r) for r in (canary_rows or [])}
    climb_ids = set(climb_repo_by_id) - canary_ids
    climb_repos -= canary_repos
    kept = []
    for t in twins:
        parent_id = t.get("parent_id")
        if parent_id is None or str(parent_id) not in climb_ids:
            continue
        parent_repo = climb_repo_by_id[str(parent_id)]
        twin_id = str(t.get("id"))
        twin_repo = str(t.get("repo_id") or (t.get("record") or {}).get("repo_id") or "")
        if twin_id in canary_ids or twin_repo in canary_repos:
            continue
        if parent_repo not in climb_repos or twin_repo not in climb_repos:
            continue
        kept.append(dict(t, parent_id=str(parent_id)))
    return kept


def cascade_score_fixed_tau(records, stage1_scorer, stage2_scorer, tau_route):
    """Score records in a 2-stage cascade; route iff p_stage1 >= tau_route (fixed, no quantiles).

    stage1_scorer(records) and stage2_scorer(records) return probability vectors. Stage 2 is only
    called for routed rows, and never called when zero rows are routed. Returns
    (p_stage1, p_final, routed_mask).
    """
    records = list(records)
    if not records:
        empty = np.zeros(0, np.float32)
        return empty, empty.copy(), np.zeros(0, bool)
    p1 = np.asarray(stage1_scorer(records), np.float32).reshape(-1)
    if len(p1) != len(records):
        raise ValueError(f"stage1 returned {len(p1)} scores for {len(records)} records")
    routed = p1 >= float(tau_route)
    p_final = p1.copy()
    idx = np.where(routed)[0]
    if len(idx):
        p2 = np.asarray(stage2_scorer([records[i] for i in idx]), np.float32).reshape(-1)
        if len(p2) != len(idx):
            raise ValueError(f"stage2 returned {len(p2)} scores for {len(idx)} routed records")
        p_final[idx] = p2
    return p1, p_final, routed


def _avg_ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    ranked = np.empty(len(x), float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranked[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranked


def _pearson(a, b):
    if len(a) < 2:
        return float("nan")
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    sa, sb = float(a.std()), float(b.std())
    if sa == 0.0 or sb == 0.0:
        return float("nan")
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def compute_parity_metrics(teacher_p, student_p, y, tau_block=None):
    """Compare a distilled student against the 5-fold teacher on the same rows."""
    from sklearn.metrics import average_precision_score as ap

    teacher_p = np.asarray(teacher_p, float).reshape(-1)
    student_p = np.asarray(student_p, float).reshape(-1)
    y = np.asarray(y, int).reshape(-1)
    if not (len(teacher_p) == len(student_p) == len(y)):
        raise ValueError("teacher_p, student_p and y must have the same length")
    n = len(y)
    pos = int(y.sum()) if n else 0
    has_both = 0 < pos < n
    ap_t = float(ap(y, teacher_p)) if has_both else float("nan")
    ap_s = float(ap(y, student_p)) if has_both else float("nan")
    delta = float(ap_s - ap_t) if math.isfinite(ap_t) and math.isfinite(ap_s) else float("nan")
    out = {
        "n": int(n),
        "pos": pos,
        "teacher_pr_auc": ap_t,
        "student_pr_auc": ap_s,
        "delta_pr_auc": delta,
        "pearson": _pearson(teacher_p, student_p),
        "spearman": _pearson(_avg_ranks(teacher_p), _avg_ranks(student_p)) if n >= 2 else float("nan"),
        "max_abs_diff": float(np.max(np.abs(teacher_p - student_p))) if n else 0.0,
        "tau_block": None if tau_block is None else float(tau_block),
        "tau_block_agreement": None,
    }
    if tau_block is not None and n:
        out["tau_block_agreement"] = float(
            np.mean((teacher_p >= float(tau_block)) == (student_p >= float(tau_block)))
        )
    return out


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def apply_language_offsets(p, languages, offsets):
    p = np.asarray(p, float)
    out = p.copy()
    for i, lang in enumerate(languages):
        off = float((offsets or {}).get(str(lang), 0.0))
        if off != 0.0:
            out[i] = 1.0 / (1.0 + math.exp(-(float(_logit(out[i])) + off)))
    return out


def empirical_bayes_language_offsets(rows, p, prior_strength=EB_PRIOR_STRENGTH):
    """Logit offsets from climb_cv random_control rows, shrunk toward 0 with EB prior strength."""
    p = np.asarray(p, float)
    y = np.asarray([int(r["y"]) for r in rows], int)
    offsets, detail = {}, {}
    for lang in hillclimb.LANGUAGES:
        mask = np.array([
            str(r.get("language")) == lang and r.get("slice") == "random_control" for r in rows
        ], bool)
        n = int(mask.sum())
        if n == 0:
            offsets[lang] = 0.0
            detail[lang] = {"n": 0, "raw": 0.0, "offset": 0.0}
            continue
        mean_y = float(y[mask].mean())
        mean_p = float(p[mask].mean())
        raw = float(_logit(mean_y) - _logit(mean_p))
        offset = raw * float(n) / (float(n) + float(prior_strength))
        offsets[lang] = float(offset)
        detail[lang] = {"n": n, "mean_y": mean_y, "mean_p": mean_p, "raw": raw, "offset": float(offset)}
    return offsets, detail


def _new_xgb():
    from xgboost import XGBClassifier
    return XGBClassifier(**{**FUSION_PARAMS, "device": "cpu"})


def _fit_xgb(X, y, sample_weight=None):
    X = np.asarray(X, np.float32)
    y = np.asarray(y, int)
    if len(set(y.tolist())) < 2:
        raise ValueError("need both classes to fit fusion GBDT")
    model = _new_xgb()
    if sample_weight is not None:
        model.fit(X, y, sample_weight=np.asarray(sample_weight, float))
    else:
        model.fit(X, y)
    return model


def _load_xgb(path):
    from xgboost import XGBClassifier
    model = XGBClassifier()
    model.load_model(str(path))
    return model


def load_teacher_oof(path):
    if "holdout" in str(path).lower():
        raise SystemExit(f"refusing holdout teacher-oof path: {path}")
    doc = json.loads(Path(path).read_text())
    ids = doc.get("ids")
    z = doc.get("z_oof")
    if ids is None or z is None:
        raise SystemExit("teacher-oof JSON must contain 'ids' and 'z_oof'")
    if len(ids) != len(z):
        raise SystemExit(f"teacher-oof ids={len(ids)} != z_oof={len(z)}")
    return {str(i): float(v) for i, v in zip(ids, z)}


def _pad_multiple(device):
    return 64 if getattr(device, "type", str(device)) == "cuda" else 1


def _move(enc, device):
    return {k: (v.to(device) if v is not None else None) for k, v in enc.items()}


def _distill_train_steps(model, tok, train_rows, encoded, z_teacher, y, row_weights, device,
                         epochs, batch, lr, alpha_kd, margin_weight, seed,
                         twins=None, twin_enc_by_id=None, pairs_per_batch=1):
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr))
    model.train()
    lengths = [len(it["input_ids"]) for it in encoded]
    sampler = tc.LengthBucketBatchSampler(lengths, batch, seed=seed, shuffle=True, drop_last=False)
    pad_mult = _pad_multiple(device)
    pad_id = tok.pad_token_id or 0
    enc_by_id = {str(r["id"]): e for r, e in zip(train_rows, encoded)}
    valid_twins = [t for t in (twins or []) if str(t.get("parent_id")) in enc_by_id
                   and str(t.get("id")) in (twin_enc_by_id or {})] if (twins and margin_weight > 0) else []
    rng = np.random.default_rng(int(seed))
    losses = []
    for epoch in range(int(epochs)):
        sampler.set_epoch(epoch)
        for idx in sampler:
            idx = np.asarray(idx)
            enc = collate_encoded_batch([encoded[i] for i in idx], pad_token_id=pad_id,
                                        pad_to_multiple=pad_mult, max_len=MAX_LEN)
            enc = _move(enc, device)
            z = model(**enc)
            zt = torch.tensor(np.asarray(z_teacher)[idx], dtype=torch.float32, device=device)
            yb = torch.tensor(np.asarray(y)[idx], dtype=torch.float32, device=device)
            bw = None
            if row_weights is not None:
                bw = torch.tensor(np.asarray(row_weights)[idx], dtype=torch.float32, device=device)
            opt.zero_grad()
            loss = kd_loss(z, zt, yb, alpha_kd=alpha_kd, sample_weight=bw)
            if valid_twins and pairs_per_batch > 0:
                picks = rng.integers(0, len(valid_twins), size=int(pairs_per_batch))
                pair_items = []
                for pick in np.atleast_1d(picks):
                    t = valid_twins[int(pick)]
                    pair_items.append(enc_by_id[str(t["parent_id"])])
                    pair_items.append(twin_enc_by_id[str(t["id"])])
                enc_pair = collate_encoded_batch(pair_items, pad_token_id=pad_id,
                                                 pad_to_multiple=pad_mult, max_len=MAX_LEN)
                enc_pair = _move(enc_pair, device)
                z_pair = model(**enc_pair)
                loss = loss + float(margin_weight) * contrastive_loss.pairwise_margin_loss(
                    z_pair[1::2], z_pair[0::2], margin=1.0
                )
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
    return losses


def _offline_student_margins(model, tok, records, device, batch=16, max_len=MAX_LEN,
                             autocast_bf16=False):
    if not records:
        return np.zeros(0, np.float32)
    if autocast_bf16:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            return tc.margins_all(model, tok, records, device, batch=batch, max_len=max_len)
    return tc.margins_all(model, tok, records, device, batch=batch, max_len=max_len)


def _student_state(model, device):
    out = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            if device.type == "cuda":
                out[k] = v.detach().to("cpu", dtype=torch.bfloat16)
            else:
                out[k] = v.detach().to("cpu", dtype=torch.float32)
        else:
            out[k] = v.detach().cpu()
    return out


def _derive_y(row, rec):
    for key in ("y", "label"):
        if key in row and row[key] is not None:
            value = row[key]
            if isinstance(value, bool):
                return int(value)
            if isinstance(value, (int, float)):
                return int(value)
            text = str(value).strip().upper()
            if text in {"DEFECT", "POSITIVE", "1", "TRUE"}:
                return 1
            if text in {"OK", "NEGATIVE", "0", "FALSE"}:
                return 0
    sub = str(row.get("defect_subtype") or row.get("verdict_reason") or "").strip().upper()
    if sub in {"OK", "VERIFIED_STRONG_NEGATIVE"}:
        return 0
    if sub in {"WEAK_ORACLE_CRASH_ONLY", "VACUOUS_ZERO_KILL", "MOCK_BYPASS_DEFECT"}:
        return 1
    if rec.get("label") in {"OK", "DEFECT"}:
        return int(rec["label"] == "DEFECT")
    raise SystemExit(f"cannot derive label; keys={sorted(row)}")


def load_eval_jsonl(path):
    """Read-only parse of a holdout/canary JSONL into rows usable by the scorers."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            rec = raw.get("record") if isinstance(raw.get("record"), dict) else raw
            rows.append({
                "id": str(raw.get("id") or rec.get("id") or rec.get("test_id") or len(rows)),
                "repo_id": rec.get("repo_id", ""),
                "language": rec.get("language", ""),
                "y": _derive_y(raw, rec),
                "record": rec,
            })
    return rows


def build_distilled_scorers(distilled_dir, device):
    """Load student.pt + fusion.json + stage1.json + calibration.json for CPU scoring."""
    distilled_dir = Path(distilled_dir)
    meta = json.loads((distilled_dir / "meta.json").read_text())
    cal = json.loads((distilled_dir / "calibration.json").read_text())
    feature_set = meta.get("feature_set", "v22_clean")
    backbone = meta.get("backbone", "coderank")
    tok, bb, _ = tc.load_backbone(backbone, device)
    hidden = bb.config.hidden_size
    model = tc.CrossStudent(bb, hidden, torch.float32).to(device)
    state = torch.load(distilled_dir / "student.pt", map_location="cpu")
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()})
    model.eval()
    fusion = _load_xgb(distilled_dir / "fusion.json")
    stage1 = _load_xgb(distilled_dir / "stage1.json")
    cal_core = cal.get("calibrator", cal)
    offsets = cal.get("per_language_offsets") or {}

    def stage1_scorer(records):
        if not records:
            return np.zeros(0, np.float32)
        X = np.array([v2_features.vector_for(r, feature_set) for r in records], np.float32)
        return stage1.predict_proba(X)[:, 1].astype(np.float32)

    def make_stage2_scorer(autocast_bf16=False, batch=16):
        def stage2_scorer(records):
            if not records:
                return np.zeros(0, np.float32)
            z = _offline_student_margins(model, tok, records, device, batch=batch,
                                         max_len=MAX_LEN, autocast_bf16=autocast_bf16)
            rows_stub = [{"record": r} for r in records]
            X = tc.fusion_matrix(rows_stub, z, feature_set=feature_set)
            p_fus = np.clip(fusion.predict_proba(X)[:, 1].astype(np.float64), 1e-9, 1.0 - 1e-9)
            p = calibrate.apply_calibrator(cal_core, np.log(p_fus / (1.0 - p_fus)))
            langs = [str(r.get("language", "")) for r in records]
            p = apply_language_offsets(p, langs, offsets)
            return p.astype(np.float32)
        return stage2_scorer

    return stage1_scorer, make_stage2_scorer, cal


def _tau_block_threshold(cal):
    tb = cal.get("tau_block")
    if tb is None:
        tb = (cal.get("thresholds") or {}).get("tau_block")
    if tb is None:
        return None
    if isinstance(tb, dict):
        return None if tb.get("threshold") is None else float(tb["threshold"])
    return float(tb)


def run_train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} backbone={args.backbone} pool={args.pool}", flush=True)
    rows = tc.load_pool_enriched(args.pool)
    climb, canary = hillclimb.partition(rows, canary_frac=0.2, seed=0)
    climb_idx = np.where(climb)[0]
    canary_idx = np.where(canary)[0]
    climb_rows = [rows[i] for i in climb_idx]
    canary_rows = [rows[i] for i in canary_idx]
    assert_disjoint_canary(climb_rows, canary_rows)
    y_climb = np.array([r["y"] for r in climb_rows], int)
    fold_climb = hillclimb.assign_folds(climb_rows, seed=args.seed)
    row_weights = (tc.training_row_weights(climb_rows, repo_balanced_weight=True)
                   if args.repo_balanced_weight else None)
    w_prop = hillclimb.propensity_weights(climb_rows)
    teacher = load_teacher_oof(args.teacher_oof)
    missing = [r["id"] for r in climb_rows if str(r["id"]) not in teacher]
    if missing:
        raise SystemExit(f"teacher-oof missing {len(missing)} climb_cv ids, e.g. {missing[:3]}")
    z_teacher = np.array([teacher[str(r["id"])] for r in climb_rows], np.float32)
    print(f"pool rows={len(rows)} climb={len(climb_rows)} canary={len(canary_rows)} "
          f"pos={int(y_climb.sum())} repos={len({r['repo_id'] for r in rows})}", flush=True)

    torch.manual_seed(args.seed)
    tok, base_bb, dtype = tc.load_backbone(args.backbone, device)
    hidden = base_bb.config.hidden_size
    records_climb = [r["record"] for r in climb_rows]
    t0 = time.time()
    encoded_climb = tc._encode_items(tok, records_climb, max_len=MAX_LEN, test_cap=TEST_CAP)
    print(f"pre-tokenized {len(encoded_climb)} climb rows in {time.time() - t0:.1f}s", flush=True)

    all_twins = []
    twin_enc_by_id = {}
    climb_twins = []
    if args.contrastive_twins:
        all_twins = tc.load_contrastive_twins(args.contrastive_twins)
        t0 = time.time()
        tw_enc = tc._encode_items(tok, [t["record"] for t in all_twins], max_len=MAX_LEN, test_cap=TEST_CAP)
        twin_enc_by_id = {str(t["id"]): e for t, e in zip(all_twins, tw_enc)}
        climb_twins = select_climb_only_twins(climb_rows, all_twins, canary_rows)
        if not climb_twins:
            raise RuntimeError("0 climb_cv-only contrastive twins selected; check parent_id alignment")
        print(f"contrastive twins={len(all_twins)} climb_cv_only={len(climb_twins)} "
              f"in {time.time() - t0:.1f}s", flush=True)

    # 5-fold cross-fit student margins give leakage-free z_student_cv for fusion/calibration.
    z_student_cv = np.zeros(len(climb_rows), np.float32)
    for k in range(5):
        train_idx = np.where(fold_climb != k)[0]
        val_idx = np.where(fold_climb == k)[0]
        train_rows_k = [climb_rows[i] for i in train_idx]
        val_rows_k = [climb_rows[i] for i in val_idx]
        encoded_train_k = [encoded_climb[i] for i in train_idx]
        rw_k = row_weights[train_idx] if row_weights is not None else None
        fold_twins = []
        if climb_twins:
            fold_twins = select_climb_only_twins(train_rows_k, climb_twins, canary_rows + val_rows_k)
        model = copy.deepcopy(base_bb)
        model = tc.CrossStudent(model, hidden, dtype).to(device)
        t0 = time.time()
        losses = _distill_train_steps(
            model, tok, train_rows_k, encoded_train_k, z_teacher[train_idx], y_climb[train_idx],
            rw_k, device, args.epochs, args.batch, args.lr, args.alpha_kd,
            args.margin_weight, args.seed + k,
            twins=fold_twins, twin_enc_by_id=twin_enc_by_id, pairs_per_batch=1,
        )
        vals = tc.margins_all(model, tok, [r["record"] for r in val_rows_k], device,
                              batch=args.eval_batch, max_len=MAX_LEN,
                              encoded=[encoded_climb[i] for i in val_idx])
        z_student_cv[val_idx] = vals
        print(f"student fold {k}: train={len(train_rows_k)} val={len(val_rows_k)} "
              f"steps={len(losses)} loss {losses[0]:.4f}->{losses[-1]:.4f} "
              f"elapsed={time.time() - t0:.1f}s", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Final single distilled student trained on all climb_cv rows.
    final_model = tc.CrossStudent(copy.deepcopy(base_bb), hidden, dtype).to(device)
    t0 = time.time()
    losses = _distill_train_steps(
        final_model, tok, climb_rows, encoded_climb, z_teacher, y_climb, row_weights, device,
        args.epochs, args.batch, args.lr, args.alpha_kd, args.margin_weight, args.seed,
        twins=climb_twins, twin_enc_by_id=twin_enc_by_id, pairs_per_batch=1,
    )
    print(f"final student: rows={len(climb_rows)} steps={len(losses)} "
          f"loss {losses[0]:.4f}->{losses[-1]:.4f} elapsed={time.time() - t0:.1f}s", flush=True)

    # Stage-1 direct GBDT (features only) for fixed-tau cascade routing.
    X_feat = np.array([v2_features.vector_for(rec, args.feature_set) for rec in records_climb], np.float32)
    p_stage1_oof = np.zeros(len(climb_rows), np.float32)
    for k in range(5):
        tr, te = fold_climb != k, fold_climb == k
        if not te.any():
            continue
        if tr.sum() == 0 or len(set(y_climb[tr].tolist())) < 2:
            p_stage1_oof[te] = float(y_climb[tr].mean()) if tr.sum() else 0.0
            continue
        m = _fit_xgb(X_feat[tr], y_climb[tr], None if row_weights is None else row_weights[tr])
        p_stage1_oof[te] = m.predict_proba(X_feat[te])[:, 1]
    stage1_full = _fit_xgb(X_feat, y_climb, row_weights)

    # 5 internal climb_cv fusion GBDTs on [z_student_cv, X_v221] + one final full-climb GBDT.
    f_margins, _, _ = tc.fusion_fold_margins(
        climb_rows, z_student_cv, y_climb, fold_climb, params=FUSION_OVERRIDES,
        device="cpu", n_folds=5, feature_set=args.feature_set, row_weight=row_weights,
    )
    oof_margin = np.array([f_margins[fold_climb[i], i] for i in range(len(climb_rows))], np.float32)
    X_final = tc.fusion_matrix(climb_rows, z_student_cv, feature_set=args.feature_set)
    fusion_full = _fit_xgb(X_final, y_climb, row_weights)

    cal = calibrate.fit_platt(oof_margin, y_climb, sample_weight=w_prop)
    p_stage2_oof = calibrate.apply_calibrator(cal, oof_margin)
    offsets, offsets_detail = empirical_bayes_language_offsets(climb_rows, p_stage2_oof)
    langs_climb = [str(r.get("language", "")) for r in climb_rows]
    p_stage2_adj = apply_language_offsets(p_stage2_oof, langs_climb, offsets)
    rc_check = calibrate.random_control_check(y_climb, p_stage2_adj, climb_rows, tol=0.015)
    thresholds = calibrate.thresholds_for_oof({
        "p": p_stage2_adj, "y": y_climb, "fold": fold_climb, "sample_weight": w_prop,
    })

    tau_sweep = []
    for tau in TAU_ROUTE_GRID:
        routed = p_stage1_oof >= float(tau)
        p_casc = np.where(routed, p_stage2_adj, p_stage1_oof)
        wpr = float(average_precision(y_climb, p_casc, w_prop))
        tau_sweep.append({
            "tau_route": float(tau), "routed": int(routed.sum()),
            "routed_fraction": float(routed.mean()), "weighted_pr_auc": wpr,
        })
    best = max(tau_sweep, key=lambda e: (e["weighted_pr_auc"], e["tau_route"]))
    tau_route = float(best["tau_route"])
    print(f"tau_route sweep -> {json.dumps(tau_sweep)}", flush=True)
    print(f"chosen tau_route={tau_route} weighted_pr_auc={best['weighted_pr_auc']:.4f}", flush=True)

    metrics = tc.report_block("climb_oof_distilled", climb_rows, p_stage2_adj, y_climb)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(_student_state(final_model, device), out / "student.pt")
    fusion_full.save_model(str(out / "fusion.json"))
    stage1_full.save_model(str(out / "stage1.json"))
    calibration_doc = {
        "method": "platt",
        "calibrator": cal,
        "kind": cal.get("kind"),
        "coef": cal.get("coef"),
        "intercept": cal.get("intercept"),
        "sample_weighted_platt": True,
        "per_language_offsets": offsets,
        "per_language_offsets_detail": offsets_detail,
        "tau_route": tau_route,
        "tau_route_grid": list(TAU_ROUTE_GRID),
        "tau_route_sweep": tau_sweep,
        "thresholds": thresholds,
        "tau_block": thresholds.get("tau_block"),
        "random_control_check": rc_check,
        "feature_set": args.feature_set,
        "fitted_on": "climb_cv OOF",
    }
    (out / "calibration.json").write_text(json.dumps(calibration_doc, indent=1))
    meta = {
        "schema_version": 2,
        "bundle_type": "v2_cascade",
        "feature_set": args.feature_set,
        "pair_order": "assertion_first",
        "test_cap": TEST_CAP,
        "max_len": MAX_LEN,
        "backbone": args.backbone,
        "student_file": "student.pt",
        "fusion_file": "fusion.json",
        "stage1_file": "stage1.json",
        "calibration_file": "calibration.json",
        "pool": str(args.pool),
        "teacher_oof": str(args.teacher_oof),
        "rows": len(rows),
        "climb_rows": len(climb_rows),
        "canary_rows": len(canary_rows),
        "epochs": int(args.epochs),
        "batch": int(args.batch),
        "lr": float(args.lr),
        "alpha_kd": float(args.alpha_kd),
        "margin_weight": float(args.margin_weight),
        "repo_balanced_weight": bool(args.repo_balanced_weight),
        "contrastive_twins": str(args.contrastive_twins) if args.contrastive_twins else None,
        "feature_names": v2_features.feature_names_for(args.feature_set),
        "fusion_params": {**FUSION_OVERRIDES, "lr": FUSION_OVERRIDES["learning_rate"]},
        "tau_route": tau_route,
        "thresholds": thresholds,
        "metrics": metrics,
        "random_control_check": rc_check,
        "gate4": None,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"saved distilled bundle -> {out}", flush=True)
    return meta


def average_precision(y, p, sample_weight=None):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p, sample_weight=sample_weight))


def run_bench_cpu(args):
    device = torch.device("cpu")
    pool_rows = tc.load_pool_enriched(args.pool)
    climb, canary = hillclimb.partition(pool_rows, canary_frac=0.2, seed=0)
    climb_rows = [r for r, m in zip(pool_rows, climb) if m]
    canary_rows = [r for r, m in zip(pool_rows, canary) if m]
    assert_disjoint_canary(climb_rows, canary_rows)
    n = min(int(args.bench_n), len(climb_rows))
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(len(climb_rows), size=n, replace=False))
    records = [climb_rows[int(i)]["record"] for i in idx]
    stage1_scorer, make_stage2_scorer, cal = build_distilled_scorers(args.distilled_dir, device)
    tau_route = float(cal["tau_route"])
    modes = [
        ("fp32_default_threads", None, False),
        ("fp32_threads10", 10, False),
        ("bf16_autocast_threads10", 10, True),
    ]
    default_threads = torch.get_num_threads()
    results = {}
    try:
        for name, n_threads, use_bf16 in modes:
            torch.set_num_threads(default_threads if n_threads is None else int(n_threads))
            stage2_scorer = make_stage2_scorer(autocast_bf16=use_bf16, batch=args.eval_batch)
            t0 = time.perf_counter()
            p1 = stage1_scorer(records)
            stage1_s = time.perf_counter() - t0
            routed = p1 >= tau_route
            routed_idx = np.where(routed)[0]
            t0 = time.perf_counter()
            p2 = stage2_scorer([records[int(i)] for i in routed_idx]) if len(routed_idx) else np.zeros(0, np.float32)
            stage2_s = time.perf_counter() - t0
            p_final = p1.astype(np.float64).copy()
            if len(routed_idx):
                p_final[routed_idx] = p2
            total_s = stage1_s + stage2_s
            p_single = np.zeros(len(records), np.float32)
            for i, rec in enumerate(records):
                _, pf_i, _ = cascade_score_fixed_tau([rec], stage1_scorer, stage2_scorer, tau_route)
                p_single[i] = pf_i[0]
            max_abs_diff = float(np.max(np.abs(p_final - p_single))) if len(records) else 0.0
            results[name] = {
                "threads": int(torch.get_num_threads()),
                "autocast_bf16": bool(use_bf16),
                "bench_n": int(len(records)),
                "tau_route": tau_route,
                "stage1_s": float(stage1_s),
                "routed": int(routed.sum()),
                "stage2_s": float(stage2_s),
                "total_s": float(total_s),
                "tests_per_s": float(len(records) / total_s) if total_s > 0 else None,
                "gate4_max_abs_diff": max_abs_diff,
                "gate4_pass": bool(max_abs_diff <= 1e-6),
            }
    finally:
        torch.set_num_threads(default_threads)
    base_total = results["fp32_default_threads"]["total_s"]
    for name in results:
        tot = results[name]["total_s"]
        results[name]["speedup_vs_fp32"] = float(base_total / tot) if tot > 0 else None
        r = results[name]
        print(f"{name}: stage1_s={r['stage1_s']:.6f} routed={r['routed']} stage2_s={r['stage2_s']:.6f} "
              f"total_s={r['total_s']:.6f} tests_per_s={r['tests_per_s']:.3f} "
              f"speedup_vs_fp32={r['speedup_vs_fp32']:.3f} "
              f"gate4_max_abs_diff={r['gate4_max_abs_diff']:.9g}", flush=True)
    out_doc = {"pool": str(args.pool), "distilled_dir": str(args.distilled_dir),
               "bench_n": int(len(records)), "tau_route": tau_route, "modes": results}
    if args.out:
        Path(args.out).write_text(json.dumps(out_doc, indent=1))
    return out_doc


def _resolve_set_paths(args):
    sets = {}
    explicit = {
        "canary_dev": args.canary_dev_jsonl,
        "holdout_v2": args.holdout_v2_jsonl,
        "v1_holdout": args.v1_holdout_jsonl,
    }
    for name, path in explicit.items():
        if path:
            sets[name] = path
    if args.holdout_dir:
        hdir = Path(args.holdout_dir)
        candidates = {
            "canary_dev": ("canary_dev.jsonl", "v2_canary_dev.jsonl"),
            "holdout_v2": ("holdout_v2.jsonl", "v2_holdout_pairs.jsonl"),
            "v1_holdout": ("v1_holdout.jsonl", "holdout_v1_v2schema.jsonl"),
        }
        for name, names in candidates.items():
            if name in sets:
                continue
            for fname in names:
                if (hdir / fname).is_file():
                    sets[name] = str(hdir / fname)
                    break
    return sets


def _extract_teacher_array(npz, set_name, rows):
    arr = None
    key_used = None
    candidates = [set_name, f"{set_name}_p", f"p_{set_name}", f"{set_name}_preds",
                  f"{set_name}_probs", f"{set_name}_z", f"{set_name}_logit"]
    for key in candidates:
        if key in npz:
            arr = np.asarray(npz[key])
            key_used = key
            break
    if arr is None:
        for key in npz.files:
            low = key.lower()
            if set_name.lower() in low and not low.endswith("_ids"):
                arr = np.asarray(npz[key])
                key_used = key
                break
    if arr is None:
        for key in ("p", "preds", "teacher_p", "teacher_preds", "z"):
            if key in npz and np.asarray(npz[key]).ndim == 1:
                arr = np.asarray(npz[key])
                key_used = key
                break
    if arr is None:
        raise SystemExit(f"teacher-preds npz has no array for set {set_name}; keys={list(npz.files)}")
    if arr.ndim == 2:
        if arr.shape[0] == 5 and arr.shape[0] != arr.shape[1]:
            arr = arr.mean(axis=0)
        elif arr.shape[1] == 5 and arr.shape[0] != arr.shape[1]:
            arr = arr.mean(axis=1)
        else:
            arr = arr.reshape(-1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    ids_arr = None
    for id_key in (f"{set_name}_ids", "ids", f"{key_used}_ids"):
        if id_key in npz:
            ids_arr = [str(x) for x in np.asarray(npz[id_key]).reshape(-1).tolist()]
            break
    if ids_arr is not None and len(ids_arr) == len(arr):
        by_id = {str(r["id"]): float(v) for r, v in zip(rows, arr)}
        aligned = [by_id.get(str(x)) for x in ids_arr]
        if all(v is not None for v in aligned) and len(set(ids_arr)) == len(ids_arr):
            lookup = {str(i): float(v) for i, v in zip(ids_arr, arr)}
            if all(str(r["id"]) in lookup for r in rows):
                arr = np.array([lookup[str(r["id"])] for r in rows], float)
    if len(arr) != len(rows):
        raise SystemExit(f"teacher array for {set_name} has {len(arr)} rows, JSONL has {len(rows)}")
    arr = arr.astype(float)
    if key_used and any(tok in key_used.lower() for tok in ("logit", "_z")):
        arr = 1.0 / (1.0 + np.exp(-arr))
    elif arr.size and (arr.min() < 0.0 or arr.max() > 1.0):
        arr = 1.0 / (1.0 + np.exp(-arr))
    return arr


def run_eval_parity(args):
    device = torch.device("cpu")
    sets = _resolve_set_paths(args)
    if not sets:
        raise SystemExit("no holdout JSONLs provided (use --canary-dev-jsonl/--holdout-v2-jsonl/--v1-holdout-jsonl or --holdout-dir)")
    stage1_scorer, make_stage2_scorer, cal = build_distilled_scorers(args.distilled_dir, device)
    stage2_scorer = make_stage2_scorer(autocast_bf16=False, batch=args.eval_batch)
    tau_route = float(cal["tau_route"])
    tau_block = _tau_block_threshold(cal)
    npz = np.load(args.teacher_preds_npz, allow_pickle=False)
    report = {}
    for set_name, path in sets.items():
        rows = load_eval_jsonl(path)
        records = [r["record"] for r in rows]
        y = np.array([r["y"] for r in rows], int)
        _, p_student, _ = cascade_score_fixed_tau(records, stage1_scorer, stage2_scorer, tau_route)
        p_teacher = _extract_teacher_array(npz, set_name, rows)
        metrics = compute_parity_metrics(p_teacher, p_student, y, tau_block=tau_block)
        report[set_name] = metrics
        print(f"{set_name}: PR-AUC teacher={metrics['teacher_pr_auc']:.4f} "
              f"student={metrics['student_pr_auc']:.4f} delta={metrics['delta_pr_auc']:+.4f} "
              f"pearson={metrics['pearson']:.4f} spearman={metrics['spearman']:.4f} "
              f"max_abs_diff={metrics['max_abs_diff']:.6f} "
              f"tau_block_agreement={metrics['tau_block_agreement']}", flush=True)
    out_doc = {"distilled_dir": str(args.distilled_dir), "teacher_preds_npz": str(args.teacher_preds_npz),
               "tau_route": tau_route, "tau_block": tau_block, "sets": report}
    if args.out:
        Path(args.out).write_text(json.dumps(out_doc, indent=1))
    return out_doc


def main():
    ap = argparse.ArgumentParser(description="5-to-1 cross-encoder self-distillation and CPU cascade bench")
    ap.add_argument("--mode", choices=("train", "bench-cpu", "eval-parity"), default="train")
    ap.add_argument("--pool")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--alpha-kd", type=float, default=0.7)
    ap.add_argument("--margin-weight", type=float, default=0.2)
    ap.add_argument("--feature-set", choices=("v22_clean", "v21_clean", "v2_43"), default="v22_clean")
    ap.add_argument("--repo-balanced-weight", action="store_true")
    ap.add_argument("--backbone", choices=sorted(tc.MODELS), default="coderank")
    ap.add_argument("--teacher-oof")
    ap.add_argument("--contrastive-twins")
    ap.add_argument("--distilled-dir")
    ap.add_argument("--bench-n", type=int, default=128)
    ap.add_argument("--teacher-preds-npz")
    ap.add_argument("--canary-dev-jsonl")
    ap.add_argument("--holdout-v2-jsonl")
    ap.add_argument("--v1-holdout-jsonl")
    ap.add_argument("--holdout-dir")
    args = ap.parse_args()
    if args.mode == "train":
        if not args.pool or not args.teacher_oof:
            raise SystemExit("--pool and --teacher-oof are required for --mode train")
        if not args.out:
            raise SystemExit("--out is required for --mode train")
        run_train(args)
    elif args.mode == "bench-cpu":
        if not args.pool or not args.distilled_dir:
            raise SystemExit("--pool and --distilled-dir are required for --mode bench-cpu")
        run_bench_cpu(args)
    else:
        if not args.teacher_preds_npz or not args.distilled_dir:
            raise SystemExit("--teacher-preds-npz and --distilled-dir are required for --mode eval-parity")
        run_eval_parity(args)


if __name__ == "__main__":
    main()
