"""Joint bidirectional cross-encoder student for v2 (pairwise head over SUT+callees vs test).

Input per pair: [<|lang|> <|taint_summary|> resolved_sut + resolved_sut_callees] <|sep|> [test_code_normalized +
inlined_helpers], max_length 2048, bf16 on GPU. Dual loss over rows that carry an assert_kill_rate:
  0.7 * BCEWithLogits(y_defect) + 0.3 * SmoothL1(sigmoid(logit), 1 - assert_kill_rate); rows without a kill rate use BCE.
Stage A: pre-finetune on v2_train_skipped.jsonl continuous assert_kill_rate rows from disjoint train repos.
Stage B: 5-fold supervised fitting (StratifiedGroupKFold was fixed in the pool); OOF margins feed the GBDT fusion over
[z_cross_oof, taint_signals, ast_oracle_features].

Backbones: gte = Alibaba-NLP/gte-reranker-modernbert-base (149M, Apache 2.0);
           coderank = nomic-ai/CodeRankEmbed (137M, MIT).
usage: train_cross_student.py --smoke --backbone {gte|coderank} | --pool v2_train_pool.jsonl --out DIR [--skipped PATH]"""
import argparse, copy, glob, json, math, os, sys, tempfile, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import calibrate  # noqa: E402
import contrastive_loss  # noqa: E402
import hillclimb  # noqa: E402
import v2_features  # noqa: E402
from backbones.nomic_bert_fast import (  # noqa: E402
    LengthBucketBatchSampler,
    NomicBertModel,
    collate_encoded_batch,
)

MODELS = {"gte": "Alibaba-NLP/gte-reranker-modernbert-base", "coderank": "nomic-ai/CodeRankEmbed"}
MAX_LEN = 2048


def _snapshot(repo_id):
    hub = os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
    p = glob.glob(f"{hub}/models--{repo_id.replace('/', '--')}/snapshots/*")
    if not p:
        raise SystemExit(f"missing Hugging Face snapshot for {repo_id}")
    return p[0]


def load_backbone(name, device, head_mode="pretrained"):
    path = _snapshot(MODELS[name])
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if name == "coderank":
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        model = NomicBertModel.from_pretrained(path, dtype=dtype, device=device, log_backend=False)
        model.eval()
        return tok, model, dtype
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    use_reranker_head = head_mode == "pretrained"
    if use_reranker_head:
        model = AutoModelForSequenceClassification.from_pretrained(
            path, num_labels=1, trust_remote_code=False, dtype=dtype,
        ).to(device).eval()
    else:
        model = AutoModel.from_pretrained(path, trust_remote_code=False, dtype=dtype).to(device).eval()
    model.eval()
    return tok, model, dtype


class CrossStudent(nn.Module):
    def __init__(self, backbone, hidden, dtype, use_backbone_head=None):
        super().__init__()
        self.backbone = backbone
        if use_backbone_head is None:
            use_backbone_head = hasattr(backbone, "classifier")
        self.use_backbone_head = bool(use_backbone_head)
        self.dropout = nn.Dropout(0.1)
        self.head = None if self.use_backbone_head else nn.Linear(hidden, 1).to(dtype=dtype)

    def forward(self, **enc):
        out = self.backbone(**enc)
        if self.use_backbone_head:
            logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, (tuple, list)) else out)
            return logits.squeeze(-1).float()
        h = out.last_hidden_state[:, 0].float()
        return self.head(self.dropout(h).to(self.head.weight.dtype)).squeeze(-1).float()


def dual_loss(logits, y, kill_rate=None, bce_w=0.7, smooth_w=0.3, sample_weight=None):
    y = y.float()
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    if kill_rate is None:
        per = bce
    else:
        k = kill_rate.float()
        mask = torch.isfinite(k)
        surv = torch.where(mask, 1.0 - k.clamp(0.0, 1.0), torch.zeros_like(k))
        smooth = F.smooth_l1_loss(torch.sigmoid(logits), surv, reduction="none")
        per = torch.where(mask, bce_w * bce + smooth_w * smooth, bce)
    if sample_weight is None:
        return per.mean()
    w = sample_weight.float().to(per.device)
    return (per * w).sum() / w.sum().clamp_min(1e-6)


def _cap_head_tail(tok, text, cap=768):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= cap:
        return text
    half = cap // 2
    head = tok.decode(ids[:half], skip_special_tokens=False)
    tail = tok.decode(ids[-half:], skip_special_tokens=False)
    return head + "\n...\n" + tail


def _encode_items(tok, recs, max_len=MAX_LEN, test_cap=768):
    pairs = [v2_features.pair_texts_assertion_first(r) for r in recs]
    firsts = [_cap_head_tail(tok, p[0], cap=test_cap) for p in pairs]
    enc = tok(firsts, [p[1] for p in pairs], truncation="only_second", max_length=max_len)
    keys = [k for k, v in enc.items() if isinstance(v, list) and len(v) == len(recs)]
    return [{k: np.asarray(enc[k][i], dtype=np.int32) for k in keys} for i in range(len(recs))]


def _pad_multiple(device):
    return 64 if getattr(device, "type", str(device)) == "cuda" else 1


def encode(tok, recs, max_len=MAX_LEN, test_cap=768, pad_to_multiple=1):
    items = _encode_items(tok, recs, max_len=max_len, test_cap=test_cap)
    return collate_encoded_batch(items, pad_token_id=tok.pad_token_id or 0,
                                 pad_to_multiple=pad_to_multiple, max_len=max_len)


def _move(enc, device):
    return {k: (v.to(device) if v is not None else None) for k, v in enc.items()}


def margin_of(model, enc):
    model.eval()
    with torch.no_grad():
        return model(**enc).detach().float().cpu().numpy()


def fusion_matrix(rows, z_margin, feature_set="v2_43"):
    base = np.array([v2_features.vector_for(r["record"], feature_set) for r in rows], dtype=np.float32)
    return np.hstack([np.asarray(z_margin, np.float32)[:, None], base])


def training_row_weights(rows, repo_balanced_weight=False, downweight_vb_ret=False, lang_balanced_weight=False):
    w = np.ones(len(rows), float)
    if lang_balanced_weight:
        langs = np.array([str(r.get("language") or (r.get("record") or {}).get("language") or "unknown").lower() for r in rows])
        uniq, counts = np.unique(langs, return_counts=True)
        by_lang = dict(zip(uniq, counts))
        lw = np.array([1.0 / np.sqrt(float(by_lang[l])) for l in langs], float)
        w *= lw / lw.mean() if lw.mean() > 0 else lw
    if repo_balanced_weight:
        repos = np.array([str(r.get("repo_id")) for r in rows])
        uniq, counts = np.unique(repos, return_counts=True)
        by_repo = dict(zip(uniq, counts))
        rw = np.array([1.0 / np.sqrt(float(by_repo[str(r.get("repo_id"))])) for r in rows], float)
        w *= rw / rw.mean() if rw.mean() > 0 else rw
    if downweight_vb_ret:
        for i, r in enumerate(rows):
            sac = r.get("sac_counts") or {}
            if int(sac.get("vb_valid", 0) or 0) == 1 and int(sac.get("ret_valid", 0) or 0) == 0:
                w[i] *= 0.5
    return w


def build_optimizer_param_groups(model, lr, llrd=1.0, head_lr=None):
    trainable = [p for p in model.parameters() if p.requires_grad]
    if llrd >= 1.0 or llrd <= 0.0:
        return [{"params": trainable, "lr": float(lr)}]
    if head_lr is None:
        head_lr = 1e-4
    backbone = getattr(model, "backbone", model)
    layers = contrastive_loss._find_layers(backbone)
    if not layers:
        return [{"params": trainable, "lr": float(lr)}]
    L = len(layers)
    seen = set()
    groups = []

    def _collect(params):
        out = []
        for p in params:
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        return out

    head_params = []
    if getattr(model, "head", None) is not None:
        head_params.extend(model.head.parameters())
    else:
        for name, p in backbone.named_parameters():
            if name.startswith("head.") or name.startswith("classifier."):
                head_params.append(p)
    hp = _collect(head_params)
    if hp:
        groups.append({"params": hp, "lr": float(head_lr)})

    for i in range(L - 1, -1, -1):
        lp = _collect(layers[i].parameters())
        if lp:
            layer_lr = float(lr) * (float(llrd) ** (L - 1 - i))
            groups.append({"params": lp, "lr": layer_lr})

    rem = _collect(model.parameters())
    emb_lr = float(lr) * (float(llrd) ** L)
    if rem:
        groups.append({"params": rem, "lr": emb_lr})

    total_grouped = sum(len(g["params"]) for g in groups)
    assert total_grouped == len(trainable), f"LLRD grouped {total_grouped} != trainable {len(trainable)}"
    print(f"  llrd={llrd} head={float(head_lr):.1e} top={float(lr):.1e} emb={emb_lr:.1e} "
          f"(layers={L}, params={total_grouped} tensors)", flush=True)
    return groups


XGB_DEFAULTS = dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.3,
                    reg_lambda=5.0, tree_method="hist", eval_metric="logloss", random_state=0)


def fusion_oof(rows, z_margin, y, fold, params=None, feature_set="v2_43", row_weight=None):
    from xgboost import XGBClassifier
    X = fusion_matrix(rows, z_margin, feature_set=feature_set)
    y = np.asarray(y, int)
    fold = np.asarray(fold, int)
    p = np.zeros(len(rows))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for k in range(5):
        tr, te = fold != k, fold == k
        if not te.any() or tr.sum() == 0 or len(set(y[tr])) < 2:
            continue
        m = XGBClassifier(**{**XGB_DEFAULTS, "device": device, **(params or {})})
        if row_weight is not None:
            m.fit(X[tr], y[tr], sample_weight=np.asarray(row_weight)[tr])
        else:
            m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def load_contrastive_twins(path):
    low = str(path).lower()
    if "holdout" in low or "canary" in low:
        raise SystemExit(f"refusing forbidden contrastive twins path: {path}")
    twins = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rec = r.get("record") or r
            twins.append({
                "id": str(r.get("id")),
                "parent_id": str(r.get("parent_id")),
                "parent_test_id": r.get("parent_test_id"),
                "repo_id": str(r.get("repo_id") or rec.get("repo_id") or ""),
                "language": str(r.get("language") or rec.get("language") or ""),
                "record": rec,
                "y": int(r.get("y", 1)),
                "assert_kill_rate": r.get("assert_kill_rate", 0.0),
            })
    return twins


def train_steps(model, tok, rows, device, steps, batch, lr, head_only=False, seed=0, log_every=1,
                row_weights=None, encoded=None, freeze_bottom_layers=0, fold_twins=None,
                twin_encoded=None, margin_weight=0.2, pairs_per_batch=1,
                llrd=1.0, head_lr_joint=None, mid_eval_step=0, mid_eval_fn=None):
    torch.manual_seed(seed)
    if head_only:
        for p in model.parameters():
            p.requires_grad_(False)
        if model.head is not None:
            model.head.requires_grad_(True)
        else:
            for name, p in model.backbone.named_parameters():
                if name.startswith("head.") or name.startswith("classifier."):
                    p.requires_grad_(True)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        if freeze_bottom_layers > 0:
            stats = contrastive_loss.freeze_bottom_layers(model.backbone, num_frozen_layers=freeze_bottom_layers)
            print(f"  frozen bottom {stats['frozen_layers']}/{stats['total_layers']} layers "
                  f"(frozen={stats['frozen_params']:,} trainable={stats['trainable_params']:,})", flush=True)
        param_groups = build_optimizer_param_groups(model, lr, llrd=llrd, head_lr=head_lr_joint)
        opt = torch.optim.AdamW(param_groups)
    model.train()
    if encoded is None:
        encoded = _encode_items(tok, [r["record"] for r in rows])
    pad_mult = _pad_multiple(device)
    pad_id = tok.pad_token_id or 0
    losses = []
    step = 0
    epoch = 0

    pair_batcher = None
    enc_by_id = None
    if fold_twins and margin_weight > 0.0 and pairs_per_batch > 0:
        enc_by_id = {str(r["id"]): e for r, e in zip(rows, encoded)}
        if twin_encoded is None:
            twin_encoded = _encode_items(tok, [t["record"] for t in fold_twins])
        for t, te in zip(fold_twins, twin_encoded):
            enc_by_id[str(t["id"])] = te
        pair_batcher = contrastive_loss.StratifiedTwinPairBatcher(
            rows, fold_twins, seed=seed, pairs_per_batch=pairs_per_batch,
        )

    lengths = [len(it["input_ids"]) for it in encoded]
    sampler = LengthBucketBatchSampler(lengths, batch, seed=seed, shuffle=True, drop_last=False)
    while step < steps:
        sampler.set_epoch(epoch)
        if pair_batcher is not None:
            pair_batcher.set_epoch(epoch)
        for idx in sampler:
            if step >= steps:
                break
            idx = np.asarray(idx)
            batch_rows = [rows[i] for i in idx]
            enc = collate_encoded_batch([encoded[i] for i in idx], pad_token_id=pad_id,
                                        pad_to_multiple=pad_mult, max_len=MAX_LEN)
            enc = _move(enc, device)
            y = torch.tensor([r["y"] for r in batch_rows], dtype=torch.float32, device=device)
            kr = [r.get("assert_kill_rate", float("nan")) for r in batch_rows]
            kill = torch.tensor([float("nan") if k is None else float(k) for k in kr],
                                dtype=torch.float32, device=device)
            opt.zero_grad()
            bw = None
            if row_weights is not None:
                bw = torch.tensor([float(row_weights[i]) for i in idx], dtype=torch.float32, device=device)
            loss = dual_loss(model(**enc), y, kill, sample_weight=bw)
            if pair_batcher is not None:
                s_rows, w_rows = pair_batcher.next_pairs()
                if s_rows:
                    pair_items = []
                    for sr, wr in zip(s_rows, w_rows):
                        pair_items.append(enc_by_id[str(sr["id"])])
                        pair_items.append(enc_by_id[str(wr["id"])])
                    enc_pair = collate_encoded_batch(pair_items, pad_token_id=pad_id,
                                                     pad_to_multiple=pad_mult, max_len=MAX_LEN)
                    enc_pair = _move(enc_pair, device)
                    z_pair = model(**enc_pair)
                    loss = loss + float(margin_weight) * contrastive_loss.pairwise_margin_loss(
                        z_pair[1::2], z_pair[0::2], margin=1.0,
                    )
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            step += 1
            if log_every and ((step - 1) % log_every == 0 or step == steps):
                print(f"  step {step}/{steps} loss {loss:.4f}", flush=True)
            if mid_eval_step and mid_eval_fn is not None and step == mid_eval_step:
                mid_eval_fn(model)
                model.train()
        epoch += 1
    return losses


def load_pool_enriched(path):
    rows = hillclimb.load_pool(path)
    raw = [json.loads(line) for line in open(path) if line.strip()]
    if len(raw) != len(rows):
        raise SystemExit(f"pool row mismatch raw={len(raw)} loaded={len(rows)}")
    for row, source in zip(rows, raw):
        sac = dict(source.get("sac_counts") or {})
        stats = source.get("stats") or {}
        for key in ("S", "A", "C", "vb_valid", "ret_valid", "del_assert_kills", "assert_kill_rate"):
            if key not in sac and key in stats:
                sac[key] = stats[key]
        row["sac_counts"] = sac
        row["stats"] = stats
    return rows


def load_skipped(path, exclude_repos=()):
    if "holdout" in str(path).lower():
        raise SystemExit(f"refusing holdout path: {path}")
    rows = []
    with open(path) as f:
        lines = list(f)
    for line in lines:
        r = json.loads(line)
        rec = r.get("record") or r
        if not rec.get("repo_id") or rec["repo_id"] in exclude_repos:
            continue
        kr = r.get("assert_kill_rate")
        if kr is None:
            kr = (r.get("sac_counts") or {}).get("assert_kill_rate")
        if kr is None:
            kr = (r.get("stats") or {}).get("assert_kill_rate")
        if kr is None:
            continue
        kr = float(kr)
        if not (0.0 <= kr <= 1.0):
            continue
        rows.append({"id": str(r.get("id") or len(rows)), "record": rec, "kill_rate": kr})
    return rows


def stage_a_train(model, tok, rows, device, steps=100, batch=8, lr=3e-5, seed=0, encoded=None):
    """Pre-finetune sigmoid(logit) toward survival = 1 - assert_kill_rate on repo-disjoint skipped rows."""
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    if encoded is None:
        encoded = _encode_items(tok, [r["record"] for r in rows])
    lengths = [len(it["input_ids"]) for it in encoded]
    sampler = LengthBucketBatchSampler(lengths, batch, seed=seed, shuffle=True, drop_last=False)
    pad_mult = _pad_multiple(device)
    pad_id = tok.pad_token_id or 0
    losses = []
    step = 0
    epoch = 0
    while step < steps:
        sampler.set_epoch(epoch)
        for idx in sampler:
            if step >= steps:
                break
            idx = np.asarray(idx)
            batch_rows = [rows[i] for i in idx]
            enc = collate_encoded_batch([encoded[i] for i in idx], pad_token_id=pad_id,
                                        pad_to_multiple=pad_mult, max_len=MAX_LEN)
            enc = _move(enc, device)
            surv = torch.tensor([1.0 - r["kill_rate"] for r in batch_rows], dtype=torch.float32, device=device)
            opt.zero_grad()
            loss = F.smooth_l1_loss(torch.sigmoid(model(**enc).float()), surv)
            loss.backward()
            opt.step()
            losses.append(float(loss))
            step += 1
            if (step - 1) % max(1, steps // 5) == 0 or step == steps:
                print(f"  stageA step {step}/{steps} loss {float(loss):.4f}", flush=True)
        epoch += 1
    return losses


def margins_all(model, tok, records, device, batch=16, max_len=MAX_LEN, encoded=None):
    model.eval()
    if not records:
        return np.zeros(0, np.float32)
    if encoded is None:
        encoded = _encode_items(tok, records, max_len=max_len)
    lengths = [len(it["input_ids"]) for it in encoded]
    sampler = LengthBucketBatchSampler(lengths, batch, shuffle=False, drop_last=False)
    pad_mult = _pad_multiple(device)
    pad_id = tok.pad_token_id or 0
    out = np.zeros(len(records), np.float32)
    with torch.no_grad():
        for idx in sampler:
            idx = np.asarray(idx)
            enc = collate_encoded_batch([encoded[i] for i in idx], pad_token_id=pad_id,
                                        pad_to_multiple=pad_mult, max_len=max_len)
            enc = _move(enc, device)
            vals = model(**enc).detach().float().cpu().numpy().reshape(-1)
            out[idx] = vals
    return out


def fusion_fold_margins(rows, z_margin, y, fold, params=None, device="cpu", n_folds=5,
                        feature_set="v2_43", row_weight=None):
    from xgboost import XGBClassifier
    X = fusion_matrix(rows, z_margin, feature_set=feature_set)
    y = np.asarray(y, int)
    fold = np.asarray(fold, int)
    margins = np.zeros((n_folds, len(rows)), np.float32)
    oof = np.zeros(len(rows), np.float32)
    models = []
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        if not te.any() or tr.sum() == 0 or len(set(y[tr])) < 2:
            models.append(None)
            continue
        m = XGBClassifier(**{**XGB_DEFAULTS, "device": device, **(params or {})})
        if row_weight is not None:
            m.fit(X[tr], y[tr], sample_weight=np.asarray(row_weight)[tr])
        else:
            m.fit(X[tr], y[tr])
        p_all = np.clip(m.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        margins[k] = np.log(p_all / (1.0 - p_all)).astype(np.float32)
        oof[te] = (1.0 / (1.0 + np.exp(-margins[k][te].astype(np.float64)))).astype(np.float32)
        models.append(m)
    return margins, oof, models


def build_cpu_ensemble(backbone, state_dicts):
    device = torch.device("cpu")
    tok, bb, _ = load_backbone(backbone, device)
    hidden = bb.config.hidden_size
    models = []
    for sd in state_dicts:
        model = CrossStudent(copy.deepcopy(bb), hidden, torch.float32).to(device)
        model.load_state_dict({k: (v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu())
                               for k, v in sd.items()})
        model.eval()
        models.append(model)
    del bb
    return tok, models


def cpu_scorer(tok, models, fusion_models, feature_set="v2_43"):
    def score(records):
        probs = []
        for rec in records:
            enc = encode(tok, [rec])
            z = float(np.mean([float(margin_of(m, enc)[0]) for m in models]))
            X = fusion_matrix([{"record": rec}], np.array([z], np.float32), feature_set=feature_set)
            ps = [float(m.predict_proba(X)[:, 1][0]) for m in fusion_models if m is not None]
            probs.append(float(np.mean(ps)) if ps else 0.5)
        return np.asarray(probs, np.float32)
    return score


def report_block(name, rows, p, y, by_language=True):
    from sklearn.metrics import average_precision_score as ap
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    out = {"n": int(len(y)), "pos": int(y.sum()),
           "pr_auc": float(ap(y, p)) if 0 < y.sum() < len(y) else float("nan"),
           "p_at_r25": hillclimb.precision_at_recall(y, p, 0.25),
           "p_at_r50": hillclimb.precision_at_recall(y, p, 0.50),
           "wilson_lcb_top10": hillclimb.wilson_precision_top_fraction(y, p),
           "brier": float(np.mean((p - y) ** 2))}
    print(f"{name:22} n={out['n']} pos={out['pos']} PR-AUC={out['pr_auc']:.3f} P@R25={out['p_at_r25']:.3f} "
          f"P@R50={out['p_at_r50']:.3f} wilsonLCB@10%={out['wilson_lcb_top10']:.3f} Brier={out['brier']:.4f}", flush=True)
    out["by_language"] = {}
    if by_language:
        for lang in hillclimb.LANGUAGES:
            mask = np.array([r["language"] == lang for r in rows])
            if not mask.any() or y[mask].sum() == 0:
                continue
            out["by_language"][lang] = report_block(f"  {name}:{lang}", [r for r, m in zip(rows, mask) if m],
                                                    p[mask], y[mask], by_language=False)
    return out


def run_training(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} backbone={args.backbone} pool={args.pool}", flush=True)
    rows = load_pool_enriched(args.pool)
    climb, canary = hillclimb.partition(rows, canary_frac=args.canary_frac, seed=args.seed)
    climb_idx = np.where(climb)[0]
    canary_idx = np.where(canary)[0]
    climb_rows = [rows[i] for i in climb_idx]
    canary_repos = {rows[i]["repo_id"] for i in canary_idx}
    fold_climb = hillclimb.assign_folds(climb_rows, seed=args.seed)
    y_climb = np.array([r["y"] for r in climb_rows], int)
    row_weights = training_row_weights(climb_rows, repo_balanced_weight=args.repo_balanced_weight,
                                       downweight_vb_ret=args.downweight_vb_ret,
                                       lang_balanced_weight=args.lang_balanced_weight)
    if not (args.repo_balanced_weight or args.downweight_vb_ret or args.lang_balanced_weight):
        row_weights = None
    print(f"pool rows={len(rows)} climb={len(climb_rows)} canary={len(canary_idx)} "
          f"repos={len({r['repo_id'] for r in rows})} pos={int(y_climb.sum())}", flush=True)

    t0 = time.time()
    tok, bb, dtype = load_backbone(args.backbone, device)
    hidden = bb.config.hidden_size
    base = CrossStudent(bb, hidden, dtype).to(device)
    print(f"loaded backbone in {time.time() - t0:.1f}s hidden={hidden} dtype={dtype}", flush=True)

    stage_a_info = None
    if args.skipped:
        skipped = load_skipped(args.skipped, exclude_repos=canary_repos)
        print(f"stage A skipped usable={len(skipped)} excluded_canary_repos={len(canary_repos)}", flush=True)
        if skipped:
            t0 = time.time()
            losses = stage_a_train(base, tok, skipped, device, steps=args.stage_a_steps, batch=args.batch,
                                   lr=args.lr, seed=args.seed)
            stage_a_info = {"rows": len(skipped), "steps": args.stage_a_steps, "loss_first": losses[0],
                            "loss_last": losses[-1], "seconds": time.time() - t0}
            print(f"stage A done in {stage_a_info['seconds']:.1f}s loss {losses[0]:.4f}->{losses[-1]:.4f}", flush=True)

    records_all = [r["record"] for r in rows]
    t0 = time.time()
    encoded_all = _encode_items(tok, records_all)
    print(f"pre-tokenized {len(encoded_all)} rows in {time.time() - t0:.1f}s", flush=True)
    all_twins = []
    twin_enc_by_id = {}
    if args.contrastive_twins:
        all_twins = load_contrastive_twins(args.contrastive_twins)
        t0 = time.time()
        enc_tw = _encode_items(tok, [t["record"] for t in all_twins])
        twin_enc_by_id = {str(t["id"]): e for t, e in zip(all_twins, enc_tw)}
        print(f"pre-tokenized {len(all_twins)} contrastive twins in {time.time() - t0:.1f}s", flush=True)
    z_margins = np.zeros((5, len(rows)), np.float32)
    do_ep1 = bool(args.eval_epoch1 and args.epochs >= 2)
    z_margins_ep1 = np.zeros((5, len(rows)), np.float32) if do_ep1 else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    folds_dir = out / "folds"
    folds_dir.mkdir(exist_ok=True)
    fold_models, fold_seconds = [], []
    per_fold_train = max(1, int(math.ceil(len(climb_rows) * 4 / 5)))
    steps_full = args.steps or (args.epochs * max(1, math.ceil(per_fold_train / args.batch)))
    mid_step = (steps_full // args.epochs) if do_ep1 else 0
    for k in range(5):
        train_idx = np.where(fold_climb != k)[0]
        val_idx = np.where(fold_climb == k)[0]
        train_rows = [climb_rows[i] for i in train_idx]
        encoded_train = [encoded_all[climb_idx[j]] for j in train_idx]
        fold_twins = None
        fold_twin_enc = None
        if all_twins:
            val_repos = {climb_rows[i]["repo_id"] for i in val_idx} | canary_repos
            fold_twins = contrastive_loss.select_train_twins_for_fold(train_rows, all_twins, val_repos)
            if not fold_twins:
                raise RuntimeError(
                    f"fold {k}: 0/{len(all_twins)} contrastive twins matched train_rows — check parent_id alignment"
                )
            fold_twin_enc = [twin_enc_by_id[str(t["id"])] for t in fold_twins]
            from collections import Counter
            tw_langs = dict(sorted(Counter(
                str((t.get("record") or {}).get("language") or t.get("language") or "?") for t in fold_twins
            ).items()))
            print(f"fold {k}: selected {len(fold_twins)} leak-free contrastive twins {tw_langs}", flush=True)
        model = copy.deepcopy(base)
        t0 = time.time()
        if args.head_steps:
            train_steps(model, tok, train_rows, device, steps=args.head_steps, batch=args.batch,
                        lr=args.head_lr, head_only=True, seed=args.seed + k,
                        log_every=max(1, args.head_steps), encoded=encoded_train)
        score_idx = np.unique(np.concatenate([climb_idx[fold_climb == k], canary_idx]))
        score_recs = [records_all[i] for i in score_idx]
        score_enc = [encoded_all[i] for i in score_idx]

        def _mid_eval(m, _k=k, _sidx=score_idx, _srecs=score_recs, _senc=score_enc):
            vals1 = margins_all(m, tok, _srecs, device, batch=args.eval_batch, encoded=_senc)
            z_margins_ep1[_k, _sidx] = vals1
            if not args.no_save_models:
                torch.save({kk: (v.detach().to("cpu", dtype=torch.bfloat16) if v.is_floating_point()
                                 else v.detach().cpu()) for kk, v in m.state_dict().items()},
                           folds_dir / f"fold{_k}_ep1.pt")
            print(f"  fold {_k} epoch-1 snapshot saved (step {mid_step})", flush=True)

        tr_weights = row_weights[train_idx] if row_weights is not None else None
        losses = train_steps(model, tok, train_rows, device, steps=steps_full, batch=args.batch,
                             lr=args.lr, seed=args.seed + k, log_every=max(1, steps_full // 4),
                             row_weights=tr_weights, encoded=encoded_train,
                             freeze_bottom_layers=args.freeze_bottom_layers,
                             fold_twins=fold_twins, twin_encoded=fold_twin_enc,
                             margin_weight=args.margin_weight, pairs_per_batch=args.pairs_per_batch,
                             llrd=args.llrd, head_lr_joint=args.head_lr_joint,
                             mid_eval_step=mid_step, mid_eval_fn=_mid_eval if do_ep1 else None)
        vals = margins_all(model, tok, score_recs, device, batch=args.eval_batch, encoded=score_enc)
        z_margins[k, score_idx] = vals
        fold_models.append(model)
        model.cpu()
        torch.cuda.empty_cache()
        fold_seconds.append(time.time() - t0)
        print(f"fold {k}: train={len(train_rows)} steps={steps_full} loss {losses[0]:.4f}->{losses[-1]:.4f} "
              f"elapsed={fold_seconds[-1]:.1f}s", flush=True)

    z_oof = np.array([z_margins[fold_climb[j], climb_idx[j]] for j in range(len(climb_rows))], np.float32)
    w_climb = hillclimb.propensity_weights(climb_rows)
    if do_ep1:
        z_oof_ep1 = np.array([z_margins_ep1[fold_climb[j], climb_idx[j]] for j in range(len(climb_rows))], np.float32)
        (out / "oof_epoch1.json").write_text(json.dumps({
            "ids": [r["id"] for r in climb_rows], "y": y_climb.tolist(), "fold": fold_climb.tolist(),
            "sample_weight": w_climb.tolist(), "z_oof": z_oof_ep1.tolist()}))
        from sklearn.metrics import average_precision_score as _ap
        ep1_line = f"epoch1 standalone z_oof: unw={_ap(y_climb, z_oof_ep1):.4f} wt={_ap(y_climb, z_oof_ep1, sample_weight=w_climb):.4f}"
        ep1_langs = {}
        for _lang in hillclimb.LANGUAGES:
            _ml = np.array([r["language"] == _lang for r in climb_rows])
            if _ml.any() and y_climb[_ml].sum() > 0:
                ep1_langs[_lang] = (round(float(_ap(y_climb[_ml], z_oof_ep1[_ml])), 4),
                                    round(float(_ap(y_climb[_ml], z_oof_ep1[_ml], sample_weight=w_climb[_ml])), 4))
        print(f"{ep1_line} langs(u,w)={ep1_langs}", flush=True)
    fusion_params = {"max_depth": int(args.fusion_max_depth), "colsample_bytree": float(args.fusion_colsample)}
    f_margins, _, fusion_models = fusion_fold_margins(climb_rows, z_oof, y_climb, fold_climb,
                                                      params=fusion_params,
                                                      device=args.fusion_device, feature_set=args.feature_set,
                                                      row_weight=row_weights)
    pi_mined = float(y_climb.mean()) if len(y_climb) else 0.0
    pi_mined_weighted = calibrate.weighted_prevalence(y_climb, w_climb)
    rc_mask = np.array([r.get("slice") == "random_control" for r in climb_rows], bool)
    pi_rc = float(y_climb[rc_mask].mean()) if rc_mask.any() else None
    prior_delta = calibrate.bayes_prior_shift(pi_mined_weighted, pi_rc)
    oof_p, ens_p, cals = calibrate.calibrate_ensemble(
        f_margins, y_climb, fold_climb, method=args.calibration, sample_weight=w_climb, pi_nat=None,
    )
    rc_check = calibrate.random_control_check(y_climb, oof_p, climb_rows, tol=0.015)
    if args.calibration == "platt" and not rc_check["pass"]:
        raise AssertionError(f"random_control calibration check failed: {rc_check}")
    rc_by_lang = calibrate.random_control_by_language(y_climb, oof_p, climb_rows, tol=0.015)
    tail_check = calibrate.reliability_tail(y_climb, oof_p, threshold=0.70)
    thresholds = calibrate.thresholds_for_oof({"p": oof_p, "y": y_climb, "fold": fold_climb,
                                               "sample_weight": w_climb})
    thresholds.update({
        "pi_mined": pi_mined, "pi_mined_weighted": pi_mined_weighted, "pi_random_control": pi_rc,
        "prior_shift_bayes_intercept": prior_delta,
        "prior_shift_applied": False,
        "prior_shift_diagnostic_only": True,
        "random_control_check": rc_check,
        "random_control_mean_p": rc_check["mean_p"],
        "random_control_gap": rc_check["gap"],
        "pi_random_control_by_language": rc_by_lang,
        "tail_gt_070": tail_check,
        "sample_weighted_platt": bool(args.calibration == "platt"),
        "feature_set": args.feature_set,
        "repo_balanced_weight": bool(args.repo_balanced_weight),
        "downweight_vb_ret": bool(args.downweight_vb_ret),
    })
    metrics = report_block("climb_oof", climb_rows, oof_p, y_climb)
    print(f"thresholds: tau_block={thresholds['tau_block']} tau_audit={thresholds['tau_audit']}", flush=True)

    p_full = np.zeros(len(rows), np.float32)
    p_full[climb_idx] = oof_p
    if len(canary_idx):
        z_can = z_margins[:, canary_idx].mean(0)
        X_can = fusion_matrix([rows[i] for i in canary_idx], z_can, feature_set=args.feature_set)
        preds = [m.predict_proba(X_can)[:, 1] for m in fusion_models if m is not None]
        p_full[canary_idx] = np.mean(preds, axis=0) if preds else 0.0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    folds_dir = out / "folds"
    folds_dir.mkdir(exist_ok=True)
    for k, model in enumerate(fold_models):
        if not args.no_save_models:
            torch.save({kk: (v.detach().to("cpu", dtype=torch.bfloat16) if v.is_floating_point()
                             else v.detach().cpu()) for kk, v in model.state_dict().items()},
                       folds_dir / f"fold{k}.pt")
        (folds_dir / f"fold{k}.json").write_text(json.dumps({
            "fold": k, "train_rows": int((fold_climb != k).sum()), "steps": steps_full,
            "seconds": fold_seconds[k], "margin_mean": float(z_margins[k].mean()),
            "margin_std": float(z_margins[k].std())}))
    fusion_dir = out / "fusion"
    fusion_dir.mkdir(exist_ok=True)
    for k, fm in enumerate(fusion_models):
        if fm is not None:
            fm.save_model(str(fusion_dir / f"fusion{k}.json"))

    probe = [r["record"] for r in climb_rows[:max(2, min(args.latency_n, len(climb_rows)))]]
    cpu_tok, cpu_models = build_cpu_ensemble(args.backbone, [m.state_dict() for m in fold_models])
    scorer = cpu_scorer(cpu_tok, cpu_models, fusion_models, feature_set=args.feature_set)
    g4 = hillclimb.verify_scorer(scorer, rows, bench_n=args.latency_n)
    del cpu_models
    print(f"cpu gate4={g4}", flush=True)

    gate_result = None
    if args.incumbent:
        inc = json.load(open(args.incumbent))
        inc_p = np.asarray(inc["p"], float)
        if len(inc_p) != len(rows):
            raise SystemExit(f"incumbent p length {len(inc_p)} != pool rows {len(rows)}")
        incumbent = {"p": inc_p[climb_idx]}
        candidate = {"p": p_full[climb_idx]}
        gate_result = hillclimb.evaluate_gates(climb_rows, incumbent, candidate, B=args.bootstrap, gate4=None)
        print("gates:", json.dumps(gate_result["gates"]), "delta_pr_auc=%.4f p_one_sided=%.4f" % (
            gate_result["detail"]["delta_pr_auc"], gate_result["detail"]["p_one_sided"]), flush=True)

    peak_vram_gb = (torch.cuda.max_memory_allocated() / 2 ** 30) if device.type == "cuda" else 0.0
    meta = {"backbone": args.backbone, "hidden": hidden, "pool": str(args.pool), "rows": len(rows),
            "climb_rows": len(climb_rows), "canary_rows": len(canary_idx), "epochs": args.epochs,
            "steps": steps_full, "head_steps": args.head_steps, "lr": args.lr, "batch": args.batch,
            "seed": args.seed, "canary_frac": args.canary_frac, "calibration": args.calibration,
            "fold_seconds": fold_seconds, "stage_a": stage_a_info, "metrics": metrics,
            "thresholds": thresholds, "calibration_diagnostics": {
                "method": args.calibration, "sample_weighted_platt": args.calibration == "platt",
                "pi_mined": pi_mined, "pi_mined_weighted": pi_mined_weighted, "pi_random_control": pi_rc, "pi_nat": pi_rc,
                "prior_shift_bayes_intercept": prior_delta,
                "prior_shift_applied": False,
                "prior_shift_diagnostic_only": True,
                "random_control_check": rc_check,
                "pi_random_control_by_language": rc_by_lang,
                "tail_gt_070": tail_check,
                "tier": thresholds.get("tier"), "tau_block": thresholds.get("tau_block"),
                "tau_audit": thresholds.get("tau_audit"),
                "weighted_precision": thresholds.get("weighted_precision"),
                "weighted_wilson_lcb": thresholds.get("weighted_wilson_lcb"),
                "n_eff": thresholds.get("n_eff"),
            }, "gate4": g4, "peak_vram_gb": float(peak_vram_gb),
            "gates": gate_result, "pool_ids": [r["id"] for r in rows],
            "feature_set": args.feature_set,
            "pair_order": "assertion_first", "test_cap": 768,
            "features": v2_features.feature_names_for(args.feature_set),
            "freeze_bottom_layers": int(args.freeze_bottom_layers),
            "llrd": float(args.llrd),
            "head_lr_joint": float(args.head_lr_joint),
            "lang_balanced_weight": bool(args.lang_balanced_weight),
            "eval_epoch1": bool(do_ep1),
            "fusion_max_depth": int(args.fusion_max_depth),
            "fusion_colsample": float(args.fusion_colsample),
            "contrastive_twins": str(args.contrastive_twins) if args.contrastive_twins else None,
            "margin_weight": float(args.margin_weight) if args.contrastive_twins else 0.0,
            "pairs_per_batch": int(args.pairs_per_batch) if args.contrastive_twins else 0,
            "repo_balanced_weight": bool(args.repo_balanced_weight),
            "downweight_vb_ret": bool(args.downweight_vb_ret),
            "training_weight_sum": float(row_weights.sum()) if row_weights is not None else float(len(climb_rows)),
            "downweighted_rows": int(sum(1 for r in climb_rows if args.downweight_vb_ret and
                int((r.get("sac_counts") or {}).get("vb_valid", 0) or 0) == 1 and
                int((r.get("sac_counts") or {}).get("ret_valid", 0) or 0) == 0))}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "oof.json").write_text(json.dumps({
        "ids": [r["id"] for r in climb_rows], "p": oof_p.tolist(), "y": y_climb.tolist(),
        "fold": fold_climb.tolist(), "margins": [m.tolist() for m in f_margins], "method": args.calibration,
        "sample_weight": w_climb.tolist(), "pi_mined": pi_mined, "pi_random_control": pi_rc,
        "prior_shift_bayes_intercept": prior_delta, "feature_set": args.feature_set,
        "z_oof": z_oof.tolist()}))
    (out / "score.json").write_text(json.dumps({"p": p_full.tolist()}))
    print(f"saved -> {out}", flush=True)
    return meta


def smoke(backbone):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    tok, bb, dtype = load_backbone(backbone, device)
    hidden = bb.config.hidden_size
    print(f"{backbone}: loaded {time.time() - t0:.1f}s on {device} hidden={hidden} dtype={dtype}", flush=True)
    real = [json.loads(l) for l in open(HERE.parent / "r2_rows.jsonl")][:100]
    rng = np.random.default_rng(1)
    rows = []
    for i, r in enumerate(real):
        rows.append({"id": r["id"], "record": r["record"], "y": int(i % 5 == 0),
                     "assert_kill_rate": float(rng.random()) if i % 3 == 0 else None})
    m = CrossStudent(bb, hidden, dtype).to(device)
    t0 = time.time()
    losses = train_steps(m, tok, rows, device, steps=2, batch=8, lr=3e-4, head_only=True, log_every=1)
    el = time.time() - t0
    assert all(math.isfinite(v) for v in losses)
    enc = encode(tok, [r["record"] for r in rows[:16]])
    margins = margin_of(m, {k: v.to(device) for k, v in enc.items()})
    assert margins.shape == (16,) and np.isfinite(margins).all()
    fus = fusion_matrix(rows[:16], margins)
    assert fus.shape == (16, 1 + len(v2_features.FEATURE_NAMES))
    all_enc = {k: v.to(device) for k, v in encode(tok, [r["record"] for r in rows]).items()}
    z_all = margin_of(m, all_enc)
    y_all = np.array([r["y"] for r in rows])
    folds = np.arange(len(rows)) % 5
    p_oof = fusion_oof(rows, z_all, y_all, folds, params=dict(n_estimators=20))
    assert p_oof.shape == (len(rows),) and np.isfinite(p_oof).all()
    print(f"{backbone}: smoke ok 2 steps in {el:.1f}s losses={[round(v, 4) for v in losses]} fusion={fus.shape} "
          f"fusion_oof mean={p_oof.mean():.3f}", flush=True)
    out = {"backbone": backbone, "hidden": hidden, "fusion_dim": int(fus.shape[1]), "margins": margins.tolist(),
           "fusion_oof_mean": float(p_oof.mean())}
    (Path(tempfile.gettempdir()) / f"cross_smoke_{backbone}.json").write_text(json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=sorted(MODELS), default="gte")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pool")
    ap.add_argument("--skipped")
    ap.add_argument("--out", default="v2_cross_out")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=0, help="full-train steps per fold; 0 = epochs * train_rows/batch")
    ap.add_argument("--head-steps", type=int, default=20)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage-a-steps", type=int, default=100)
    ap.add_argument("--canary-frac", type=float, default=0.2)
    ap.add_argument("--calibration", choices=("platt", "isotonic"), default="platt")
    ap.add_argument("--fusion-device", default="cpu")
    ap.add_argument("--fusion-max-depth", type=int, default=5)
    ap.add_argument("--fusion-colsample", type=float, default=0.5)
    ap.add_argument("--feature-set", choices=("v2_43", "v21_clean", "v22_clean"), default="v2_43")
    ap.add_argument("--freeze-bottom-layers", type=int, default=0)
    ap.add_argument("--llrd", type=float, default=1.0)
    ap.add_argument("--head-lr-joint", type=float, default=1e-4)
    ap.add_argument("--lang-balanced-weight", action="store_true")
    ap.add_argument("--eval-epoch1", action="store_true")
    ap.add_argument("--contrastive-twins", default=None)
    ap.add_argument("--margin-weight", type=float, default=0.2)
    ap.add_argument("--pairs-per-batch", type=int, default=1)
    ap.add_argument("--repo-balanced-weight", action="store_true")
    ap.add_argument("--downweight-vb-ret", action="store_true")
    ap.add_argument("--latency-n", type=int, default=8)
    ap.add_argument("--incumbent")
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--no-save-models", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke(args.backbone)
        return
    if not args.pool:
        raise SystemExit("--pool required unless --smoke")
    run_training(args)


if __name__ == "__main__":
    main()
