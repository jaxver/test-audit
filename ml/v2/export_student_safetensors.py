#!/usr/bin/env python3
"""Export a distilled cross-encoder student bundle to safetensors + compact fusion JSON."""
import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import hillclimb  # noqa: E402
import v2_features  # noqa: E402
from backbones.nomic_bert_fast import NomicBertConfig, NomicBertModel  # noqa: E402

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

EXPECTED_LAYERS = 12
EXPECTED_TENSOR_COUNT = 114
LANGUAGES = ("python", "csharp", "typescript", "rust")
MAX_LEN = 2048
TEST_CAP = 768
DEFAULT_CASCADE_CONFIG = REPO_ROOT / "models" / "v221_cascade_config.json"


def expected_tensor_keys(n_layers=EXPECTED_LAYERS):
    keys = {
        "backbone.embeddings.word_embeddings.weight",
        "backbone.embeddings.token_type_embeddings.weight",
        "backbone.emb_ln.weight",
        "backbone.emb_ln.bias",
        "head.weight",
        "head.bias",
    }
    for i in range(n_layers):
        p = f"backbone.encoder.layers.{i}"
        keys.update({
            f"{p}.attn.Wqkv.weight",
            f"{p}.attn.out_proj.weight",
            f"{p}.mlp.fc11.weight",
            f"{p}.mlp.fc12.weight",
            f"{p}.mlp.fc2.weight",
            f"{p}.norm1.weight",
            f"{p}.norm1.bias",
            f"{p}.norm2.weight",
            f"{p}.norm2.bias",
        })
    return keys


def parse_base_score(raw):
    return float(str(raw).strip().strip("[]").strip())


def threshold_value(v):
    if isinstance(v, dict):
        v = v.get("threshold")
    return None if v is None else float(v)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_hf_snapshot(explicit):
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            raise SystemExit(f"HF snapshot directory not found: {p}")
        return p
    hub = os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
    matches = sorted(glob.glob(f"{hub}/models--nomic-ai--CodeRankEmbed/snapshots/*"))
    for m in matches:
        p = Path(m)
        if p.is_dir() and (p / "tokenizer.json").is_file():
            return p
    raise SystemExit("could not resolve CodeRankEmbed snapshot under HF hub cache; pass --hf-snapshot")


def _to_f32(val):
    return struct.unpack("f", struct.pack("f", float(val)))[0]


def _sigmoid(x):
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def eval_compact_margin(model_entry, x_row):
    bs = float(model_entry["base_score"])
    total = math.log(bs / (1.0 - bs))
    x_f32 = [_to_f32(v) for v in x_row]
    for tr in model_entry["trees"]:
        left = tr["left_children"]
        right = tr["right_children"]
        s_idx = tr["split_indices"]
        s_cond = tr["split_conditions"]
        d_left = tr["default_left"]
        node = 0
        while left[node] != -1:
            val = x_f32[s_idx[node]]
            if math.isnan(val):
                go_left = d_left[node] != 0
            else:
                go_left = val < _to_f32(s_cond[node])
            node = left[node] if go_left else right[node]
        total += float(s_cond[node])
    return total


def eval_fusion_calibrated(bundle, x_row, language):
    b_lang = float((bundle.get("per_language_offsets") or {}).get(str(language), 0.0))
    total = 0.0
    for m, cal in zip(bundle["models"], bundle["calibrators"]):
        margin = eval_compact_margin(m, x_row)
        total += _sigmoid(float(cal["coef"]) * margin + float(cal["intercept"]) + b_lang)
    return total / len(bundle["calibrators"])


def tier_for(bundle, language, p):
    lang_map = (bundle.get("tau_by_language") or {}).get(str(language)) or {}
    tau_block = lang_map.get("tau_block")
    if tau_block is None:
        tau_block = bundle.get("tau_block")
    tau_audit = lang_map.get("tau_audit")
    if tau_audit is None:
        tau_audit = bundle.get("tau_audit")
    if tau_block is not None and p >= float(tau_block):
        return "block"
    if tau_audit is not None and p >= float(tau_audit):
        return "audit"
    return "ok"


def export_student_weights(student_pt, out_path, dtype_name):
    state = torch.load(student_pt, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise SystemExit(f"expected state dict in {student_pt}, got {type(state)}")
    expected = expected_tensor_keys(EXPECTED_LAYERS)
    actual = set(state.keys())
    if len(state) != EXPECTED_TENSOR_COUNT or actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise SystemExit(
            f"unexpected student state dict: count={len(state)} (expected {EXPECTED_TENSOR_COUNT}) "
            f"missing={missing[:5]} extra={extra[:5]}"
        )
    target_dtype = DTYPE_MAP[dtype_name]
    out_state = {}
    for k, v in state.items():
        if not torch.is_tensor(v):
            raise SystemExit(f"non-tensor entry for key {k}")
        out_state[k] = (v.to(dtype=target_dtype) if v.is_floating_point() else v).contiguous()
    save_file(out_state, str(out_path))
    return len(out_state)


def build_model_config(dtype_name):
    return {
        "vocab_size": 30528,
        "n_embd": 768,
        "n_head": 12,
        "n_layer": EXPECTED_LAYERS,
        "n_inner": 3072,
        "type_vocab_size": 2,
        "layer_norm_epsilon": 1e-12,
        "rotary_emb_base": 1000.0,
        "max_len": MAX_LEN,
        "test_cap": TEST_CAP,
        "pair_order": "assertion_first",
        "dtype": dtype_name,
    }


def build_fusion_compact(fusion_path, cal_path, cascade_path):
    raw_fusion = json.loads(fusion_path.read_text())
    learner = raw_fusion["learner"]
    base_score = parse_base_score(learner["learner_model_param"]["base_score"])
    if not (0.0 < base_score < 1.0):
        raise SystemExit(f"invalid base_score: {base_score}")
    trees = []
    for tr in learner["gradient_booster"]["model"]["trees"]:
        trees.append({
            "left_children": [int(x) for x in tr["left_children"]],
            "right_children": [int(x) for x in tr["right_children"]],
            "split_indices": [int(x) for x in tr["split_indices"]],
            "split_conditions": [float(x) for x in tr["split_conditions"]],
            "default_left": [int(x) for x in tr["default_left"]],
            "base_weights": [float(x) for x in tr["base_weights"]],
            "sum_hessian": [float(x) for x in tr["sum_hessian"]],
        })
    feature_names = ["z_student"] + list(v2_features.V22_CLEAN_FEATURE_NAMES)
    if len(feature_names) != 44:
        raise SystemExit(f"expected 44 fusion feature_names, got {len(feature_names)}")
    num_feat = int(learner["learner_model_param"]["num_feature"])
    if num_feat != len(feature_names):
        raise SystemExit(f"fusion.json num_feature={num_feat} != {len(feature_names)}")

    cal = json.loads(cal_path.read_text())
    cal_core = cal.get("calibrator") or cal
    kind = cal_core.get("kind") or cal.get("method")
    if kind != "platt":
        raise SystemExit(f"unsupported calibrator kind: {kind}")
    calibrators = [{
        "kind": "platt",
        "coef": float(cal_core.get("coef", cal_core.get("platt_coef"))),
        "intercept": float(cal_core.get("intercept", cal_core.get("platt_intercept"))),
    }]

    raw_offsets = cal.get("per_language_offsets") or {}
    offsets = {
        str(k): float(v)
        for k, v in raw_offsets.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }

    thresholds = cal.get("thresholds") or {}
    tau_block = threshold_value(cal.get("tau_block", thresholds.get("tau_block")))
    tau_audit = threshold_value(cal.get("tau_audit", thresholds.get("tau_audit")))

    tau_by_language = {}
    if isinstance(cal.get("tau_by_language"), dict):
        for lang, entry in cal["tau_by_language"].items():
            if isinstance(entry, dict):
                tau_by_language[str(lang)] = {
                    "tau_block": threshold_value(entry.get("tau_block")),
                    "tau_audit": threshold_value(entry.get("tau_audit")),
                }

    cascade = json.loads(cascade_path.read_text()) if cascade_path and cascade_path.is_file() else {}
    tau_route_audit = cascade.get("tau_route_audit")
    tau_route_block = cascade.get("tau_route_block")
    if tau_route_audit is not None:
        tau_route_audit = float(tau_route_audit)
    if tau_route_block is not None:
        tau_route_block = float(tau_route_block)

    return {
        "schema_version": 2,
        "kind": "student_fusion",
        "feature_names": feature_names,
        "calibrators": calibrators,
        "per_language_offsets": offsets,
        "tau_block": tau_block,
        "tau_audit": tau_audit,
        "tau_by_language": tau_by_language,
        "tau_route_audit": tau_route_audit,
        "tau_route_block": tau_route_block,
        "models": [{"base_score": base_score, "trees": trees}],
    }


def _cap_head_tail(tok, text, cap=TEST_CAP):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= cap:
        return text
    half = cap // 2
    head = tok.decode(ids[:half], skip_special_tokens=False)
    tail = tok.decode(ids[-half:], skip_special_tokens=False)
    return head + "\n...\n" + tail


def _select_parity_rows(tok, climb_rows, per_lang=8):
    selected = []
    for lang in LANGUAGES:
        candidates = []
        for r in climb_rows:
            if str(r.get("language", "")) != lang:
                continue
            rec = r["record"]
            raw_first, second = v2_features.pair_texts_assertion_first(rec)
            first = _cap_head_tail(tok, raw_first, cap=TEST_CAP)
            enc = tok(first, second, truncation="only_second", max_length=MAX_LEN)
            ids = [int(x) for x in enc["input_ids"]]
            types = [int(x) for x in enc["token_type_ids"]]
            candidates.append({
                "id": str(r["id"]),
                "language": lang,
                "token_len": len(ids),
                "record": rec,
                "first": raw_first,
                "first_capped": first,
                "second": second,
                "input_ids": ids,
                "token_type_ids": types,
            })
        in_range = [c for c in candidates if 128 <= c["token_len"] <= MAX_LEN]
        pool = in_range if len(in_range) >= per_lang else candidates
        if len(pool) < per_lang:
            raise SystemExit(f"insufficient climb_cv rows for {lang}: {len(pool)} < {per_lang}")
        pool.sort(key=lambda c: (c["token_len"], c["id"]))
        idxs = np.linspace(0, len(pool) - 1, per_lang)
        chosen = []
        used = set()
        for fidx in idxs:
            j = int(round(float(fidx)))
            while j in used and j + 1 < len(pool):
                j += 1
            while j in used and j - 1 >= 0:
                j -= 1
            used.add(j)
            chosen.append(pool[j])
        selected.extend(chosen)
    return selected


def _score_student(student_pt, model_cfg, items, dtype, device):
    cfg = NomicBertConfig(
        vocab_size=model_cfg["vocab_size"],
        n_embd=model_cfg["n_embd"],
        n_head=model_cfg["n_head"],
        n_layer=model_cfg["n_layer"],
        n_inner=model_cfg["n_inner"],
        type_vocab_size=model_cfg["type_vocab_size"],
        layer_norm_epsilon=model_cfg["layer_norm_epsilon"],
        rotary_emb_base=model_cfg["rotary_emb_base"],
        max_trained_positions=model_cfg["max_len"],
    )
    backbone = NomicBertModel(cfg)
    head = torch.nn.Linear(cfg.n_embd, 1)
    state = torch.load(student_pt, map_location="cpu", weights_only=True)
    bb_state = {k[len("backbone."):]: v.to(dtype=dtype) for k, v in state.items() if k.startswith("backbone.")}
    backbone.load_state_dict(bb_state, strict=True)
    head.load_state_dict({
        "weight": state["head.weight"].to(dtype=dtype),
        "bias": state["head.bias"].to(dtype=dtype),
    }, strict=True)
    backbone = backbone.to(device=device, dtype=dtype).eval()
    head = head.to(device=device, dtype=dtype).eval()

    scores = []
    with torch.inference_mode():
        for it in items:
            ids = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
            types = torch.tensor([it["token_type_ids"]], dtype=torch.long, device=device)
            out = backbone(input_ids=ids, token_type_ids=types, attention_mask=None)
            cls_h = out.last_hidden_state[:, 0].to(dtype=head.weight.dtype)
            z = head(cls_h).squeeze(-1).float().item()
            scores.append(float(z))
    return scores


def run_parity(args, model_cfg, fusion_bundle, hf_snap):
    from transformers import AutoTokenizer
    from xgboost import XGBClassifier

    pool_path = Path(args.parity_pool)
    out_path = Path(args.parity_out)
    rows = hillclimb.load_pool(str(pool_path))
    climb, canary = hillclimb.partition(rows, canary_frac=0.2, seed=0)
    climb_rows = [r for r, keep in zip(rows, climb) if keep]
    canary_repos = {r["repo_id"] for r, is_c in zip(rows, canary) if is_c}
    climb_repos = {r["repo_id"] for r in climb_rows}
    if canary_repos & climb_repos:
        raise SystemExit("repo leak detected between climb_cv and canary_dev")

    tok = AutoTokenizer.from_pretrained(str(hf_snap), trust_remote_code=False)
    items = _select_parity_rows(tok, climb_rows, per_lang=8)

    student_pt = Path(args.distilled_dir) / "student.pt"
    z_fp32 = _score_student(student_pt, model_cfg, items, torch.float32, torch.device("cpu"))
    if torch.cuda.is_available():
        z_fp16 = _score_student(student_pt, model_cfg, items, torch.float16, torch.device("cuda"))
    else:
        z_fp16 = _score_student(student_pt, model_cfg, items, torch.float16, torch.device("cpu"))

    xgb_model = XGBClassifier()
    xgb_model.load_model(str(Path(args.distilled_dir) / "fusion.json"))

    X = np.array([
        [zf] + v2_features.v22_clean_vector(it["record"]).tolist()
        for zf, it in zip(z_fp32, items)
    ], dtype=np.float32)
    xgb_probs = xgb_model.predict_proba(X)[:, 1].astype(np.float64)

    compact_probs = np.array([
        _sigmoid(eval_compact_margin(fusion_bundle["models"][0], X[i]))
        for i in range(len(items))
    ], dtype=np.float64)
    tree_max_diff = float(np.max(np.abs(xgb_probs - compact_probs)))
    if tree_max_diff >= 1e-6:
        raise SystemExit(f"compact tree parity failed: max_abs_diff={tree_max_diff:.3e} >= 1e-6")

    fp_max_diff = float(np.max(np.abs(np.array(z_fp32) - np.array(z_fp16))))
    fp_mean_diff = float(np.mean(np.abs(np.array(z_fp32) - np.array(z_fp16))))

    parity_entries = []
    for i, it in enumerate(items):
        p_cal = eval_fusion_calibrated(fusion_bundle, X[i], it["language"])
        entry = {
            "id": it["id"],
            "language": it["language"],
            "token_len": it["token_len"],
            "record": it["record"],
            "first": it["first"],
            "second": it["second"],
            "input_ids": it["input_ids"],
            "token_type_ids": it["token_type_ids"],
            "z_student_fp32": float(z_fp32[i]),
            "z_student_fp16": float(z_fp16[i]),
            "p_fusion_calibrated": float(p_cal),
            "tier": tier_for(fusion_bundle, it["language"], p_cal),
        }
        parity_entries.append(entry)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(parity_entries, indent=2))
    return {
        "rows": len(parity_entries),
        "compact_vs_xgb_max_diff": tree_max_diff,
        "fp32_vs_fp16_max_diff": fp_max_diff,
        "fp32_vs_fp16_mean_diff": fp_mean_diff,
        "token_len_min": min(e["token_len"] for e in parity_entries),
        "token_len_max": max(e["token_len"] for e in parity_entries),
        "parity_out": str(out_path),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--distilled-dir", required=True)
    ap.add_argument("--hf-snapshot", default=None)
    ap.add_argument("--cascade-config", default=str(DEFAULT_CASCADE_CONFIG))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="fp16")
    ap.add_argument("--version", default="v2.2.1")
    ap.add_argument("--parity-pool", default=None)
    ap.add_argument("--parity-out", default=None)
    args = ap.parse_args()

    ddir = Path(args.distilled_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_snap = resolve_hf_snapshot(args.hf_snapshot)

    student_out = out_dir / "student.safetensors"
    tensor_count = export_student_weights(ddir / "student.pt", student_out, args.dtype)

    model_cfg = build_model_config(args.dtype)
    config_out = out_dir / "config.json"
    config_out.write_text(json.dumps(model_cfg, indent=2) + "\n")

    cascade_path = Path(args.cascade_config) if args.cascade_config else None
    fusion_bundle = build_fusion_compact(ddir / "fusion.json", ddir / "calibration.json", cascade_path)
    fusion_out = out_dir / "fusion_compact.json"
    fusion_out.write_text(json.dumps(fusion_bundle, separators=(",", ":")))

    tok_out = out_dir / "tokenizer.json"
    shutil.copyfile(hf_snap / "tokenizer.json", tok_out)

    manifest_files = {}
    for p in (student_out, fusion_out, tok_out, config_out):
        manifest_files[p.name] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }
    manifest = {
        "version": args.version,
        "license": "MIT",
        "dtype": args.dtype,
        "tensor_count": tensor_count,
        "files": manifest_files,
    }
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n")

    summary = {
        "out_dir": str(out_dir),
        "version": args.version,
        "dtype": args.dtype,
        "tensor_count": tensor_count,
        "trees": len(fusion_bundle["models"][0]["trees"]),
        "files": manifest_files,
    }
    if args.parity_pool and args.parity_out:
        summary["parity"] = run_parity(args, model_cfg, fusion_bundle, hf_snap)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
