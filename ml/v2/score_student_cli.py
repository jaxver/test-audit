#!/usr/bin/env python3
"""Lightweight JSON-in/JSON-out CLI scorer for the distilled student bundle.

Reads a JSON array of DumpRecords from stdin (or --input PATH) and writes a JSON
array of scored findings to stdout (or --output PATH). Uses a pure-stdlib compact
tree evaluator (no sklearn or xgboost required).
"""
import argparse
import json
import math
import struct
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import v2_features  # noqa: E402
from backbones.nomic_bert_fast import NomicBertConfig, NomicBertModel  # noqa: E402


def _to_f32(val):
    return struct.unpack("f", struct.pack("f", float(val)))[0]


def _sigmoid(x):
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _eval_margin(model_entry, x_f32):
    bs = float(model_entry["base_score"])
    total = math.log(bs / (1.0 - bs))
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


def _score_fusion(bundle, z_student, rec):
    feat_dict = v2_features.v22_clean_feature_dict(rec)
    feat_dict["z_student"] = float(z_student)
    x_f32 = [_to_f32(feat_dict[name]) for name in bundle["feature_names"]]
    lang = str(rec.get("language", ""))
    b_lang = float((bundle.get("per_language_offsets") or {}).get(lang, 0.0))
    total = 0.0
    for m, cal in zip(bundle["models"], bundle["calibrators"]):
        margin = _eval_margin(m, x_f32)
        total += _sigmoid(float(cal["coef"]) * margin + float(cal["intercept"]) + b_lang)
    return total / len(bundle["calibrators"])


def _tier_for(bundle, language, p):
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


def _cap_head_tail(tok, text, cap):
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) <= cap:
        return text
    half = cap // 2
    head = tok.decode(ids[:half], skip_special_tokens=False)
    tail = tok.decode(ids[-half:], skip_special_tokens=False)
    return head + "\n...\n" + tail


def _load_model(model_dir, cfg, device):
    ncfg = NomicBertConfig(
        vocab_size=int(cfg["vocab_size"]),
        n_embd=int(cfg["n_embd"]),
        n_head=int(cfg["n_head"]),
        n_layer=int(cfg["n_layer"]),
        n_inner=int(cfg["n_inner"]),
        type_vocab_size=int(cfg.get("type_vocab_size", 2)),
        layer_norm_epsilon=float(cfg.get("layer_norm_epsilon", 1e-12)),
        rotary_emb_base=float(cfg.get("rotary_emb_base", 1000.0)),
        max_trained_positions=int(cfg.get("max_len", 2048)),
    )
    sf_path = model_dir / "student.safetensors"
    pt_path = model_dir / "student.pt"
    if sf_path.is_file():
        state = load_file(str(sf_path), device="cpu")
    elif pt_path.is_file():
        state = torch.load(pt_path, map_location="cpu", weights_only=True)
    else:
        raise SystemExit(f"neither student.safetensors nor student.pt found in {model_dir}")

    backbone = NomicBertModel(ncfg)
    head = torch.nn.Linear(ncfg.n_embd, 1)
    bb_state = {
        k[len("backbone."):]: v.float() if v.is_floating_point() else v
        for k, v in state.items()
        if k.startswith("backbone.")
    }
    backbone.load_state_dict(bb_state, strict=True)
    head.load_state_dict({
        "weight": state["head.weight"].float(),
        "bias": state["head.bias"].float(),
    }, strict=True)
    backbone = backbone.to(device=device, dtype=torch.float32).eval()
    head = head.to(device=device, dtype=torch.float32).eval()
    return backbone, head


def _load_tokenizer(model_dir, max_len):
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=max_len, strategy="only_second")
    return tok


def score_records(model_dir, records):
    if not records:
        return []
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    fusion = json.loads((model_dir / "fusion_compact.json").read_text())
    max_len = int(cfg.get("max_len", 2048))
    test_cap = int(cfg.get("test_cap", 768))

    tok = _load_tokenizer(model_dir, max_len)
    device = torch.device("cpu")
    backbone, head = _load_model(model_dir, cfg, device)

    results = []
    with torch.inference_mode():
        for rec in records:
            raw_first, second = v2_features.pair_texts_assertion_first(rec)
            first = _cap_head_tail(tok, raw_first, cap=test_cap)
            enc = tok.encode(first, second)
            ids = torch.tensor([enc.ids], dtype=torch.long, device=device)
            types = torch.tensor([enc.type_ids], dtype=torch.long, device=device)
            out = backbone(input_ids=ids, token_type_ids=types, attention_mask=None)
            z = head(out.last_hidden_state[:, 0]).squeeze(-1).float().item()
            prob = _score_fusion(fusion, z, rec)
            lang = str(rec.get("language", ""))
            results.append({
                "file_path": str(rec.get("file_path", "")),
                "test_id": str(rec.get("test_id", "")),
                "defect_probability": float(prob),
                "category": "model-audit",
                "tier": _tier_for(fusion, lang, prob),
            })
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", default=None, help="Path to JSON array of DumpRecords (default: stdin)")
    ap.add_argument("--output", default=None, help="Path to write JSON results (default: stdout)")
    args = ap.parse_args()

    raw = Path(args.input).read_text() if args.input else sys.stdin.read()
    records = json.loads(raw) if raw.strip() else []
    if not isinstance(records, list):
        raise SystemExit("input must be a JSON array of DumpRecords")

    results = score_records(args.model_dir, records)
    payload = json.dumps(results, indent=2) + "\n"
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload)
    else:
        sys.stdout.write(payload)


if __name__ == "__main__":
    main()
