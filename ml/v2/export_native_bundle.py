#!/usr/bin/env python3
"""Export a v2_direct_xgb bundle to the compact JSON consumed by test-audit --model-bundle."""
import argparse, json, re, tempfile
from pathlib import Path


def parse_base_score(raw):
    s = str(raw).strip().strip("[]").strip()
    return float(s)


def load_trees(ubj_path):
    from xgboost import XGBClassifier
    m = XGBClassifier()
    m.load_model(str(ubj_path))
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "m.json"
        m.save_model(str(jp))
        learner = json.loads(jp.read_text())["learner"]
    base_score = parse_base_score(learner["learner_model_param"]["base_score"])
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
    return base_score, trees


def threshold(v):
    if isinstance(v, dict):
        v = v.get("threshold")
    return None if v is None else float(v)


def per_language_offsets(raw):
    if not isinstance(raw, dict):
        return {}
    if isinstance(raw.get("per_language_offsets"), dict):
        raw = raw["per_language_offsets"]
    return {str(k): float(v) for k, v in raw.items() if isinstance(v, int | float) and not isinstance(v, bool)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--tau-by-lang", default=None)
    ap.add_argument("--per-lang-offsets", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    bdir = Path(args.bundle_dir)
    meta = json.loads((bdir / "meta.json").read_text())
    cal = json.loads((bdir / "calibration.json").read_text())
    feature_names = list(meta.get("feature_names") or [])
    if len(feature_names) not in (36, 43, 51):
        raise SystemExit(f"expected 36, 43, or 51 feature_names, got {len(feature_names)}")
    mdir = bdir / meta.get("models_dir", "models")
    glob_pat = meta.get("model_glob", "model*.ubj")
    paths = sorted(mdir.glob(glob_pat), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)) if re.search(r"(\d+)", p.stem) else 0)
    if not paths:
        raise SystemExit(f"no models under {mdir}")
    calibrators = cal.get("calibrators") or meta.get("calibrators") or []
    if len(calibrators) != len(paths):
        raise SystemExit(f"models ({len(paths)}) != calibrators ({len(calibrators)})")
    cals_out = []
    for c in calibrators:
        kind = c.get("kind")
        if kind is None and ("coef" in c or "platt_coef" in c):
            kind = "platt"
        if kind != "platt":
            raise SystemExit(f"unsupported calibrator kind: {kind}")
        cals_out.append({
            "kind": "platt",
            "coef": float(c.get("coef", c.get("platt_coef"))),
            "intercept": float(c.get("intercept", c.get("platt_intercept"))),
        })
    models = []
    for p in paths:
        bs, trees = load_trees(p)
        models.append({"base_score": bs, "trees": trees})
    tau_block = threshold(cal.get("tau_block", meta.get("tau_block")))
    tau_audit = threshold(cal.get("tau_audit", meta.get("tau_audit")))
    tau_by_lang = {}
    if args.tau_by_lang:
        raw = json.loads(Path(args.tau_by_lang).read_text())
        for lang, entry in raw.items():
            if not isinstance(entry, dict):
                continue
            tau_by_lang[lang] = {
                "tau_block": threshold(entry.get("tau_block")),
                "tau_audit": threshold(entry.get("tau_audit")),
            }
    offsets = {}
    if args.per_lang_offsets:
        offsets = per_language_offsets(json.loads(Path(args.per_lang_offsets).read_text()))
    elif cal.get("per_language_offsets"):
        offsets = per_language_offsets(cal.get("per_language_offsets"))
    schema_version = "v3.2" if len(feature_names) == 51 else 2
    out = {
        "schema_version": schema_version,
        "feature_names": feature_names,
        "calibrators": cals_out,
        "tau_block": tau_block,
        "tau_audit": tau_audit,
        "tau_by_language": tau_by_lang,
        "per_language_offsets": offsets,
        "models": models,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes, {len(models)} models, {sum(len(m['trees']) for m in models)} trees)")


if __name__ == "__main__":
    main()
