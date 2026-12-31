#!/usr/bin/env python3
"""One-shot frozen-candidate evaluation on sealed holdout_v2 and holdout_v1_v2schema.

DO NOT RUN until a winner is explicitly frozen. Requires --confirm-frozen. Refuses
to overwrite an existing result and never touches canary_dev or training pools.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent
ML = HERE.parent
REPO = ML.parent
V3 = Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(REPO / ".scanner-validation" / "v3")))
ART = Path(os.environ.get("TEST_AUDIT_ML_ARTIFACTS", str(V3 / "ml")))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import hillclimb  # noqa: E402
import serve_endpoint as se  # noqa: E402

KNOWN_SHA256 = {
    "v2_holdout_pairs.jsonl": "11e55bfb68f51f4a273a77d5e4066a2c79bd2e179af5fae370007f14808affa6",
}
EXPECTED_V2 = {"rows": 748, "pos": 132, "languages": {"python": 234, "rust": 237, "typescript": 158, "csharp": 119}}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sealed(sealed_dir):
    sealed_dir = Path(sealed_dir)
    targets = {
        "v2_holdout_pairs.jsonl": sealed_dir / "v2_holdout_pairs.jsonl",
        "holdout_v1_v2schema.jsonl": sealed_dir / "holdout_v1_v2schema.jsonl",
        "v2_holdout_skipped.jsonl": sealed_dir / "v2_holdout_skipped.jsonl",
    }
    for name, path in targets.items():
        if not path.is_file():
            raise SystemExit(f"missing sealed holdout file: {path}")
    hashes = {name: sha256_file(path) for name, path in targets.items()}
    if hashes["v2_holdout_pairs.jsonl"] != KNOWN_SHA256["v2_holdout_pairs.jsonl"]:
        raise SystemExit("v2_holdout_pairs.jsonl sha256 mismatch against sealed manifest")
    manifest = sealed_dir / "MANIFEST.sha256"
    if manifest.is_file():
        expected = {}
        for line in manifest.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2 and len(parts[0]) == 64:
                expected[parts[-1].lstrip("*")] = parts[0].lower()
        for name in ("v2_holdout_pairs.jsonl", "holdout_v1_v2schema.jsonl", "v2_holdout_skipped.jsonl"):
            if name in expected and expected[name] != hashes[name]:
                raise SystemExit(f"MANIFEST.sha256 mismatch for {name}")
    return hashes


def bundle_fingerprint(bundle):
    bundle = Path(bundle)
    files = []
    for p in sorted(bundle.rglob("*")):
        if p.is_file() and not p.is_symlink() and p.suffix in {".json", ".ubj", ".npz", ".py"}:
            files.append({"path": str(p.relative_to(bundle)), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"path": str(bundle.resolve()), "files": files, "digest": digest}


def validate_bundle(bundle):
    bundle = Path(bundle)
    meta_path = bundle / "meta.json"
    cal_path = bundle / "calibration.json"
    if not meta_path.is_file() or not cal_path.is_file():
        raise SystemExit(f"bundle missing meta.json or calibration.json: {bundle}")
    meta = json.loads(meta_path.read_text())
    if int(meta.get("schema_version", 0)) != 2:
        raise SystemExit("frozen bundle must be schema_version 2")
    btype = meta.get("bundle_type")
    if btype not in {"v2_xgb", "v2_fusion", "v2_distilled", "v2_direct_xgb"}:
        raise SystemExit(f"unsupported frozen bundle_type: {btype}")
    return meta


def row_y(row, rec):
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
    raise SystemExit(f"cannot derive holdout label; keys={sorted(row)}")


def load_holdout(path, require_v2=True):
    rows, skipped_non_v2 = [], 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rec = row.get("record")
            if not isinstance(rec, dict):
                raise SystemExit(f"holdout row missing record in {path}")
            if int(rec.get("schema_version") or 0) != 2:
                skipped_non_v2 += 1
                if require_v2:
                    continue
                continue
            y = row_y(row, rec)
            slice_name = (row.get("sampling_slice") or row.get("slice") or row.get("selection_slice")
                          or row.get("sampling_stratum") or "holdout_random")
            rows.append({
                "id": str(row.get("id") or len(rows)),
                "repo_id": rec.get("repo_id"),
                "module_id": rec.get("module_id") or rec.get("file_path", ""),
                "file_path": rec.get("file_path", ""),
                "language": rec.get("language"),
                "y": y,
                "slice": slice_name,
                "record": rec,
            })
    return rows, skipped_non_v2


def reextract_records(rows, binary=None):
    binary = binary or os.environ.get("TEST_AUDIT_BIN") or shutil.which("test-audit")
    if not binary or not Path(binary).is_file():
        raise SystemExit("reextract binary missing; set TEST_AUDIT_BIN or --reextract-bin")
    if not rows:
        return []
    payload = "".join(json.dumps(r["record"], separators=(",", ":"), ensure_ascii=False) + "\n" for r in rows)
    proc = subprocess.run([binary, "--reextract-records"], input=payload, text=True, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"reextract failed rc={proc.returncode}: {proc.stderr[:500]}")
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != len(rows):
        raise SystemExit(f"reextract output rows {len(lines)} != input rows {len(rows)}")
    out = []
    for row, line in zip(rows, lines):
        rec = json.loads(line)
        if not isinstance(rec, dict) or rec.get("schema_version") != 2:
            raise SystemExit("reextract returned non-schema2 record")
        nr = dict(row)
        nr["record"] = rec
        out.append(nr)
    return out


def make_scorer(artifacts, calibration, encoder=None):
    model = se.Model(Path(artifacts), Path(calibration), encoder=encoder)

    def score(records, device="cpu"):
        if not records:
            return []
        return [float(r["defect_probability"]) for r in model.score(records)]

    return score, model


def score_holdout(rows, scorer, name, chunk=16):
    out = []
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        out.extend(scorer([r["record"] for r in part]))
        print(f"  scored {name} {min(start + chunk, len(rows))}/{len(rows)}", flush=True)
    return np.asarray(out, float)


def metrics_block(rows, p_inc, p_cand, weights, label):
    y = np.array([r["y"] for r in rows], int)
    langs = np.array([r["language"] for r in rows])
    w = hillclimb.propensity_weights(rows, weights)
    block = {
        "label": label,
        "n": int(len(rows)),
        "pos": int(y.sum()),
        "propensity_weight_mean": float(w.mean()),
        "incumbent": {},
        "candidate": {},
        "delta": {},
        "by_language": {},
    }
    for key, p in (("incumbent", p_inc), ("candidate", p_cand)):
        block[key] = {
            "pr_auc": float(ap(y, p, sample_weight=w)),
            "p_at_r25": float(hillclimb.precision_at_recall(y, p, 0.25)),
            "p_at_r50": float(hillclimb.precision_at_recall(y, p, 0.50)),
            "wilson_lcb_top10": float(hillclimb.wilson_precision_top_fraction(y, p)),
            "brier": float(np.average((p - y) ** 2, weights=w)),
        }
    for k in block["incumbent"]:
        block["delta"][k] = block["candidate"][k] - block["incumbent"][k]
    for lang in hillclimb.LANGUAGES:
        mask = langs == lang
        if not mask.any() or int(y[mask].sum()) == 0 or int(y[mask].sum()) == int(mask.sum()):
            continue
        wl = w[mask]
        inc_l = float(ap(y[mask], p_inc[mask], sample_weight=wl))
        cand_l = float(ap(y[mask], p_cand[mask], sample_weight=wl))
        block["by_language"][lang] = {
            "n": int(mask.sum()),
            "pos": int(y[mask].sum()),
            "incumbent_pr_auc": inc_l,
            "candidate_pr_auc": cand_l,
            "delta_pr_auc": cand_l - inc_l,
        }
    return block


def evaluate_set(rows, p_inc, p_cand, gate4, bootstrap):
    uniform = {r["slice"]: 1.0 for r in rows}
    inc = {"p": p_inc.tolist()}
    cand = {"p": p_cand.tolist()}
    gate_prop = hillclimb.evaluate_gates(rows, inc, cand, weights=None, B=bootstrap, gate4=gate4)
    gate_unif = hillclimb.evaluate_gates(rows, inc, cand, weights=uniform, B=bootstrap, gate4=gate4)
    return {
        "propensity_gate": gate_prop,
        "unweighted_gate": gate_unif,
        "metrics_propensity": metrics_block(rows, p_inc, p_cand, None, "propensity"),
        "metrics_unweighted": metrics_block(rows, p_inc, p_cand, uniform, "unweighted"),
    }


def format_report(results):
    lines = ["# Frozen candidate holdout evaluation", "",
             f"- created: {results['created_utc']}",
             f"- bundle: {results['bundle']['path']}",
             f"- bundle digest: {results['bundle']['digest']}",
             f"- confirmed frozen: {results['confirmed_frozen']}",
             f"- sealed sha256: {json.dumps(results['sealed_sha256'], sort_keys=True)}", ""]
    for set_name in ("holdout_v2", "holdout_v1_v2schema"):
        block = results[set_name]
        lines += [f"## {set_name}", "",
                  f"rows={block['n']} pos={block['pos']} skipped_non_v2={block['skipped_non_v2']}", ""]
        for view in ("unweighted", "propensity"):
            metrics = block[f"metrics_{view}"]
            gate = block[f"{view}_gate"]
            lines += [f"### {view} Gate", "",
                      f"PASS={gate['pass']} gates={json.dumps(gate['gates'])} "
                      f"delta_pr_auc={gate['detail']['delta_pr_auc']:.4f} "
                      f"ci95={[round(x, 4) for x in gate['detail']['ci95']]} "
                      f"p_one_sided={gate['detail']['p_one_sided']:.4f}", "",
                      "| language | n | pos | incumbent PR-AUC | candidate PR-AUC | delta |",
                      "|---|---|---|---|---|---|"]
            for lang, vals in metrics["by_language"].items():
                lines.append(f"| {lang} | {vals['n']} | {vals['pos']} | {vals['incumbent_pr_auc']:.4f} | "
                             f"{vals['candidate_pr_auc']:.4f} | {vals['delta_pr_auc']:+.4f} |")
            lines += ["", "| metric | incumbent | candidate | delta |", "|---|---|---|---|"]
            for metric in ("pr_auc", "p_at_r25", "p_at_r50", "wilson_lcb_top10", "brier"):
                lines.append(f"| {metric} | {metrics['incumbent'][metric]:.4f} | {metrics['candidate'][metric]:.4f} | "
                             f"{metrics['delta'][metric]:+.4f} |")
            lines.append("")
        lines += [f"Gate4 pass={block['gate4']['pass']} ratio={block['gate4'].get('latency_ratio')} "
                  f"deterministic={block['gate4'].get('deterministic')}", ""]
    return "\n".join(lines) + "\n"


def main():
    ap_parser = argparse.ArgumentParser(description="One-shot frozen candidate evaluation on sealed holdout")
    ap_parser.add_argument("--bundle", required=True, help="finalized frozen bundle directory")
    ap_parser.add_argument("--confirm-frozen", action="store_true", help="required acknowledgement to open sealed holdout")
    ap_parser.add_argument("--sealed-dir", default=str(V3 / "holdout_v2"))
    ap_parser.add_argument("--out-dir", default=str(HERE / "v2_pipeline_out" / "holdout_eval"))
    ap_parser.add_argument("--incumbent-dir", default=str(ART / "final_4m"))
    ap_parser.add_argument("--incumbent-calibration", default=str(ART / "calibration.json"))
    ap_parser.add_argument("--bench-n", type=int, default=16)
    ap_parser.add_argument("--bootstrap", type=int, default=2000)
    ap_parser.add_argument("--chunk", type=int, default=16)
    ap_parser.add_argument("--reextract-bin", default=None)
    args = ap_parser.parse_args()
    if not args.confirm_frozen:
        raise SystemExit("refusing to open sealed holdout_v2 without --confirm-frozen")
    bundle = Path(args.bundle)
    meta = validate_bundle(bundle)
    out_dir = Path(args.out_dir)
    results_path = out_dir / "frozen_holdout_results.json"
    report_path = out_dir / "frozen_holdout_report.md"
    receipt_path = out_dir / "freeze_receipt.json"
    if results_path.exists() or receipt_path.exists():
        raise SystemExit(f"one-shot evaluation already recorded in {out_dir}; use a new --out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir = Path(args.sealed_dir)
    sealed_sha = verify_sealed(sealed_dir)
    v2_rows, v2_skipped = load_holdout(sealed_dir / "v2_holdout_pairs.jsonl")
    v2_rows = reextract_records(v2_rows, args.reextract_bin)
    if v2_skipped:
        raise SystemExit(f"v2 holdout unexpectedly contained {v2_skipped} non-schema2 rows")
    if len(v2_rows) != EXPECTED_V2["rows"] or sum(r["y"] for r in v2_rows) != EXPECTED_V2["pos"]:
        raise SystemExit("v2 holdout row/positive count does not match sealed manifest")
    v1_rows, v1_skipped = load_holdout(sealed_dir / "holdout_v1_v2schema.jsonl", require_v2=False)
    v1_rows = reextract_records(v1_rows, args.reextract_bin)
    fingerprint = bundle_fingerprint(bundle)
    receipt = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "confirmed_frozen": True,
        "bundle": fingerprint,
        "bundle_type": meta.get("bundle_type"),
        "sealed_dir": str(sealed_dir.resolve()),
        "sealed_sha256": sealed_sha,
        "holdout_v2_rows": len(v2_rows),
        "holdout_v1_v2schema_rows": len(v1_rows),
        "holdout_v1_skipped_non_v2": v1_skipped,
        "reextract_in_memory": True,
        "reextract_v2_rows": len(v2_rows),
        "reextract_v1_rows": len(v1_rows),
    }
    receipt_path.write_text(json.dumps(receipt, indent=1) + "\n")
    print(f"frozen bundle digest={fingerprint['digest']}; v2 rows={len(v2_rows)}; v1 rows={len(v1_rows)}", flush=True)
    cand_scorer, _ = make_scorer(bundle, bundle / "calibration.json")
    inc_encoder = se.load_encoder("cpu")
    inc_scorer, _ = make_scorer(args.incumbent_dir, args.incumbent_calibration, encoder=inc_encoder)
    results = {
        "created_utc": receipt["created_utc"],
        "confirmed_frozen": True,
        "bundle": fingerprint,
        "bundle_type": meta.get("bundle_type"),
        "sealed_sha256": sealed_sha,
    }
    for set_name, rows in (("holdout_v1_v2schema", v1_rows), ("holdout_v2", v2_rows)):
        print(f"scoring {set_name} rows={len(rows)} pos={sum(r['y'] for r in rows)}", flush=True)
        gate4 = hillclimb.verify_scorer(cand_scorer, rows, incumbent_scorer=inc_scorer, bench_n=args.bench_n)
        p_inc = score_holdout(rows, inc_scorer, "incumbent", chunk=args.chunk)
        p_cand = score_holdout(rows, cand_scorer, "candidate", chunk=args.chunk)
        ev = evaluate_set(rows, p_inc, p_cand, gate4, args.bootstrap)
        ev.update({"n": len(rows), "pos": int(sum(r["y"] for r in rows)),
                   "skipped_non_v2": v2_skipped if set_name == "holdout_v2" else v1_skipped,
                   "gate4": gate4})
        results[set_name] = ev
        print(f"{set_name}: unweighted PASS={ev['unweighted_gate']['pass']} propensity PASS={ev['propensity_gate']['pass']}", flush=True)
    results_path.write_text(json.dumps(results, indent=1) + "\n")
    report_path.write_text(format_report(results))
    print(f"results -> {results_path}\nreport -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
