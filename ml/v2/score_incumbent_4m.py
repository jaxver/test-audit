#!/usr/bin/env python3
"""Score an intermediate pool with the incumbent v1 4M_coderank model; writes score.json for hillclimb.

Rows that exactly match the 2,363-row frozen 4M training set (file/test_selector or normalized code hash)
use strictly out-of-fold 4M probabilities instead of the frozen model score, and the audit is written
into the output directory.
"""
import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
HERE = Path(__file__).resolve().parent
ML = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
sys.path.insert(0, os.environ.get("TEST_AUDIT_ML_DIR", str(HERE.parent)))
import hillclimb
import overlap_audit
import serve_endpoint as se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if "holdout" in args.pool.lower():
        raise SystemExit("refusing holdout pool")
    rows = hillclimb.load_pool(args.pool)
    device = args.device
    if device == "cuda" and not __import__("torch").cuda.is_available():
        device = "cpu"
    enc = se.load_encoder(device)
    art = Path(os.environ.get("TEST_AUDIT_ML_ARTIFACTS", str(Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(HERE.parents[1] / ".scanner-validation" / "v3"))) / "ml")))
    model = se.Model(art / "final_4m", art / "calibration.json", encoder=enc)
    p_model = np_array([r["defect_probability"] for r in model.score([r["record"] for r in rows])])
    index = overlap_audit.load_r2_index(art)
    p = p_model.copy()
    audit = overlap_audit.audit_rows(rows, index)
    substituted = 0
    unresolved = 0
    for i, row in enumerate(rows):
        match = index.check(row)
        if not match["exact_match"]:
            continue
        if match["oof_p"] is None:
            unresolved += 1
            continue
        p[i] = match["oof_p"]
        substituted += 1
    if unresolved:
        raise SystemExit(f"exact 4M training overlap with no OOF score: {unresolved}")
    assert substituted == audit.get("exact_match_rows", 0)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit_out = {
        "r2_training_rows": len(index.r2_rows),
        "pool_rows": len(rows),
        "audit": audit,
        "exact_matches_substituted_with_oof": substituted,
        "unresolved_exact_overlap": unresolved,
        "frozen_model_exact_overlap_remaining": audit.get("exact_match_rows", 0) - substituted,
        "repo_overlap_rows_not_exact": audit.get("repo_match_rows", 0) - audit.get("exact_match_rows", 0),
        "strategy": "exact file/test_selector or code-hash matches use strictly OOF 4M logit(p_4m); other rows use frozen 4M",
    }
    (out / "overlap_audit.json").write_text(json.dumps(audit_out, indent=1))
    (out / "score.json").write_text(json.dumps({
        "p": p.tolist(), "ids": [r["id"] for r in rows], "model": "4M_coderank",
        "device": device, "exact_oof_substituted": substituted,
        "overlap_audit": "overlap_audit.json",
    }))
    (out / "score_records.py").write_text(Path(HERE / "fourm_scorer.py").read_text())
    print(json.dumps({"rows": len(p), "device": device, "out": str(out / "score.json"),
                      "exact_overlap": audit.get("exact_match_rows", 0),
                      "repo_overlap": audit.get("repo_match_rows", 0),
                      "substituted_with_oof": substituted}))


def np_array(values):
    import numpy as np
    return np.asarray(values, float)


if __name__ == "__main__":
    main()
