#!/usr/bin/env python3
"""Score an intermediate pool with the incumbent v1 4M_coderank model; writes score.json for hillclimb."""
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
    p = [r["defect_probability"] for r in model.score([r["record"] for r in rows])]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "score.json").write_text(json.dumps({"p": p, "ids": [r["id"] for r in rows], "model": "4M_coderank", "device": device}))
    (out / "score_records.py").write_text(Path(HERE / "fourm_scorer.py").read_text())
    print(json.dumps({"rows": len(p), "device": device, "out": str(out / "score.json")}))


if __name__ == "__main__":
    main()
