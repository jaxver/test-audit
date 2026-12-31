#!/usr/bin/env python3
"""CPU Gate-4 scorer for the incumbent v1 4M_coderank model."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ML_REPO = os.environ.get("TEST_AUDIT_ML_DIR", str(HERE.parent))
sys.path.insert(0, ML_REPO)
import serve_endpoint as se

V3 = Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(HERE.parents[1] / ".scanner-validation" / "v3")))
ML = Path(os.environ.get("TEST_AUDIT_ML_ARTIFACTS", str(V3 / "ml")))
FINAL_4M = ML / "final_4m"
CAL = ML / "calibration.json"
_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        _MODEL = se.Model(FINAL_4M, CAL, encoder=se.load_encoder("cpu"))
    return _MODEL


def score_records(records, device="cpu"):
    return [r["defect_probability"] for r in _model().score(records)]
