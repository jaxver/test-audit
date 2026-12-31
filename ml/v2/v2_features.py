"""Feature vector for schema_version 2 records: r2 v2 scalars (base + AST oracle + alignment) + 10 taint_signals."""
import math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r2_features as F  # noqa: E402

TAINT_COLS = [
    "taint_mock_passthrough_count", "taint_mock_passthrough_ratio", "taint_untouched_literal_count",
    "taint_sut_ret_value_count", "taint_sut_ret_smoke_count", "taint_mock_targets_resolved_sut",
    "taint_mock_verify_only_oracle", "taint_sut_return_arity_vs_asserted", "taint_sut_branch_count",
    "taint_test_distinct_sut_calls",
]
FEATURE_NAMES = list(F.V2_COLS) + TAINT_COLS


def taint_vector(taint):
    g = taint or {}
    num = lambda k: float(g.get(k, 0) or 0)
    return np.array([
        math.log1p(num("mock_passthrough_assert_count")), num("mock_passthrough_ratio"),
        math.log1p(num("untouched_literal_assert_count")), math.log1p(num("sut_ret_value_assert_count")),
        math.log1p(num("sut_ret_smoke_assert_count")), float(bool(g.get("mock_targets_resolved_sut"))),
        float(bool(g.get("mock_verify_only_oracle"))), num("sut_return_arity_vs_asserted"),
        math.log1p(num("sut_branch_count")), math.log1p(num("test_distinct_sut_calls")),
    ], dtype=np.float32)


def vector(rec, with_embedding=None):
    parts = [F.vector(rec), taint_vector(rec.get("taint_signals"))]
    if with_embedding is not None:
        parts.insert(0, with_embedding)
    return np.concatenate(parts).astype(np.float32)


def taint_summary(taint):
    g = taint or {}
    return (f"taint mock_passthrough={g.get('mock_passthrough_assert_count', 0)}({g.get('mock_passthrough_ratio', 0.0):.2f}) "
            f"untouched_literal={g.get('untouched_literal_assert_count', 0)} "
            f"sut_ret_value={g.get('sut_ret_value_assert_count', 0)} sut_ret_smoke={g.get('sut_ret_smoke_assert_count', 0)} "
            f"mock_targets_sut={bool(g.get('mock_targets_resolved_sut', False))} "
            f"mock_verify_only={bool(g.get('mock_verify_only_oracle', False))} "
            f"arity_ratio={g.get('sut_return_arity_vs_asserted', 0.0):.2f} "
            f"sut_branches={g.get('sut_branch_count', 0)} distinct_sut_calls={g.get('test_distinct_sut_calls', 0)}")


def sut_block(rec):
    parts = []
    for key in ("resolved_sut", "resolved_sut_callees"):
        for s in rec.get(key) or []:
            parts.append(f"# {s.get('path', '')}::{s.get('symbol', '')}\n{s.get('code', '')}")
    return "\n\n".join(parts)


def pair_texts(rec):
    """Text pair for tokenizer(text, text_pair=...): (SUT + 1-hop callees, test + helpers)."""
    helper = "\n".join(rec.get("inlined_helpers") or [])
    right = rec.get("test_code_normalized", "") + (("\n" + helper) if helper else "")
    left = (f"<|{rec.get('language', '')}|> <|taint_summary|> {taint_summary(rec.get('taint_signals'))}\n"
            f"{sut_block(rec)}")
    return left, right


def cross_text(rec):
    left, right = pair_texts(rec)
    return left + "\n" + right


def pair_texts_assertion_first(rec):
    """Text pair with TEST+helpers first and SUT+1-hop callees second (assertion-preserving)."""
    helper = "\n".join(rec.get("inlined_helpers") or [])
    first = rec.get("test_code_normalized", "") + (("\n" + helper) if helper else "")
    second = (f"<|{rec.get('language', '')}|> <|taint_summary|> {taint_summary(rec.get('taint_signals'))}\n"
              f"{sut_block(rec)}")
    return first, second
