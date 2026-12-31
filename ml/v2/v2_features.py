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


CLEAN_DROP = {
    "lang_python", "lang_csharp", "lang_typescript", "lang_rust",
    "al_sut_chars", "al_sut_symbol_hits", "al_shared_ident", "or_test_chars",
    "taint_sut_branch_count", "taint_test_distinct_sut_calls",
}
CLEAN_EXTRA = ["clean_ret_value_per_sut_branch", "clean_asserts_per_sut_line", "clean_test_to_sut_ratio"]
CLEAN_FEATURE_NAMES = [n for n in FEATURE_NAMES if n not in CLEAN_DROP] + CLEAN_EXTRA


def clean_feature_dict(rec):
    full = {n: float(v) for n, v in zip(FEATURE_NAMES, vector(rec))}
    taint = rec.get("taint_signals") or {}
    sut = "\n".join((s.get("code") or "") for s in (rec.get("resolved_sut") or []))
    sut_lines = sum(1 for line in sut.splitlines() if line.strip())
    helper = "\n".join(rec.get("inlined_helpers") or [])
    test_text = rec.get("test_code_normalized", "") + (("\n" + helper) if helper else "")
    num = lambda k: float(taint.get(k, 0) or 0)
    assertions = float((rec.get("static_signals") or {}).get("assertions", 0) or 0)
    out = {n: full[n] for n in CLEAN_FEATURE_NAMES if n in full}
    out["clean_ret_value_per_sut_branch"] = num("sut_ret_value_assert_count") / max(1.0, num("sut_branch_count"))
    out["clean_asserts_per_sut_line"] = assertions / max(1.0, float(sut_lines))
    out["clean_test_to_sut_ratio"] = float(len(test_text)) / max(1.0, float(len(sut)))
    return out


def clean_vector(rec, names=None):
    names = list(names or CLEAN_FEATURE_NAMES)
    d = clean_feature_dict(rec)
    return np.array([float(d[n]) for n in names], dtype=np.float32)


V22_EXTRA = [
    "v22_wildcard_mock_verify",
    "v22_stateful_observer_assert",
    "v22_guarded_or_unawaited_assert",
    "v22_delegated_helper_assert",
    "v22_read_mock_verify",
    "v22_reflection_metadata_only",
    "v22_constructor_getter_tautology",
]
V22_CLEAN_FEATURE_NAMES = list(CLEAN_FEATURE_NAMES) + V22_EXTRA


def v22_clean_feature_dict(rec):
    out = clean_feature_dict(rec)
    taint = rec.get("taint_signals") or {}
    num = lambda k: float(taint.get(k, 0) or 0)
    out["v22_wildcard_mock_verify"] = math.log1p(num("wildcard_mock_verify_count"))
    out["v22_stateful_observer_assert"] = math.log1p(num("sut_stateful_observer_assert_count"))
    out["v22_guarded_or_unawaited_assert"] = math.log1p(num("guarded_or_unawaited_assert_count"))
    out["v22_delegated_helper_assert"] = math.log1p(num("delegated_helper_assert_count"))
    out["v22_read_mock_verify"] = math.log1p(num("read_mock_verify_count"))
    out["v22_reflection_metadata_only"] = float(bool(taint.get("reflection_metadata_only")))
    out["v22_constructor_getter_tautology"] = float(bool(taint.get("constructor_getter_tautology")))
    return out


def v22_clean_vector(rec, names=None):
    names = list(names or V22_CLEAN_FEATURE_NAMES)
    d = v22_clean_feature_dict(rec)
    return np.array([float(d[n]) for n in names], dtype=np.float32)


V32_EXTRA = [
    "lang_python",
    "lang_csharp",
    "lang_typescript",
    "lang_rust",
    "v32_mock_verify_predicate",
    "v32_param_case_count",
    "v32_test_has_boundary_inputs",
    "v32_weak_variant_only_asserts",
]
V32_CLEAN_FEATURE_NAMES = list(V22_CLEAN_FEATURE_NAMES) + V32_EXTRA


def v32_clean_feature_dict(rec):
    out = v22_clean_feature_dict(rec)
    lang = str(rec.get("language") or "").lower()
    out["lang_python"] = 1.0 if lang in ("python", "py") else 0.0
    out["lang_csharp"] = 1.0 if lang in ("csharp", "cs") else 0.0
    out["lang_typescript"] = 1.0 if lang in ("typescript", "ts", "tsx") else 0.0
    out["lang_rust"] = 1.0 if lang in ("rust", "rs") else 0.0
    taint = rec.get("taint_signals") or {}
    num = lambda k: float(taint.get(k, 0) or 0)
    out["v32_mock_verify_predicate"] = math.log1p(num("mock_verify_predicate_count"))
    out["v32_param_case_count"] = math.log1p(num("param_case_count"))
    out["v32_test_has_boundary_inputs"] = float(bool(taint.get("test_has_boundary_inputs")))
    out["v32_weak_variant_only_asserts"] = math.log1p(num("weak_variant_only_asserts"))
    return out


def v32_clean_vector(rec, names=None):
    names = list(names or V32_CLEAN_FEATURE_NAMES)
    d = v32_clean_feature_dict(rec)
    return np.array([float(d[n]) for n in names], dtype=np.float32)


def feature_names_for(feature_set):
    if feature_set == "v32_clean":
        return list(V32_CLEAN_FEATURE_NAMES)
    if feature_set == "v22_clean":
        return list(V22_CLEAN_FEATURE_NAMES)
    if feature_set == "v21_clean":
        return list(CLEAN_FEATURE_NAMES)
    return list(FEATURE_NAMES)


def vector_for(rec, feature_set):
    if feature_set == "v32_clean":
        return v32_clean_vector(rec)
    if feature_set == "v22_clean":
        return v22_clean_vector(rec)
    if feature_set == "v21_clean":
        return clean_vector(rec)
    return vector(rec)
