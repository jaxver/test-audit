"""Canonical (S, A, C) mutation verdict classifier shared across all 4 languages.

Buckets:
- S (Survived): covered behavioral value/branch/return mutant exited 0.
- A (Killed by Assertion): covered behavioral mutant failed explicitly on an assertion.
- C (Killed by Crash/Exception): non-assertion runtime crash, panic, timeout, or deletion crash.
- invalid: compile/import/infrastructure error (never counts toward S, A, or C).
"""

from __future__ import annotations

import re
from typing import Any

STRONG_NEG_ASSERT_RATE = 0.70

NEG_ASSERT_RE = re.compile(
    r"\b(is_none|is_err|is_empty|toBeNull|toBeUndefined|toBeFalsy|toBe\(false\)|toEqual\(\[\]\)|not\.toHaveBeenCalled|is None|== None|assertIsNone|assertFalse|assertRaises|pytest\.raises|Assert\.Throws|Should\.Throw|should_panic|toThrow)\b"
    r"|assertEqual\([^,]+,\s*None\)"
)
NEG_SEL_RE = re.compile(
    r"(returns?_none|returns?_null|returns?_empty|no_data|empty|absent|missing|garbage|without|false|no-op|does nothing|prints nothing|no_link)",
    re.IGNORECASE,
)


def is_negative_guard_only(
    rec: dict[str, Any] | None,
    test_selector: str,
    vb_valid: int,
    ret_valid: int,
) -> bool:
    if not rec and not test_selector:
        return False
    test_code = str((rec or {}).get("test_code_normalized") or "")
    sel = str(test_selector or (rec or {}).get("test_selector") or "")
    asserts = int(((rec or {}).get("static_signals") or {}).get("assertions", 0) or 0)
    has_neg_assert = NEG_ASSERT_RE.search(test_code) is not None
    has_neg_sel = NEG_SEL_RE.search(sel) is not None
    if vb_valid <= 2 and (has_neg_assert or has_neg_sel):
        return True
    if vb_valid <= 5 and ret_valid <= 1 and (asserts <= 1 or has_neg_sel) and has_neg_assert:
        return True
    if vb_valid <= 10 and has_neg_assert and has_neg_sel:
        return True
    return False


def classify_sac(
    *,
    s: int,
    a: int,
    c: int,
    invalid: int = 0,
    valid_behavioral: int | None = None,
    ret_valid: int = 0,
    ret_survived: int = 0,
    del_assert_kills: int = 0,
    surviving_diffs: list[dict[str, Any]] | None = None,
    rec: dict[str, Any] | None = None,
    test_selector: str = "",
) -> tuple[str | None, str, dict[str, Any]]:
    """Classify (S, A, C) outcomes into DEFECT / OK / SKIP with full metrics."""
    vb = valid_behavioral if valid_behavioral is not None else (s + a)
    denom = a + s
    assert_kill_rate = round(a / denom, 4) if denom > 0 else None
    diffs = list(surviving_diffs or [])[:4]
    stats: dict[str, Any] = {
        "S": s,
        "A": a,
        "C": c,
        "invalid": invalid,
        "valid_behavioral": vb,
        "vb_valid": vb,
        "vb_assert_kills": a,
        "vb_survived": s,
        "ret_valid": ret_valid,
        "ret_survived": ret_survived,
        "del_assert_kills": del_assert_kills,
        "assert_kill_rate": assert_kill_rate,
        "surviving_diffs": diffs,
    }

    total_valid = vb + max(0, c - max(0, vb - denom))
    if a == 0 and c == 0 and del_assert_kills == 0 and (invalid >= 5 or invalid > max(total_valid, s)):
        return None, f"high_invalid_mutant_rate_inv={invalid}_valid={total_valid}", stats

    # 1. VACUOUS_ZERO_KILL: A == 0 and C == 0 and del_assert_kills == 0 and (S >= 2 or ret_survived >= 1 with vb >= 1)
    if a == 0 and c == 0 and del_assert_kills == 0 and (s >= 2 or (ret_survived >= 1 and vb >= 1)):
        if is_negative_guard_only(rec, test_selector, vb, ret_valid):
            return None, "ambiguous_negative_guard_only", stats
        return "DEFECT", "VACUOUS_ZERO_KILL", stats

    # 2. WEAK_ORACLE_CRASH_ONLY: A == 0 and del_assert_kills == 0 and C >= 1 and S >= 2
    if a == 0 and del_assert_kills == 0 and c >= 1 and s >= 2:
        if is_negative_guard_only(rec, test_selector, vb, ret_valid):
            return None, "ambiguous_negative_guard_only", stats
        if surviving_diffs is not None and len(diffs) < 2:
            return None, f"insufficient_surviving_diffs_{len(diffs)}", stats
        return "DEFECT", "WEAK_ORACLE_CRASH_ONLY", stats

    # 3. VERIFIED_STRONG_NEGATIVE: A >= 2 and A/(A+S) >= 0.70, or A >= 1 and S == 0 on 1-2 branch functions
    if a >= 2 and assert_kill_rate is not None and assert_kill_rate >= STRONG_NEG_ASSERT_RATE:
        return "OK", "VERIFIED_STRONG_NEGATIVE", stats
    if a >= 1 and s == 0 and vb <= 2:
        return "OK", "VERIFIED_STRONG_NEGATIVE", stats

    # 4. SKIP intermediate / indeterminate cases
    if del_assert_kills >= 1:
        return None, f"ambiguous_partial_kill_S={s}_A={a}_C={c}_delA={del_assert_kills}", stats
    if a >= 1 or c >= 1:
        return None, f"ambiguous_partial_kill_S={s}_A={a}_C={c}", stats
    return None, f"indeterminate_S={s}_A={a}_C={c}_vb={vb}", stats


def attach_sac_metadata(
    row: dict[str, Any],
    *,
    label: str | None,
    reason: str,
    stats: dict[str, Any],
    sampling_slice: str,
    rec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach standardized v2 (S, A, C) metadata to emitted or skipped rows."""
    row["sampling_slice"] = sampling_slice
    row["sac_counts"] = {
        "S": int(stats.get("S", 0) or 0),
        "A": int(stats.get("A", 0) or 0),
        "C": int(stats.get("C", 0) or 0),
        "vb_valid": int(stats.get("vb_valid", stats.get("valid_behavioral", stats.get("vb_covered", 0))) or 0),
        "ret_valid": int(stats.get("ret_valid", stats.get("ret_covered", 0)) or 0),
        "del_assert_kills": int(stats.get("del_assert_kills", 0) or 0),
        "assert_kill_rate": stats.get("assert_kill_rate"),
    }
    if label == "DEFECT":
        row["defect_subtype"] = reason
    elif label == "OK":
        row["defect_subtype"] = "OK"
    else:
        row["defect_subtype"] = "AMBIGUOUS"
    if rec is not None:
        row["record"] = rec
    return row


def taint_suspicion_score(rec: dict[str, Any], recent_files: set[str] | None = None) -> float:
    """Rank candidates using v2 taint_signals + static_signals + recent git activity."""
    ss = rec.get("static_signals") or {}
    ts = rec.get("taint_signals") or {}
    score = 0.0
    if ss.get("cannot_fail"):
        score += 4.0
    if int(ts.get("mock_passthrough_assert_count", 0) or 0) > 0:
        score += 5.0 + min(float(ts.get("mock_passthrough_ratio", 0.0) or 0.0) * 3.0, 3.0)
    smoke = int(ts.get("sut_ret_smoke_assert_count", 0) or 0)
    val = int(ts.get("sut_ret_value_assert_count", 0) or 0)
    if smoke > 0 and val == 0:
        score += 4.0
    if ts.get("mock_verify_only_oracle"):
        score += 3.5
    if ts.get("mock_targets_resolved_sut"):
        score += 2.5
    if int(ts.get("untouched_literal_assert_count", 0) or 0) > 0 and val == 0:
        score += 2.5
    arity = float(ts.get("sut_return_arity_vs_asserted", 0.0) or 0.0)
    branches = int(ts.get("sut_branch_count", 0) or 0)
    if branches >= 2 and arity < 0.25:
        score += 1.5
    mocks = int(ss.get("mock_setups", 0) or 0)
    if mocks >= 1:
        score += 1.5 * min(mocks, 4)
    asserts = int(ss.get("assertions", 0) or 0)
    if asserts == 0:
        score += 2.5
    elif asserts == 1:
        score += 1.0
    if recent_files:
        fp = str(rec.get("file_path") or "").replace("\\", "/")
        sp = str(rec.get("sut_file_path") or "").replace("\\", "/")
        if fp in recent_files or sp in recent_files:
            score += 1.5
    return score
