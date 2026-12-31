#!/usr/bin/env python3
"""Adjudicate zero-evidence MOCK_BYPASS_DEFECT rows with the strict whole-production-tree rule.

Append-only audit log: one JSON object per identity. Existing verdicts are never rewritten.
"""
import argparse
import datetime
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(HERE.parents[2] / ".scanner-validation" / "v3")))
RULE_VERSION = "m10-mechanical-v2"
EARLY_WINDOWS_RETURN = re.compile(r"if\s*\(\s*!\s*OperatingSystem\.IsWindows\(\)\s*\)\s*return\s*;")
EXPLICIT_MOCK_RE = re.compile(
    r"\b(?:Mock[A-Za-z0-9_]*|MagicMock|AsyncMock|MockServer|MockCamera|MockFileSystem|MockDirectoryInfo|"
    r"Substitute\.For|MockBehavior|Mockito|Moq|Mock<|new\s+Mock|patch\s*\(|mocker\.|monkeypatch|"
    r"vi\.mock|jest\.mock|spyOn|when\s*\(|verify\s*\(|Times\.|It\.IsAny|It\.Any)"
)


def has_explicit_mock(rec):
    text = str(rec.get("test_code_normalized") or "") + "\n" + "\n".join(rec.get("inlined_helpers") or [])
    return bool(EXPLICIT_MOCK_RE.search(text))


def zero_prod_evidence(row):
    stats = row.get("stats") or {}
    keys = ("covered_prod_lines", "prod_lines_covered", "covered_sut_lines", "covered_mutant_lines", "valid")
    present = [stats.get(k) for k in keys if k in stats and stats.get(k) is not None]
    return bool(present) and all(int(v or 0) == 0 for v in present)


def identity(row):
    rec = row.get("record") or {}
    return (
        str(rec.get("repo_id") or row.get("repo_id") or ""),
        str(rec.get("file_path") or ""),
        str(rec.get("test_id") or rec.get("test_selector") or row.get("test_selector") or ""),
    )


def is_zero_evidence_mock_bypass(row):
    if row.get("label") != "DEFECT":
        return False
    subtype = row.get("defect_subtype") or row.get("verdict_reason")
    if subtype != "MOCK_BYPASS_DEFECT":
        return False
    sac = row.get("sac_counts") or {}
    return (int(sac.get("S", 0) or 0) == 0 and int(sac.get("A", 0) or 0) == 0
            and int(sac.get("C", 0) or 0) == 0 and sac.get("assert_kill_rate") is None)


def classify(row):
    rec = row.get("record") or {}
    lang = str(row.get("language") or rec.get("language") or "")
    repo = str(rec.get("repo_id") or row.get("repo_id") or "")
    test_id = str(rec.get("test_id") or "")
    code = str(rec.get("test_code_normalized") or "")
    stats = row.get("stats") or {}
    taint = rec.get("taint_signals") or {}
    rationale = ""
    if bool(taint.get("mock_targets_resolved_sut")):
        return "keep", "keep_mock_targets_resolved_sut", "taint mock_targets_resolved_sut == 1: test mocks the resolved SUT symbol/path directly (explicit SUT mock bypass)."
    if has_explicit_mock(rec) and zero_prod_evidence(row):
        return "keep", "keep_zero_production_explicit_mock", "Test has explicit mock setup and zero production-line coverage evidence (0 prod lines executed repo-wide); keep as genuine MOCK_BYPASS_DEFECT."
    if lang == "csharp":
        if EARLY_WINDOWS_RETURN.search(code):
            return "keep", "keep_zero_production", "Non-Windows early return exits before any production code; test sets up substitutes syntactically but executes 0 production lines on Linux."
        return "quarantine", "span_unreached", "covered_mutant_lines=0 for resolved_sut span while the test executes other production code (wrong overload/project/type span lookup miss)."
    if lang == "python":
        if repo == "tensorlakeai/tensorlake" and test_id == "TestAsyncGetOrCreate::test_pool_id_is_rejected":
            return "keep", "keep_zero_production", "Patches SUT methods and calls get_or_create with an invalid pool_id keyword; TypeError fires at call binding before the coroutine body, so 0 production lines execute and assertions target mocks only."
        if repo == "arrow-py/arrow" and test_id == "TestModule::test_get":
            return "quarantine", "zero_sut", "resolved_sut is the overload stub get() at lines 23-29; test mocks _factory.get and executes the runtime wrapper elsewhere (lookup miss, 0 resolved_sut lines)."
        return "quarantine", "zero_sut", "Test executes other production/test logic while resolved_sut callable/body is not executed; MOCK_BYPASS_DEFECT label is lookup-miss evidence only."
    if lang == "rust":
        cov = int(stats.get("covered_sut_lines") or 0)
        if test_id.endswith("tests::sync"):
            return "quarantine", "span_unreached", "Compile/type-only trait-bound check (assert_sync_recorder) with no valid mutants; quarantine per strict rule."
        if cov == 0:
            return "quarantine", "zero_sut", "covered_sut_lines=0; test executes other production code while resolved_sut has zero executed lines (lookup miss)."
        return "quarantine", "span_unreached", f"valid=0 with covered_sut_lines={cov} and filtered/unviable mutation span; MOCK_BYPASS_DEFECT came from mock-regex/mock fixture fallback, not a zero-production or direct-SUT-mock case."
    return "quarantine", "span_unreached", "Unclassified language falls under strict default quarantine."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(V3 / "mined_v2" / "v2_train_pool.jsonl"))
    ap.add_argument("--audit", default=str(HERE / "mock_bypass_adjudication.jsonl"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    audit_path = Path(args.audit)
    existing = {}
    if audit_path.is_file():
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            existing[tuple(entry["identity"])] = entry
    rows = [json.loads(line) for line in open(args.pool, encoding="utf-8") if line.strip()]
    targets = [r for r in rows if is_zero_evidence_mock_bypass(r)]
    new_entries = []
    seen_now = set()
    for row in sorted(targets, key=identity):
        key = identity(row)
        seen_now.add(key)
        if key in existing:
            continue
        rec = row.get("record") or {}
        stats = row.get("stats") or {}
        taint = rec.get("taint_signals") or {}
        verdict, reason, rationale = classify(row)
        entry = {
            "schema_version": 1,
            "rule_version": RULE_VERSION,
            "adjudicated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "identity": list(key),
            "repo_id": key[0],
            "language": row.get("language") or rec.get("language"),
            "file_path": key[1],
            "test_id": key[2],
            "test_selector": rec.get("test_selector") or row.get("test_selector"),
            "sut_file_path": rec.get("sut_file_path"),
            "sut_line_span": rec.get("sut_line_span"),
            "resolved_sut_symbols": [s.get("symbol") for s in (rec.get("resolved_sut") or [])[:5] if isinstance(s, dict)],
            "verdict": verdict,
            "reason": reason,
            "stats": {k: stats.get(k) for k in ("covered_sut_lines", "covered_mutant_lines", "valid", "filtered_uncovered", "unviable") if k in stats},
            "taint": {k: taint.get(k) for k in ("mock_targets_resolved_sut", "mock_verify_only_oracle", "test_distinct_sut_calls", "mock_passthrough_ratio")},
            "test_excerpt": str(rec.get("test_code_normalized") or "")[:240].replace("\n", " "),
            "rationale": rationale,
        }
        new_entries.append(entry)
    targets_ids = {identity(r) for r in targets}
    missing_audit = sorted(targets_ids - set(existing) - {tuple(e["identity"]) for e in new_entries})
    if missing_audit:
        raise SystemExit(f"audit still missing {len(missing_audit)} identities")
    summary = Counter((e["verdict"], e["reason"]) for e in existing.values())
    if len(missing_audit) == 0 and not new_entries:
        print(json.dumps({"pool_rows": len(rows), "targets": len(targets), "new_appended": 0,
                          "audit_total": len(existing)}, indent=1))
        return
    for e in new_entries:
        summary[(e["verdict"], e["reason"])] += 1
    if not args.dry_run and new_entries:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with open(audit_path, "a", encoding="utf-8") as fh:
            for e in new_entries:
                fh.write(json.dumps(e, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    all_entries = list(existing.values()) + new_entries
    total_verdicts = Counter((e["verdict"], e["reason"]) for e in all_entries)
    print(json.dumps({"pool_rows": len(rows), "targets": len(targets), "new_appended": len(new_entries),
                      "audit_total": len(all_entries),
                      "new_summary": {f"{k[0]}:{k[1]}": v for k, v in Counter((e["verdict"], e["reason"]) for e in new_entries).items()},
                      "verdict_counts": {f"{k[0]}:{k[1]}": v for k, v in total_verdicts.items()},
                      "dry_run": args.dry_run}, indent=1))
    missing_audit_now = sorted(targets_ids - {tuple(e["identity"]) for e in all_entries})
    if missing_audit_now:
        print("WARNING missing audit identities:", len(missing_audit_now), file=sys.stderr)


if __name__ == "__main__":
    main()
