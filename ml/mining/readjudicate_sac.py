#!/usr/bin/env python3
"""Re-adjudicate existing ambiguous_partial_kill logs under the (S, A, C) rubric.

Reads persisted Wave 1/2 skipped logs, promotes Python rows with stored
mutation_summary where A == 0, C >= 1, and S >= 2 (with >= 2 surviving behavioral
mutant diffs), and reports TS/Rust counts requiring re-run with per-mutant logs.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import os
import tempfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import py_mutator  # noqa: E402
from sac_verdict import attach_sac_metadata  # noqa: E402


def readjudicate_python_skipped(
    path: Path,
    promoted: list[dict[str, Any]],
    v2_records: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, int]:
    counts: collections.Counter[str] = collections.Counter()
    if not path.is_file():
        return dict(counts)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rsn = str(row.get("verdict_reason") or row.get("reason") or "")
        if not rsn.startswith("ambiguous_partial_kill"):
            continue
        counts["ambiguous_seen"] += 1
        ms = row.get("mutation_summary")
        if ms is None:
            counts["needs_rerun_no_mutation_summary"] += 1
            continue
        # Strictly filter to stage=="sut" mutants so unrelated config/bootstrap files never pollute verdicts
        muts = ms.get("mutants") or []
        sut_muts = [m for m in muts if m.get("stage") == "sut"]
        if not sut_muts:
            counts["dropped_no_sut_mutants"] += 1
            continue
        filtered_ms = {**ms, "mutants": sut_muts}
        key = (str(row.get("repo_id") or ""), str(row.get("test_selector") or ""))
        rec = (v2_records or {}).get(key) or row.get("record")
        lbl, new_rsn, st = py_mutator.classify_case_verdict(filtered_ms, rec)
        if lbl == "DEFECT":
            counts[f"promoted_{new_rsn}"] += 1
            out = dict(row)
            out["label"] = lbl
            out["verdict_reason"] = new_rsn
            out["prior_reason"] = rsn
            out["stats"] = st
            out["mutation_summary"] = filtered_ms
            attach_sac_metadata(
                out,
                label=lbl,
                reason=new_rsn,
                stats=st,
                sampling_slice="backlog_readjudicated",
                rec=rec,
            )
            promoted.append(out)
        elif lbl == "OK":
            counts["promoted_OK"] += 1
        else:
            counts[f"remained_skip_{new_rsn.split('_')[0]}"] += 1
    return dict(counts)


def count_needs_rerun(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {"ambiguous_seen": 0, "needs_rerun_no_sac_logs": 0}
    amb = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rsn = str(row.get("reason") or row.get("verdict_reason") or "")
        if rsn.startswith("ambiguous_partial_kill"):
            amb += 1
    return {"ambiguous_seen": amb, "needs_rerun_no_sac_logs": amb}


def _find_skipped(mined_root: Path, filename: str) -> Path:
    matches = sorted(mined_root.rglob(filename))
    return matches[0] if matches else mined_root / filename


def _load_v2_dump(path: Path | None) -> dict[tuple[str, str], dict[str, Any]]:
    if not path or not path.is_file():
        return {}
    out: dict[tuple[str, str], dict[str, Any]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            out[(str(rec.get("repo_id") or ""), str(rec.get("test_selector") or ""))] = rec
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-adjudicate ambiguous_partial_kill backlog under (S, A, C)")
    parser.add_argument("--mined-root", type=Path, required=True)
    parser.add_argument("--v2-dump", type=Path, default=None, help="Optional v2 --dump-pairs JSONL to attach v2 records")
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("TEST_AUDIT_WORK_DIR", Path(tempfile.gettempdir()) / "test-audit-work")) / "v2_backlog_promoted.jsonl")
    args = parser.parse_args()

    v2_records = _load_v2_dump(args.v2_dump)
    promoted: list[dict[str, Any]] = []
    report = {
        "py_local": readjudicate_python_skipped(_find_skipped(args.mined_root, "mined_py_skipped.jsonl"), promoted, v2_records),
        "py_aidev": readjudicate_python_skipped(_find_skipped(args.mined_root, "mined_py_aidev_skipped.jsonl"), promoted, v2_records),
        "ts_wave2": count_needs_rerun(_find_skipped(args.mined_root, "mined_ts_w2_skipped.jsonl")),
        "rs_wave2": count_needs_rerun(_find_skipped(args.mined_root, "mined_rs_skipped.jsonl")),
        "total_promoted_defects": len(promoted),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in promoted) + ("\n" if promoted else ""), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
