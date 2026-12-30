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
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import py_mutator  # noqa: E402


def readjudicate_python_skipped(path: Path, promoted: list[dict[str, Any]]) -> dict[str, int]:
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
        lbl, new_rsn, st = py_mutator.classify_case_verdict(ms, row.get("record"))
        if lbl == "DEFECT":
            counts[f"promoted_{new_rsn}"] += 1
            out = dict(row)
            out["label"] = lbl
            out["verdict_reason"] = new_rsn
            out["prior_reason"] = rsn
            out["stats"] = st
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-adjudicate ambiguous_partial_kill backlog under (S, A, C)")
    parser.add_argument("--mined-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/tmp/ta-scratch-mining/v2_backlog_promoted.jsonl"))
    args = parser.parse_args()

    promoted: list[dict[str, Any]] = []
    report = {
        "py_local": readjudicate_python_skipped(_find_skipped(args.mined_root, "mined_py_skipped.jsonl"), promoted),
        "py_aidev": readjudicate_python_skipped(_find_skipped(args.mined_root, "mined_py_aidev_skipped.jsonl"), promoted),
        "ts_wave2": count_needs_rerun(_find_skipped(args.mined_root, "mined_ts_w2_skipped.jsonl")),
        "rs_wave2": count_needs_rerun(_find_skipped(args.mined_root, "mined_rs_skipped.jsonl")),
        "total_promoted_defects": len(promoted),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in promoted) + ("\n" if promoted else ""), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
