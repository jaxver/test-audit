#!/usr/bin/env python3
"""TypeScript / Vitest mutation worker harness using StrykerJS (perTest coverage).

Uses targeted spans from test-audit --dump-pairs:
  npx --no-install stryker run <cfg> --mutate <file>:<start>-<end>
    --coverageAnalysis perTest --reporters json --concurrency <N>

Streams verified DEFECT / OK records line-by-line to /tmp/ta-scratch-mining/mined_ts_pairs.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from holdout_guard import HoldoutGuard  # noqa: E402

DEFAULT_BIN = Path(os.environ.get("TEST_AUDIT_BIN", "/tmp/ta-scratch-mining/target/release/test-audit"))
DEFAULT_SCRATCH = Path("/tmp/ta-scratch-mining")
PERMISSIVE_LICENSES = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "0BSD",
    "Unlicense",
}
MIN_MUTANTS = 5


def m2_is_running() -> bool:
    proc = subprocess.run(["pgrep", "-f", "m2\\.py"], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def free_ram_gib() -> int:
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemFree:"):
                return int(line.split()[1]) // (1024 * 1024)
    return 0


def detect_vitest_repo(repo_dir: Path) -> tuple[bool, str]:
    pkg_json = repo_dir / "package.json"
    if not pkg_json.is_file():
        return False, "missing_package_json"
    try:
        pkg = json.loads(pkg_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False, "invalid_package_json"

    lic = str(pkg.get("license") or "").strip()
    if lic and lic not in PERMISSIVE_LICENSES:
        return False, f"non_permissive_license:{lic}"

    deps = {**(pkg.get("dependencies") or {}), **(pkg.get("devDependencies") or {})}
    if "vitest" not in deps:
        return False, "no_vitest_dependency"
    return True, "ok"


def build_stryker_config(report_path: Path, *, concurrency: int = 1) -> dict[str, Any]:
    return {
        "testRunner": "vitest",
        "coverageAnalysis": "perTest",
        "reporters": ["json"],
        "jsonReporter": {"fileName": str(report_path)},
        "concurrency": int(concurrency),
        "timeoutMS": 15000,
    }


def build_stryker_cmd(
    config_path: Path,
    sut_file: str,
    span: list[int] | None,
    *,
    concurrency: int = 1,
) -> list[str]:
    mutate_spec = (
        f"{sut_file}:{int(span[0])}-{int(span[1])}"
        if span and len(span) == 2 and span[0] > 0 and span[1] >= span[0]
        else sut_file
    )
    return [
        "npx",
        "--no-install",
        "stryker",
        "run",
        str(config_path),
        "--mutate",
        mutate_spec,
        "--coverageAnalysis",
        "perTest",
        "--reporters",
        "json",
        "--concurrency",
        str(concurrency),
    ]


def parse_stryker_report(
    report: dict[str, Any],
    repo_id: str,
) -> list[dict[str, Any]]:
    """Convert Stryker JSON report (perTest) into per-test verified DEFECT / OK verdicts."""
    test_id_to_meta: dict[str, tuple[str, str]] = {}
    stats_by_test: dict[str, dict[str, int]] = {}

    for test_file, finfo in (report.get("testFiles") or {}).items():
        norm_file = str(test_file).replace("\\", "/")
        for t in finfo.get("tests") or []:
            tid = str(t.get("id", ""))
            name = str(t.get("name", tid))
            key = f"{norm_file}::{name}"
            test_id_to_meta[tid] = (norm_file, name)
            stats_by_test.setdefault(key, {"covered": 0, "killed": 0, "survived": 0, "unique_kills": 0})

    for _file_path, finfo in (report.get("files") or {}).items():
        for m in finfo.get("mutants") or []:
            status = str(m.get("status", "")).lower()
            if status in ("ignored", "compileerror"):
                continue
            covered_ids = list(dict.fromkeys(str(x) for x in (m.get("coveredBy") or [])))
            killed_ids = list(dict.fromkeys(str(x) for x in (m.get("killedBy") or [])))

            for cid in covered_ids:
                meta = test_id_to_meta.get(cid)
                if not meta:
                    continue
                key = f"{meta[0]}::{meta[1]}"
                stats_by_test[key]["covered"] += 1
                if cid not in killed_ids:
                    stats_by_test[key]["survived"] += 1

            for kid in killed_ids:
                meta = test_id_to_meta.get(kid)
                if not meta:
                    continue
                key = f"{meta[0]}::{meta[1]}"
                stats_by_test[key]["killed"] += 1
                if kid not in covered_ids:
                    stats_by_test[key]["covered"] += 1
                if len(killed_ids) == 1:
                    stats_by_test[key]["unique_kills"] += 1

    out: list[dict[str, Any]] = []
    for key, st in sorted(stats_by_test.items()):
        cov = st["covered"]
        killed = st["killed"]
        label: str | None = None
        reason: str
        if cov == 0:
            label = "DEFECT"
            reason = "MOCK_BYPASS_DEFECT"
        elif cov >= MIN_MUTANTS and killed == 0:
            label = "DEFECT"
            reason = f"0_of_{cov}_mutants_killed"
        elif cov >= MIN_MUTANTS and killed >= 1:
            label = "OK"
            reason = f"{killed}_killed_of_{cov}"
        else:
            reason = f"indeterminate_cov={cov}_killed={killed}"
        if label is not None:
            out.append(
                {
                    "repo_id": repo_id,
                    "test_selector": key,
                    "language": "typescript",
                    "label": label,
                    "verdict_reason": reason,
                    "stats": st,
                }
            )
    return out


def run_repo(
    repo_dir: Path,
    repo_id: str,
    binary: Path,
    out_path: Path,
    *,
    concurrency: int = 1,
    limit: int = 20,
    skip_holdout_check: bool = False,
) -> dict[str, Any]:
    ok, reason = detect_vitest_repo(repo_dir)
    if not ok:
        return {"repo_id": repo_id, "skipped": reason, "emitted": 0}

    guard = None if skip_holdout_check else HoldoutGuard(print_summary=False)
    proc = subprocess.run(
        [str(binary), "--root", str(repo_dir), "--dump-pairs", "--repo-id", repo_id],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    records = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    ts_records = [r for r in records if r.get("language") == "typescript" and r.get("sut_file_path")]
    if guard is not None:
        ts_records = [
            r for r in ts_records if guard.reject_reason(r, exclude_dev_modules=True, check_word_sut=False) is None
        ]

    # Deduplicate target spans so Stryker runs once per (sut_file, line_span)
    targets: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for rec in ts_records:
        sp = rec.get("sut_line_span") or [0, 0]
        key = (rec["sut_file_path"], int(sp[0]), int(sp[1]))
        targets.setdefault(key, []).append(rec)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    emitted = 0
    for (sut_file, start, end), group in list(targets.items())[:limit]:
        by_sel = {r["test_selector"]: r for r in group}
        with tempfile.TemporaryDirectory(prefix="tsmut_") as tmp:
            tmp_dir = Path(tmp)
            report_path = tmp_dir / "stryker_report.json"
            cfg_path = tmp_dir / "stryker.config.json"
            cfg_path.write_text(
                json.dumps(build_stryker_config(report_path, concurrency=concurrency), indent=2),
                encoding="utf-8",
            )
            span = [start, end] if start > 0 and end >= start else None
            cmd = build_stryker_cmd(cfg_path, sut_file, span, concurrency=concurrency)
            subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True, check=False, timeout=900)
            if not report_path.is_file():
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
            rows = parse_stryker_report(report, repo_id)
            with open(out_path, "a", encoding="utf-8") as fh:
                for row in rows:
                    rec = by_sel.get(row["test_selector"])
                    if rec is not None:
                        row["record"] = rec
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    emitted += 1

    return {"repo_id": repo_id, "targets": min(len(targets), limit), "emitted": emitted}


def main() -> None:
    parser = argparse.ArgumentParser(description="TypeScript/Vitest StrykerJS mutation harness")
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_SCRATCH / "mined_ts_pairs.jsonl")
    parser.add_argument("--concurrency", type=int, default=0, help="0=auto (1 if M2 running else 4)")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--skip-holdout-check", action="store_true")
    args = parser.parse_args()

    conc = args.concurrency
    if conc <= 0:
        conc = 1 if (m2_is_running() or free_ram_gib() <= 20) else 4
    elif conc > 1 and m2_is_running():
        print(f"[warn] M2 running; clamping --concurrency from {conc} to 1", flush=True)
        conc = 1

    rid = args.repo_id or args.repo_dir.name
    summary = run_repo(
        args.repo_dir,
        rid,
        args.binary,
        args.out,
        concurrency=conc,
        limit=args.limit,
        skip_holdout_check=args.skip_holdout_check,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
