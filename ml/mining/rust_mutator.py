#!/usr/bin/env python3
"""Rust mutation worker harness (cargo-mutants + optional cargo llvm-cov covered-line filter).

Enforces:
- HoldoutGuard rejection before mutating any repo/module.
- CARGO_BUILD_JOBS=2 and --jobs 1 when M2 is active or free RAM <= 20 GiB.
- Line-by-line streaming to /tmp/ta-scratch-mining/mined_rust_pairs.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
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


def has_cargo_subcommand(sub: str) -> bool:
    proc = subprocess.run(["cargo", sub, "--version"], capture_output=True, text=True, check=False)
    return proc.returncode == 0


def collect_llvm_cov_lines(repo_dir: Path, test_selector: str, build_jobs: int = 2) -> dict[str, set[int]] | None:
    """Return {rel_path: covered_lines} via cargo llvm-cov if installed, else None."""
    if not has_cargo_subcommand("llvm-cov"):
        print(
            "[rust] cargo-llvm-cov not installed; install with: "
            "rustup component add llvm-tools-preview && cargo install cargo-llvm-cov",
            flush=True,
        )
        return None
    env = {**os.environ, "CARGO_BUILD_JOBS": str(build_jobs)}
    cmd = [
        "cargo",
        "llvm-cov",
        "--json",
        "--summary-only=false",
        "--",
        "--exact",
        test_selector,
    ]
    proc = subprocess.run(cmd, cwd=repo_dir, env=env, capture_output=True, text=True, check=False, timeout=600)
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    covered: dict[str, set[int]] = {}
    root_resolved = repo_dir.resolve()
    for entry in data.get("data") or []:
        for file_obj in entry.get("files") or []:
            fname = file_obj.get("filename", "")
            p = Path(fname).resolve()
            if root_resolved not in p.parents:
                continue
            rel = str(p.relative_to(root_resolved))
            lines = set()
            for seg in file_obj.get("segments") or []:
                # llvm-cov segment format: [line, col, count, has_count, is_region_entry, is_gap]
                if len(seg) >= 4 and seg[3] and seg[2] > 0:
                    lines.add(int(seg[0]))
            if lines:
                covered[rel] = lines
    return covered


def build_cargo_mutants_cmd(
    sut_file: str,
    fn_name: str | None,
    test_selector: str,
    out_dir: Path,
    *,
    jobs: int = 1,
    list_only: bool = False,
) -> list[str]:
    cmd = ["cargo", "mutants", "--file", sut_file, "--json"]
    if fn_name:
        short = fn_name.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
        if short and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", short):
            cmd += ["--re", rf"\b{re.escape(short)}\b"]
    if list_only:
        cmd.append("--list")
    else:
        cmd += ["-o", str(out_dir), "--jobs", str(jobs), "--", "--exact", test_selector]
    return cmd


def parse_outcomes(
    outcomes_path: Path,
    covered_lines: dict[str, set[int]] | None = None,
) -> tuple[str | None, str, dict[str, Any]]:
    data = json.loads(outcomes_path.read_text(encoding="utf-8"))
    outcomes = data.get("outcomes") or []
    caught = missed = timeout = unviable = 0
    filtered_out = 0
    for item in outcomes:
        scenario = item.get("scenario")
        if not isinstance(scenario, dict) or "Mutant" not in scenario:
            continue
        m = scenario["Mutant"]
        if covered_lines is not None:
            mfile = str(m.get("file", "")).replace("\\", "/")
            line = ((m.get("span") or {}).get("start") or {}).get("line")
            if line is not None and line not in covered_lines.get(mfile, set()):
                filtered_out += 1
                continue
        summ = item.get("summary", "")
        if summ == "CaughtMutant":
            caught += 1
        elif summ == "MissedMutant":
            missed += 1
        elif summ == "Timeout":
            timeout += 1
        elif summ == "Unviable":
            unviable += 1

    valid = caught + missed + timeout
    stats = {
        "valid": valid,
        "caught": caught,
        "missed": missed,
        "timeout": timeout,
        "unviable": unviable,
        "filtered_uncovered": filtered_out,
    }
    if covered_lines is not None and valid == 0 and filtered_out > 0:
        return "DEFECT", "MOCK_BYPASS_DEFECT", stats
    if valid >= MIN_MUTANTS and caught == 0 and timeout == 0:
        return "DEFECT", f"0_of_{valid}_mutants_caught", stats
    if valid >= MIN_MUTANTS and caught >= 1:
        return "OK", f"{caught}_caught_of_{valid}", stats
    return None, f"indeterminate_valid={valid}_caught={caught}", stats


def clone_shallow(repo_url: str, dest: Path) -> None:
    if (dest / ".git").exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(dest)],
        check=True,
        timeout=300,
    )


def run_repo(
    repo_dir: Path,
    repo_id: str,
    binary: Path,
    out_path: Path,
    *,
    jobs: int = 1,
    build_jobs: int = 2,
    list_only: bool = False,
    limit: int = 20,
    skip_holdout_check: bool = False,
) -> dict[str, Any]:
    if not skip_holdout_check:
        guard = HoldoutGuard(print_summary=False)
    else:
        guard = None

    proc = subprocess.run(
        [str(binary), "--root", str(repo_dir), "--dump-pairs", "--repo-id", repo_id],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    records = [
        json.loads(line)
        for line in proc.stdout.splitlines()
        if line.strip()
    ]
    rust_records = [r for r in records if r.get("language") == "rust" and r.get("sut_file_path")]
    if guard is not None:
        rust_records = [
            r for r in rust_records if guard.reject_reason(r, exclude_dev_modules=True, check_word_sut=False) is None
        ]
    rust_records = rust_records[:limit]

    env = {**os.environ, "CARGO_BUILD_JOBS": str(build_jobs)}
    results = []
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for rec in rust_records:
        sut_file = rec["sut_file_path"]
        fn_sym = None
        if rec.get("resolved_sut"):
            primary = [s for s in rec["resolved_sut"] if s.get("path") == sut_file]
            if primary:
                fn_sym = primary[0]["symbol"]

        if list_only:
            cmd = build_cargo_mutants_cmd(
                sut_file, fn_sym, rec["test_selector"], Path("/tmp"), jobs=1, list_only=True
            )
            p = subprocess.run(cmd, cwd=repo_dir, env=env, capture_output=True, text=True, check=False, timeout=180)
            mutants = []
            if p.returncode == 0 and p.stdout.strip():
                try:
                    mutants = json.loads(p.stdout)
                except json.JSONDecodeError:
                    mutants = []
            results.append({
                "repo_id": repo_id,
                "test_selector": rec["test_selector"],
                "sut_file": sut_file,
                "fn_sym": fn_sym,
                "mutant_count": len(mutants) if isinstance(mutants, list) else 0,
                "exit_code": p.returncode,
            })
            continue

        covered = collect_llvm_cov_lines(repo_dir, rec["test_selector"], build_jobs=build_jobs)
        with tempfile.TemporaryDirectory(prefix="rsmut_") as tmp:
            mut_out = Path(tmp) / "mutants.out"
            cmd = build_cargo_mutants_cmd(
                sut_file, fn_sym, rec["test_selector"], mut_out, jobs=jobs, list_only=False
            )
            subprocess.run(cmd, cwd=repo_dir, env=env, capture_output=True, text=True, check=False, timeout=900)
            outcomes_json = mut_out / "outcomes.json"
            if not outcomes_json.is_file():
                continue
            label, reason, stats = parse_outcomes(outcomes_json, covered_lines=covered)
            if label is not None:
                row = {
                    "repo_id": repo_id,
                    "test_selector": rec["test_selector"],
                    "language": "rust",
                    "label": label,
                    "verdict_reason": reason,
                    "stats": stats,
                    "record": rec,
                }
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                results.append(row)

    return {
        "repo_id": repo_id,
        "rust_records_selected": len(rust_records),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rust cargo-mutants + llvm-cov worker harness")
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_SCRATCH / "mined_rs_pairs.jsonl")
    parser.add_argument("--jobs", type=int, default=0, help="0=auto (1 if M2 running else 4)")
    parser.add_argument("--build-jobs", type=int, default=2)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--skip-holdout-check", action="store_true")
    args = parser.parse_args()

    if not shutil.which("cargo"):
        raise SystemExit("cargo not found")
    jobs = args.jobs
    if jobs <= 0:
        jobs = 1 if (m2_is_running() or free_ram_gib() <= 20) else 4
    elif jobs > 1 and m2_is_running():
        print(f"[warn] M2 running; clamping --jobs from {jobs} to 1", flush=True)
        jobs = 1

    rid = args.repo_id or args.repo_dir.name
    summary = run_repo(
        args.repo_dir,
        rid,
        args.binary,
        args.out,
        jobs=jobs,
        build_jobs=args.build_jobs,
        list_only=args.list_only,
        limit=args.limit,
        skip_holdout_check=args.skip_holdout_check,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
