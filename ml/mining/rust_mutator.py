#!/usr/bin/env python3
"""Rust mutation worker harness (cargo-mutants + mandatory cargo llvm-cov covered-line filter).

Enforces:
- HoldoutGuard rejection before mutating any repo/module.
- Mandatory cargo llvm-cov covered-line filtering (never labels DEFECT from uncovered lines).
- Mock-bypass guard (requires mock evidence to emit MOCK_BYPASS_DEFECT).
- Aligned value/branch kill rubric (>=3 covered & 0 caught -> DEFECT; >=50% with >=2 when >=3 -> OK; else SKIP).
- Optional network-isolated Docker sandbox (--sandbox-docker) after host `cargo fetch`.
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
DEFAULT_DOCKER_IMAGE = os.environ.get("TEST_AUDIT_DOCKER_IMAGE", "postgres:17")
MIN_VB_MUTANTS = 3
MIN_ZERO_KILL_MUTANTS = 2
MIN_BOUNDARY_EQ_VB = 6
RUST_MOCK_RE = re.compile(r"\b(mock|Mock|wiremock|mockito|mockall)\b")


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


def has_rust_mocks(rec: dict[str, Any] | None) -> bool:
    if not rec:
        return False
    if int((rec.get("static_signals") or {}).get("mock_setups", 0)) >= 1:
        return True
    blob = rec.get("test_code_normalized", "") + "\n" + "\n".join(rec.get("inlined_helpers") or [])
    return RUST_MOCK_RE.search(blob) is not None


def _run_cmd(
    argv: list[str],
    repo_dir: Path,
    *,
    build_jobs: int = 2,
    timeout_sec: int = 600,
    sandbox_docker: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    extra_mounts: list[tuple[Path, str, bool]] | None = None,
) -> subprocess.CompletedProcess[str]:
    if not sandbox_docker:
        env = {**os.environ, "CARGO_BUILD_JOBS": str(build_jobs)}
        return subprocess.run(argv, cwd=repo_dir, env=env, capture_output=True, text=True, check=False, timeout=timeout_sec)

    cargo_home = Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo")))
    rustup_home = Path(os.environ.get("RUSTUP_HOME", str(Path.home() / ".rustup")))
    repo_res = repo_dir.resolve()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:exec,mode=1777",
        "--memory",
        "2048m",
        "--memory-swap",
        "2048m",
        "--pids-limit",
        "512",
        "--cpus",
        "2",
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        "-w",
        str(repo_res),
        "--entrypoint",
        "/usr/bin/timeout",
        "-v",
        "/usr:/usr:ro",
        "-v",
        "/lib:/lib:ro",
        "-v",
        "/etc/alternatives:/etc/alternatives:ro",
        "-v",
        "/etc/ld.so.cache:/etc/ld.so.cache:ro",
        "-v",
        f"{cargo_home}:/opt/cargo:ro",
        "-v",
        f"{rustup_home}:/opt/rustup:ro",
        "-v",
        f"{repo_res}:{repo_res}",
        "-e",
        "HOME=/tmp",
        "-e",
        "CARGO_HOME=/opt/cargo",
        "-e",
        "RUSTUP_HOME=/opt/rustup",
        "-e",
        "CARGO_NET_OFFLINE=true",
        "-e",
        f"CARGO_BUILD_JOBS={build_jobs}",
        "-e",
        "PATH=/opt/cargo/bin:/usr/bin:/bin",
    ]
    for host_p, cont_p, ro in extra_mounts or []:
        mode = ":ro" if ro else ""
        cmd += ["-v", f"{host_p.resolve()}:{cont_p}{mode}"]
    cmd += [docker_image, "-k", "5", str(timeout_sec), *argv]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_sec + 30)


def collect_llvm_cov_lines(
    repo_dir: Path,
    test_selector: str,
    *,
    build_jobs: int = 2,
    sandbox_docker: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
) -> dict[str, set[int]] | None:
    """Return {rel_path: covered_lines} via mandatory cargo llvm-cov, or None on failure."""
    if not has_cargo_subcommand("llvm-cov"):
        raise RuntimeError(
            "cargo-llvm-cov is mandatory for Rust mutation mining. Install with: "
            "rustup component add llvm-tools-preview && cargo install cargo-llvm-cov --locked"
        )
    with tempfile.TemporaryDirectory(prefix="rscov_") as tmp:
        cov_out = Path(tmp) / "cov.json"
        # Use --output-path so cargo compiler output never pollutes JSON stdout
        cmd = [
            "cargo",
            "llvm-cov",
            "--no-clean",
            "--json",
            "--output-path",
            "/covout/cov.json" if sandbox_docker else str(cov_out),
            "--",
            "--exact",
            test_selector,
        ]
        mounts = [(Path(tmp), "/covout", False)] if sandbox_docker else None
        proc = _run_cmd(
            cmd,
            repo_dir,
            build_jobs=build_jobs,
            timeout_sec=600,
            sandbox_docker=sandbox_docker,
            docker_image=docker_image,
            extra_mounts=mounts,
        )
        if proc.returncode != 0 or not cov_out.is_file():
            # Retry scoped to --lib for unit tests inside src/
            cmd_lib = [
                "cargo",
                "llvm-cov",
                "--no-clean",
                "--lib",
                "--json",
                "--output-path",
                "/covout/cov.json" if sandbox_docker else str(cov_out),
                "--",
                "--exact",
                test_selector,
            ]
            proc2 = _run_cmd(
                cmd_lib,
                repo_dir,
                build_jobs=build_jobs,
                timeout_sec=600,
                sandbox_docker=sandbox_docker,
                docker_image=docker_image,
                extra_mounts=mounts,
            )
            if proc2.returncode != 0 or not cov_out.is_file():
                return None
        try:
            data = json.loads(cov_out.read_text(encoding="utf-8"))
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
            # Parse llvm-cov segments: [line, col, count, has_count, is_region_entry, is_gap]
            # A region covers lines from entry to next segment with count > 0.
            segs = file_obj.get("segments") or []
            lines: set[int] = set()
            for idx, seg in enumerate(segs):
                if len(seg) >= 4 and seg[3] and seg[2] > 0:
                    start_l = int(seg[0])
                    if idx + 1 < len(segs):
                        end_l = int(segs[idx + 1][0])
                        if end_l >= start_l and (end_l - start_l) <= 200:
                            lines.update(range(start_l, end_l + 1))
                        else:
                            lines.add(start_l)
                    else:
                        lines.add(start_l)
            if lines:
                covered[rel] = lines
    return covered


def build_cargo_mutants_cmd(
    sut_file: str,
    fn_name: str | None,
    test_selector: str,
    out_dir: str,
    *,
    jobs: int = 1,
    list_only: bool = False,
    in_place: bool = False,
) -> list[str]:
    cmd = ["cargo", "mutants", "--file", sut_file, "--json"]
    if fn_name:
        short = fn_name.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
        if short and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", short):
            cmd += ["--re", rf"\b{re.escape(short)}\b"]
    if list_only:
        cmd.append("--list")
    elif in_place:
        cmd += ["--in-place", "-o", out_dir, "--", test_selector, "--", "--exact"]
    else:
        cmd += ["-o", out_dir, "--jobs", str(jobs), "--", test_selector, "--", "--exact"]
    return cmd


def parse_outcomes(
    outcomes_path: Path,
    covered_lines: dict[str, set[int]] | None,
    rec: dict[str, Any] | None = None,
) -> tuple[str | None, str, dict[str, Any]]:
    """Classify cargo-mutants outcomes with mandatory covered-line filtering & aligned rubric."""
    if covered_lines is None:
        return None, "llvm_cov_failed", {"valid": 0, "caught": 0, "missed": 0, "timeout": 0, "filtered_uncovered": 0}

    data = json.loads(outcomes_path.read_text(encoding="utf-8"))
    outcomes = data.get("outcomes") or []
    caught = missed = timeout = unviable = filtered_out = 0
    vb_valid = vb_kills = ret_valid = ret_survived = del_valid = del_kills = 0
    for item in outcomes:
        scenario = item.get("scenario")
        if not isinstance(scenario, dict) or "Mutant" not in scenario:
            continue
        m = scenario["Mutant"]
        mfile = str(m.get("file", "")).replace("\\", "/")
        line = ((m.get("span") or {}).get("start") or {}).get("line")
        if line is None or line not in covered_lines.get(mfile, set()):
            filtered_out += 1
            continue
        summ = item.get("summary", "")
        if summ == "Unviable":
            unviable += 1
            continue
        if summ not in ("CaughtMutant", "MissedMutant", "Timeout"):
            continue
        killed = summ in ("CaughtMutant", "Timeout")
        if summ == "CaughtMutant":
            caught += 1
        elif summ == "MissedMutant":
            missed += 1
        elif summ == "Timeout":
            timeout += 1

        genre = str(m.get("genre") or "")
        repl = str(m.get("replacement") or "").strip()
        is_del = genre == "FnValue" and repl == "()"
        is_ret = genre == "FnValue" and repl != "()"
        if is_del:
            del_valid += 1
            if killed:
                del_kills += 1
        else:
            vb_valid += 1
            if killed:
                vb_kills += 1
        if is_ret:
            ret_valid += 1
            if not killed:
                ret_survived += 1

    valid = caught + missed + timeout
    total_kills = caught + timeout
    stats = {
        "valid": valid,
        "caught": caught,
        "missed": missed,
        "timeout": timeout,
        "total_kills": total_kills,
        "vb_valid": vb_valid,
        "vb_kills": vb_kills,
        "ret_valid": ret_valid,
        "ret_survived": ret_survived,
        "del_valid": del_valid,
        "del_kills": del_kills,
        "unviable": unviable,
        "filtered_uncovered": filtered_out,
        "kill_rate": round(total_kills / valid, 4) if valid else None,
    }

    if valid == 0 and filtered_out > 0:
        if has_rust_mocks(rec):
            return "DEFECT", "MOCK_BYPASS_DEFECT", stats
        return None, "sut_unreached_no_mocks", stats
    # Vacuous zero-kill floor
    if total_kills == 0 and (valid >= MIN_ZERO_KILL_MUTANTS or ret_valid >= 1):
        return "DEFECT", "VACUOUS_ZERO_KILL", stats
    # 0 value/branch kills with boundary-equivalence guard when deletion mutants died
    if vb_valid >= MIN_VB_MUTANTS and vb_kills == 0:
        if total_kills == 0 or ret_survived >= 1 or vb_valid >= MIN_BOUNDARY_EQ_VB:
            return "DEFECT", f"0_of_{vb_valid}_covered_value_branch_caught", stats
        return None, f"ambiguous_boundary_equivalence_vb=0/{vb_valid}_del_kills={del_kills}", stats
    if vb_valid >= 1:
        if vb_valid <= 2 and vb_kills == vb_valid:
            return "OK", f"{vb_kills}_of_{vb_valid}_covered_mutants_caught", stats
        if vb_valid >= MIN_VB_MUTANTS and vb_kills >= 2 and (vb_kills / vb_valid) >= 0.5:
            return "OK", f"{vb_kills}_of_{vb_valid}_covered_mutants_caught", stats
        if vb_kills >= 1:
            return None, f"ambiguous_partial_kill={vb_kills}/{vb_valid}", stats
    if total_kills >= 1:
        return None, f"ambiguous_partial_kill_total={total_kills}/{valid}", stats
    return None, f"indeterminate_valid={valid}_kills={total_kills}", stats


def _load_aidev_holdout(path: Path | None) -> set[str]:
    if not path or not path.is_file():
        return set()
    return {l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}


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
    sandbox_docker: bool = False,
    in_place: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    aidev_holdout: Path | None = None,
    skip_holdout_check: bool = False,
) -> dict[str, Any]:
    if repo_id in _load_aidev_holdout(aidev_holdout):
        return {"repo_id": repo_id, "skipped": "aidev_holdout_repo", "emitted": 0}
    if not list_only and not has_cargo_subcommand("llvm-cov"):
        raise RuntimeError(
            "cargo-llvm-cov is required. Install with: "
            "rustup component add llvm-tools-preview && cargo install cargo-llvm-cov --locked"
        )
    guard = None if skip_holdout_check else HoldoutGuard(print_summary=False)

    proc = subprocess.run(
        [str(binary), "--root", str(repo_dir), "--dump-pairs", "--repo-id", repo_id],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    records = [json.loads(line) for line in proc.stdout.split("\n") if line.strip()]
    rust_records = [r for r in records if r.get("language") == "rust" and r.get("sut_file_path")]
    if guard is not None:
        rust_records = [
            r for r in rust_records if guard.reject_reason(r, exclude_dev_modules=True, check_word_sut=False) is None
        ]
    rust_records = rust_records[:limit]

    results = []
    skipped = []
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
                sut_file, fn_sym, rec["test_selector"], "/tmp", jobs=1, list_only=True
            )
            p = _run_cmd(cmd, repo_dir, build_jobs=build_jobs, timeout_sec=180, sandbox_docker=sandbox_docker, docker_image=docker_image)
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

        covered = collect_llvm_cov_lines(
            repo_dir,
            rec["test_selector"],
            build_jobs=build_jobs,
            sandbox_docker=sandbox_docker,
            docker_image=docker_image,
        )
        if covered is None:
            skipped.append({"test_selector": rec["test_selector"], "reason": "llvm_cov_failed"})
            continue

        sut_cov_lines = covered.get(sut_file, set())
        if not sut_cov_lines:
            if has_rust_mocks(rec):
                row = {
                    "repo_id": repo_id,
                    "test_selector": rec["test_selector"],
                    "language": "rust",
                    "label": "DEFECT",
                    "verdict_reason": "MOCK_BYPASS_DEFECT",
                    "stats": {"covered_sut_lines": 0},
                    "record": rec,
                }
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                results.append(row)
            else:
                skipped.append({"test_selector": rec["test_selector"], "reason": "sut_unreached_no_mocks"})
            continue

        with tempfile.TemporaryDirectory(prefix="rsmut_") as tmp:
            mut_out = Path(tmp) / "mutants.out"
            out_arg = "/mutout/mutants.out" if sandbox_docker else str(mut_out)
            cmd = build_cargo_mutants_cmd(
                sut_file,
                fn_sym,
                rec["test_selector"],
                out_arg,
                jobs=jobs,
                list_only=False,
                in_place=in_place,
            )
            mounts = [(Path(tmp), "/mutout", False)] if sandbox_docker else None
            _run_cmd(cmd, repo_dir, build_jobs=build_jobs, timeout_sec=900, sandbox_docker=sandbox_docker, docker_image=docker_image, extra_mounts=mounts)
            outcomes_json = mut_out / "outcomes.json"
            if not outcomes_json.is_file():
                alt = mut_out / "mutants.out" / "outcomes.json"
                if alt.is_file():
                    outcomes_json = alt
                else:
                    skipped.append({"test_selector": rec["test_selector"], "reason": "no_outcomes_json"})
                    continue
            label, reason, stats = parse_outcomes(outcomes_json, covered_lines=covered, rec=rec)
            stats["covered_sut_lines"] = len(sut_cov_lines)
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
            else:
                skipped.append({"test_selector": rec["test_selector"], "reason": reason, "stats": stats})

    return {
        "repo_id": repo_id,
        "rust_records_total": len([r for r in records if r.get("language") == "rust"]),
        "rust_records_selected": len(rust_records),
        "emitted": len(results),
        "skipped": skipped,
        "results": results if list_only else [{"test_selector": r["test_selector"], "label": r["label"], "reason": r["verdict_reason"], "stats": r["stats"]} for r in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rust cargo-mutants + mandatory llvm-cov worker harness")
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_SCRATCH / "mined_rs_pairs.jsonl")
    parser.add_argument("--jobs", type=int, default=0, help="0=auto (1 if training active else 4)")
    parser.add_argument("--build-jobs", type=int, default=2)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--in-place", action="store_true", help="Mutate scratch clone in-place to reuse target/")
    parser.add_argument("--sandbox-docker", action="store_true")
    parser.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    parser.add_argument("--aidev-holdout", type=Path, default=None)
    parser.add_argument("--skip-holdout-check", action="store_true")
    args = parser.parse_args()

    if not shutil.which("cargo"):
        raise SystemExit("cargo not found")
    jobs = args.jobs
    if jobs <= 0:
        jobs = 1 if (m2_is_running() or free_ram_gib() <= 20) else 4
    elif jobs > 1 and m2_is_running():
        print(f"[warn] training running; clamping --jobs from {jobs} to 1", flush=True)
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
        sandbox_docker=args.sandbox_docker,
        in_place=args.in_place,
        docker_image=args.docker_image,
        aidev_holdout=args.aidev_holdout,
        skip_holdout_check=args.skip_holdout_check,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
