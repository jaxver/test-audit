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
import hashlib
import json
import os
import random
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
from rust_schemata import (  # noqa: E402
    SchemataOutcome,
    build_cargo_no_run_cmd,
    build_kill_matrix,
    build_rust_binary_test_cmd,
    build_rust_env,
    classify_benign_rust_mutant,
    crate_package_name,
    detect_crate_root,
    filter_mutants_by_reachability,
    load_reached_site_ids,
    panic_in_test_span,
    run_schemata_for_test,
    run_schemata_matrix_for_tests,
    serialize_kill_matrix,
)
from sac_verdict import attach_sac_metadata, classify_sac, taint_suspicion_score  # noqa: E402

RUST_ASSERT_LOG_RE = re.compile(
    r"(assertion\s+.*failed|panicked at.*assert|left:\s|right:\s|assert_eq|assert_ne|assert_matches|should\s+panic|did\s+not\s+panic|expected\s+panic|panicked\s+at.*tests?/)",
    re.IGNORECASE,
)
RUST_1_PASSED_RE = re.compile(r"\b1 passed;\s*0 failed\b")

DEFAULT_BIN = Path(os.environ.get("TEST_AUDIT_BIN", Path(__file__).resolve().parents[2] / "target" / "release" / "test-audit"))
DEFAULT_SCRATCH = Path(os.environ.get("TEST_AUDIT_WORK_DIR", Path(tempfile.gettempdir()) / "test-audit-work"))
DEFAULT_DOCKER_IMAGE = os.environ.get("TEST_AUDIT_DOCKER_IMAGE", "postgres:17")
MIN_VB_MUTANTS = 3
MIN_ZERO_KILL_MUTANTS = 2
MIN_BOUNDARY_EQ_VB = 6
RUST_MOCK_RE = re.compile(r"\b(mock|Mock|wiremock|mockito|mockall)\b")
RUST_WEAK_MATCHER_RE = re.compile(r"\b(is_ok|is_some|is_err|is_none)\s*\(\)")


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


def _recent_git_files(repo_dir: Path, n_commits: int = 15) -> set[str]:
    try:
        proc = subprocess.run(
            ["git", "log", f"-n{int(n_commits)}", "--name-only", "--pretty=format:"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except Exception:
        return set()
    if proc.returncode != 0:
        return set()
    return {line.strip().replace("\\", "/") for line in proc.stdout.split("\n") if line.strip()}


def suspicion_score(rec: dict[str, Any], recent_files: set[str]) -> float:
    score = taint_suspicion_score(rec, recent_files)
    if RUST_WEAK_MATCHER_RE.search(rec.get("test_code_normalized", "")):
        score += 1.5
    return score


def _select_with_control(
    items: list[tuple[float, str, Any]],
    limit: int,
    seed: str,
    selection_mode: str = "suspicious",
) -> list[tuple[str, Any]]:
    if not items or limit <= 0:
        return []
    if selection_mode == "random":
        rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16))
        ordered_key = sorted(items, key=lambda x: x[1])
        picked = ordered_key if len(ordered_key) <= limit else rng.sample(ordered_key, limit)
        return [("holdout_random", x[2]) for x in picked]
    ordered = sorted(items, key=lambda x: (-x[0], x[1]))
    if len(ordered) <= limit:
        return [("suspicious", x[2]) for x in ordered]
    n_susp = round(limit * 0.85)
    if limit >= 4:
        n_susp = min(n_susp, limit - 1)
    n_susp = max(0, min(n_susp, len(ordered)))
    selected: list[tuple[str, Any]] = [("suspicious", x[2]) for x in ordered[:n_susp]]
    rest = ordered[n_susp:]
    n_ctrl = min(limit - n_susp, len(rest))
    if n_ctrl > 0:
        rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16))
        picked_ctrl = rng.sample(rest, n_ctrl)
        selected.extend(("random_control", x[2]) for x in picked_ctrl)
    return selected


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
        env = build_rust_env(build_jobs)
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
        "CARGO_INCREMENTAL=1",
        "-e",
        "RUSTFLAGS=-C debuginfo=0",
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


def _clean_prof_files(repo_dir: Path) -> None:
    target_dir = repo_dir / "target"
    if not target_dir.is_dir():
        return
    for pat in ("*.profraw", "*.profdata"):
        for p in target_dir.rglob(pat):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                continue


def collect_llvm_cov_lines(
    repo_dir: Path,
    test_selector: str,
    *,
    build_jobs: int = 2,
    sandbox_docker: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    package_name: str | None = None,
) -> dict[str, set[int]] | None:
    """Return {rel_path: covered_lines} via mandatory cargo llvm-cov, or None on failure."""
    if not has_cargo_subcommand("llvm-cov"):
        raise RuntimeError(
            "cargo-llvm-cov is mandatory for Rust mutation mining. Install with: "
            "rustup component add llvm-tools-preview && cargo install cargo-llvm-cov --locked"
        )
    pkg_args = ["-p", package_name] if package_name else []
    with tempfile.TemporaryDirectory(prefix="rscov_") as tmp:
        cov_out = Path(tmp) / "cov.json"
        _clean_prof_files(repo_dir)
        # Use --output-path so cargo compiler output never pollutes JSON stdout
        cmd = [
            "cargo",
            "llvm-cov",
            *pkg_args,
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
        ok_first = (
            proc.returncode == 0
            and cov_out.is_file()
            and RUST_1_PASSED_RE.search(proc.stdout + proc.stderr) is not None
        )
        if not ok_first:
            cov_out.unlink(missing_ok=True)
            _clean_prof_files(repo_dir)
            # Retry scoped to --lib for unit tests inside src/
            cmd_lib = [
                "cargo",
                "llvm-cov",
                *pkg_args,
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
            ok_second = (
                proc2.returncode == 0
                and cov_out.is_file()
                and RUST_1_PASSED_RE.search(proc2.stdout + proc2.stderr) is not None
            )
            if not ok_second:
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
            # A segment with count > 0 covers through the line before a next segment
            # that starts at that boundary with has_count=True and count=0.
            segs = file_obj.get("segments") or []
            lines: set[int] = set()
            for idx, seg in enumerate(segs):
                if not (len(seg) >= 4 and seg[3] and seg[2] > 0):
                    continue
                start_l = int(seg[0])
                if idx + 1 >= len(segs):
                    lines.add(start_l)
                    continue
                nxt = segs[idx + 1]
                end_l = int(nxt[0])
                if end_l < start_l or (end_l - start_l) > 200:
                    lines.add(start_l)
                    continue
                if end_l == start_l:
                    lines.add(start_l)
                    continue
                nxt_has_count = len(nxt) >= 4 and bool(nxt[3])
                nxt_count = int(nxt[2]) if len(nxt) >= 3 else 0
                if nxt_has_count and nxt_count == 0:
                    lines.update(range(start_l, end_l))
                else:
                    lines.update(range(start_l, end_l + 1))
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
    package_name: str | None = None,
) -> list[str]:
    cmd = ["cargo", "mutants"]
    if package_name:
        cmd += ["-p", package_name]
    cmd += ["--file", sut_file, "--json"]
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


def _classify_rust_kill(
    item: dict[str, Any],
    outcomes_dir: Path,
    is_del: bool,
    *,
    test_file: str = "",
    test_span: list[int] | None = None,
) -> str:
    if item.get("summary") == "Timeout":
        return "C"
    log_rel = item.get("log_path")
    if isinstance(log_rel, str) and log_rel:
        for base in (outcomes_dir, outcomes_dir.parent):
            lp = base / log_rel
            if lp.is_file():
                try:
                    txt = lp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    break
                if RUST_ASSERT_LOG_RE.search(txt) or panic_in_test_span(txt, test_file, test_span):
                    return "A"
                return "C"
    # Fallback if log_path absent
    return "C" if is_del else "A"


def parse_outcomes(
    outcomes_path: Path,
    covered_lines: dict[str, set[int]] | None,
    rec: dict[str, Any] | None = None,
) -> tuple[str | None, str, dict[str, Any]]:
    """Classify cargo-mutants outcomes with mandatory covered-line filtering & (S, A, C) rubric."""
    if covered_lines is None:
        return None, "llvm_cov_failed", {"valid": 0, "caught": 0, "missed": 0, "timeout": 0, "filtered_uncovered": 0, "S": 0, "A": 0, "C": 0, "all_mutant_outcomes": []}

    data = json.loads(outcomes_path.read_text(encoding="utf-8"))
    outcomes = data.get("outcomes") or []
    caught = missed = timeout = unviable = filtered_out = 0
    vb_valid = vb_kills = ret_valid = ret_survived = del_valid = del_kills = del_assert_kills = 0
    s_cnt = a_cnt = c_cnt = 0
    surviving_diffs: list[dict[str, Any]] = []
    all_outcomes: list[dict[str, Any]] = []
    outcomes_dir = outcomes_path.parent
    test_file = str((rec or {}).get("file_path") or "")
    test_span = (rec or {}).get("span")
    sut_spans_by_file: dict[str, set[int]] = {}
    for s_entry in list((rec or {}).get("resolved_sut") or []) + list((rec or {}).get("resolved_sut_callees") or []):
        sp = s_entry.get("line_span")
        spath = str(s_entry.get("path") or "").replace("\\", "/")
        if sp and len(sp) == 2 and spath:
            sut_spans_by_file.setdefault(spath, set()).update(range(int(sp[0]), int(sp[1]) + 1))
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
        sp_set = sut_spans_by_file.get(mfile)
        if not sp_set:
            for spath, svals in sut_spans_by_file.items():
                if spath.endswith("/" + mfile) or mfile.endswith("/" + spath):
                    sp_set = svals
                    break
        if sp_set and line not in sp_set:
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
        kill_kind: str | None = None
        if is_del:
            del_valid += 1
            if killed:
                del_kills += 1
                kill_kind = _classify_rust_kill(item, outcomes_dir, True, test_file=test_file, test_span=test_span)
                if kill_kind == "A":
                    del_assert_kills += 1
                else:
                    c_cnt += 1
        else:
            vb_valid += 1
            if killed:
                vb_kills += 1
                kill_kind = _classify_rust_kill(item, outcomes_dir, False, test_file=test_file, test_span=test_span)
                if kill_kind == "A":
                    a_cnt += 1
                else:
                    c_cnt += 1
            else:
                s_cnt += 1
                if len(surviving_diffs) < 4:
                    surviving_diffs.append({"file": mfile, "line": line, "genre": genre, "replacement": repl[:120]})
        sp = m.get("span") or {}
        sp_start = sp.get("start") or {}
        sp_end = sp.get("end") or {}
        loc_extra: dict[str, Any] = {}
        if sp_start:
            loc_extra["loc"] = {"start": sp_start, "end": sp_end}
            if sp_start.get("line") == sp_end.get("line") and sp_start.get("column") is not None and sp_end.get("column") is not None:
                loc_extra["col_span"] = [sp_start["column"], sp_end["column"]]
        if not is_del:
            entry_out = {
                "file": mfile,
                "line": line,
                "op": genre,
                "before": "",
                "after": repl[:500],
                "verdict": "SURVIVED" if not killed else ("ASSERT_KILL" if kill_kind == "A" else "CRASH_KILL"),
                **loc_extra,
            }
            benign_tag = classify_benign_rust_mutant(entry_out)
            if benign_tag is not None:
                entry_out["benign_tag"] = benign_tag
            all_outcomes.append(entry_out)
        if is_ret:
            ret_valid += 1
            if not killed:
                ret_survived += 1

    valid = caught + missed + timeout
    total_kills = caught + timeout
    stats: dict[str, Any] = {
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
        "del_assert_kills": del_assert_kills,
        "unviable": unviable,
        "filtered_uncovered": filtered_out,
        "kill_rate": round(total_kills / valid, 4) if valid else None,
        "S": s_cnt,
        "A": a_cnt,
        "C": c_cnt,
        "all_mutant_outcomes": all_outcomes,
    }

    if valid == 0 and filtered_out > 0:
        if has_rust_mocks(rec):
            return "DEFECT", "MOCK_BYPASS_DEFECT", stats
        return None, "sut_unreached_no_mocks", stats
    label, reason, sac_stats = classify_sac(
        s=s_cnt,
        a=a_cnt,
        c=c_cnt,
        invalid=unviable,
        valid_behavioral=vb_valid,
        ret_valid=ret_valid,
        ret_survived=ret_survived,
        del_assert_kills=del_assert_kills,
        surviving_diffs=surviving_diffs,
        rec=rec,
        test_selector=str((rec or {}).get("test_selector") or ""),
    )
    stats["assert_kill_rate"] = sac_stats["assert_kill_rate"]
    stats["surviving_diffs"] = sac_stats["surviving_diffs"]
    return label, reason, stats


def parse_schemata_outcomes(
    schemata_outcomes: list[SchemataOutcome],
    filtered_out: int,
    rec: dict[str, Any] | None = None,
) -> tuple[str | None, str, dict[str, Any]]:
    """Classify single-compile schemata outcomes using the shared (S, A, C) rubric."""
    caught = missed = timeout = unviable = 0
    vb_valid = vb_kills = ret_valid = ret_survived = del_valid = del_kills = del_assert_kills = 0
    s_cnt = a_cnt = c_cnt = 0
    surviving_diffs: list[dict[str, Any]] = []
    all_outcomes: list[dict[str, Any]] = []
    for item in schemata_outcomes:
        m = item.mutant
        mfile = str(m.get("file", "")).replace("\\", "/")
        line = ((m.get("span") or {}).get("start") or {}).get("line")
        summ = item.summary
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
                if item.kill_kind == "A":
                    del_assert_kills += 1
                else:
                    c_cnt += 1
        else:
            vb_valid += 1
            if killed:
                vb_kills += 1
                if item.kill_kind == "A":
                    a_cnt += 1
                else:
                    c_cnt += 1
            else:
                s_cnt += 1
                if len(surviving_diffs) < 4:
                    surviving_diffs.append({"file": mfile, "line": line, "genre": genre, "replacement": repl[:120]})
        sp = m.get("span") or {}
        sp_start = sp.get("start") or {}
        sp_end = sp.get("end") or {}
        loc_extra: dict[str, Any] = {}
        if sp_start:
            loc_extra["loc"] = {"start": sp_start, "end": sp_end}
            if sp_start.get("line") == sp_end.get("line") and sp_start.get("column") is not None and sp_end.get("column") is not None:
                loc_extra["col_span"] = [sp_start["column"], sp_end["column"]]
        if not is_del:
            entry_out = {
                "file": mfile,
                "line": line,
                "op": genre,
                "before": "",
                "after": repl[:500],
                "verdict": "SURVIVED" if not killed else ("ASSERT_KILL" if item.kill_kind == "A" else "CRASH_KILL"),
                **loc_extra,
            }
            benign_tag = classify_benign_rust_mutant(entry_out)
            if benign_tag is not None:
                entry_out["benign_tag"] = benign_tag
            all_outcomes.append(entry_out)
        if is_ret:
            ret_valid += 1
            if not killed:
                ret_survived += 1

    valid = caught + missed + timeout
    total_kills = caught + timeout
    stats: dict[str, Any] = {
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
        "del_assert_kills": del_assert_kills,
        "unviable": unviable,
        "filtered_uncovered": filtered_out,
        "kill_rate": round(total_kills / valid, 4) if valid else None,
        "S": s_cnt,
        "A": a_cnt,
        "C": c_cnt,
        "engine": "schemata",
        "all_mutant_outcomes": all_outcomes,
    }
    if valid == 0 and filtered_out > 0:
        if has_rust_mocks(rec):
            return "DEFECT", "MOCK_BYPASS_DEFECT", stats
        return None, "sut_unreached_no_mocks", stats
    label, reason, sac_stats = classify_sac(
        s=s_cnt,
        a=a_cnt,
        c=c_cnt,
        invalid=unviable,
        valid_behavioral=vb_valid,
        ret_valid=ret_valid,
        ret_survived=ret_survived,
        del_assert_kills=del_assert_kills,
        surviving_diffs=surviving_diffs,
        rec=rec,
        test_selector=str((rec or {}).get("test_selector") or ""),
    )
    stats["assert_kill_rate"] = sac_stats["assert_kill_rate"]
    stats["surviving_diffs"] = sac_stats["surviving_diffs"]
    return label, reason, stats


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
    use_schemata: bool = True,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    aidev_holdout: Path | None = None,
    skip_holdout_check: bool = False,
    skipped_out: Path | None = None,
    selection_mode: str = "suspicious",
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
    recent_files = _recent_git_files(repo_dir, n_commits=15)
    scored_recs = [(suspicion_score(r, recent_files), r["test_selector"], r) for r in rust_records]
    chosen = _select_with_control(scored_recs, limit, seed=f"rust:{repo_id}", selection_mode=selection_mode)

    results = []
    skipped = []
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _record_skip(selector: str, reason: str, stats: dict[str, Any] | None = None, *, slice_name: str = "suspicious", rec: dict[str, Any] | None = None) -> None:
        item: dict[str, Any] = {
            "repo_id": repo_id,
            "test_selector": selector,
            "language": "rust",
            "reason": reason,
            "stats": stats or {},
        }
        attach_sac_metadata(item, label=None, reason=reason, stats=stats or {}, sampling_slice=slice_name, rec=rec)
        skipped.append(item)
        if skipped_out is not None:
            skipped_out.parent.mkdir(parents=True, exist_ok=True)
            with open(skipped_out, "a", encoding="utf-8") as sfh:
                sfh.write(json.dumps(item) + "\n")
                sfh.flush()

    root_toml = repo_dir / "Cargo.toml"
    is_workspace = root_toml.is_file() and "[workspace]" in root_toml.read_text(encoding="utf-8", errors="replace")

    for slice_name, rec in chosen:
        sut_file = rec["sut_file_path"]
        root_info = detect_crate_root(repo_dir, sut_file) if is_workspace else None
        pkg_name = crate_package_name(root_info[0]) if root_info else None
        fn_sym = None
        if rec.get("resolved_sut"):
            primary = [s for s in rec["resolved_sut"] if s.get("path") == sut_file]
            if primary:
                fn_sym = primary[0]["symbol"]

        if list_only:
            cmd = build_cargo_mutants_cmd(
                sut_file, fn_sym, rec["test_selector"], "/tmp", jobs=1, list_only=True, package_name=pkg_name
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
                "selection_slice": slice_name,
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
            package_name=pkg_name,
        )
        if covered is None:
            _record_skip(rec["test_selector"], "llvm_cov_failed")
            continue

        sut_cov_lines = covered.get(sut_file, set())
        if not sut_cov_lines:
            ts = rec.get("taint_signals") or {}
            false_mock_bypass = (
                int(ts.get("sut_ret_value_assert_count", 0) or 0) >= 1
                and not ts.get("mock_targets_resolved_sut")
            )
            if has_rust_mocks(rec) and not false_mock_bypass:
                row = {
                    "repo_id": repo_id,
                    "test_selector": rec["test_selector"],
                    "language": "rust",
                    "label": "DEFECT",
                    "verdict_reason": "MOCK_BYPASS_DEFECT",
                    "selection_slice": slice_name,
                    "stats": {"covered_sut_lines": 0, "S": 0, "A": 0, "C": 0},
                    "record": rec,
                }
                attach_sac_metadata(row, label="DEFECT", reason="MOCK_BYPASS_DEFECT", stats=row["stats"], sampling_slice=slice_name, rec=rec)
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                results.append(row)
            elif has_rust_mocks(rec):
                _record_skip(rec["test_selector"], "span_unreached_with_mocks", slice_name=slice_name, rec=rec)
            else:
                _record_skip(rec["test_selector"], "sut_unreached_no_mocks", slice_name=slice_name, rec=rec)
            continue

        label: str | None = None
        reason = ""
        stats: dict[str, Any] = {}
        used_schemata = False
        if use_schemata:
            list_cmd = build_cargo_mutants_cmd(
                sut_file, fn_sym, rec["test_selector"], "/tmp", jobs=1, list_only=True, package_name=pkg_name
            )
            lp = _run_cmd(list_cmd, repo_dir, build_jobs=build_jobs, timeout_sec=180, sandbox_docker=sandbox_docker, docker_image=docker_image)
            listed: list[dict[str, Any]] = []
            if lp.returncode == 0 and lp.stdout.strip():
                try:
                    parsed_list = json.loads(lp.stdout)
                    if isinstance(parsed_list, list):
                        listed = parsed_list
                except json.JSONDecodeError:
                    listed = []
            if listed:
                sut_spans: set[int] = set()
                for s_entry in list(rec.get("resolved_sut") or []) + list(rec.get("resolved_sut_callees") or []):
                    sp = s_entry.get("line_span")
                    spath = str(s_entry.get("path") or "").replace("\\", "/")
                    if sp and len(sp) == 2 and (spath == sut_file.replace("\\", "/") or spath.endswith("/" + sut_file.replace("\\", "/"))):
                        sut_spans.update(range(int(sp[0]), int(sp[1]) + 1))
                ok_sch, sch_outcomes, filt_cnt, _note = run_schemata_for_test(
                    repo_dir,
                    sut_file,
                    rec["test_selector"],
                    covered,
                    listed,
                    build_jobs=build_jobs,
                    sandbox_docker=sandbox_docker,
                    docker_image=docker_image,
                    test_file=str(rec.get("file_path") or ""),
                    test_span=rec.get("span"),
                    sut_spans=sut_spans or None,
                )
                if _note == "baseline_not_runnable":
                    _record_skip(rec["test_selector"], "not_runnable")
                    continue
                if ok_sch:
                    used_schemata = True
                    label, reason, stats = parse_schemata_outcomes(sch_outcomes, filt_cnt, rec=rec)
                    stats["covered_sut_lines"] = len(sut_cov_lines)

        if not used_schemata:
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
                    package_name=pkg_name,
                )
                mounts = [(Path(tmp), "/mutout", False)] if sandbox_docker else None
                _run_cmd(cmd, repo_dir, build_jobs=build_jobs, timeout_sec=900, sandbox_docker=sandbox_docker, docker_image=docker_image, extra_mounts=mounts)
                outcomes_json = mut_out / "outcomes.json"
                if not outcomes_json.is_file():
                    alt = mut_out / "mutants.out" / "outcomes.json"
                    if alt.is_file():
                        outcomes_json = alt
                    else:
                        _record_skip(rec["test_selector"], "no_outcomes_json")
                        continue
                label, reason, stats = parse_outcomes(outcomes_json, covered_lines=covered, rec=rec)
                stats["covered_sut_lines"] = len(sut_cov_lines)
                stats["engine"] = "cargo-mutants"

        if label is not None:
            row = {
                "repo_id": repo_id,
                "test_selector": rec["test_selector"],
                "language": "rust",
                "label": label,
                "verdict_reason": reason,
                "selection_slice": slice_name,
                "stats": stats,
                "record": rec,
            }
            attach_sac_metadata(row, label=label, reason=reason, stats=stats, sampling_slice=slice_name, rec=rec)
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            results.append(row)
        else:
            _record_skip(rec["test_selector"], reason, stats, slice_name=slice_name, rec=rec)

    return {
        "repo_id": repo_id,
        "rust_records_total": len([r for r in records if r.get("language") == "rust"]),
        "rust_records_selected": len(chosen),
        "emitted": len(results),
        "defects": sum(1 for r in results if r.get("label") == "DEFECT"),
        "skipped": skipped,
        "results": results if list_only else [{"test_selector": r["test_selector"], "label": r["label"], "reason": r["verdict_reason"], "stats": r["stats"]} for r in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rust cargo-mutants + mandatory llvm-cov worker harness")
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_SCRATCH / "mined_rs_pairs.jsonl")
    parser.add_argument("--skipped-out", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=0, help="0=auto (1 if training active else 4)")
    parser.add_argument("--build-jobs", type=int, default=2)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--in-place", action="store_true", help="Mutate scratch clone in-place to reuse target/")
    parser.add_argument("--no-schemata", action="store_true", help="Disable single-compile schemata and use cargo-mutants directly")
    parser.add_argument("--sandbox-docker", action="store_true")
    parser.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    parser.add_argument("--aidev-holdout", type=Path, default=None)
    parser.add_argument("--selection-mode", choices=("suspicious", "random"), default="suspicious")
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
        use_schemata=not args.no_schemata,
        docker_image=args.docker_image,
        aidev_holdout=args.aidev_holdout,
        skip_holdout_check=args.skip_holdout_check,
        skipped_out=args.skipped_out,
        selection_mode=args.selection_mode,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
