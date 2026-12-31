#!/usr/bin/env python3
"""TypeScript / Vitest mutation worker harness using StrykerJS (perTest coverage).

Uses targeted spans from test-audit --dump-pairs:
  npx --no-install stryker run <cfg> --mutate <file>:<start>-<end>
    --coverageAnalysis perTest --reporters json --concurrency <N>

Enforces:
- Mock-bypass guard (requires mock evidence to emit MOCK_BYPASS_DEFECT).
- Aligned value/branch kill rubric (excludes BlockStatement from value/branch ratio).
- Optional network-isolated Docker sandbox (--sandbox-docker).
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
from sac_verdict import attach_sac_metadata, classify_sac, taint_suspicion_score  # noqa: E402

STRYKER_ASSERT_RE = re.compile(
    r"(AssertionError|ChaiError|JestAssertionError|expected\s+.+\s+to\s+|toHaveBeenCalled|toBe|toEqual|toStrictEqual|toContain|toMatch|toThrow|rejects|did not throw|expected\s+.*\s+to throw)",
    re.IGNORECASE,
)
STRYKER_TEST_FRAME_RE = re.compile(r"at\s+[^\n]*\.(test|spec)\.[jt]sx?:\d+", re.IGNORECASE)
STRYKER_CRASH_RE = re.compile(
    r"(TypeError|ReferenceError|RangeError|SyntaxError|Cannot read propert|is not a function|Timeout)",
    re.IGNORECASE,
)

DEFAULT_BIN = Path(os.environ.get("TEST_AUDIT_BIN", Path(__file__).resolve().parents[2] / "target" / "release" / "test-audit"))
DEFAULT_SCRATCH = Path(os.environ.get("TEST_AUDIT_WORK_DIR", Path(tempfile.gettempdir()) / "test-audit-work"))
DEFAULT_DOCKER_IMAGE = os.environ.get("TEST_AUDIT_DOCKER_IMAGE", "postgres:17")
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
MIN_VB_MUTANTS = 3
MIN_ZERO_KILL_MUTANTS = 2
MIN_BOUNDARY_EQ_VB = 6
MAX_SUT_SPAN_LINES = 250
DELETION_MUTATORS = frozenset({"BlockStatement"})
NON_BEHAVIORAL_MUTATORS = frozenset({"StringLiteral"})
RETURN_REPLACE_MUTATORS = frozenset({
    "BooleanLiteral",
    "ArrayDeclaration",
    "ObjectLiteral",
    "ArrowFunction",
})
TS_MOCK_RE = re.compile(r"\b(vi\.mock|jest\.mock|vi\.fn|jest\.fn|spyOn)\b")
TS_WEAK_MATCHER_RE = re.compile(r"\b(toBeDefined|toBeTruthy|toBeFalsy|not\.toThrow|toHaveBeenCalled)\b")
NON_PROD_SUT_RE = re.compile(r"(^|/)__mocks__/|\.mock\.[jt]sx?$|\.fixtures?\.[jt]sx?$", re.IGNORECASE)


def m2_is_running() -> bool:
    proc = subprocess.run(["pgrep", "-f", "m2\\.py"], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def free_ram_gib() -> int:
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemFree:"):
                return int(line.split()[1]) // (1024 * 1024)
    return 0


def has_ts_mocks(rec: dict[str, Any] | None) -> bool:
    if not rec:
        return False
    if int((rec.get("static_signals") or {}).get("mock_setups", 0)) >= 1:
        return True
    blob = rec.get("test_code_normalized", "") + "\n" + "\n".join(rec.get("inlined_helpers") or [])
    return TS_MOCK_RE.search(blob) is not None


def _norm_ts_selector(selector: str) -> str:
    if "::" in selector:
        file_part, name_part = selector.split("::", 1)
    else:
        file_part, name_part = "", selector
    norm_name = re.sub(r"\s+", " ", name_part.replace(" > ", " ")).strip()
    return f"{file_part}::{norm_name}"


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
    if TS_WEAK_MATCHER_RE.search(rec.get("test_code_normalized", "")):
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


def find_broken_symlinks(repo_dir: Path) -> list[str]:
    """Return repo-relative POSIX paths of dangling symlinks (excluding node_modules/.git)."""
    broken: list[str] = []
    for root, dirs, files in os.walk(repo_dir, followlinks=False):
        dirs[:] = [d for d in dirs if d not in ("node_modules", ".git", ".stryker-tmp")]
        for name in files + dirs:
            p = Path(root) / name
            if p.is_symlink() and not p.exists():
                broken.append(str(p.relative_to(repo_dir)).replace("\\", "/"))
    return sorted(set(broken))


def build_stryker_config(
    report_path: str,
    *,
    concurrency: int = 1,
    vitest_config_file: str | None = None,
    extra_ignores: list[str] | None = None,
) -> dict[str, Any]:
    vitest_cfg: dict[str, Any] = {"related": False}
    if vitest_config_file:
        vitest_cfg["configFile"] = vitest_config_file
    ignores = [
        ".augment",
        ".claude",
        ".cursor",
        ".agents",
        ".gemini",
        ".github",
        ".stryker-tmp",
        "dist",
        "build",
        "coverage",
    ]
    for item in extra_ignores or []:
        if item not in ignores:
            ignores.append(item)
    return {
        "testRunner": "vitest",
        "vitest": vitest_cfg,
        "coverageAnalysis": "perTest",
        "disableBail": True,
        "reporters": ["json"],
        "jsonReporter": {"fileName": report_path},
        "concurrency": int(concurrency),
        "timeoutMS": 15000,
        "ignorePatterns": ignores,
    }


def build_stryker_cmd(
    config_path: str,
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
        config_path,
        "--mutate",
        mutate_spec,
        "--coverageAnalysis",
        "perTest",
        "--reporters",
        "json",
        "--concurrency",
        str(concurrency),
    ]


def _run_stryker(
    argv: list[str],
    repo_dir: Path,
    tmp_dir: Path,
    *,
    sandbox_docker: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    timeout_sec: int = 900,
) -> subprocess.CompletedProcess[str]:
    if not sandbox_docker:
        return subprocess.run(argv, cwd=repo_dir, capture_output=True, text=True, check=False, timeout=timeout_sec)

    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("node binary not found")
    node_root = Path(node_bin).resolve().parent.parent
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
        f"{node_root}:/opt/node:ro",
        "-v",
        f"{repo_res}:{repo_res}",
        "-v",
        f"{tmp_dir.resolve()}:/strykerout",
        "-e",
        "HOME=/tmp",
        "-e",
        "PATH=/opt/node/bin:/usr/bin:/bin",
        docker_image,
        "-k",
        "5",
        str(timeout_sec),
        *argv,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_sec + 30)


def _classify_stryker_kill(status: str, status_reason: str, is_vb: bool) -> str:
    if not is_vb or status == "timeout":
        return "C"
    if STRYKER_ASSERT_RE.search(status_reason):
        return "A"
    # If the top stack frame in statusReason is a test file, count as oracle kill (A)
    first_frame = re.search(r"at\s+[^\n]+", status_reason)
    if first_frame and STRYKER_TEST_FRAME_RE.search(first_frame.group(0)):
        return "A"
    if STRYKER_CRASH_RE.search(status_reason):
        return "C"
    # Default conservatively when Stryker omits statusReason on a behavioral kill
    return "A" if not status_reason.strip() else "C"


def parse_stryker_report(
    report: dict[str, Any],
    repo_id: str,
    records_by_selector: dict[str, dict[str, Any]] | None = None,
    *,
    require_record: bool | None = None,
    skipped_out: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert Stryker JSON report (perTest) using (S, A, C) split and safety guards."""
    if require_record is None:
        require_record = records_by_selector is not None
    norm_lookup: dict[str, dict[str, Any]] = {}
    for k, v in (records_by_selector or {}).items():
        norm_lookup[_norm_ts_selector(k)] = v

    test_id_to_meta: dict[str, tuple[str, str]] = {}
    stats_by_test: dict[str, dict[str, int]] = {}
    diffs_by_test: dict[str, list[dict[str, Any]]] = {}
    outcomes_by_test: dict[str, list[dict[str, Any]]] = {}

    def _new_stats() -> dict[str, int]:
        return {
            "covered": 0,
            "killed": 0,
            "survived": 0,
            "unique_kills": 0,
            "vb_covered": 0,
            "vb_killed": 0,
            "ret_covered": 0,
            "ret_survived": 0,
            "del_assert_kills": 0,
            "S": 0,
            "A": 0,
            "C": 0,
        }

    for test_file, finfo in (report.get("testFiles") or {}).items():
        norm_file = str(test_file).replace("\\", "/")
        for t in finfo.get("tests") or []:
            tid = str(t.get("id", ""))
            name = str(t.get("name", tid))
            key = f"{norm_file}::{name}"
            test_id_to_meta[tid] = (norm_file, name)
            stats_by_test.setdefault(key, _new_stats())

    for file_path, finfo in (report.get("files") or {}).items():
        for m in finfo.get("mutants") or []:
            status = str(m.get("status", "")).lower()
            if status in ("ignored", "compileerror"):
                continue
            status_reason = str(m.get("statusReason") or "")
            mutator_name = str(m.get("mutatorName") or "")
            if mutator_name in NON_BEHAVIORAL_MUTATORS:
                continue
            is_vb = mutator_name not in DELETION_MUTATORS
            is_ret = mutator_name in RETURN_REPLACE_MUTATORS
            mut_file = str(file_path).replace("\\", "/")
            mut_repl = str(m.get("replacement") or "")[:500]
            kill_bucket = _classify_stryker_kill(status, status_reason, is_vb)
            del_kill_kind = _classify_stryker_kill(status, status_reason, True) if not is_vb else None
            kill_verdict = "ASSERT_KILL" if (kill_bucket if is_vb else del_kill_kind) == "A" else "CRASH_KILL"
            loc = m.get("location") or {}
            loc_start = loc.get("start") or {}
            loc_end = loc.get("end") or {}
            line_no = loc_start.get("line")
            loc_extra: dict[str, Any] = {}
            if loc_start:
                loc_extra["loc"] = {"start": loc_start, "end": loc_end}
                if loc_start.get("line") == loc_end.get("line") and loc_start.get("column") is not None and loc_end.get("column") is not None:
                    loc_extra["col_span"] = [loc_start["column"], loc_end["column"]]
            covered_ids = list(dict.fromkeys(str(x) for x in (m.get("coveredBy") or [])))
            killed_ids = list(dict.fromkeys(str(x) for x in (m.get("killedBy") or [])))

            for cid in covered_ids:
                meta = test_id_to_meta.get(cid)
                if not meta:
                    continue
                key = f"{meta[0]}::{meta[1]}"
                stats_by_test[key]["covered"] += 1
                if is_vb:
                    stats_by_test[key]["vb_covered"] += 1
                if is_ret:
                    stats_by_test[key]["ret_covered"] += 1
                if cid not in killed_ids:
                    stats_by_test[key]["survived"] += 1
                    if is_vb and status in ("survived", "killed"):
                        outcomes_by_test.setdefault(key, []).append({
                            "file": mut_file,
                            "line": line_no,
                            "op": mutator_name,
                            "before": "",
                            "after": mut_repl,
                            "verdict": "SURVIVED",
                            **loc_extra,
                        })
                    elif is_vb and status == "timeout":
                        outcomes_by_test.setdefault(key, []).append({
                            "file": mut_file,
                            "line": line_no,
                            "op": mutator_name,
                            "before": "",
                            "after": mut_repl,
                            "verdict": "CRASH_KILL",
                            **loc_extra,
                        })
                    if is_vb:
                        stats_by_test[key]["S"] += 1
                        dl = diffs_by_test.setdefault(key, [])
                        if len(dl) < 4:
                            dl.append({
                                "file": str(file_path).replace("\\", "/"),
                                "line": line_no,
                                "mutator": mutator_name,
                                "replacement": str(m.get("replacement") or "")[:120],
                            })
                    if is_ret:
                        stats_by_test[key]["ret_survived"] += 1

            for kid in killed_ids:
                meta = test_id_to_meta.get(kid)
                if not meta:
                    continue
                key = f"{meta[0]}::{meta[1]}"
                stats_by_test[key]["killed"] += 1
                if is_vb:
                    outcomes_by_test.setdefault(key, []).append({
                        "file": mut_file,
                        "line": line_no,
                        "op": mutator_name,
                        "before": "",
                        "after": mut_repl,
                        "verdict": kill_verdict,
                        **loc_extra,
                    })
                if is_vb:
                    stats_by_test[key]["vb_killed"] += 1
                    if kill_bucket == "A":
                        stats_by_test[key]["A"] += 1
                    else:
                        stats_by_test[key]["C"] += 1
                else:
                    if del_kill_kind == "A":
                        stats_by_test[key]["del_assert_kills"] += 1
                    else:
                        stats_by_test[key]["C"] += 1
                if kid not in covered_ids:
                    stats_by_test[key]["covered"] += 1
                    if is_vb:
                        stats_by_test[key]["vb_covered"] += 1
                    if is_ret:
                        stats_by_test[key]["ret_covered"] += 1
                if len(killed_ids) == 1:
                    stats_by_test[key]["unique_kills"] += 1

    out: list[dict[str, Any]] = []
    for key, st in sorted(stats_by_test.items()):
        rec = (records_by_selector or {}).get(key)
        if rec is None and norm_lookup:
            rec = norm_lookup.get(_norm_ts_selector(key))
        if require_record and rec is None:
            if skipped_out is not None:
                skipped_out.append({
                    "repo_id": repo_id,
                    "test_selector": key,
                    "language": "typescript",
                    "reason": "unpaired_bystander",
                    "stats": st,
                })
            continue
        canonical_key = rec["test_selector"] if rec is not None else key
        cov = st["covered"]
        if cov == 0:
            reason = "span_unreached_with_mocks" if has_ts_mocks(rec) else "sut_unreached_no_mocks"
            label = None
        else:
            s_diffs = diffs_by_test.get(key, [])
            label, reason, sac_stats = classify_sac(
                s=st["S"],
                a=st["A"],
                c=st["C"],
                invalid=0,
                valid_behavioral=st["vb_covered"],
                ret_valid=st["ret_covered"],
                ret_survived=st["ret_survived"],
                del_assert_kills=st["del_assert_kills"],
                surviving_diffs=s_diffs,
                rec=rec,
                test_selector=canonical_key,
            )
            st_out: dict[str, Any] = {
                **st,
                "vb_valid": st["vb_covered"],
                "ret_valid": st["ret_covered"],
                "assert_kill_rate": sac_stats["assert_kill_rate"],
                "surviving_diffs": sac_stats["surviving_diffs"],
            }
            st = st_out

        st["all_mutant_outcomes"] = outcomes_by_test.get(key, [])

        if label is not None:
            row: dict[str, Any] = {
                "repo_id": repo_id,
                "test_selector": canonical_key,
                "language": "typescript",
                "label": label,
                "verdict_reason": reason,
                "stats": st,
            }
            attach_sac_metadata(row, label=label, reason=reason, stats=st, sampling_slice="suspicious", rec=rec)
            out.append(row)
        elif skipped_out is not None:
            srow: dict[str, Any] = {
                "repo_id": repo_id,
                "test_selector": canonical_key,
                "language": "typescript",
                "reason": reason,
                "stats": st,
            }
            attach_sac_metadata(srow, label=None, reason=reason, stats=st, sampling_slice="suspicious", rec=rec)
            skipped_out.append(srow)
    return out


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
    concurrency: int = 1,
    limit: int = 20,
    sandbox_docker: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    aidev_holdout: Path | None = None,
    skip_holdout_check: bool = False,
    skipped_out: Path | None = None,
    selection_mode: str = "suspicious",
) -> dict[str, Any]:
    if repo_id in _load_aidev_holdout(aidev_holdout):
        return {"repo_id": repo_id, "skipped": "aidev_holdout_repo", "emitted": 0}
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
    records = [json.loads(line) for line in proc.stdout.split("\n") if line.strip()]
    ts_records = [r for r in records if r.get("language") == "typescript" and r.get("sut_file_path")]
    if guard is not None:
        ts_records = [
            r for r in ts_records if guard.reject_reason(r, exclude_dev_modules=True, check_word_sut=False) is None
        ]

    skipped_buf: list[dict[str, Any]] = []
    targets: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for rec in ts_records:
        if NON_PROD_SUT_RE.search(str(rec["sut_file_path"]).replace("\\", "/")):
            skipped_buf.append({
                "repo_id": repo_id,
                "test_selector": rec.get("test_selector", ""),
                "language": "typescript",
                "reason": "non_prod_sut_file",
                "stats": {},
            })
            continue
        sp = rec.get("sut_line_span") or [0, 0]
        key = (rec["sut_file_path"], int(sp[0]), int(sp[1]))
        targets.setdefault(key, []).append(rec)

    recent_files = _recent_git_files(repo_dir, n_commits=15)
    scored_targets: list[tuple[float, str, tuple[tuple[str, int, int], list[dict[str, Any]]]]] = []
    for (sut_file, start, end), group in targets.items():
        if start > 0 and end >= start and (end - start) > MAX_SUT_SPAN_LINES:
            skipped_buf.append({
                "repo_id": repo_id,
                "test_selector": f"{sut_file}:{start}-{end}",
                "language": "typescript",
                "reason": f"span_too_large_{end - start}",
                "stats": {},
            })
            continue
        score = max(suspicion_score(r, recent_files) for r in group)
        scored_targets.append((score, f"{sut_file}:{start}-{end}", ((sut_file, start, end), group)))

    chosen = _select_with_control(scored_targets, limit, seed=f"ts:{repo_id}", selection_mode=selection_mode)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    emitted = 0
    defects_cnt = 0
    errors: list[str] = []
    broken_symlinks = find_broken_symlinks(repo_dir)
    for slice_name, ((sut_file, start, end), group) in chosen:
        # Remove leftover sandbox dir so Vitest does not discover copied test files
        stale_tmp = repo_dir / ".stryker-tmp"
        if stale_tmp.exists():
            shutil.rmtree(stale_tmp, ignore_errors=True)
        by_sel = {r["test_selector"]: r for r in group}
        with tempfile.TemporaryDirectory(prefix="tsmut_") as tmp:
            tmp_dir = Path(tmp)
            report_path = tmp_dir / "stryker_report.json"
            cfg_path = tmp_dir / "stryker.config.json"
            report_arg = "/strykerout/stryker_report.json" if sandbox_docker else str(report_path)
            cfg_arg = "/strykerout/stryker.config.json" if sandbox_docker else str(cfg_path)
            test_files = sorted({r["file_path"] for r in group if r.get("file_path")})
            vitest_cfg_arg: str | None = None
            if test_files:
                vcfg_path = tmp_dir / "vitest.stryker.mjs"
                vcfg_path.write_text(
                    f"export default {{ test: {{ include: {json.dumps(test_files)}, globals: true }} }};\n",
                    encoding="utf-8",
                )
                vitest_cfg_arg = "/strykerout/vitest.stryker.mjs" if sandbox_docker else str(vcfg_path)
            cfg_path.write_text(
                json.dumps(
                    build_stryker_config(
                        report_arg,
                        concurrency=concurrency,
                        vitest_config_file=vitest_cfg_arg,
                        extra_ignores=broken_symlinks,
                    ),
                    indent=2,
                ),
                encoding="utf-8",
            )
            span = [start, end] if start > 0 and end >= start else None
            cmd = build_stryker_cmd(cfg_arg, sut_file, span, concurrency=concurrency)
            p = _run_stryker(cmd, repo_dir, tmp_dir, sandbox_docker=sandbox_docker, docker_image=docker_image, timeout_sec=900)
            if not report_path.is_file():
                errors.append((p.stdout + p.stderr)[-300:])
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
            rows = parse_stryker_report(
                report,
                repo_id,
                records_by_selector=by_sel,
                require_record=True,
                skipped_out=skipped_buf,
            )
            with open(out_path, "a", encoding="utf-8") as fh:
                for row in rows:
                    row["selection_slice"] = slice_name
                    row["sampling_slice"] = slice_name
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    emitted += 1
                    if row.get("label") == "DEFECT":
                        defects_cnt += 1

    if skipped_out is not None and skipped_buf:
        skipped_out.parent.mkdir(parents=True, exist_ok=True)
        with open(skipped_out, "a", encoding="utf-8") as sfh:
            for item in skipped_buf:
                sfh.write(json.dumps(item) + "\n")
            sfh.flush()

    return {
        "repo_id": repo_id,
        "ts_records_total": len([r for r in records if r.get("language") == "typescript"]),
        "targets": len(chosen),
        "emitted": emitted,
        "defects": defects_cnt,
        "skipped_count": len(skipped_buf),
        "errors": errors[:2],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TypeScript/Vitest StrykerJS mutation harness")
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_SCRATCH / "mined_ts_pairs.jsonl")
    parser.add_argument("--skipped-out", type=Path, default=None)
    parser.add_argument("--concurrency", type=int, default=0, help="0=auto (1 if training active else 4)")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--sandbox-docker", action="store_true")
    parser.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    parser.add_argument("--aidev-holdout", type=Path, default=None)
    parser.add_argument("--selection-mode", choices=("suspicious", "random"), default="suspicious")
    parser.add_argument("--skip-holdout-check", action="store_true")
    args = parser.parse_args()

    conc = args.concurrency
    if conc <= 0:
        conc = 1 if (m2_is_running() or free_ram_gib() <= 20) else 4
    elif conc > 1 and m2_is_running():
        print(f"[warn] training running; clamping --concurrency from {conc} to 1", flush=True)
        conc = 1

    rid = args.repo_id or args.repo_dir.name
    summary = run_repo(
        args.repo_dir,
        rid,
        args.binary,
        args.out,
        concurrency=conc,
        limit=args.limit,
        sandbox_docker=args.sandbox_docker,
        docker_image=args.docker_image,
        aidev_holdout=args.aidev_holdout,
        skip_holdout_check=args.skip_holdout_check,
        skipped_out=args.skipped_out,
        selection_mode=args.selection_mode,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
