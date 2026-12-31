#!/usr/bin/env python3
"""Project-grouped schemata amortization for C# and Rust multi-test verify groups."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from sac_verdict import classify_sac

XMT_RETURN = frozenset({"return-constant", "return-default", "fnvalue", "return-none", "return-empty"})
XMT_BRANCH = frozenset({"negate-condition", "boolean-flip", "relational-flip", "remove-not", "branch-flip", "condition"})
XMT_DELETE = frozenset({"delete-statement", "delete"})


def _xmt_tier(m: Any) -> int:
    if isinstance(m, dict):
        op = str(m.get("op") or m.get("genre") or m.get("mutator") or "").lower()
    else:
        op = str(getattr(m, "op", "") or "").lower()
    if op in XMT_RETURN or op.startswith("return-") or "fnvalue" in op:
        return 0
    if op in XMT_BRANCH:
        return 1
    if op in XMT_DELETE:
        return 3
    return 2


def order_xmt(cands: list[Any]) -> list[Any]:
    return sorted(cands, key=_xmt_tier)


def _result(label: str | None, reason: str, stats: dict[str, Any], fail_fast: bool, early: bool, run: int, total: int) -> dict[str, Any]:
    stats = dict(stats)
    stats["mutants_run"] = run
    stats["mutants_skipped_early"] = max(0, total - run)
    stats["early_exit"] = early
    if early:
        label, reason = "OK", "FAST_ASSERT_KILL"
    return {"label": label, "reason": reason, "stats": stats}


def _cs_group_result(
    rec: dict[str, Any],
    work: Path,
    proj: Path,
    tfm_args: list[str],
    sut_file: str,
    sut_path: Path,
    entries: list[dict[str, Any]],
    timeout_sec: int,
    max_mutants: int,
    fail_fast: bool,
) -> dict[str, Any] | str:
    import csharp_mutator as cm

    test_rel = str(rec.get("file_path") or "")
    test_sel = str(rec.get("test_selector") or rec.get("test_id") or "")
    flt = f"FullyQualifiedName~{test_sel.split('::')[-1]}"
    with tempfile.TemporaryDirectory(prefix="cscov_") as tmp:
        cov_file = Path(tmp) / "cov.txt"
        cp = cm._run_dotnet(
            ["dotnet", "test", str(proj), *tfm_args, "--no-build", "--nologo", "-v", "n", "--filter", flt],
            cwd=work, timeout_sec=timeout_sec, extra_env={cm.MUTANT_ENV_VAR: "-1", cm.COV_FILE_ENV_VAR: str(cov_file)},
        )
        if not cm._dotnet_test_passed(cp.stdout + cp.stderr, cp.returncode):
            return "coverage_probe_failed"
        cov_lines = {int(x.strip()) for x in cov_file.read_text(encoding="utf-8").splitlines() if x.strip().isdigit()} if cov_file.is_file() else set()
    covered = order_xmt([m for m in entries if int(m["line"]) in cov_lines])[:max_mutants]
    if not covered:
        return "no_covered_mutants"
    s_cnt = a_cnt = c_cnt = invalid = vb_valid = ret_valid = ret_surv = del_ak = 0
    surviving_diffs: list[dict[str, Any]] = []
    run = 0
    early = False
    for m in covered:
        run += 1
        try:
            mp = cm._run_dotnet(
                ["dotnet", "test", str(proj), *tfm_args, "--no-build", "--nologo", "-v", "n", "--filter", flt],
                cwd=work, timeout_sec=timeout_sec, extra_env={cm.MUTANT_ENV_VAR: str(m["slot"])},
            )
            outc = cm.classify_dotnet_outcome(mp.returncode, mp.stdout + mp.stderr, test_file=test_rel, test_span=rec.get("span"))
        except subprocess.TimeoutExpired:
            outc = "C"
        if outc == "invalid":
            invalid += 1
            continue
        if m.get("is_vb"):
            vb_valid += 1
            if m.get("op") == "return-default":
                ret_valid += 1
            if outc == "S":
                s_cnt += 1
                if m.get("op") == "return-default":
                    ret_surv += 1
                surviving_diffs.append({"file": sut_file, "line": int(m["line"]), "op": str(m.get("op") or "mutate"), "before": str(m.get("before") or ""), "after": str(m.get("after") or "")})
            elif outc == "A":
                a_cnt += 1
                if fail_fast:
                    early = True
                    break
            else:
                c_cnt += 1
        else:
            if outc == "A":
                del_ak += 1
            elif outc == "C":
                c_cnt += 1
    label, reason, stats = classify_sac(
        s=s_cnt, a=a_cnt, c=c_cnt, invalid=invalid,
        valid_behavioral=vb_valid, ret_valid=ret_valid, ret_survived=ret_surv,
        del_assert_kills=del_ak, surviving_diffs=surviving_diffs,
        rec=rec, test_selector=test_sel,
    )
    return _cs_group_result_pack(label, reason, stats, fail_fast, early, run, len(covered))


def _cs_group_result_pack(label: str | None, reason: str, stats: dict[str, Any], fail_fast: bool, early: bool, run: int, total: int) -> dict[str, Any]:
    return _result(label, reason, stats, fail_fast, early, run, total)


def _cs_groups(items: list[dict[str, Any]], work: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    import csharp_mutator as cm

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in items:
        sut_file = str(rec.get("sut_file_path") or "")
        test_rel = str(rec.get("file_path") or "")
        if not sut_file or not (work / sut_file).is_file():
            continue
        proj = cm._find_project_for_test(work, test_rel)
        if proj is None:
            continue
        groups.setdefault((str(proj), sut_file), []).append(rec)
    return {k: v for k, v in groups.items() if len(v) >= 2}


def group_verify_csharp(
    items: list[dict[str, Any]],
    work: Path,
    timeout_sec: int,
    max_mutants: int,
    fail_fast: bool = True,
) -> dict[tuple[str, str], dict[str, Any] | str]:
    """Amortize one dotnet build across >=2 C# tests sharing (csproj, sut_file)."""
    import csharp_mutator as cm

    if not shutil.which("dotnet"):
        return {}
    out: dict[tuple[str, str], dict[str, Any] | str] = {}
    if True:
        for (proj_s, sut_file), recs in _cs_groups(items, work).items():
            proj = Path(proj_s)
            tfm = cm.pick_linux_tfm(proj)
            tfm_args = ["-f", tfm] if tfm else []
            sut_path = work / sut_file
            orig_src = sut_path.read_text(encoding="utf-8", errors="replace")
            combined: list[dict[str, Any]] = []
            per_test_mutants: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for rec in recs:
                key = (str(rec.get("file_path") or ""), str(rec.get("test_id") or ""))
                scoped_span, _ = cm._select_cs_sut_span(rec)
                muts = order_xmt(cm.generate_cs_mutants(orig_src, scoped_span))[:max_mutants]
                per_test_mutants[key] = muts
                seen = {json.dumps(m, sort_keys=True, default=str) for m in combined}
                for m in muts:
                    tag = json.dumps(m, sort_keys=True, default=str)
                    if tag not in seen:
                        seen.add(tag)
                        combined.append(m)
            if not combined:
                for key in per_test_mutants:
                    out[key] = "no_mutants"
                continue
            schemata_src, entries = cm.generate_cs_schemata(orig_src, combined)
            if not entries:
                for key in per_test_mutants:
                    out[key] = "no_schemata_mutants"
                continue
            # Map each test to its own (line, op, after) subset of entries.
            entries_by_sig: dict[str, list[dict[str, Any]]] = {}
            for e in entries:
                sig = f"{e.get('line')}:{e.get('op')}:{e.get('after')}"
                entries_by_sig.setdefault(sig, []).append(e)
            try:
                sut_path.write_text(schemata_src, encoding="utf-8")
                bp = cm._run_dotnet(
                    ["dotnet", "build", str(proj), *tfm_args, "--nologo", "-v", "q", *cm.MSBUILD_FAST_FLAGS],
                    cwd=work, timeout_sec=180,
                )
                if bp.returncode != 0:
                    for key in per_test_mutants:
                        out[key] = "schemata_build_failed"
                    continue
                for rec in recs:
                    key = (str(rec.get("file_path") or ""), str(rec.get("test_id") or ""))
                    mine: list[dict[str, Any]] = []
                    for m in per_test_mutants[key]:
                        sig = f"{m.get('line')}:{m.get('op')}:{m.get('after')}"
                        mine.extend(entries_by_sig.get(sig, []))
                    if not mine:
                        out[key] = "no_covered_mutants"
                        continue
                    out[key] = _cs_group_result(rec, work, proj, tfm_args, sut_file, sut_path, mine, timeout_sec, max_mutants, fail_fast)
            finally:
                sut_path.write_text(orig_src, encoding="utf-8")
    return out


def _run_cmd(cmd: list[str], cwd: Path, timeout_sec: int) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_sec, check=False)


def _rust_compile(work: Path, sut_file: str, mutants: list[dict[str, Any]], test_selector: str, timeout_sec: int, build_jobs: int) -> tuple[bool, list[Any], list[str]]:
    """Single schemata compile for a union of mutants; returns (ok, arm_ranges, executables)."""
    import rust_schemata as rs

    root_info = rs.detect_crate_root(work, sut_file)
    if root_info is None:
        return False, [], []
    crate_root, helper_rel = root_info
    sut_path = work / sut_file
    helper_path = work / helper_rel
    if not sut_path.is_file() or not helper_path.is_file():
        return False, [], []
    orig_sut = sut_path.read_bytes()
    orig_helper = helper_path.read_bytes()
    orig_sut_text = orig_sut.decode("utf-8", errors="replace")
    orig_helper_text = orig_helper.decode("utf-8", errors="replace")
    inject_here = sut_file.replace("\\", "/") == helper_rel.replace("\\", "/")
    try:
        if not inject_here and rs.HELPER_FN_NAME not in orig_helper_text:
            helper_path.write_text(orig_helper_text + rs.HELPER_RUST, encoding="utf-8")
        rendered, arm_ranges, _ineligible = rs.render_instrumented_file(orig_sut_text, mutants, inject_helper=inject_here)
        if not arm_ranges:
            return True, [], []
        sut_path.write_text(rendered, encoding="utf-8")
        pkg_name = rs.crate_package_name(crate_root)
        is_workspace = (work / "Cargo.toml").is_file() and "[workspace]" in (work / "Cargo.toml").read_text(encoding="utf-8", errors="replace")
        cmd = ["cargo", "test", "--no-run", "--message-format=json"]
        if is_workspace and pkg_name:
            cmd[2:2] = ["-p", pkg_name]
        proc = rs._run_cargo(cmd, work, build_jobs=build_jobs, timeout_sec=min(300, max(60, timeout_sec)))
        executables, _failed, _unmapped = rs.parse_compiler_json(proc.stdout, sut_file, arm_ranges)
        if proc.returncode != 0 or not executables:
            return False, [], []
        return True, arm_ranges, executables
    finally:
        sut_path.write_bytes(orig_sut)
        if not inject_here:
            helper_path.write_bytes(orig_helper)


def _rust_run_slots(work: Path, executables: list[str], arms: list[Any], test_selector: str, timeout_sec: int, build_jobs: int, test_file: str, test_span: Any) -> list[Any] | None:
    import rust_schemata as rs

    test_bin = rs._select_test_binary(executables, test_selector, work, build_jobs=build_jobs)
    if not test_bin:
        return None
    return rs._run_slots_batch(
        test_bin, arms, test_selector, work,
        per_mutant_timeout=timeout_sec, build_jobs=build_jobs,
        test_file=test_file, test_span=test_span,
    )


def group_verify_rust(
    items: list[dict[str, Any]],
    work: Path,
    timeout_sec: int,
    max_mutants: int,
    fail_fast: bool = True,
) -> dict[tuple[str, str], dict[str, Any] | str]:
    """Compile schemata once per (crate_root, sut_file) group; execute per test."""
    import rust_mutator as rm
    import rust_schemata as rs

    if not shutil.which("cargo") or not rm.has_cargo_subcommand("mutants") or not rm.has_cargo_subcommand("llvm-cov"):
        return {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in items:
        sut_file = str(rec.get("sut_file_path") or "")
        if not sut_file or not (work / sut_file).is_file():
            continue
        info = rs.detect_crate_root(work, sut_file)
        if info is None:
            continue
        groups.setdefault((str(info[0]), sut_file), []).append(rec)
    out: dict[tuple[str, str], dict[str, Any] | str] = {}
    for (_crate_root, sut_file), recs in groups.items():
        if len(recs) < 2:
            continue
        pkg = rs.crate_package_name(Path(_crate_root))
        kept_by_test: dict[tuple[str, str], list[dict[str, Any]]] = {}
        filt_by_test: dict[tuple[str, str], int] = {}
        union: list[dict[str, Any]] = []
        union_keys: set[Any] = set()
        for rec in recs:
            key = (str(rec.get("file_path") or ""), str(rec.get("test_id") or ""))
            test_sel = str(rec.get("test_selector") or rec.get("test_id") or "")
            cov = rm.collect_llvm_cov_lines(work, test_sel, build_jobs=2, sandbox_docker=False, package_name=pkg)
            if not cov:
                out[key] = "coverage_failed"
                continue
            cmd = rm.build_cargo_mutants_cmd(sut_file, None, test_sel, str(work / "mutants.out"), list_only=True, package_name=pkg)
            lp = _run_cmd(cmd, work, 120)
            if lp.returncode != 0:
                out[key] = "list_mutants_failed"
                continue
            try:
                listed = json.loads(lp.stdout) if lp.stdout.strip().startswith("[") else [json.loads(x) for x in lp.stdout.splitlines() if x.strip().startswith("{")]
            except json.JSONDecodeError:
                out[key] = "list_mutants_parse_failed"
                continue
            sut_spans: set[int] = set()
            span = rec.get("sut_line_span")
            if span and len(span) == 2 and int(span[0]) > 0:
                sut_spans = set(range(int(span[0]), int(span[1]) + 1))
            kept, filt = rs.filter_covered_mutants(listed, cov, sut_file, sut_spans=sut_spans or None)
            kept = order_xmt(kept)[:max_mutants]
            kept_by_test[key] = kept
            filt_by_test[key] = filt
            for m in kept:
                mk = rs._mutant_key(m)
                if mk not in union_keys:
                    union_keys.add(mk)
                    union.append(m)
        if not union:
            for rec in recs:
                key = (str(rec.get("file_path") or ""), str(rec.get("test_id") or ""))
                out.setdefault(key, "no_covered_mutants")
            continue
        union = order_xmt(union)
        ok, arms, executables = _rust_compile(work, sut_file, union, "", timeout_sec, 2)
        if not ok:
            for key in kept_by_test:
                out[key] = "schemata_failed"
            continue
        arm_by_key = {rs._mutant_key(a.mutant): a for a in arms}
        for rec in recs:
            key = (str(rec.get("file_path") or ""), str(rec.get("test_id") or ""))
            if key not in kept_by_test:
                continue
            test_sel = str(rec.get("test_selector") or rec.get("test_id") or "")
            kept = kept_by_test[key]
            test_arms = [arm_by_key[rs._mutant_key(m)] for m in kept if rs._mutant_key(m) in arm_by_key]
            if not test_arms:
                out[key] = "all_arms_unviable"
                continue
            outcomes = _rust_run_slots(work, executables, test_arms, test_sel, timeout_sec, 2, str(rec.get("file_path") or ""), rec.get("span"))
            if outcomes is None:
                out[key] = "baseline_not_runnable"
                continue
            if fail_fast:
                truncated: list[Any] = []
                early = False
                for item in outcomes:
                    truncated.append(item)
                    if getattr(item, "kill_kind", None) == "A":
                        early = True
                        break
                if early:
                    label, reason, stats = rm.parse_schemata_outcomes(truncated, filt_by_test.get(key, 0), rec=rec)
                    out[key] = _result(label, reason, stats, fail_fast, True, len(truncated), len(test_arms))
                    continue
                outcomes = truncated
            label, reason, stats = rm.parse_schemata_outcomes(outcomes, filt_by_test.get(key, 0), rec=rec)
            out[key] = _result(label, reason, stats, fail_fast, False, len(outcomes), len(test_arms))
    return out
