#!/usr/bin/env python3
"""Scoped C# (S, A, C) mutation worker harness using `dotnet test --no-build`.

Enforces:
- HoldoutGuard rejection + AIDev holdout rejection before mutating any repo.
- Scoped line-level deterministic C# mutants inside sut_line_span (boolean/relational/
  logical/return-constant/statement-deletion), always reverting in finally.
- Exact (S, A, C) outcome classification via sac_verdict.classify_sac.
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
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from holdout_guard import HoldoutGuard  # noqa: E402
from sac_verdict import attach_sac_metadata, classify_sac, taint_suspicion_score  # noqa: E402

DEFAULT_BIN = Path(os.environ.get("TEST_AUDIT_BIN", "/tmp/ta-scratch-mining/target/release/test-audit"))
DEFAULT_SCRATCH = Path("/tmp/ta-scratch-mining")
MAX_MUTANTS = 14
MUTANT_ENV_VAR = "TESTAUDIT_MUTANT_ID"

MSBUILD_NO_ZOMBIE_ENV = {
    "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    "DOTNET_NOLOGO": "1",
    "DOTNET_BUILDD_DISABLE": "1",
    "DOTNET_CLI_USE_MSBUILD_SERVER": "0",
    "DOTNET_CLI_DO_NOT_USE_MSBUILD_SERVER": "1",
    "MSBUILDDISABLENODEREUSE": "1",
    "DOTNET_gcServer": "0",
    "DOTNET_ROLL_FORWARD": "Major",
    "UseSharedCompilation": "false",
}
MSBUILD_FAST_FLAGS = [
    "-p:RunAnalyzersDuringBuild=false",
    "-p:UseSharedCompilation=false",
    "/nr:false",
    "-m:2",
]

CS_ASSERT_RE = re.compile(
    r"(Xunit\.Sdk|AssertionException|AssertFailedException|FluentAssertions|Shouldly|Assert\.|Expected:|Actual:|Throws|ThrowAsync|ExpectedException|did not throw)",
    re.IGNORECASE,
)
CS_TEST_FRAME_RE = re.compile(r"in\s+[^\n]*Tests?\.cs:line\s+\d+", re.IGNORECASE)
CS_CRASH_RE = re.compile(
    r"(NullReferenceException|ArgumentNullException|ArgumentException|InvalidOperationException|IndexOutOfRangeException|KeyNotFoundException|DivideByZeroException|FormatException|TimeoutException)",
    re.IGNORECASE,
)
CS_COMPILE_ERR_RE = re.compile(r"error\s+CS\d+", re.IGNORECASE)

_CS_REL_SWAPS: list[tuple[str, str]] = [
    ("==", "!="),
    ("!=", "=="),
    ("<=", "<"),
    (">=", ">"),
    (" && ", " || "),
    (" || ", " && "),
]


def classify_dotnet_outcome(returncode: int, output: str) -> str:
    if returncode == 0:
        return "S"
    if CS_COMPILE_ERR_RE.search(output):
        return "invalid"
    if CS_ASSERT_RE.search(output):
        return "A"
    first_frame = re.search(r"^\s*at\s+[^\n]+", output, re.MULTILINE)
    if first_frame and CS_TEST_FRAME_RE.search(first_frame.group(0)):
        return "A"
    if CS_CRASH_RE.search(output):
        return "C"
    return "C"


def generate_cs_mutants(src: str, span: list[int] | None) -> list[dict[str, Any]]:
    lines = src.splitlines(keepends=True)
    lo = max(1, int(span[0])) if span and len(span) == 2 and span[0] > 0 else 1
    hi = min(len(lines), int(span[1])) if span and len(span) == 2 and span[1] >= lo else len(lines)
    mutants: list[dict[str, Any]] = []
    for ln in range(lo, hi + 1):
        line = lines[ln - 1]
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("["):
            continue
        if stripped.startswith(("using ", "namespace ", "public class", "private class", "internal class", "public interface", "{", "}")):
            continue
        # Return literal replacements
        m_ret_bool = re.search(r"\breturn\s+(true|false)\s*;", line)
        if m_ret_bool:
            old = m_ret_bool.group(1)
            new = "false" if old == "true" else "true"
            mutants.append({
                "line": ln,
                "op": "return-bool-flip",
                "is_vb": True,
                "is_ret": True,
                "before": stripped[:160],
                "after": line.replace(f"return {old}", f"return {new}", 1).strip()[:160],
                "new_line": line.replace(f"return {old}", f"return {new}", 1),
            })
            continue
        m_ret_num = re.search(r"\breturn\s+(-?\d+)\s*;", line)
        if m_ret_num:
            old = m_ret_num.group(1)
            new = "0" if old != "0" else "1"
            mutants.append({
                "line": ln,
                "op": "return-constant",
                "is_vb": True,
                "is_ret": True,
                "before": stripped[:160],
                "after": line.replace(f"return {old}", f"return {new}", 1).strip()[:160],
                "new_line": line.replace(f"return {old}", f"return {new}", 1),
            })
        elif stripped.startswith("return ") and stripped.endswith(";") and "return;" not in stripped:
            mutants.append({
                "line": ln,
                "op": "return-default",
                "is_vb": True,
                "is_ret": True,
                "before": stripped[:160],
                "after": line[: len(line) - len(line.lstrip())] + "return default!;",
                "new_line": line[: len(line) - len(line.lstrip())] + "return default!;\n",
            })
        # Relational / logical flips
        for old, new in _CS_REL_SWAPS:
            if old in stripped:
                mutants.append({
                    "line": ln,
                    "op": "relational-logical-flip",
                    "is_vb": True,
                    "is_ret": False,
                    "before": stripped[:160],
                    "after": line.replace(old, new, 1).strip()[:160],
                    "new_line": line.replace(old, new, 1),
                })
                break
        # Simple true/false literal flip outside return
        if "true" in stripped and not stripped.startswith("return "):
            mutants.append({
                "line": ln,
                "op": "boolean-flip",
                "is_vb": True,
                "is_ret": False,
                "before": stripped[:160],
                "after": re.sub(r"\btrue\b", "false", line, count=1).strip()[:160],
                "new_line": re.sub(r"\btrue\b", "false", line, count=1),
            })
        elif "false" in stripped and not stripped.startswith("return "):
            mutants.append({
                "line": ln,
                "op": "boolean-flip",
                "is_vb": True,
                "is_ret": False,
                "before": stripped[:160],
                "after": re.sub(r"\bfalse\b", "true", line, count=1).strip()[:160],
                "new_line": re.sub(r"\bfalse\b", "true", line, count=1),
            })
        # Statement deletion for non-return simple statements
        if stripped.endswith(";") and not stripped.startswith(("return ", "var ", "if ", "else", "for ", "while ", "throw ")):
            indent = line[: len(line) - len(line.lstrip())]
            mutants.append({
                "line": ln,
                "op": "delete-statement",
                "is_vb": False,
                "is_ret": False,
                "before": stripped[:160],
                "after": "/* deleted */",
                "new_line": f"{indent}/* deleted */\n",
            })
    # Prioritize value/branch mutants first
    vb = [m for m in mutants if m["is_vb"]]
    dl = [m for m in mutants if not m["is_vb"]]
    return (vb + dl)[:MAX_MUTANTS]


def _is_wrappable_stmt(stripped: str) -> bool:
    if not stripped.endswith(";"):
        return False
    if stripped.startswith((
        "var ", "const ", "if ", "else", "for ", "foreach ", "while ", "using ",
        "case ", "default:", "{", "}", "public ", "private ", "internal ", "protected ",
        "static ", "readonly ", "event ", "delegate ", "return;",
    )):
        return False
    return stripped.count("(") == stripped.count(")") and stripped.count("{") == stripped.count("}")


def generate_cs_schemata(src: str, mutants: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Wrap eligible single-line mutants with TESTAUDIT_MUTANT_ID gates for a single build.

    Returns (instrumented_src, schemata_entries_with_slot).
    """
    lines = src.splitlines(keepends=True)
    by_line: dict[int, list[dict[str, Any]]] = {}
    for m in mutants:
        ln = int(m["line"])
        if 1 <= ln <= len(lines):
            by_line.setdefault(ln, []).append(m)

    entries: list[dict[str, Any]] = []
    next_slot = 1
    out_lines = list(lines)
    for ln, line_muts in sorted(by_line.items()):
        orig = lines[ln - 1]
        stripped = orig.strip()
        if not _is_wrappable_stmt(stripped):
            continue
        indent = orig[: len(orig) - len(orig.lstrip())]
        nl = "\n" if orig.endswith("\n") else ""
        # Chain if/else-if gates for all mutants on this line
        chain: list[str] = []
        for m in line_muts:
            slot = next_slot
            next_slot += 1
            mut_stmt = m["new_line"].strip()
            guard = f'int.TryParse(System.Environment.GetEnvironmentVariable("{MUTANT_ENV_VAR}"), out var __m_{slot}) && __m_{slot} == {slot}'
            kw = "if" if not chain else "else if"
            chain.append(f"{indent}{kw} ({guard}) {{ {mut_stmt} }}{nl}")
            entries.append({**m, "slot": slot})
        chain.append(f"{indent}else {{ {stripped} }}{nl}")
        out_lines[ln - 1] = "".join(chain)
    return "".join(out_lines), entries


def _run_dotnet(
    cmd: list[str],
    cwd: Path,
    timeout_sec: int = 120,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, **MSBUILD_NO_ZOMBIE_ENV}
    if extra_env:
        env.update(extra_env)
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False, timeout=timeout_sec)


def _find_project_for_test(repo_dir: Path, test_rel: str) -> Path | None:
    cur = (repo_dir / test_rel).parent
    while cur != repo_dir.parent:
        csprojs = sorted(cur.glob("*.csproj"))
        if csprojs:
            return csprojs[0]
        if cur == repo_dir:
            break
        cur = cur.parent
    return None


def _select_with_control(
    items: list[tuple[float, str, dict[str, Any]]],
    limit: int,
    seed: str,
    selection_mode: str = "suspicious",
) -> list[tuple[str, dict[str, Any]]]:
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
    selected = [("suspicious", x[2]) for x in ordered[:n_susp]]
    rest = ordered[n_susp:]
    rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16))
    selected.extend(("random_control", x[2]) for x in rng.sample(rest, min(limit - n_susp, len(rest))))
    return selected


def run_repo(
    repo_dir: Path,
    repo_id: str,
    binary: Path,
    out_path: Path,
    *,
    skipped_out: Path | None = None,
    limit: int = 20,
    timeout_sec: int = 90,
    aidev_holdout: Path | None = None,
    skip_holdout_check: bool = False,
    skip_aidev_holdout_check: bool = False,
    selection_mode: str = "suspicious",
) -> dict[str, Any]:
    if not skip_aidev_holdout_check and aidev_holdout and aidev_holdout.is_file():
        held = {l.strip() for l in aidev_holdout.read_text(encoding="utf-8").splitlines() if l.strip()}
        if repo_id in held:
            return {"repo_id": repo_id, "skipped": "aidev_holdout_repo", "emitted": 0}
    if not shutil.which("dotnet"):
        return {"repo_id": repo_id, "skipped": "dotnet_not_found", "emitted": 0}

    guard = None if skip_holdout_check else HoldoutGuard(print_summary=False)
    dump = subprocess.run(
        [str(binary), "--root", str(repo_dir), "--dump-pairs", "--repo-id", repo_id],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    records = [json.loads(l) for l in dump.stdout.split("\n") if l.strip()]
    cs_records = [r for r in records if r.get("language") == "csharp" and r.get("sut_file_path")]
    if guard is not None:
        cs_records = [r for r in cs_records if guard.reject_reason(r, exclude_dev_modules=True, check_word_sut=False) is None]

    scored = [(taint_suspicion_score(r), r["test_selector"], r) for r in cs_records]
    chosen = _select_with_control(scored, limit, seed=f"cs:{repo_id}", selection_mode=selection_mode)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    emitted = 0
    skipped_cnt = 0
    built_projects: set[Path] = set()

    def _log_skip(rec: dict[str, Any], reason: str, stats: dict[str, Any] | None = None, *, slice_name: str = "suspicious") -> None:
        nonlocal skipped_cnt
        skipped_cnt += 1
        if skipped_out is not None:
            skipped_out.parent.mkdir(parents=True, exist_ok=True)
            srow: dict[str, Any] = {
                "repo_id": repo_id,
                "test_selector": rec["test_selector"],
                "language": "csharp",
                "reason": reason,
                "stats": stats or {},
            }
            attach_sac_metadata(srow, label=None, reason=reason, stats=stats or {}, sampling_slice=slice_name, rec=rec)
            with open(skipped_out, "a", encoding="utf-8") as sfh:
                sfh.write(json.dumps(srow) + "\n")

    for slice_name, rec in chosen:
        proj = _find_project_for_test(repo_dir, rec["file_path"])
        if proj is None:
            _log_skip(rec, "missing_csproj")
            continue
        if proj not in built_projects:
            bp = _run_dotnet(["dotnet", "build", str(proj), "--nologo", "-v", "q", *MSBUILD_FAST_FLAGS], cwd=repo_dir, timeout_sec=180)
            if bp.returncode != 0:
                _log_skip(rec, "build_failed")
                continue
            built_projects.add(proj)

        flt = f"FullyQualifiedName~{rec['test_selector']}"
        base_p = _run_dotnet(
            ["dotnet", "test", str(proj), "--no-build", "--nologo", "-v", "q", "--filter", flt],
            cwd=repo_dir,
            timeout_sec=timeout_sec,
            extra_env={MUTANT_ENV_VAR: "0"},
        )
        if base_p.returncode != 0:
            _log_skip(rec, "not_runnable")
            continue

        sut_path = repo_dir / rec["sut_file_path"]
        if not sut_path.is_file():
            _log_skip(rec, "missing_sut_file")
            continue
        orig_bytes = sut_path.read_bytes()
        orig_src = orig_bytes.decode("utf-8", errors="replace")
        mutants = generate_cs_mutants(orig_src, rec.get("sut_line_span"))
        if not mutants:
            _log_skip(rec, "no_mutants")
            continue

        s_cnt = a_cnt = c_cnt = inv_cnt = vb_valid = ret_valid = ret_survived = 0
        surviving_diffs: list[dict[str, Any]] = []
        used_schemata = False

        # Try single-build env-var schemata first
        schemata_src, schemata_entries = generate_cs_schemata(orig_src, mutants)
        if schemata_entries:
            try:
                sut_path.write_text(schemata_src, encoding="utf-8")
                sbp = _run_dotnet(
                    ["dotnet", "build", str(proj), "--nologo", "-v", "q", *MSBUILD_FAST_FLAGS],
                    cwd=repo_dir,
                    timeout_sec=180,
                )
                if sbp.returncode == 0:
                    used_schemata = True
                    for m in schemata_entries:
                        try:
                            mp = _run_dotnet(
                                ["dotnet", "test", str(proj), "--no-build", "--nologo", "-v", "q", "--filter", flt],
                                cwd=repo_dir,
                                timeout_sec=timeout_sec,
                                extra_env={MUTANT_ENV_VAR: str(m["slot"])},
                            )
                            outcome = classify_dotnet_outcome(mp.returncode, mp.stdout + mp.stderr)
                        except subprocess.TimeoutExpired:
                            outcome = "C"
                        if outcome == "invalid":
                            inv_cnt += 1
                            continue
                        if m["is_vb"]:
                            vb_valid += 1
                            if m["is_ret"]:
                                ret_valid += 1
                            if outcome == "S":
                                s_cnt += 1
                                if m["is_ret"]:
                                    ret_survived += 1
                                surviving_diffs.append({
                                    "file": rec["sut_file_path"],
                                    "line": m["line"],
                                    "op": m["op"],
                                    "before": m["before"],
                                    "after": m["after"],
                                })
                            elif outcome == "A":
                                a_cnt += 1
                            else:
                                c_cnt += 1
                        elif outcome in ("A", "C"):
                            c_cnt += 1
            finally:
                sut_path.write_bytes(orig_bytes)

        if not used_schemata:
            lines = orig_src.splitlines(keepends=True)
            for m in mutants:
                mutated = list(lines)
                mutated[m["line"] - 1] = m["new_line"]
                try:
                    sut_path.write_text("".join(mutated), encoding="utf-8")
                    mp = _run_dotnet(
                        ["dotnet", "test", str(proj), "--nologo", "-v", "q", *MSBUILD_FAST_FLAGS, "--filter", flt],
                        cwd=repo_dir,
                        timeout_sec=timeout_sec,
                    )
                    outcome = classify_dotnet_outcome(mp.returncode, mp.stdout + mp.stderr)
                except subprocess.TimeoutExpired:
                    outcome = "C"
                finally:
                    sut_path.write_bytes(orig_bytes)

                if outcome == "invalid":
                    inv_cnt += 1
                    continue
                if m["is_vb"]:
                    vb_valid += 1
                    if m["is_ret"]:
                        ret_valid += 1
                    if outcome == "S":
                        s_cnt += 1
                        if m["is_ret"]:
                            ret_survived += 1
                        surviving_diffs.append({
                            "file": rec["sut_file_path"],
                            "line": m["line"],
                            "op": m["op"],
                            "before": m["before"],
                            "after": m["after"],
                        })
                    elif outcome == "A":
                        a_cnt += 1
                    else:
                        c_cnt += 1
                elif outcome in ("A", "C"):
                    c_cnt += 1

        label, reason, stats = classify_sac(
            s=s_cnt,
            a=a_cnt,
            c=c_cnt,
            invalid=inv_cnt,
            valid_behavioral=vb_valid,
            ret_valid=ret_valid,
            ret_survived=ret_survived,
            surviving_diffs=surviving_diffs,
            rec=rec,
            test_selector=rec["test_selector"],
        )
        if label is not None:
            row = {
                "repo_id": repo_id,
                "test_selector": rec["test_selector"],
                "language": "csharp",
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
            emitted += 1
        else:
            _log_skip(rec, reason, stats, slice_name=slice_name)

    return {
        "repo_id": repo_id,
        "cs_records_total": len(cs_records),
        "selected": len(chosen),
        "emitted": emitted,
        "skipped": skipped_cnt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Scoped C# (S, A, C) mutation worker harness")
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_SCRATCH / "mined_cs_pairs.jsonl")
    parser.add_argument("--skipped-out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--aidev-holdout", type=Path, default=None)
    parser.add_argument("--selection-mode", choices=("suspicious", "random"), default="suspicious")
    parser.add_argument("--skip-holdout-check", action="store_true")
    parser.add_argument("--skip-aidev-holdout-check", action="store_true")
    args = parser.parse_args()
    res = run_repo(
        args.repo_dir,
        args.repo_id or args.repo_dir.name,
        args.binary,
        args.out,
        skipped_out=args.skipped_out,
        limit=args.limit,
        aidev_holdout=args.aidev_holdout,
        skip_holdout_check=args.skip_holdout_check,
        skip_aidev_holdout_check=args.skip_aidev_holdout_check,
        selection_mode=args.selection_mode,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
