#!/usr/bin/env python3
"""Wave 0 live re-runner for stored ambiguous_partial_kill backlog rows.

Extracts unique (repo_id, test_selector) pairs from Wave 1/2 skipped logs
(TS/Rust/AIDev Python/local Python), rejects holdout_v1 + holdout_v2 via
HoldoutGuard, and re-runs each repo's target tests through the tightened
live (S, A, C) mutators so every promoted DEFECT has verified stack-frame
attribution and schema_version=2 records attached.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import collections
import concurrent.futures
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from holdout_guard import HoldoutGuard  # noqa: E402
import py_mutator  # noqa: E402
import rust_mutator  # noqa: E402
from sac_verdict import attach_sac_metadata  # noqa: E402
import vitest_mutator  # noqa: E402


def collect_backlog_targets(
    mined_root: Path,
    langs: set[str],
    guard: HoldoutGuard,
) -> dict[str, dict[str, set[str]]]:
    """Return {lang: {repo_id: set(test_selector)}} for ambiguous_partial_kill rows."""
    file_map = {
        "typescript": "mined_ts_w2_skipped.jsonl",
        "rust": "mined_rs_skipped.jsonl",
        "python": "mined_py_aidev_skipped.jsonl",
    }
    targets: dict[str, dict[str, set[str]]] = {l: collections.defaultdict(set) for l in langs}
    for lang, fname in file_map.items():
        if lang not in langs:
            continue
        matches = sorted(mined_root.rglob(fname))
        if not matches:
            continue
        for line in matches[0].read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rsn = str(row.get("reason") or row.get("verdict_reason") or "")
            if not rsn.startswith("ambiguous_partial_kill"):
                continue
            rid = str(row.get("repo_id") or "")
            sel = str(row.get("test_selector") or "")
            if not rid or not sel or "/" not in rid:
                continue
            if guard.reject_reason({"repo_id": rid, "test_selector": sel}, exclude_dev_modules=True, check_word_sut=False) is not None:
                continue
            targets[lang][rid].add(sel)
    return targets


def _rerun_repo_ts(
    repo_id: str,
    selectors: set[str],
    work_root: Path,
    binary: Path,
    out_path: Path,
    skipped_path: Path,
    docker_image: str,
) -> dict[str, Any]:
    dest = work_root / f"ts_{repo_id.replace('/', '__')}"
    try:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "10", f"https://github.com/{repo_id}.git", str(dest)],
            capture_output=True, text=True, check=True, timeout=120,
        )
        for cmd in (
            ["npm", "install", "--ignore-scripts", "--no-audit", "--no-fund"],
            ["npm", "install", "--ignore-scripts", "--no-save", "--no-audit", "--no-fund", "@stryker-mutator/core", "@stryker-mutator/vitest-runner"],
        ):
            p = subprocess.run(cmd, cwd=dest, capture_output=True, text=True, check=False, timeout=180)
            if p.returncode != 0:
                return {"repo_id": repo_id, "lang": "typescript", "status": "skip_npm", "emitted": 0, "defects": 0}
        res = vitest_mutator.run_repo(
            dest, repo_id, binary, out_path,
            concurrency=1, limit=max(len(selectors), 10),
            sandbox_docker=True, docker_image=docker_image,
            skipped_out=skipped_path, selection_mode="suspicious",
        )
        return {"repo_id": repo_id, "lang": "typescript", "status": "ok", "emitted": res.get("emitted", 0)}
    except Exception as exc:
        return {"repo_id": repo_id, "lang": "typescript", "status": f"err:{type(exc).__name__}", "emitted": 0}
    finally:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def _rerun_repo_rust(
    repo_id: str,
    selectors: set[str],
    work_root: Path,
    binary: Path,
    out_path: Path,
    skipped_path: Path,
    docker_image: str,
) -> dict[str, Any]:
    dest = work_root / f"rs_{repo_id.replace('/', '__')}"
    try:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "10", f"https://github.com/{repo_id}.git", str(dest)],
            capture_output=True, text=True, check=True, timeout=120,
        )
        fp = subprocess.run(["cargo", "fetch", "--quiet"], cwd=dest, env={**os.environ, "CARGO_BUILD_JOBS": "2"}, capture_output=True, text=True, check=False, timeout=180)
        if fp.returncode != 0:
            return {"repo_id": repo_id, "lang": "rust", "status": "skip_fetch", "emitted": 0}
        res = rust_mutator.run_repo(
            dest, repo_id, binary, out_path,
            jobs=1, build_jobs=2, limit=max(len(selectors), 10),
            sandbox_docker=True, in_place=True, use_schemata=True,
            docker_image=docker_image, skipped_out=skipped_path, selection_mode="suspicious",
        )
        return {"repo_id": repo_id, "lang": "rust", "status": "ok", "emitted": res.get("emitted", 0)}
    except Exception as exc:
        return {"repo_id": repo_id, "lang": "rust", "status": f"err:{type(exc).__name__}", "emitted": 0}
    finally:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def _rerun_repo_py(
    repo_id: str,
    selectors: set[str],
    work_root: Path,
    binary: Path,
    out_path: Path,
    skipped_path: Path,
    docker_image: str,
) -> dict[str, Any]:
    dest = work_root / f"py_{repo_id.replace('/', '__')}"
    try:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "10", f"https://github.com/{repo_id}.git", str(dest)],
            capture_output=True, text=True, check=True, timeout=120,
        )
        dump = subprocess.run(
            [str(binary), "--root", str(dest), "--dump-pairs", "--repo-id", repo_id],
            capture_output=True, text=True, check=True, timeout=300,
        )
        recs = [json.loads(l) for l in dump.stdout.splitlines() if l.strip()]
        chosen = [r for r in recs if r.get("language") == "python" and r.get("test_selector") in selectors and r.get("sut_file_path")]
        emitted = 0
        for prec in chosen:
            summary = py_mutator.run_case(
                prec, scratch=work_root, timeout_sec=60,
                docker_image=docker_image, venv_override=Path("/opt/pyminer-venv"),
                work_dir_override=dest, use_image_python=True,
            )
            lbl, rsn, st = py_mutator.classify_case_verdict(summary, prec)
            if lbl is not None:
                row: dict[str, Any] = {
                    "repo_id": repo_id, "test_selector": prec["test_selector"],
                    "language": "python", "label": lbl, "verdict_reason": rsn, "stats": st,
                }
                attach_sac_metadata(row, label=lbl, reason=rsn, stats=st, sampling_slice="backlog_rerun", rec=prec)
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                emitted += 1
            else:
                srow: dict[str, Any] = {
                    "repo_id": repo_id, "test_selector": prec["test_selector"],
                    "language": "python", "reason": rsn, "stats": st,
                }
                attach_sac_metadata(srow, label=None, reason=rsn, stats=st, sampling_slice="backlog_rerun", rec=prec)
                with open(skipped_path, "a", encoding="utf-8") as sfh:
                    sfh.write(json.dumps(srow) + "\n")
        return {"repo_id": repo_id, "lang": "python", "status": "ok", "emitted": emitted}
    except Exception as exc:
        return {"repo_id": repo_id, "lang": "python", "status": f"err:{type(exc).__name__}", "emitted": 0}
    finally:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live re-run of ambiguous_partial_kill backlog under (S, A, C)")
    parser.add_argument("--mined-root", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skipped-out", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--langs", default="typescript,rust,python")
    parser.add_argument("--docker-image", required=True)
    parser.add_argument("--py-docker-image", default="testaudit/py-miner:arm64")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    guard = HoldoutGuard(print_summary=True)
    lang_set = {x.strip() for x in args.langs.split(",") if x.strip()}
    targets = collect_backlog_targets(args.mined_root, lang_set, guard)
    jobs = [(lang, rid, sels) for lang, m in targets.items() for rid, sels in sorted(m.items())]
    print(f"[backlog] {len(jobs)} repo jobs across { {l: sum(len(s) for s in m.values()) for l, m in targets.items()} }", flush=True)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.skipped_out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    t0 = time.time()

    def _run(job: tuple[str, str, set[str]]) -> dict[str, Any]:
        lang, rid, sels = job
        if lang == "typescript":
            return _rerun_repo_ts(rid, sels, args.work_dir, args.binary, args.out, args.skipped_out, args.docker_image)
        if lang == "rust":
            return _rerun_repo_rust(rid, sels, args.work_dir, args.binary, args.out, args.skipped_out, args.docker_image)
        return _rerun_repo_py(rid, sels, args.work_dir, args.binary, args.out, args.skipped_out, args.py_docker_image)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_run, jobs):
            with lock:
                print(f"[{time.time() - t0:6.1f}s] {res['lang']} {res['repo_id']} -> {res['status']} emitted={res.get('emitted', 0)}", flush=True)


if __name__ == "__main__":
    main()
