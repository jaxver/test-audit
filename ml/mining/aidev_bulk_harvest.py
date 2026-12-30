#!/usr/bin/env python3
"""Multi-worker bulk harvester for permissive AIDev Rust & Vitest repositories.

Enforces:
- Hard rejection of every repo in aidev_holdout_repos.txt (20% repo-disjoint holdout).
- CUDA_VISIBLE_DEVICES="" (zero GPU usage).
- MemAvailable >= 20 GiB and free disk >= 8 GiB guards; cleans up each repo immediately.
- npm/pnpm installs run strictly with --ignore-scripts before offline Docker mutation runs.
- Rust runs use mandatory cargo llvm-cov covered-line filtering inside offline Docker.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import concurrent.futures
import json
import queue as py_queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rust_mutator  # noqa: E402
import vitest_mutator  # noqa: E402

HEAVY_RUST_DEPS = ("openssl", "git2", "libgit2", "sqlite", "wasm", "pyo3", "napi", "rocksdb", "opencv")


def mem_available_gib() -> float:
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 999.0


def disk_free_gib(path: Path) -> float:
    st = shutil.disk_usage(path)
    return st.free / (1024 ** 3)


def gh_raw(full_name: str, rel: str) -> str | None:
    for branch in ("main", "master"):
        url = f"https://raw.githubusercontent.com/{full_name}/{branch}/{rel}"
        req = urllib.request.Request(url, headers={"User-Agent": "test-audit-mining"})
        try:
            with urllib.request.urlopen(req, timeout=6) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception:
            continue
    return None


def load_holdout(path: Path) -> set[str]:
    assert path.is_file(), f"Missing AIDev holdout file: {path}"
    return {l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}


def probe_ts_repo(full_name: str) -> bool:
    txt = gh_raw(full_name, "package.json")
    if not txt:
        return False
    try:
        pkg = json.loads(txt)
    except json.JSONDecodeError:
        return False
    if "workspaces" in pkg:
        return False
    deps = {**(pkg.get("dependencies") or {}), **(pkg.get("devDependencies") or {})}
    return "vitest" in deps and len(deps) <= 45


def probe_rust_repo(full_name: str) -> bool:
    txt = gh_raw(full_name, "Cargo.toml")
    if not txt:
        return False
    if "[package]" not in txt or "[workspace]" in txt or txt.count("\n") > 75:
        return False
    low = txt.lower()
    return not any(k in low for k in HEAVY_RUST_DEPS)


def harvest_one_ts(
    rec: dict[str, Any],
    work_root: Path,
    binary: Path,
    out_path: Path,
    holdout_path: Path,
    docker_image: str,
    target_limit: int,
) -> dict[str, Any]:
    full_name = rec["full_name"]
    slug = full_name.replace("/", "__")
    dest = work_root / slug
    try:
        if not probe_ts_repo(full_name):
            return {"repo_id": full_name, "status": "skip_probe", "emitted": 0}
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", f"https://github.com/{full_name}.git", str(dest)],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        # Strict --ignore-scripts install before network-isolated Docker run
        for install_cmd in (
            ["npm", "install", "--ignore-scripts", "--no-audit", "--no-fund"],
            ["npm", "install", "--ignore-scripts", "--no-save", "--no-audit", "--no-fund", "@stryker-mutator/core", "@stryker-mutator/vitest-runner"],
        ):
            p = subprocess.run(install_cmd, cwd=dest, capture_output=True, text=True, check=False, timeout=180)
            if p.returncode != 0:
                return {"repo_id": full_name, "status": "skip_npm_install", "emitted": 0}
        res = vitest_mutator.run_repo(
            dest,
            full_name,
            binary,
            out_path,
            concurrency=1,
            limit=target_limit,
            sandbox_docker=True,
            docker_image=docker_image,
            aidev_holdout=holdout_path,
            skip_holdout_check=False,
        )
        return {"repo_id": full_name, "status": "ok", "emitted": res.get("emitted", 0), "targets": res.get("targets", 0)}
    except Exception as exc:
        return {"repo_id": full_name, "status": f"err:{type(exc).__name__}", "emitted": 0}
    finally:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def harvest_one_rust(
    rec: dict[str, Any],
    work_root: Path,
    binary: Path,
    out_path: Path,
    holdout_path: Path,
    docker_image: str,
    target_limit: int,
) -> dict[str, Any]:
    full_name = rec["full_name"]
    slug = full_name.replace("/", "__")
    dest = work_root / slug
    try:
        if not probe_rust_repo(full_name):
            return {"repo_id": full_name, "status": "skip_probe", "emitted": 0}
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", f"https://github.com/{full_name}.git", str(dest)],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        env = {**os.environ, "CARGO_BUILD_JOBS": "2"}
        fp = subprocess.run(["cargo", "fetch", "--quiet"], cwd=dest, env=env, capture_output=True, text=True, check=False, timeout=180)
        if fp.returncode != 0:
            return {"repo_id": full_name, "status": "skip_cargo_fetch", "emitted": 0}
        res = rust_mutator.run_repo(
            dest,
            full_name,
            binary,
            out_path,
            jobs=1,
            build_jobs=2,
            list_only=False,
            limit=target_limit,
            sandbox_docker=True,
            in_place=True,
            docker_image=docker_image,
            aidev_holdout=holdout_path,
            skip_holdout_check=False,
        )
        return {
            "repo_id": full_name,
            "status": "ok",
            "emitted": res.get("emitted", 0),
            "selected": res.get("rust_records_selected", 0),
        }
    except Exception as exc:
        return {"repo_id": full_name, "status": f"err:{type(exc).__name__}", "emitted": 0}
    finally:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk AIDev Rust/Vitest harvester")
    parser.add_argument("--lang", choices=("ts", "rust"), required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--holdout-file", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--done-file", type=Path, required=True)
    parser.add_argument("--docker-image", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-repos", type=int, default=40)
    parser.add_argument("--target-limit", type=int, default=3)
    args = parser.parse_args()

    holdout = load_holdout(args.holdout_file)
    done: set[str] = set()
    if args.done_file.is_file():
        done = {l.strip() for l in args.done_file.read_text(encoding="utf-8").splitlines() if l.strip()}

    # Prefer mid-sized repos (active PRs, compact codebase)
    all_rows = [json.loads(l) for l in open(args.catalog, encoding="utf-8") if l.strip()]
    candidates = [
        r for r in all_rows
        if r.get("full_name") not in holdout
        and r.get("full_name") not in done
        and 1 <= int(r.get("pr_count", 0)) <= 45
        and int(r.get("stars", 0)) >= 20
    ]
    print(
        f"[bulk:{args.lang}] holdout={len(holdout)} done={len(done)} "
        f"candidates={len(candidates)} max_repos={args.max_repos} workers={args.workers}",
        flush=True,
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.done_file.parent.mkdir(parents=True, exist_ok=True)

    q: py_queue.Queue[dict[str, Any]] = py_queue.Queue()
    for r in candidates:
        q.put(r)

    lock = threading.Lock()
    ok_repos = 0
    total_emitted = 0
    t0 = time.time()

    def worker(wid: int) -> None:
        nonlocal ok_repos, total_emitted
        while True:
            with lock:
                if ok_repos >= args.max_repos:
                    return
            if mem_available_gib() < 20.0 or disk_free_gib(args.work_dir) < 8.0:
                print(
                    f"[bulk:{args.lang}] w{wid}: guard pause mem={mem_available_gib():.1f}GiB "
                    f"disk={disk_free_gib(args.work_dir):.1f}GiB",
                    flush=True,
                )
                return
            try:
                rec = q.get_nowait()
            except py_queue.Empty:
                return
            fn = rec["full_name"]
            assert fn not in holdout, f"Holdout leaked: {fn}"
            if args.lang == "ts":
                res = harvest_one_ts(rec, args.work_dir, args.binary, args.out, args.holdout_file, args.docker_image, args.target_limit)
            else:
                res = harvest_one_rust(rec, args.work_dir, args.binary, args.out, args.holdout_file, args.docker_image, args.target_limit)
            with lock:
                with open(args.done_file, "a", encoding="utf-8") as df:
                    df.write(fn + "\n")
                if res["status"] == "ok":
                    ok_repos += 1
                    total_emitted += int(res.get("emitted", 0))
                print(
                    f"[{time.time() - t0:6.1f}s] w{wid} {args.lang} {fn} -> {res['status']} "
                    f"emitted={res.get('emitted', 0)} [ok_repos={ok_repos}/{args.max_repos} "
                    f"total_emitted={total_emitted} disk_free={disk_free_gib(args.work_dir):.1f}GiB]",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(worker, wid) for wid in range(args.workers)]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    print(f"[bulk:{args.lang}] DONE ok_repos={ok_repos} total_emitted={total_emitted}", flush=True)


if __name__ == "__main__":
    main()
