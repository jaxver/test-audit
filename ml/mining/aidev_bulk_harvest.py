#!/usr/bin/env python3
"""Multi-worker bulk harvester for permissive AIDev Rust, Vitest, and Python repositories.

Enforces:
- Hard rejection of every repo in aidev_holdout_repos.txt (20% repo-disjoint holdout).
- CUDA_VISIBLE_DEVICES="" (zero GPU usage).
- MemAvailable >= 20 GiB and free disk >= 15 GiB guards with active cache pruning.
- npm/pnpm installs run strictly with --ignore-scripts before offline Docker mutation runs.
- Rust runs use mandatory cargo llvm-cov covered-line filtering inside offline Docker.
- Python runs create an isolated scratch venv and execute via offline Docker py_mutator.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import concurrent.futures
import glob
import hashlib
import json
import queue as py_queue
import random
import re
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

from holdout_guard import HoldoutGuard  # noqa: E402
import py_mutator  # noqa: E402
import rust_mutator  # noqa: E402
import vitest_mutator  # noqa: E402

MIN_DISK_FREE_GIB = 15.0
HEAVY_RUST_DEPS = (
    "openssl",
    "git2",
    "libgit2",
    "sqlite",
    "wasm",
    "pyo3",
    "napi",
    "rocksdb",
    "opencv",
    "aws-lc",
    "ring",
    "reqwest",
    "hyper",
    "tonic",
    "rustls",
    "rdkafka",
    "zstd-sys",
    "clang",
    "llvm",
    "cuda",
)
HEAVY_PY_DEPS = (
    "torch",
    "tensorflow",
    "jax",
    "scipy",
    "numpy",
    "pandas",
    "polars",
    "psycopg",
    "playwright",
    "selenium",
    "opencv",
    "transformers",
    "cuda",
    "triton",
    "docker",
    "kubernetes",
)
PY_WEAK_ASSERT_RE = re.compile(r"\b(is not None|isinstance\(|len\(.*?\)\s*>=\s*0|assert\s+\w+\s*$)", re.MULTILINE)
STALE_TMP_PATTERNS = (
    "/tmp/rsmut_*",
    "/tmp/rscov_*",
    "/tmp/tsmut_*",
    "/tmp/pymut_*",
    "/tmp/cargo-mutants-*",
)


def mem_available_gib() -> float:
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 999.0


def disk_free_gib(path: Path) -> float:
    st = shutil.disk_usage(path)
    return st.free / (1024 ** 3)


def prune_caches_if_low(work_dir: Path, min_gib: float = MIN_DISK_FREE_GIB, *, max_age_sec: int = 1200) -> tuple[float, float]:
    before = disk_free_gib(work_dir)
    if before >= min_gib:
        return before, before
    home = Path.home()
    for cache_dir in (home / ".npm" / "_cacache", home / ".cache" / "pip"):
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
    now = time.time()
    for pattern in STALE_TMP_PATTERNS:
        for match in glob.glob(pattern):
            p = Path(match)
            try:
                if (now - p.stat().st_mtime) > max_age_sec:
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        p.unlink(missing_ok=True)
            except OSError:
                continue
    after = disk_free_gib(work_dir)
    print(f"[disk-prune] free {before:.1f}GiB -> {after:.1f}GiB (floor={min_gib:.1f}GiB)", flush=True)
    return before, after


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


def default_skipped_path(out_path: Path) -> Path:
    stem = out_path.stem
    if "_pairs" in stem:
        return out_path.with_name(stem.replace("_pairs", "_skipped") + ".jsonl")
    return out_path.with_name(stem + "_skipped.jsonl")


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


def probe_py_repo(full_name: str) -> bool:
    pyproject = gh_raw(full_name, "pyproject.toml")
    setup_cfg = gh_raw(full_name, "setup.cfg") if not pyproject else None
    reqs = gh_raw(full_name, "requirements.txt")
    blob = "\n".join(x for x in (pyproject, setup_cfg, reqs) if x)
    if not blob:
        return False
    if not (pyproject or setup_cfg):
        return False
    low = blob.lower()
    if any(k in low for k in HEAVY_PY_DEPS):
        return False
    dep_lines = [l.strip() for l in (reqs or "").splitlines() if l.strip() and not l.strip().startswith("#")]
    if len(dep_lines) > 35:
        return False
    if pyproject and "pytest" not in low and not reqs:
        # Still allow compact pyproject repos; pytest is installed directly into the scratch venv
        return pyproject.count("\n") <= 120
    return "pytest" in low or bool(pyproject or setup_cfg)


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


def _py_suspicion_score(rec: dict[str, Any], recent_files: set[str]) -> float:
    ss = rec.get("static_signals") or {}
    score = 0.0
    if ss.get("cannot_fail"):
        score += 4.0
    mocks = int(ss.get("mock_setups", 0))
    if mocks >= 1 or py_mutator.has_mock_evidence(rec):
        score += 3.0 * min(max(mocks, 1), 4)
    asserts = int(ss.get("assertions", 0))
    if asserts == 0:
        score += 2.5
    elif asserts == 1:
        score += 1.5
    if PY_WEAK_ASSERT_RE.search(rec.get("test_code_normalized", "")):
        score += 1.5
    fp = str(rec.get("file_path") or "").replace("\\", "/")
    sp = str(rec.get("sut_file_path") or "").replace("\\", "/")
    if fp in recent_files or sp in recent_files:
        score += 2.0
    return score


def _select_with_control(
    items: list[tuple[float, str, Any]],
    limit: int,
    seed: str,
) -> list[tuple[str, Any]]:
    if not items or limit <= 0:
        return []
    ordered = sorted(items, key=lambda x: (-x[0], x[1]))
    if len(ordered) <= limit:
        return [("suspicious", x[2]) for x in ordered]
    n_susp = round(limit * 0.8)
    if limit >= 3:
        n_susp = min(n_susp, limit - 1)
    n_susp = max(0, min(n_susp, len(ordered)))
    selected: list[tuple[str, Any]] = [("suspicious", x[2]) for x in ordered[:n_susp]]
    rest = ordered[n_susp:]
    n_ctrl = min(limit - n_susp, len(rest))
    if n_ctrl > 0:
        rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16))
        selected.extend(("random_control", x[2]) for x in rng.sample(rest, n_ctrl))
    return selected


def harvest_one_ts(
    rec: dict[str, Any],
    work_root: Path,
    binary: Path,
    out_path: Path,
    skipped_path: Path,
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
            ["git", "clone", "--depth", "10", f"https://github.com/{full_name}.git", str(dest)],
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
            skipped_out=skipped_path,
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
    skipped_path: Path,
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
            ["git", "clone", "--depth", "10", f"https://github.com/{full_name}.git", str(dest)],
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
            skipped_out=skipped_path,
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


def harvest_one_py(
    rec: dict[str, Any],
    work_root: Path,
    binary: Path,
    out_path: Path,
    skipped_path: Path,
    holdout_path: Path,
    docker_image: str,
    target_limit: int,
) -> dict[str, Any]:
    full_name = rec["full_name"]
    slug = full_name.replace("/", "__")
    dest = work_root / slug
    try:
        if not probe_py_repo(full_name):
            return {"repo_id": full_name, "status": "skip_probe", "emitted": 0}
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "10", f"https://github.com/{full_name}.git", str(dest)],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        venv_dir = dest / ".venv"
        subprocess.run(["python3", "-m", "venv", str(venv_dir)], capture_output=True, text=True, check=True, timeout=60)
        pip_bin = str(venv_dir / "bin" / "pip")
        p_base = subprocess.run(
            [pip_bin, "install", "--no-cache-dir", "--quiet", "pytest", "coverage"],
            cwd=dest,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if p_base.returncode != 0:
            return {"repo_id": full_name, "status": "skip_pip_base", "emitted": 0}
        p_pkg = subprocess.run(
            [pip_bin, "install", "--no-cache-dir", "--quiet", "-e", "."],
            cwd=dest,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if p_pkg.returncode != 0:
            subprocess.run(
                [pip_bin, "install", "--no-cache-dir", "--quiet", "--no-deps", "-e", "."],
                cwd=dest,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        (venv_dir / ".ready").write_text("ok\n", encoding="utf-8")

        holdout = load_holdout(holdout_path)
        if full_name in holdout:
            return {"repo_id": full_name, "status": "skip_holdout", "emitted": 0}
        guard = HoldoutGuard(print_summary=False)
        dump = subprocess.run(
            [str(binary), "--root", str(dest), "--dump-pairs", "--repo-id", full_name],
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )
        records = [json.loads(line) for line in dump.stdout.split("\n") if line.strip()]
        py_records = [
            r for r in records
            if r.get("language") == "python"
            and guard.reject_reason(r, exclude_dev_modules=True, check_word_sut=False) is None
        ]
        if not py_records:
            return {"repo_id": full_name, "status": "ok", "emitted": 0, "selected": 0}

        recent_files = _recent_git_files(dest, n_commits=15)
        scored = [(_py_suspicion_score(r, recent_files), r["test_selector"], r) for r in py_records]
        chosen = _select_with_control(scored, target_limit, seed=f"py:{full_name}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        skipped_path.parent.mkdir(parents=True, exist_ok=True)
        emitted = 0
        for slice_name, prec in chosen:
            summary = py_mutator.run_case(
                prec,
                scratch=work_root,
                timeout_sec=60,
                docker_image=docker_image,
                venv_override=venv_dir,
                work_dir_override=dest,
            )
            label, reason, stats = py_mutator.classify_case_verdict(summary, prec)
            if label is not None:
                row = {
                    "repo_id": full_name,
                    "test_selector": prec["test_selector"],
                    "language": "python",
                    "label": label,
                    "verdict_reason": reason,
                    "selection_slice": slice_name,
                    "stats": stats,
                    "mutation_summary": summary,
                    "record": prec,
                }
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                emitted += 1
            else:
                skip_row = {
                    "repo_id": full_name,
                    "test_selector": prec["test_selector"],
                    "language": "python",
                    "reason": reason,
                    "stats": stats,
                }
                with open(skipped_path, "a", encoding="utf-8") as sfh:
                    sfh.write(json.dumps(skip_row) + "\n")
                    sfh.flush()
        return {"repo_id": full_name, "status": "ok", "emitted": emitted, "selected": len(chosen)}
    except Exception as exc:
        return {"repo_id": full_name, "status": f"err:{type(exc).__name__}", "emitted": 0}
    finally:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk AIDev Rust/Vitest/Python harvester")
    parser.add_argument("--lang", choices=("ts", "rust", "py"), required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--holdout-file", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skipped-out", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--done-file", type=Path, required=True)
    parser.add_argument("--docker-image", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-repos", type=int, default=40)
    parser.add_argument("--target-limit", type=int, default=3)
    parser.add_argument("--min-disk-gib", type=float, default=MIN_DISK_FREE_GIB)
    args = parser.parse_args()

    skipped_path = args.skipped_out if args.skipped_out is not None else default_skipped_path(args.out)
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
        f"candidates={len(candidates)} max_repos={args.max_repos} workers={args.workers} "
        f"min_disk_gib={args.min_disk_gib:.1f}",
        flush=True,
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    skipped_path.parent.mkdir(parents=True, exist_ok=True)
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
            # Disk / RAM safety guard with active cache pruning and retry window
            ok_resources = False
            for attempt in range(10):
                avail_mem = mem_available_gib()
                free_d = disk_free_gib(args.work_dir)
                if free_d < args.min_disk_gib:
                    with lock:
                        _, free_d = prune_caches_if_low(args.work_dir, args.min_disk_gib)
                if avail_mem >= 20.0 and free_d >= args.min_disk_gib:
                    ok_resources = True
                    break
                print(
                    f"[bulk:{args.lang}] w{wid}: guard wait ({attempt + 1}/10) "
                    f"mem={avail_mem:.1f}GiB disk={free_d:.1f}GiB floor={args.min_disk_gib:.1f}GiB",
                    flush=True,
                )
                time.sleep(30)
            if not ok_resources:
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
                res = harvest_one_ts(rec, args.work_dir, args.binary, args.out, skipped_path, args.holdout_file, args.docker_image, args.target_limit)
            elif args.lang == "rust":
                res = harvest_one_rust(rec, args.work_dir, args.binary, args.out, skipped_path, args.holdout_file, args.docker_image, args.target_limit)
            else:
                res = harvest_one_py(rec, args.work_dir, args.binary, args.out, skipped_path, args.holdout_file, args.docker_image, args.target_limit)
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
