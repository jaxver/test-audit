#!/usr/bin/env python3
"""Harvest unseen Python (test, SUT) pairs via deterministic covered-line mutation probes.

Isolation rules:
- Zero GPU usage (sets CUDA_VISIBLE_DEVICES="").
- Reads v3/ml/pairs.jsonl and v3/repos/ strictly read-only.
- Writes all outputs strictly under --out-dir (default: $TEST_AUDIT_WORK_DIR or <tempdir>/test-audit-work).
- Defaults to --workers 1 when M2 (m2.py) is running or free RAM <= 20 GiB.
"""

from __future__ import annotations

import os
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import concurrent.futures
import json
import queue as py_queue
import random
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from holdout_guard import DEFAULT_V3_ROOT, HoldoutGuard  # noqa: E402
import py_mutator  # noqa: E402

DEFAULT_BIN = Path(os.environ.get("TEST_AUDIT_BIN", "test-audit"))
DEFAULT_SCRATCH = Path(os.environ.get("TEST_AUDIT_WORK_DIR", Path(tempfile.gettempdir()) / "test-audit-work"))
RULES = ["py-weak-only", "py-cannot-fail", "py-no-assert", "py-source-grep", "py-xfail-non-strict"]


def m2_is_running() -> bool:
    proc = subprocess.run(["pgrep", "-f", "m2\\.py"], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def free_ram_gib() -> int:
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemFree:"):
                return int(line.split()[1]) // (1024 * 1024)
    return 0


def static_signal_vec(rec: dict[str, Any]) -> list[float]:
    s = rec["static_signals"]
    rules = set(s.get("rules") or [])
    return [
        float(np.log1p(s.get("assertions", 0))),
        float(np.log1p(s.get("mock_setups", 0))),
        float(np.log1p(s.get("mock_verifies", 0))),
        float(bool(s.get("cannot_fail", False))),
        float(rec.get("language") == "csharp"),
        *[float(r in rules) for r in RULES],
    ]


def sut_text(rec: dict[str, Any]) -> str:
    syms = rec.get("resolved_sut") or []
    owners = {(s["path"], s["symbol"].rsplit(".", 1)[0]) for s in syms if "." in s["symbol"]}
    syms = [s for s in syms if (s["path"], s["symbol"]) not in owners]
    return "\n\n".join(f"# {s['path']}\n{s['code']}" for s in syms[:12])


def combined_text(rec: dict[str, Any]) -> str:
    helpers = "\n\n".join((rec.get("inlined_helpers") or [])[:8])
    return f"{rec.get('test_code_normalized', '')}\n\n{helpers}\n\n{sut_text(rec)}"


def export_all_pairs(binary: Path, repos_root: Path, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    total = 0
    repos = sorted(p.name for p in repos_root.iterdir() if p.is_dir())
    t0 = time.time()
    with open(tmp_path, "w", encoding="utf-8") as out:
        for repo in repos:
            proc = subprocess.run(
                [str(binary), "--root", str(repos_root / repo), "--dump-pairs", "--repo-id", repo],
                capture_output=True,
                text=True,
                check=True,
                timeout=600,
            )
            lines = proc.stdout.splitlines()
            for line in lines:
                if line.strip():
                    out.write(line + "\n")
                    total += 1
            print(f"[export] {repo}: {len(lines)} records", flush=True)
    tmp_path.replace(out_path)
    print(f"[export] wrote {total} records to {out_path} in {time.time() - t0:.1f}s", flush=True)
    return total


def fit_cpu_ranker(v3_root: Path) -> tuple[Any, Any, TfidfVectorizer, Any]:
    """Train fast CPU M1 signals+TF-IDF ranker strictly on dev_pool (zero holdout rows)."""
    pairs_path = v3_root / "ml/pairs.jsonl"
    dev_recs: list[dict[str, Any]] = []
    dev_y: list[int] = []
    with open(pairs_path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("split") != "dev_pool":
                continue
            dev_recs.append(row["record"])
            dev_y.append(1 if row["label"] == "DEFECT" else 0)
    assert dev_recs, "No dev_pool records loaded"
    y = np.array(dev_y, dtype=int)
    X_sig = np.array([static_signal_vec(r) for r in dev_recs], dtype=np.float32)

    sig_lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    sig_lr.fit(X_sig, y)

    sig_xgb = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        reg_lambda=5.0,
        n_jobs=2,
        random_state=0,
    )
    sig_xgb.fit(X_sig, y)

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20000,
        token_pattern=r"[A-Za-z_][A-Za-z0-9_]*",
        sublinear_tf=True,
    )
    X_txt = vec.fit_transform([combined_text(r) for r in dev_recs])
    X_all = hstack([X_txt, csr_matrix(X_sig)])
    txt_lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)
    txt_lr.fit(X_all, y)

    print(
        f"[ranker] trained CPU M1 surrogate on dev_pool n={len(y)} pos={int(y.sum())} "
        f"(RSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB)",
        flush=True,
    )
    return sig_lr, sig_xgb, vec, txt_lr


def score_candidates(
    candidates: list[dict[str, Any]],
    ranker: tuple[Any, Any, TfidfVectorizer, Any],
) -> None:
    sig_lr, sig_xgb, vec, txt_lr = ranker
    # Score in chunks to keep peak RSS low
    chunk = 1024
    for i in range(0, len(candidates), chunk):
        batch = candidates[i : i + chunk]
        X_sig = np.array([static_signal_vec(r) for r in batch], dtype=np.float32)
        p_lr = sig_lr.predict_proba(X_sig)[:, 1]
        p_xgb = sig_xgb.predict_proba(X_sig)[:, 1]
        X_txt = vec.transform([combined_text(r) for r in batch])
        p_txt = txt_lr.predict_proba(hstack([X_txt, csr_matrix(X_sig)]))[:, 1]
        for j, rec in enumerate(batch):
            sig_score = float(0.5 * (p_lr[j] + p_xgb[j]))
            txt_score = float(p_txt[j])
            s = rec["static_signals"]
            asserts = int(s.get("assertions", 0))
            mocks = int(s.get("mock_setups", 0))
            rec["_m1_sig_score"] = sig_score
            rec["_m1_txt_score"] = txt_score
            rec["_m1_score"] = float(0.35 * sig_score + 0.65 * txt_score)
            rec["_mock_assert_ratio"] = float(mocks / max(1, asserts))


def build_queue(
    all_pairs_path: Path,
    v3_root: Path,
    guard: HoldoutGuard,
    queue_path: Path,
    *,
    skip_repos: set[str] | None = None,
    queue_size: int = 1200,
    max_per_file: int = 6,
) -> list[dict[str, Any]]:
    ready_venvs = {
        p.name for p in (v3_root / "ml/mut/venv").iterdir() if (p / ".ready").is_file()
    }
    for sr in skip_repos or set():
        ready_venvs.discard(sr)

    total_seen = 0
    py_total = 0
    rejected: dict[str, int] = {}
    pool: list[dict[str, Any]] = []
    with open(all_pairs_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            total_seen += 1
            rec = json.loads(line)
            if rec.get("language") != "python":
                continue
            py_total += 1
            if rec["repo_id"] not in ready_venvs:
                rejected["no_ready_venv"] = rejected.get("no_ready_venv", 0) + 1
                continue
            reason = guard.reject_reason(rec, exclude_dev_modules=True, check_word_sut=True)
            if reason is not None:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            pool.append(rec)

    print(
        f"[filter] total={total_seen} python={py_total} unseen_eligible={len(pool)} rejected={rejected}",
        flush=True,
    )
    if not pool:
        raise RuntimeError("No eligible unseen Python candidates after filtering")

    ranker = fit_cpu_ranker(v3_root)
    score_candidates(pool, ranker)

    def pick_diverse(ordered: list[dict[str, Any]], cap: int, used: set[tuple[str, str]]) -> list[dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        per_file: dict[tuple[str, str], int] = {}
        for rec in ordered:
            key = (rec["repo_id"], rec["test_selector"])
            if key in used:
                continue
            fkey = (rec["repo_id"], rec["file_path"])
            if per_file.get(fkey, 0) >= max_per_file:
                continue
            per_file[fkey] = per_file.get(fkey, 0) + 1
            buckets.setdefault(rec["repo_id"], []).append(rec)
        # Round-robin across repos so smaller/faster repos interleave with large ones
        repo_order = sorted(buckets)
        idxs = {r: 0 for r in repo_order}
        out: list[dict[str, Any]] = []
        while len(out) < cap:
            progressed = False
            for r in repo_order:
                if idxs[r] < len(buckets[r]):
                    rec = buckets[r][idxs[r]]
                    idxs[r] += 1
                    used.add((rec["repo_id"], rec["test_selector"]))
                    out.append(rec)
                    progressed = True
                    if len(out) >= cap:
                        break
            if not progressed:
                break
        return out

    used: set[tuple[str, str]] = set()
    n_m1 = int(queue_size * 0.45)
    n_mock = int(queue_size * 0.40)
    n_ctrl = max(1, queue_size - n_m1 - n_mock)

    by_m1 = sorted(pool, key=lambda r: (-r["_m1_score"], r["repo_id"], r["test_selector"]))
    slice_m1 = pick_diverse(by_m1, n_m1, used)

    mock_pool = [r for r in pool if int(r["static_signals"].get("mock_setups", 0)) >= 1]
    by_mock = sorted(
        mock_pool,
        key=lambda r: (
            -r["_mock_assert_ratio"],
            -int(r["static_signals"].get("mock_setups", 0)),
            -r["_m1_score"],
            r["repo_id"],
            r["test_selector"],
        ),
    )
    slice_mock = pick_diverse(by_mock, n_mock, used)

    rng = random.Random(42)
    remaining = [r for r in pool if (r["repo_id"], r["test_selector"]) not in used]
    rng.shuffle(remaining)
    slice_ctrl = pick_diverse(remaining, n_ctrl, used)

    # Interleave deterministically so every slice streams early
    slices = [
        ("m1_top", slice_m1),
        ("mock_ratio", slice_mock),
        ("random_control", slice_ctrl),
    ]
    queue: list[dict[str, Any]] = []
    idx = {name: 0 for name, _ in slices}
    # Ratio pattern approximates 45 / 40 / 15
    pattern = (
        ["m1_top", "mock_ratio", "m1_top", "mock_ratio", "random_control"]
        + ["m1_top", "mock_ratio", "m1_top", "mock_ratio", "m1_top"]
        + ["mock_ratio", "m1_top", "mock_ratio", "random_control"]
    )
    while any(idx[name] < len(items) for name, items in slices):
        progressed = False
        for name in pattern:
            items = dict(slices)[name]
            if idx[name] < len(items):
                rec = dict(items[idx[name]])
                idx[name] += 1
                progressed = True
                entry = {
                    "slice": name,
                    "m1_score": round(rec.pop("_m1_score"), 5),
                    "m1_sig_score": round(rec.pop("_m1_sig_score"), 5),
                    "m1_txt_score": round(rec.pop("_m1_txt_score"), 5),
                    "mock_assert_ratio": round(rec.pop("_mock_assert_ratio"), 4),
                    "record": rec,
                }
                queue.append(entry)
        if not progressed:
            break

    queue_path.parent.mkdir(parents=True, exist_ok=True)
    with open(queue_path, "w", encoding="utf-8") as fh:
        for item in queue:
            fh.write(json.dumps(item) + "\n")

    print(
        f"[queue] wrote {len(queue)} items to {queue_path} "
        f"(m1_top={len(slice_m1)}, mock_ratio={len(slice_mock)}, random_control={len(slice_ctrl)})",
        flush=True,
    )
    return queue


def load_done_keys(*paths: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    for path in paths:
        if not path.is_file():
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    done.add((row["repo_id"], row["test_selector"]))
                except Exception:
                    continue
    return done


def _parse_kv_map(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _parse_kv_list_map(items: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            out.setdefault(k.strip(), []).append(v.strip())
    return out


def _process_one(
    item: dict[str, Any],
    v3_root: Path,
    out_dir: Path,
    timeout_sec: int,
    repo_subdirs: dict[str, str],
    extra_ro_mounts: dict[str, list[str]],
    worker_id: int = 0,
    docker_image: str = py_mutator.DEFAULT_DOCKER_IMAGE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    summary = py_mutator.run_case(
        item["record"],
        v3_root=v3_root,
        scratch=out_dir,
        timeout_sec=timeout_sec,
        repo_subdirs=repo_subdirs,
        extra_ro_mounts=extra_ro_mounts,
        worker_id=worker_id,
        docker_image=docker_image,
    )
    return item, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest unseen Python pairs via mutation probes")
    parser.add_argument("--v3-root", type=Path, default=DEFAULT_V3_ROOT)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--queue-size", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=0, help="0=auto (1 if training active else up to 4)")
    parser.add_argument("--timeout-sec", type=int, default=90)
    parser.add_argument("--skip-repos", default="", help="Comma-separated repo ids to exclude")
    parser.add_argument("--repo-subdir", action="append", default=[], help="REPO=SUBDIR relative working directory")
    parser.add_argument("--extra-ro-mount", action="append", default=[], help="REPO=PATH extra read-only mount")
    parser.add_argument("--docker-image", default=py_mutator.DEFAULT_DOCKER_IMAGE)
    parser.add_argument("--rebuild-queue", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    skip_repos = {s.strip() for s in args.skip_repos.split(",") if s.strip()}
    repo_subdirs = _parse_kv_map(args.repo_subdir)
    extra_ro_mounts = _parse_kv_list_map(args.extra_ro_mount)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    all_pairs_path = out_dir / "all_pairs.jsonl"
    queue_path = out_dir / "py_queue.jsonl"
    mined_path = out_dir / "mined_py_pairs.jsonl"
    skipped_path = out_dir / "mined_py_skipped.jsonl"

    if not all_pairs_path.is_file():
        export_all_pairs(args.binary, args.v3_root / "repos", all_pairs_path)
    if args.export_only:
        return

    guard = HoldoutGuard(args.v3_root)

    if args.rebuild_queue or not queue_path.is_file():
        queue = build_queue(
            all_pairs_path,
            args.v3_root,
            guard,
            queue_path,
            skip_repos=skip_repos,
            queue_size=args.queue_size,
        )
    else:
        queue = [json.loads(line) for line in open(queue_path, encoding="utf-8") if line.strip()]
        print(f"[queue] loaded {len(queue)} items from {queue_path}", flush=True)

    # Resolve worker count safely
    m2_active = m2_is_running()
    free_gb = free_ram_gib()
    if args.workers <= 0:
        workers = 1 if (m2_active or free_gb <= 20) else 4
    elif args.workers > 1 and m2_active:
        print(f"[warn] M2 is active; clamping workers from {args.workers} to 1", flush=True)
        workers = 1
    else:
        workers = args.workers

    print(
        f"[harvest] workers={workers} m2_active={m2_active} free_ram_gib={free_gb} limit={args.limit}",
        flush=True,
    )

    done = load_done_keys(mined_path, skipped_path)
    pending = []
    for item in queue:
        rec = item["record"]
        key = (rec["repo_id"], rec["test_selector"])
        if key in done:
            continue
        # Defense-in-depth re-check before mutating
        assert guard.reject_reason(rec, exclude_dev_modules=True, check_word_sut=True) is None, (
            f"HoldoutGuard blocked queued item {key}!"
        )
        pending.append(item)
        if len(pending) >= args.limit:
            break

    print(f"[harvest] already_done={len(done)} to_run={len(pending)}", flush=True)
    pos = neg = skip = 0
    t0 = time.time()

    write_lock = threading.Lock()
    with open(mined_path, "a", encoding="utf-8") as mined_fh, open(
        skipped_path, "a", encoding="utf-8"
    ) as skip_fh:

        def record_result(item: dict[str, Any], summary: dict[str, Any]) -> None:
            nonlocal pos, neg, skip
            rec = item["record"]
            label, reason, stats = py_mutator.classify_case_verdict(summary, rec)
            row_base = {
                "repo_id": rec["repo_id"],
                "test_selector": rec["test_selector"],
                "test_id": rec["test_id"],
                "file_path": rec["file_path"],
                "language": "python",
                "slice": item["slice"],
                "m1_score": item["m1_score"],
                "m1_sig_score": item["m1_sig_score"],
                "m1_txt_score": item["m1_txt_score"],
                "mock_assert_ratio": item["mock_assert_ratio"],
                "verdict_reason": reason,
                "stats": stats,
                "mutation_summary": {
                    "runnable": summary.get("runnable"),
                    "mock_bypass": summary.get("mock_bypass"),
                    "zero_sut": summary.get("zero_sut"),
                    "sut_resolved": summary.get("sut_resolved"),
                    "executed_line_count": summary.get("executed_line_count"),
                    "executed_files": summary.get("executed_files"),
                    "reprint_failed": summary.get("reprint_failed"),
                    "mutants": summary.get("mutants") or [],
                },
            }
            with write_lock:
                if label is not None:
                    row = {**row_base, "label": label, "record": rec}
                    mined_fh.write(json.dumps(row) + "\n")
                    mined_fh.flush()
                    if label == "DEFECT":
                        pos += 1
                    else:
                        neg += 1
                else:
                    skip_fh.write(json.dumps({**row_base, "tail": summary.get("tail", "")}) + "\n")
                    skip_fh.flush()
                    skip += 1
                rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                print(
                    f"[{time.time() - t0:6.1f}s] {rec['repo_id']}::{rec['test_id']} "
                    f"slice={item['slice']} -> {label or 'SKIP'} ({reason}) "
                    f"[pos={pos} neg={neg} skip={skip} rss={rss_mib:.0f}MiB]",
                    flush=True,
                )

        if workers == 1:
            for item in pending:
                it, summ = _process_one(item, args.v3_root, out_dir, args.timeout_sec, repo_subdirs, extra_ro_mounts, 0, args.docker_image)
                record_result(it, summ)
        else:
            work_q: py_queue.Queue[dict[str, Any]] = py_queue.Queue()
            for item in pending:
                work_q.put(item)

            def worker_loop(wid: int) -> None:
                while True:
                    try:
                        it = work_q.get_nowait()
                    except py_queue.Empty:
                        return
                    if py_mutator.mem_available_gib() < 20.0:
                        print(f"[warn] worker {wid}: MemAvailable < 20 GiB, pausing", flush=True)
                        return
                    it, summ = _process_one(it, args.v3_root, out_dir, args.timeout_sec, repo_subdirs, extra_ro_mounts, wid, args.docker_image)
                    record_result(it, summ)

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool_exec:
                futs = [pool_exec.submit(worker_loop, wid) for wid in range(workers)]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    print(
        f"[done] pos={pos} neg={neg} skip={skip} elapsed={time.time() - t0:.1f}s "
        f"mined={mined_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
