#!/usr/bin/env python3
"""Leak-guarded harvester of real-site outcomes (SURVIVED + ASSERT_KILL) on mixed climb_cv rows.

Re-runs the real mutator matching each language strictly on known mixed rows
(sac S >= 1 and A >= 1) from the v2 pool's climb_cv split, streaming JSONL with
untruncated stats["all_mutant_outcomes"].
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import concurrent.futures
import json
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ML_DIR = HERE.parent
V2_DIR = ML_DIR / "v2"
MINING_DIR = ML_DIR / "mining"
for _p in (str(V2_DIR), str(ML_DIR), str(MINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_WORK_ROOT = os.environ.get("TEST_AUDIT_WORK_DIR", str(Path(tempfile.gettempdir()) / "test-audit-work" / "real-sites-work"))
LANG_ALIASES = {"cs": "csharp", "c#": "csharp", "ts": "typescript", "py": "python", "rs": "rust"}


def _norm_lang(language: str | None) -> str:
    lang = str(language or "").strip().lower()
    return LANG_ALIASES.get(lang, lang)


def _repo_id_of(item: dict[str, Any]) -> str:
    rec = item.get("record") if isinstance(item.get("record"), dict) else {}
    for val in (item.get("repo_id"), rec.get("repo_id")):
        if val not in (None, ""):
            return str(val)
    return ""


def _sac_of(row: dict[str, Any]) -> tuple[int, int]:
    rec = row.get("record") if isinstance(row.get("record"), dict) else {}
    sources = [row.get("sac_counts") or {}, row.get("stats") or {}, rec.get("stats") or {}]
    s_val = a_val = None
    for src in sources:
        if s_val is None and src.get("S") not in (None, ""):
            try:
                s_val = int(src.get("S"))
            except (TypeError, ValueError):
                pass
        if a_val is None and src.get("A") not in (None, ""):
            try:
                a_val = int(src.get("A"))
            except (TypeError, ValueError):
                pass
    return int(s_val or 0), int(a_val or 0)


def select_climb_mixed_repos(
    rows: list[dict[str, Any]],
    language: str,
    *,
    canary_repos: Any = (),
    exclude_repos: Any = (),
    done_repos: Any = (),
    max_repos: int = 20,
    max_tests_per_repo: int = 15,
    include_pure_per_lang: int = 0,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Select reproducible mixed-row repos for one language, leak-guarded."""
    lang = _norm_lang(language)
    banned = {str(x) for x in canary_repos if str(x)}
    banned |= {str(x) for x in exclude_repos if str(x)}
    banned |= {str(x) for x in done_repos if str(x)}
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        rec = row.get("record") if isinstance(row.get("record"), dict) else {}
        row_lang = _norm_lang(rec.get("language") or row.get("language") or "")
        if row_lang != lang:
            continue
        repo_id = _repo_id_of(row)
        if not repo_id or repo_id in banned:
            continue
        s_val, a_val = _sac_of(row)
        if s_val < 1 or a_val < 1:
            continue
        groups.setdefault(repo_id, []).append(row)
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    selected: list[dict[str, Any]] = []
    for repo_id, items in ranked:
        if len(selected) >= max(0, int(max_repos)):
            break
        items_sorted = sorted(items, key=lambda r: str(r.get("id", "")))
        selected.append({"repo_id": repo_id, "rows": items_sorted[: max(0, int(max_tests_per_repo))]})

    if include_pure_per_lang and int(include_pure_per_lang) > 0:
        pure_pools: dict[str, list[dict[str, Any]]] = {"kill": [], "survive": []}
        for row in rows:
            if not isinstance(row, dict):
                continue
            rec = row.get("record") if isinstance(row.get("record"), dict) else {}
            if _norm_lang(rec.get("language") or row.get("language") or "") != lang:
                continue
            repo_id = _repo_id_of(row)
            if not repo_id or repo_id in banned:
                continue
            s_val, a_val = _sac_of(row)
            if s_val == 0 and a_val >= 1:
                pure_pools["kill"].append(row)
            elif s_val >= 1 and a_val == 0:
                pure_pools["survive"].append(row)
        rng = random.Random(f"{seed}:{lang}:pure")
        picked: list[dict[str, Any]] = []
        for key in ("kill", "survive"):
            pool_rows = sorted(pure_pools[key], key=lambda r: str(r.get("id", "")))
            if pool_rows:
                k = min(int(include_pure_per_lang), len(pool_rows))
                picked.extend(rng.sample(pool_rows, k))
        by_repo = {spec["repo_id"]: spec for spec in selected}
        seen_ids = {str(r.get("id", "")) for spec in selected for r in spec["rows"]}
        for row in picked:
            rid = _repo_id_of(row)
            row_id = str(row.get("id", ""))
            if row_id in seen_ids:
                continue
            spec = by_repo.get(rid)
            if spec is None:
                spec = {"repo_id": rid, "rows": []}
                by_repo[rid] = spec
                selected.append(spec)
            spec["rows"].append(row)
            seen_ids.add(row_id)
    return selected


def clone_repo(repo_id: str, dest_dir: Path, timeout_s: int = 300) -> Path:
    """Shallow-clone a github repo_id into dest_dir/repo (or use an existing local dir)."""
    if "/" not in repo_id and Path(repo_id).is_dir():
        return Path(repo_id)
    target = Path(dest_dir) / "repo"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        ["git", "clone", "--depth", "1", f"https://github.com/{repo_id}.git", str(target)],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git clone failed for {repo_id}: {(proc.stderr or proc.stdout)[-300:]}")
    return target


def _write_dump_stub(tmp_dir: Path, records: list[dict[str, Any]]) -> Path:
    """Create a fake --dump-pairs binary emitting the given records as JSONL."""
    rec_path = tmp_dir / "mixed_records.jsonl"
    rec_path.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    stub = tmp_dir / "dump_pairs_stub.py"
    stub.write_text(
        f"#!{sys.executable}\n"
        f"import pathlib, sys\n"
        f"sys.stdout.write(pathlib.Path({str(rec_path)!r}).read_text(encoding='utf-8'))\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return stub


def _resolve_py_venv(work_root: Path, py_venv: str | None) -> Path:
    """Return a Python venv with pytest+coverage usable by py_mutator, or raise."""
    def _has_deps(py: Path) -> bool:
        try:
            proc = subprocess.run(
                [str(py), "-c", "import pytest, coverage"],
                capture_output=True, text=True, timeout=60, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return proc.returncode == 0

    if py_venv:
        venv = Path(py_venv)
        py = venv / "bin/python"
        if not py.is_file() or not _has_deps(py):
            raise RuntimeError(f"py-venv missing pytest/coverage: {venv}")
        return venv

    venv = work_root / "py_harvest_venv"
    py = venv / "bin/python"
    if not py.is_file():
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", str(venv)],
            capture_output=True, text=True, timeout=180, check=False,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
    if not py.is_file():
        raise RuntimeError("failed to create python harvest venv")
    if not _has_deps(py):
        subprocess.run(
            [str(py), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "pytest", "coverage"],
            capture_output=True, text=True, timeout=300, check=False,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
    if not _has_deps(py):
        raise RuntimeError("python harvest venv lacks pytest/coverage")
    (venv / ".ready").write_text("ok\n", encoding="utf-8")
    return venv


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("repo deadline exceeded")


def _remaining_timeout(deadline: float | None, cap: int) -> int:
    if deadline is None:
        return int(cap)
    remaining = int(deadline - time.monotonic())
    if remaining <= 0:
        raise TimeoutError("repo deadline exceeded")
    return max(1, min(int(cap), remaining))


def _ensure_node_deps(repo_dir: Path, timeout_s: int = 300) -> None:
    """Install node deps (and Stryker vitest runner) with the repo's own package manager."""
    import vitest_mutator

    repo_dir = Path(repo_dir)
    ok, reason = vitest_mutator.detect_vitest_repo(repo_dir)
    if not ok:
        raise RuntimeError(f"not a vitest repo: {reason}")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "CI": "1"}
    if (repo_dir / "pnpm-lock.yaml").is_file():
        pm = "pnpm"
        install_cmd = ["pnpm", "install", "--frozen-lockfile", "--ignore-scripts"]
        add_cmd = ["pnpm", "add", "-D", "--ignore-scripts",
                   "@stryker-mutator/core", "@stryker-mutator/vitest-runner"]
    elif (repo_dir / "yarn.lock").is_file():
        pm = "yarn"
        install_cmd = ["yarn", "install", "--ignore-scripts"]
        add_cmd = ["yarn", "add", "-D", "--ignore-scripts",
                   "@stryker-mutator/core", "@stryker-mutator/vitest-runner"]
    else:
        pm = "npm"
        install_cmd = (["npm", "ci", "--ignore-scripts"] if (repo_dir / "package-lock.json").is_file()
                       else ["npm", "install", "--ignore-scripts"])
        add_cmd = ["npm", "install", "--no-save", "--ignore-scripts",
                   "@stryker-mutator/core", "@stryker-mutator/vitest-runner"]

    def _stryker_ok() -> bool:
        nm = repo_dir / "node_modules" / "@stryker-mutator"
        return (nm / "core").is_dir() and (nm / "vitest-runner").is_dir()

    def _run(cmd: list[str], timeout: int) -> bool:
        try:
            proc = subprocess.run(cmd, cwd=repo_dir, env=env, capture_output=True, text=True,
                                  timeout=max(30, timeout), check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"[harvest] command failed {cmd[0]}: {exc}", file=sys.stderr)
            return False
        if proc.returncode != 0:
            print(f"[harvest] install failed ({pm}): {(proc.stderr or proc.stdout)[-200:]}",
                  file=sys.stderr)
            return False
        return True

    if not (repo_dir / "node_modules").is_dir():
        if not _run(install_cmd, timeout_s):
            raise RuntimeError(f"{pm} install failed")
    if not _stryker_ok():
        if not _run(add_cmd, timeout_s):
            raise RuntimeError(f"{pm} add stryker failed")
    if not _stryker_ok():
        raise RuntimeError("node deps missing @stryker-mutator/core or vitest-runner")
    if not (repo_dir / "node_modules" / "vitest").exists():
        raise RuntimeError("node deps missing vitest")


_DEADLINE_TLS = threading.local()
_ORIG_SUBPROCESS_RUN = subprocess.run
_PATCH_LOCK = threading.Lock()
_PATCH_DEPTH = 0


def _capped_subprocess_run(*args: Any, **kwargs: Any) -> Any:
    """Cap subprocess timeouts by the current thread's repo deadline."""
    deadline = getattr(_DEADLINE_TLS, "deadline", None)
    if deadline is not None:
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            raise subprocess.TimeoutExpired(args[0] if args else kwargs.get("args"), 0)
        timeout = kwargs.get("timeout")
        kwargs["timeout"] = remaining if timeout is None else min(float(timeout), remaining)
    return _ORIG_SUBPROCESS_RUN(*args, **kwargs)


def _install_deadline_patch() -> None:
    global _PATCH_DEPTH
    with _PATCH_LOCK:
        if _PATCH_DEPTH == 0:
            subprocess.run = _capped_subprocess_run  # type: ignore[assignment]
        _PATCH_DEPTH += 1


def _uninstall_deadline_patch() -> None:
    global _PATCH_DEPTH
    with _PATCH_LOCK:
        _PATCH_DEPTH = max(0, _PATCH_DEPTH - 1)
        if _PATCH_DEPTH == 0:
            subprocess.run = _ORIG_SUBPROCESS_RUN  # type: ignore[assignment]


def _read_mutator_rows(mut_out: Path, skipped_out: Path) -> list[dict[str, Any]]:
    """Read both emitted and skipped mutator rows; keep skipped rows with real outcomes."""
    out: list[dict[str, Any]] = []
    if mut_out.is_file():
        out.extend(json.loads(line) for line in mut_out.read_text(encoding="utf-8").splitlines() if line.strip())
    if skipped_out.is_file():
        for line in skipped_out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (row.get("stats") or {}).get("all_mutant_outcomes"):
                out.append(row)
    return out


def _run_upstream(
    language: str,
    repo_id: str,
    rows: list[dict[str, Any]],
    repo_dir: Path,
    *,
    work_root: Path,
    timeout_s: int,
    py_venv: str | None = None,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Run the language mutator on the given mixed rows and return emitted mutator rows."""
    _check_deadline(deadline)
    recs = [r["record"] for r in rows if isinstance(r.get("record"), dict)]
    if not recs:
        return []
    if language == "python":
        import py_mutator

        venv = _resolve_py_venv(work_root, py_venv)
        out: list[dict[str, Any]] = []
        for rec in recs:
            if deadline is not None and time.monotonic() >= deadline:
                break
            per_timeout = _remaining_timeout(deadline, timeout_s)
            summary = py_mutator.run_case(
                rec,
                scratch=work_root,
                timeout_sec=per_timeout,
                work_dir_override=repo_dir,
                venv_override=venv,
                use_image_python=False,
            )
            if not summary.get("runnable"):
                continue
            label, reason, stats = py_mutator.classify_case_verdict(summary, rec)
            if not (stats.get("all_mutant_outcomes") or []):
                continue
            out.append({
                "test_selector": rec.get("test_selector"),
                "label": label,
                "reason": reason,
                "stats": stats,
            })
        return out
    with tempfile.TemporaryDirectory(prefix="harvest_stub_", dir=work_root) as tmp:
        tmp_dir = Path(tmp)
        stub = _write_dump_stub(tmp_dir, recs)
        mut_out = tmp_dir / "mut_out.jsonl"
        skipped_out = tmp_dir / "skipped.jsonl"
        limit = max(len(recs), 1)
        if language == "typescript":
            import vitest_mutator

            _ensure_node_deps(repo_dir, timeout_s=_remaining_timeout(deadline, max(timeout_s, 300)))
            _check_deadline(deadline)
            vitest_mutator.run_repo(
                repo_dir,
                repo_id,
                stub,
                mut_out,
                concurrency=1,
                limit=limit,
                skip_holdout_check=True,
                skipped_out=skipped_out,
            )
        elif language == "rust":
            import rust_mutator

            _check_deadline(deadline)
            rust_mutator.run_repo(
                repo_dir,
                repo_id,
                stub,
                mut_out,
                limit=limit,
                in_place=True,
                skip_holdout_check=True,
                skipped_out=skipped_out,
            )
        elif language == "csharp":
            import csharp_mutator

            _check_deadline(deadline)
            csharp_mutator.run_repo(
                repo_dir,
                repo_id,
                stub,
                mut_out,
                limit=limit,
                timeout_sec=_remaining_timeout(deadline, timeout_s),
                skip_holdout_check=True,
                skip_aidev_holdout_check=True,
                skipped_out=skipped_out,
            )
        else:
            raise ValueError(f"unsupported language: {language}")
        return _read_mutator_rows(mut_out, skipped_out)


def _harvest_one(
    language: str,
    repo_id: str,
    rows: list[dict[str, Any]],
    repo_dir: Path,
    *,
    work_root: Path,
    timeout_s: int,
    py_venv: str | None = None,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Map mutator rows back onto original mixed rows, preserving ids and sac_counts."""
    mut_rows = _run_upstream(
        language, repo_id, rows, repo_dir, work_root=work_root, timeout_s=timeout_s,
        py_venv=py_venv, deadline=deadline,
    )
    by_sel = {str((r.get("record") or {}).get("test_selector") or ""): r for r in rows}
    harvested: list[dict[str, Any]] = []
    for mrow in mut_rows:
        sel = str(mrow.get("test_selector") or "")
        orig = by_sel.get(sel)
        if orig is None:
            continue
        stats = dict(mrow.get("stats") or {})
        if not (stats.get("all_mutant_outcomes") or []):
            continue
        stats.setdefault("all_mutant_outcomes", [])
        harvested.append({
            "id": orig.get("id"),
            "repo_id": repo_id,
            "language": language,
            "record": orig.get("record"),
            "sac_counts": orig.get("sac_counts") or {},
            "stats": stats,
            "label": mrow.get("label"),
            "verdict_reason": mrow.get("reason") or mrow.get("verdict_reason"),
        })
    return harvested


def harvest_repos(
    repos: list[dict[str, Any]],
    language: str,
    *,
    out_path: str | os.PathLike[str],
    done_file: str | os.PathLike[str] | None = None,
    work_root: str | os.PathLike[str] = DEFAULT_WORK_ROOT,
    min_free_gib: float = 15.0,
    repo_timeout_s: int = 300,
    per_test_timeout_s: int = 30,
    workers: int = 2,
    py_venv: str | None = None,
    clone_fn: Callable[[str, Path, int], Path] | None = None,
    mutator_fn: Callable[[str, list[dict[str, Any]], Path, Path, int], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Clone each repo, run its real mutator, stream JSONL rows, clean temp dirs."""
    lang = _norm_lang(language)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done_p = Path(done_file) if done_file else None
    if done_p is not None:
        done_p.parent.mkdir(parents=True, exist_ok=True)
    work_root_p = Path(work_root)
    work_root_p.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stop = threading.Event()
    errors: list[str] = []
    emitted = 0
    repos_done = 0
    skipped_low_disk = 0
    clone = clone_fn or clone_repo

    # Resolve the shared Python venv once up front so concurrent workers never race.
    resolved_py_venv: str | None = py_venv
    py_venv_error: str | None = None
    if lang == "python" and repos:
        try:
            resolved_py_venv = str(_resolve_py_venv(work_root_p, py_venv))
        except Exception as exc:  # noqa: BLE001
            py_venv_error = str(exc)

    def _free_gib() -> float:
        base = work_root_p.parent if work_root_p.parent.exists() else work_root_p
        return shutil.disk_usage(base).free / (1024 ** 3)

    def _handle(repo_spec: dict[str, Any]) -> None:
        nonlocal emitted, repos_done, skipped_low_disk
        repo_id = str(repo_spec.get("repo_id") or "")
        rows = list(repo_spec.get("rows") or [])
        if stop.is_set():
            with lock:
                skipped_low_disk += 1
            return
        if _free_gib() < min_free_gib:
            with lock:
                skipped_low_disk += 1
                print(
                    f"[harvest] low disk free={_free_gib():.1f}GiB < {min_free_gib}GiB; stopping before {repo_id}",
                    file=sys.stderr,
                )
            stop.set()
            return
        if py_venv_error is not None:
            with lock:
                errors.append(f"{repo_id}: {py_venv_error}")
                repos_done += 1
                if done_p is not None:
                    with done_p.open("a", encoding="utf-8") as dfh:
                        dfh.write(repo_id + "\n")
                        dfh.flush()
            return
        clone_dir = Path(tempfile.mkdtemp(prefix="repo_", dir=work_root_p))
        deadline = time.monotonic() + max(1, int(repo_timeout_s))
        _DEADLINE_TLS.deadline = deadline
        try:
            repo_dir = clone(repo_id, clone_dir, repo_timeout_s)
            if mutator_fn is not None:
                harvested = mutator_fn(repo_id, rows, repo_dir, work_root_p, per_test_timeout_s)
            else:
                harvested = _harvest_one(
                    lang, repo_id, rows, repo_dir, work_root=work_root_p,
                    timeout_s=per_test_timeout_s, py_venv=resolved_py_venv, deadline=deadline,
                )
            with lock:
                with out_p.open("a", encoding="utf-8") as fh:
                    for row in harvested:
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        emitted += 1
                if done_p is not None:
                    with done_p.open("a", encoding="utf-8") as dfh:
                        dfh.write(repo_id + "\n")
                        dfh.flush()
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(f"{repo_id}: {exc}")
                if done_p is not None:
                    with done_p.open("a", encoding="utf-8") as dfh:
                        dfh.write(repo_id + "\n")
                        dfh.flush()
        finally:
            shutil.rmtree(clone_dir, ignore_errors=True)
            _DEADLINE_TLS.deadline = None
            with lock:
                repos_done += 1

    _install_deadline_patch()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            list(pool.map(_handle, repos))
    finally:
        _uninstall_deadline_patch()
    return {
        "repos_total": len(repos),
        "repos_done": repos_done,
        "rows_emitted": emitted,
        "skipped_low_disk": skipped_low_disk,
        "stopped_low_disk": skipped_low_disk > 0,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, help="v2 pool JSONL path")
    ap.add_argument("--language", required=True, choices=["python", "typescript", "rust", "csharp"])
    ap.add_argument("--out", required=True, help="streaming output JSONL path")
    ap.add_argument("--done-file", default=None, help="file storing completed repo_ids (one per line)")
    ap.add_argument("--max-repos", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-free-gib", type=float, default=15.0)
    ap.add_argument("--repo-timeout-s", type=int, default=300)
    ap.add_argument("--per-test-timeout-s", type=int, default=30)
    ap.add_argument("--py-venv", default=None, help="existing venv with pytest+coverage for python harvesting")
    ap.add_argument("--include-pure-per-lang", type=int, default=0,
                    help="also sample up to N all_kill and N all_survive rows per language")
    ap.add_argument("--max-tests-per-repo", type=int, default=15)
    ap.add_argument("--work-root", default=DEFAULT_WORK_ROOT)
    ap.add_argument("--canary-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-repos", default=None, help="path to extra holdout repos txt/jsonl")
    args = ap.parse_args(argv)

    import extract_site_pool
    import hillclimb

    hillclimb.block_holdout(args.pool)
    hillclimb.load_pool(args.pool)
    rows = extract_site_pool.load_pool_with_stats(args.pool)
    climb_mask, canary_mask = hillclimb.partition(rows, canary_frac=args.canary_frac, seed=args.seed)
    climb_rows = [r for r, m in zip(rows, climb_mask) if bool(m)]
    canary_rows = [r for r, m in zip(rows, canary_mask) if bool(m)]
    canary_repos = {_repo_id_of(r) for r in canary_rows} - {""}
    exclude_repos = extract_site_pool.load_exclude_repos(args.exclude_repos)
    done_repos: set[str] = set()
    if args.done_file and Path(args.done_file).is_file():
        done_repos = {line.strip() for line in Path(args.done_file).read_text(encoding="utf-8").splitlines() if line.strip()}

    selected = select_climb_mixed_repos(
        climb_rows,
        args.language,
        canary_repos=canary_repos,
        exclude_repos=exclude_repos,
        done_repos=done_repos,
        max_repos=args.max_repos,
        max_tests_per_repo=args.max_tests_per_repo,
        include_pure_per_lang=args.include_pure_per_lang,
        seed=args.seed,
    )
    selected_repos = {spec["repo_id"] for spec in selected}
    assert not (selected_repos & canary_repos), f"canary_dev repo leak: {sorted(selected_repos & canary_repos)[:5]}"
    assert not (selected_repos & set(exclude_repos)), f"exclude-repos leak: {sorted(selected_repos & set(exclude_repos))[:5]}"

    summary = harvest_repos(
        selected,
        args.language,
        out_path=args.out,
        done_file=args.done_file,
        work_root=args.work_root,
        min_free_gib=args.min_free_gib,
        repo_timeout_s=args.repo_timeout_s,
        per_test_timeout_s=args.per_test_timeout_s,
        workers=args.workers,
        py_venv=args.py_venv,
    )
    print(json.dumps({"language": args.language, "selected_repos": len(selected), **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
