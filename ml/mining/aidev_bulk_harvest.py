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
import csharp_mutator  # noqa: E402
import py_mutator  # noqa: E402
import rust_mutator  # noqa: E402
from sac_verdict import attach_sac_metadata, taint_suspicion_score  # noqa: E402
import vitest_mutator  # noqa: E402

CS_UI_TAG_RE = re.compile(r"<(?:UseWPF|UseWindowsForms|UseMaui)>\s*true\s*</(?:UseWPF|UseWindowsForms|UseMaui)>|\bUnityEngine\b", re.IGNORECASE)
CS_TFM_TAG_RE = re.compile(r"<TargetFrameworks?>(.*?)</TargetFrameworks?>", re.IGNORECASE | re.DOTALL)
CS_LINUX_TFM_RE = re.compile(r"^net(?:6|7|8|9|10|11)\.0$", re.IGNORECASE)
CS_TEST_PKG_RE = re.compile(r"(xunit|nunit|mstest|Microsoft\.NET\.Test\.Sdk)", re.IGNORECASE)
IMAGE_PY_VENV = Path("/opt/pyminer-venv")

MIN_DISK_FREE_GIB = 15.0
HEAVY_RUST_DEPS = (
    "openssl-sys",
    "libgit2-sys",
    "rocksdb",
    "opencv",
    "clang",
    "llvm",
    "cuda",
    "zstd-sys",
    "rdkafka",
    "pyo3",
    "napi",
    "wasm-bindgen",
    "windows-sys",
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
    if ("[package]" not in txt and "[workspace]" not in txt) or txt.count("\n") > 180:
        return False
    if "[workspace]" in txt:
        m = re.search(r"members\s*=\s*\[(.*?)\]", txt, re.DOTALL)
        if m:
            members = re.findall(r'"([^"]+)"', m.group(1))
            if len(members) > 12:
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
    score = taint_suspicion_score(rec, recent_files)
    if PY_WEAK_ASSERT_RE.search(rec.get("test_code_normalized", "")):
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
        return [("random_control", x[2]) for x in picked]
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
        selected.extend(("random_control", x[2]) for x in rng.sample(rest, n_ctrl))
    return selected


def _count_labels_since(path: Path, start_offset: int) -> tuple[int, int]:
    emitted = defects = 0
    if not path.is_file():
        return 0, 0
    with open(path, encoding="utf-8") as fh:
        fh.seek(start_offset)
        for line in fh:
            if not line.strip():
                continue
            emitted += 1
            try:
                if json.loads(line).get("label") == "DEFECT":
                    defects += 1
            except json.JSONDecodeError:
                continue
    return emitted, defects


def _count_out_file(path: Path) -> tuple[int, int, int]:
    total = defects = 0
    repos: set[str] = set()
    if not path.is_file():
        return 0, 0, 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            try:
                obj = json.loads(line)
                if obj.get("label") == "DEFECT":
                    defects += 1
                rid = obj.get("repo_id")
                if rid:
                    repos.add(str(rid))
            except json.JSONDecodeError:
                continue
    return total, defects, len(repos)


def _csproj_tfms(txt: str) -> list[str]:
    tfms: list[str] = []
    for m in CS_TFM_TAG_RE.finditer(txt):
        for part in m.group(1).split(";"):
            t = part.strip()
            if t:
                tfms.append(t)
    return tfms


def _linux_test_csprojs(repo_dir: Path) -> list[tuple[Path, str | None]]:
    csprojs = [p for p in repo_dir.rglob("*.csproj") if ".git" not in p.parts]
    if not csprojs or len(csprojs) > 40:
        return []
    good: list[tuple[Path, str | None]] = []
    for p in sorted(csprojs):
        txt = p.read_text(encoding="utf-8", errors="replace")
        if CS_UI_TAG_RE.search(txt):
            continue
        if not CS_TEST_PKG_RE.search(txt):
            continue
        tfms = _csproj_tfms(txt)
        if tfms:
            linux_tfms = [t for t in tfms if CS_LINUX_TFM_RE.match(t)]
            if not linux_tfms:
                continue
            tfm = csharp_mutator.pick_linux_tfm(p)
            good.append((p, tfm))
    return good


def _check_cs_repo_linux(repo_dir: Path) -> bool:
    return bool(_linux_test_csprojs(repo_dir))


def harvest_one_csharp(
    rec: dict[str, Any],
    work_root: Path,
    binary: Path,
    out_path: Path,
    skipped_path: Path,
    holdout_path: Path,
    target_limit: int,
    *,
    mode: str = "train",
) -> dict[str, Any]:
    full_name = rec["full_name"]
    slug = full_name.replace("/", "__")
    dest = work_root / slug
    try:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "5", f"https://github.com/{full_name}.git", str(dest)],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        linux_tests = _linux_test_csprojs(dest)
        if not linux_tests:
            return {"repo_id": full_name, "status": "skip_cs_filter", "emitted": 0, "defects": 0}
        env = {**os.environ, **csharp_mutator.MSBUILD_NO_ZOMBIE_ENV}
        rp = subprocess.run(
            ["dotnet", "restore", "--nologo", "-v", "q"],
            cwd=dest,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if rp.returncode != 0:
            restored_any = False
            for cp, tfm in linux_tests[:6]:
                rcmd = ["dotnet", "restore", str(cp), "--nologo", "-v", "q"]
                if tfm:
                    rcmd += [f"-p:TargetFramework={tfm}"]
                r2 = subprocess.run(rcmd, cwd=dest, env=env, capture_output=True, text=True, check=False, timeout=120)
                if r2.returncode == 0:
                    restored_any = True
            if not restored_any:
                return {"repo_id": full_name, "status": "skip_dotnet_restore", "emitted": 0, "defects": 0}
        sel_mode = "random" if mode == "holdout" else "suspicious"
        res = csharp_mutator.run_repo(
            dest,
            full_name,
            binary,
            out_path,
            skipped_out=skipped_path,
            limit=target_limit,
            aidev_holdout=None if mode == "holdout" else holdout_path,
            skip_holdout_check=False,
            skip_aidev_holdout_check=(mode == "holdout"),
            selection_mode=sel_mode,
        )
        return {
            "repo_id": full_name,
            "status": "ok",
            "emitted": int(res.get("emitted", 0)),
            "defects": int(res.get("defects", 0)),
            "selected": res.get("selected", 0),
        }
    except Exception as exc:
        return {"repo_id": full_name, "status": f"err:{type(exc).__name__}", "emitted": 0, "defects": 0}
    finally:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        if disk_free_gib(work_root) < 18.0:
            nuget_cache = Path.home() / ".nuget" / "packages"
            if nuget_cache.exists():
                shutil.rmtree(nuget_cache, ignore_errors=True)


def harvest_one_ts(
    rec: dict[str, Any],
    work_root: Path,
    binary: Path,
    out_path: Path,
    skipped_path: Path,
    holdout_path: Path,
    docker_image: str,
    target_limit: int,
    *,
    mode: str = "train",
) -> dict[str, Any]:
    full_name = rec["full_name"]
    slug = full_name.replace("/", "__")
    dest = work_root / slug
    try:
        if not probe_ts_repo(full_name):
            return {"repo_id": full_name, "status": "skip_probe", "emitted": 0, "defects": 0}
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "10", f"https://github.com/{full_name}.git", str(dest)],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        for install_cmd in (
            ["npm", "install", "--ignore-scripts", "--no-audit", "--no-fund"],
            ["npm", "install", "--ignore-scripts", "--no-save", "--no-audit", "--no-fund", "@stryker-mutator/core", "@stryker-mutator/vitest-runner"],
        ):
            p = subprocess.run(install_cmd, cwd=dest, capture_output=True, text=True, check=False, timeout=180)
            if p.returncode != 0:
                return {"repo_id": full_name, "status": "skip_npm_install", "emitted": 0, "defects": 0}
        sel_mode = "random" if mode == "holdout" else "suspicious"
        res = vitest_mutator.run_repo(
            dest,
            full_name,
            binary,
            out_path,
            concurrency=1,
            limit=target_limit,
            sandbox_docker=True,
            docker_image=docker_image,
            aidev_holdout=None if mode == "holdout" else holdout_path,
            skip_holdout_check=False,
            skipped_out=skipped_path,
            selection_mode=sel_mode,
        )
        return {
            "repo_id": full_name,
            "status": "ok",
            "emitted": int(res.get("emitted", 0)),
            "defects": int(res.get("defects", 0)),
            "targets": res.get("targets", 0),
        }
    except Exception as exc:
        return {"repo_id": full_name, "status": f"err:{type(exc).__name__}", "emitted": 0, "defects": 0}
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
    *,
    mode: str = "train",
) -> dict[str, Any]:
    full_name = rec["full_name"]
    slug = full_name.replace("/", "__")
    dest = work_root / slug
    try:
        if not probe_rust_repo(full_name):
            return {"repo_id": full_name, "status": "skip_probe", "emitted": 0, "defects": 0}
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
            return {"repo_id": full_name, "status": "skip_cargo_fetch", "emitted": 0, "defects": 0}
        sel_mode = "random" if mode == "holdout" else "suspicious"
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
            use_schemata=True,
            docker_image=docker_image,
            aidev_holdout=None if mode == "holdout" else holdout_path,
            skip_holdout_check=False,
            skipped_out=skipped_path,
            selection_mode=sel_mode,
        )
        return {
            "repo_id": full_name,
            "status": "ok",
            "emitted": int(res.get("emitted", 0)),
            "defects": int(res.get("defects", 0)),
            "selected": res.get("rust_records_selected", 0),
        }
    except Exception as exc:
        return {"repo_id": full_name, "status": f"err:{type(exc).__name__}", "emitted": 0, "defects": 0}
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
    *,
    mode: str = "train",
    use_image_python: bool = False,
) -> dict[str, Any]:
    full_name = rec["full_name"]
    slug = full_name.replace("/", "__")
    dest = work_root / slug
    try:
        if not probe_py_repo(full_name):
            return {"repo_id": full_name, "status": "skip_probe", "emitted": 0, "defects": 0}
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "10", f"https://github.com/{full_name}.git", str(dest)],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        if use_image_python:
            venv_dir = IMAGE_PY_VENV
        else:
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
                return {"repo_id": full_name, "status": "skip_pip_base", "emitted": 0, "defects": 0}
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
        if mode == "train" and full_name in holdout:
            return {"repo_id": full_name, "status": "skip_holdout", "emitted": 0, "defects": 0}
        if mode == "holdout" and full_name not in holdout:
            return {"repo_id": full_name, "status": "skip_not_holdout", "emitted": 0, "defects": 0}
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
            and r.get("sut_file_path")
            and guard.reject_reason(
                r,
                exclude_dev_modules=True,
                exclude_holdout_v2=(mode == "train"),
                check_word_sut=False,
            ) is None
        ]
        if not py_records:
            return {"repo_id": full_name, "status": "ok", "emitted": 0, "defects": 0, "selected": 0}

        recent_files = _recent_git_files(dest, n_commits=15)
        scored = [(_py_suspicion_score(r, recent_files), r["test_selector"], r) for r in py_records]
        sel_mode = "random" if mode == "holdout" else "suspicious"
        chosen = _select_with_control(scored, target_limit, seed=f"py:{full_name}", selection_mode=sel_mode)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        skipped_path.parent.mkdir(parents=True, exist_ok=True)
        emitted = 0
        defects = 0
        for slice_name, prec in chosen:
            summary = py_mutator.run_case(
                prec,
                scratch=work_root,
                timeout_sec=60,
                docker_image=docker_image,
                venv_override=venv_dir,
                work_dir_override=dest,
                use_image_python=use_image_python,
            )
            label, reason, stats = py_mutator.classify_case_verdict(summary, prec)
            if label is not None:
                row: dict[str, Any] = {
                    "repo_id": full_name,
                    "test_selector": prec["test_selector"],
                    "language": "python",
                    "label": label,
                    "verdict_reason": reason,
                    "selection_slice": slice_name,
                    "repo_runnable_candidates": len(py_records),
                    "stats": stats,
                    "record": prec,
                }
                attach_sac_metadata(row, label=label, reason=reason, stats=stats, sampling_slice=slice_name, rec=prec)
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                emitted += 1
                if label == "DEFECT":
                    defects += 1
            else:
                skip_row: dict[str, Any] = {
                    "repo_id": full_name,
                    "test_selector": prec["test_selector"],
                    "language": "python",
                    "reason": reason,
                    "repo_runnable_candidates": len(py_records),
                    "stats": stats,
                }
                attach_sac_metadata(skip_row, label=None, reason=reason, stats=stats, sampling_slice=slice_name, rec=prec)
                with open(skipped_path, "a", encoding="utf-8") as sfh:
                    sfh.write(json.dumps(skip_row) + "\n")
                    sfh.flush()
        return {"repo_id": full_name, "status": "ok", "emitted": emitted, "defects": defects, "selected": len(chosen)}
    except Exception as exc:
        return {"repo_id": full_name, "status": f"err:{type(exc).__name__}", "emitted": 0, "defects": 0}
    finally:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk AIDev Rust/Vitest/Python/C# harvester")
    parser.add_argument("--lang", choices=("ts", "rust", "py", "csharp"), required=True)
    parser.add_argument("--mode", choices=("train", "holdout"), default="train")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--holdout-file", type=Path, required=True)
    parser.add_argument("--exclude-repos-file", type=Path, default=None)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skipped-out", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--done-file", type=Path, required=True)
    parser.add_argument("--docker-image", default="postgres:17")
    parser.add_argument("--use-image-python", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-repos", type=int, default=40)
    parser.add_argument("--target-limit", type=int, default=3)
    parser.add_argument("--target-defects", type=int, default=0, help="Stop holdout/train once defects >= N (and >=15 repos in holdout)")
    parser.add_argument("--max-rows", type=int, default=0, help="Stop once total emitted rows >= N (0=unlimited)")
    parser.add_argument("--min-disk-gib", type=float, default=MIN_DISK_FREE_GIB)
    args = parser.parse_args()

    if args.mode == "holdout" and args.target_limit > 25:
        args.target_limit = 25
    if args.mode == "train" and args.target_limit > 60:
        args.target_limit = 60

    skipped_path = args.skipped_out if args.skipped_out is not None else default_skipped_path(args.out)
    holdout = load_holdout(args.holdout_file)
    excluded: set[str] = set()
    if args.exclude_repos_file and args.exclude_repos_file.is_file():
        excluded = {l.strip() for l in args.exclude_repos_file.read_text(encoding="utf-8").splitlines() if l.strip()}
    done: set[str] = set()
    if args.done_file.is_file():
        done = {l.strip() for l in args.done_file.read_text(encoding="utf-8").splitlines() if l.strip()}

    all_rows = [json.loads(l) for l in open(args.catalog, encoding="utf-8") if l.strip()]
    if args.mode == "holdout":
        candidates = [
            r for r in all_rows
            if r.get("full_name") in holdout
            and r.get("full_name") not in excluded
            and r.get("full_name") not in done
            and int(r.get("pr_count", 0)) >= 1
            and int(r.get("stars", 0)) >= 5
        ]
    else:
        candidates = [
            r for r in all_rows
            if r.get("full_name") not in holdout
            and r.get("full_name") not in excluded
            and r.get("full_name") not in done
            and int(r.get("pr_count", 0)) >= 1
            and int(r.get("stars", 0)) >= 5
        ]
    # Prioritize compact/medium repos first (fewer PRs -> faster clone/build)
    candidates.sort(key=lambda r: (int(r.get("pr_count", 0)) > 60, -int(r.get("stars", 0))))
    print(
        f"[bulk:{args.lang}:{args.mode}] holdout={len(holdout)} done={len(done)} "
        f"candidates={len(candidates)} max_repos={args.max_repos} target_limit={args.target_limit} "
        f"target_defects={args.target_defects} max_rows={args.max_rows} workers={args.workers} "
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
    total_emitted, total_defects, repos_with_pairs = _count_out_file(args.out)
    t0 = time.time()

    def _should_stop() -> bool:
        if ok_repos >= args.max_repos:
            return True
        if args.max_rows > 0 and total_emitted >= args.max_rows:
            return True
        if args.target_defects > 0 and total_defects >= args.target_defects:
            if args.mode == "holdout":
                if repos_with_pairs >= 15:
                    return True
            else:
                if ok_repos >= 1:
                    return True
        return False

    def worker(wid: int) -> None:
        nonlocal ok_repos, total_emitted, total_defects, repos_with_pairs
        while True:
            with lock:
                if _should_stop():
                    return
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
                return
            try:
                rec = q.get_nowait()
            except py_queue.Empty:
                return
            fn = rec["full_name"]
            if args.mode == "train":
                assert fn not in holdout, f"Holdout leaked into train: {fn}"
            else:
                assert fn in holdout, f"Train repo leaked into holdout: {fn}"
            if args.lang == "ts":
                res = harvest_one_ts(rec, args.work_dir, args.binary, args.out, skipped_path, args.holdout_file, args.docker_image, args.target_limit, mode=args.mode)
            elif args.lang == "rust":
                res = harvest_one_rust(rec, args.work_dir, args.binary, args.out, skipped_path, args.holdout_file, args.docker_image, args.target_limit, mode=args.mode)
            elif args.lang == "csharp":
                res = harvest_one_csharp(rec, args.work_dir, args.binary, args.out, skipped_path, args.holdout_file, args.target_limit, mode=args.mode)
            else:
                res = harvest_one_py(rec, args.work_dir, args.binary, args.out, skipped_path, args.holdout_file, args.docker_image, args.target_limit, mode=args.mode, use_image_python=args.use_image_python)
            with lock:
                with open(args.done_file, "a", encoding="utf-8") as df:
                    df.write(fn + "\n")
                if res["status"] == "ok":
                    ok_repos += 1
                total_emitted, total_defects, repos_with_pairs = _count_out_file(args.out)
                print(
                    f"[{time.time() - t0:6.1f}s] w{wid} {args.lang}:{args.mode} {fn} -> {res['status']} "
                    f"emitted={res.get('emitted', 0)} defects={res.get('defects', 0)} "
                    f"[ok_repos={ok_repos}/{args.max_repos} repos_with_pairs={repos_with_pairs} "
                    f"total={total_emitted} defects={total_defects} "
                    f"disk_free={disk_free_gib(args.work_dir):.1f}GiB]",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(worker, wid) for wid in range(args.workers)]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    print(f"[bulk:{args.lang}:{args.mode}] DONE ok_repos={ok_repos} repos_with_pairs={repos_with_pairs} total_emitted={total_emitted} total_defects={total_defects}", flush=True)


if __name__ == "__main__":
    main()
