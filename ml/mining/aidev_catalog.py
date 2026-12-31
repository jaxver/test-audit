#!/usr/bin/env python3
"""Stream/query curated hao-li/AIDev tables for permissive Rust & TypeScript repos.

Downloads ONLY the small curated tables:
  - repository.parquet (~1.5 MB)
  - pull_request.parquet (~362 MB)
Explicitly refuses pr_commit_details.parquet (12.4 GB).
Streams joins via DuckDB with memory_limit='512MB' and threads=2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
import os
import tempfile
from pathlib import Path
from typing import Any

import duckdb
from huggingface_hub import hf_hub_download

REPO_ID = "hao-li/AIDev"
ALLOWED_TABLES = ("repository.parquet", "pull_request.parquet")
FORBIDDEN_TABLES = {"pr_commit_details.parquet"}
PERMISSIVE_LICENSES = (
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "0BSD",
    "Unlicense",
)
DEFAULT_OUT = Path(os.environ.get("TEST_AUDIT_WORK_DIR", Path(tempfile.gettempdir()) / "test-audit-work")) / "aidev"


def download_curated(cache_dir: Path, filename: str) -> Path:
    if filename in FORBIDDEN_TABLES or filename not in ALLOWED_TABLES:
        raise ValueError(f"Refusing to download non-curated table: {filename}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="dataset",
        local_dir=str(cache_dir),
    )
    return Path(path)


def describe_columns(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> list[str]:
    rows = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(parquet_path)]).fetchall()
    return [r[0] for r in rows]


def pick_col(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build permissive Rust/TS repo catalog from AIDev")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--memory-limit", default="512MB")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    cache_dir = args.out_dir / "cache"
    repo_pq = download_curated(cache_dir, "repository.parquet")
    pr_pq = download_curated(cache_dir, "pull_request.parquet")
    print(
        f"[aidev] downloaded repository.parquet ({repo_pq.stat().st_size / 1e6:.2f} MB), "
        f"pull_request.parquet ({pr_pq.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )

    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{args.memory_limit}';")
    con.execute(f"SET threads={int(args.threads)};")

    repo_cols = describe_columns(con, repo_pq)
    pr_cols = describe_columns(con, pr_pq)
    print(f"[aidev] repo cols: {repo_cols}", flush=True)
    print(f"[aidev] pr cols: {pr_cols}", flush=True)

    r_id = pick_col(repo_cols, ("id", "repo_id"))
    r_url = pick_col(repo_cols, ("url", "html_url", "repo_url"))
    r_name = pick_col(repo_cols, ("full_name", "name"))
    r_lang = pick_col(repo_cols, ("language",))
    r_lic = pick_col(repo_cols, ("license", "license_spdx"))
    r_stars = pick_col(repo_cols, ("stars", "stargazers_count"))
    pr_repo_id = pick_col(pr_cols, ("repo_id",))
    pr_repo_url = pick_col(pr_cols, ("repo_url",))
    pr_state = pick_col(pr_cols, ("state",))
    pr_merged = pick_col(pr_cols, ("merged_at", "merged"))

    if not r_lang or not r_lic:
        print(f"[error] missing required language/license columns in {repo_cols}", file=sys.stderr)
        sys.exit(2)

    if pr_repo_id and r_id:
        join_key_repo = f"r.{r_id}"
        join_key_pr = f"p.{pr_repo_id}"
    elif pr_repo_url and r_url:
        join_key_repo = f"r.{r_url}"
        join_key_pr = f"p.{pr_repo_url}"
    else:
        print(f"[error] cannot join repo ({repo_cols}) and pr ({pr_cols})", file=sys.stderr)
        sys.exit(2)

    merged_expr = (
        f"COUNT(*) FILTER (WHERE p.{pr_merged} IS NOT NULL)"
        if pr_merged and pr_merged.endswith("_at")
        else (f"COUNT(*) FILTER (WHERE p.{pr_merged} = true)" if pr_merged else (
            f"COUNT(*) FILTER (WHERE lower(p.{pr_state}) = 'closed')" if pr_state else "0"
        ))
    )
    stars_expr = f"COALESCE(r.{r_stars}, 0)" if r_stars else "0"
    name_expr = f"r.{r_name}" if r_name else join_key_repo
    url_expr = f"r.{r_url}" if r_url else "NULL"
    id_expr = f"r.{r_id}" if r_id else "NULL"

    lic_placeholders = ", ".join(f"'{lic}'" for lic in PERMISSIVE_LICENSES)
    lic_lower = ", ".join(f"'{lic.lower()}'" for lic in PERMISSIVE_LICENSES)

    query = f"""
        WITH pr_agg AS (
            SELECT
                {join_key_pr.replace('p.', '')} AS join_key,
                COUNT(*) AS pr_count,
                {merged_expr.replace('p.', '')} AS merged_pr_count
            FROM read_parquet(?)
            GROUP BY 1
        )
        SELECT
            {id_expr} AS repo_id,
            {name_expr} AS full_name,
            {url_expr} AS url,
            CASE WHEN lower(r.{r_lang}) IN ('c#', 'csharp') THEN 'C#' ELSE r.{r_lang} END AS language,
            r.{r_lic} AS license,
            {stars_expr} AS stars,
            COALESCE(pa.pr_count, 0) AS pr_count,
            COALESCE(pa.merged_pr_count, 0) AS merged_pr_count
        FROM read_parquet(?) r
        LEFT JOIN pr_agg pa ON {join_key_repo} = pa.join_key
        WHERE lower(r.{r_lang}) IN ('rust', 'typescript', 'python', 'c#', 'csharp')
          AND (r.{r_lic} IN ({lic_placeholders}) OR lower(r.{r_lic}) IN ({lic_lower}))
        ORDER BY pr_count DESC, stars DESC
    """

    rows = con.execute(query, [str(pr_pq), str(repo_pq)]).fetchall()
    cols = ["repo_id", "full_name", "url", "language", "license", "stars", "pr_count", "merged_pr_count"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rust_path = args.out_dir / "rust_repos.jsonl"
    ts_path = args.out_dir / "ts_repos.jsonl"
    py_path = args.out_dir / "py_repos.jsonl"
    cs_path = args.out_dir / "csharp_repos.jsonl"
    train_rust_path = args.out_dir / "aidev_train_rust_repos.jsonl"
    train_ts_path = args.out_dir / "aidev_train_ts_repos.jsonl"
    train_py_path = args.out_dir / "aidev_train_py_repos.jsonl"
    train_cs_path = args.out_dir / "aidev_train_csharp_repos.jsonl"
    holdout_rust_path = args.out_dir / "aidev_holdout_rust_repos.jsonl"
    holdout_ts_path = args.out_dir / "aidev_holdout_ts_repos.jsonl"
    holdout_py_path = args.out_dir / "aidev_holdout_py_repos.jsonl"
    holdout_cs_path = args.out_dir / "aidev_holdout_csharp_repos.jsonl"
    holdout_txt_path = args.out_dir / "aidev_holdout_repos.txt"
    holdout_v2_txt_path = args.out_dir / "aidev_holdout_repos_v2.txt"

    rust_n = ts_n = py_n = cs_n = 0
    holdout_rust_n = holdout_ts_n = holdout_py_n = holdout_cs_n = 0
    train_rust_n = train_ts_n = train_py_n = train_cs_n = 0
    rust_with_prs = ts_with_prs = py_with_prs = cs_with_prs = 0
    holdout_names_v1: list[str] = []
    holdout_names_v2: list[str] = []
    train_names: set[str] = set()
    sample_rust: list[dict[str, Any]] = []
    sample_ts: list[dict[str, Any]] = []
    sample_py: list[dict[str, Any]] = []
    sample_cs: list[dict[str, Any]] = []

    def is_holdout_repo(full_name: str) -> bool:
        return int(hashlib.sha256(full_name.encode("utf-8")).hexdigest(), 16) % 5 == 0

    with (
        open(rust_path, "w", encoding="utf-8") as rf,
        open(ts_path, "w", encoding="utf-8") as tf,
        open(py_path, "w", encoding="utf-8") as pf,
        open(cs_path, "w", encoding="utf-8") as cf,
        open(train_rust_path, "w", encoding="utf-8") as trf,
        open(train_ts_path, "w", encoding="utf-8") as ttf,
        open(train_py_path, "w", encoding="utf-8") as tpf,
        open(train_cs_path, "w", encoding="utf-8") as tcf,
        open(holdout_rust_path, "w", encoding="utf-8") as hrf,
        open(holdout_ts_path, "w", encoding="utf-8") as htf,
        open(holdout_py_path, "w", encoding="utf-8") as hpf,
        open(holdout_cs_path, "w", encoding="utf-8") as hcf,
    ):
        for row in rows:
            rec = dict(zip(cols, row))
            lang_raw = str(rec["language"]).lower()
            lang = "csharp" if lang_raw in ("c#", "csharp") else lang_raw
            fname = str(rec["full_name"] or rec["repo_id"])
            held = is_holdout_repo(fname)
            rec["split"] = "holdout" if held else "train"
            if held:
                holdout_names_v2.append(fname)
                if lang in ("rust", "typescript", "python"):
                    holdout_names_v1.append(fname)
            else:
                train_names.add(fname)
            if lang == "rust":
                rf.write(json.dumps(rec) + "\n")
                rust_n += 1
                if held:
                    hrf.write(json.dumps(rec) + "\n")
                    holdout_rust_n += 1
                else:
                    trf.write(json.dumps(rec) + "\n")
                    train_rust_n += 1
                if rec["pr_count"] > 0:
                    rust_with_prs += 1
                if len(sample_rust) < 5:
                    sample_rust.append(rec)
            elif lang == "typescript":
                tf.write(json.dumps(rec) + "\n")
                ts_n += 1
                if held:
                    htf.write(json.dumps(rec) + "\n")
                    holdout_ts_n += 1
                else:
                    ttf.write(json.dumps(rec) + "\n")
                    train_ts_n += 1
                if rec["pr_count"] > 0:
                    ts_with_prs += 1
                if len(sample_ts) < 5:
                    sample_ts.append(rec)
            elif lang == "python":
                pf.write(json.dumps(rec) + "\n")
                py_n += 1
                if held:
                    hpf.write(json.dumps(rec) + "\n")
                    holdout_py_n += 1
                else:
                    tpf.write(json.dumps(rec) + "\n")
                    train_py_n += 1
                if rec["pr_count"] > 0:
                    py_with_prs += 1
                if len(sample_py) < 5:
                    sample_py.append(rec)
            elif lang == "csharp":
                cf.write(json.dumps(rec) + "\n")
                cs_n += 1
                if held:
                    hcf.write(json.dumps(rec) + "\n")
                    holdout_cs_n += 1
                else:
                    tcf.write(json.dumps(rec) + "\n")
                    train_cs_n += 1
                if rec["pr_count"] > 0:
                    cs_with_prs += 1
                if len(sample_cs) < 5:
                    sample_cs.append(rec)

    holdout_set_v1 = set(holdout_names_v1)
    holdout_set_v2 = set(holdout_names_v2)
    assert not (holdout_set_v2 & train_names), "AIDev holdout/train overlap!"
    # Preserve Wave 1/2 3-language aidev_holdout_repos.txt SHA-256 unchanged if already written
    if not holdout_txt_path.is_file():
        holdout_txt_path.write_text("\n".join(sorted(holdout_set_v1)) + "\n", encoding="utf-8")
    holdout_v2_txt_path.write_text("\n".join(sorted(holdout_set_v2)) + "\n", encoding="utf-8")

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    summary = {
        "source": REPO_ID,
        "tables_queried": list(ALLOWED_TABLES),
        "rust_repos": rust_n,
        "rust_repos_with_prs": rust_with_prs,
        "ts_repos": ts_n,
        "ts_repos_with_prs": ts_with_prs,
        "py_repos": py_n,
        "py_repos_with_prs": py_with_prs,
        "csharp_repos": cs_n,
        "csharp_repos_with_prs": cs_with_prs,
        "holdout_rule": "sha256(full_name) % 5 == 0",
        "holdout_total": len(holdout_set_v1),
        "holdout_total_v2": len(holdout_set_v2),
        "holdout_rust": holdout_rust_n,
        "holdout_ts": holdout_ts_n,
        "holdout_py": holdout_py_n,
        "holdout_csharp": holdout_cs_n,
        "train_rust": train_rust_n,
        "train_ts": train_ts_n,
        "train_py": train_py_n,
        "train_csharp": train_cs_n,
        "top_rust": sample_rust,
        "top_ts": sample_ts,
        "top_py": sample_py,
        "top_csharp": sample_cs,
        "peak_rss_mib": round(rss_mib, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[aidev] rust={rust_n} (train={train_rust_n} holdout={holdout_rust_n}) "
        f"ts={ts_n} (train={train_ts_n} holdout={holdout_ts_n}) "
        f"py={py_n} (train={train_py_n} holdout={holdout_py_n}) "
        f"csharp={cs_n} (train={train_cs_n} holdout={holdout_cs_n}) "
        f"holdout_v2={len(holdout_set_v2)} peak_rss={rss_mib:.0f}MiB elapsed={summary['elapsed_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
