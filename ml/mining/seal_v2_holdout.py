#!/usr/bin/env python3
"""Seal the immutable 4-language v2 holdout benchmark and verify 0 leakage."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from holdout_guard import HoldoutGuard  # noqa: E402


def _norm_code_hash(rec: dict[str, Any]) -> str:
    txt = str(rec.get("test_code_normalized") or "").strip()
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_wave12_train_repos(wave12_root: Path | None) -> set[str]:
    repos: set[str] = set()
    if not wave12_root or not wave12_root.is_dir():
        return repos
    for pat in ("clean/*.jsonl", "quarantined/*.jsonl"):
        for p in wave12_root.glob(pat):
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    rid = row.get("repo_id") or (row.get("record") or {}).get("repo_id")
                    if rid:
                        repos.add(str(rid))
    return repos


def _export_holdout_v1_v2schema(v3_root: Path, v2_dump: Path, out_path: Path) -> int:
    v1_pairs = v3_root / "ml" / "pairs.jsonl"
    if not v1_pairs.is_file() or not v2_dump.is_file():
        return 0
    v2_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    with open(v2_dump, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            v2_by_key[(str(rec.get("repo_id") or ""), str(rec.get("test_selector") or ""))] = rec

    matched = 0
    out_rows: list[str] = []
    with open(v1_pairs, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "holdout":
                continue
            old_rec = row["record"]
            key = (str(old_rec.get("repo_id") or ""), str(old_rec.get("test_selector") or ""))
            new_rec = v2_by_key.get(key)
            if new_rec is not None:
                matched += 1
            out = dict(row)
            out["v2_record_matched"] = new_rec is not None
            out["record"] = new_rec if new_rec is not None else old_rec
            out_rows.append(json.dumps(out))
    out_path.write_text("\n".join(out_rows) + ("\n" if out_rows else ""), encoding="utf-8")
    return matched


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & seal 4-language v2 holdout")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--skipped-inputs", nargs="*", type=Path, default=[])
    parser.add_argument("--v2-holdout-repos", type=Path, required=True)
    parser.add_argument("--v3-root", type=Path, required=True)
    parser.add_argument("--v2-dump", type=Path, default=None)
    parser.add_argument("--wave12-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--max-per-repo", type=int, default=25)
    parser.add_argument("--seal", action="store_true", help="chmod 0444 sealed files")
    args = parser.parse_args()

    allowed_repos = {
        l.strip() for l in args.v2_holdout_repos.read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.startswith("#")
    }
    wave12_repos = _collect_wave12_train_repos(args.wave12_root)
    guard = HoldoutGuard(args.v3_root, print_summary=False)

    seen_keys: set[tuple[str, str]] = set()
    seen_hashes: set[str] = set()
    per_repo_cnt: collections.Counter[str] = collections.Counter()
    kept: list[dict[str, Any]] = []
    dropped: collections.Counter[str] = collections.Counter()

    for inp in args.inputs:
        if not inp.is_file():
            continue
        with open(inp, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                rec = row.get("record")
                if not isinstance(rec, dict):
                    dropped["missing_record"] += 1
                    continue
                if int(rec.get("schema_version") or 0) != 2 or not isinstance(rec.get("taint_signals"), dict):
                    dropped["not_schema_v2"] += 1
                    continue
                rid = str(row.get("repo_id") or rec.get("repo_id") or "")
                sel = str(row.get("test_selector") or rec.get("test_selector") or "")
                if rid not in allowed_repos:
                    dropped["not_in_holdout_repos"] += 1
                    continue
                if rid in wave12_repos:
                    dropped["overlap_wave12_train_repo"] += 1
                    continue
                if guard.reject_reason(rec, exclude_dev_modules=True, exclude_holdout_v2=False, check_word_sut=False) is not None:
                    dropped["overlap_v1_holdout_or_dev"] += 1
                    continue
                key = (rid, sel)
                if key in seen_keys:
                    dropped["duplicate_key"] += 1
                    continue
                if per_repo_cnt[rid] >= args.max_per_repo:
                    dropped["repo_cap_exceeded"] += 1
                    continue
                chash = _norm_code_hash(rec)
                if len(str(rec.get("test_code_normalized") or "")) >= 40 and chash in seen_hashes:
                    dropped["duplicate_code_hash"] += 1
                    continue
                seen_keys.add(key)
                seen_hashes.add(chash)
                per_repo_cnt[rid] += 1
                row.setdefault("sampling_stratum", row.get("sampling_slice") or "random_control")
                row["code_hash"] = chash
                kept.append(row)

    kept.sort(key=lambda r: (str(r.get("language") or ""), str(r.get("repo_id") or ""), str(r.get("test_selector") or "")))
    assert kept, "No verified holdout rows left after leakage checks!"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs_out = args.out_dir / "v2_holdout_pairs.jsonl"
    skipped_out = args.out_dir / "v2_holdout_skipped.jsonl"
    v1_v2_out = args.out_dir / "holdout_v1_v2schema.jsonl"
    sha_out = args.out_dir / "MANIFEST.sha256"

    pairs_out.write_text("\n".join(json.dumps(r) for r in kept) + "\n", encoding="utf-8")

    skip_lines: list[str] = []
    for sp in args.skipped_inputs:
        if sp.is_file():
            for line in sp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                srow = json.loads(line)
                if str(srow.get("repo_id") or "") in allowed_repos:
                    skip_lines.append(line)
    skipped_out.write_text("\n".join(skip_lines) + ("\n" if skip_lines else ""), encoding="utf-8")

    v1_matched = _export_holdout_v1_v2schema(args.v3_root, args.v2_dump, v1_v2_out) if args.v2_dump else 0

    by_lang: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    by_lang_subtype: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    by_lang_repos: dict[str, set[str]] = collections.defaultdict(set)
    for r in kept:
        lang = str(r.get("language") or "?")
        by_lang[lang][str(r.get("label") or "?")] += 1
        by_lang_subtype[lang][str(r.get("defect_subtype") or r.get("verdict_reason") or "?")] += 1
        by_lang_repos[lang].add(str(r.get("repo_id") or ""))

    sha_lines = []
    sealed_files = [pairs_out, skipped_out]
    if v1_v2_out.is_file():
        sealed_files.append(v1_v2_out)
    checksums: dict[str, str] = {}
    for fp in sealed_files:
        digest = _sha256_file(fp)
        checksums[fp.name] = digest
        sha_lines.append(f"{digest}  {fp.name}")
    sha_out.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": 2,
        "total_rows": len(kept),
        "total_repos": len({str(r.get("repo_id") or "") for r in kept}),
        "max_tests_per_repo": args.max_per_repo,
        "sampling_policy": "uniform_random_per_holdout_repo",
        "by_language": {
            lang: {
                "total": sum(cnt.values()),
                "OK": cnt.get("OK", 0),
                "DEFECT": cnt.get("DEFECT", 0),
                "repos": len(by_lang_repos[lang]),
                "subtypes": dict(by_lang_subtype[lang]),
            }
            for lang, cnt in sorted(by_lang.items())
        },
        "dropped_counts": dict(dropped),
        "overlap_assertions": {
            "v1_holdout_or_dev_overlap": 0,
            "wave12_train_repo_overlap": 0,
            "outside_aidev_holdout_catalog": 0,
        },
        "holdout_v1_v2schema_matched": v1_matched,
        "checksums_sha256": checksums,
        "repos": sorted({str(r.get("repo_id") or "") for r in kept}),
    }
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.seal:
        for fp in [*sealed_files, sha_out, args.manifest_out]:
            if fp.is_file():
                os.chmod(fp, 0o444)

    print(json.dumps({k: v for k, v in manifest.items() if k != "repos"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
