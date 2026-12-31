#!/usr/bin/env python3
"""Incrementally consolidate v2 mining shards into v2_train_pool.jsonl + v2_train_skipped.jsonl.

Enforces HoldoutGuard (v1 + sealed v2 holdout), dedups across shards and existing outputs,
normalizes the v2 Stage A/B row contract, and reports positive counts.
"""
import argparse, glob, hashlib, json, os, re, sys, tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
V3 = Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(REPO / ".scanner-validation" / "v3")))
MINING = V3 / "mined_v2"
sys.path.insert(0, str(REPO / "ml" / "mining"))
from holdout_guard import HoldoutGuard

POOL_LABELS = {"DEFECT", "OK"}
DEFECT_SUBTYPES = {"VACUOUS_ZERO_KILL", "WEAK_ORACLE_CRASH_ONLY"}
SKIP_SUBTYPES = {"AMBIGUOUS"}
SLICES = {"suspicious", "random_control", "backlog_readjudicated", "holdout_random"}
SAC_KEYS = ("S", "A", "C", "vb_valid", "ret_valid", "del_assert_kills", "assert_kill_rate")
RECORD_REQ = ("repo_id", "test_id", "test_selector", "language", "file_path", "test_code_normalized")


def find_existing(cands):
    for c in cands:
        p = Path(c)
        if p.exists():
            return p
    return None


def make_guard(args):
    holdout_v2 = Path(args.holdout_v2_dir)
    manifest = args.v2_manifest or find_existing([
        REPO / "ml" / "splits" / "v2_holdout_manifest.json",
        V3 / "holdout_v2" / "manifest.json",
    ])
    repos_v2 = args.holdout_repos_v2 or find_existing([
        REPO / "ml" / "splits" / "aidev_holdout_repos_v2.txt",
        REPO / "ml" / "mining" / "aidev_holdout_repos_v2.txt",
    ])
    if not holdout_v2.exists():
        raise SystemExit(f"missing holdout_v2 dir: {holdout_v2}")
    guard = HoldoutGuard(
        v3_root=V3,
        holdout_v2_dir=holdout_v2,
        v2_manifest_path=manifest,
        aidev_holdout_v2_path=repos_v2,
        print_summary=False,
    )
    return guard, manifest, repos_v2


def is_schema2(rec):
    if not isinstance(rec, dict) or rec.get("schema_version") != 2:
        return False
    if not isinstance(rec.get("taint_signals"), dict):
        return False
    if not all(k in rec for k in RECORD_REQ):
        return False
    return isinstance(rec.get("resolved_sut_callees", []), list)


def norm_slice(row):
    s = row.get("sampling_slice") or row.get("selection_slice") or row.get("slice") or "suspicious"
    if s not in SLICES:
        s = "suspicious"
    return s


def norm_sac(row):
    raw = row.get("sac_counts") or {}
    st = row.get("stats") or {}
    out = {}
    for k in SAC_KEYS:
        if k in raw:
            v = raw.get(k)
        elif k in st:
            v = st.get(k)
        else:
            v = None
        if k == "assert_kill_rate":
            if v is None and st.get("assert_kill_rate") is not None:
                v = st.get("assert_kill_rate")
            if v is not None:
                try:
                    v = float(v)
                except Exception:
                    v = None
            out[k] = v
        else:
            if v is None:
                v = 0
            try:
                v = int(v)
            except Exception:
                v = 0
            out[k] = v
    return out


def classify(row):
    label = row.get("label")
    sub = row.get("defect_subtype")
    if label in POOL_LABELS:
        if not sub:
            sub = "OK" if label == "OK" else "VACUOUS_ZERO_KILL"
        if sub in SKIP_SUBTYPES:
            return "skipped", label, sub
        return "pool", label, sub
    if sub in DEFECT_SUBTYPES:
        return "pool", "DEFECT", sub
    if sub == "OK" or row.get("verdict_reason") in ("OK", "VERIFIED_STRONG_NEGATIVE"):
        return "pool", "OK", "OK" if not sub else sub
    return "skipped", None, sub or "AMBIGUOUS"


def row_identity(row):
    rec = row.get("record") or row
    repo = rec.get("repo_id") or row.get("repo_id") or ""
    fp = rec.get("file_path") or ""
    tid = rec.get("test_id") or ""
    sel = rec.get("test_selector") or row.get("test_selector") or ""
    return (repo, fp, tid or sel), sel


def load_adjudication(path):
    entries = {}
    p = Path(path) if path else None
    if p is None or not p.is_file():
        return entries
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        key = tuple(entry.get("identity") or [entry.get("repo_id"), entry.get("file_path"), entry.get("test_id")])
        entries[key] = entry
    return entries


def adjudication_reason(row, dest, adjudication):
    if not adjudication or dest != "pool":
        return None
    ident, _ = row_identity(row)
    entry = adjudication.get(ident)
    if entry and entry.get("verdict") == "quarantine":
        return str(entry.get("reason") or "span_unreached")
    return None


def code_hash(rec):
    txt = (rec.get("test_code_normalized") or "").strip()
    return hashlib.sha256(txt.encode("utf-8", "replace")).hexdigest() if txt else None


def normalize(row, dest, label, sub, guard):
    rec = row.get("record")
    if not is_schema2(rec):
        return None, "invalid_record"
    reason = guard.reject_reason(rec, exclude_dev_modules=False, exclude_holdout_v2=True, check_word_sut=True)
    if reason:
        return None, f"holdout:{reason}"
    sl = norm_slice(row)
    if sl == "holdout_random":
        return None, "holdout_slice"
    sac = norm_sac(row)
    out = {
        "record": rec,
        "defect_subtype": sub,
        "sampling_slice": sl,
        "sac_counts": sac,
    }
    if dest == "pool":
        out["label"] = label
    for k in ("repo_id", "language", "test_selector", "verdict_reason", "selection_slice", "stats", "reason"):
        if k in row and k not in ("selection_slice",):
            out[k] = row[k]
    out["repo_id"] = rec.get("repo_id", out.get("repo_id"))
    out["language"] = rec.get("language", out.get("language"))
    out["test_selector"] = rec.get("test_selector", out.get("test_selector"))
    if dest == "skipped" and not out.get("reason"):
        out["reason"] = out.get("defect_subtype", "AMBIGUOUS")
    return out, None


def load_rows(path):
    rows = []
    if not path.exists():
        return rows
    with path.open() as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                continue
    return rows


MOCK_PATH_PATTERNS = (
    re.compile(r"(?:^|/)tests\.rs$", re.I),
    re.compile(r"testinghelpers/mock[^/]*$", re.I),
    re.compile(r"(?:^|/)__mocks__/", re.I),
)
TRIVIAL_SURVIVING = {"false", "None", "Default::default()"}


def _is_test_helper_mock_path(path):
    p = str(path or "").replace("\\", "/").strip()
    if not p:
        return False
    return any(rx.search(p) for rx in MOCK_PATH_PATTERNS)


def _rust_assertion_forms(test):
    forms = []
    for m in re.finditer(r"\b(assert|debug_assert|assert_eq|assert_ne)!\s*\(", test):
        kind = m.group(1)
        i = m.end()
        depth = 1
        while i < len(test) and depth > 0:
            if test[i] == "(":
                depth += 1
            elif test[i] == ")":
                depth -= 1
            i += 1
        forms.append((kind, test[m.end():i - 1].strip()))
    return forms


def _is_negated_rust_assertion(kind, body):
    b = body.strip()
    if kind in ("assert", "debug_assert"):
        if b.startswith("!"):
            return True
        return bool(re.search(r"\.\s*is_none\(\)|\.\s*is_err\(\)", b))
    if kind == "assert_eq":
        if re.search(r"\.\s*is_none\(\)|\.\s*is_err\(\)", b):
            return True
        return bool(re.search(r",\s*(?:None|false)\b", b))
    return False


def _rust_negative_guard_only(row):
    rec = row.get("record") or {}
    if (rec.get("language") or row.get("language")) != "rust":
        return False
    if row.get("label") != "DEFECT":
        return False
    sac = norm_sac(row)
    if sac.get("vb_valid", 0) > 3:
        return False
    diffs = ((row.get("stats") or {}).get("surviving_diffs") or [])
    repls = [str(d.get("replacement", "")).strip() for d in diffs if isinstance(d, dict)]
    if not any(x in TRIVIAL_SURVIVING for x in repls):
        return False
    forms = _rust_assertion_forms(rec.get("test_code_normalized") or "")
    if not forms:
        return False
    return all(_is_negated_rust_assertion(k, b) for k, b in forms)


def hygiene_reason(row):
    rec = row.get("record") or {}
    sub = row.get("defect_subtype") or row.get("verdict_reason")
    if sub == "MOCK_BYPASS_DEFECT" and _is_test_helper_mock_path(rec.get("sut_file_path")):
        return "mock_bypass_test_helper_path"
    if _rust_negative_guard_only(row):
        return "rust_negative_guard_only"
    return None


def _row_sort_key(r):
    rec = r.get("record") or {}
    return (rec.get("repo_id", ""), rec.get("file_path", ""), rec.get("test_id", ""), rec.get("test_selector", ""))


def _round_robin_by_file(items, limit):
    by_file = defaultdict(list)
    for r in sorted(items, key=_row_sort_key):
        by_file[r["record"].get("file_path", "")].append(r)
    out = []
    files = sorted(by_file)
    while len(out) < limit:
        added = False
        for fp in files:
            if len(out) >= limit:
                break
            if by_file[fp]:
                out.append(by_file[fp].pop(0))
                added = True
        if not added:
            break
    return out


def cap_pool_rows(rows, cap):
    if not cap or cap <= 0:
        return list(rows), [], {}
    by_repo = defaultdict(list)
    for r in rows:
        by_repo[r["record"].get("repo_id", "")].append(r)
    kept, capped, info = [], [], {}
    for repo in sorted(by_repo):
        items = by_repo[repo]
        if len(items) <= cap:
            kept.extend(items)
            continue
        rc = [r for r in items if r.get("sampling_slice") == "random_control"]
        rest = [r for r in items if r.get("sampling_slice") != "random_control"]
        selected = _round_robin_by_file(rc, cap)
        if len(selected) < cap:
            have = {id(r) for r in selected}
            selected += _round_robin_by_file([r for r in rest if id(r) not in have], cap - len(selected))
        chosen = {id(r) for r in selected}
        dropped = [r for r in items if id(r) not in chosen]
        kept.extend(selected)
        capped.extend(dropped)
        info[repo] = {"before": len(items), "kept": len(selected), "dropped": len(dropped),
                      "random_control_before": len(rc), "random_control_kept": sum(1 for r in selected if r.get("sampling_slice") == "random_control")}
    return sorted(kept, key=_row_sort_key), sorted(capped, key=_row_sort_key), info


def _self_test():
    assert classify({"label": "DEFECT", "defect_subtype": "VACUOUS_ZERO_KILL"})[0] == "pool"
    assert classify({"defect_subtype": "OK"})[:2] == ("pool", "OK")
    assert classify({"defect_subtype": "AMBIGUOUS"})[0] == "skipped"
    assert classify({})[:2] == ("skipped", None)
    assert norm_slice({"selection_slice": "random_control"}) == "random_control"
    assert norm_slice({"sampling_slice": "bogus"}) == "suspicious"
    sac = norm_sac({"sac_counts": {"S": 2}, "stats": {"ret_valid": 1, "assert_kill_rate": 0.5}})
    assert sac == {"S": 2, "A": 0, "C": 0, "vb_valid": 0, "ret_valid": 1, "del_assert_kills": 0, "assert_kill_rate": 0.5}
    assert is_schema2({"schema_version": 2}) is False
    assert _is_test_helper_mock_path("src/TestableIO.System.IO.Abstractions.TestingHelpers/MockDirectoryInfo.cs")
    assert _is_test_helper_mock_path("src/extractor/tests.rs")
    assert _is_test_helper_mock_path("src/__mocks__/client.ts")
    assert not _is_test_helper_mock_path("src/extractor/client.rs")
    mock_row = {"defect_subtype": "MOCK_BYPASS_DEFECT", "label": "DEFECT", "language": "rust",
                "record": {"language": "rust", "sut_file_path": "src/extractor/tests.rs"}}
    assert hygiene_reason(mock_row) == "mock_bypass_test_helper_path"
    rust_bad = {"label": "DEFECT", "defect_subtype": "VACUOUS_ZERO_KILL", "language": "rust",
                "sac_counts": {"vb_valid": 2},
                "stats": {"surviving_diffs": [{"replacement": "false"}]},
                "record": {"language": "rust", "sut_file_path": "src/lib.rs",
                           "test_code_normalized": "assert!(!is_valid(x));"}}
    assert hygiene_reason(rust_bad) == "rust_negative_guard_only"
    rust_ok = {**rust_bad, "record": {**rust_bad["record"], "test_code_normalized": "assert_eq!(f(x), 1);"}}
    assert hygiene_reason(rust_ok) is None
    rust_high_vb = {**rust_bad, "sac_counts": {"vb_valid": 4}}
    assert hygiene_reason(rust_high_vb) is None
    rust_ok_repl = {**rust_bad, "stats": {"surviving_diffs": [{"replacement": "Ok(())"}]}}
    assert hygiene_reason(rust_ok_repl) is None
    rows = [{"sampling_slice": "suspicious" if i % 2 else "random_control", "record": {"repo_id": "r", "file_path": f"f{i % 4}", "test_id": f"t{i}"}} for i in range(10)]
    kept, dropped, info = cap_pool_rows(rows, 6)
    assert len(kept) == 6 and len(dropped) == 4
    assert sum(1 for r in kept if r["sampling_slice"] == "random_control") == 5
    assert info["r"]["before"] == 10 and info["r"]["kept"] == 6
    print("self-test OK")


def write_rows_atomic(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".tmp.")
    try:
        with os.fdopen(fd, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="*", default=None, help="JSONL shards/globs; default v3/mined_v2/*.jsonl excluding outputs")
    ap.add_argument("--out-dir", default=str(MINING))
    ap.add_argument("--out-pool", default="v2_train_pool.jsonl")
    ap.add_argument("--out-skipped", default="v2_train_skipped.jsonl")
    ap.add_argument("--out-quarantined", default="v2_train_quarantined.jsonl")
    ap.add_argument("--out-repo-capped", default="v2_train_repo_capped.jsonl")
    ap.add_argument("--max-rows-per-repo", type=int, default=60)
    ap.add_argument("--summary", default="consolidate_summary.json")
    ap.add_argument("--rebuild", action="store_true", help="ignore existing outputs")
    ap.add_argument("--holdout-v2-dir", default=str(V3 / "holdout_v2"))
    ap.add_argument("--v2-manifest", default=None)
    ap.add_argument("--holdout-repos-v2", default=None)
    ap.add_argument("--adjudication", default=str(HERE / "mock_bypass_adjudication.jsonl"))
    ap.add_argument("--fail-under-positives", type=int, default=0)
    ap.add_argument("--summary-only", action="store_true", help="compute summary without writing outputs")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return

    out_dir = Path(args.out_dir)
    out_pool = out_dir / args.out_pool
    out_skip = out_dir / args.out_skipped
    out_q = out_dir / args.out_quarantined
    out_capped = out_dir / args.out_repo_capped
    guard, manifest, repos_v2 = make_guard(args)
    adjudication = load_adjudication(args.adjudication)

    existing_pool = [] if args.rebuild else load_rows(out_pool)
    existing_skip = [] if args.rebuild else load_rows(out_skip)
    existing_q = [] if args.rebuild else load_rows(out_q)

    inputs = []
    if args.inputs:
        for pat in args.inputs:
            for p in sorted(glob.glob(pat)):
                if Path(p).resolve() in (out_pool.resolve(), out_skip.resolve(), out_q.resolve(), out_capped.resolve()):
                    continue
                inputs.append(Path(p))
    else:
        for p in sorted(MINING.glob("*.jsonl")):
            if p.resolve() in (out_pool.resolve(), out_skip.resolve(), out_q.resolve(), out_capped.resolve()):
                continue
            inputs.append(p)
    inputs = [p for p in inputs if p.exists()]

    pool = {}
    skipped = {}
    quarantined = {}
    ident_dest = {}
    code_dest = {}
    stats = {
        "inputs": [str(p) for p in inputs],
        "input_rows": Counter(), "invalid_record": Counter(), "holdout_rejected": Counter(),
        "duplicate_identity": 0, "duplicate_code": 0, "promoted_skip_to_pool": 0,
        "pool_conflicts_kept_existing": 0, "pool_replaced": 0,
        "skipped_without_record": 0, "skipped_invalid_record": 0,
        "unusable_skipped_reasons": Counter(), "quarantine_reasons": Counter(),
    }

    def add_quarantine(row):
        rec = row.get("record")
        ident, sel = row_identity(row)
        ch = code_hash(rec) if isinstance(rec, dict) else None
        if ident in ident_dest or (ch and ch in code_dest):
            stats["duplicate_identity"] += 1
            return
        quarantined[ident] = row
        ident_dest[ident] = "quarantine"
        if ch:
            code_dest[ch] = "quarantine"
        stats["quarantine_reasons"][row.get("quarantine_reason", "hygiene")] += 1

    def add_row(dest, row, source_label):
        nonlocal stats
        rec = row.get("record")
        if not isinstance(rec, dict):
            if dest == "skipped":
                stats["skipped_without_record"] += 1
            else:
                stats["invalid_record"][source_label] += 1
            return
        ident, sel = row_identity(row)
        ch = code_hash(rec)
        prev_dest = ident_dest.get(ident)
        prev_code_dest = code_dest.get(ch) if ch else None
        if prev_dest is None and prev_code_dest is not None:
            prev_dest = prev_code_dest
            stats["duplicate_code"] += 1
            return
        if prev_dest is not None:
            if prev_dest == "skipped" and dest == "pool":
                old = skipped.pop(ident, None)
                if old is not None:
                    pool[ident] = row
                    ident_dest[ident] = "pool"
                    if ch:
                        code_dest[ch] = "pool"
                    stats["promoted_skip_to_pool"] += 1
                    return
            if prev_dest == "pool" and dest == "pool":
                old = pool.get(ident)
                if old is not None and old.get("label") != row.get("label"):
                    if row.get("sampling_slice") == "backlog_readjudicated" and old.get("sampling_slice") != "backlog_readjudicated":
                        pool[ident] = row
                        if ch:
                            code_dest[ch] = "pool"
                        stats["pool_replaced"] += 1
                    else:
                        stats["pool_conflicts_kept_existing"] += 1
                else:
                    stats["duplicate_identity"] += 1
                return
            if prev_dest == "pool" and dest == "skipped":
                stats["duplicate_identity"] += 1
                return
            stats["duplicate_identity"] += 1
            return
        target = pool if dest == "pool" else skipped
        target[ident] = row
        ident_dest[ident] = dest
        if ch:
            code_dest[ch] = dest

    for row in existing_q:
        rec = row.get("record")
        ident, sel = row_identity(row)
        ch = code_hash(rec) if isinstance(rec, dict) else None
        quarantined[ident] = row
        ident_dest[ident] = "quarantine"
        if ch:
            code_dest[ch] = "quarantine"
        stats["quarantine_reasons"][row.get("quarantine_reason", "hygiene")] += 1

    for row, src in [(r, "existing_pool") for r in existing_pool] + [(r, "existing_skipped") for r in existing_skip]:
        dest = "pool" if "label" in row and row.get("label") in POOL_LABELS else "skipped"
        norm, _ = normalize(row, dest, row.get("label"), row.get("defect_subtype") or ("OK" if dest == "pool" else "AMBIGUOUS"), guard)
        if norm is None:
            continue
        hz = hygiene_reason(norm)
        if hz:
            norm["quarantine_reason"] = hz
            add_quarantine(norm)
            continue
        az = adjudication_reason(norm, dest, adjudication)
        if az:
            norm["quarantine_reason"] = az
            add_quarantine(norm)
            continue
        add_row(dest, norm, src)

    for p in inputs:
        with p.open() as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    row = json.loads(ln)
                except Exception:
                    stats["input_rows"][p.name + ":malformed"] += 1
                    continue
                stats["input_rows"][p.name] += 1
                dest, label, sub = classify(row)
                rec = row.get("record")
                if not isinstance(rec, dict):
                    norm, err = None, "no_record"
                else:
                    norm, err = normalize(row, dest, label, sub, guard)
                if norm is None:
                    if dest == "pool":
                        stats["invalid_record"][err] += 1
                    else:
                        stats["skipped_without_record" if err == "no_record" else "skipped_invalid_record"] += 1
                        if err:
                            stats["unusable_skipped_reasons"][err] += 1
                    continue
                hz = hygiene_reason(norm)
                if hz:
                    norm["quarantine_reason"] = hz
                    add_quarantine(norm)
                    continue
                az = adjudication_reason(norm, dest, adjudication)
                if az:
                    norm["quarantine_reason"] = az
                    add_quarantine(norm)
                    continue
                add_row(dest, norm, p.name)

    pool_rows = sorted(pool.values(), key=lambda r: (r["record"].get("language", ""), r["record"].get("repo_id", ""), r["record"].get("file_path", ""), r["record"].get("test_id", "")))
    skip_rows = sorted(skipped.values(), key=lambda r: (r["record"].get("language", ""), r["record"].get("repo_id", ""), r["record"].get("file_path", ""), r["record"].get("test_id", "")))
    q_rows = sorted(quarantined.values(), key=lambda r: (r["record"].get("language", ""), r["record"].get("repo_id", ""), r["record"].get("file_path", ""), r["record"].get("test_id", "")))
    pool_rows_before_cap = len(pool_rows)
    pool_rows, cap_rows, cap_info = cap_pool_rows(pool_rows, args.max_rows_per_repo)
    if not args.summary_only:
        write_rows_atomic(out_pool, pool_rows)
        write_rows_atomic(out_skip, skip_rows)
        write_rows_atomic(out_q, q_rows)
        if cap_rows:
            write_rows_atomic(out_capped, cap_rows)
        elif out_capped.exists():
            out_capped.unlink()

    by_lang = {}
    by_sub = Counter()
    by_slice = Counter()
    pos = 0
    for r in pool_rows:
        lang = r["record"].get("language", "?")
        d = by_lang.setdefault(lang, {"rows": 0, "positives": 0})
        d["rows"] += 1
        if r.get("label") == "DEFECT":
            d["positives"] += 1
            pos += 1
        by_sub[r.get("defect_subtype")] += 1
        by_slice[r.get("sampling_slice")] += 1
    skip_by_reason = Counter(r.get("reason") or r.get("defect_subtype") for r in skip_rows)
    q_by_lang = Counter(r["record"].get("language", "?") for r in q_rows)
    q_detail = {}
    for r in q_rows:
        reason = r.get("quarantine_reason", "hygiene")
        lang = r["record"].get("language", "?")
        q_detail.setdefault(reason, Counter())[lang] += 1
    skip_rate = sum(1 for r in skip_rows if r["sac_counts"].get("assert_kill_rate") is not None)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest) if manifest else None,
        "holdout_repos_v2": str(repos_v2) if repos_v2 else None,
        "pool_rows": len(pool_rows),
        "pool_rows_before_repo_cap": pool_rows_before_cap,
        "max_rows_per_repo": args.max_rows_per_repo,
        "repo_cap_dropped": len(cap_rows),
        "repo_cap_repos": cap_info,
        "positives": pos,
        "negative_rate": round(1.0 - pos / len(pool_rows), 4) if pool_rows else None,
        "by_language": by_lang,
        "by_subtype": dict(by_sub),
        "by_slice": dict(by_slice),
        "skipped_rows": len(skip_rows),
        "skipped_with_assert_kill_rate": skip_rate,
        "skipped_by_reason": dict(skip_by_reason),
        "input_rows": dict(stats["input_rows"]),
        "invalid_record": dict(stats["invalid_record"]),
        "skipped_without_record": stats["skipped_without_record"],
        "skipped_invalid_record": stats["skipped_invalid_record"],
        "unusable_skipped_reasons": dict(stats["unusable_skipped_reasons"]),
        "duplicate_identity": stats["duplicate_identity"],
        "duplicate_code": stats["duplicate_code"],
        "promoted_skip_to_pool": stats["promoted_skip_to_pool"],
        "pool_conflicts_kept_existing": stats["pool_conflicts_kept_existing"],
        "pool_replaced": stats["pool_replaced"],
        "quarantined_rows": len(q_rows),
        "adjudication_entries": len(adjudication),
        "quarantine_by_reason": dict(stats["quarantine_reasons"]),
        "quarantine_by_language": dict(q_by_lang),
        "quarantine_detail": {k: dict(v) for k, v in q_detail.items()},
        "out_pool": str(out_pool),
        "out_skipped": str(out_skip),
        "out_quarantined": str(out_q),
        "out_repo_capped": str(out_capped),
    }
    (out_dir / args.summary).write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("pool_rows", "pool_rows_before_repo_cap", "repo_cap_dropped", "positives", "negative_rate", "by_language", "skipped_rows", "skipped_with_assert_kill_rate", "duplicate_identity", "duplicate_code", "promoted_skip_to_pool", "pool_conflicts_kept_existing", "invalid_record", "skipped_without_record", "quarantined_rows", "quarantine_by_reason", "quarantine_by_language")}, indent=2))
    if args.fail_under_positives and pos < args.fail_under_positives:
        sys.exit(1)


if __name__ == "__main__":
    main()
