"""Audit v2 candidate rows against the 2,363 rows that trained frozen 4M_coderank."""
import argparse, glob, hashlib, json, os
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ML = HERE.parent
V3 = Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(ML.parent / ".scanner-validation" / "v3")))
ART = Path(os.environ.get("TEST_AUDIT_ML_ARTIFACTS", str(V3 / "ml")))


def record(row):
    return row.get("record") or {}


def code_hash(rec):
    text = rec.get("test_code_normalized") or ""
    return hashlib.sha256(text.encode()).hexdigest() if text else None


def test_selector(rec):
    return rec.get("test_selector") or rec.get("test_id") or ""


def load_r2_index(ml_dir=None):
    ml = Path(ml_dir) if ml_dir else ART
    r2_rows = [json.loads(line) for line in open(ml / "r2_rows.jsonl", encoding="utf-8") if line.strip()]
    oof = json.load(open(ml / "r2_oof.json", encoding="utf-8"))
    oof_ids = oof.get("ids") or []
    oof_p = ((oof.get("runs") or {}).get("4M_coderank") or {}).get("xgb", {}).get("p") or []
    if len(oof_ids) != len(oof_p):
        raise ValueError("r2_oof ids/p length mismatch")
    oof_by_id = {str(i): float(p) for i, p in zip(oof_ids, oof_p)}
    return OverlapIndex(r2_rows, oof_by_id)


class OverlapIndex:
    def __init__(self, r2_rows, oof_by_id):
        self.r2_rows = r2_rows
        self.oof_by_id = oof_by_id
        self.repo_set = set()
        self.id_map = {}
        self.sel_map = {}
        self.fs_map = {}
        self.hash_map = {}
        for row in r2_rows:
            rec = record(row)
            repo = rec.get("repo_id") or ""
            fp = rec.get("file_path") or ""
            tid = rec.get("test_id") or ""
            sel = test_selector(rec)
            if repo:
                self.repo_set.add(repo)
            if repo and fp and tid:
                self.id_map.setdefault((repo, fp, tid), row)
            if repo and fp and sel:
                self.sel_map.setdefault((repo, fp, sel), row)
            if fp and sel:
                self.fs_map.setdefault((fp, sel), []).append(row)
            h = code_hash(rec)
            if h:
                self.hash_map.setdefault(h, []).append(row)

    def _oof_p(self, r2_row):
        return self.oof_by_id.get(str(r2_row.get("id"))) if r2_row is not None else None

    def check(self, row):
        rec = record(row)
        repo = rec.get("repo_id") or ""
        fp = rec.get("file_path") or ""
        tid = rec.get("test_id") or ""
        sel = test_selector(rec)
        h = code_hash(rec)
        r2_row = self.id_map.get((repo, fp, tid)) or self.sel_map.get((repo, fp, sel))
        identity_match = r2_row is not None
        fs_matches = self.fs_map.get((fp, sel), []) if fp and sel else []
        fs_match = bool(fs_matches)
        hash_matches = self.hash_map.get(h, []) if h else []
        hash_match = bool(hash_matches)
        ambiguous = False
        if r2_row is None and fs_matches:
            r2_row = fs_matches[0]
            ambiguous = len({str(x.get("id")) for x in fs_matches}) > 1
        if r2_row is None and hash_matches:
            r2_row = hash_matches[0]
            ambiguous = len({str(x.get("id")) for x in hash_matches}) > 1
        exact = identity_match or fs_match or hash_match
        return {
            "repo_match": repo in self.repo_set,
            "identity_match": identity_match,
            "file_selector_match": fs_match,
            "code_hash_match": hash_match,
            "exact_match": exact,
            "r2_id": str(r2_row.get("id")) if r2_row is not None else None,
            "oof_p": self._oof_p(r2_row) if r2_row is not None else None,
            "ambiguous": ambiguous,
        }


def audit_rows(rows, index):
    stats = Counter()
    for row in rows:
        m = index.check(row)
        stats["rows"] += 1
        yv = row.get("y")
        if yv is None:
            yv = 1 if row.get("label") == "DEFECT" else 0
        stats["positives"] += int(yv)
        for key, out in (("repo_match", "repo_match_rows"), ("identity_match", "identity_match_rows"),
                         ("file_selector_match", "file_selector_match_rows"),
                         ("code_hash_match", "code_hash_match_rows"), ("exact_match", "exact_match_rows")):
            if m[key]:
                stats[out] += 1
                if int(yv) == 1:
                    stats[out.replace("_rows", "_positives")] += 1
        if m["ambiguous"]:
            stats["ambiguous_rows"] += 1
    return dict(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml-dir", default=str(ART))
    ap.add_argument("--out", default=str(HERE / "v2_pipeline_out" / "m8" / "incumbent_4m_overlap_audit.json"))
    args = ap.parse_args()
    ml = Path(args.ml_dir) if args.ml_dir else ART
    index = load_r2_index(ml)
    sources = []
    pool = ml.parent / "mined_v2" / "v2_train_pool.jsonl"
    if pool.is_file():
        sources.append(("v2_train_pool.jsonl", pool))
    for pattern, base in ((str(ml.parent / "mined_v2" / "*_pairs.jsonl"), None),
                          (str(ml.parent / "mined" / "clean" / "*.jsonl"), None)):
        for path in sorted(glob.glob(pattern)):
            if "holdout" in path.lower():
                continue
            sources.append((str(Path(path).name), Path(path)))
    report = {"r2_training_rows": len(index.r2_rows), "sources": {}}
    for name, path in sources:
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        report["sources"][name] = audit_rows(rows, index)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
