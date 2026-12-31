"""Shared by m1.py / m2.py: dev_pool loading, input sections, metrics, memory guard. Holdout rows never leave load()."""
import json, os, subprocess, sys
from pathlib import Path

import numpy as np

ML = Path(__file__).parent
CAPS = {"test": 750, "helpers": 250, "sut": 650}


def guard(floor_gib=4.0):
    """Kill this process before memguard.sh (2 GiB floor) would kill the DeepSeek container."""
    open("/proc/self/oom_score_adj", "w").write("1000")
    subprocess.Popen(["bash", "-c", f"""
        while kill -0 {os.getpid()} 2>/dev/null; do
          a=$(awk '/^MemAvailable:/{{print $2}}' /proc/meminfo)
          if (( a < {int(floor_gib * 1048576)} )); then echo "guard: MemAvailable $((a/1024)) MiB, killing" >&2; kill -9 {os.getpid()}; fi
          sleep 0.1
        done"""], stdout=subprocess.DEVNULL, stderr=sys.stderr)


def load():
    rows = [json.loads(line) for line in open(ML / "pairs.jsonl")]
    rows = sorted((r for r in rows if r["split"] == "dev_pool"), key=lambda r: r["id"])
    y = np.array([r["label"] == "DEFECT" for r in rows], dtype=int)
    fold = np.array([r["fold"] for r in rows])
    return rows, y, fold


def sut_text(rec):
    """Code under test, most relevant first; a whole class is dropped when its methods are listed."""
    syms = rec["resolved_sut"]
    owners = {(s["path"], s["symbol"].rsplit(".", 1)[0]) for s in syms if "." in s["symbol"]}
    syms = [s for s in syms if (s["path"], s["symbol"]) not in owners]
    test, helpers = rec["test_code_normalized"], "\n".join(rec["inlined_helpers"])
    rank = lambda s: 0 if s["symbol"].rsplit(".", 1)[-1] in test else 1 if s["symbol"].rsplit(".", 1)[-1] in helpers else 2
    return "\n\n".join(f"# {s['path']}\n{s['code']}" for s in sorted(syms, key=lambda s: (rank(s), s["path"], s["symbol"])))


def sections(rec):
    return {"test": rec["test_code_normalized"], "helpers": "\n\n".join(rec["inlined_helpers"]), "sut": sut_text(rec)}


RULES = ["py-weak-only", "py-cannot-fail", "py-no-assert", "py-source-grep", "py-xfail-non-strict"]


def signals(rec):
    s = rec["static_signals"]
    return [np.log1p(s["assertions"]), np.log1p(s["mock_setups"]), np.log1p(s["mock_verifies"]), float(s["cannot_fail"]),
            float(rec["language"] == "csharp"), *[float(r in s["rules"]) for r in RULES]]


def precision_at(y, p, recall):
    order = np.argsort(-p, kind="stable")
    tp = np.cumsum(y[order])
    prec, rec = tp / np.arange(1, len(y) + 1), tp / y.sum()
    return float(prec[rec >= recall].max())


def report(name, rows, y, p, boot=1000):
    from sklearn.metrics import average_precision_score as ap

    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["record"]["repo_id"], r["record"]["module_id"]), []).append(i)
    groups, rng = list(groups.values()), np.random.default_rng(0)
    draws = []
    for _ in range(boot):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        if y[idx].any():
            draws.append(ap(y[idx], p[idx]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    print(f"{name:28} n={len(y)} pos={y.sum()} PR-AUC={ap(y, p):.3f} [{lo:.3f},{hi:.3f}] "
          f"P@R50={precision_at(y, p, .5):.1%} P@R75={precision_at(y, p, .75):.1%}")
    for lang in ("python", "csharp"):
        m = np.array([r["record"]["language"] == lang for r in rows])
        print(f"    {lang:24} n={m.sum()} pos={y[m].sum()} PR-AUC={ap(y[m], p[m]):.3f} "
              f"P@R50={precision_at(y[m], p[m], .5):.1%} P@R75={precision_at(y[m], p[m], .75):.1%}")
