"""Turnkey v2 pipeline: leak check, Stage A/B cross-encoder runs, nested fusion, Wilson-LCB calibration,
Gate 1-4 referee via hillclimb.py, and a markdown summary report (v2_report.md).

Refuses holdout pool paths, checks pool and skipped rows against the v1 holdout rows in pairs.jsonl and the sealed v2
holdout directory/repo lists when present. Dry-run: --dry-run --pool data/dev_pool_v2.jsonl."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ML = HERE.parent
REPO = ML.parent
V3 = Path(os.environ.get("TEST_AUDIT_V3_ROOT", str(REPO / ".scanner-validation" / "v3")))
ART = Path(os.environ.get("TEST_AUDIT_ML_ARTIFACTS", str(V3 / "ml")))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import hillclimb  # noqa: E402


def code_hash(rec):
    return hashlib.sha256((rec.get("test_code_normalized") or "").encode()).hexdigest()


def _mod_keys(rec):
    mods = {rec.get("module_id")} | set(rec.get("module_ids") or [])
    mods = {m for m in mods if m} or {rec.get("file_path")}
    return {f"{rec.get('repo_id')}::{m}" for m in mods}


def _v2_mod_pairs(rec):
    repo = str(rec.get("repo_id") or "")
    out = set()
    for key in ("module_id", "file_path", "sut_file_path"):
        if rec.get(key):
            out.add((repo, str(rec.get(key))))
    for m in rec.get("module_ids") or []:
        if m:
            out.add((repo, str(m)))
    for s in rec.get("resolved_sut") or []:
        if isinstance(s, dict) and s.get("path"):
            out.add((repo, str(s["path"])))
    return out


def _iter_items(obj):
    if isinstance(obj, list):
        for x in obj:
            yield x
    elif isinstance(obj, dict):
        for key in ("ids", "rows", "records", "items", "tests"):
            if isinstance(obj.get(key), list):
                for x in obj[key]:
                    yield x


def load_holdout_sets(args):
    sets = {"repos": set(), "idents": set(), "selectors": set(), "modules": set(), "hashes": set(),
            "v2_repos": set(), "v2_mods": set(), "v2_selectors": set(), "v2_test_keys": set(),
            "v2_hashes": set(), "sources": []}
    pairs_path = Path(args.v3_root) / "ml" / "pairs.jsonl"
    if not pairs_path.is_file():
        pairs_path = ART / "pairs.jsonl"
    holdout_repos, dev_repos = set(), set()
    n_v1 = 0
    if pairs_path.is_file():
        with open(pairs_path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                rec = row.get("record") or row
                repo = str(rec.get("repo_id") or "")
                if row.get("split") == "holdout":
                    n_v1 += 1
                    holdout_repos.add(repo.lower())
                    sets["idents"].add((repo, rec.get("file_path"), rec.get("test_id")))
                    sets["selectors"].add((repo, rec.get("test_selector", "")))
                    sets["modules"] |= _mod_keys(rec)
                    sets["hashes"].add(code_hash(rec))
                elif row.get("split") == "dev_pool":
                    dev_repos.add(repo.lower())
        sets["repos"] = holdout_repos - dev_repos
        sets["sources"].append(f"v1 pairs holdout rows={n_v1}")
    else:
        sets["sources"].append(f"v1 pairs missing ({pairs_path})")
    v2dir = Path(args.v2_holdout_dir)
    v2_pairs = v2dir / "v2_holdout_pairs.jsonl"
    n_v2 = 0
    if v2_pairs.is_file():
        with open(v2_pairs) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                rec = row.get("record") or row
                repo = str(row.get("repo_id") or rec.get("repo_id") or "")
                if not repo:
                    continue
                n_v2 += 1
                sets["v2_repos"].add(repo.lower())
                sets["v2_mods"] |= _v2_mod_pairs({**rec, "repo_id": repo})
                sel = str(row.get("test_selector") or rec.get("test_selector") or "")
                if sel:
                    sets["v2_selectors"].add((repo, sel))
                sets["v2_test_keys"].add((repo, str(rec.get("file_path") or ""), str(rec.get("test_id") or "")))
                ch = row.get("code_hash") or (code_hash(rec) if len(str(rec.get("test_code_normalized") or "").strip()) >= 40 else "")
                if ch:
                    sets["v2_hashes"].add(str(ch))
        sets["sources"].append(f"v2 holdout pairs rows={n_v2}")
    else:
        sets["sources"].append(f"v2 holdout pairs not present yet ({v2_pairs})")
    manifest = _find_existing([args.v2_manifest, Path(args.v3_root) / "ml" / "splits" / "v2_holdout_manifest.json",
                               v2dir / "manifest.json", v2dir / "v2_holdout_manifest.json",
                               ])
    if manifest:
        try:
            mdata = json.loads(manifest.read_text())
            for repo in mdata.get("repos") or []:
                sets["v2_repos"].add(str(repo).lower())
            sets["sources"].append(f"v2 manifest {manifest}")
        except Exception as exc:
            raise SystemExit(f"cannot read v2 manifest {manifest}: {exc}") from exc
    else:
        sets["sources"].append("v2 manifest not present yet")
    repo_list = _find_existing([args.v2_holdout_repos, Path(args.v3_root) / "aidev_holdout_repos_v2.txt",
                                ML / "aidev_holdout_repos_v2.txt", HERE / "aidev_holdout_repos_v2.txt",
                                v2dir / "aidev_holdout_repos_v2.txt",
                                ])
    if repo_list:
        repos = {l.strip().lower() for l in open(repo_list) if l.strip() and not l.strip().startswith("#")}
        sets["v2_repos"] |= repos
        sets["sources"].append(f"v2 holdout repos {repo_list}:{len(repos)}")
    else:
        sets["sources"].append("v2 holdout repo list not present yet")
    return sets


def _find_existing(paths):
    for p in paths:
        if p and Path(p).is_file():
            return Path(p)
    return None


def check_leaks(args):
    sets = load_holdout_sets(args)
    problems = []
    for path, label in ((args.pool, "pool"), (args.skipped, "skipped")):
        if not path:
            continue
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"{label} file missing: {p}")
        if "holdout" in str(p).lower():
            raise SystemExit(f"refusing holdout path passed as {label}: {p}")
        with open(p) as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                rec = row.get("record") or row
                repo = str(rec.get("repo_id") or "")
                bad = []
                if repo.lower() in sets["repos"]:
                    bad.append("v1_holdout_repo")
                if (repo, rec.get("file_path"), rec.get("test_id")) in sets["idents"]:
                    bad.append("v1_holdout_test")
                if (repo, rec.get("test_selector", "")) in sets["selectors"]:
                    bad.append("v1_holdout_selector")
                if _mod_keys(rec) & sets["modules"]:
                    bad.append("v1_holdout_module")
                if code_hash(rec) in sets["hashes"]:
                    bad.append("v1_holdout_code")
                if repo.lower() in sets["v2_repos"]:
                    bad.append("v2_holdout_repo")
                if _v2_mod_pairs(rec) & sets["v2_mods"]:
                    bad.append("v2_holdout_module")
                if (repo, rec.get("test_selector", "")) in sets["v2_selectors"]:
                    bad.append("v2_holdout_test")
                if (repo, str(rec.get("file_path") or ""), str(rec.get("test_id") or "")) in sets["v2_test_keys"]:
                    bad.append("v2_holdout_test")
                txt = str(rec.get("test_code_normalized") or "").strip()
                if len(txt) >= 40 and hashlib.sha256(txt.encode()).hexdigest() in sets["v2_hashes"]:
                    bad.append("v2_holdout_code")
                if bad:
                    problems.append(f"{label}:{lineno} {repo}::{rec.get('file_path')}::{rec.get('test_id')} ({','.join(bad)})")
                    if len(problems) >= 20:
                        break
            if len(problems) >= 20:
                break
    if problems:
        raise SystemExit("holdout leak detected: " + " | ".join(problems))
    return sets["sources"]


def validate_pool(path):
    n = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rec = row.get("record") or row
            if rec.get("schema_version") != 2:
                raise SystemExit(f"pool row {n} schema_version != 2")
            for key in ("repo_id", "language", "file_path", "test_id", "test_code_normalized",
                        "static_signals", "taint_signals", "resolved_sut"):
                if key not in rec:
                    raise SystemExit(f"pool row {n} missing {key}")
            n += 1
    if n == 0:
        raise SystemExit("pool is empty")
    return n


def write_bundle(run_dir, meta):
    import calibrate
    oof = json.load(open(run_dir / "oof.json"))
    oof_p, ens_p, cals = calibrate.calibrate_ensemble(oof["margins"], oof["y"], oof["fold"],
                                                      oof.get("method", "platt"))
    thresholds = calibrate.thresholds_for_oof(oof)
    out = run_dir / "bundle"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for sub in ("folds", "fusion"):
        if (run_dir / sub).exists():
            (out / sub).symlink_to(os.path.relpath(run_dir / sub, out))
    bundle_meta = {"schema_version": 2, "model": f"v2_{meta['backbone']}_fusion", "backbone": meta["backbone"],
                   "bundle_type": "v2_fusion", "feature_names": meta["features"], "max_len": 2048,
                   "metrics": meta["metrics"], "gate4": meta.get("gate4")}
    (out / "meta.json").write_text(json.dumps(bundle_meta, indent=1))
    calibration = {
        "method": oof.get("method", "platt"), "calibrators": cals,
        "sample_weighted_platt": thresholds.get("sample_weighted_platt", True),
        "pi_mined": thresholds.get("pi_mined"),
        "pi_mined_weighted": thresholds.get("pi_mined_weighted"),
        "pi_random_control": thresholds.get("pi_random_control"),
        "pi_nat": thresholds.get("pi_random_control"),
        "prior_shift_bayes_intercept": thresholds.get("prior_shift_bayes_intercept"),
        "prior_shift_applied": thresholds.get("prior_shift_applied", False),
        "prior_shift_reason": thresholds.get("prior_shift_reason"),
        "random_control_check": thresholds.get("random_control_check"),
        "random_control_mean_p": thresholds.get("random_control_mean_p"),
        "random_control_gap": thresholds.get("random_control_gap"),
        "pi_random_control_by_language": thresholds.get("pi_random_control_by_language"),
        "tail_gt_070": thresholds.get("tail_gt_070"),
        "tau_block": thresholds.get("tau_block"), "tau_audit": thresholds.get("tau_audit"),
        "tier": thresholds.get("tier"),
        "weighted_precision": thresholds.get("weighted_precision"),
        "weighted_wilson_lcb": thresholds.get("weighted_wilson_lcb"),
        "n_eff": thresholds.get("n_eff"),
        "tau_block_rule": thresholds.get("tau_block_rule"),
        "active_threshold": thresholds.get("active_threshold"),
        "tau_block_weighted_precision": thresholds.get("tau_block_weighted_precision"),
        "tau_block_weighted_wilson_lcb": thresholds.get("tau_block_weighted_wilson_lcb"),
        "tau_block_n_eff": thresholds.get("tau_block_n_eff"),
        "tau_audit_weighted_precision": thresholds.get("tau_audit_weighted_precision"),
        "tau_audit_weighted_wilson_lcb": thresholds.get("tau_audit_weighted_wilson_lcb"),
        "wilson_only": True, "fitted_on": "climb_cv OOF propensity-weighted Platt without extra prior shift"}
    (out / "calibration.json").write_text(json.dumps(calibration, indent=1))
    (run_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=1))
    return thresholds, calibration


def write_scorer_module(run_dir):
    ml_repo = os.environ.get("TEST_AUDIT_ML_DIR", str(ML))
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {ml_repo!r})\n"
        "import serve_endpoint as se\n"
        "HERE = Path(__file__).resolve().parent\n"
        "_model = None\n"
        "def score_records(records, device='cpu'):\n"
        "    global _model\n"
        "    if _model is None:\n"
        "        _model = se.Model(HERE / 'bundle', HERE / 'bundle' / 'calibration.json')\n"
        "    return [r['defect_probability'] for r in _model.score(records)]\n"
    )
    p = run_dir / "score_records.py"
    p.write_text(code)
    return p


def train_backbone(backbone, args, env, out_name=None, use_skipped=True):
    stage_a_backbones = {b.strip() for b in getattr(args, "stage_a_backbones", "gte").split(",") if b.strip()}
    out = Path(args.out_dir) / (out_name or backbone)
    out.mkdir(parents=True, exist_ok=True)
    label = out_name or backbone
    folds_dir = out / "folds"
    folds_intact = (not folds_dir.exists()) or any(folds_dir.glob("fold*.pt"))
    if not args.force and folds_intact and (out / "meta.json").exists() and (out / "score.json").exists():
        meta = json.load(open(out / "meta.json"))
        scorer = out / "score_records.py"
        if not scorer.exists():
            scorer = write_scorer_module(out)
        if not (out / "bundle" / "calibration.json").exists():
            thresholds, calibration = write_bundle(out, meta)
        else:
            thresholds = json.load(open(out / "thresholds.json")) if (out / "thresholds.json").exists() else {}
            calibration = json.load(open(out / "bundle" / "calibration.json"))
        print(f"reusing {label} run -> {out}", flush=True)
        return {"backbone": label, "run_dir": out, "meta": meta, "thresholds": thresholds,
                "calibration": calibration, "score": out / "score.json", "scorer": scorer}
    cmd = [sys.executable, str(HERE / "train_cross_student.py"), "--pool", str(args.pool),
           "--backbone", backbone, "--out", str(out), "--epochs", str(args.epochs),
           "--head-steps", str(args.head_steps), "--canary-frac", str(args.canary_frac),
           "--latency-n", str(args.latency_n)]
    if use_skipped and args.skipped and backbone in stage_a_backbones:
        cmd += ["--skipped", str(args.skipped)]
    log_path = out / "train.log"
    print("running:", " ".join(cmd), flush=True)
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    if proc.returncode != 0:
        raise SystemExit(f"{label} training failed ({proc.returncode}); see {log_path}")
    meta = json.load(open(out / "meta.json"))
    thresholds, calibration = write_bundle(out, meta)
    scorer = write_scorer_module(out)
    return {"backbone": label, "run_dir": out, "meta": meta, "thresholds": thresholds,
            "calibration": calibration, "score": out / "score.json", "scorer": scorer}


def run_hillclimb(pool, incumbent_score, candidate_score, candidate_scorer, incumbent_scorer,
                  ledger, bootstrap, bench_n, log_path, env):
    cmd = [sys.executable, str(HERE / "hillclimb.py"), "--pool", str(pool),
           "--incumbent", str(incumbent_score), "--candidate", str(candidate_score),
           "--ledger", str(ledger), "--bootstrap", str(bootstrap), "--bench-n", str(bench_n)]
    if candidate_scorer:
        cmd += ["--scorer-cmd", str(candidate_scorer)]
    if incumbent_scorer:
        cmd += ["--incumbent-scorer-cmd", str(incumbent_scorer)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    Path(log_path).write_text(proc.stdout + ("\nSTDERR:\n" + proc.stderr if proc.stderr else ""))
    parsed = None
    text = proc.stdout
    start, end = text.find("{\n"), text.rfind("\n}")
    if start != -1 and end != -1:
        try:
            parsed = json.loads(text[start:end + 2])
        except Exception:
            parsed = None
    return {"returncode": proc.returncode, "accepted": text.strip().endswith("accepted"),
            "result": parsed, "log": str(log_path)}


def find_incumbent(args, n_rows):
    if not args.incumbent_dir:
        return None, None
    d = Path(args.incumbent_dir)
    score_file = None
    for cand in [d / "score.json", d / "incumbent_score.json", d / "scores.json"]:
        if cand.exists():
            score_file = cand
            break
    if score_file is None:
        for cand in sorted(d.glob("*.json")):
            try:
                obj = json.load(open(cand))
            except Exception:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("p"), list):
                score_file = cand
                break
    if score_file is None:
        raise SystemExit(f"no score json with p found in {d}")
    obj = json.load(open(score_file))
    if len(obj["p"]) != n_rows:
        raise SystemExit(f"incumbent p length {len(obj['p'])} != pool rows {n_rows}")
    scorer = args.incumbent_scorer_cmd
    if not scorer:
        for cand in [d / "score_records.py", d / "scorer.py"]:
            if cand.exists():
                scorer = str(cand)
                break
    return score_file, scorer


def basic_metrics(rows, p, y):
    from sklearn.metrics import average_precision_score as ap
    out = {"n": int(len(y)), "pos": int(y.sum()),
           "pr_auc": float(ap(y, p)) if 0 < y.sum() < len(y) else float("nan"),
           "p_at_r25": hillclimb.precision_at_recall(y, p, 0.25),
           "p_at_r50": hillclimb.precision_at_recall(y, p, 0.50),
           "wilson_lcb_top10": hillclimb.wilson_precision_top_fraction(y, p),
           "brier": float(((p - y) ** 2).mean())}
    out["by_language"] = {}
    for lang in hillclimb.LANGUAGES:
        mask = [r["language"] == lang for r in rows]
        if any(mask) and y[mask].sum() > 0:
            out["by_language"][lang] = float(ap(y[mask], p[mask]))
    return out


def _fmt(v, kind="f"):
    if v is None:
        return "-"
    if isinstance(v, float):
        if v != v:
            return "nan"
        return f"{v:.4f}" if kind == "f" else f"{v:.2f}"
    return str(v)


def _lang_metric(metrics, lang, key="pr_auc"):
    v = (metrics.get("by_language") or {}).get(lang)
    if isinstance(v, dict):
        return v.get(key)
    return v if key == "pr_auc" else None


def write_report(path, args, leak_sources, inc, runs, gate_results, inc_metrics):
    lines = ["# v2 pipeline report", "",
             f"- pool: {args.pool}",
             f"- skipped: {args.skipped or 'none'}",
             f"- created: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
             "- holdout leak check: clean; sources: " + "; ".join(leak_sources),
             "- canary_dev: repo-disjoint 20% slice excluded from climb_cv training/decision; untouched.", ""]
    lines.append("| candidate | rows | pos | PR-AUC | P@R25 | P@R50 | Wilson-LCB@10% | Brier | Py PR-AUC | C# PR-AUC | TS PR-AUC | Rust PR-AUC | tau_audit | VRAM GiB | CPU s/test | ratio | Gate1-4 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    if inc is not None and inc_metrics:
        m = inc_metrics
        lines.append(f"| incumbent ({Path(args.incumbent_dir).name}) | {m['n']} | {m['pos']} | {_fmt(m['pr_auc'])} | "
                     f"{_fmt(m['p_at_r25'])} | {_fmt(m['p_at_r50'])} | {_fmt(m['wilson_lcb_top10'])} | "
                     f"{_fmt(m['brier'])} | {_fmt(_lang_metric(m, 'python'))} | {_fmt(_lang_metric(m, 'csharp'))} | "
                     f"{_fmt(_lang_metric(m, 'typescript'))} | {_fmt(_lang_metric(m, 'rust'))} | - | - | - | - | baseline |")
    for r in runs:
        meta = r["meta"]
        m = meta["metrics"]
        th = r["thresholds"]
        gate = gate_results.get(r["backbone"])
        gate_txt = "not run"
        g4m = meta.get("gate4") or {}
        if gate and gate.get("result"):
            g = gate["result"]["gates"]
            gate_txt = ("PASS" if gate["result"]["pass"] else "FAIL") + " " + ",".join(
                f"{k.split('_')[0]}={'Y' if v else 'N'}" for k, v in g.items())
            g4m = (gate["result"].get("detail") or {}).get("gate4") or g4m
        elif gate:
            gate_txt = f"error rc={gate.get('returncode')}"
        ta = th.get("tau_audit")
        tb = th.get("tau_block")
        lines.append(
            f"| {r['backbone']} | {m['n']} | {m['pos']} | {_fmt(m['pr_auc'])} | {_fmt(m['p_at_r25'])} | "
            f"{_fmt(m['p_at_r50'])} | {_fmt(m['wilson_lcb_top10'])} | {_fmt(m['brier'])} | "
            f"{_fmt(_lang_metric(m, 'python'))} | {_fmt(_lang_metric(m, 'csharp'))} | "
            f"{_fmt(_lang_metric(m, 'typescript'))} | {_fmt(_lang_metric(m, 'rust'))} | "
            f"{_fmt(ta.get('threshold') if isinstance(ta, dict) else ta)} | "
            f"{meta.get('peak_vram_gb', 0):.2f} | {_fmt(g4m.get('latency_s'))} | {_fmt(g4m.get('latency_ratio'))} | {gate_txt} |")
    lines.append("")
    lines.append("## Per-language detail (candidate climb_cv OOF)")
    lines.append("| candidate | language | n | pos | PR-AUC | P@R25 | Wilson-LCB@10% | Brier |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in runs:
        m = r["meta"]["metrics"]
        for lang in hillclimb.LANGUAGES:
            lm = (m.get("by_language") or {}).get(lang)
            if not isinstance(lm, dict):
                continue
            lines.append(f"| {r['backbone']} | {lang} | {lm['n']} | {lm['pos']} | {_fmt(lm['pr_auc'])} | "
                         f"{_fmt(lm['p_at_r25'])} | {_fmt(lm['wilson_lcb_top10'])} | {_fmt(lm['brier'])} |")
    lines.append("")
    for r in runs:
        meta = r["meta"]
        sa = meta.get("stage_a")
        g4 = meta.get("gate4") or {}
        lines.append(f"## {r['backbone']}")
        lines.append(f"- run dir: {r['run_dir']}")
        if meta.get("teacher_backbone"):
            lines.append(f"- teacher: {meta.get('teacher_backbone')} ({meta.get('teacher_run')})")
        lines.append(f"- Stage A: {sa if sa else 'not run'}")
        lines.append(f"- Stage B: rows={meta['rows']} climb={meta['climb_rows']} canary={meta['canary_rows']} "
                     f"steps={meta['steps']} epochs={meta['epochs']} fold_seconds={[round(x, 1) for x in meta['fold_seconds']]}")
        lines.append(f"- Gate4 self-check: deterministic={g4.get('deterministic')} diff={g4.get('score_diff')} "
                     f"latency={_fmt(g4.get('latency_s'))} benchmark_n={g4.get('bench_n')}")
        gate = gate_results.get(r["backbone"])
        if gate and gate.get("result"):
            d = gate["result"]["detail"]
            lines.append(f"- gates vs incumbent: pass={gate['result']['pass']} gates={gate['result']['gates']} "
                         f"delta_pr_auc={_fmt(d.get('delta_pr_auc'))} p_one_sided={_fmt(d.get('p_one_sided'))} "
                         f"gate4={d.get('gate4')}")
        elif gate:
            lines.append(f"- gates vs incumbent: error rc={gate.get('returncode')} log={gate.get('log')}")
        lines.append("")
    Path(path).write_text("\n".join(lines) + "\n")


def pick_winner(runs, gates):
    candidates = []
    for run in runs:
        gate = gates.get(run["backbone"]) or {}
        result = gate.get("result") or {}
        if gate.get("accepted") or result.get("pass"):
            delta = float((result.get("detail") or {}).get("delta_pr_auc", float("-inf")))
            candidates.append((delta, run))
    if not candidates:
        candidates = [(float((run["meta"].get("metrics") or {}).get("pr_auc", float("-inf"))), run) for run in runs]
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def prune_fold_checkpoints(out_dir, keep_dirs=()):
    out_dir = Path(out_dir).resolve()
    keep = {Path(p).resolve() for p in keep_dirs}
    removed, bytes_freed = [], 0
    for p in sorted(out_dir.rglob("fold*.pt")):
        if p.is_symlink() or not p.is_file() or "folds" not in p.parts:
            continue
        if not str(p.resolve()).startswith(str(out_dir) + os.sep):
            continue
        if p.parent.parent.resolve() in keep:
            continue
        size = p.stat().st_size
        p.unlink()
        removed.append(str(p))
        bytes_freed += size
    summary = {"removed_files": len(removed), "bytes_freed": bytes_freed, "kept_dirs": sorted(str(p) for p in keep), "removed": removed}
    if removed:
        (out_dir / "fold_cleanup.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser(description="Turnkey v2 training pipeline")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--skipped")
    ap.add_argument("--incumbent-dir")
    ap.add_argument("--incumbent-scorer-cmd")
    ap.add_argument("--out-dir", default="v2_pipeline_out")
    ap.add_argument("--report")
    ap.add_argument("--backbones", default="gte,coderank")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--head-steps", type=int, default=20)
    ap.add_argument("--canary-frac", type=float, default=0.2)
    ap.add_argument("--latency-n", type=int, default=4)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--bench-n", type=int, default=128)
    ap.add_argument("--v3-root", default=str(V3))
    ap.add_argument("--v2-holdout-dir", default=str(V3 / "holdout_v2"))
    ap.add_argument("--v2-manifest", default="")
    ap.add_argument("--v2-holdout-repos", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep-folds", dest="prune_folds", action="store_false", default=True,
                    help="keep all folds/*.pt checkpoints after pipeline (default: prune all but winner run)")
    ap.add_argument("--distill", dest="distill", action="store_true", default=False,
                    help="include legacy teacher-distilled candidate (2nd-order cross-fold target leakage risk)")
    ap.add_argument("--no-distill", dest="distill", action="store_false", help="disable teacher-distilled candidate")
    ap.add_argument("--no-direct-xgb", dest="direct_xgb", action="store_false", default=True)
    ap.add_argument("--ablation-backbones", default="", help="comma list of backbones to retrain without Stage A")
    ap.add_argument("--stage-a-backbones", default="gte", help="comma list of backbones that receive Stage A --skipped pre-finetuning (default: gte; coderank defaults off)")
    args = ap.parse_args()
    if "holdout" in str(args.pool).lower():
        raise SystemExit(f"refusing holdout path passed as --pool: {args.pool}")
    if args.skipped and "holdout" in str(args.skipped).lower():
        raise SystemExit(f"refusing holdout path passed as --skipped: {args.skipped}")
    leak_sources = check_leaks(args)
    n_rows = validate_pool(args.pool)
    rows = hillclimb.load_pool(args.pool)
    climb, canary = hillclimb.partition(rows, canary_frac=args.canary_frac, seed=0)
    climb_rows = [r for r, m in zip(rows, climb) if m]
    fold = hillclimb.assign_folds(climb_rows, seed=0)
    import collections
    fold_pos = {k: int(sum(r["y"] for r, f in zip(climb_rows, fold) if f == k)) for k in range(5)}
    skipped_usable = None
    if args.skipped:
        import train_cross_student as tc
        excluded = {r["repo_id"] for r, m in zip(rows, canary) if m}
        skipped_usable = len(tc.load_skipped(args.skipped, exclude_repos=excluded))
    print(f"pool rows={n_rows} climb={len(climb_rows)} canary={int(canary.sum())} "
          f"repos={len({r['repo_id'] for r in rows})} pos={sum(r['y'] for r in climb_rows)} "
          f"fold_pos={fold_pos} skipped_usable={skipped_usable}", flush=True)
    print("holdout leak check clean; sources: " + "; ".join(leak_sources), flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report) if args.report else out_dir / "v2_report.md"
    if args.dry_run:
        plan = {"pool": str(args.pool), "rows": n_rows, "climb": len(climb_rows), "canary": int(canary.sum()),
                "fold_pos": fold_pos, "skipped_usable": skipped_usable,
                "holdout_sources": leak_sources, "backbones": args.backbones.split(","),
                "distill": args.distill, "direct_xgb": args.direct_xgb, "stage_a_backbones": args.stage_a_backbones,
                "ablation_backbones": [b.strip() for b in args.ablation_backbones.split(",") if b.strip()],
                "prune_folds": args.prune_folds,
                "out_dir": str(out_dir), "report": str(report_path)}
        (out_dir / "dry_run_plan.json").write_text(json.dumps(plan, indent=1))
        print("DRY RUN OK ->", out_dir / "dry_run_plan.json", flush=True)
        return
    env = os.environ.copy()
    env["TORCH_DISABLE_NATIVE_JIT"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    inc_score, inc_scorer = find_incumbent(args, n_rows)
    inc_metrics = None
    if inc_score is not None:
        inc_p = np.asarray(json.load(open(inc_score))["p"], float)
        y = np.array([r["y"] for r in climb_rows], int)
        inc_metrics = basic_metrics(climb_rows, inc_p[climb], y)
    runs, gates = [], {}
    main_infos = []
    for bb in args.backbones.split(","):
        bb = bb.strip()
        if not bb:
            continue
        info = train_backbone(bb, args, env)
        runs.append(info)
        main_infos.append(info)
        if inc_score is not None:
            gates[info["backbone"]] = run_hillclimb(args.pool, inc_score, info["score"], info["scorer"], inc_scorer,
                                                    out_dir / "hillclimb_ledger.jsonl", args.bootstrap, args.bench_n,
                                                    out_dir / f"gates_{info['backbone']}.log", env)
    if args.direct_xgb and inc_score is not None:
        import direct_xgb as dx
        xdir = out_dir / "direct_xgb"
        if not args.force and (xdir / "meta.json").exists() and (xdir / "score.json").exists():
            meta = json.load(open(xdir / "meta.json"))
            scorer = xdir / "score_records.py"
            if not scorer.exists():
                scorer = write_scorer_module(xdir)
            print(f"reusing direct_xgb run -> {xdir}", flush=True)
        else:
            meta = dx.train_direct_xgb(args.pool, inc_score, xdir, ART / "final_4m", ART / "calibration.json",
                                       canary_frac=args.canary_frac)
            scorer = write_scorer_module(xdir)
            try:
                sc = hillclimb.load_scorer(str(scorer))
                meta["gate4"] = hillclimb.verify_scorer(sc, rows, bench_n=args.latency_n)
                json.dump(meta, open(xdir / "meta.json", "w"), indent=1)
            except Exception as exc:
                print("direct_xgb gate4 self-check failed:", exc, flush=True)
        info = {"backbone": "direct_xgb", "run_dir": xdir, "meta": meta,
                "thresholds": json.load(open(xdir / "thresholds.json")),
                "calibration": json.load(open(xdir / "bundle" / "calibration.json")),
                "score": xdir / "score.json", "scorer": scorer}
        runs.append(info)
        gates["direct_xgb"] = run_hillclimb(args.pool, inc_score, info["score"], info["scorer"], inc_scorer,
                                            out_dir / "hillclimb_ledger.jsonl", args.bootstrap, args.bench_n,
                                            out_dir / "gates_direct_xgb.log", env)
    if args.distill and inc_score is not None and main_infos:
        import distill_v2
        teacher = max(main_infos, key=lambda r: (r["meta"].get("metrics") or {}).get("pr_auc", float("-inf")))
        ddir = out_dir / "distilled"
        if not args.force and (ddir / "meta.json").exists() and (ddir / "score.json").exists():
            meta = json.load(open(ddir / "meta.json"))
            scorer = ddir / "score_records.py"
            if not scorer.exists():
                scorer = write_scorer_module(ddir)
            print(f"reusing distilled run -> {ddir}", flush=True)
        else:
            meta = distill_v2.train_distilled(teacher["run_dir"], args.pool, inc_score, ddir, ART / "final_4m", ART / "calibration.json")
            scorer = write_scorer_module(ddir)
            try:
                sc = hillclimb.load_scorer(str(scorer))
                meta["gate4"] = hillclimb.verify_scorer(sc, rows, bench_n=args.latency_n)
                json.dump(meta, open(ddir / "meta.json", "w"), indent=1)
            except Exception as exc:
                print("distilled gate4 self-check failed:", exc, flush=True)
        info = {"backbone": "distilled", "run_dir": ddir, "meta": meta,
                "thresholds": json.load(open(ddir / "thresholds.json")),
                "calibration": json.load(open(ddir / "bundle" / "calibration.json")),
                "score": ddir / "score.json", "scorer": scorer}
        runs.append(info)
        gates["distilled"] = run_hillclimb(args.pool, inc_score, info["score"], info["scorer"], inc_scorer,
                                           out_dir / "hillclimb_ledger.jsonl", args.bootstrap, args.bench_n,
                                           out_dir / "gates_distilled.log", env)
    for bb in [b.strip() for b in args.ablation_backbones.split(",") if b.strip()]:
        name = f"{bb}_no_stageA"
        info = train_backbone(bb, args, env, out_name=name, use_skipped=False)
        runs.append(info)
        if inc_score is not None:
            gates[name] = run_hillclimb(args.pool, inc_score, info["score"], info["scorer"], inc_scorer,
                                        out_dir / "hillclimb_ledger.jsonl", args.bootstrap, args.bench_n,
                                        out_dir / f"gates_{name}.log", env)
    write_report(report_path, args, leak_sources, inc_score, runs, gates, inc_metrics)
    if args.prune_folds:
        winner = pick_winner(runs, gates)
        keep = [winner["run_dir"]] if winner is not None else []
        cleanup = prune_fold_checkpoints(out_dir, keep_dirs=keep)
        if cleanup["removed_files"]:
            print(f"pruned {cleanup['removed_files']} fold checkpoints ({cleanup['bytes_freed'] / (1024 ** 3):.2f} GiB)", flush=True)
        with open(report_path, "a") as fh:
            fh.write(f"\n- fold cleanup: removed {cleanup['removed_files']} fold*.pt files ({cleanup['bytes_freed'] / (1024 ** 3):.2f} GiB); kept: {cleanup['kept_dirs'] or 'none'}\n")
    print(f"report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
