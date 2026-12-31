"""Parity: pure-Rust native_xgb scorer vs Python serve_endpoint v2_direct_xgb on 60 real records."""
import json, os, re, subprocess, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ML = REPO / "ml"
sys.path.insert(0, str(ML))

LANGS = ["python", "csharp", "typescript", "rust"]
PER_LANG = 15
MAX_ABS_DIFF = 1e-4


def _root_from_venv():
    for base in (Path(sys.prefix), Path(sys.executable)):
        for p in [base, *base.parents]:
            if (p / ".scanner-validation" / "v3" / "mined_v2" / "v2_train_pool_v21.jsonl").is_file():
                return p
            if (p / "mined_v2" / "v2_train_pool_v21.jsonl").is_file():
                return p
    return None


def _mined_pool(root):
    if (root / "mined_v2" / "v2_train_pool_v21.jsonl").is_file():
        return root / "mined_v2" / "v2_train_pool_v21.jsonl"
    return root / ".scanner-validation" / "v3" / "mined_v2" / "v2_train_pool_v21.jsonl"


def pool_path():
    env = os.environ.get("TEST_NATIVE_POOL")
    if env:
        return Path(env)
    root = _root_from_venv()
    if root is None:
        raise RuntimeError("cannot locate train pool; set TEST_NATIVE_POOL")
    return _mined_pool(root)


def _m10_dir():
    env = os.environ.get("TEST_NATIVE_M10_DIR")
    if env:
        return Path(env)
    for base in (Path(sys.prefix), Path(sys.executable)):
        for p in [base, *base.parents]:
            for cand in (p / ".scanner-validation" / "v3" / "ml" / "v2" / "v2_pipeline_out" / "m10",
                         p / "ml" / "v2" / "v2_pipeline_out" / "m10",
                         p / "v2" / "v2_pipeline_out" / "m10"):
                if (cand / "direct_variants").is_dir():
                    return cand
    raise RuntimeError("cannot locate m10 output dir; set TEST_NATIVE_M10_DIR")


def bundle_dir():
    return _m10_dir() / "direct_variants/repo_balanced/bundle"


def tau_path():
    return _m10_dir() / "tau_block_by_language_direct.json"


def native_bundle_path():
    env = os.environ.get("TEST_NATIVE_BUNDLE")
    if env:
        return Path(env)
    return Path("/tmp/ta-scratch-mining/native_xgb_v21_test.json")


def shap_bundle_path():
    env = os.environ.get("TEST_NATIVE_BUNDLE")
    if env:
        return Path(env)
    return Path("/tmp/ta-scratch-mining/native_xgb_v21_shap_test.json")


def pytest_skip(msg):
    import pytest
    pytest.skip(msg)


def sample_records(pool, n_per_lang=PER_LANG):
    out = {lang: [] for lang in LANGS}
    limit = min(n_per_lang, PER_LANG)
    with open(pool, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            lang = row.get("language") or (row.get("record") or {}).get("language")
            if lang not in out or len(out[lang]) >= limit:
                if all(len(v) >= limit for v in out.values()):
                    break
                continue
            rec = row.get("record", row)
            out[lang].append(rec)
            if all(len(v) >= limit for v in out.values()):
                break
    return out


def threshold(v):
    if isinstance(v, dict):
        v = v.get("threshold")
    return None if v is None else float(v)


def tier_for(p, lang, global_tau_b, global_tau_a, by_lang):
    tb, ta = by_lang.get(lang, (None, None))
    if tb is None:
        tb = global_tau_b
    if ta is None:
        ta = global_tau_a
    if tb is not None and p >= tb:
        return "block"
    if ta is not None and p >= ta:
        return "audit"
    return "ok"


def python_scores(recs, bdir, tpath):
    import serve_endpoint as SE
    from xgboost import XGBClassifier
    meta = json.loads((bdir / "meta.json").read_text())
    cal = json.loads((bdir / "calibration.json").read_text())
    names = list(meta["feature_names"])
    models = []
    for p in sorted((bdir / meta.get("models_dir", "models")).glob(meta.get("model_glob", "model*.ubj"))):
        x = XGBClassifier()
        x.load_model(str(p))
        models.append(x)
    cals = cal["calibrators"]
    feats_list = [SE.v2_feature_dict(r) for r in recs]
    X = np.array([[float(fd[n]) for n in names] for fd in feats_list], dtype=np.float32)
    per = []
    for m, c in zip(models, cals):
        margins = m.predict(X, output_margin=True)
        per.append(SE.apply_calibrator(c, margins))
    probs = np.mean(per, axis=0)
    raw_tau = json.loads(tpath.read_text()) if tpath.is_file() else {}
    by_lang = {}
    for lang, entry in raw_tau.items():
        if isinstance(entry, dict):
            by_lang[lang] = (threshold(entry.get("tau_block")), threshold(entry.get("tau_audit")))
    gb = threshold(cal.get("tau_block", meta.get("tau_block")))
    ga = threshold(cal.get("tau_audit", meta.get("tau_audit")))
    probs = [float(p) for p in probs]
    tiers = [tier_for(p, r.get("language", ""), gb, ga, by_lang) for p, r in zip(probs, recs)]
    return probs, tiers, feats_list, names


def run_rust_test(test_name, bundle, input_path, bench=None, release=False, env_extra=None):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CARGO_BUILD_JOBS"] = "4"
    env["TEST_NATIVE_BUNDLE"] = str(bundle)
    env["TEST_PARITY_INPUT"] = str(input_path)
    if bench is not None:
        env["TEST_PARITY_BENCH"] = str(bench)
    if env_extra:
        env.update(env_extra)
    cmd = ["cargo", "test"]
    if release:
        cmd.append("--release")
    cmd += ["--lib", test_name, "--", "--ignored", "--nocapture"]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=900,
    )
    if proc.returncode != 0:
        raise AssertionError(f"cargo test {test_name} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout + proc.stderr


def parse_tagged(output, tag):
    out = {}
    prefix = tag + " "
    for line in output.splitlines():
        idx = line.find(prefix)
        if idx < 0:
            continue
        payload = line[idx + len(prefix):].strip()
        try:
            out[len(out)] = json.loads(payload)
        except json.JSONDecodeError:
            pass
    return [out[k] for k in sorted(out)]


def test_native_xgb_parity(tmp_path):
    pool = pool_path()
    bdir = bundle_dir()
    npath = native_bundle_path()
    if not npath.is_file():
        pytest_skip(f"native bundle missing: {npath}")
    if not pool.is_file():
        pytest_skip(f"train pool missing: {pool}")
    sampled = sample_records(pool)
    recs = []
    for lang in LANGS:
        assert len(sampled[lang]) == PER_LANG, f"missing {lang} records"
        recs.extend(sampled[lang])
    input_path = tmp_path / "parity_records.jsonl"
    with open(input_path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    ref_probs, ref_tiers, feats, names = python_scores(recs, bdir, tau_path())
    output = run_rust_test("native_xgb::tests::parity_from_env", npath, input_path, bench=500)
    scores = parse_tagged(output, "SCORE")
    assert len(scores) == len(recs), f"expected {len(recs)} scores, got {len(scores)}\n{output}"
    per_lang = {lang: [] for lang in LANGS}
    tier_mismatch = 0
    for i, (r, s) in enumerate(zip(recs, scores)):
        d = abs(float(s["score"]) - ref_probs[i])
        per_lang[r["language"]].append(d)
        if s["tier"] != ref_tiers[i]:
            tier_mismatch += 1
    worst = 0.0
    for lang in LANGS:
        diffs = per_lang[lang]
        mx = max(diffs)
        worst = max(worst, mx)
        mean = sum(diffs) / len(diffs)
        print(f"PARITY {lang}: n={len(diffs)} max_abs_diff={mx:.3e} mean_abs_diff={mean:.3e}")
        assert mx < MAX_ABS_DIFF, f"{lang} max_abs_diff {mx} >= {MAX_ABS_DIFF}"
    print(f"PARITY overall: max_abs_diff={worst:.3e} tier_mismatches={tier_mismatch}")
    assert tier_mismatch == 0, f"{tier_mismatch} tier mismatches"
    bench = parse_tagged(output, "BENCH")
    assert bench, f"missing BENCH line\n{output}"
    b = bench[0]
    print(f"BENCH n={b['n']} ms={b['ms']:.3f} tests_per_s={b['tests_per_s']:.1f} ({b['ms']/b['n']:.3f} ms/test)")
    assert b["tests_per_s"] > 0


def python_shap(recs, bdir):
    import serve_endpoint as SE
    from xgboost import DMatrix, XGBClassifier
    meta = json.loads((bdir / "meta.json").read_text())
    names = list(meta["feature_names"])
    feats_list = [SE.v2_feature_dict(r) for r in recs]
    X = np.array([[float(fd[n]) for n in names] for fd in feats_list], dtype=np.float32)
    models = []
    for p in sorted((bdir / meta.get("models_dir", "models")).glob(meta.get("model_glob", "model*.ubj"))):
        x = XGBClassifier()
        x.load_model(str(p))
        models.append(x)
    contribs = []
    margins = []
    dm = DMatrix(X)
    for m in models:
        b = m.get_booster()
        contribs.append(b.predict(dm, pred_contribs=True))
        margins.append(b.predict(dm, output_margin=True))
    return contribs, margins


def test_native_xgb_shap_parity(tmp_path):
    pool = pool_path()
    bdir = bundle_dir()
    npath = shap_bundle_path()
    if not npath.is_file():
        pytest_skip(f"shap native bundle missing: {npath}")
    if not pool.is_file():
        pytest_skip(f"train pool missing: {pool}")
    sampled = sample_records(pool)
    recs = []
    for lang in LANGS:
        assert len(sampled[lang]) == PER_LANG, f"missing {lang} records"
        recs.extend(sampled[lang])
    input_path = tmp_path / "shap_records.jsonl"
    with open(input_path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    ref_contribs, ref_margins = python_shap(recs, bdir)
    n_folds = len(ref_contribs)
    output = run_rust_test(
        "native_xgb::tests::shap_parity_from_env",
        npath,
        input_path,
        release=True,
        env_extra={"TEST_BENCH_ITERS": "500"},
    )
    shap_rows = parse_tagged(output, "SHAP")
    expected = len(recs) * n_folds
    assert len(shap_rows) == expected, f"expected {expected} SHAP rows, got {len(shap_rows)}\n{output[:4000]}"
    max_diff = 0.0
    max_eff = 0.0
    n_values = 0
    for row in shap_rows:
        i = int(row["i"])
        k = int(row["fold"])
        c = np.asarray(row["c"], dtype=np.float64)
        assert c.shape == (37,), f"bad contribution shape at i={i} k={k}: {c.shape}"
        diff = float(np.max(np.abs(c - ref_contribs[k][i])))
        eff = float(abs(float(c[:36].sum()) + float(c[36]) - float(ref_margins[k][i])))
        max_diff = max(max_diff, diff)
        max_eff = max(max_eff, eff)
        n_values += 37
    print(
        f"SHAP PARITY overall: records={len(recs)} folds={n_folds} values={n_values} "
        f"max_abs_diff={max_diff:.3e} max_efficiency_error={max_eff:.3e}"
    )
    assert max_diff < MAX_ABS_DIFF, f"max TreeSHAP diff {max_diff} >= {MAX_ABS_DIFF}"
    assert max_eff < 1e-5, f"max efficiency error {max_eff} >= 1e-5"
    bench = parse_tagged(output, "SHAP_BENCH")
    assert bench, f"missing SHAP_BENCH line\n{output}"
    b = bench[0]
    print(
        f"SHAP BENCH release CPU: n={b['n']} ms={b['ms']:.3f} "
        f"tests_per_s={b['tests_per_s']:.1f} ({b['ms_per_test']:.4f} ms/test)"
    )
    assert b["tests_per_s"] > 0
    reasons = parse_tagged(output, "REASONS")
    assert reasons, f"missing REASONS lines\n{output}"
    for r in sorted(reasons, key=lambda x: float(x["probability"]), reverse=True)[:3]:
        print(f"REASONS sample i={r['i']} p={float(r['probability']):.4f}: {r['reasons']}")
