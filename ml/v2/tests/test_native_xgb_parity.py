"""Parity: pure-Rust native_xgb scorer vs Python serve_endpoint v2_direct_xgb on 60 real records."""
import json, os, re, subprocess, sys, tempfile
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
    return Path(os.environ.get("TEST_AUDIT_WORK_DIR", Path(tempfile.gettempdir()) / "test-audit-work")) / "native_xgb_v21_test.json"


def shap_bundle_path():
    env = os.environ.get("TEST_NATIVE_BUNDLE")
    if env:
        return Path(env)
    return Path(os.environ.get("TEST_AUDIT_WORK_DIR", Path(tempfile.gettempdir()) / "test-audit-work")) / "native_xgb_v21_shap_test.json"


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
    raw_offsets = cal.get("per_language_offsets") or {}
    offsets = np.array([float(raw_offsets.get(r.get("language", ""), 0.0)) for r in recs], dtype=float) if raw_offsets else None
    per = []
    for m, c in zip(models, cals):
        margins = m.predict(X, output_margin=True)
        per.append(SE.apply_calibrator(c, margins, offsets))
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


def base_v2_record(language="python", test_id="test_value", **over):
    rec = {
        "file_path": "pkg/tests/test_sample.py",
        "test_id": test_id,
        "language": language,
        "test_code_normalized": "def test_value():\n    assert compute(1) == 2",
        "inlined_helpers": [],
        "resolved_sut": [{"path": "pkg/mod.py", "symbol": "compute", "code": "def compute(x): return x + 1"}],
        "resolved_sut_callees": [],
        "static_signals": {"assertions": 1, "mock_setups": 0, "mock_verifies": 0, "cannot_fail": False, "rules": []},
        "taint_signals": {
            "mock_passthrough_assert_count": 1, "mock_passthrough_ratio": 0.25,
            "sut_branch_count": 3, "test_distinct_sut_calls": 1, "mock_targets_resolved_sut": True,
        },
        "schema_version": 2,
    }
    rec.update(over)
    return rec


def mutate_v22_taint(recs):
    for idx, rec in enumerate(recs):
        taint = dict(rec.get("taint_signals") or {})
        taint["wildcard_mock_verify_count"] = idx % 3
        taint["sut_stateful_observer_assert_count"] = (idx // 2) % 4
        taint["guarded_or_unawaited_assert_count"] = idx % 5
        taint["delegated_helper_assert_count"] = (idx + 1) % 3
        taint["read_mock_verify_count"] = (idx * 2) % 4
        taint["reflection_metadata_only"] = idx % 2 == 0
        taint["constructor_getter_tautology"] = idx % 4 == 0
        rec["taint_signals"] = taint
    return recs


def make_v22_bundle(tmp_path, recs, offsets):
    import serve_endpoint as SE
    from xgboost import XGBClassifier

    names = list(SE.V22_CLEAN_FEATURE_NAMES)
    assert len(names) == 43
    bdir = tmp_path / "v22_bundle"
    (bdir / "models").mkdir(parents=True)
    X = np.array([[SE.v2_feature_dict(r)[n] for n in names] for r in recs], dtype=np.float32)
    y = np.array([1 if (r["taint_signals"]["reflection_metadata_only"] or r["taint_signals"]["wildcard_mock_verify_count"] >= 1) else 0
                  for r in recs], dtype=int)
    if len(set(y.tolist())) < 2:
        y[0] = 1 - y[0]
    cals = []
    for k in range(2):
        clf = XGBClassifier(n_estimators=4, max_depth=2, learning_rate=0.3, random_state=k, eval_metric="logloss")
        clf.fit(X, y)
        clf.save_model(str(bdir / "models" / f"model{k}.ubj"))
        cals.append({"kind": "platt", "coef": 0.8 + 0.1 * k, "intercept": -0.15})
    meta = {
        "schema_version": 2, "bundle_type": "v2_direct_xgb", "feature_set": "v22_clean",
        "feature_names": names, "models_dir": "models", "model_glob": "model*.ubj",
    }
    cal = {
        "calibrators": cals, "tau_block": None, "tau_audit": 0.5,
        "per_language_offsets": offsets,
    }
    (bdir / "meta.json").write_text(json.dumps(meta))
    (bdir / "calibration.json").write_text(json.dumps(cal))
    return bdir


def test_v22_clean_export_and_parity_with_offsets(tmp_path):
    pool = pool_path()
    if not pool.is_file():
        pytest_skip(f"train pool missing: {pool}")
    sampled = sample_records(pool)
    recs = []
    for lang in LANGS:
        assert len(sampled[lang]) == PER_LANG, f"missing {lang} records"
        recs.extend(sampled[lang])
    mutate_v22_taint(recs)
    offsets = {"python": 0.7, "csharp": -0.5, "typescript": 0.35, "rust": -0.25}
    bdir = make_v22_bundle(tmp_path, recs, offsets)
    bundle_path = tmp_path / "native_v22.json"
    tau_file = tmp_path / "empty_tau.json"
    tau_file.write_text("{}")
    exporter = str(REPO / "ml/v2/export_native_bundle.py")
    subprocess.run([sys.executable, exporter, "--bundle-dir", str(bdir),
                    "--tau-by-lang", str(tau_file), "--out", str(bundle_path)],
                   check=True, capture_output=True, text=True)
    exported = json.loads(bundle_path.read_text())
    assert len(exported["feature_names"]) == 43
    assert exported["per_language_offsets"] == offsets
    override_path = tmp_path / "offsets.json"
    override_offsets = {"python": -0.3, "csharp": 0.6}
    override_path.write_text(json.dumps({"per_language_offsets": override_offsets}))
    out_override = tmp_path / "native_v22_override.json"
    subprocess.run([sys.executable, exporter, "--bundle-dir", str(bdir),
                    "--per-lang-offsets", str(override_path), "--out", str(out_override)],
                   check=True, capture_output=True, text=True)
    assert json.loads(out_override.read_text())["per_language_offsets"] == override_offsets

    parity_recs = []
    for li in range(len(LANGS)):
        parity_recs.extend(recs[li * PER_LANG: li * PER_LANG + 3])
    input_path = tmp_path / "v22_records.jsonl"
    with open(input_path, "w", encoding="utf-8") as fh:
        for r in parity_recs:
            fh.write(json.dumps(r) + "\n")
    ref_probs, ref_tiers, _, names = python_scores(parity_recs, bdir, tau_file)
    assert len(names) == 43
    output = run_rust_test("native_xgb::tests::parity_from_env", bundle_path, input_path)
    scores = parse_tagged(output, "SCORE")
    assert len(scores) == len(parity_recs), f"expected {len(parity_recs)} scores, got {len(scores)}\n{output}"
    max_diff = 0.0
    for i, (s, ref) in enumerate(zip(scores, ref_probs)):
        d = abs(float(s["score"]) - ref)
        max_diff = max(max_diff, d)
        assert s["tier"] == ref_tiers[i], f"tier mismatch at {i}: {s['tier']} != {ref_tiers[i]}"
    print(f"V22 PARITY n={len(parity_recs)} max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-6, f"v22 parity max_abs_diff {max_diff} >= 1e-6"


def test_serve_endpoint_v22_offsets_and_tau_by_language(tmp_path):
    import serve_endpoint as SE
    from xgboost import XGBClassifier

    rng = np.random.default_rng(7)
    names = list(SE.V22_CLEAN_FEATURE_NAMES)
    X = rng.normal(size=(30, len(names))).astype(np.float32)
    y = (rng.random(30) < 0.4).astype(int)
    clf = XGBClassifier(n_estimators=2, max_depth=2, random_state=1, eval_metric="logloss").fit(X, y)
    bdir = tmp_path / "v2xgb"
    bdir.mkdir()
    clf.save_model(str(bdir / "model.ubj"))
    offsets = {"python": 0.6, "csharp": -0.4, "typescript": 0.2}
    tau_by_lang = {
        "python": {"tau_block": 1.0, "tau_audit": None},
        "csharp": {"tau_block": 1.0, "tau_audit": 1.0},
        "typescript": {"tau_block": None, "tau_audit": None},
    }
    (bdir / "meta.json").write_text(json.dumps({
        "schema_version": 2, "model": "v22_xgb", "bundle_type": "v2_xgb", "feature_names": names}))
    cal = {
        "platt_coef": 0.9, "platt_intercept": -0.1, "tau_block": 0.0, "tau_audit": 0.0,
        "per_language_offsets": offsets, "tau_by_language": tau_by_lang,
    }
    (bdir / "calibration.json").write_text(json.dumps(cal))
    scorer = SE.Model(bdir, bdir / "calibration.json")
    recs = [base_v2_record(lang, test_id=f"test_{lang}") for lang in ("python", "csharp", "typescript", "rust")]
    out = scorer.score(recs)
    assert [row["tier"] for row in out] == ["audit", "ok", "block", "block"]
    for rec, row in zip(recs, out):
        Xv = np.array([SE.v2_vector(rec, scorer.feature_names)], dtype=np.float32)
        margin = scorer.xgb.predict(Xv, output_margin=True)
        expected = float(SE.apply_calibrator(cal, margin, np.array([offsets.get(rec["language"], 0.0)]))[0])
        assert abs(row["defect_probability"] - expected) < 1e-9
        base = float(SE.apply_calibrator(cal, margin)[0])
        assert abs(row["defect_probability"] - base) > 1e-3 if rec["language"] in offsets else True


def test_v2_cascade_fixed_tau_route_determinism(tmp_path):
    import serve_endpoint as SE
    import torch

    names = list(SE.V22_CLEAN_FEATURE_NAMES)
    recs = [
        base_v2_record(
            lang, test_id=f"test_{lang}_{i}",
            static_signals={"assertions": i + 1, "mock_setups": i, "mock_verifies": i % 2,
                            "cannot_fail": False, "rules": []},
            taint_signals={"mock_passthrough_assert_count": i, "mock_passthrough_ratio": 0.1 * i,
                           "sut_branch_count": i + 1, "test_distinct_sut_calls": i,
                           "mock_targets_resolved_sut": i % 2 == 0},
        )
        for i, lang in enumerate(("python", "csharp", "typescript"))
    ]
    from xgboost import XGBClassifier
    rng = np.random.default_rng(11)
    X = rng.normal(size=(40, len(names))).astype(np.float32)
    y = (rng.random(40) < 0.5).astype(int)
    stage1_clf = XGBClassifier(n_estimators=4, max_depth=2, random_state=2, eval_metric="logloss").fit(X, y)
    cascade_root = tmp_path / "cascade"
    stage1_root = cascade_root / "stage1"
    (stage1_root / "models").mkdir(parents=True)
    stage1_clf.save_model(str(stage1_root / "models/model0.ubj"))
    (stage1_root / "meta.json").write_text(json.dumps({
        "schema_version": 2, "model": "stage1", "bundle_type": "v2_direct_xgb",
        "feature_names": names, "include_logit_p4": False, "models_dir": "models", "model_glob": "model*.ubj"}))
    (stage1_root / "calibration.json").write_text(json.dumps({
        "calibrators": [{"kind": "platt", "coef": 1.1, "intercept": -0.2}],
        "tau_block": None, "tau_audit": 0.5}))
    stage1 = SE.Model(stage1_root, stage1_root / "calibration.json")
    p1 = [row["defect_probability"] for row in stage1.score(recs)]
    assert max(p1) - min(p1) > 1e-4, p1
    tau_mid = (max(p1) + min(p1)) / 2.0

    class FakeTokenizer:
        pad_token_id = 0

        def __call__(self, text, text_pair=None, add_special_tokens=True, truncation=True, max_length=2048, **kwargs):
            def enc(t):
                return [1] + [min(90, 1 + (ord(c) % 50)) for c in str(t)[:max(0, max_length - 3)]] + [2]
            if text_pair is None:
                ids = enc(text)
            else:
                ids = enc(text) + enc(text_pair)
                if truncation:
                    ids = ids[:max_length]
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    seen = []

    class CountingCross(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            seen.append(int(input_ids.shape[0]))
            mask = attention_mask.float() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.float32)
            mean = (input_ids.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
            return (mean - 45.0) * self.scale

    class FakeFusion:
        def __init__(self, alpha):
            self.alpha = alpha

        def predict_proba(self, X):
            z = X[:, 0]
            rest = X[:, 1:].mean(1)
            p = 1.0 / (1.0 + np.exp(-(self.alpha * z + 0.1 * rest)))
            return np.stack([1.0 - p, p], axis=1)

    cross = {
        "tok": FakeTokenizer(), "pad": 0, "models": [CountingCross(0.05), CountingCross(0.07)],
        "fusion": [FakeFusion(0.5), FakeFusion(0.3)], "max_len": 2048, "device": "cpu",
    }
    (cascade_root / "meta.json").write_text(json.dumps({
        "schema_version": 2, "model": "cascade_test", "feature_names": names,
        "stage1_dir": "stage1", "tau_route": tau_mid}))
    cascade_cal = {
        "calibrators": [{"kind": "platt", "coef": 1.1, "intercept": -0.2},
                         {"kind": "platt", "coef": 0.8, "intercept": 0.1}],
        "tau_block": None, "tau_audit": 0.7,
        "per_language_offsets": {"python": 0.2, "csharp": -0.3, "typescript": 0.1},
    }
    (cascade_root / "calibration.json").write_text(json.dumps(cascade_cal))
    scorer = SE.Model(cascade_root, cascade_root / "calibration.json", cross_loader=lambda m, b: cross)
    assert scorer.bundle_type == "v2_cascade"
    out_batch = scorer.score(recs)
    routed = [i for i, p in enumerate(p1) if p >= tau_mid]
    unrouted = [i for i, p in enumerate(p1) if p < tau_mid]
    assert routed and unrouted, p1
    assert sum(seen) == len(routed) * len(cross["models"]), (seen, routed)
    for i in unrouted:
        assert abs(out_batch[i]["defect_probability"] - p1[i]) < 1e-12
    pairs = [SE.pair_texts_v2(recs[i]) for i in routed]
    z = SE._v2_cross_margins(cross, pairs)
    Xr = np.array([SE.v2_vector(recs[i], scorer.feature_names) for i in routed], dtype=np.float32)
    offs = np.array([scorer.per_language_offsets.get(recs[i]["language"], 0.0) for i in routed], dtype=float)
    per_fold = []
    for k in range(len(cross["fusion"])):
        Xk = np.hstack([z[k][:, None].astype(np.float32), Xr])
        p_raw = np.clip(cross["fusion"][k].predict_proba(Xk)[:, 1], 1e-6, 1.0 - 1e-6)
        margin = np.log(p_raw / (1.0 - p_raw)).astype(np.float32)
        per_fold.append(SE.apply_calibrator(cascade_cal["calibrators"][k], margin, offs))
    expected_routed = np.mean(per_fold, axis=0)
    for idx, expected in zip(routed, expected_routed):
        assert abs(out_batch[idx]["defect_probability"] - float(expected)) < 1e-6
    for i, rec in enumerate(recs):
        alone = scorer.score([rec])[0]["defect_probability"]
        assert abs(alone - out_batch[i]["defect_probability"]) < 1e-6, (i, alone, out_batch[i])
    seen.clear()
    scorer.tau_route = max(p1) + 0.5
    out_zero = scorer.score(recs)
    assert seen == [], seen
    for i, row in enumerate(out_zero):
        assert abs(row["defect_probability"] - p1[i]) < 1e-12
