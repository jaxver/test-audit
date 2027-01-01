use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_test-audit");

fn fixture(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("test-audit-native-{}-{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("tests")).unwrap();
    fs::write(dir.join("tests/test_add.py"), "def test_add():\n    assert add(1, 2) == 3\n").unwrap();
    fs::write(dir.join(".test-audit-baseline.json"), "{\"files\":{}}\n").unwrap();
    dir
}

fn tree_leaf(value: f64) -> &'static str {
    Box::leak(format!(
        "{{\"left_children\":[-1],\"right_children\":[-1],\"split_indices\":[0],\"split_conditions\":[{}],\"default_left\":[0]}}",
        value
    ).into_boxed_str())
}

fn write_bundle(dir: &Path, name: &str, tree: &str, tau_block: &str, tau_audit: &str, tau_by_lang: &str) -> PathBuf {
    let names = [
        "base_assertions", "base_mock_setups", "base_mock_verifies", "base_cannot_fail",
        "or_assert_strong", "or_assert_weak", "or_assert_value", "or_raises",
        "or_raises_unchecked", "or_always_true", "or_try_swallow", "or_strong_ratio",
        "or_weak_ratio", "or_raises_ratio", "or_sut_calls_unasserted_ratio", "or_n_stmts",
        "al_has_helpers", "al_has_sut_code", "al_sut_symbol_ratio", "al_mock_targets_sut",
        "al_mock_targets_ratio", "al_assert_mentions_sut", "al_assert_mentions_ratio",
        "al_ident_jaccard", "al_ident_overlap", "taint_mock_passthrough_count",
        "taint_mock_passthrough_ratio", "taint_untouched_literal_count", "taint_sut_ret_value_count",
        "taint_sut_ret_smoke_count", "taint_mock_targets_resolved_sut",
        "taint_mock_verify_only_oracle", "taint_sut_return_arity_vs_asserted",
        "clean_ret_value_per_sut_branch", "clean_asserts_per_sut_line", "clean_test_to_sut_ratio",
    ];
    let names_json = names.iter().map(|n| format!("\"{}\"", n)).collect::<Vec<_>>().join(",");
    let body = format!(
        "{{\"schema_version\":2,\"feature_names\":[{}],\"calibrators\":[{{\"kind\":\"platt\",\"coef\":1.0,\"intercept\":0.0}}],\
         \"tau_block\":{},\"tau_audit\":{},\"tau_by_language\":{},\
         \"models\":[{{\"base_score\":0.5,\"trees\":[{}]}}]}}",
        names_json, tau_block, tau_audit, tau_by_lang, tree
    );
    let path = dir.join(name);
    fs::write(&path, body).unwrap();
    path
}

const SPLIT_TREE: &str = r#"{"left_children":[1,-1,3,-1,-1],"right_children":[2,-1,4,-1,-1],"split_indices":[0,0,1,0,0],"split_conditions":[0.5,0.0,0.5,0.5,2.0],"default_left":[0,0,0,0,0],"base_weights":[0.0,0.0,0.0,0.0,0.0],"sum_hessian":[4.0,2.0,2.0,1.0,1.0]}"#;

fn write_split_bundle(dir: &Path, name: &str, tau_block: &str, tau_audit: &str, tau_by_lang: &str) -> PathBuf {
    let names = [
        "base_assertions", "base_mock_setups", "base_mock_verifies", "base_cannot_fail",
        "or_assert_strong", "or_assert_weak", "or_assert_value", "or_raises",
        "or_raises_unchecked", "or_always_true", "or_try_swallow", "or_strong_ratio",
        "or_weak_ratio", "or_raises_ratio", "or_sut_calls_unasserted_ratio", "or_n_stmts",
        "al_has_helpers", "al_has_sut_code", "al_sut_symbol_ratio", "al_mock_targets_sut",
        "al_mock_targets_ratio", "al_assert_mentions_sut", "al_assert_mentions_ratio",
        "al_ident_jaccard", "al_ident_overlap", "taint_mock_passthrough_count",
        "taint_mock_passthrough_ratio", "taint_untouched_literal_count", "taint_sut_ret_value_count",
        "taint_sut_ret_smoke_count", "taint_mock_targets_resolved_sut",
        "taint_mock_verify_only_oracle", "taint_sut_return_arity_vs_asserted",
        "clean_ret_value_per_sut_branch", "clean_asserts_per_sut_line", "clean_test_to_sut_ratio",
    ];
    let names_json = names.iter().map(|n| format!("\"{}\"", n)).collect::<Vec<_>>().join(",");
    let body = format!(
        "{{\"schema_version\":2,\"feature_names\":[{}],\"calibrators\":[{{\"kind\":\"platt\",\"coef\":1.0,\"intercept\":0.0}}],\"tau_block\":{},\"tau_audit\":{},\"tau_by_language\":{},\"models\":[{{\"base_score\":0.3,\"trees\":[{}]}}]}}",
        names_json, tau_block, tau_audit, tau_by_lang, SPLIT_TREE
    );
    let path = dir.join(name);
    fs::write(&path, body).unwrap();
    path
}

fn reasons_fixture(name: &str) -> PathBuf {
    let dir = fixture(name);
    fs::write(dir.join("tests/test_ok.py"), "def test_ok():\n    assert add(1, 2) == 3\n").unwrap();
    fs::write(
        dir.join("tests/test_flagged.py"),
        "from unittest.mock import Mock\n\ndef test_flagged():\n    m = Mock()\n    assert add(m, 2) == 3\n",
    )
    .unwrap();
    dir
}

fn run(dir: &Path, args: &[&str]) -> (i32, String) {
    let out = Command::new(BIN)
        .current_dir(dir)
        .arg("--root")
        .arg(dir.to_str().unwrap())
        .args(args)
        .output()
        .unwrap();
    (out.status.code().unwrap(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

#[test]
fn check_model_bundle_audit_exits_zero_and_warns() {
    let dir = fixture("audit");
    let bundle = write_bundle(&dir, "bundle.json", tree_leaf(1.0), "null", "0.5", "{}");
    // Suppressed by default under --check unless --show-unverified-audit is passed.
    let (code0, out0) = run(&dir, &["--check", "tests/test_add.py", "--model-bundle", bundle.to_str().unwrap()]);
    assert_eq!(code0, 0, "{}", out0);
    assert!(!out0.contains("WARN tests/test_add.py test_add [model-audit]"), "{}", out0);
    assert!(out0.contains("0 model audit warning(s)"), "{}", out0);

    let (code, out) = run(&dir, &["--check", "tests/test_add.py", "--model-bundle", bundle.to_str().unwrap(), "--show-unverified-audit"]);
    assert_eq!(code, 0, "{}", out);
    assert!(out.contains("WARN tests/test_add.py test_add [model-audit] probability 0.731"), "{}", out);
    assert!(out.contains("1 model audit warning(s)"), "{}", out);
}

#[test]
fn check_model_bundle_block_tier_fails_via_language_threshold() {
    let dir = fixture("block");
    let bundle = write_bundle(&dir, "bundle.json", tree_leaf(1.0), "null", "0.5", "{\"python\":{\"tau_block\":0.7,\"tau_audit\":0.5}}");
    let (code, out) = run(&dir, &["--check", "tests/test_add.py", "--model-bundle", bundle.to_str().unwrap()]);
    assert_eq!(code, 1, "{}", out);
    assert!(out.contains("FAIL") && out.contains("model tier block"), "{}", out);
}

#[test]
fn report_json_model_bundle_emits_model_defect() {
    let dir = fixture("report");
    let bundle = write_bundle(&dir, "bundle.json", tree_leaf(1.0), "null", "0.5", "{}");
    let (code, out) = run(&dir, &["--json", "tests/test_add.py", "--model-bundle", bundle.to_str().unwrap()]);
    assert_eq!(code, 0, "{}", out);
    assert!(out.contains("\"rule\": \"model-defect\""), "{}", out);
    assert!(out.contains("\"category\": \"model-audit\""), "{}", out);
    assert!(out.contains("\"test\": \"test_add\""), "{}", out);
}

#[test]
fn model_bundle_missing_file_is_rejected() {
    let dir = fixture("missing");
    let (code, out) = run(&dir, &["--check", "tests/test_add.py", "--model-bundle", "/nonexistent/bundle.json"]);
    assert_eq!(code, 2, "{}", out);
    assert!(out.contains("--model-bundle file not found"), "{}", out);
}

#[test]
fn model_bundle_is_mutually_exclusive() {
    let dir = fixture("exclusive");
    let bundle = write_bundle(&dir, "bundle.json", tree_leaf(1.0), "null", "0.5", "{}");
    let bp = bundle.to_str().unwrap();
    let cases: Vec<Vec<&str>> = vec![
        vec!["--model-endpoint", "http://127.0.0.1:1/v1/score"],
        vec!["--dump-pairs"],
    ];
    for extra in cases {
        let mut args: Vec<&str> = vec!["--model-bundle", bp];
        args.extend(extra);
        let (code, out) = run(&dir, &args);
        assert_eq!(code, 2, "args {:?}: {}", args, out);
        assert!(out.contains("--model-bundle cannot be combined with"), "args {:?}: {}", args, out);
    }
}

#[test]
fn check_model_bundle_audit_includes_reasons() {
    let dir = reasons_fixture("reasons_check");
    let bundle = write_split_bundle(&dir, "bundle.json", "null", "0.5", "{}");
    let (code, out) = run(
        &dir,
        &["--check", "tests/test_ok.py", "tests/test_flagged.py", "--model-bundle", bundle.to_str().unwrap(), "--show-unverified-audit"],
    );
    assert_eq!(code, 0, "{}", out);
    assert!(
        out.contains("WARN tests/test_flagged.py test_flagged [model-audit] probability 0.760 model-audit | reasons: "),
        "{}",
        out
    );
    assert!(out.contains(" (+"), "{}", out);
}

#[test]
fn report_json_model_bundle_emits_reasons_and_omits_on_static() {
    let dir = reasons_fixture("reasons_json");
    fs::write(dir.join("tests/test_static.py"), "def test_static():\n    assert True\n").unwrap();
    let bundle = write_split_bundle(&dir, "bundle.json", "null", "0.5", "{}");
    let out = Command::new(BIN)
        .current_dir(&dir)
        .arg("--root")
        .arg(dir.to_str().unwrap())
        .args([
            "--json",
            "tests/test_ok.py",
            "tests/test_flagged.py",
            "tests/test_static.py",
            "--model-bundle",
            bundle.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let rows: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json");
    let rows = rows.as_array().unwrap();
    let flagged = rows.iter().find(|r| r["test"] == "test_flagged").expect("flagged row");
    assert_eq!(flagged["rule"], "model-defect");
    let reasons = flagged["reasons"].as_array().expect("reasons array");
    assert!(!reasons.is_empty());
    assert!(reasons[0].get("feature").and_then(|v| v.as_str()).is_some());
    assert!(reasons[0].get("label").and_then(|v| v.as_str()).is_some());
    assert!(reasons[0].get("contribution").and_then(|v| v.as_f64()).is_some());
    let static_row = rows.iter().find(|r| r["test"] == "test_static").expect("static row");
    assert_ne!(static_row["rule"], "model-defect");
    assert!(static_row.get("reasons").is_none());
}

#[test]
fn explain_populates_reasons_on_ok_rows() {
    let dir = reasons_fixture("explain");
    let bundle = write_split_bundle(&dir, "bundle.json", "null", "0.5", "{}");
    let out = Command::new(BIN)
        .current_dir(&dir)
        .arg("--root")
        .arg(dir.to_str().unwrap())
        .args(["--json", "--explain", "tests/test_ok.py", "--model-bundle", bundle.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let rows: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json");
    let row = rows
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["test"] == "test_ok")
        .expect("ok row");
    assert_eq!(row["rule"], "model-defect");
    assert_eq!(row["category"], "model-ok");
    let reasons = row["reasons"].as_array().expect("reasons array");
    assert!(!reasons.is_empty());
    assert!(reasons[0]["contribution"].as_f64().unwrap() > 0.0);
}

#[test]
fn update_baseline_with_model_writes_model_findings_and_check_passes() {
    let dir = reasons_fixture("ratchet_init");
    let bundle = write_split_bundle(&dir, "bundle.json", "null", "0.5", "{}");
    let bp = bundle.to_str().unwrap();
    let (code, out) = run(&dir, &["--update-baseline", "--model-bundle", bp, "--allow-new"]);
    assert_eq!(code, 0, "{}", out);
    let baseline = fs::read_to_string(dir.join(".test-audit-baseline.json")).unwrap();
    assert!(baseline.contains("\"model_findings\""), "{}", baseline);
    assert!(baseline.contains("tests/test_flagged.py::model-audit"), "{}", baseline);
    let (code, out) = run(&dir, &["--check", "--model-bundle", bp]);
    assert_eq!(code, 0, "{}", out);
    assert!(!out.contains("FAIL"), "{}", out);
}

#[test]
fn baselined_model_block_is_accepted_by_check() {
    let dir = reasons_fixture("ratchet_block");
    let bundle = write_split_bundle(&dir, "bundle.json", "0.7", "0.5", "{}");
    let bp = bundle.to_str().unwrap();
    let (code, out) = run(&dir, &["--update-baseline", "--model-bundle", bp, "--allow-new"]);
    assert_eq!(code, 0, "{}", out);
    let baseline = fs::read_to_string(dir.join(".test-audit-baseline.json")).unwrap();
    assert!(baseline.contains("tests/test_flagged.py::model-block"), "{}", baseline);
    let (code, out) = run(&dir, &["--check", "--model-bundle", bp]);
    assert_eq!(code, 0, "{}", out);
    assert!(!out.contains("FAIL"), "{}", out);
}

#[test]
fn net_new_model_audit_fails_check_and_blocks_baseline_raise() {
    let dir = reasons_fixture("ratchet_netnew");
    let bundle = write_split_bundle(&dir, "bundle.json", "null", "0.5", "{}");
    let bp = bundle.to_str().unwrap();
    let (code, out) = run(&dir, &["--update-baseline", "--model-bundle", bp, "--allow-new"]);
    assert_eq!(code, 0, "{}", out);
    fs::write(
        dir.join("tests/test_flagged2.py"),
        "from unittest.mock import Mock\n\ndef test_flagged2():\n    m = Mock()\n    assert add(m, 2) == 3\n",
    )
    .unwrap();
    // Default --check suppresses unverified model-audit from exit-code gating.
    let (code0, out0) = run(&dir, &["--check", "--model-bundle", bp]);
    assert_eq!(code0, 0, "{}", out0);
    // Opting in with --show-unverified-audit enforces baseline ratchet on model-audit.
    let (code, out) = run(&dir, &["--check", "--model-bundle", bp, "--show-unverified-audit"]);
    assert_eq!(code, 1, "{}", out);
    assert!(out.contains("FAIL") && out.contains("net-new"), "{}", out);
    let (code, out) = run(&dir, &["--update-baseline", "--model-bundle", bp]);
    assert_eq!(code, 2, "{}", out);
    assert!(out.contains("refusing to raise"), "{}", out);
}

#[test]
fn fixed_model_finding_fails_lock_gain_and_shrinks_baseline() {
    let dir = reasons_fixture("ratchet_shrink");
    let bundle = write_split_bundle(&dir, "bundle.json", "null", "0.5", "{}");
    let bp = bundle.to_str().unwrap();
    let (code, out) = run(&dir, &["--update-baseline", "--model-bundle", bp, "--allow-new"]);
    assert_eq!(code, 0, "{}", out);
    fs::write(dir.join("tests/test_flagged.py"), "def test_flagged():\n    assert add(1, 2) == 3\n").unwrap();
    let (code, out) = run(&dir, &["--check", "--model-bundle", bp, "--show-unverified-audit"]);
    assert_eq!(code, 1, "{}", out);
    assert!(out.contains("lock the gain in: rerun with --update-baseline"), "{}", out);
    let (code, out) = run(&dir, &["--update-baseline", "--model-bundle", bp]);
    assert_eq!(code, 0, "{}", out);
    let baseline = fs::read_to_string(dir.join(".test-audit-baseline.json")).unwrap();
    assert!(baseline.contains("\"model_findings\": {}"), "{}", baseline);
    let (code, out) = run(&dir, &["--check", "--model-bundle", bp]);
    assert_eq!(code, 0, "{}", out);
}

#[test]
fn check_model_bundle_with_verify_runs_without_model_server() {
    let dir = fixture("verify");
    let bundle = write_bundle(&dir, "bundle.json", tree_leaf(1.0), "null", "0.5", "{}");
    let (code, out) = run(&dir, &["--check", "tests/test_add.py", "--model-bundle", bundle.to_str().unwrap(), "--verify", "--verify-timeout", "5", "--verify-max-mutants", "1"]);
    assert_ne!(code, 2, "{}", out);
    assert!(!out.contains("ERROR"), "{}", out);
}

const V22_TREE: &str = r#"{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"split_indices":[41,0,0],"split_conditions":[0.5,0.2,1.2],"default_left":[0,0,0],"base_weights":[0.0,0.0,0.0],"sum_hessian":[4.0,2.0,2.0]}"#;

fn write_v22_bundle(dir: &Path, name: &str) -> PathBuf {
    let names = [
        "base_assertions", "base_mock_setups", "base_mock_verifies", "base_cannot_fail",
        "or_assert_strong", "or_assert_weak", "or_assert_value", "or_raises",
        "or_raises_unchecked", "or_always_true", "or_try_swallow", "or_strong_ratio",
        "or_weak_ratio", "or_raises_ratio", "or_sut_calls_unasserted_ratio", "or_n_stmts",
        "al_has_helpers", "al_has_sut_code", "al_sut_symbol_ratio", "al_mock_targets_sut",
        "al_mock_targets_ratio", "al_assert_mentions_sut", "al_assert_mentions_ratio",
        "al_ident_jaccard", "al_ident_overlap", "taint_mock_passthrough_count",
        "taint_mock_passthrough_ratio", "taint_untouched_literal_count", "taint_sut_ret_value_count",
        "taint_sut_ret_smoke_count", "taint_mock_targets_resolved_sut",
        "taint_mock_verify_only_oracle", "taint_sut_return_arity_vs_asserted",
        "clean_ret_value_per_sut_branch", "clean_asserts_per_sut_line", "clean_test_to_sut_ratio",
        "v22_wildcard_mock_verify", "v22_stateful_observer_assert", "v22_guarded_or_unawaited_assert",
        "v22_delegated_helper_assert", "v22_read_mock_verify", "v22_reflection_metadata_only",
        "v22_constructor_getter_tautology",
    ];
    let names_json = names.iter().map(|n| format!("\"{}\"", n)).collect::<Vec<_>>().join(",");
    let body = format!(
        "{{\"schema_version\":2,\"feature_names\":[{}],\"calibrators\":[{{\"kind\":\"platt\",\"coef\":1.5,\"intercept\":-0.2}}],\"tau_block\":0.95,\"tau_audit\":0.95,\"tau_by_language\":{{\"python\":{{\"tau_block\":0.85,\"tau_audit\":0.55}}}},\"per_language_offsets\":{{\"python\":0.4}},\"models\":[{{\"base_score\":0.5,\"trees\":[{}]}}]}}",
        names_json, V22_TREE
    );
    let path = dir.join(name);
    fs::write(&path, body).unwrap();
    path
}

#[test]
fn v22_bundle_offsets_and_language_tau_drive_cli_score_and_shap() {
    let dir = fixture("v22");
    fs::write(
        dir.join("tests/test_reflect.py"),
        "def test_reflect():\n    assert getattr(object(), \"present\", True)\n",
    )
    .unwrap();
    let bundle = write_v22_bundle(&dir, "v22_bundle.json");
    let bp = bundle.to_str().unwrap();
    let out = Command::new(BIN)
        .current_dir(&dir)
        .arg("--root")
        .arg(dir.to_str().unwrap())
        .args(["--json", "--explain", "tests/test_add.py", "tests/test_reflect.py", "--model-bundle", bp])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let rows: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json");
    let rows = rows.as_array().unwrap();
    let reflect = rows.iter().find(|r| r["test"] == "test_reflect").expect("reflect row");
    assert_eq!(reflect["category"], "model-block");
    let reasons = reflect["reasons"].as_array().expect("reasons array");
    let reason = reasons
        .iter()
        .find(|r| r["feature"] == "v22_reflection_metadata_only")
        .expect("v22 reflection reason");
    assert_eq!(reason["label"], "reflection_metadata_only");
    let contrib = reason["contribution"].as_f64().unwrap();
    assert!((contrib - 0.75).abs() < 1e-12, "{}", contrib);
    let add = rows.iter().find(|r| r["test"] == "test_add").expect("add row");
    assert_eq!(add["category"], "model-audit");
    let p_add = 1.0f64 / (1.0 + (-(1.5f64 * 0.2 - 0.2 + 0.4)).exp());
    let p_reflect = 1.0f64 / (1.0 + (-(1.5f64 * 1.2 - 0.2 + 0.4)).exp());
    let (code, text) = run(
        &dir,
        &["--check", "tests/test_add.py", "tests/test_reflect.py", "--model-bundle", bp, "--show-unverified-audit"],
    );
    assert_eq!(code, 1, "{}", text);
    assert!(text.contains(&format!("probability {:.3}", p_add)), "{}", text);
    assert!(text.contains(&format!("probability {:.3}", p_reflect)), "{}", text);
}

#[test]
fn model_bundle_auto_loads_packaged_bundle() {
    let dir = fixture("bundle_auto");
    fs::write(dir.join("calc.py"), "def add(a, b):\n    return a + b\n").unwrap();
    fs::write(
        dir.join("tests/test_calc.py"),
        "from calc import add\ndef test_add():\n    assert add(1, 2) == 3\n",
    )
    .unwrap();
    let out = Command::new(BIN)
        .current_dir(&dir)
        .arg("--root")
        .arg(dir.to_str().unwrap())
        .args(["--json", "--model-bundle", "auto", "tests/test_calc.py"])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let _parsed: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid json");
}
