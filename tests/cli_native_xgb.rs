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
    let (code, out) = run(&dir, &["--check", "tests/test_add.py", "--model-bundle", bundle.to_str().unwrap()]);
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
        vec!["--update-baseline", "--allow-new"],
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
fn check_model_bundle_with_verify_runs_without_model_server() {
    let dir = fixture("verify");
    let bundle = write_bundle(&dir, "bundle.json", tree_leaf(1.0), "null", "0.5", "{}");
    let (code, out) = run(&dir, &["--check", "tests/test_add.py", "--model-bundle", bundle.to_str().unwrap(), "--verify", "--verify-timeout", "5", "--verify-max-mutants", "1"]);
    assert_ne!(code, 2, "{}", out);
    assert!(!out.contains("ERROR"), "{}", out);
}
