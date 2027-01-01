use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_test-audit"))
}

fn temp_repo(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "test-audit-cli-no-assert-{}-{}",
        name,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_git(dir: &Path, args: &[&str]) {
    let status = Command::new("git")
        .current_dir(dir)
        .args(args)
        .env("GIT_AUTHOR_NAME", "test")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "test")
        .env("GIT_COMMITTER_EMAIL", "test@example.com")
        .status()
        .unwrap();
    assert!(status.success(), "git {:?} failed", args);
}

fn write_file(dir: &Path, rel: &str, content: &str) {
    let p = dir.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(p, content).unwrap();
}

fn write_audit_bundle(dir: &Path) -> PathBuf {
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
    let names_json = names
        .iter()
        .map(|s| format!("\"{s}\""))
        .collect::<Vec<_>>()
        .join(",");
    // Single-leaf model scoring ~0.80 -> model-audit (below tau_block 1.01, above tau_audit 0.50).
    let leaf = "{\"left_children\":[-1],\"right_children\":[-1],\"split_indices\":[0],\"split_conditions\":[1.4],\"default_left\":[0]}";
    let tau_by_lang = "{\"python\":{\"tau_block\":1.01,\"tau_audit\":0.5},\"csharp\":{\"tau_block\":1.01,\"tau_audit\":0.5},\"rust\":{\"tau_block\":1.01,\"tau_audit\":0.5},\"typescript\":{\"tau_block\":1.01,\"tau_audit\":0.5}}";
    let body = format!(
        "{{\"schema_version\":2,\"feature_names\":[{names_json}],\"calibrators\":[{{\"kind\":\"platt\",\"coef\":1.0,\"intercept\":0.0}}],\"tau_block\":1.01,\"tau_audit\":0.5,\"tau_by_language\":{tau_by_lang},\"models\":[{{\"base_score\":0.5,\"trees\":[{leaf}]}}]}}"
    );
    let path = dir.join("bundle.json");
    fs::write(&path, body).unwrap();
    path
}

#[test]
fn all_four_no_assert_rules_fire_and_survive_verify_suppression() {
    let dir = temp_repo("all-four-verify");
    run_git(&dir, &["init", "-q"]);
    write_file(&dir, "README.md", "# demo\n");
    run_git(&dir, &["add", "."]);
    run_git(&dir, &["commit", "-q", "-m", "base"]);

    // Python: one zero-assert test and one asserting test.
    write_file(
        &dir,
        "tests/test_py.py",
        "def compute(x):\n    return x + 1\n\ndef test_py_empty():\n    compute(1)\n\ndef test_py_real():\n    assert compute(1) == 2\n",
    );

    // C#: one zero-assert test with early return (F01 pattern), plus exempted tests.
    write_file(
        &dir,
        "App.Tests/SampleTests.cs",
        r#"using System;
using Xunit;

public class SampleTests
{
    [Fact]
    public void CaptureOnly_ZeroAsserts()
    {
        if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("CAPTURE")))
        {
            return;
        }
        var x = 1 + 1;
        Console.WriteLine(x);
    }

    [Fact]
    public void ThrowsGeneric_Exempt()
    {
        Assert.Throws<InvalidOperationException>(() => throw new InvalidOperationException());
    }

    [Fact]
    public void TransitiveHelper_Exempt()
    {
        CheckOuter(42);
    }

    private static void CheckOuter(int v) => CheckInner(v);
    private static void CheckInner(int v) => Assert.Equal(42, v);
}
"#,
    );

    // Rust: one zero-assert test plus exempted Result/?, should_panic, and prop_assert_eq tests.
    write_file(
        &dir,
        "tests/rs_tests.rs",
        r#"#[test]
fn rs_empty_test() {
    let _x = 1 + 1;
}

#[test]
fn rs_result_try_exempt() -> Result<(), String> {
    let v: Result<i32, String> = Ok(1);
    let _n = v?;
    Ok(())
}

#[test]
#[should_panic(expected = "boom")]
fn rs_should_panic_exempt() {
    panic!("boom");
}

#[test]
fn rs_assert_macro_exempt() {
    assert_eq!(1 + 1, 2);
}
"#,
    );

    // TypeScript: one zero-assert test plus exempted expect, assertType, vi.waitFor, and helper tests.
    write_file(
        &dir,
        "tests/ts_sample.test.ts",
        r#"import { test, expect, vi, assertType } from 'vitest';

function checkValue(v: number) {
  expect(v).toBe(2);
}

test('ts empty test', () => {
  const x = 1 + 1;
  void x;
});

test('ts assertType exempt', () => {
  assertType<number>(42);
});

test('ts waitFor exempt', async () => {
  await vi.waitFor(() => {
    const ok = true;
    void ok;
  });
});

test('ts helper exempt', () => {
  checkValue(1 + 1);
});
"#,
    );

    run_git(&dir, &["add", "."]);
    run_git(&dir, &["commit", "-q", "-m", "add four-language tests"]);

    let bundle = write_audit_bundle(&dir);
    let mock_verify = dir.join("mock_verify.py");
    fs::write(
        &mock_verify,
        r#"#!/usr/bin/env python3
import json, sys
rows = [json.loads(l) for l in sys.stdin.read().splitlines() if l.strip()]
skipped = [{"file_path": r["file_path"], "test_id": r["test_id"], "reason": "no_mutants"} for r in rows]
print(json.dumps({"verified": [], "skipped": skipped, "elapsed_s": 0.05}))
"#,
    )
    .unwrap();

    let out = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock_verify)
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--diff",
            "HEAD~1",
            "--diff-committed-only",
            "--model-bundle",
            bundle.to_str().unwrap(),
            "--verify",
            "--json",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout}\nstderr={stderr}");

    let v: serde_json::Value = serde_json::from_str(&stdout).expect("valid json");
    let findings = v["findings"].as_array().expect("findings array");

    // Unverified model-audit rows must be suppressed under --verify.
    assert!(
        findings.iter().all(|f| f["category"] != "model-audit"),
        "unverified model-audit should be suppressed: {v}"
    );

    // All four deterministic *-no-assert rules must fire and survive --verify suppression.
    let no_asserts: Vec<(&str, &str)> = findings
        .iter()
        .filter(|f| f["rule"].as_str().unwrap_or("").ends_with("-no-assert"))
        .map(|f| {
            (
                f["rule"].as_str().unwrap(),
                f["test"].as_str().unwrap(),
            )
        })
        .collect();

    assert!(
        no_asserts.contains(&("py-no-assert", "test_py_empty")),
        "missing py-no-assert: {no_asserts:?}"
    );
    assert!(
        no_asserts.contains(&("cs-no-assert", "SampleTests::CaptureOnly_ZeroAsserts")),
        "missing cs-no-assert: {no_asserts:?}"
    );
    assert!(
        no_asserts.contains(&("rs-no-assert", "rs_empty_test")),
        "missing rs-no-assert: {no_asserts:?}"
    );
    assert!(
        no_asserts.contains(&("ts-no-assert", "ts empty test")),
        "missing ts-no-assert: {no_asserts:?}"
    );
    assert_eq!(
        no_asserts.len(),
        4,
        "exempted tests must not trigger *-no-assert: {no_asserts:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn self_scan_test_audit_rust_suite_has_zero_false_positives() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let all_files = test_audit::discover::discover_all_files(&root).unwrap();
    let rs_files: std::collections::HashSet<String> = all_files
        .iter()
        .filter(|p| p.ends_with(".rs"))
        .cloned()
        .collect();
    let empty: std::collections::HashSet<String> = std::collections::HashSet::new();
    let records =
        test_audit::dump::build_records_for_files(&root, "test-audit", &all_files, &rs_files, &empty)
            .unwrap();
    let rs_count = records.iter().filter(|r| r.language == "rust").count();
    assert!(rs_count >= 200, "expected >=200 Rust tests in repo, got {rs_count}");

    let findings = test_audit::no_assert_rs_ts::find_rs_ts_no_assert(&root, &records, &all_files);
    // Only the env-var offline parity/scoring dump harnesses legitimately have zero assertions.
    let unexpected: Vec<_> = findings
        .iter()
        .filter(|f| !f.test.ends_with("_from_env"))
        .collect();
    assert!(
        unexpected.is_empty(),
        "unexpected rs-no-assert FP(s) on test-audit's own Rust suite: {unexpected:?}"
    );
}
