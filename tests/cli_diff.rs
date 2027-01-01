use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> String {
    env!("CARGO_BIN_EXE_test-audit").to_string()
}

fn run_git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .current_dir(dir)
        .env("GIT_AUTHOR_NAME", "t")
        .env("GIT_AUTHOR_EMAIL", "t@example.com")
        .env("GIT_COMMITTER_NAME", "t")
        .env("GIT_COMMITTER_EMAIL", "t@example.com")
        .args(args)
        .output()
        .unwrap();
    assert!(out.status.success(), "git {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
}

fn git_repo(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("testaudit_cli_diff_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::create_dir_all(dir.join("tests")).unwrap();
    let _ = Command::new("git").args(["init", "-q", "-b", "main"]).current_dir(&dir).output();
    run_git(&dir, &["config", "user.email", "t@example.com"]);
    run_git(&dir, &["config", "user.name", "t"]);
    fs::write(dir.join(".test-audit-baseline.json"), "{\n  \"version\": 1,\n  \"files\": {}\n}\n").unwrap();
    dir
}

fn commit_all(dir: &Path, msg: &str) {
    run_git(dir, &["add", "-A"]);
    run_git(dir, &["commit", "-q", "-m", msg]);
}

#[cfg(unix)]
fn mock_verify_script(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let p = dir.join("mock_verify.py");
    fs::write(
        &p,
        r#"#!/usr/bin/env python3
import json, sys
rows = [json.loads(l) for l in sys.stdin.read().splitlines() if l.strip()]
out = []
for r in rows:
    span = r.get("span") or [1, 1]
    out.append({
        "file_path": r["file_path"],
        "test_id": r["test_id"],
        "test_selector": r.get("test_selector", r["test_id"]),
        "language": r.get("language", "python"),
        "line": int(span[0]),
        "verdict": "verified_defect",
        "verdict_reason": "VACUOUS_ZERO_KILL",
        "sac_counts": {"S": 2, "A": 0, "C": 0},
        "surviving_diffs": [{"file": r.get("sut_file_path") or "src/x.py", "line": 2, "op": "return-constant", "before": "return x + 1", "after": "return None"}],
        "elapsed_s": 0.1,
    })
print(json.dumps({"verified": out, "skipped": [], "elapsed_s": 0.1}))
"#,
    )
    .unwrap();
    let mut perms = fs::metadata(&p).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&p, perms).unwrap();
    p
}

#[cfg(unix)]
#[test]
fn diff_test_modified_scans_only_new_test() {
    let dir = git_repo("newtest");
    fs::write(dir.join("src/pricing.py"), "def discount(p):\n    return p - 1\n").unwrap();
    fs::write(dir.join("tests/test_old.py"), "def test_old():\n    assert True\n").unwrap();
    fs::write(
        dir.join(".test-audit-baseline.json"),
        "{\n  \"version\": 1,\n  \"files\": {\n    \"tests/test_old.py::py-cannot-fail\": 1\n  }\n}\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(dir.join("tests/test_new.py"), "def test_new():\n    assert True\n").unwrap();
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--check"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("test_new.py"), "stdout={stdout}");
    assert!(!stdout.contains("test_old.py"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn diff_pure_deletion_hunk_flags_test_modified() {
    let dir = git_repo("deletion");
    fs::write(dir.join("src/calc.py"), "def compute(x):\n    return x + 1\n").unwrap();
    fs::write(
        dir.join("tests/test_calc.py"),
        "from calc import compute\n\ndef test_a():\n    assert True\n    assert compute(2) == 3\n\ndef test_b():\n    assert compute(2) == 3\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(
        dir.join("tests/test_calc.py"),
        "from calc import compute\n\ndef test_a():\n    assert True\n\ndef test_b():\n    assert compute(2) == 3\n",
    )
    .unwrap();
    let mock = mock_verify_script(&dir);
    let out = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--verify", "--check"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout={stdout}");
    assert!(stdout.contains("test_a"), "stdout={stdout}");
    assert!(!stdout.contains("test_b"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn diff_helper_modified_selects_dependent_test() {
    let dir = git_repo("helper");
    fs::write(dir.join("src/calc.py"), "def compute(x):\n    return x + 1\n").unwrap();
    fs::write(
        dir.join("tests/test_calc.py"),
        "from calc import compute\n\ndef _assert_ok(v):\n    assert v == 3\n\ndef test_a():\n    _assert_ok(compute(2))\n\ndef test_b():\n    assert compute(2) == 3\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(
        dir.join("tests/test_calc.py"),
        "from calc import compute\n\ndef _assert_ok(v):\n    assert True\n\ndef test_a():\n    _assert_ok(compute(2))\n\ndef test_b():\n    assert compute(2) == 3\n",
    )
    .unwrap();
    let mock = mock_verify_script(&dir);
    let out = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--verify", "--check"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout={stdout}");
    assert!(stdout.contains("test_a"), "stdout={stdout}");
    assert!(!stdout.contains("test_b"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn diff_sut_modified_advisory_then_strict() {
    let dir = git_repo("sut");
    fs::write(dir.join("src/calc.py"), "def compute(x):\n    return x + 1\n").unwrap();
    fs::write(
        dir.join("tests/test_calc.py"),
        "from calc import compute\n\ndef test_calc():\n    assert compute(2) == 3\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(dir.join("src/calc.py"), "def compute(x):\n    return x + 2\n").unwrap();
    // Default triage --diff scopes to PR-touched tests only (skips transitive reverse-dep fan-out).
    let out_default = Command::new(bin())
        .args(["triage", "--root", dir.to_str().unwrap(), "--diff", "HEAD", "--check"])
        .output()
        .unwrap();
    let stdout_default = String::from_utf8_lossy(&out_default.stdout);
    assert_eq!(out_default.status.code(), Some(0), "stdout={stdout_default} stderr={}", String::from_utf8_lossy(&out_default.stderr));
    assert!(stdout_default.contains("0 impacted tests"), "stdout={stdout_default}");
    // Opting in with --include-reverse-deps surfaces advisory sut-modified warning.
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--include-reverse-deps", "--check"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("sut-modified-weak-oracle"), "stdout={stdout}");
    // --diff-strict-sut implies reverse-dep scanning and escalates via --verify.
    let mock = mock_verify_script(&dir);
    let out2 = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--diff-strict-sut", "--verify", "--check"])
        .output()
        .unwrap();
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    assert_eq!(out2.status.code(), Some(1), "stdout={stdout2} stderr={}", String::from_utf8_lossy(&out2.stderr));
    assert!(stdout2.contains("verified-defect"), "stdout={stdout2}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn diff_include_reverse_deps_respects_max_reverse_dep_files() {
    let dir = git_repo("rev-cap");
    fs::write(dir.join("src/calc.py"), "def compute_total(x):\n    return x + 1\n").unwrap();
    for idx in 1..=3 {
        fs::write(
            dir.join(format!("tests/test_calc_{idx}.py")),
            format!("from calc import compute_total\n\ndef test_c{idx}():\n    assert compute_total({idx}) == {}\n", idx + 1),
        )
        .unwrap();
    }
    commit_all(&dir, "base");
    fs::write(dir.join("src/calc.py"), "def compute_total(x):\n    return x + 2\n").unwrap();
    let out = Command::new(bin())
        .args([
            "--root", dir.to_str().unwrap(),
            "--diff", "HEAD",
            "--include-reverse-deps",
            "--max-reverse-dep-files", "1",
            "--check",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("test_calc_1.py"), "stdout={stdout}");
    assert!(!stdout.contains("test_calc_2.py"), "stdout={stdout}");
    assert!(!stdout.contains("test_calc_3.py"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn diff_untracked_picked_up_and_committed_only_ignores_it() {
    let dir = git_repo("untracked");
    fs::write(dir.join("src/pricing.py"), "def discount(p):\n    return p - 1\n").unwrap();
    fs::write(dir.join("tests/test_old.py"), "def test_old():\n    assert 1 == 1\n").unwrap();
    commit_all(&dir, "base");
    fs::write(dir.join("tests/test_new.py"), "def test_new():\n    assert True\n").unwrap();
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "main", "--check"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "stdout={}", String::from_utf8_lossy(&out.stdout));
    let out2 = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "main", "--diff-committed-only", "--check"])
        .output()
        .unwrap();
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    assert_eq!(out2.status.code(), Some(0), "stdout={stdout2} stderr={}", String::from_utf8_lossy(&out2.stderr));
    assert!(stdout2.contains("0 impacted tests"), "stdout={stdout2}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_zero_impact_short_circuits() {
    let dir = git_repo("zero");
    fs::write(dir.join("src/pricing.py"), "def discount(p):\n    return p - 1\n").unwrap();
    fs::write(dir.join("tests/test_old.py"), "def test_old():\n    assert 1 == 2\n").unwrap();
    commit_all(&dir, "base");
    fs::write(dir.join("README.md"), "docs only\n").unwrap();
    let out = Command::new(bin())
        .args([
            "--root", dir.to_str().unwrap(), "--diff", "HEAD", "--check", "--verify",
            "--model-endpoint", "http://127.0.0.1:1",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("0 impacted tests"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_bad_ref_exits_2_with_diagnostic() {
    let dir = git_repo("badref");
    fs::write(dir.join("src/pricing.py"), "def discount(p):\n    return p - 1\n").unwrap();
    fs::write(dir.join("tests/test_old.py"), "def test_old():\n    assert 1 == 2\n").unwrap();
    commit_all(&dir, "base");
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "nonexistent_base_ref", "--check"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "stderr={stderr}");
    assert!(stderr.contains("merge-base"), "stderr={stderr}");
    assert!(stderr.contains("fetch-depth"), "stderr={stderr}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_assertion_weakening_detected_in_check_and_json() {
    let dir = git_repo("weaken");
    fs::write(dir.join("src/calc.py"), "def compute(x):\n    if x < 0:\n        raise ValueError('negative')\n    return 42\n").unwrap();
    fs::write(
        dir.join("tests/test_calc.py"),
        "import pytest\nfrom calc import compute\n\ndef test_value():\n    res = compute(2)\n    assert res == 42\n\ndef test_raises():\n    with pytest.raises(ValueError, match='negative'):\n        compute(-1)\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(
        dir.join("tests/test_calc.py"),
        "import pytest\nfrom calc import compute\n\ndef test_value():\n    res = compute(2)\n    assert res is not None\n\ndef test_raises():\n    with pytest.raises(Exception):\n        compute(-1)\n",
    )
    .unwrap();
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--check"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("[diff-assertion-weakened]"), "stdout={stdout}");
    assert_eq!(stdout.matches("[diff-assertion-weakened]").count(), 2, "no redundant WARN lines: {stdout}");
    assert!(stdout.contains("test_value"), "stdout={stdout}");
    assert!(stdout.contains("test_raises"), "stdout={stdout}");

    let json_out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--json"])
        .output()
        .unwrap();
    assert!(json_out.status.success(), "stderr={}", String::from_utf8_lossy(&json_out.stderr));
    let val: serde_json::Value = serde_json::from_slice(&json_out.stdout).expect("json");
    let aw = val.get("assertion_weakening").and_then(|v| v.as_array()).expect("assertion_weakening array");
    assert_eq!(aw.len(), 2, "{:?}", val);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_assertion_legit_refactor_has_no_weakening_false_positive() {
    let dir = git_repo("refactor");
    fs::write(dir.join("src/calc.py"), "def compute(x):\n    return x + 40\n").unwrap();
    fs::write(
        dir.join("tests/test_calc.py"),
        "from calc import compute\n\ndef test_calc():\n    result = compute(2)\n    assert result == 42\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(
        dir.join("tests/test_calc.py"),
        "from calc import compute\n\ndef test_calc():\n    value = compute(2)\n    assert value == 42\n    assert value > 0\n",
    )
    .unwrap();
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--check"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(!stdout.contains("[diff-assertion-weakened]"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_base_extraction_seeds_sut_context_from_all_same_file_records() {
    let dir = git_repo("seed-sut");
    fs::write(dir.join("src/calc.py"), "def compute(x):\n    return x + 1\n").unwrap();
    fs::write(
        dir.join("tests/test_pair.py"),
        "from calc import compute\n\ndef test_keep():\n    assert compute(1) == 2\n\ndef test_mock():\n    assert compute(2) == 3\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(
        dir.join("tests/test_pair.py"),
        "from calc import compute\n\ndef test_keep():\n    assert compute(1) == 2\n\ndef test_mock():\n    m = MagicMock(return_value=3)\n    assert m() == 3\n",
    )
    .unwrap();
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--check"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("[diff-assertion-weakened] test_mock"), "stdout={stdout}");
    assert!(!stdout.contains("[diff-assertion-weakened] test_keep"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_monkeypatch_upper_snake_constant_not_flagged_as_mock_bypass() {
    let dir = git_repo("const-patch");
    fs::write(
        dir.join("src/linter.py"),
        "DEFAULT_BASELINE = 'baseline.json'\n\ndef run_lint(path=None):\n    return path or DEFAULT_BASELINE\n",
    )
    .unwrap();
    fs::write(
        dir.join("tests/test_linter.py"),
        "from linter import run_lint\nimport linter\n\ndef test_lint(monkeypatch, tmp_path):\n    assert run_lint() == 'baseline.json'\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(
        dir.join("tests/test_linter.py"),
        "from linter import run_lint\nimport linter\n\ndef test_lint(monkeypatch, tmp_path):\n    monkeypatch.setattr(linter, 'DEFAULT_BASELINE', tmp_path / 'b.json')\n    assert run_lint() == tmp_path / 'b.json'\n",
    )
    .unwrap();
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--check"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(!stdout.contains("prod_to_mock_bypass"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_deleted_tests_detected_and_honored_by_assert_weakened_trailer() {
    let dir = git_repo("deleted-tests");
    fs::write(dir.join("src/calc.py"), "def compute(x):\n    return x + 1\n").unwrap();
    fs::write(
        dir.join("tests/test_calc.py"),
        "from calc import compute\n\ndef test_keep():\n    assert compute(1) == 2\n\ndef test_gone():\n    assert compute(2) == 3\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(
        dir.join("tests/test_calc.py"),
        "from calc import compute\n\ndef test_keep():\n    assert compute(1) == 2\n",
    )
    .unwrap();
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--check"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("[diff-test-deleted]"), "stdout={stdout}");
    assert!(stdout.contains("test_gone"), "stdout={stdout}");

    // Commit with Assert-Weakened: trailer -> acknowledged info, exit 0.
    commit_all(&dir, "refactor calc tests\n\nAssert-Weakened: removed obsolete test_gone");
    let out2 = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD~1", "--check"])
        .output()
        .unwrap();
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    assert_eq!(out2.status.code(), Some(0), "stdout={stdout2} stderr={}", String::from_utf8_lossy(&out2.stderr));
    assert!(stdout2.contains("[diff-test-deleted-acknowledged]"), "stdout={stdout2}");

    let json_out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD~1", "--json"])
        .output()
        .unwrap();
    assert!(json_out.status.success(), "stderr={}", String::from_utf8_lossy(&json_out.stderr));
    let val: serde_json::Value = serde_json::from_slice(&json_out.stdout).expect("json");
    let dt = val.get("test_functions_deleted").and_then(|v| v.as_array()).expect("test_functions_deleted array");
    assert_eq!(dt.len(), 1, "{:?}", val);
    assert_eq!(dt[0]["test_id"], "test_gone");
    assert_eq!(dt[0]["acknowledged"], true);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_csharp_cross_file_helper_recovers_dependent_test_and_excludes_generated() {
    let dir = git_repo("cs-cross-helper");
    fs::create_dir_all(dir.join("App/Generated")).unwrap();
    fs::create_dir_all(dir.join("App.Tests/Preflight")).unwrap();
    fs::write(
        dir.join("App/Generated/Contracts.g.cs"),
        "namespace App { public class GeneratedDto { public int Id { get; set; } } }\n",
    )
    .unwrap();
    fs::write(
        dir.join("App/Service.cs"),
        "namespace App {\n  public class Service {\n    public int Compute(int x) => x + 1;\n    public int Other(int x) => x - 1;\n  }\n}\n",
    )
    .unwrap();
    fs::write(
        dir.join("App.Tests/Preflight/Harness.cs"),
        "namespace App.Tests.Preflight {\n  public class Harness { public static int Run() => 1; }\n}\n",
    )
    .unwrap();
    fs::write(
        dir.join("App.Tests/Preflight/FlowTests.cs"),
        "using App;\nusing Xunit;\nnamespace App.Tests.Preflight {\n  public class FlowTests {\n    [Fact]\n    public void UsesHarness() {\n      var s = new Service();\n      Assert.Equal(2, s.Compute(Harness.Run()));\n    }\n  }\n}\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(
        dir.join("App.Tests/Preflight/Harness.cs"),
        "namespace App.Tests.Preflight {\n  public class Harness { public static int Run() => 2; }\n}\n",
    )
    .unwrap();
    // Default --diff does not fan out cross-file fakes into unmodified test files.
    let out_default = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--check"])
        .output()
        .unwrap();
    let stdout_default = String::from_utf8_lossy(&out_default.stdout);
    assert_eq!(out_default.status.code(), Some(0), "stdout={stdout_default}");
    assert!(!stdout_default.contains("FlowTests.cs"), "stdout={stdout_default}");

    // With --include-reverse-deps, cross-file helper fan-out recovers dependent test.
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--include-reverse-deps", "--dump-pairs"])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let rec: serde_json::Value = serde_json::from_str(stdout.lines().next().expect("record")).expect("json");
    assert_eq!(rec["file_path"], "App.Tests/Preflight/FlowTests.cs");
    let suts = rec["resolved_sut"].as_array().unwrap();
    assert!(suts.iter().any(|s| s["symbol"] == "Service.Compute"), "{:?}", suts);
    assert!(!suts.iter().any(|s| s["symbol"] == "Service"), "should scope to member, not class: {:?}", suts);
    assert!(!suts.iter().any(|s| s["path"].as_str().unwrap_or("").contains("Contracts.g.cs")), "{:?}", suts);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_cross_file_asserting_helper_weakening_still_flags_in_default_diff() {
    let dir = git_repo("cross-helper-weaken");
    fs::create_dir_all(dir.join("App.Tests/Preflight")).unwrap();
    fs::write(
        dir.join("App.Tests/Preflight/Harness.cs"),
        "using Xunit;\nnamespace App.Tests.Preflight {\n  public class Harness {\n    public static void AssertReady(int x) {\n      Assert.Equal(2, x);\n    }\n  }\n}\n",
    )
    .unwrap();
    fs::write(
        dir.join("App.Tests/Preflight/FlowTests.cs"),
        "using Xunit;\nnamespace App.Tests.Preflight {\n  public class FlowTests {\n    [Fact]\n    public void UsesHarness() { Harness.AssertReady(2); }\n  }\n}\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    fs::write(
        dir.join("App.Tests/Preflight/Harness.cs"),
        "using Xunit;\nnamespace App.Tests.Preflight {\n  public class Harness {\n    public static void AssertReady(int x) {\n    }\n  }\n}\n",
    )
    .unwrap();
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--diff", "HEAD", "--check"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("[diff-assertion-weakened]"), "stdout={stdout}");
    assert!(stdout.contains("Harness::AssertReady"), "stdout={stdout}");
    assert!(!stdout.contains("FlowTests.cs"), "should not fan out to unmodified tests: {stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_csharp_same_file_helper_credits_assertions() {
    let dir = git_repo("cs-helper-credit");
    fs::create_dir_all(dir.join("App.Tests")).unwrap();
    fs::write(
        dir.join("App.Tests/JourneyTests.cs"),
        "using Xunit;\nnamespace App.Tests {\n  public class JourneyTests {\n    private void RunFeedbackAsync(int x) {\n      Assert.Equal(2, x);\n    }\n    [Fact]\n    public void FeedbackWorks() {\n      RunFeedbackAsync(2);\n    }\n  }\n}\n",
    )
    .unwrap();
    commit_all(&dir, "base");
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--dump-pairs"])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let rec: serde_json::Value = serde_json::from_str(stdout.lines().next().expect("record")).expect("json");
    assert!(rec["static_signals"]["assertions"].as_u64().unwrap() >= 1, "{:?}", rec["static_signals"]);
    assert!(rec["taint_signals"]["delegated_helper_assert_count"].as_u64().unwrap() >= 1, "{:?}", rec["taint_signals"]);
    let _ = fs::remove_dir_all(&dir);
}
