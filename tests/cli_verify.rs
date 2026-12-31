use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> String {
    env!("CARGO_BIN_EXE_test-audit").to_string()
}

fn temp_repo(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("testaudit_cli_verify_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("tests")).unwrap();
    fs::write(dir.join("pricing.py"), "def discount(p):\n    return p * 0.9 if p > 100 else p\n").unwrap();
    fs::write(
        dir.join("tests/test_pricing.py"),
        "from pricing import discount\n\ndef test_smoke():\n    assert discount(120) is not None\n\ndef test_strong():\n    assert discount(120) == 108.0\n",
    )
    .unwrap();
    dir
}

#[cfg(unix)]
fn write_mock_script(dir: &std::path::Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let p = dir.join("mock_verify.py");
    fs::write(&p, body).unwrap();
    let mut perms = fs::metadata(&p).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&p, perms).unwrap();
    p
}

#[test]
fn verify_invalid_flags_exit_2() {
    let dir = temp_repo("invalid");
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--verify", "--update-baseline"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--verify", "--dump-pairs"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--verify", "--verify-top-k", "0"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--verify", "--verify-scores", "/tmp/does_not_exist_99999.jsonl"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn verify_report_json_and_check_modes() {
    let dir = temp_repo("mock");
    let mock = write_mock_script(
        &dir,
        r#"#!/usr/bin/env python3
import json, sys
rows = [json.loads(l) for l in sys.stdin.read().splitlines() if l.strip()]
resp = {
  "verified": [
    {
      "file_path": "tests/test_pricing.py",
      "test_id": "test_smoke",
      "test_selector": "tests/test_pricing.py::test_smoke",
      "language": "python",
      "line": 3,
      "verdict": "verified_defect",
      "verdict_reason": "VACUOUS_ZERO_KILL",
      "sac_counts": {"S": 2, "A": 0, "C": 0, "vb_valid": 2, "ret_valid": 1, "del_assert_kills": 0, "assert_kill_rate": 0.0, "invalid": 0},
      "surviving_diffs": [{"file": "pricing.py", "line": 2, "op": "return-constant", "before": "return p * 0.9", "after": "return None"}],
      "elapsed_s": 0.42
    },
    {
      "file_path": "tests/test_pricing.py",
      "test_id": "test_strong",
      "test_selector": "tests/test_pricing.py::test_strong",
      "language": "python",
      "line": 6,
      "verdict": "verified_ok",
      "verdict_reason": "VERIFIED_STRONG_NEGATIVE",
      "sac_counts": {"S": 0, "A": 2, "C": 0, "vb_valid": 2, "ret_valid": 1, "del_assert_kills": 0, "assert_kill_rate": 1.0, "invalid": 0},
      "surviving_diffs": [],
      "elapsed_s": 0.31
    }
  ],
  "skipped": [],
  "elapsed_s": 0.73
}
print(json.dumps(resp))
"#,
    );

    // Report JSON
    let out = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args(["--root", dir.to_str().unwrap(), "--verify", "--json"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let txt = String::from_utf8(out.stdout).unwrap();
    let arr: serde_json::Value = serde_json::from_str(&txt).unwrap();
    let item = arr.as_array().unwrap().iter().find(|x| x["rule"] == "verified-defect").expect("verified-defect");
    assert_eq!(item["verdict"], "verified_defect");
    assert_eq!(item["verdict_reason"], "VACUOUS_ZERO_KILL");
    assert_eq!(item["sac_counts"]["S"], 2);
    assert_eq!(item["surviving_diffs"][0]["line"], 2);

    // Report text
    let out = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args(["--root", dir.to_str().unwrap(), "--verify"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    let txt = String::from_utf8(out.stdout).unwrap();
    assert!(txt.contains("surviving pricing.py:2 [return-constant]: `return p * 0.9` -> `return None`"), "stdout={txt}");
    assert!(txt.contains("test-audit: verified 2 test(s) (1 defect, 1 ok, 0 inconclusive, 0 skipped)"), "stdout={txt}");

    // Baseline + --check must fail (exit 1) on verified_defect and leave baseline untouched
    let bl = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--update-baseline", "--allow-new"])
        .output()
        .unwrap();
    assert_eq!(bl.status.code(), Some(0));
    let bl_before = fs::read_to_string(dir.join(".test-audit-baseline.json")).unwrap();
    assert!(!bl_before.contains("verified-defect"));

    let chk = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args(["--root", dir.to_str().unwrap(), "--verify", "--check"])
        .output()
        .unwrap();
    assert_eq!(chk.status.code(), Some(1), "stdout={}", String::from_utf8_lossy(&chk.stdout));
    let bl_after = fs::read_to_string(dir.join(".test-audit-baseline.json")).unwrap();
    assert_eq!(bl_before, bl_after);

    let _ = fs::remove_dir_all(&dir);
}
