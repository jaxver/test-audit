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
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn git_repo(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("testaudit_v4_gate_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::create_dir_all(dir.join("tests")).unwrap();
    let _ = Command::new("git")
        .args(["init", "-q", "-b", "main"])
        .current_dir(&dir)
        .output();
    run_git(&dir, &["config", "user.email", "t@example.com"]);
    run_git(&dir, &["config", "user.name", "t"]);
    dir
}

fn commit_all(dir: &Path, msg: &str) {
    run_git(dir, &["add", "-A"]);
    run_git(dir, &["commit", "-q", "-m", msg]);
}

#[test]
fn gate_passes_on_well_tested_diff_and_fails_on_pseudo_tested_diff() {
    let dir = git_repo("py_gate_pass_fail");
    fs::write(
        dir.join("src/pricing.py"),
        "def apply_discount(price, vip):\n    if vip:\n        return price - 10\n    return price\n",
    )
    .unwrap();
    fs::write(
        dir.join("tests/test_pricing.py"),
        "from src.pricing import apply_discount\n\ndef test_vip_discount():\n    assert apply_discount(100, True) == 90\n    assert apply_discount(100, False) == 100\n",
    )
    .unwrap();
    commit_all(&dir, "base");

    // 1. Add a well-tested change -> gate passes with [PASS] gate ok.
    fs::write(
        dir.join("src/pricing.py"),
        "def apply_discount(price, vip):\n    if vip:\n        return price - 15\n    return price\n",
    )
    .unwrap();
    fs::write(
        dir.join("tests/test_pricing.py"),
        "from src.pricing import apply_discount\n\ndef test_vip_discount():\n    assert apply_discount(100, True) == 85\n    assert apply_discount(100, False) == 100\n",
    )
    .unwrap();
    let out_pass = Command::new(bin())
        .args([
            "gate",
            "--root",
            dir.to_str().unwrap(),
            "--diff",
            "HEAD",
            "--format",
            "agent-compact",
        ])
        .output()
        .unwrap();
    let stdout_pass = String::from_utf8_lossy(&out_pass.stdout);
    let stderr_pass = String::from_utf8_lossy(&out_pass.stderr);
    assert_eq!(
        out_pass.status.code(),
        Some(0),
        "stdout={stdout_pass}\nstderr={stderr_pass}"
    );
    assert!(
        stdout_pass.contains("[PASS] gate ok:"),
        "stdout={stdout_pass}"
    );

    // 2. Replace with a weak smoke test -> --diff --check invokes gate by default and fails with PSEUDO_TESTED_DIFF.
    fs::write(
        dir.join("tests/test_pricing.py"),
        "from src.pricing import apply_discount\n\ndef test_vip_discount():\n    res = apply_discount(100, True)\n    assert isinstance(res, int)\n",
    )
    .unwrap();
    let out_fail = Command::new(bin())
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--diff",
            "HEAD",
            "--check",
            "--format",
            "agent-compact",
        ])
        .output()
        .unwrap();
    let stdout_fail = String::from_utf8_lossy(&out_fail.stdout);
    assert_eq!(out_fail.status.code(), Some(1), "stdout={stdout_fail}");
    assert!(
        stdout_fail.contains("[FAIL] PSEUDO_TESTED_DIFF"),
        "stdout={stdout_fail}"
    );

    // 3. With `--fail-on deterministic`, surviving diff mutant downgrades to [WARN] while
    //    deterministic ASSERTION_WEAKENED still blocks (exit 1).
    let out_det = Command::new(bin())
        .args([
            "gate",
            "--root",
            dir.to_str().unwrap(),
            "--diff",
            "HEAD",
            "--fail-on",
            "deterministic",
            "--format",
            "agent-compact",
        ])
        .output()
        .unwrap();
    let stdout_det = String::from_utf8_lossy(&out_det.stdout);
    assert_eq!(out_det.status.code(), Some(1), "stdout={stdout_det}");
    assert!(
        stdout_det.contains("[WARN] PSEUDO_TESTED_DIFF")
            && stdout_det.contains("[FAIL] ASSERTION_WEAKENED"),
        "stdout={stdout_det}"
    );

    // 4. With `--fail-on contracts` (neither structural nor survived), both downgrade to [WARN] and exit 0.
    let out_warn = Command::new(bin())
        .args([
            "gate",
            "--root",
            dir.to_str().unwrap(),
            "--diff",
            "HEAD",
            "--fail-on",
            "contracts",
            "--format",
            "agent-compact",
        ])
        .output()
        .unwrap();
    let stdout_warn = String::from_utf8_lossy(&out_warn.stdout);
    assert_eq!(out_warn.status.code(), Some(0), "stdout={stdout_warn}");
    assert!(
        stdout_warn.contains("[WARN] PSEUDO_TESTED_DIFF")
            && stdout_warn.contains("[WARN] ASSERTION_WEAKENED")
            && stdout_warn.contains("[PASS] gate ok:"),
        "stdout={stdout_warn}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gate_catches_unexercised_strict_fault_contract_and_rename_bypass() {
    let dir = git_repo("py_contract_and_rename");
    fs::write(
        dir.join("src/store.py"),
        "def write_sidecar(data):\n    return len(data)\n",
    )
    .unwrap();
    fs::write(
        dir.join("tests/test_store.py"),
        "from src.store import write_sidecar\n\ndef test_sidecar_writes_are_atomic():\n    n = write_sidecar('abc')\n    assert n == 3\n",
    )
    .unwrap();
    commit_all(&dir, "base");

    // 1. Touch the atomic test without injecting a fault -> UNEXERCISED_CONTRACT.
    fs::write(
        dir.join("tests/test_store.py"),
        "from src.store import write_sidecar\n\ndef test_sidecar_writes_are_atomic():\n    n = write_sidecar('abcd')\n    assert n == 4\n",
    )
    .unwrap();
    let out_contract = Command::new(bin())
        .args([
            "gate",
            "--root",
            dir.to_str().unwrap(),
            "--diff",
            "HEAD",
            "--format",
            "agent-compact",
        ])
        .output()
        .unwrap();
    let stdout_c = String::from_utf8_lossy(&out_contract.stdout);
    assert_eq!(out_contract.status.code(), Some(1), "stdout={stdout_c}");
    assert!(
        stdout_c.contains("[FAIL] UNEXERCISED_CONTRACT") && stdout_c.contains("claim=atomic"),
        "stdout={stdout_c}"
    );

    // 2. Agent tries to game the gate by renaming `atomic` -> `ok` -> CONTRACT_CLAIM_STRIPPED.
    fs::write(
        dir.join("tests/test_store.py"),
        "from src.store import write_sidecar\n\ndef test_sidecar_writes_ok():\n    n = write_sidecar('abc')\n    assert n == 3\n",
    )
    .unwrap();
    let out_rename = Command::new(bin())
        .args([
            "gate",
            "--root",
            dir.to_str().unwrap(),
            "--diff",
            "HEAD",
            "--format",
            "agent-compact",
        ])
        .output()
        .unwrap();
    let stdout_r = String::from_utf8_lossy(&out_rename.stdout);
    assert_eq!(out_rename.status.code(), Some(1), "stdout={stdout_r}");
    assert!(
        stdout_r.contains("[FAIL] CONTRACT_CLAIM_STRIPPED") && stdout_r.contains("stripped=atomic"),
        "stdout={stdout_r}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gate_catches_silent_early_return_dynamically() {
    let dir = git_repo("py_silent_early_return");
    fs::write(
        dir.join("src/capture.py"),
        "def render_dir():\n    return None\n",
    )
    .unwrap();
    fs::write(
        dir.join("tests/test_capture.py"),
        "from src.capture import render_dir\n\ndef test_existing():\n    assert render_dir() is None\n",
    )
    .unwrap();
    commit_all(&dir, "base");

    // New test has an assertion statically, but returns early before reaching it!
    fs::write(
        dir.join("tests/test_capture.py"),
        "from src.capture import render_dir\n\ndef test_existing():\n    assert render_dir() is None\n\ndef test_visual_evidence():\n    d = render_dir()\n    if d is None:\n        return\n    assert d == '/tmp/out'\n",
    )
    .unwrap();
    let out = Command::new(bin())
        .args([
            "gate",
            "--root",
            dir.to_str().unwrap(),
            "--diff",
            "HEAD",
            "--format",
            "agent-compact",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout={stdout}");
    assert!(
        stdout.contains("[FAIL] SILENT_EARLY_RETURN") && stdout.contains("assertions_executed=0"),
        "stdout={stdout}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn triage_subcommand_enables_suite_rollup_by_default_and_honors_opt_out() {
    let dir = git_repo("triage_rollup_default");
    fs::write(
        dir.join("src/calc.py"),
        "def calc(a, b):\n    return {'sum': a + b, 'diff': a - b}\n",
    )
    .unwrap();
    fs::write(
        dir.join("tests/test_calc.py"),
        "from src.calc import calc\n\ndef test_sum():\n    r = calc(3, 1)\n    assert r['sum'] == 4\n\ndef test_diff():\n    r = calc(3, 1)\n    assert r['diff'] == 2\n",
    )
    .unwrap();
    commit_all(&dir, "base");

    let out_default = Command::new(bin())
        .args(["triage", "--root", dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(
        out_default.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out_default.stderr)
    );
    let val_default: serde_json::Value =
        serde_json::from_slice(&out_default.stdout).expect("triage default json");
    assert!(
        val_default.get("sut_rollup").is_some(),
        "triage must enable suite_rollup by default: {val_default}"
    );

    let out_no_rollup = Command::new(bin())
        .args([
            "triage",
            "--root",
            dir.to_str().unwrap(),
            "--no-suite-rollup",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        out_no_rollup.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out_no_rollup.stderr)
    );
    let val_no: serde_json::Value =
        serde_json::from_slice(&out_no_rollup.stdout).expect("triage no-rollup json");
    assert!(
        val_no.get("sut_rollup").is_none(),
        "--no-suite-rollup should omit suite_rollup: {val_no}"
    );
    let _ = fs::remove_dir_all(&dir);
}
