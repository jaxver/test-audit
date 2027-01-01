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
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--verify", "--verify-null-lang-min-prob", "1.5"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--verify", "--verify-null-lang-min-prob", "-0.1"])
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

// ===== Dynamic Tier 2 referee conformance tests =====

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;

fn referee_fixture(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("testaudit_referee_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("tests")).unwrap();
    fs::write(dir.join("pricing.py"), "def discount(p):\n    return p * 0.9 if p > 100 else p\n").unwrap();
    fs::write(
        dir.join("tests/test_pricing.py"),
        "from pricing import discount\n\ndef test_smoke():\n    assert discount(120) is not None\n\ndef test_strong():\n    assert discount(120) == 108.0\n",
    )
    .unwrap();
    fs::write(dir.join(".test-audit-baseline.json"), "{\"version\":1,\"files\":{}}\n").unwrap();
    dir
}

fn serve_model(body: String) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut data = Vec::new();
        let mut buf = [0u8; 4096];
        let mut content_len = 0usize;
        loop {
            let k = stream.read(&mut buf).unwrap_or(0);
            if k == 0 { break; }
            data.extend_from_slice(&buf[..k]);
            if content_len == 0 {
                if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&data[..pos]).to_lowercase();
                    for line in head.lines() {
                        if let Some(v) = line.strip_prefix("content-length:") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                    if data.len() >= pos + 4 + content_len { break; }
                }
            } else if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                if data.len() >= pos + 4 + content_len { break; }
            }
        }
        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
        stream.write_all(resp.as_bytes()).unwrap();
        stream.flush().unwrap();
    });
    format!("http://{}/v1/score", addr)
}

fn model_body(fp: &str, rows: &[(&str, f64, &str)]) -> String {
    let items: Vec<String> = rows
        .iter()
        .map(|(tid, p, tier)| {
            format!(
                "{{\"file_path\":\"{}\",\"test_id\":\"{}\",\"defect_probability\":{},\"category\":\"model-{}\",\"tier\":\"{}\"}}",
                fp, tid, p, tier, tier
            )
        })
        .collect();
    format!("{{\"results\":[{}]}}", items.join(","))
}

#[cfg(unix)]
fn referee_script(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let p = dir.join("mock_referee_verify.py");
    fs::write(
        &p,
        r#"#!/usr/bin/env python3
import json, os, sys
mode = os.environ.get("MOCK_MODE", "defect")
raw = sys.stdin.read()
if mode == "malformed":
    print("this is not json")
    sys.exit(0)
rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
log = os.environ.get("MOCK_LOG")
if log:
    with open(log, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(str(r.get("test_id")) + "\n")
if mode == "missing":
    print(json.dumps({"verified": [], "skipped": [], "elapsed_s": 0.01}))
    sys.exit(0)
out = []
for r in rows:
    span = r.get("span") or [1, 1]
    item = {
        "file_path": r["file_path"], "test_id": r["test_id"],
        "test_selector": r.get("test_selector", r["test_id"]),
        "language": r.get("language", "python"), "line": int(span[0]),
        "elapsed_s": 0.1,
    }
    if mode in ("defect", "defect_crash"):
        item.update({
            "verdict": "verified_defect", "verdict_reason": "VACUOUS_ZERO_KILL",
            "sac_counts": {"S": 2, "A": 0, "C": 1 if mode == "defect_crash" else 0},
            "surviving_diffs": [
                {"file": "pricing.py", "line": 2, "op": "return-constant", "before": "return p * 0.9", "after": "return None"},
                {"file": "pricing.py", "line": 2, "op": "return-default", "before": "return p * 0.9", "after": "return 0"},
            ],
        })
    elif mode == "ok":
        item.update({"verdict": "verified_ok", "verdict_reason": "VERIFIED_STRONG_NEGATIVE", "sac_counts": {"S": 0, "A": 2, "C": 0}, "surviving_diffs": []})
    elif mode == "inconclusive":
        item.update({"verdict": "verified_inconclusive", "verdict_reason": "NO_VALID_MUTANTS", "sac_counts": {"S": 0, "A": 0, "C": 1}, "surviving_diffs": []})
    out.append(item)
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
fn run_referee(dir: &Path, script: &Path, url: &str, mode: &str, extra: &[&str]) -> (i32, String, String) {
    let mut cmd = Command::new(bin());
    cmd.current_dir(dir)
        .env("TEST_AUDIT_VERIFY_SCRIPT", script)
        .env("MOCK_MODE", mode)
        .args(["--root", dir.to_str().unwrap(), "--check", "--model-endpoint", url, "--verify", "--verify-timeout", "30"]);
    cmd.args(extra);
    let out = cmd.output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[cfg(unix)]
#[test]
fn referee_block_confirmed_exits_1() {
    let dir = referee_fixture("block_confirmed");
    let script = referee_script(&dir);
    let body = model_body("tests/test_pricing.py", &[("test_smoke", 0.95, "block")]);
    let url = serve_model(body);
    let (code, out, err) = run_referee(&dir, &script, &url, "defect", &[]);
    assert_eq!(code, 1, "stdout={out} stderr={err}");
    assert!(out.contains("FAIL") && out.contains("[verified-defect]"), "stdout={out}");
    assert!(out.contains("ml=0.95 block -> S=2 A=0 C=0"), "stdout={out}");
    assert!(out.contains("1. line 2 [return-constant]"), "stdout={out}");
    assert!(out.contains("2. line 2 [return-default]"), "stdout={out}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn referee_block_refuted_exits_0() {
    let dir = referee_fixture("block_refuted");
    let script = referee_script(&dir);
    let body = model_body("tests/test_pricing.py", &[("test_strong", 0.99, "block")]);
    let url = serve_model(body);
    let (code, out, err) = run_referee(&dir, &script, &url, "ok", &[]);
    assert_eq!(code, 0, "stdout={out} stderr={err}");
    assert!(!out.contains("FAIL"), "stdout={out}");
    assert!(out.contains("INFO 1 model-flagged test(s) refuted by assertion kills (1 block->ok, 0 audit->ok)"), "stdout={out}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn referee_audit_promoted_exits_1() {
    let dir = referee_fixture("audit_promoted");
    let script = referee_script(&dir);
    let body = model_body("tests/test_pricing.py", &[("test_smoke", 0.72, "audit")]);
    let url = serve_model(body);
    let (code, out, err) = run_referee(&dir, &script, &url, "defect_crash", &[]);
    assert_eq!(code, 1, "stdout={out} stderr={err}");
    assert!(out.contains("FAIL") && out.contains("[verified-defect]"), "stdout={out}");
    assert!(out.contains("ml=0.72 audit -> S=2 A=0 C=1"), "stdout={out}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn referee_top_k_budget_respect() {
    let dir = referee_fixture("top_k");
    let tests_body: String = (1..=6)
        .map(|i| format!("\ndef test_t{}():\n    assert discount(120) == 108.0\n", i))
        .collect();
    fs::write(dir.join("tests/test_pricing.py"), format!("from pricing import discount\n{}", tests_body)).unwrap();
    let script = referee_script(&dir);
    let body = model_body(
        "tests/test_pricing.py",
        &[
            ("test_t1", 0.95, "block"),
            ("test_t2", 0.80, "audit"),
            ("test_t3", 0.70, "audit"),
            ("test_t4", 0.60, "audit"),
            ("test_t5", 0.50, "audit"),
            ("test_t6", 0.40, "audit"),
        ],
    );
    let url = serve_model(body);
    let log = dir.join("verify_log.txt");
    let mut cmd = Command::new(bin());
    cmd.current_dir(&dir)
        .env("TEST_AUDIT_VERIFY_SCRIPT", &script)
        .env("MOCK_MODE", "ok")
        .env("MOCK_LOG", &log)
        .args([
            "--root", dir.to_str().unwrap(), "--check", "--model-endpoint", &url,
            "--verify", "--verify-timeout", "30", "--verify-top-k", "3", "--show-unverified-audit",
        ]);
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={stderr}");
    let logged = fs::read_to_string(&log).unwrap_or_default();
    let got: std::collections::BTreeSet<&str> = logged.lines().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    let want: std::collections::BTreeSet<&str> = ["test_t1", "test_t2", "test_t3"].into_iter().collect();
    assert_eq!(got, want, "logged={logged}");
    for rem in ["test_t4", "test_t5", "test_t6"] {
        assert!(stdout.contains(&format!("WARN tests/test_pricing.py {} [model-audit]", rem)), "stdout={stdout}");
    }
    assert!(stdout.contains("3 model audit warning(s)"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn referee_inconclusive_degradation_and_malformed_exit_2() {
    let dir = referee_fixture("inconclusive");
    let script = referee_script(&dir);
    // Default (no --strict-unverified, no --show-unverified-audit): suppressed from warnings, exit 0.
    let body0 = model_body("tests/test_pricing.py", &[("test_smoke", 0.9, "block")]);
    let (code0, out0, err0) = run_referee(&dir, &script, &serve_model(body0), "inconclusive", &[]);
    assert_eq!(code0, 0, "stdout={out0} stderr={err0}");
    assert!(!out0.contains("WARN tests/test_pricing.py test_smoke [model-audit]"), "stdout={out0}");
    // With --show-unverified-audit: downgrade to WARN, exit 0.
    let body1 = model_body("tests/test_pricing.py", &[("test_smoke", 0.9, "block")]);
    let (code, out, err) = run_referee(&dir, &script, &serve_model(body1), "inconclusive", &["--show-unverified-audit"]);
    assert_eq!(code, 0, "stdout={out} stderr={err}");
    assert!(out.contains("WARN 1 test(s) unverified"), "stdout={out}");
    assert!(out.contains("WARN tests/test_pricing.py test_smoke [model-audit]"), "stdout={out}");
    // --strict-unverified: failure, exit 1
    let body2 = model_body("tests/test_pricing.py", &[("test_smoke", 0.9, "block")]);
    let (code, out, err) = run_referee(&dir, &script, &serve_model(body2), "inconclusive", &["--strict-unverified"]);
    assert_eq!(code, 1, "stdout={out} stderr={err}");
    assert!(out.contains("FAIL"), "stdout={out}");
    // Malformed JSON: exit 2
    let body3 = model_body("tests/test_pricing.py", &[("test_smoke", 0.9, "block")]);
    let (code, out, err) = run_referee(&dir, &script, &serve_model(body3), "malformed", &[]);
    assert_eq!(code, 2, "stdout={out} stderr={err}");
    assert!(out.contains("ERROR") || err.contains("ERROR"), "stdout={out} stderr={err}");
    // Missing shortlisted test_id: exit 2
    let body4 = model_body("tests/test_pricing.py", &[("test_smoke", 0.9, "block")]);
    let (code, out, err) = run_referee(&dir, &script, &serve_model(body4), "missing", &[]);
    assert_eq!(code, 2, "stdout={out} stderr={err}");
    let _ = fs::remove_dir_all(&dir);
}

fn snapshot(dir: &Path) -> Vec<(String, Vec<u8>)> {
    fn walk(base: &Path, dir: &Path, out: &mut Vec<(String, Vec<u8>)>) {
        let mut entries: Vec<PathBuf> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            if name == ".git" { continue; }
            if p.is_dir() {
                walk(base, &p, out);
            } else if p.is_file() {
                out.push((p.strip_prefix(base).unwrap().to_string_lossy().to_string(), fs::read(&p).unwrap()));
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out
}

fn git_status(dir: &Path) -> String {
    let out = Command::new("git").args(["-C", dir.to_str().unwrap(), "status", "--porcelain"]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[cfg(unix)]
#[test]
fn referee_opt_in_cache_and_working_tree_invariance() {
    let dir = referee_fixture("cache");
    for args in [
        vec!["init", "-q", "-b", "main"],
        vec!["config", "user.email", "t@example.com"],
        vec!["config", "user.name", "t"],
        vec!["add", "-A"],
        vec!["commit", "-q", "-m", "base"],
    ] {
        let out = Command::new("git").current_dir(&dir).args(&args).output().unwrap();
        assert!(out.status.success(), "git {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
    }
    let script = referee_script(&dir);
    let snap_before = snapshot(&dir);
    let status_before = git_status(&dir);

    // Run #1: NO --verify-cache: nothing may be written into the repo.
    let body = model_body("tests/test_pricing.py", &[("test_smoke", 0.9, "block")]);
    let log = std::env::temp_dir().join(format!("testaudit_referee_log_{}.txt", std::process::id()));
    let _ = fs::remove_file(&log);
    let mut cmd = Command::new(bin());
    cmd.current_dir(&dir)
        .env("TEST_AUDIT_VERIFY_SCRIPT", &script)
        .env("MOCK_MODE", "defect")
        .env("MOCK_LOG", &log)
        .args(["--root", dir.to_str().unwrap(), "--check", "--model-endpoint", &serve_model(body), "--verify", "--verify-timeout", "30"]);
    let out = cmd.output().unwrap();
    assert_eq!(out.status.code(), Some(1), "stdout={} stderr={}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(!dir.join(".testaudit-cache").exists());
    assert_eq!(snapshot(&dir), snap_before, "working tree mutated by --verify without --verify-cache");
    assert_eq!(git_status(&dir), status_before);
    assert!(fs::read_to_string(&log).unwrap_or_default().contains("test_smoke"));

    // Run #2: with --verify-cache outside the repo: writes cache, invokes verifier once.
    let cache_path = std::env::temp_dir().join(format!("testaudit_referee_cache_{}.json", std::process::id()));
    let _ = fs::remove_file(&cache_path);
    let _ = fs::remove_file(&log);
    let body2 = model_body("tests/test_pricing.py", &[("test_smoke", 0.9, "block")]);
    let mut cmd2 = Command::new(bin());
    cmd2.current_dir(&dir)
        .env("TEST_AUDIT_VERIFY_SCRIPT", &script)
        .env("MOCK_MODE", "defect")
        .env("MOCK_LOG", &log)
        .args([
            "--root", dir.to_str().unwrap(), "--check", "--model-endpoint", &serve_model(body2),
            "--verify", "--verify-timeout", "30", "--verify-cache", cache_path.to_str().unwrap(),
        ]);
    let out2 = cmd2.output().unwrap();
    assert_eq!(out2.status.code(), Some(1), "stdout={} stderr={}", String::from_utf8_lossy(&out2.stdout), String::from_utf8_lossy(&out2.stderr));
    assert!(cache_path.is_file(), "cache file not written");
    assert!(fs::read_to_string(&log).unwrap_or_default().contains("test_smoke"));
    assert_eq!(snapshot(&dir), snap_before);
    assert_eq!(git_status(&dir), status_before);

    // Run #3: same cache: 0 verifier invocations, still exits 1 from cached defect.
    let _ = fs::remove_file(&log);
    let body3 = model_body("tests/test_pricing.py", &[("test_smoke", 0.9, "block")]);
    let mut cmd3 = Command::new(bin());
    cmd3.current_dir(&dir)
        .env("TEST_AUDIT_VERIFY_SCRIPT", &script)
        .env("MOCK_MODE", "defect")
        .env("MOCK_LOG", &log)
        .args([
            "--root", dir.to_str().unwrap(), "--check", "--model-endpoint", &serve_model(body3),
            "--verify", "--verify-timeout", "30", "--verify-cache", cache_path.to_str().unwrap(),
        ]);
    let out3 = cmd3.output().unwrap();
    assert_eq!(out3.status.code(), Some(1), "stdout={} stderr={}", String::from_utf8_lossy(&out3.stdout), String::from_utf8_lossy(&out3.stderr));
    assert!(!log.exists() || fs::read_to_string(&log).unwrap_or_default().trim().is_empty(), "verifier invoked on cache hit");
    assert!(String::from_utf8_lossy(&out3.stdout).contains("[verified-defect]"), "stdout={}", String::from_utf8_lossy(&out3.stdout));
    let _ = fs::remove_file(&cache_path);
    let _ = fs::remove_file(&log);
    let _ = fs::remove_dir_all(&dir);
}

fn write_referee_bundle(dir: &Path, name: &str, tree: &str, tau_block: &str, tau_audit: &str, tau_by_lang: &str) -> PathBuf {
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

#[cfg(unix)]
#[test]
fn referee_model_bundle_uniform_handling() {
    let dir = std::env::temp_dir().join(format!("testaudit_referee_bundle_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("tests")).unwrap();
    fs::write(dir.join("add.py"), "def add(a, b):\n    return a + b\n").unwrap();
    fs::write(dir.join("tests/test_add.py"), "from add import add\n\ndef test_add():\n    assert add(1, 2) == 3\n").unwrap();
    fs::write(dir.join(".test-audit-baseline.json"), "{\"version\":1,\"files\":{}}\n").unwrap();
    let script = referee_script(&dir);
    let tree = "{\"left_children\":[-1],\"right_children\":[-1],\"split_indices\":[0],\"split_conditions\":[1.0],\"default_left\":[0]}";
    let bundle = write_referee_bundle(&dir, "bundle.json", tree, "null", "0.5", "{\"python\":{\"tau_block\":0.7,\"tau_audit\":0.5}}");
    let bp = bundle.to_str().unwrap();
    // Without --verify: block tier fails.
    let out0 = Command::new(bin())
        .current_dir(&dir)
        .args(["--root", dir.to_str().unwrap(), "--check", "tests/test_add.py", "--model-bundle", bp])
        .output()
        .unwrap();
    assert_eq!(out0.status.code(), Some(1), "stdout={}", String::from_utf8_lossy(&out0.stdout));
    // With --verify: strong test refutes the block tier -> exit 0 with INFO line.
    let out = Command::new(bin())
        .current_dir(&dir)
        .env("TEST_AUDIT_VERIFY_SCRIPT", &script)
        .env("MOCK_MODE", "ok")
        .args([
            "--root", dir.to_str().unwrap(), "--check", "tests/test_add.py",
            "--model-bundle", bp, "--verify", "--verify-timeout", "30",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("INFO 1 model-flagged test(s) refuted by assertion kills (1 block->ok, 0 audit->ok)"), "stdout={stdout}");
    assert!(!stdout.contains("FAIL"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn referee_null_tau_block_language_audit_prioritized_in_verify() {
    let dir = std::env::temp_dir().join(format!("testaudit_referee_null_lang_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("App")).unwrap();
    fs::create_dir_all(dir.join("App.Tests")).unwrap();
    fs::create_dir_all(dir.join("src/__tests__")).unwrap();
    fs::write(
        dir.join("App/Calculator.cs"),
        "namespace App;\npublic class Calculator\n{\n    public int Add(int a, int b) => a + b;\n    public int Sub(int a, int b) => a - b;\n}\n",
    )
    .unwrap();
    fs::write(
        dir.join("App.Tests/CalcTests.cs"),
        "using Xunit;\nusing App;\nnamespace App.Tests\n{\n    public class CalcTests\n    {\n        private readonly Calculator _sut = new Calculator();\n        [Fact]\n        public void AddWorks()\n        {\n            Assert.Equal(3, _sut.Add(1, 2));\n        }\n    }\n}\n",
    )
    .unwrap();
    fs::write(
        dir.join("src/math.ts"),
        "export function add(a: number, b: number): number { return a + b; }\nexport function mul(a: number, b: number): number { return a * b; }\n",
    )
    .unwrap();
    fs::write(
        dir.join("src/__tests__/math.test.ts"),
        "import { describe, it, expect } from 'vitest';\nimport { add } from '../math';\ndescribe('math', () => {\n  it('adds', () => {\n    expect(add(1, 2)).toBe(3);\n    expect(add(2, 3)).toBe(5);\n  });\n});\n",
    )
    .unwrap();
    fs::write(dir.join(".test-audit-baseline.json"), "{\"version\":1,\"files\":{}}\n").unwrap();
    for args in [
        vec!["init", "-q", "-b", "main"],
        vec!["config", "user.email", "t@example.com"],
        vec!["config", "user.name", "t"],
        vec!["add", "-A"],
        vec!["commit", "-q", "-m", "base"],
    ] {
        let out = Command::new("git").current_dir(&dir).args(&args).output().unwrap();
        assert!(out.status.success(), "git {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
    }
    let cs_path = dir.join("App.Tests/CalcTests.cs");
    let cs = fs::read_to_string(&cs_path).unwrap().replace(
        "Assert.Equal(3, _sut.Add(1, 2));",
        "Assert.Equal(3, _sut.Add(1, 2)); // touched",
    );
    fs::write(&cs_path, cs).unwrap();
    let ts_path = dir.join("src/__tests__/math.test.ts");
    let ts = fs::read_to_string(&ts_path).unwrap().replace(
        "expect(add(2, 3)).toBe(5);",
        "expect(add(2, 3)).toBe(5); // touched",
    );
    fs::write(&ts_path, ts).unwrap();

    let script = referee_script(&dir);
    let tree = "{\"left_children\":[1,-1,-1],\"right_children\":[2,-1,-1],\"split_indices\":[0,0,0],\"split_conditions\":[0.9,1.3862943611198906,1.7346010553881056],\"default_left\":[0,0,0]}";
    let tau_by_lang = "{\"csharp\":{\"tau_block\":null,\"tau_audit\":0.5},\"typescript\":{\"tau_block\":0.90,\"tau_audit\":0.5}}";
    let bundle = write_referee_bundle(&dir, "bundle.json", tree, "null", "0.5", tau_by_lang);
    let log = std::env::temp_dir().join(format!("testaudit_referee_null_lang_log_{}.txt", std::process::id()));
    let _ = fs::remove_file(&log);
    // --diff HEAD makes compute_diff_select include the TypeScript record in model scoring;
    // check_mode's in_scope scan covers the C# test.
    let out = Command::new(bin())
        .current_dir(&dir)
        .env("TEST_AUDIT_VERIFY_SCRIPT", &script)
        .env("MOCK_MODE", "ok")
        .env("MOCK_LOG", &log)
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--check",
            "--model-bundle",
            bundle.to_str().unwrap(),
            "--verify",
            "--verify-top-k",
            "1",
            "--diff",
            "HEAD",
            "--show-unverified-audit",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={stderr}");
    let logged = fs::read_to_string(&log).unwrap_or_default();
    let got: Vec<&str> = logged.lines().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    assert_eq!(got, vec!["CalcTests::AddWorks"], "logged={logged}");
    assert!(
        stdout.contains("WARN src/__tests__/math.test.ts math > adds [model-audit] probability 0.850"),
        "stdout={stdout}"
    );
    assert!(stdout.contains("1 model audit warning(s)"), "stdout={stdout}");
    assert!(stdout.contains("(0 block->ok, 1 audit->ok)"), "stdout={stdout}");
    let _ = fs::remove_file(&log);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn report_json_verify_refutes_audit_and_explain_has_neutral_model_ok_hint() {
    let dir = temp_repo("report-refute");
    let _ = std::process::Command::new("git").args(["init", "-q", "-b", "main"]).current_dir(&dir).output();
    let _ = std::process::Command::new("git").args(["config", "user.email", "t@example.com"]).current_dir(&dir).output();
    let _ = std::process::Command::new("git").args(["config", "user.name", "t"]).current_dir(&dir).output();
    let _ = std::process::Command::new("git").args(["add", "-A"]).current_dir(&dir).output();
    let _ = std::process::Command::new("git").args(["commit", "-q", "-m", "base"]).current_dir(&dir).output();
    let script = referee_script(&dir);
    let tree = "{\"left_children\":[1,-1,-1],\"right_children\":[2,-1,-1],\"split_indices\":[0,0,0],\"split_conditions\":[0.5,0.4054651,1.38629436],\"default_left\":[0,0,0]}";
    let bundle = write_referee_bundle(&dir, "bundle.json", tree, "0.95", "0.70", "{}");

    // Without --explain: refuted audit is removed, verified/skipped/refuted_by_verify surfaced in JSON.
    let out = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &script)
        .env("MOCK_MODE", "ok")
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--model-bundle",
            bundle.to_str().unwrap(),
            "--verify",
            "--suite-rollup",
            "--json",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={stderr}");
    let v: serde_json::Value = serde_json::from_str(&stdout).expect("json");
    assert!(v["refuted_by_verify"].as_u64().unwrap() >= 1, "{v}");
    assert!(!v["verified"].as_array().unwrap().is_empty(), "{v}");
    assert!(v.get("skipped").and_then(|x| x.as_array()).is_some(), "{v}");
    assert!(
        v["findings"].as_array().unwrap().iter().all(|f| f["category"] != "model-audit"),
        "refuted audit should be dropped without --explain: {v}"
    );

    // With --explain: model-ok rows carry neutral hint, never "likely defective".
    let ok_bundle = write_referee_bundle(&dir, "ok_bundle.json", tree, "0.99", "0.95", "{}");
    let out_exp = Command::new(bin())
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--model-bundle",
            ok_bundle.to_str().unwrap(),
            "--explain",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out_exp.status.success(), "stderr={}", String::from_utf8_lossy(&out_exp.stderr));
    let arr: serde_json::Value = serde_json::from_slice(&out_exp.stdout).expect("json");
    let ok_rows: Vec<&serde_json::Value> = arr
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["category"] == "model-ok")
        .collect();
    assert!(!ok_rows.is_empty(), "{arr}");
    for r in ok_rows {
        assert_eq!(r["hint"], "below audit threshold (model-ok)", "{r}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn verify_script_auto_discovers_without_env_var() {
    let dir = temp_repo("autodiscover");
    let p = test_audit::verify::resolve_verify_script(&dir).expect("should auto-discover ml/verify_top_k.py");
    assert!(p.is_file(), "{}", p.display());
    assert!(p.ends_with("ml/verify_top_k.py"), "{}", p.display());
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn report_json_verified_only_drops_unverified_audits_keeps_verified_defect_and_skipped() {
    let dir = temp_repo("verified-only");
    let _ = std::process::Command::new("git").args(["init", "-q", "-b", "main"]).current_dir(&dir).output();
    let _ = std::process::Command::new("git").args(["config", "user.email", "t@example.com"]).current_dir(&dir).output();
    let _ = std::process::Command::new("git").args(["config", "user.name", "t"]).current_dir(&dir).output();
    let _ = std::process::Command::new("git").args(["add", "-A"]).current_dir(&dir).output();
    let _ = std::process::Command::new("git").args(["commit", "-q", "-m", "base"]).current_dir(&dir).output();
    let mock = write_mock_script(
        &dir,
        r#"#!/usr/bin/env python3
import json, sys
rows = [json.loads(l) for l in sys.stdin.read().splitlines() if l.strip()]
verified, skipped = [], []
for r in rows:
    if r["test_id"] == "test_smoke":
        verified.append({
            "file_path": r["file_path"],
            "test_id": r["test_id"],
            "test_selector": r.get("test_selector", r["test_id"]),
            "language": "python",
            "line": 3,
            "verdict": "verified_defect",
            "verdict_reason": "VACUOUS_ZERO_KILL",
            "sac_counts": {"S": 2, "A": 0, "C": 0},
            "surviving_diffs": [],
            "elapsed_s": 0.1,
        })
    else:
        skipped.append({"file_path": r["file_path"], "test_id": r["test_id"], "reason": "no_covered_mutants"})
print(json.dumps({"verified": verified, "skipped": skipped, "elapsed_s": 0.1}))
"#,
    );
    let tree = "{\"left_children\":[1,-1,-1],\"right_children\":[2,-1,-1],\"split_indices\":[0,0,0],\"split_conditions\":[0.5,0.4054651,1.38629436],\"default_left\":[0,0,0]}";
    let bundle = write_referee_bundle(&dir, "bundle.json", tree, "0.95", "0.70", "{}");
    let out = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--model-bundle",
            bundle.to_str().unwrap(),
            "--verify",
            "--verified-only",
            "--json",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={stderr}");
    let v: serde_json::Value = serde_json::from_str(&stdout).expect("json");
    let findings = v["findings"].as_array().unwrap();
    assert!(findings.iter().any(|f| f["rule"] == "verified-defect" && f["test"] == "test_smoke"), "{v}");
    assert!(findings.iter().all(|f| f["category"] != "model-audit"), "unverified audit must be dropped: {v}");
    assert_eq!(v["skipped"].as_array().unwrap().len(), 1, "{v}");
    assert_eq!(v["skipped"][0]["reason"], "no_covered_mutants", "{v}");
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn verify_suppresses_unverified_audit_by_default_and_demotes_crash_only() {
    let dir = temp_repo("verify-default-gate");
    fs::write(
        dir.join("tests/test_pricing.py"),
        "from pricing import discount\n\ndef test_smoke():\n    assert discount(120) is not None\n\ndef test_strong():\n    assert discount(120) == 108.0\n\ndef test_zero():\n    discount(120)\n",
    )
    .unwrap();
    fs::write(dir.join(".test-audit-baseline.json"), "{\"version\":1,\"files\":{}}\n").unwrap();
    let mock = write_mock_script(
        &dir,
        r#"#!/usr/bin/env python3
import json, sys
rows = [json.loads(l) for l in sys.stdin.read().splitlines() if l.strip()]
verified, skipped = [], []
for r in rows:
    if r["test_id"] == "test_smoke":
        verified.append({
            "file_path": r["file_path"],
            "test_id": r["test_id"],
            "test_selector": r.get("test_selector", r["test_id"]),
            "language": "python",
            "line": 3,
            "verdict": "verify_crash_only",
            "verdict_reason": "CRASH_ONLY_NO_SURVIVOR",
            "sac_counts": {"S": 0, "A": 0, "C": 3},
            "surviving_diffs": [],
            "elapsed_s": 0.1,
        })
    else:
        skipped.append({"file_path": r["file_path"], "test_id": r["test_id"], "reason": "no_covered_mutants"})
print(json.dumps({"verified": verified, "skipped": skipped, "elapsed_s": 0.1}))
"#,
    );
    let tree = "{\"left_children\":[1,-1,-1],\"right_children\":[2,-1,-1],\"split_indices\":[0,0,0],\"split_conditions\":[0.5,0.4054651,1.38629436],\"default_left\":[0,0,0]}";
    let bundle = write_referee_bundle(&dir, "bundle.json", tree, "0.95", "0.70", "{}");

    // Report --verify --json without --show-unverified-audit: suppresses skipped model-audit and crash-only, keeps py-no-assert.
    let out = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--model-bundle",
            bundle.to_str().unwrap(),
            "--verify",
            "--json",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_str(&stdout).expect("json");
    let findings = v.as_array().unwrap();
    assert!(findings.iter().any(|f| f["rule"] == "py-no-assert" && f["test"] == "test_zero"), "deterministic rule must stay active: {v}");
    assert!(findings.iter().all(|f| f["category"] != "model-audit"), "unverified model-audit must be suppressed by default under --verify: {v}");
    assert!(findings.iter().all(|f| f["rule"] != "verified-defect"), "crash-only must not promote to verified-defect: {v}");

    // With --show-unverified-audit: skipped model-audit row is surfaced.
    let out_show = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--model-bundle",
            bundle.to_str().unwrap(),
            "--verify",
            "--show-unverified-audit",
            "--json",
        ])
        .output()
        .unwrap();
    let v_show: serde_json::Value = serde_json::from_slice(&out_show.stdout).expect("json");
    assert!(v_show.as_array().unwrap().iter().any(|f| f["category"] == "model-audit" && f["test"] == "test_strong"), "{v_show}");

    // Check mode with only crash-only + skipped audit (remove test_zero): exits 0 with INFO crash-only line.
    fs::write(
        dir.join("tests/test_pricing.py"),
        "from pricing import discount\n\ndef test_smoke():\n    assert discount(120) is not None\n\ndef test_strong():\n    assert discount(120) == 108.0\n",
    )
    .unwrap();
    let chk = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--check",
            "--model-bundle",
            bundle.to_str().unwrap(),
            "--verify",
            "--strict-unverified",
        ])
        .output()
        .unwrap();
    let chk_out = String::from_utf8_lossy(&chk.stdout);
    assert_eq!(chk.status.code(), Some(0), "crash-only + skipped audit must exit 0: {chk_out}");
    assert!(chk_out.contains("[verify-crash-only]"), "stdout={chk_out}");
    assert!(!chk_out.contains("FAIL"), "stdout={chk_out}");
    let _ = fs::remove_dir_all(&dir);
}
