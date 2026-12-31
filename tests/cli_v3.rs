use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> String {
    env!("CARGO_BIN_EXE_test-audit").to_string()
}

fn temp_repo(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("testaudit_cli_v3_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("tests")).unwrap();
    dir
}

fn serve_once(body: &str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let body = body.to_string();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut data = Vec::new();
        let mut buf = [0u8; 4096];
        let mut content_len = 0usize;
        loop {
            let n = stream.read(&mut buf).unwrap_or(0);
            if n == 0 {
                break;
            }
            data.extend_from_slice(&buf[..n]);
            if content_len == 0 {
                if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&data[..pos]).to_lowercase();
                    for line in head.lines() {
                        if let Some(v) = line.strip_prefix("content-length:") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                    if data.len() >= pos + 4 + content_len {
                        break;
                    }
                }
            } else if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                if data.len() >= pos + 4 + content_len {
                    break;
                }
            }
        }
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).unwrap();
        stream.flush().unwrap();
    });
    format!("http://{}/v1/score", addr)
}

fn model_body() -> String {
    let rows = [
        ("test_totals", 0.61),
        ("test_more", 0.73),
    ];
    let items: Vec<String> = rows
        .iter()
        .map(|(tid, p)| {
            format!(
                "{{\"file_path\":\"tests/test_summary.py\",\"test_id\":\"{}\",\"defect_probability\":{},\"category\":\"model-audit\",\"tier\":\"audit\"}}",
                tid, p
            )
        })
        .collect();
    format!("{{\"results\":[{}]}}", items.join(","))
}

fn write_summary_fixture(dir: &Path, observe_currency: bool) {
    fs::write(
        dir.join("summary.py"),
        "def summary(total, tax, currency):\n    if total < 0:\n        return None\n    return {\"total\": total, \"tax\": tax, \"currency\": currency}\n",
    )
    .unwrap();
    let body = if observe_currency {
        "from summary import summary\n\ndef test_totals():\n    res = summary(1, 2, \"USD\")\n    assert res[\"total\"] == 1\n    assert res[\"tax\"] == 2\n    assert res[\"currency\"] == \"USD\"\n\ndef test_more():\n    res = summary(3, 4, \"EUR\")\n    assert res[\"total\"] == 3\n    assert res[\"tax\"] == 4\n    assert res[\"currency\"] == \"EUR\"\n"
    } else {
        "from summary import summary\n\ndef test_totals():\n    res = summary(1, 2, \"USD\")\n    assert res[\"total\"] == 1\n    assert res[\"tax\"] == 2\n\ndef test_more():\n    res = summary(3, 4, \"EUR\")\n    assert res[\"total\"] == 3\n    assert res[\"tax\"] == 4\n"
    };
    fs::write(dir.join("tests/test_summary.py"), body).unwrap();
}

#[test]
fn suite_rollup_suppresses_focused_sibling_audits_when_coverage_and_pressure_pass() {
    let dir = temp_repo("rollup_suppress");
    write_summary_fixture(&dir, true);
    let url = serve_once(&model_body());
    let out = Command::new(bin())
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--model-endpoint",
            &url,
            "--suite-rollup",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["suppressed_by_rollup"], 2);
    assert_eq!(v["sut_rollup"].as_array().unwrap().len(), 0);
    let model_defects: Vec<&serde_json::Value> = v["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["rule"] == "model-defect")
        .collect();
    assert!(model_defects.is_empty(), "expected suppression, got {:?}", model_defects);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn suite_rollup_retains_and_reports_exact_unobserved_fields() {
    let dir = temp_repo("rollup_retain");
    write_summary_fixture(&dir, false);
    let url = serve_once(&model_body());
    let out = Command::new(bin())
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--model-endpoint",
            &url,
            "--suite-rollup",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["suppressed_by_rollup"], 0);
    let rollups = v["sut_rollup"].as_array().unwrap();
    assert_eq!(rollups.len(), 1, "rollup={}", v["sut_rollup"]);
    assert_eq!(rollups[0]["unobserved_fields"], serde_json::json!(["currency"]));
    assert_eq!(rollups[0]["test_count"], 2);
    let model_defects: Vec<&serde_json::Value> = v["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["rule"] == "model-defect")
        .collect();
    assert_eq!(model_defects.len(), 2);

    let url2 = serve_once(&model_body());
    let text = Command::new(bin())
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--model-endpoint",
            &url2,
            "--suite-rollup",
        ])
        .output()
        .unwrap();
    assert_eq!(text.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&text.stderr));
    let stdout = String::from_utf8_lossy(&text.stdout);
    assert!(stdout.contains("field_cov="), "stdout={stdout}");
    assert!(stdout.contains("branch_pressure="), "stdout={stdout}");
    assert!(stdout.contains("unobserved_fields=[currency]"), "stdout={stdout}");
    let _ = fs::remove_dir_all(&dir);
}

fn surviving(file: &str, line: usize) -> test_audit::verify::SurvivingDiff {
    test_audit::verify::SurvivingDiff {
        file: file.to_string(),
        line,
        op: "return-constant".to_string(),
        before: "return x + 1".to_string(),
        after: "return None".to_string(),
        ripr_stage: None,
        ret_delta: None,
    }
}

fn verify_item(test_id: &str, diffs: Vec<test_audit::verify::SurvivingDiff>) -> test_audit::verify::VerifyItem {
    test_audit::verify::VerifyItem {
        file_path: "tests/test_calc.py".to_string(),
        test_id: test_id.to_string(),
        test_selector: format!("tests/test_calc.py::{}", test_id),
        language: "python".to_string(),
        line: 3,
        verdict: "verified_defect".to_string(),
        verdict_reason: "VACUOUS_ZERO_KILL".to_string(),
        sac_counts: None,
        surviving_diffs: diffs,
        mutants_run: Some(2),
        early_exit: false,
        elapsed_s: 0.1,
        ml_tier_in: None,
        final_tier: None,
        transition: None,
        cached: false,
        probe_order_source: None,
        unchecked_outcomes: vec![],
    }
}

#[test]
fn harden_ach_recommends_strategy_by_survivor_count() {
    let one = verify_item("test_one", vec![surviving("src/calc.py", 2)]);
    let report = test_audit::harden::build_harden_report(Path::new("."), &[one], None, None);
    assert_eq!(report.mode, "ach_harden");
    assert_eq!(report.ach_items.len(), 1);
    let item = &report.ach_items[0];
    assert_eq!(item.recommended_strategy, "value_assertion");
    assert_eq!(item.acceptance_contract, "Pass(HEAD) && AssertKill(m)");
    assert_eq!(item.sut_file_path, "src/calc.py");
    assert_eq!(item.sut_span, [2, 2]);
    assert!(report.jit_items.is_empty());

    let three = verify_item(
        "test_three",
        vec![
            surviving("src/calc.py", 2),
            surviving("src/calc.py", 5),
            surviving("src/calc.py", 9),
        ],
    );
    let report = test_audit::harden::build_harden_report(Path::new("."), &[three], None, None);
    assert_eq!(report.ach_items.len(), 1);
    assert_eq!(report.ach_items[0].recommended_strategy, "property_invariant");
    assert_eq!(report.ach_items[0].sut_span, [2, 9]);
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

fn commit_all(dir: &Path, msg: &str) {
    run_git(dir, &["add", "-A"]);
    run_git(dir, &["commit", "-q", "-m", msg]);
}

#[test]
fn harden_jit_catch_reads_base_and_head_excerpts_and_flags_new_files() {
    let dir = temp_repo("harden_git");
    fs::create_dir_all(dir.join("src")).unwrap();
    let _ = Command::new("git").args(["init", "-q", "-b", "main"]).current_dir(&dir).output();
    fs::write(dir.join("src/calc.py"), "def compute(x):\n    return x + 1\n").unwrap();
    fs::write(dir.join("tests/test_calc.py"), "def test_compute():\n    assert True\n").unwrap();
    commit_all(&dir, "base");
    fs::write(dir.join("src/calc.py"), "def compute(x):\n    return x + 2\n").unwrap();
    fs::write(dir.join("src/newmod.py"), "def fresh(x):\n    return x * 2\n").unwrap();
    commit_all(&dir, "head");

    let changed = verify_item("test_compute", vec![surviving("src/calc.py", 2)]);
    let added = verify_item("test_newmod", vec![surviving("src/newmod.py", 2)]);
    let report = test_audit::harden::build_harden_report(&dir, &[changed, added], None, Some("HEAD~1"));
    assert_eq!(report.mode, "jit_catch");
    assert!(report.ach_items.is_empty());
    assert_eq!(report.jit_items.len(), 2);

    let existing = &report.jit_items[0];
    assert_eq!(existing.base_ref, "HEAD~1");
    assert!(existing.existed_on_base);
    assert!(existing.base_sut_excerpt.contains("x + 1"), "base={}", existing.base_sut_excerpt);
    assert!(existing.head_sut_excerpt.contains("x + 2"), "head={}", existing.head_sut_excerpt);
    assert!(existing.guidance.contains("BASE(x)"), "guidance={}", existing.guidance);
    assert!(existing.guidance.contains("HEAD(x)"), "guidance={}", existing.guidance);
    assert!(existing.guidance.contains("HEAD_mutant(x)"), "guidance={}", existing.guidance);
    assert!(!existing.guidance.contains("blind") || existing.guidance.contains("instead of a blind Pass(HEAD)"));

    let fresh = &report.jit_items[1];
    assert!(!fresh.existed_on_base);
    assert!(fresh.base_sut_excerpt.is_empty());
    assert!(fresh.head_sut_excerpt.contains("x * 2"), "head={}", fresh.head_sut_excerpt);
    let _ = fs::remove_dir_all(&dir);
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
        "surviving_diffs": [{"file": r.get("sut_file_path") or "pricing.py", "line": 2, "op": "return-constant", "before": "return p * 0.9", "after": "return None"}],
        "probe_order_source": "site_pool",
        "unchecked_outcomes": ["tax"],
        "elapsed_s": 0.1,
    })
print(json.dumps({
    "verified": out,
    "skipped": [],
    "elapsed_s": 0.1,
    "redundant_tests": ["tests/test_pricing.py::test_extra"],
    "unchecked_outcomes": ["currency"],
}))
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
fn harden_json_written_from_verify_and_exposed_in_json_output() {
    let dir = temp_repo("harden_json");
    fs::write(dir.join("pricing.py"), "def discount(p):\n    if p > 100:\n        return p * 0.9\n    return p\n").unwrap();
    fs::write(
        dir.join("tests/test_pricing.py"),
        "from pricing import discount\n\ndef test_smoke():\n    assert discount(120) == 108.0\n",
    )
    .unwrap();
    let mock = mock_verify_script(&dir);
    let harden_path = dir.join("out/harden.json");
    let out = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args([
            "--root",
            dir.to_str().unwrap(),
            "--verify",
            "--harden-json",
            harden_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "stdout={} stderr={}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let text = fs::read_to_string(&harden_path).unwrap();
    let report: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(report["mode"], "ach_harden");
    let items = report["ach_items"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["test_id"], "test_smoke");
    assert_eq!(items[0]["recommended_strategy"], "value_assertion");
    assert_eq!(items[0]["acceptance_contract"], "Pass(HEAD) && AssertKill(m)");
    assert_eq!(items[0]["surviving_diffs"][0]["file"], "pricing.py");

    let json_out = Command::new(bin())
        .env("TEST_AUDIT_VERIFY_SCRIPT", &mock)
        .args(["--root", dir.to_str().unwrap(), "--verify", "--harden-json", harden_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(json_out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&json_out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert!(v["harden_report"]["ach_items"].is_array(), "json={}", v);
    assert_eq!(v["redundant_tests"], serde_json::json!(["tests/test_pricing.py::test_extra"]));
    let unchecked = v["unchecked_outcomes"].as_array().unwrap();
    assert!(unchecked.iter().any(|x| x == "currency"), "json={}", v);
    assert!(unchecked.iter().any(|x| x == "tax"), "json={}", v);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v3_cli_validates_thresholds_and_site_model() {
    let dir = temp_repo("v3_invalid");
    write_summary_fixture(&dir, true);
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--suite-rollup", "--rollup-min-field-cov", "1.5"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--suite-rollup", "--rollup-min-branch-pressure", "-0.1"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let out = Command::new(bin())
        .args(["--root", dir.to_str().unwrap(), "--verify", "--site-model", dir.join("missing.txt").to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let _ = fs::remove_dir_all(&dir);
}
