use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_test-audit");

fn fixture(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("test-audit-cli-{}-{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("tests")).unwrap();
    fs::write(dir.join("tests/test_add.py"), "def test_add():\n    assert add(1, 2) == 3\n").unwrap();
    fs::write(dir.join(".test-audit-baseline.json"), "{\"files\":{}}\n").unwrap();
    dir
}

fn serve_once(body: &'static str) -> (String, std::thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut data = Vec::new();
        let mut buf = [0u8; 4096];
        let mut content_len = 0usize;
        loop {
            let n = stream.read(&mut buf).unwrap_or(0);
            if n == 0 { break; }
            data.extend_from_slice(&buf[..n]);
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
        let pos = data.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let body_start = pos + 4;
        let request = String::from_utf8_lossy(&data[body_start..(body_start + content_len).min(data.len())]).into_owned();
        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
        stream.write_all(resp.as_bytes()).unwrap();
        stream.flush().unwrap();
        request
    });
    (format!("http://{}/v1/score", addr), handle)
}

fn run(dir: &PathBuf, url: &str) -> (i32, String) {
    let out = Command::new(BIN)
        .current_dir(dir)
        .args(["--root", dir.to_str().unwrap(), "--check", "tests/test_add.py", "--model-endpoint", url])
        .output()
        .unwrap();
    (out.status.code().unwrap(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

fn result_body(extra: &str) -> String {
    format!("{{\"results\":[{{\"file_path\":\"tests/test_add.py\",\"test_id\":\"test_add\",\"defect_probability\":0.42,\"category\":\"model-audit\"{}}}]}}", extra)
}

#[test]
fn check_with_model_audit_exits_zero_and_suppresses_by_default_until_opt_in() {
    let dir = fixture("audit");
    let body: &'static str = Box::leak(result_body(",\"tier\":\"audit\"").into_boxed_str());
    let (url, handle) = serve_once(body);
    let (code, out) = run(&dir, &url);
    let request = handle.join().unwrap();
    assert_eq!(code, 0, "{}", out);
    assert!(!out.contains("WARN tests/test_add.py test_add [model-audit]"), "unverified audit suppressed by default: {}", out);
    assert!(out.contains("0 model audit warning(s)"), "{}", out);
    assert!(request.contains("\"file_path\":\"tests/test_add.py\""), "{}", request);

    let (url2, handle2) = serve_once(body);
    let out2 = Command::new(BIN)
        .current_dir(&dir)
        .args(["--root", dir.to_str().unwrap(), "--check", "tests/test_add.py", "--model-endpoint", &url2, "--show-unverified-audit"])
        .output()
        .unwrap();
    handle2.join().unwrap();
    let s2 = format!("{}{}", String::from_utf8_lossy(&out2.stdout), String::from_utf8_lossy(&out2.stderr));
    assert_eq!(out2.status.code(), Some(0), "{}", s2);
    assert!(s2.contains("WARN tests/test_add.py test_add [model-audit]"), "{}", s2);
    assert!(s2.contains("1 model audit warning(s)"), "{}", s2);
}

#[test]
fn check_with_model_ok_exits_zero() {
    let dir = fixture("ok");
    let body: &'static str = Box::leak(result_body(",\"tier\":\"ok\"").into_boxed_str());
    let (url, handle) = serve_once(body);
    let (code, out) = run(&dir, &url);
    handle.join().unwrap();
    assert_eq!(code, 0, "{}", out);
    assert!(out.contains("0 model audit warning(s)"), "{}", out);
    assert!(!out.contains("WARN"), "{}", out);
}

#[test]
fn check_with_model_block_exits_one() {
    let dir = fixture("block");
    let body: &'static str = Box::leak(result_body(",\"tier\":\"block\"").into_boxed_str());
    let (url, handle) = serve_once(body);
    let (code, out) = run(&dir, &url);
    handle.join().unwrap();
    assert_eq!(code, 1, "{}", out);
    assert!(out.contains("model tier block"), "{}", out);
}

#[test]
fn check_with_model_schema_mismatch_exits_two() {
    let dir = fixture("schema");
    let body: &'static str = "{\"results\":[{\"file_path\":\"tests/test_add.py\",\"test_id\":\"test_add\",\"defect_probability\":0.42}]}";
    let (url, handle) = serve_once(body);
    let (code, out) = run(&dir, &url);
    handle.join().unwrap();
    assert_eq!(code, 2, "{}", out);
    assert!(out.contains("model response schema error") || out.contains("ERROR"), "{}", out);
}

#[test]
fn check_with_model_missing_test_id_exits_two() {
    let dir = fixture("missing");
    let body: &'static str = "{\"results\":[{\"file_path\":\"tests/test_add.py\",\"defect_probability\":0.42,\"category\":\"x\",\"tier\":\"audit\"}]}";
    let (url, handle) = serve_once(body);
    let (code, out) = run(&dir, &url);
    handle.join().unwrap();
    assert_eq!(code, 2, "{}", out);
    assert!(out.contains("model response schema error"), "{}", out);
}

#[test]
fn check_with_unreachable_model_endpoint_exits_two() {
    let dir = fixture("refused");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let (code, out) = run(&dir, &format!("http://{}/v1/score", addr));
    assert_eq!(code, 2, "{}", out);
    assert!(out.contains("model request failed"), "{}", out);
}

#[test]
fn model_tier_fast_auto_resolves_bundle() {
    let dir = fixture("tier_fast");
    let out = Command::new(BIN)
        .current_dir(&dir)
        .args(["--root", dir.to_str().unwrap(), "--check", "tests/test_add.py", "--model-tier", "fast"])
        .output()
        .unwrap();
    let combined = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let code = out.status.code().unwrap();
    assert!(code == 0 || code == 1, "expected 0/1 for --model-tier fast, got {code}: {combined}");
    assert!(combined.contains("model audit warning(s)") || combined.contains("model tier block"), "{combined}");
}

#[test]
fn model_tier_invalid_exits_two() {
    let dir = fixture("tier_bad");
    let out = Command::new(BIN)
        .current_dir(&dir)
        .args(["--root", dir.to_str().unwrap(), "--check", "tests/test_add.py", "--model-tier", "ultra"])
        .output()
        .unwrap();
    assert_eq!(out.status.code().unwrap(), 2);
    assert!(String::from_utf8_lossy(&out.stderr).contains("invalid --model-tier"));
}

#[test]
fn model_tier_cascade_missing_dir_exits_two() {
    let dir = fixture("tier_missing");
    let missing = dir.join("no_such_neural_dir");
    let out = Command::new(BIN)
        .current_dir(&dir)
        .args([
            "--root", dir.to_str().unwrap(),
            "--check", "tests/test_add.py",
            "--model-tier", "cascade",
            "--neural-model-dir", missing.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code().unwrap(), 2);
    assert!(String::from_utf8_lossy(&out.stderr).contains("--neural-model-dir directory not found"));
}

#[test]
fn model_tier_deep_fallback_script_protocol() {
    let dir = fixture("tier_deep");
    let model_dir = dir.join("neural_stub");
    fs::create_dir_all(&model_dir).unwrap();
    let stub = dir.join("stub_scorer.py");
    fs::write(
        &stub,
        "import json, sys\n\
         recs = json.load(sys.stdin)\n\
         out = [{'file_path': r['file_path'], 'test_id': r['test_id'], 'defect_probability': 0.91, 'category': 'model-audit', 'tier': 'audit'} for r in recs]\n\
         print(json.dumps(out))\n",
    ).unwrap();
    let out = Command::new(BIN)
        .current_dir(&dir)
        .env("TEST_AUDIT_NEURAL_SCRIPT", &stub)
        .args([
            "--root", dir.to_str().unwrap(),
            "--check", "tests/test_add.py",
            "--model-tier", "deep",
            "--neural-model-dir", model_dir.to_str().unwrap(),
            "--show-unverified-audit",
        ])
        .output()
        .unwrap();
    let combined = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let code = out.status.code().unwrap();
    // On default build (no `neural` feature), stub runs and emits audit warning;
    // on `--features neural` build, candle expects student.safetensors and exits 2 cleanly.
    if cfg!(feature = "neural") {
        assert_eq!(code, 2, "{combined}");
    } else {
        assert_eq!(code, 0, "{combined}");
        assert!(combined.contains("WARN tests/test_add.py test_add [model-audit]"), "{combined}");
    }
}
