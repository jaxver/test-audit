use crate::dump::DumpRecord;
use crate::rules::ToolError;
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[derive(Serialize)]
struct ModelRequest<'a> {
    records: &'a [DumpRecord],
}

#[derive(Deserialize)]
struct ModelResponse {
    results: Vec<ModelResult>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ReasonTag {
    pub feature: String,
    pub label: String,
    pub contribution: f64,
}

#[derive(Deserialize)]
struct ModelResult {
    file_path: String,
    test_id: String,
    defect_probability: f64,
    category: String,
    tier: String,
    #[serde(default)]
    reasons: Vec<ReasonTag>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ModelFinding {
    pub file_path: String,
    pub test_id: String,
    pub defect_probability: f64,
    pub category: String,
    pub tier: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<ReasonTag>,
}

pub fn evaluate(url: &str, records: &[DumpRecord]) -> Result<Vec<ModelFinding>, ToolError> {
    evaluate_with_timeout(url, records, Duration::from_secs(30))
}

pub fn evaluate_with_timeout(url: &str, records: &[DumpRecord], timeout: Duration) -> Result<Vec<ModelFinding>, ToolError> {
    let mut out = Vec::new();
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .build();
    let agent: ureq::Agent = config.into();
    for chunk in records.chunks(32) {
        let payload = serde_json::to_string(&ModelRequest { records: chunk })
            .map_err(|e| ToolError(format!("model request serialization failed: {}", e)))?;
        let mut resp = agent.post(url)
            .header("Content-Type", "application/json")
            .send(payload)
            .map_err(|e| ToolError(format!("model request failed: {}", e)))?;
        let body = resp.body_mut().read_to_string()
            .map_err(|e| ToolError(format!("model response read failed: {}", e)))?;
        let parsed: ModelResponse = serde_json::from_str(&body)
            .map_err(|e| ToolError(format!("model response schema error: {}", e)))?;
        for r in parsed.results {
            if !r.defect_probability.is_finite() || r.defect_probability < 0.0 || r.defect_probability > 1.0 {
                return Err(ToolError("model response schema error: defect_probability out of range".into()));
            }
            if r.file_path.is_empty() || r.test_id.is_empty() {
                return Err(ToolError("model response schema error: empty file_path or test_id".into()));
            }
            if !matches!(r.tier.as_str(), "ok" | "audit" | "block") {
                return Err(ToolError(format!("model response schema error: unknown tier {}", r.tier)));
            }
            out.push(ModelFinding {
                file_path: r.file_path,
                test_id: r.test_id,
                defect_probability: r.defect_probability,
                category: r.category,
                tier: r.tier,
                reasons: r.reasons,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn rec(i: usize) -> DumpRecord {
        DumpRecord {
            schema_version: 2,
            extractor_version: "2.2".into(),
            repo_id: "demo".into(),
            test_id: format!("test_{}", i),
            test_selector: format!("tests/test_{}.py::test_{}", i, i),
            language: "python".into(),
            file_path: format!("tests/test_{}.py", i),
            span: [1, 2],
            test_code_normalized: "def test_fn():\n    assert x == 1".into(),
            inlined_helpers: vec![],
            helper_line_spans: vec![],
            diff_reason: None,
            resolved_sut: vec![],
            resolved_sut_callees: vec![],
            module_ids: vec![format!("tests/test_{}.py", i)],
            module_id: format!("tests/test_{}.py", i),
            module_resolved: false,
            sut_file_path: None,
            sut_line_span: None,
            static_signals: crate::dump::StaticSignals { assertions: 1, mock_setups: 0, mock_verifies: 0, cannot_fail: false, rules: vec![] },
            taint_signals: crate::dump::TaintSignals::default(),
            assertion_sites: Vec::new(),
        }
    }

    fn handle_request(stream: &mut std::net::TcpStream) -> serde_json::Value {
        let mut data = Vec::new();
        let mut buf = [0u8; 4096];
        let mut header_end = None;
        let mut content_len = 0usize;
        loop {
            let n = stream.read(&mut buf).unwrap_or(0);
            if n == 0 { break; }
            data.extend_from_slice(&buf[..n]);
            if header_end.is_none() {
                if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = Some(pos + 4);
                    let headers = String::from_utf8_lossy(&data[..pos]).to_lowercase();
                    for line in headers.lines() {
                        if let Some(v) = line.strip_prefix("content-length:") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
            if let Some(he) = header_end {
                if data.len() >= he + content_len { break; }
            }
        }
        let he = header_end.unwrap_or(0);
        let body = &data[he..(he + content_len).min(data.len())];
        serde_json::from_slice(body).unwrap()
    }

    #[test]
    fn model_endpoint_batches_and_parses_with_local_listener() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let mut sizes = Vec::new();
            let mut all_ids = Vec::new();
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let req = handle_request(&mut stream);
                let records = req["records"].as_array().unwrap();
                sizes.push(records.len());
                let mut results = Vec::new();
                for r in records {
                    let id = r["test_id"].as_str().unwrap().to_string();
                    all_ids.push(id.clone());
                    let fp = r["file_path"].as_str().unwrap().to_string();
                    let prob = if id == "test_0" { 0.95 } else { 0.1 };
                    results.push(serde_json::json!({
                        "file_path": fp,
                        "test_id": id,
                        "defect_probability": prob,
                        "category": "suspicious",
                        "tier": if id == "test_0" { "audit" } else { "ok" }
                    }));
                }
                let body = serde_json::to_string(&serde_json::json!({"results": results})).unwrap();
                let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                stream.write_all(resp.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
            (sizes, all_ids)
        });
        let records: Vec<DumpRecord> = (0..33).map(rec).collect();
        let url = format!("http://{}/score", addr);
        let findings = evaluate(&url, &records).unwrap();
        let (sizes, ids) = handle.join().unwrap();
        assert_eq!(sizes, vec![32, 1]);
        assert_eq!(ids.len(), 33);
        assert_eq!(findings.len(), 33);
        let high: Vec<_> = findings.iter().filter(|f| f.defect_probability >= 0.9).collect();
        assert_eq!(high.len(), 1);
        assert_eq!(high[0].test_id, "test_0");
        assert_eq!(high[0].category, "suspicious");
        assert_eq!(high[0].tier, "audit");
        assert_eq!(findings[1].tier, "ok");
    }

    fn one_response_server(body: String) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = handle_request(&mut stream);
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
            stream.write_all(resp.as_bytes()).unwrap();
            stream.flush().unwrap();
        });
        (format!("http://{}/v1/score", addr), handle)
    }

    #[test]
    fn model_endpoint_unknown_tier_is_schema_error() {
        let (url, handle) = one_response_server(
            r#"{"results":[{"file_path":"tests/test_0.py","test_id":"test_0","defect_probability":0.5,"category":"x","tier":"warn"}]}"#.into());
        let err = evaluate(&url, &[rec(0)]);
        handle.join().unwrap();
        assert!(err.is_err());
        assert!(err.unwrap_err().0.contains("unknown tier"));
    }

    #[test]
    fn model_endpoint_missing_test_id_is_schema_error() {
        let (url, handle) = one_response_server(
            r#"{"results":[{"file_path":"tests/test_0.py","defect_probability":0.5,"category":"x","tier":"audit"}]}"#.into());
        let err = evaluate(&url, &[rec(0)]);
        handle.join().unwrap();
        assert!(err.is_err());
    }

    #[test]
    fn model_endpoint_timeout_is_returned() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = handle_request(&mut stream);
            std::thread::sleep(Duration::from_millis(400));
            drop(stream);
        });
        let err = evaluate_with_timeout(&format!("http://{}/v1/score", addr), &[rec(0)], Duration::from_millis(80));
        handle.join().unwrap();
        assert!(err.is_err());
    }

    #[test]
    fn model_endpoint_schema_error_is_returned() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = handle_request(&mut stream);
            let body = "{\"bad\": []}";
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
            stream.write_all(resp.as_bytes()).unwrap();
        });
        let records = vec![rec(0)];
        let err = evaluate(&format!("http://{}/score", addr), &records);
        handle.join().unwrap();
        assert!(err.is_err());
    }
}
