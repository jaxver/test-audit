use crate::dump::DumpRecord;
use crate::model::ModelFinding;
use crate::rules::ToolError;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Clone, Debug)]
pub struct VerifyConfig {
    pub top_k: usize,
    pub timeout_sec: u64,
    pub max_mutants: usize,
    pub scores_path: Option<PathBuf>,
    pub site_model: Option<PathBuf>,
    pub matrix_mode: bool,
    pub base_ref: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SacCounts {
    #[serde(rename = "S")]
    pub s: usize,
    #[serde(rename = "A")]
    pub a: usize,
    #[serde(rename = "C")]
    pub c: usize,
    #[serde(default)]
    pub vb_valid: usize,
    #[serde(default)]
    pub ret_valid: usize,
    #[serde(default)]
    pub del_assert_kills: usize,
    #[serde(default)]
    pub assert_kill_rate: Option<f64>,
    #[serde(default)]
    pub invalid: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurvivingDiff {
    pub file: String,
    pub line: usize,
    pub op: String,
    pub before: String,
    pub after: String,
    #[serde(default)]
    pub ripr_stage: Option<String>,
    #[serde(default)]
    pub ret_delta: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifyItem {
    pub file_path: String,
    pub test_id: String,
    #[serde(default)]
    pub test_selector: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub line: usize,
    pub verdict: String,
    #[serde(default)]
    pub verdict_reason: String,
    #[serde(default)]
    pub sac_counts: Option<SacCounts>,
    #[serde(default)]
    pub surviving_diffs: Vec<SurvivingDiff>,
    #[serde(default)]
    pub mutants_run: Option<usize>,
    #[serde(default)]
    pub early_exit: bool,
    #[serde(default)]
    pub elapsed_s: f64,
    #[serde(default)]
    pub ml_tier_in: Option<String>,
    #[serde(default)]
    pub final_tier: Option<String>,
    #[serde(default)]
    pub transition: Option<String>,
    #[serde(default)]
    pub cached: bool,
    #[serde(default)]
    pub probe_order_source: Option<String>,
    #[serde(default)]
    pub unchecked_outcomes: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VerifySkipped {
    #[serde(default)]
    pub file_path: String,
    #[serde(default)]
    pub test_id: String,
    #[serde(default)]
    pub reason: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VerifyResponse {
    #[serde(default)]
    pub verified: Vec<VerifyItem>,
    #[serde(default)]
    pub skipped: Vec<VerifySkipped>,
    #[serde(default)]
    pub elapsed_s: f64,
    #[serde(default)]
    pub redundant_tests: Vec<String>,
    #[serde(default)]
    pub unchecked_outcomes: Vec<String>,
    #[serde(default)]
    pub redundancy_valid: Option<bool>,
    #[serde(default)]
    pub matrix_complete: Option<bool>,
    #[serde(default)]
    pub redundancy_status: Option<String>,
}

#[derive(Serialize)]
struct VerifyInputRow<'a> {
    #[serde(flatten)]
    record: &'a DumpRecord,
    #[serde(skip_serializing_if = "Option::is_none")]
    defect_probability: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tier: Option<&'a str>,
}

pub fn resolve_verify_script(root: &Path) -> Result<PathBuf, ToolError> {
    if let Ok(env_path) = std::env::var("TEST_AUDIT_VERIFY_SCRIPT") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Ok(p);
        }
        return Err(ToolError(format!("TEST_AUDIT_VERIFY_SCRIPT not found: {}", p.display())));
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    candidates.push(root.join("ml/verify_top_k.py"));
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("ml/verify_top_k.py"));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..=3 {
            if let Some(d) = dir {
                candidates.push(d.join("ml/verify_top_k.py"));
                candidates.push(d.join("share/test-audit/ml/verify_top_k.py"));
                dir = d.parent();
            } else {
                break;
            }
        }
    }
    candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("ml/verify_top_k.py"));
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }
    Err(ToolError("verify script not found; set TEST_AUDIT_VERIFY_SCRIPT".into()))
}

pub fn format_surviving_diffs(diffs: &[SurvivingDiff]) -> String {
    let mut out = String::new();
    for d in diffs {
        out.push_str(&format!("\n  surviving {}:{} [{}]: `{}` -> `{}`", d.file, d.line, d.op, d.before, d.after));
    }
    out
}

pub fn summary_line(resp: &VerifyResponse) -> String {
    let mut defect = 0usize;
    let mut ok = 0usize;
    let mut crash_only = 0usize;
    let mut inconclusive = 0usize;
    for v in &resp.verified {
        match v.verdict.as_str() {
            "verified_defect" => defect += 1,
            "verified_ok" => ok += 1,
            "verify_crash_only" => crash_only += 1,
            _ => inconclusive += 1,
        }
    }
    if crash_only > 0 {
        format!(
            "test-audit: verified {} test(s) ({} defect, {} ok, {} crash-only, {} inconclusive, {} skipped)",
            resp.verified.len(),
            defect,
            ok,
            crash_only,
            inconclusive,
            resp.skipped.len()
        )
    } else {
        format!(
            "test-audit: verified {} test(s) ({} defect, {} ok, {} inconclusive, {} skipped)",
            resp.verified.len(),
            defect,
            ok,
            inconclusive,
            resp.skipped.len()
        )
    }
}

pub fn run_verify(
    root: &Path,
    records: &[DumpRecord],
    model_findings: &[ModelFinding],
    cfg: &VerifyConfig,
) -> Result<VerifyResponse, ToolError> {
    let script = resolve_verify_script(root)?;
    let python = std::env::var("TEST_AUDIT_PYTHON").unwrap_or_else(|_| "python3".into());
    let mut score_map: HashMap<(&str, &str), (f64, &str)> = HashMap::new();
    for mf in model_findings {
        score_map.insert((mf.file_path.as_str(), mf.test_id.as_str()), (mf.defect_probability, mf.tier.as_str()));
    }
    let mut payload = String::new();
    for rec in records {
        let (prob, tier) = match score_map.get(&(rec.file_path.as_str(), rec.test_id.as_str())) {
            Some((p, t)) => (Some(*p), Some(*t)),
            None => (None, None),
        };
        let row = VerifyInputRow {
            record: rec,
            defect_probability: prob,
            tier,
        };
        let line = serde_json::to_string(&row).map_err(|e| ToolError(e.to_string()))?;
        payload.push_str(&line);
        payload.push('\n');
    }
    let mut cmd = Command::new(&python);
    cmd.arg(&script)
        .arg("--root")
        .arg(root)
        .arg("--top-k")
        .arg(cfg.top_k.to_string())
        .arg("--timeout")
        .arg(cfg.timeout_sec.to_string())
        .arg("--max-mutants")
        .arg(cfg.max_mutants.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    if let Some(sp) = &cfg.scores_path {
        cmd.arg("--scores").arg(sp);
    }
    if let Some(sm) = &cfg.site_model {
        cmd.arg("--site-model").arg(sm);
    }
    if cfg.matrix_mode {
        cmd.arg("--matrix-mode");
    }
    if let Some(br) = &cfg.base_ref {
        cmd.arg("--base-ref").arg(br);
    }
    let mut child = cmd.spawn().map_err(|e| ToolError(format!("failed to spawn {} {}: {}", python, script.display(), e)))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(payload.as_bytes()).map_err(|e| ToolError(format!("failed to write verify input: {}", e)))?;
    }
    let out = child.wait_with_output().map_err(|e| ToolError(format!("verify failed: {}", e)))?;
    if !out.status.success() {
        return Err(ToolError(format!("verify exited with status {}", out.status)));
    }
    let text = String::from_utf8(out.stdout).map_err(|e| ToolError(format!("invalid UTF-8 from verify: {}", e)))?;
    serde_json::from_str::<VerifyResponse>(&text).map_err(|e| ToolError(format!("invalid JSON from verify: {}", e)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_counts_verdicts_and_skipped() {
        let resp = VerifyResponse {
            verified: vec![
                VerifyItem {
                    file_path: "a.py".into(),
                    test_id: "t1".into(),
                    test_selector: "a.py::t1".into(),
                    language: "python".into(),
                    line: 3,
                    verdict: "verified_defect".into(),
                    verdict_reason: "VACUOUS_ZERO_KILL".into(),
                    sac_counts: None,
                    surviving_diffs: vec![SurvivingDiff {
                        file: "s.py".into(),
                        line: 10,
                        op: "return-constant".into(),
                        before: "return x".into(),
                        after: "return None".into(),
                        ripr_stage: None,
                        ret_delta: None,
                    }],
                    mutants_run: None,
                    early_exit: false,
                    elapsed_s: 0.5,
                    ml_tier_in: None,
                    final_tier: None,
                    transition: None,
                    cached: false,
                    probe_order_source: None,
                    unchecked_outcomes: vec![],
                },
                VerifyItem {
                    file_path: "a.py".into(),
                    test_id: "t2".into(),
                    test_selector: "a.py::t2".into(),
                    language: "python".into(),
                    line: 9,
                    verdict: "verified_ok".into(),
                    verdict_reason: "VERIFIED_STRONG_NEGATIVE".into(),
                    sac_counts: None,
                    surviving_diffs: vec![],
                    mutants_run: Some(1),
                    early_exit: true,
                    elapsed_s: 0.4,
                    ml_tier_in: None,
                    final_tier: None,
                    transition: None,
                    cached: false,
                    probe_order_source: None,
                    unchecked_outcomes: vec![],
                },
            ],
            skipped: vec![VerifySkipped { file_path: "b.ts".into(), test_id: "t3".into(), reason: "missing_tool:stryker".into() }],
            elapsed_s: 0.9,
            redundant_tests: vec![],
            unchecked_outcomes: vec![],
            redundancy_valid: None,
            matrix_complete: None,
            redundancy_status: None,
        };
        assert_eq!(summary_line(&resp), "test-audit: verified 2 test(s) (1 defect, 1 ok, 0 inconclusive, 1 skipped)");
        let formatted = format_surviving_diffs(&resp.verified[0].surviving_diffs);
        assert!(formatted.contains("s.py:10 [return-constant]: `return x` -> `return None`"));
    }
}
