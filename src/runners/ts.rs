#![warn(clippy::all)]
//! Milestone 4.3: TypeScript warm Vite/Vitest transform host with disposable Node workers.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::rules::ToolError;
use crate::verdict::{
    DiffSiteVerdict, InconclusiveReason, LanguageGateOutput, LanguageGatePlan, RawProbeOutcome,
    SiteGateResult,
};

/// Maps a Node/Chai/Vitest error name (or timeout) into the shared raw probe outcome.
pub fn map_ts_exception(exception_name: Option<&str>, timed_out: bool) -> RawProbeOutcome {
    if timed_out {
        return RawProbeOutcome::TimedOut;
    }
    let Some(name) = exception_name.map(str::trim).filter(|s| !s.is_empty()) else {
        return RawProbeOutcome::Passed;
    };
    if name == "AssertionError"
        || name == "JestAssertionError"
        || name.ends_with("AssertionError")
    {
        return RawProbeOutcome::AssertionFailure;
    }
    if name == "TypeError" {
        return RawProbeOutcome::GuardedDownstreamException;
    }
    RawProbeOutcome::OtherCrash
}

fn missing_runtime_output(plan: &LanguageGatePlan, diag: &str) -> LanguageGateOutput {
    LanguageGateOutput {
        language: plan.language.clone(),
        site_results: plan
            .sites
            .iter()
            .map(|site| SiteGateResult {
                site: site.clone(),
                verdict: DiffSiteVerdict::VerificationInconclusive {
                    reason: InconclusiveReason::MissingRuntimeEnv,
                },
                reached_tests: Vec::new(),
                probes: Vec::new(),
                elapsed_ms: 0,
            })
            .collect(),
        test_traces: Vec::new(),
        build_ms: 0,
        trace_ms: 0,
        probe_ms: 0,
        diagnostics: vec![diag.to_string()],
    }
}

fn node_available() -> bool {
    Command::new("node")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Runs the TypeScript gate via the Node warm worker host (`ml/ts_gate_worker.mjs`).
pub fn run_ts_gate(root: &Path, plan: &LanguageGatePlan) -> Result<LanguageGateOutput, ToolError> {
    if !node_available() {
        return Ok(missing_runtime_output(plan, "missing_runtime_env: node"));
    }
    let script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("ml")
        .join("ts_gate_worker.mjs");
    if !script.is_file() {
        return Err(ToolError(format!(
            "ts gate worker script missing: {}",
            script.display()
        )));
    }
    let plan_json = serde_json::to_string(plan).map_err(|e| ToolError(e.to_string()))?;
    let mut child = Command::new("node")
        .arg(&script)
        .current_dir(root)
        .env("NODE_NO_WARNINGS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| ToolError(format!("failed to spawn ts gate worker: {}", e)))?;
    {
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| ToolError("ts gate worker stdin unavailable".into()))?;
        stdin
            .write_all(plan_json.as_bytes())
            .map_err(|e| ToolError(format!("failed to write plan to ts worker: {}", e)))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| ToolError(format!("ts gate worker failed: {}", e)))?;
    if !output.status.success() {
        return Err(ToolError(format!(
            "ts gate worker exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    let mut gate: LanguageGateOutput = serde_json::from_slice(&output.stdout)
        .map_err(|e| ToolError(format!("invalid ts gate worker output: {}", e)))?;
    gate.language = plan.language.clone();
    Ok(gate)
}
