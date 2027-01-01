#![warn(clippy::all)]
//! Milestone 4.4: Gate report schema and `--format agent-compact` single-line proof renderer.

use crate::contracts::{ContractClaimStripped, ContractViolation};
use crate::diff::{AssertionDelta, DeletedTestFinding};
use crate::rules::ToolError;
use crate::verdict::{DeltaTestVerdict, DiffSiteVerdict, SiteGateResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputFormat {
    Text,
    Json,
    AgentCompact,
}

impl OutputFormat {
    pub fn parse(s: &str) -> Result<Self, ToolError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "text" => Ok(OutputFormat::Text),
            "json" => Ok(OutputFormat::Json),
            "agent-compact" => Ok(OutputFormat::AgentCompact),
            other => Err(ToolError(format!(
                "unknown output format '{}': expected text, json, or agent-compact",
                other
            ))),
        }
    }
}

/// Policy controlling which finding categories fail the gate (exit code 1) vs warn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailOnPolicy {
    /// Deterministic structural defects (`cannot-fail-no-assert`, `silent-early-return`, `deleted-test`, `assertion-weakening`).
    pub structural: bool,
    /// Deterministic contract checks (`unexercised-contract`, `contract-claim-stripped`).
    pub contracts: bool,
    /// Diff-site surviving mutants (`PSEUDO_TESTED_DIFF` outcome=survived).
    pub survived: bool,
    /// Diff-site crash-only probes (`PSEUDO_TESTED_DIFF` outcome=crash_only).
    pub crash_only: bool,
    /// Diff-site zero-reach findings (`UNCOVERED_IN_SCOPED_SUITE`, plus `UNCOVERED_OUTSIDE_SCOPE` when `--strict-cone`).
    pub uncovered: bool,
}

impl FailOnPolicy {
    pub const fn all() -> Self {
        Self {
            structural: true,
            contracts: true,
            survived: true,
            crash_only: true,
            uncovered: true,
        }
    }

    pub const fn deterministic() -> Self {
        Self {
            structural: true,
            contracts: true,
            survived: false,
            crash_only: false,
            uncovered: false,
        }
    }

    pub const fn none() -> Self {
        Self {
            structural: false,
            contracts: false,
            survived: false,
            crash_only: false,
            uncovered: false,
        }
    }

    pub fn parse(spec: &str) -> Result<Self, ToolError> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(ToolError(
                "invalid --fail-on value '': expected all, deterministic, none, or comma-separated tiers (structural, contracts, survived, crash-only, uncovered)".to_string(),
            ));
        }
        let mut policy = Self::none();
        for raw_tok in trimmed.split(',') {
            let tok = raw_tok.trim().to_ascii_lowercase();
            match tok.as_str() {
                "all" => {
                    policy = Self::all();
                }
                "deterministic" => {
                    policy.structural = true;
                    policy.contracts = true;
                }
                "structural" => {
                    policy.structural = true;
                }
                "contracts" | "contract" => {
                    policy.contracts = true;
                }
                "survived" => {
                    policy.survived = true;
                }
                "crash-only" | "crash_only" => {
                    policy.crash_only = true;
                }
                "uncovered" => {
                    policy.uncovered = true;
                }
                "none" => {}
                other => {
                    return Err(ToolError(format!(
                        "unknown --fail-on tier '{}': expected all, deterministic, none, structural, contracts, survived, crash-only, or uncovered",
                        other
                    )));
                }
            }
        }
        Ok(policy)
    }
}

impl Default for FailOnPolicy {
    fn default() -> Self {
        Self::all()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaTestGateResult {
    pub file_path: String,
    pub test_id: String,
    pub line: usize,
    pub verdict: DeltaTestVerdict,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateReport {
    #[serde(default)]
    pub site_results: Vec<SiteGateResult>,
    #[serde(default)]
    pub delta_test_results: Vec<DeltaTestGateResult>,
    #[serde(default)]
    pub contract_violations: Vec<ContractViolation>,
    #[serde(default)]
    pub contract_renames: Vec<ContractClaimStripped>,
    #[serde(default)]
    pub assertion_weakening: Vec<AssertionDelta>,
    #[serde(default)]
    pub deleted_tests: Vec<DeletedTestFinding>,
    #[serde(default)]
    pub arid_suppressed: usize,
    #[serde(default)]
    pub wall_ms: u64,
    #[serde(default)]
    pub strict_cone: bool,
    #[serde(default)]
    pub fail_on: FailOnPolicy,
    #[serde(default)]
    pub diagnostics: Vec<String>,
}

impl GateReport {
    fn site_verdict_blocks(&self, verdict: &DiffSiteVerdict) -> bool {
        match verdict {
            DiffSiteVerdict::PseudoTestedSurvived { .. } => self.fail_on.survived,
            DiffSiteVerdict::PseudoTestedCrashOnly { .. } => self.fail_on.crash_only,
            DiffSiteVerdict::UncoveredInScopedSuite => self.fail_on.uncovered,
            DiffSiteVerdict::UncoveredOutsideScope { .. } => {
                self.strict_cone && self.fail_on.uncovered
            }
            DiffSiteVerdict::Killed { .. }
            | DiffSiteVerdict::VerificationInconclusive { .. } => false,
        }
    }

    pub fn has_blocking_failures(&self) -> bool {
        self.site_results
            .iter()
            .any(|r| self.site_verdict_blocks(&r.verdict))
            || (self.fail_on.structural
                && (self
                    .delta_test_results
                    .iter()
                    .any(|r| r.verdict.is_blocking())
                    || !self.assertion_weakening.is_empty()
                    || self.deleted_tests.iter().any(|d| !d.acknowledged)))
            || (self.fail_on.contracts
                && (!self.contract_violations.is_empty()
                    || self.contract_renames.iter().any(|r| !r.acknowledged)))
    }

    pub fn exit_code(&self) -> i32 {
        if self.has_blocking_failures() {
            1
        } else {
            0
        }
    }

    pub fn format_agent_compact(&self) -> String {
        let mut lines: Vec<String> = Vec::new();
        for sr in &self.site_results {
            let s = &sr.site;
            match &sr.verdict {
                DiffSiteVerdict::Killed { .. } => {}
                DiffSiteVerdict::PseudoTestedSurvived {
                    reached_count,
                    probes_run,
                } => {
                    let level = if self.fail_on.survived { "FAIL" } else { "WARN" };
                    let tests_summary = if sr.reached_tests.len() <= 5 {
                        sr.reached_tests.join(",")
                    } else {
                        format!(
                            "{},+{} more",
                            sr.reached_tests[..5].join(","),
                            sr.reached_tests.len() - 5
                        )
                    };
                    lines.push(format!(
                        "[{}] PSEUDO_TESTED_DIFF {}:{} `{}` -> `{}` (outcome=survived, reached={}, probes={}, ms={}, tests=[{}])",
                        level,
                        s.file_path,
                        s.line,
                        s.before,
                        s.after,
                        reached_count,
                        probes_run,
                        sr.elapsed_ms,
                        tests_summary
                    ));
                }
                DiffSiteVerdict::PseudoTestedCrashOnly {
                    reached_count,
                    crashing_test,
                } => {
                    let level = if self.fail_on.crash_only { "FAIL" } else { "WARN" };
                    lines.push(format!(
                        "[{}] PSEUDO_TESTED_DIFF {}:{} `{}` -> `{}` (outcome=crash_only, reached={}, probes={}, ms={}, crashing_test={})",
                        level,
                        s.file_path,
                        s.line,
                        s.before,
                        s.after,
                        reached_count,
                        sr.probes.len(),
                        sr.elapsed_ms,
                        crashing_test
                    ));
                }
                DiffSiteVerdict::UncoveredInScopedSuite => {
                    let level = if self.fail_on.uncovered { "FAIL" } else { "WARN" };
                    lines.push(format!(
                        "[{}] UNCOVERED_IN_SCOPED_SUITE {}:{} `{}` (cone=complete, callers_in_diff=0)",
                        level, s.file_path, s.line, s.symbol
                    ));
                }
                DiffSiteVerdict::UncoveredOutsideScope { skipped_targets } => {
                    let level = if self.strict_cone && self.fail_on.uncovered {
                        "FAIL"
                    } else {
                        "WARN"
                    };
                    let summary = if skipped_targets.len() <= 5 {
                        skipped_targets.join(",")
                    } else {
                        format!(
                            "{},+{} more",
                            skipped_targets[..5].join(","),
                            skipped_targets.len() - 5
                        )
                    };
                    lines.push(format!(
                        "[{}] UNCOVERED_OUTSIDE_SCOPE {}:{} `{}` (cone=partial, skipped_targets=[{}])",
                        level,
                        s.file_path,
                        s.line,
                        s.symbol,
                        summary
                    ));
                }
                DiffSiteVerdict::VerificationInconclusive { reason } => lines.push(format!(
                    "[INFO] VERIFICATION_INCONCLUSIVE {}:{} `{}` -> `{}` (reason={})",
                    s.file_path,
                    s.line,
                    s.before,
                    s.after,
                    reason.as_str()
                )),
            }
        }
        let structural_level = if self.fail_on.structural { "FAIL" } else { "WARN" };
        let contracts_level = if self.fail_on.contracts { "FAIL" } else { "WARN" };
        for dt in &self.delta_test_results {
            match &dt.verdict {
                DeltaTestVerdict::Ok => {}
                DeltaTestVerdict::CannotFailNoAssert => lines.push(format!(
                    "[{}] CANNOT_FAIL_NO_ASSERT {}:{} {}",
                    structural_level, dt.file_path, dt.line, dt.test_id
                )),
                DeltaTestVerdict::SilentEarlyReturn {
                    prod_frames_hit,
                    assertions_executed,
                } => lines.push(format!(
                    "[{}] SILENT_EARLY_RETURN {}:{} {} (prod_frames_hit={}, assertions_executed={})",
                    structural_level, dt.file_path, dt.line, dt.test_id, prod_frames_hit, assertions_executed
                )),
            }
        }
        for v in &self.contract_violations {
            lines.push(format!(
                "[{}] UNEXERCISED_CONTRACT {}:{} {} (class={}, claim={}, traced_error_branches={}, fault_mocks={})",
                contracts_level,
                v.file_path,
                v.line,
                v.test_id,
                v.class.as_str(),
                v.matched_claim,
                v.traced_error_branches,
                v.fault_mocks
            ));
        }
        for r in &self.contract_renames {
            let level = if r.acknowledged {
                "INFO"
            } else {
                contracts_level
            };
            lines.push(format!(
                "[{}] CONTRACT_CLAIM_STRIPPED {}:{} `{}` -> `{}` (stripped={}, body_sim={:.2})",
                level,
                r.file_path,
                r.line,
                r.base_test_id,
                r.head_test_id,
                r.stripped_claim,
                r.body_similarity
            ));
        }
        for a in &self.assertion_weakening {
            lines.push(format!(
                "[{}] ASSERTION_WEAKENED {}:0 {} ({})",
                structural_level,
                a.file_path,
                a.test_id,
                a.reasons.join(", ")
            ));
        }
        for d in &self.deleted_tests {
            let level = if d.acknowledged {
                "INFO"
            } else {
                structural_level
            };
            lines.push(format!(
                "[{}] TEST_DELETED {} {} (base_assertions={})",
                level, d.file_path, d.test_id, d.base_assertions
            ));
        }
        if !self.has_blocking_failures() {
            let killed = self
                .site_results
                .iter()
                .filter(|r| matches!(r.verdict, DiffSiteVerdict::Killed { .. }))
                .count();
            let warn = self
                .site_results
                .iter()
                .filter(|r| matches!(r.verdict, DiffSiteVerdict::UncoveredOutsideScope { .. }))
                .count();
            let ok_tests = self
                .delta_test_results
                .iter()
                .filter(|r| matches!(r.verdict, DeltaTestVerdict::Ok))
                .count();
            lines.push(format!(
                "[PASS] gate ok: diff_sites={}/{} killed ({} arid_suppressed, {} out_of_scope_warn), delta_tests={} ok, wall={}ms",
                killed,
                self.site_results.len(),
                self.arid_suppressed,
                warn,
                ok_tests,
                self.wall_ms
            ));
        }
        lines.join("\n")
    }

    pub fn format_text(&self) -> String {
        let mut lines: Vec<String> = Vec::new();
        let structural_tag = if self.fail_on.structural { "FAIL" } else { "WARN" };
        for a in &self.assertion_weakening {
            lines.push(format!(
                "{} test-audit - {} [diff-assertion-weakened] {} ({})",
                structural_tag,
                a.file_path,
                a.test_id,
                a.reasons.join(", ")
            ));
        }
        for d in &self.deleted_tests {
            if d.acknowledged {
                let ack = d.acknowledgement.as_deref().unwrap_or("Assert-Weakened:");
                lines.push(format!(
                    "INFO {} {} [diff-test-deleted-acknowledged] {}",
                    d.file_path, d.test_id, ack
                ));
            } else {
                lines.push(format!(
                    "{} test-audit - {} [diff-test-deleted] {} (base assertions: {})",
                    structural_tag, d.file_path, d.test_id, d.base_assertions
                ));
            }
        }
        let compact = self.format_agent_compact();
        for line in compact.lines() {
            if line.starts_with("[FAIL] ASSERTION_WEAKENED ")
                || line.starts_with("[WARN] ASSERTION_WEAKENED ")
                || line.starts_with("[FAIL] TEST_DELETED ")
                || line.starts_with("[WARN] TEST_DELETED ")
                || line.starts_with("[INFO] TEST_DELETED ")
            {
                continue;
            }
            lines.push(line.to_string());
        }
        lines.join("\n")
    }

    pub fn to_json_pretty(&self) -> Result<String, ToolError> {
        serde_json::to_string_pretty(self).map_err(|e| ToolError(e.to_string()))
    }
}
