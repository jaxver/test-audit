#![warn(clippy::all)]
//! Shared v4.0 `(S, A, C)` Verdict Algebra and cross-runner gate contracts.
//!
//! All four language drivers (Python, Rust, C#, TypeScript) and the diff/contract
//! engines speak these types so crash side effects, defensive guard fallthroughs,
//! silent early returns, and partial dependency cones are attributed uniformly.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SiteRole {
    Standard,
    /// Null/None, bounds, Option/Result unwrap, or precondition early-return/throw guard.
    DefensiveGuard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellOutcome {
    /// Test exited 0 while reaching the active mutant slot.
    Survived,
    /// Assertion failure, expected-error mismatch, OR guarded downstream exception
    /// triggered when mutating a `SiteRole::DefensiveGuard` site.
    AssertKill { via_guard_fallthrough: bool },
    /// Unguarded runtime exception, non-assertion panic, signal, or wall-clock timeout.
    CrashOrTimeout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InconclusiveReason {
    BaselineTestFailed,
    SchemataCompileFailed,
    MissingRuntimeEnv,
    GateBudgetExceeded,
}

impl InconclusiveReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            InconclusiveReason::BaselineTestFailed => "baseline_test_failed",
            InconclusiveReason::SchemataCompileFailed => "schemata_compile_failed",
            InconclusiveReason::MissingRuntimeEnv => "missing_runtime_env",
            InconclusiveReason::GateBudgetExceeded => "gate_budget_exceeded",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiffSiteVerdict {
    /// At least one reaching test produced `CellOutcome::AssertKill`.
    Killed { killer_test: String, probes_run: u32 },
    /// Blocking: Reached by >= 1 test, 0 `AssertKill`, and >= 1 `Survived`.
    PseudoTestedSurvived { reached_count: u32, probes_run: u32 },
    /// Blocking: Reached by >= 1 test, 0 `AssertKill`, 0 `Survived`, >= 1 `CrashOrTimeout`
    /// on a `SiteRole::Standard` site (smoke test crashed without asserting behavior).
    PseudoTestedCrashOnly { reached_count: u32, crashing_test: String },
    /// Blocking: 0 reaching tests AND reverse dependency cone was completely traced
    /// (or newly added symbol has 0 references in delta-T).
    UncoveredInScopedSuite,
    /// Advisory (non-blocking by default): 0 reaching tests, but test-target filtering
    /// skipped downstream cross-project / integration targets.
    UncoveredOutsideScope { skipped_targets: Vec<String> },
    /// Advisory (non-blocking): site could not be proved due to baseline failure or budget cap.
    VerificationInconclusive { reason: InconclusiveReason },
}

impl DiffSiteVerdict {
    pub fn is_blocking(&self, strict_cone: bool) -> bool {
        match self {
            DiffSiteVerdict::PseudoTestedSurvived { .. }
            | DiffSiteVerdict::PseudoTestedCrashOnly { .. }
            | DiffSiteVerdict::UncoveredInScopedSuite => true,
            DiffSiteVerdict::UncoveredOutsideScope { .. } => strict_cone,
            DiffSiteVerdict::Killed { .. }
            | DiffSiteVerdict::VerificationInconclusive { .. } => false,
        }
    }
}

/// Deterministic test-level verdicts for added/modified tests in delta-T,
/// evaluated even when delta-S is empty or killed by sibling tests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeltaTestVerdict {
    Ok,
    /// Blocking (static): 0 direct/helper/mock assertions and no expected-error wrapper (py/cs/rs/ts).
    CannotFailNoAssert,
    /// Blocking (dynamic baseline trace): test exited green (not marked skipped) while executing
    /// 0 assertions or 0 production frames despite static SUT references (catches guarded early returns).
    SilentEarlyReturn {
        prod_frames_hit: u32,
        assertions_executed: u32,
    },
}

impl DeltaTestVerdict {
    pub fn is_blocking(&self) -> bool {
        !matches!(self, DeltaTestVerdict::Ok)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConeCompleteness {
    /// Every reverse-dependent test target in the workspace cone is scheduled for baseline trace,
    /// OR the diff site resides in a newly added symbol with 0 references in delta-T and 0 external callers.
    Complete,
    /// Target caps (`--max-test-targets`, `--exclude-e2e`, or language filter) omitted >= 1 downstream suite.
    Partial { skipped_targets: Vec<String> },
}

/// Raw process/runner classification before `SiteRole::DefensiveGuard` attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RawProbeOutcome {
    Passed,
    AssertionFailure,
    /// Downstream exception type eligible for guard-fallthrough credit on `SiteRole::DefensiveGuard`
    /// (e.g. Python AttributeError/TypeError/IndexError/KeyError/ValueError,
    /// C# NullReferenceException/ArgumentNullException/ArgumentOutOfRangeException/IndexOutOfRangeException,
    /// Rust unwrap/index-out-of-bounds panic, TypeScript TypeError).
    GuardedDownstreamException,
    OtherCrash,
    TimedOut,
}

pub fn classify_raw_outcome(role: SiteRole, raw: RawProbeOutcome) -> CellOutcome {
    match raw {
        RawProbeOutcome::Passed => CellOutcome::Survived,
        RawProbeOutcome::AssertionFailure => CellOutcome::AssertKill {
            via_guard_fallthrough: false,
        },
        RawProbeOutcome::GuardedDownstreamException => match role {
            SiteRole::DefensiveGuard => CellOutcome::AssertKill {
                via_guard_fallthrough: true,
            },
            SiteRole::Standard => CellOutcome::CrashOrTimeout,
        },
        RawProbeOutcome::OtherCrash | RawProbeOutcome::TimedOut => CellOutcome::CrashOrTimeout,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeRecord {
    pub test_id: String,
    pub outcome: CellOutcome,
    pub elapsed_ms: u64,
}

/// Roll up per-test `(S, A, C)` probe outcomes for a single diff site into a `DiffSiteVerdict`.
pub fn rollup_site_verdict(
    role: SiteRole,
    reached_count: u32,
    probes: &[ProbeRecord],
    cone: &ConeCompleteness,
) -> DiffSiteVerdict {
    if reached_count == 0 {
        return match cone {
            ConeCompleteness::Complete => DiffSiteVerdict::UncoveredInScopedSuite,
            ConeCompleteness::Partial { skipped_targets } => {
                DiffSiteVerdict::UncoveredOutsideScope {
                    skipped_targets: skipped_targets.clone(),
                }
            }
        };
    }

    let probes_run = probes.len() as u32;
    if let Some(killer) = probes
        .iter()
        .find(|p| matches!(p.outcome, CellOutcome::AssertKill { .. }))
    {
        return DiffSiteVerdict::Killed {
            killer_test: killer.test_id.clone(),
            probes_run,
        };
    }

    if probes
        .iter()
        .any(|p| matches!(p.outcome, CellOutcome::Survived))
    {
        return DiffSiteVerdict::PseudoTestedSurvived {
            reached_count,
            probes_run,
        };
    }

    if let Some(crasher) = probes
        .iter()
        .find(|p| matches!(p.outcome, CellOutcome::CrashOrTimeout))
    {
        return match role {
            SiteRole::Standard => DiffSiteVerdict::PseudoTestedCrashOnly {
                reached_count,
                crashing_test: crasher.test_id.clone(),
            },
            SiteRole::DefensiveGuard => DiffSiteVerdict::VerificationInconclusive {
                reason: InconclusiveReason::GateBudgetExceeded,
            },
        };
    }

    DiffSiteVerdict::VerificationInconclusive {
        reason: InconclusiveReason::GateBudgetExceeded,
    }
}

/// Baseline micro-trace facts collected per test during Child #0 / Slot == 0 execution.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestTraceRecord {
    pub test_id: String,
    pub file_path: String,
    pub was_skipped: bool,
    pub passed: bool,
    pub baseline_ms: u64,
    #[serde(default)]
    pub reached_site_ids: Vec<u32>,
    #[serde(default)]
    pub prod_frames_hit: u32,
    #[serde(default)]
    pub assertions_executed: u32,
    #[serde(default)]
    pub traced_error_branches: u32,
    #[serde(default)]
    pub traced_negative_return_branches: u32,
    #[serde(default)]
    pub has_static_sut_ref: bool,
}

/// Compute the deterministic `DeltaTestVerdict` for a test in delta-T.
pub fn classify_delta_test(
    has_static_no_assert: bool,
    trace: Option<&TestTraceRecord>,
) -> DeltaTestVerdict {
    if has_static_no_assert {
        return DeltaTestVerdict::CannotFailNoAssert;
    }
    if let Some(t) = trace {
        if t.passed
            && !t.was_skipped
            && (t.assertions_executed == 0
                || (t.has_static_sut_ref && t.prod_frames_hit == 0))
        {
            return DeltaTestVerdict::SilentEarlyReturn {
                prod_frames_hit: t.prod_frames_hit,
                assertions_executed: t.assertions_executed,
            };
        }
    }
    DeltaTestVerdict::Ok
}

/// A single selected, non-arid mutation site in delta-S (at most 1 per changed line).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectedDiffSite {
    /// 1-indexed schemata slot identifier (0 is reserved for unmutated baseline / canary).
    pub site_id: u32,
    pub file_path: String,
    pub language: String,
    pub line: usize,
    pub col: usize,
    pub byte_span: [usize; 2],
    pub op: String,
    pub before: String,
    pub after: String,
    pub symbol: String,
    pub role: SiteRole,
    pub survival_score: f64,
}

/// Complete verification outcome for one selected diff site.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiteGateResult {
    pub site: SelectedDiffSite,
    pub verdict: DiffSiteVerdict,
    pub reached_tests: Vec<String>,
    pub probes: Vec<ProbeRecord>,
    pub elapsed_ms: u64,
}

/// Input bundle handed to a language runner (Python / Rust / C# / TypeScript).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageGatePlan {
    pub language: String,
    pub sites: Vec<SelectedDiffSite>,
    /// Sibling-inclusive baseline trace test files/targets (union of Stage A and Stage B).
    pub trace_test_files: Vec<String>,
    /// Stage A (Direct Fast Ring): PR-touched non-heavy tests + 1-hop stem/direct-import unit tests.
    #[serde(default)]
    pub stage_a_test_files: Vec<String>,
    /// Stage B (Outer Reverse Cone): multi-hop reverse-cone and heavy/property/integration tests.
    #[serde(default)]
    pub stage_b_test_files: Vec<String>,
    /// All non-generated delta-S production files for this language (used by contract tracing).
    #[serde(default)]
    pub delta_s_files: Vec<String>,
    /// Specific delta-T test identifiers (prioritized on SAPIENT ties and audited for SilentEarlyReturn).
    pub delta_test_ids: Vec<String>,
    pub cone: ConeCompleteness,
    /// Post-build wall-clock probe budget in milliseconds (default 60_000).
    pub gate_budget_ms: u64,
}

/// Output returned by a language runner after single-build schemata + baseline trace + warm probes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LanguageGateOutput {
    pub language: String,
    pub site_results: Vec<SiteGateResult>,
    pub test_traces: Vec<TestTraceRecord>,
    pub build_ms: u64,
    pub trace_ms: u64,
    pub probe_ms: u64,
    #[serde(default)]
    pub diagnostics: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_fallthrough_credits_defensive_guard_but_not_standard() {
        assert_eq!(
            classify_raw_outcome(
                SiteRole::DefensiveGuard,
                RawProbeOutcome::GuardedDownstreamException
            ),
            CellOutcome::AssertKill {
                via_guard_fallthrough: true
            }
        );
        assert_eq!(
            classify_raw_outcome(
                SiteRole::Standard,
                RawProbeOutcome::GuardedDownstreamException
            ),
            CellOutcome::CrashOrTimeout
        );
        assert_eq!(
            classify_raw_outcome(SiteRole::Standard, RawProbeOutcome::AssertionFailure),
            CellOutcome::AssertKill {
                via_guard_fallthrough: false
            }
        );
        assert_eq!(
            classify_raw_outcome(SiteRole::Standard, RawProbeOutcome::Passed),
            CellOutcome::Survived
        );
    }

    #[test]
    fn rollup_prefers_assert_kill_then_survived_then_crash_only() {
        let cone = ConeCompleteness::Complete;
        let killed = rollup_site_verdict(
            SiteRole::Standard,
            2,
            &[
                ProbeRecord {
                    test_id: "t_surv".into(),
                    outcome: CellOutcome::Survived,
                    elapsed_ms: 5,
                },
                ProbeRecord {
                    test_id: "t_kill".into(),
                    outcome: CellOutcome::AssertKill {
                        via_guard_fallthrough: false,
                    },
                    elapsed_ms: 6,
                },
            ],
            &cone,
        );
        assert_eq!(
            killed,
            DiffSiteVerdict::Killed {
                killer_test: "t_kill".into(),
                probes_run: 2
            }
        );
        assert!(!killed.is_blocking(false));

        let survived = rollup_site_verdict(
            SiteRole::Standard,
            2,
            &[
                ProbeRecord {
                    test_id: "t_crash".into(),
                    outcome: CellOutcome::CrashOrTimeout,
                    elapsed_ms: 4,
                },
                ProbeRecord {
                    test_id: "t_surv".into(),
                    outcome: CellOutcome::Survived,
                    elapsed_ms: 5,
                },
            ],
            &cone,
        );
        assert_eq!(
            survived,
            DiffSiteVerdict::PseudoTestedSurvived {
                reached_count: 2,
                probes_run: 2
            }
        );
        assert!(survived.is_blocking(false));

        let crash_only = rollup_site_verdict(
            SiteRole::Standard,
            1,
            &[ProbeRecord {
                test_id: "t_smoke".into(),
                outcome: CellOutcome::CrashOrTimeout,
                elapsed_ms: 9,
            }],
            &cone,
        );
        assert_eq!(
            crash_only,
            DiffSiteVerdict::PseudoTestedCrashOnly {
                reached_count: 1,
                crashing_test: "t_smoke".into()
            }
        );
        assert!(crash_only.is_blocking(false));

        let guard_timeout = rollup_site_verdict(
            SiteRole::DefensiveGuard,
            1,
            &[ProbeRecord {
                test_id: "t_slow".into(),
                outcome: CellOutcome::CrashOrTimeout,
                elapsed_ms: 500,
            }],
            &cone,
        );
        assert_eq!(
            guard_timeout,
            DiffSiteVerdict::VerificationInconclusive {
                reason: InconclusiveReason::GateBudgetExceeded
            }
        );
        assert!(!guard_timeout.is_blocking(true));
    }

    #[test]
    fn uncovered_splits_complete_vs_partial_cone_and_strict_flag() {
        let complete = rollup_site_verdict(SiteRole::Standard, 0, &[], &ConeCompleteness::Complete);
        assert_eq!(complete, DiffSiteVerdict::UncoveredInScopedSuite);
        assert!(complete.is_blocking(false));

        let partial = rollup_site_verdict(
            SiteRole::Standard,
            0,
            &[],
            &ConeCompleteness::Partial {
                skipped_targets: vec!["App.HeadlessE2E.Tests".into()],
            },
        );
        assert_eq!(
            partial,
            DiffSiteVerdict::UncoveredOutsideScope {
                skipped_targets: vec!["App.HeadlessE2E.Tests".into()]
            }
        );
        assert!(!partial.is_blocking(false));
        assert!(partial.is_blocking(true));
    }

    #[test]
    fn delta_test_catches_static_no_assert_and_dynamic_silent_early_return() {
        assert_eq!(
            classify_delta_test(true, None),
            DeltaTestVerdict::CannotFailNoAssert
        );

        // Guarded early return: test passed, not skipped, 0 assertions executed.
        let early_ret = TestTraceRecord {
            test_id: "CaptureVisualEvidence_MatchesConfiguredDirectory".into(),
            file_path: "UiScaleTests.cs".into(),
            was_skipped: false,
            passed: true,
            baseline_ms: 4,
            prod_frames_hit: 0,
            assertions_executed: 0,
            has_static_sut_ref: true,
            ..Default::default()
        };
        assert_eq!(
            classify_delta_test(false, Some(&early_ret)),
            DeltaTestVerdict::SilentEarlyReturn {
                prod_frames_hit: 0,
                assertions_executed: 0
            }
        );

        // Explicitly skipped test must not trigger SilentEarlyReturn.
        let skipped = TestTraceRecord {
            was_skipped: true,
            ..early_ret.clone()
        };
        assert_eq!(classify_delta_test(false, Some(&skipped)), DeltaTestVerdict::Ok);

        // Healthy test executing production code and assertions.
        let healthy = TestTraceRecord {
            prod_frames_hit: 3,
            assertions_executed: 2,
            ..early_ret
        };
        assert_eq!(classify_delta_test(false, Some(&healthy)), DeltaTestVerdict::Ok);

        // Pure helper/DTO test with no static SUT ref that executes assertions is Ok.
        let pure_unit = TestTraceRecord {
            passed: true,
            was_skipped: false,
            prod_frames_hit: 0,
            assertions_executed: 1,
            has_static_sut_ref: false,
            ..Default::default()
        };
        assert_eq!(classify_delta_test(false, Some(&pure_unit)), DeltaTestVerdict::Ok);
    }
}
