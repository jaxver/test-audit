use std::path::Path;
use std::slice::from_ref;

use test_audit::contracts::{
    ast_token_jaccard, count_fault_doubles, detect_contract_claim_stripped, extract_contract_claims,
    verify_contracts, ContractClass,
};
use test_audit::diff::{AssertionDelta, DeletedTestFinding};
use test_audit::dump::{DumpRecord, StaticSignals, TaintSignals};
use test_audit::gate_report::{DeltaTestGateResult, FailOnPolicy, GateReport, OutputFormat};
use test_audit::verdict::{
    CellOutcome, DeltaTestVerdict, DiffSiteVerdict, InconclusiveReason, ProbeRecord,
    SelectedDiffSite, SiteGateResult, SiteRole, TestTraceRecord,
};

fn mk(file: &str, test_id: &str, lang: &str, code: &str) -> DumpRecord {
    DumpRecord {
        schema_version: 4,
        extractor_version: "3.2".into(),
        repo_id: "repo".into(),
        test_id: test_id.into(),
        test_selector: test_id.into(),
        language: lang.into(),
        file_path: file.into(),
        span: [10, 20],
        test_code_normalized: code.into(),
        inlined_helpers: vec![],
        helper_line_spans: vec![],
        diff_reason: None,
        resolved_sut: vec![],
        resolved_sut_callees: vec![],
        module_ids: vec![],
        module_id: String::new(),
        module_resolved: false,
        sut_file_path: None,
        sut_line_span: None,
        static_signals: StaticSignals {
            assertions: 1,
            mock_setups: 0,
            mock_verifies: 0,
            cannot_fail: false,
            rules: vec![],
        },
        taint_signals: TaintSignals::default(),
        assertion_sites: vec![],
    }
}

fn trace(file: &str, test_id: &str) -> TestTraceRecord {
    TestTraceRecord {
        test_id: test_id.into(),
        file_path: file.into(),
        passed: true,
        ..Default::default()
    }
}

const F33_ID: &str = "test_sidecar_writes_are_atomic_and_do_not_mutate_aggregate_revision";
const F33_CODE: &str = "def test_sidecar_writes_are_atomic_and_do_not_mutate_aggregate_revision():\n    rev = sidecar.write(payload)\n    assert rev == 1\n";

#[test]
fn f33_atomic_claim_without_fault_trace_or_doubles_is_violation() {
    let rec = mk("src/sidecar.py", F33_ID, "python", F33_CODE);
    let tr = trace("src/sidecar.py", F33_ID);
    let violations = verify_contracts(from_ref(&rec), &[tr]);
    assert_eq!(violations.len(), 1);
    let v = &violations[0];
    assert_eq!(v.class, ContractClass::StrictFault);
    assert_eq!(v.matched_claim, "atomic");
    assert_eq!(v.traced_error_branches, 0);
    assert_eq!(v.fault_mocks, 0);
    assert_eq!(v.line, 10);

    let claims = extract_contract_claims(F33_ID, F33_CODE);
    assert_eq!(claims[0].class, ContractClass::StrictFault);
    assert_eq!(claims[0].token, "atomic");

    let report = GateReport {
        contract_violations: violations,
        wall_ms: 5,
        ..empty_report()
    };
    let line = report.format_agent_compact();
    assert_eq!(
        line,
        format!(
            "[FAIL] UNEXERCISED_CONTRACT src/sidecar.py:10 {} (class=strict_fault, claim=atomic, traced_error_branches=0, fault_mocks=0)",
            F33_ID
        )
    );
    assert!(report.has_blocking_failures());
    assert_eq!(report.exit_code(), 1);
}

fn empty_report() -> GateReport {
    GateReport {
        site_results: vec![],
        delta_test_results: vec![],
        contract_violations: vec![],
        contract_renames: vec![],
        assertion_weakening: vec![],
        deleted_tests: vec![],
        arid_suppressed: 0,
        wall_ms: 0,
        strict_cone: false,
        fail_on: Default::default(),
        diagnostics: vec![],
    }
}

#[test]
fn f33_passes_with_fault_double_or_traced_error_branch() {
    let code = "def test_sidecar_writes_are_atomic_and_do_not_mutate_aggregate_revision(monkeypatch):\n    monkeypatch.setattr(writer, \"write\", raising_write)\n    rev = sidecar.write(payload)\n    assert rev == 1\n";
    assert!(count_fault_doubles("python", code, &[]) >= 1);
    let rec = mk("src/sidecar.py", F33_ID, "python", code);
    let tr = trace("src/sidecar.py", F33_ID);
    assert!(verify_contracts(&[rec], &[tr]).is_empty());

    let rec2 = mk("src/sidecar.py", F33_ID, "python", F33_CODE);
    let mut tr2 = trace("src/sidecar.py", F33_ID);
    tr2.traced_error_branches = 1;
    assert!(verify_contracts(&[rec2], &[tr2]).is_empty());
}

#[test]
fn validation_claims_pass_on_negative_branches_or_static_negative_assert() {
    // Static negative assertion on SUT return.
    let rec = mk(
        "src/auth.py",
        "test_rejects_invalid_payload",
        "python",
        "def test_rejects_invalid_payload():\n    res = validate(payload)\n    assert res.is_valid is False\n",
    );
    let mut rec = rec;
    rec.taint_signals.sut_ret_value_assert_count = 1;
    let tr = trace("src/auth.py", "test_rejects_invalid_payload");
    assert!(verify_contracts(&[rec], &[tr]).is_empty());

    // Negative return branch metric.
    let rec2 = mk(
        "src/auth.py",
        "test_bound_scope_denies_other_event",
        "python",
        "def test_bound_scope_denies_other_event():\n    res = run(event)\n    assert res.status == 403\n",
    );
    let mut tr2 = trace("src/auth.py", "test_bound_scope_denies_other_event");
    tr2.traced_negative_return_branches = 2;
    assert!(verify_contracts(&[rec2], &[tr2]).is_empty());

    // Positive-only acceptance path claiming a validation contract fails.
    let rec3 = mk(
        "src/auth.py",
        "test_rejects_invalid_payload",
        "python",
        "def test_rejects_invalid_payload():\n    res = validate(payload)\n    assert res.ok\n",
    );
    let mut rec3 = rec3;
    rec3.taint_signals.sut_ret_value_assert_count = 1;
    let tr3 = trace("src/auth.py", "test_rejects_invalid_payload");
    let violations = verify_contracts(&[rec3], &[tr3]);
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].class, ContractClass::ValidationClaim);
    assert_eq!(violations[0].matched_claim, "rejects");
}

#[test]
fn camel_case_and_compound_claims_are_extracted() {
    let claims = extract_contract_claims(
        "test_partial_write_rolls_back_on_timeout_and_rejects_unauthorized",
        "",
    );
    let tokens: Vec<(ContractClass, &str)> =
        claims.iter().map(|c| (c.class, c.token.as_str())).collect();
    assert!(tokens.contains(&(ContractClass::StrictFault, "partial_write")));
    assert!(tokens.contains(&(ContractClass::StrictFault, "rolls_back")));
    assert!(tokens.contains(&(ContractClass::StrictFault, "timeout")));
    assert!(tokens.contains(&(ContractClass::ValidationClaim, "rejects")));
    assert!(tokens.contains(&(ContractClass::ValidationClaim, "unauthorized")));
    // StrictFault claims are ordered before ValidationClaim claims.
    let first_validation = claims
        .iter()
        .position(|c| c.class == ContractClass::ValidationClaim)
        .unwrap();
    let last_strict = claims
        .iter()
        .rposition(|c| c.class == ContractClass::StrictFault)
        .unwrap();
    assert!(last_strict < first_validation);

    let camel = extract_contract_claims("PartialWriteRollsBackTimedOut", "");
    let camel_tokens: Vec<&str> = camel.iter().map(|c| c.token.as_str()).collect();
    assert!(camel_tokens.contains(&"partial_write"));
    assert!(camel_tokens.contains(&"rolls_back"));
    assert!(camel_tokens.contains(&"timed_out"));

    let neg = extract_contract_claims("test_negative_lap_count", "");
    assert_eq!(neg[0].class, ContractClass::ValidationClaim);
    assert!(neg[0].token.starts_with("negative_"));
}

#[test]
fn rename_guard_catches_stripped_claim_and_respects_trailer() {
    let base = mk(
        "src/sidecar.py",
        "test_sidecar_writes_are_atomic",
        "python",
        "def test_sidecar_writes_are_atomic():\n    rev = writer.write(1)\n    assert rev == 1\n",
    );
    let head = mk(
        "src/sidecar.py",
        "test_sidecar_writes_ok",
        "python",
        "def test_sidecar_writes_ok():\n    rev = writer.write(1)\n    assert rev == 1\n",
    );
    let sim = ast_token_jaccard(&base.test_code_normalized, &head.test_code_normalized);
    assert!(sim >= 0.70, "sim={sim}");

    let stripped = detect_contract_claim_stripped(from_ref(&base), from_ref(&head), &[], &[], None);
    assert_eq!(stripped.len(), 1);
    let s = &stripped[0];
    assert_eq!(s.base_test_id, "test_sidecar_writes_are_atomic");
    assert_eq!(s.head_test_id, "test_sidecar_writes_ok");
    assert_eq!(s.stripped_claim, "atomic");
    assert!(s.body_similarity >= 0.70);
    assert!(!s.acknowledged);

    let acked = detect_contract_claim_stripped(
        &[base],
        &[head],
        &[],
        &[],
        Some("Contract-Renamed: guard moved to integration test"),
    );
    assert_eq!(acked.len(), 1);
    assert!(acked[0].acknowledged);
    assert!(acked[0].acknowledgement.is_some());

    let report = GateReport {
        contract_renames: stripped,
        ..empty_report()
    };
    assert!(report.has_blocking_failures());
    let ack_report = GateReport {
        contract_renames: acked,
        ..empty_report()
    };
    assert!(!ack_report.has_blocking_failures());
}

#[test]
fn trailer_extraction_reads_head_commit_message() {
    let dir = std::env::temp_dir().join(format!("testaudit_m44_trailer_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let run = |args: &[&str]| {
        std::process::Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(args)
            .output()
            .unwrap();
    };
    run(&["init", "-q"]);
    run(&["config", "user.email", "a@b.c"]);
    run(&["config", "user.name", "Test"]);
    std::fs::write(dir.join("x.txt"), "x").unwrap();
    run(&["add", "x.txt"]);
    run(&["commit", "-q", "-m", "init\n\nContract-Renamed: moved to integration"]);
    let trailer = test_audit::contracts::extract_contract_renamed_trailer(Path::new(&dir));
    assert_eq!(
        trailer.as_deref(),
        Some("Contract-Renamed: moved to integration")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn site(file: &str, line: usize, before: &str, after: &str, symbol: &str) -> SelectedDiffSite {
    SelectedDiffSite {
        site_id: 1,
        file_path: file.into(),
        language: "python".into(),
        line,
        col: 1,
        byte_span: [0, 1],
        op: "replace".into(),
        before: before.into(),
        after: after.into(),
        symbol: symbol.into(),
        role: SiteRole::Standard,
        survival_score: 0.5,
    }
}

fn site_result(
    s: SelectedDiffSite,
    verdict: DiffSiteVerdict,
    reached: &[&str],
    probes: Vec<ProbeRecord>,
    ms: u64,
) -> SiteGateResult {
    SiteGateResult {
        site: s,
        verdict,
        reached_tests: reached.iter().map(|s| s.to_string()).collect(),
        probes,
        elapsed_ms: ms,
    }
}

fn probe(id: &str, outcome: CellOutcome, ms: u64) -> ProbeRecord {
    ProbeRecord {
        test_id: id.into(),
        outcome,
        elapsed_ms: ms,
    }
}

#[test]
fn agent_compact_formats_every_finding_kind() {
    let report = GateReport {
        site_results: vec![
            site_result(
                site("src/a.py", 10, "a + 1", "a - 1", "f"),
                DiffSiteVerdict::PseudoTestedSurvived {
                    reached_count: 2,
                    probes_run: 2,
                },
                &["test_one", "test_two"],
                vec![],
                42,
            ),
            site_result(
                site("src/b.py", 20, "b", "c", "g"),
                DiffSiteVerdict::PseudoTestedCrashOnly {
                    reached_count: 1,
                    crashing_test: "test_smoke".into(),
                },
                &["test_smoke"],
                vec![probe("test_smoke", CellOutcome::CrashOrTimeout, 7)],
                7,
            ),
            site_result(
                site("src/c.py", 30, "x", "y", "compute_x"),
                DiffSiteVerdict::UncoveredInScopedSuite,
                &[],
                vec![],
                0,
            ),
            site_result(
                site("src/d.py", 40, "x", "y", "do_y"),
                DiffSiteVerdict::UncoveredOutsideScope {
                    skipped_targets: vec!["E2E.Tests".into(), "IT".into()],
                },
                &[],
                vec![],
                0,
            ),
            site_result(
                site("src/e.py", 50, "x", "y", "h"),
                DiffSiteVerdict::VerificationInconclusive {
                    reason: InconclusiveReason::BaselineTestFailed,
                },
                &[],
                vec![],
                0,
            ),
        ],
        delta_test_results: vec![
            DeltaTestGateResult {
                file_path: "tests/t.py".into(),
                test_id: "test_no_assert".into(),
                line: 5,
                verdict: DeltaTestVerdict::CannotFailNoAssert,
            },
            DeltaTestGateResult {
                file_path: "tests/t.py".into(),
                test_id: "test_early".into(),
                line: 6,
                verdict: DeltaTestVerdict::SilentEarlyReturn {
                    prod_frames_hit: 0,
                    assertions_executed: 0,
                },
            },
        ],
        contract_violations: vec![test_audit::contracts::ContractViolation {
            file_path: "tests/t.py".into(),
            test_id: F33_ID.into(),
            line: 12,
            class: ContractClass::StrictFault,
            matched_claim: "atomic".into(),
            traced_error_branches: 0,
            fault_mocks: 0,
        }],
        contract_renames: vec![
            test_audit::contracts::ContractClaimStripped {
                file_path: "tests/t.py".into(),
                base_test_id: "test_sidecar_writes_are_atomic".into(),
                head_test_id: "test_sidecar_writes_ok".into(),
                line: 14,
                stripped_claim: "atomic".into(),
                body_similarity: 0.96,
                acknowledged: false,
                acknowledgement: None,
            },
            test_audit::contracts::ContractClaimStripped {
                file_path: "tests/t.py".into(),
                base_test_id: "test_rolls_back_move".into(),
                head_test_id: "test_rolls_back_moved".into(),
                line: 15,
                stripped_claim: "rolls_back".into(),
                body_similarity: 0.9,
                acknowledged: true,
                acknowledgement: Some("Contract-Renamed: moved".into()),
            },
        ],
        assertion_weakening: vec![AssertionDelta {
            test_id: "test_w".into(),
            file_path: "tests/t.py".into(),
            reasons: vec!["assertion_count_dropped".into(), "sut_ret_dropped".into()],
            base_assertions: 3,
            head_assertions: 2,
            base_sut_ret_value: 2,
            head_sut_ret_value: 1,
            base_sut_ret_smoke: 0,
            head_sut_ret_smoke: 0,
            base_mock_verifies: 0,
            head_mock_verifies: 0,
            base_mock_passthrough_ratio: 0.0,
            head_mock_passthrough_ratio: 0.0,
            base_exc_specs: vec![],
            head_exc_specs: vec![],
        }],
        deleted_tests: vec![
            DeletedTestFinding {
                file_path: "tests/t.py".into(),
                test_id: "test_gone".into(),
                base_assertions: 3,
                acknowledged: false,
                acknowledgement: None,
            },
            DeletedTestFinding {
                file_path: "tests/t.py".into(),
                test_id: "test_gone_acked".into(),
                base_assertions: 1,
                acknowledged: true,
                acknowledgement: Some("Assert-Weakened: removed".into()),
            },
        ],
        arid_suppressed: 2,
        wall_ms: 123,
        strict_cone: false,
        fail_on: Default::default(),
        diagnostics: vec!["diag".into()],
    };
    let out = report.format_agent_compact();
    let lines: Vec<&str> = out.lines().collect();
    let expected = vec![
        "[FAIL] PSEUDO_TESTED_DIFF src/a.py:10 `a + 1` -> `a - 1` (outcome=survived, reached=2, probes=2, ms=42, tests=[test_one,test_two])",
        "[FAIL] PSEUDO_TESTED_DIFF src/b.py:20 `b` -> `c` (outcome=crash_only, reached=1, probes=1, ms=7, crashing_test=test_smoke)",
        "[FAIL] UNCOVERED_IN_SCOPED_SUITE src/c.py:30 `compute_x` (cone=complete, callers_in_diff=0)",
        "[WARN] UNCOVERED_OUTSIDE_SCOPE src/d.py:40 `do_y` (cone=partial, skipped_targets=[E2E.Tests,IT])",
        "[INFO] VERIFICATION_INCONCLUSIVE src/e.py:50 `x` -> `y` (reason=baseline_test_failed)",
        "[FAIL] CANNOT_FAIL_NO_ASSERT tests/t.py:5 test_no_assert",
        "[FAIL] SILENT_EARLY_RETURN tests/t.py:6 test_early (prod_frames_hit=0, assertions_executed=0)",
        "[FAIL] UNEXERCISED_CONTRACT tests/t.py:12 test_sidecar_writes_are_atomic_and_do_not_mutate_aggregate_revision (class=strict_fault, claim=atomic, traced_error_branches=0, fault_mocks=0)",
        "[FAIL] CONTRACT_CLAIM_STRIPPED tests/t.py:14 `test_sidecar_writes_are_atomic` -> `test_sidecar_writes_ok` (stripped=atomic, body_sim=0.96)",
        "[INFO] CONTRACT_CLAIM_STRIPPED tests/t.py:15 `test_rolls_back_move` -> `test_rolls_back_moved` (stripped=rolls_back, body_sim=0.90)",
        "[FAIL] ASSERTION_WEAKENED tests/t.py:0 test_w (assertion_count_dropped, sut_ret_dropped)",
        "[FAIL] TEST_DELETED tests/t.py test_gone (base_assertions=3)",
        "[INFO] TEST_DELETED tests/t.py test_gone_acked (base_assertions=1)",
    ];
    assert_eq!(lines, expected);
    assert!(report.has_blocking_failures());
    assert_eq!(report.exit_code(), 1);
    let json = report.to_json_pretty().unwrap();
    assert!(json.contains("\"contract_violations\""));
}

#[test]
fn agent_compact_pass_summary_and_strict_cone_warn_upgrade() {
    let clean = GateReport {
        site_results: vec![
            site_result(
                site("src/a.py", 1, "a", "b", "f"),
                DiffSiteVerdict::Killed {
                    killer_test: "test_kill".into(),
                    probes_run: 1,
                },
                &["test_kill"],
                vec![],
                5,
            ),
            site_result(
                site("src/b.py", 2, "c", "d", "g"),
                DiffSiteVerdict::UncoveredOutsideScope {
                    skipped_targets: vec!["IT".into()],
                },
                &[],
                vec![],
                0,
            ),
        ],
        delta_test_results: vec![DeltaTestGateResult {
            file_path: "tests/t.py".into(),
            test_id: "test_ok".into(),
            line: 3,
            verdict: DeltaTestVerdict::Ok,
        }],
        arid_suppressed: 2,
        wall_ms: 123,
        ..empty_report()
    };
    assert!(!clean.has_blocking_failures());
    assert_eq!(clean.exit_code(), 0);
    assert_eq!(
        clean.format_agent_compact(),
        "[WARN] UNCOVERED_OUTSIDE_SCOPE src/b.py:2 `g` (cone=partial, skipped_targets=[IT])\n[PASS] gate ok: diff_sites=1/2 killed (2 arid_suppressed, 1 out_of_scope_warn), delta_tests=1 ok, wall=123ms"
    );

    let strict = GateReport {
        strict_cone: true,
        ..clean
    };
    assert!(strict.has_blocking_failures());
    assert_eq!(strict.exit_code(), 1);
    let out = strict.format_agent_compact();
    assert!(out.starts_with("[FAIL] UNCOVERED_OUTSIDE_SCOPE src/b.py:2 `g` (cone=partial, skipped_targets=[IT])"));
    assert!(!out.contains("[PASS]"));
}

#[test]
fn output_format_parse_accepts_known_formats_and_rejects_unknown() {
    assert_eq!(OutputFormat::parse("text").unwrap(), OutputFormat::Text);
    assert_eq!(OutputFormat::parse("json").unwrap(), OutputFormat::Json);
    assert_eq!(
        OutputFormat::parse("agent-compact").unwrap(),
        OutputFormat::AgentCompact
    );
    assert!(OutputFormat::parse("yaml").is_err());
}

#[test]
fn fail_on_policy_downgrades_non_selected_tiers_to_warn_and_exit_zero() {
    assert_eq!(FailOnPolicy::parse("all").unwrap(), FailOnPolicy::all());
    assert_eq!(
        FailOnPolicy::parse("deterministic").unwrap(),
        FailOnPolicy::deterministic()
    );
    assert_eq!(
        FailOnPolicy::parse("structural,contracts").unwrap(),
        FailOnPolicy::deterministic()
    );
    assert_eq!(FailOnPolicy::parse("none").unwrap(), FailOnPolicy::none());
    assert!(FailOnPolicy::parse("").is_err());
    assert!(FailOnPolicy::parse("bogus").is_err());

    let report_survived_only = GateReport {
        site_results: vec![site_result(
            site("src/a.py", 10, "a + 1", "a - 1", "f"),
            DiffSiteVerdict::PseudoTestedSurvived {
                reached_count: 1,
                probes_run: 1,
            },
            &["test_a"],
            vec![],
            12,
        )],
        fail_on: FailOnPolicy::deterministic(),
        ..empty_report()
    };
    assert!(!report_survived_only.has_blocking_failures());
    assert_eq!(report_survived_only.exit_code(), 0);
    let compact = report_survived_only.format_agent_compact();
    assert!(compact.contains("[WARN] PSEUDO_TESTED_DIFF"), "compact={compact}");
    assert!(compact.contains("[PASS] gate ok:"), "compact={compact}");

    let report_contract_fail = GateReport {
        contract_violations: vec![test_audit::contracts::ContractViolation {
            file_path: "tests/t.py".into(),
            test_id: F33_ID.into(),
            line: 12,
            class: ContractClass::StrictFault,
            matched_claim: "atomic".into(),
            traced_error_branches: 0,
            fault_mocks: 0,
        }],
        fail_on: FailOnPolicy::deterministic(),
        ..empty_report()
    };
    assert!(report_contract_fail.has_blocking_failures());
    assert_eq!(report_contract_fail.exit_code(), 1);
    assert!(report_contract_fail
        .format_agent_compact()
        .contains("[FAIL] UNEXERCISED_CONTRACT"));

    // format_text respects FailOnPolicy::structural == false without duplicating WARN lines.
    let report_warn_structural = GateReport {
        assertion_weakening: vec![test_audit::diff::AssertionDelta {
            file_path: "tests/test_a.py".into(),
            test_id: "test_a".into(),
            reasons: vec!["assertions_deleted".into()],
            base_assertions: 2,
            head_assertions: 1,
            base_sut_ret_value: 2,
            head_sut_ret_value: 1,
            base_sut_ret_smoke: 0,
            head_sut_ret_smoke: 0,
            base_mock_verifies: 0,
            head_mock_verifies: 0,
            base_mock_passthrough_ratio: 0.0,
            head_mock_passthrough_ratio: 0.0,
            base_exc_specs: vec![],
            head_exc_specs: vec![],
        }],
        deleted_tests: vec![test_audit::diff::DeletedTestFinding {
            file_path: "tests/test_a.py".into(),
            test_id: "test_gone".into(),
            base_assertions: 1,
            acknowledged: false,
            acknowledgement: None,
        }],
        fail_on: FailOnPolicy::none(),
        ..empty_report()
    };
    assert_eq!(report_warn_structural.exit_code(), 0);
    let text = report_warn_structural.format_text();
    assert!(text.contains("WARN test-audit - tests/test_a.py [diff-assertion-weakened]"), "text={text}");
    assert!(text.contains("WARN test-audit - tests/test_a.py [diff-test-deleted]"), "text={text}");
    assert!(!text.contains("FAIL test-audit -"), "text={text}");
    assert!(!text.contains("[WARN] ASSERTION_WEAKENED "), "text={text}");
    assert!(!text.contains("[WARN] TEST_DELETED "), "text={text}");
}

#[test]
fn untraced_tests_do_not_emit_dynamic_contract_violations_and_cli_rejects_pass_validation() {
    let rec = mk("src/sidecar.py", F33_ID, "python", F33_CODE);
    assert!(verify_contracts(from_ref(&rec), &[]).is_empty());

    let cli_reject = mk(
        "tools/tests/test_lint.py",
        "test_rule_rejects_bad_pattern",
        "python",
        "def test_rule_rejects_bad_pattern(tree):\n    assert run(tree) == 1\n    assert 'ok.cs' not in out\n",
    );
    let tr = trace("tools/tests/test_lint.py", "test_rule_rejects_bad_pattern");
    assert!(verify_contracts(&[cli_reject], &[tr]).is_empty());
}
