#![warn(clippy::all)]
//! v4.0 Changelist-Scoped Verification Gate orchestrator.
//!
//! Coordinates Milestone 4.1 (diff-hunk AST slicing, arid filtering, workspace cone),
//! Milestones 4.2–4.3 (single-build batch PR schemata and warm `(S, A, C)` probing),
//! and Milestone 4.4 (Claim-vs-Trace contracts, anti-gaming rename guard, and compact reporting)
//! without loading Stage-1 GBDT or neural weights.

use crate::cone::{analyze_workspace_cone, ConeConfig};
use crate::contracts::{
    detect_contract_claim_stripped, extract_contract_renamed_trailer, verify_contracts,
    ContractClaimStripped,
};
use crate::csharp::count_test_methods_in_csharp;
use crate::diff::{
    detect_assertion_weakening_with_context, detect_deleted_tests, detect_helper_assertion_weakening,
    diff_base, extract_assert_weakened_trailer, git_show_file, is_generated_or_ignored_path,
    path_overlaps_hunks, AssertionDelta, DeletedTestFinding,
};
use crate::diff_hunks::{
    is_test_path, language_for_path, partition_diff, select_diff_sites, DiffHunkSelectionConfig,
};
use crate::discover::discover_all_files;
use crate::dump::{self, DumpRecord, SutEntry};
use crate::gate_report::{DeltaTestGateResult, FailOnPolicy, GateReport};
use crate::no_assert_cs::find_cs_no_assert;
use crate::no_assert_rs_ts::find_rs_ts_no_assert;
use crate::rules::{is_blocking_rule, Scanner, ToolError};
use crate::runners::{csharp, python, rust, ts};
use crate::verdict::{
    classify_delta_test, DiffSiteVerdict, InconclusiveReason, LanguageGateOutput, SiteGateResult,
    TestTraceRecord,
};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct GateConfig {
    pub base_ref: String,
    pub staged: bool,
    pub committed_only: bool,
    pub max_diff_mutants: usize,
    pub gate_budget_ms: u64,
    pub strict_cone: bool,
    pub fail_on: FailOnPolicy,
    pub max_test_targets: usize,
    pub exclude_e2e: bool,
    pub language_filter: Option<String>,
    pub site_ranker_path: Option<PathBuf>,
    pub python_override: Option<PathBuf>,
    pub no_exec: bool,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            base_ref: "HEAD".to_string(),
            staged: false,
            committed_only: false,
            max_diff_mutants: 25,
            gate_budget_ms: 60_000,
            strict_cone: false,
            fail_on: FailOnPolicy::all(),
            max_test_targets: 64,
            exclude_e2e: false,
            language_filter: None,
            site_ranker_path: None,
            python_override: None,
            no_exec: false,
        }
    }
}

fn repo_id(root: &Path) -> String {
    root.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "repo".to_string())
}

fn is_cross_helper_path(path: &str) -> bool {
    let norm = path.replace('\\', "/").to_ascii_lowercase();
    let parts: Vec<&str> = norm.split('/').collect();
    if parts.iter().any(|seg| {
        *seg == "tests"
            || *seg == "test"
            || seg.ends_with(".tests")
            || seg.ends_with(".unittests")
            || seg.ends_with(".integrationtests")
    }) {
        return true;
    }
    let name = parts.last().copied().unwrap_or(norm.as_str());
    name == "conftest.py"
        || name.contains("helper")
        || name.contains("fixture")
        || name.contains("support")
}

fn match_trace_for_record<'a>(
    rec: &DumpRecord,
    traces: &'a [TestTraceRecord],
) -> Option<&'a TestTraceRecord> {
    let short_id = rec
        .test_id
        .rsplit("::")
        .next()
        .unwrap_or(&rec.test_id)
        .rsplit('.')
        .next()
        .unwrap_or(&rec.test_id);
    // Prefer exact (file_path, test_id) or selector match.
    for t in traces {
        if t.test_id == rec.test_selector || (t.file_path == rec.file_path && t.test_id == rec.test_id) {
            return Some(t);
        }
    }
    for t in traces {
        let t_short = t
            .test_id
            .rsplit("::")
            .next()
            .unwrap_or(&t.test_id)
            .rsplit('.')
            .next()
            .unwrap_or(&t.test_id);
        if t.file_path == rec.file_path && t_short == short_id {
            return Some(t);
        }
    }
    for t in traces {
        let t_short = t
            .test_id
            .rsplit("::")
            .next()
            .unwrap_or(&t.test_id)
            .rsplit('.')
            .next()
            .unwrap_or(&t.test_id);
        if t_short == short_id {
            return Some(t);
        }
    }
    None
}

fn static_no_assert_keys(
    root: &Path,
    delta_records: &[DumpRecord],
    all_files: &[String],
) -> Result<HashSet<(String, String)>, ToolError> {
    let mut keys: HashSet<(String, String)> = HashSet::new();
    // 1. Python static rules (`py-no-assert`, `py-cannot-fail`, etc.)
    let mut py_files: Vec<String> = delta_records
        .iter()
        .filter(|r| r.language == "python")
        .map(|r| r.file_path.clone())
        .collect();
    py_files.sort();
    py_files.dedup();
    for pf in py_files {
        let mut scanner = Scanner::new(root);
        if let Ok(findings) = scanner.scan_file(&pf) {
            for f in findings {
                if f.rule == "py-no-assert" || is_blocking_rule(&f.rule) {
                    keys.insert((f.path, f.test));
                }
            }
        }
    }
    // 2. Non-Python deterministic `*-no-assert` rules (cs/rs/ts).
    for f in find_cs_no_assert(root, delta_records, all_files) {
        keys.insert((f.path, f.test));
    }
    for f in find_rs_ts_no_assert(root, delta_records, all_files) {
        keys.insert((f.path, f.test));
    }
    // 3. Direct static_signals.cannot_fail flag on DumpRecord.
    for r in delta_records {
        if r.static_signals.cannot_fail
            || r.static_signals
                .rules
                .iter()
                .any(|rule| is_blocking_rule(rule))
        {
            keys.insert((r.file_path.clone(), r.test_id.clone()));
        }
    }
    Ok(keys)
}

pub fn run_gate(root: &Path, cfg: &GateConfig) -> Result<GateReport, ToolError> {
    let started = Instant::now();
    let base_sha = diff_base(root, &cfg.base_ref, cfg.staged)
        .map_err(|e| ToolError(e.to_string()))?;

    // 1. Milestone 4.1: Bidirectional diff-hunk partition & 1-mutant/line arid-filtered selection.
    let partition = partition_diff(root, &cfg.base_ref, cfg.staged, cfg.committed_only)?;
    let sel_cfg = DiffHunkSelectionConfig {
        max_diff_mutants: cfg.max_diff_mutants,
        site_ranker_path: cfg.site_ranker_path.clone(),
        language_filter: cfg.language_filter.clone(),
    };
    let selection = select_diff_sites(root, &partition, &sel_cfg)?;

    let mut all_files = discover_all_files(root)?;
    {
        let mut seen: HashSet<String> = all_files.iter().cloned().collect();
        for p in partition
            .prod_hunks
            .keys()
            .chain(partition.test_hunks.keys())
        {
            if root.join(p).is_file() && seen.insert(p.clone()) {
                all_files.push(p.clone());
            }
        }
        all_files.sort();
    }
    let rid = repo_id(root);

    // 2. Extract delta-T records & structural BASE->HEAD diff checks (assertion weakening, deletions, rename guard).
    let touched_test_files: HashSet<String> = partition
        .test_hunks
        .keys()
        .filter(|p| {
            !is_generated_or_ignored_path(p)
                && root.join(p).is_file()
                && cfg
                    .language_filter
                    .as_deref()
                    .is_none_or(|lf| language_for_path(p) == Some(lf))
        })
        .cloned()
        .collect();
    let extra_prod_files: HashSet<String> = partition
        .prod_hunks
        .keys()
        .filter(|p| {
            cfg.language_filter
                .as_deref()
                .is_none_or(|lf| language_for_path(p) == Some(lf))
        })
        .cloned()
        .collect();
    let all_head_records: Vec<DumpRecord> = if touched_test_files.is_empty() {
        Vec::new()
    } else {
        dump::build_records_for_files(root, &rid, &all_files, &touched_test_files, &extra_prod_files)?
    };
    let mut head_by_file: BTreeMap<String, Vec<DumpRecord>> = BTreeMap::new();
    for rec in &all_head_records {
        head_by_file
            .entry(rec.file_path.clone())
            .or_default()
            .push(rec.clone());
    }

    let mut delta_records: Vec<DumpRecord> = Vec::new();
    let mut delta_test_ids: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for rec in &all_head_records {
        if let Some(hunks) = partition.test_hunks.get(&rec.file_path) {
            let overlaps = path_overlaps_hunks(&rec.file_path, hunks, rec.span)
                || rec
                    .helper_line_spans
                    .iter()
                    .any(|hs| path_overlaps_hunks(&rec.file_path, hunks, *hs));
            if overlaps {
                delta_test_ids
                    .entry(rec.file_path.clone())
                    .or_default()
                    .push(rec.test_selector.clone());
                delta_records.push(rec.clone());
            }
        }
    }

    // Cross-file asserting helper weakening check.
    let mut assertion_weakening: Vec<AssertionDelta> = Vec::new();
    let mut helper_files_checked: HashSet<String> = HashSet::new();
    for p in partition
        .prod_hunks
        .keys()
        .chain(partition.test_hunks.keys())
    {
        if !root.join(p).is_file() || is_generated_or_ignored_path(p) {
            continue;
        }
        let is_cs_helper = p.ends_with(".cs")
            && fs::read_to_string(root.join(p))
                .map(|s| count_test_methods_in_csharp(&s) == 0)
                .unwrap_or(false);
        let is_helper = (!is_test_path(p) && is_cross_helper_path(p)) || is_cs_helper;
        if !is_helper || !helper_files_checked.insert(p.clone()) {
            continue;
        }
        let Some(lang) = language_for_path(p) else { continue };
        if cfg.language_filter.as_deref().is_some_and(|lf| lf != lang) {
            continue;
        }
        let Some(base_src) = git_show_file(root, &base_sha, p) else { continue };
        let Ok(head_src) = fs::read_to_string(root.join(p)) else { continue };
        assertion_weakening.extend(detect_helper_assertion_weakening(lang, p, &base_src, &head_src));
    }

    let assert_weakened_ack = extract_assert_weakened_trailer(root);
    let contract_renamed_ack = extract_contract_renamed_trailer(root);
    let mut deleted_tests: Vec<DeletedTestFinding> = Vec::new();
    let mut base_by_file: BTreeMap<String, Vec<DumpRecord>> = BTreeMap::new();
    let mut pr_new_test_records: Vec<DumpRecord> = Vec::new();

    for file in &touched_test_files {
        let head_all = head_by_file.get(file).map(|v| v.as_slice()).unwrap_or(&[]);
        let Some(base_src) = git_show_file(root, &base_sha, file) else {
            continue;
        };
        let Some(lang) = head_all
            .first()
            .map(|r| r.language.as_str())
            .or_else(|| language_for_path(file))
        else {
            continue;
        };
        let mut sut_context: Vec<SutEntry> = Vec::new();
        for r in head_all {
            for e in r.resolved_sut.iter().chain(r.resolved_sut_callees.iter()) {
                if !sut_context
                    .iter()
                    .any(|x| x.path == e.path && x.symbol == e.symbol)
                {
                    sut_context.push(e.clone());
                }
            }
        }
        let base_records = dump::extract_test_records_from_str(lang, file, &base_src, &sut_context);
        let base_ids: HashSet<&str> = base_records.iter().map(|b| b.test_id.as_str()).collect();
        for hr in head_all {
            if !base_ids.contains(hr.test_id.as_str()) {
                pr_new_test_records.push(hr.clone());
            }
        }
        deleted_tests.extend(detect_deleted_tests(
            &base_records,
            head_all,
            assert_weakened_ack.as_deref(),
        ));
        base_by_file.insert(file.clone(), base_records);
    }
    for (file, base_records) in &base_by_file {
        let head_all = head_by_file.get(file).map(|v| v.as_slice()).unwrap_or(&[]);
        let delta_for_file: Vec<DumpRecord> = delta_records
            .iter()
            .filter(|r| r.file_path == *file)
            .cloned()
            .collect();
        assertion_weakening.extend(detect_assertion_weakening_with_context(
            base_records,
            &delta_for_file,
            head_all,
            &pr_new_test_records,
        ));
    }
    for file in &partition.deleted_test_files {
        let Some(lang) = language_for_path(file) else {
            continue;
        };
        if cfg.language_filter.as_deref().is_some_and(|lf| lf != lang) {
            continue;
        }
        let Some(base_src) = git_show_file(root, &base_sha, file) else {
            continue;
        };
        let base_records = dump::extract_test_records_from_str(lang, file, &base_src, &[]);
        deleted_tests.extend(detect_deleted_tests(
            &base_records,
            &[],
            assert_weakened_ack.as_deref(),
        ));
    }
    deleted_tests.sort_by(|a, b| {
        (a.file_path.as_str(), a.test_id.as_str()).cmp(&(b.file_path.as_str(), b.test_id.as_str()))
    });

    // 3. Milestone 4.1: Workspace dependency cone & single-build per-language plans.
    let cone_cfg = ConeConfig {
        max_test_targets: cfg.max_test_targets,
        exclude_e2e: cfg.exclude_e2e,
        language_filter: cfg.language_filter.clone(),
        gate_budget_ms: cfg.gate_budget_ms,
    };
    let cone = analyze_workspace_cone(root, &all_files, &selection, &delta_test_ids, &cone_cfg)?;

    // 4. Milestones 4.2 & 4.3: Per-language single-build schemata + warm baseline/mutant execution.
    let mut site_results: Vec<SiteGateResult> = Vec::new();
    let mut all_traces: Vec<TestTraceRecord> = Vec::new();
    let mut diagnostics: Vec<String> = Vec::new();

    if cfg.no_exec {
        for plan in &cone.language_plans {
            for site in &plan.sites {
                site_results.push(SiteGateResult {
                    site: site.clone(),
                    verdict: DiffSiteVerdict::VerificationInconclusive {
                        reason: InconclusiveReason::MissingRuntimeEnv,
                    },
                    reached_tests: Vec::new(),
                    probes: Vec::new(),
                    elapsed_ms: 0,
                });
            }
        }
        diagnostics.push("no_exec: dynamic probe execution skipped".to_string());
    } else {
        for plan in &cone.language_plans {
            let output: LanguageGateOutput = match plan.language.as_str() {
                "python" => python::run_python_gate(root, plan, cfg.python_override.as_deref()),
                "rust" => rust::run_rust_gate(root, plan),
                "csharp" => match csharp::run_csharp_gate(root, plan) {
                    Ok(o) => o,
                    Err(e) => LanguageGateOutput {
                        language: plan.language.clone(),
                        site_results: plan
                            .sites
                            .iter()
                            .map(|s| SiteGateResult {
                                site: s.clone(),
                                verdict: DiffSiteVerdict::VerificationInconclusive {
                                    reason: InconclusiveReason::MissingRuntimeEnv,
                                },
                                reached_tests: Vec::new(),
                                probes: Vec::new(),
                                elapsed_ms: 0,
                            })
                            .collect(),
                        diagnostics: vec![format!("csharp runner error: {}", e)],
                        ..Default::default()
                    },
                },
                "typescript" => match ts::run_ts_gate(root, plan) {
                    Ok(o) => o,
                    Err(e) => LanguageGateOutput {
                        language: plan.language.clone(),
                        site_results: plan
                            .sites
                            .iter()
                            .map(|s| SiteGateResult {
                                site: s.clone(),
                                verdict: DiffSiteVerdict::VerificationInconclusive {
                                    reason: InconclusiveReason::MissingRuntimeEnv,
                                },
                                reached_tests: Vec::new(),
                                probes: Vec::new(),
                                elapsed_ms: 0,
                            })
                            .collect(),
                        diagnostics: vec![format!("typescript runner error: {}", e)],
                        ..Default::default()
                    },
                },
                other => {
                    diagnostics.push(format!("unsupported gate language: {other}"));
                    LanguageGateOutput::default()
                }
            };
            site_results.extend(output.site_results);
            all_traces.extend(output.test_traces);
            diagnostics.extend(output.diagnostics);
        }
    }

    // 5. Delta-T verdicts: static CannotFailNoAssert + dynamic baseline SilentEarlyReturn.
    let no_assert = static_no_assert_keys(root, &delta_records, &all_files)?;
    let mut delta_test_results: Vec<DeltaTestGateResult> = Vec::new();
    for rec in &delta_records {
        let has_static_no_assert =
            no_assert.contains(&(rec.file_path.clone(), rec.test_id.clone()));
        let trace = match_trace_for_record(rec, &all_traces);
        let is_subprocess_test = rec.test_code_normalized.contains("subprocess")
            || rec.test_code_normalized.contains("Command::new")
            || rec.test_code_normalized.contains("Process.Start")
            || rec.test_code_normalized.contains("spawnSync")
            || rec.test_code_normalized.contains("execFileSync");
        let adjusted_trace = trace.map(|t| {
            let mut cloned = t.clone();
            cloned.has_static_sut_ref = !is_subprocess_test && !rec.resolved_sut.is_empty();
            cloned
        });
        let verdict = classify_delta_test(has_static_no_assert, adjusted_trace.as_ref());
        delta_test_results.push(DeltaTestGateResult {
            file_path: rec.file_path.clone(),
            test_id: rec.test_id.clone(),
            line: rec.span[0],
            verdict,
        });
    }

    // 6. Milestone 4.4: Claim-vs-Trace contracts & anti-gaming diff-rename guard.
    // Skip dynamic Claim-vs-Trace violations under `--no-exec` because baseline tracing did not run.
    let contract_violations = if cfg.no_exec {
        Vec::new()
    } else {
        verify_contracts(&delta_records, &all_traces)
    };
    let mut contract_renames: Vec<ContractClaimStripped> = Vec::new();
    for (file, base_recs) in &base_by_file {
        let head_recs = head_by_file.get(file).map(|v| v.as_slice()).unwrap_or(&[]);
        let hunks = partition
            .test_hunks
            .get(file)
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        contract_renames.extend(detect_contract_claim_stripped(
            base_recs,
            head_recs,
            hunks,
            &all_traces,
            contract_renamed_ack.as_deref(),
        ));
    }

    Ok(GateReport {
        site_results,
        delta_test_results,
        contract_violations,
        contract_renames,
        assertion_weakening,
        deleted_tests,
        arid_suppressed: selection.arid_suppressed,
        wall_ms: started.elapsed().as_millis() as u64,
        strict_cone: cfg.strict_cone,
        fail_on: cfg.fail_on,
        diagnostics,
    })
}
