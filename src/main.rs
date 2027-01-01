#![allow(clippy::all)]
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use test_audit::discover::discover;
use test_audit::dump;
use test_audit::model::{evaluate as evaluate_model_endpoint, ModelFinding, ReasonTag};
use test_audit::rules::*;
use test_audit::verify::{format_surviving_diffs, run_verify, summary_line, SacCounts, SurvivingDiff, VerifyConfig, VerifyItem, VerifyResponse};
use test_audit::gate::{run_gate, GateConfig};
use test_audit::gate_report::{FailOnPolicy, OutputFormat};
use test_audit::harden::{build_harden_report, HardenReport};
use test_audit::neural::{self, CascadeConfig, ModelTier, DEFAULT_NEURAL_VERSION};
use test_audit::rollup::{RollupConfig, RollupReport};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Subcommand {
    Default,
    Gate,
    Triage,
}

impl Default for Subcommand {
    fn default() -> Self {
        Subcommand::Default
    }
}

#[derive(Default)]
struct Args {
    subcommand: Subcommand,
    files: Vec<String>,
    root: PathBuf,
    baseline: String,
    check: bool,
    json: bool,
    format: Option<OutputFormat>,
    explain: bool,
    update_baseline: bool,
    allow_new: bool,
    dump_pairs: bool,
    reextract_records: bool,
    repo_id: Option<String>,
    model_endpoint: Option<String>,
    model_bundle: Option<PathBuf>,
    model_tier: Option<ModelTier>,
    neural_model_dir: Option<PathBuf>,
    model_threshold: f64,
    verify: bool,
    verify_top_k: usize,
    verify_null_lang_min_prob: f64,
    verify_timeout: u64,
    verify_max_mutants: usize,
    verify_scores: Option<PathBuf>,
    verify_max_blocks: usize,
    strict_unverified: bool,
    verify_best_effort: bool,
    verified_only: bool,
    show_unverified_audit: bool,
    verify_cache: Option<PathBuf>,
    diff: Option<String>,
    diff_committed_only: bool,
    diff_strict_sut: bool,
    include_reverse_deps: bool,
    max_reverse_dep_files: usize,
    suite_rollup: bool,
    no_suite_rollup: bool,
    rollup_min_siblings: usize,
    rollup_min_field_cov: f64,
    rollup_min_branch_pressure: f64,
    site_model: Option<PathBuf>,
    matrix_mode: bool,
    base_ref: Option<String>,
    harden_json: Option<PathBuf>,
    max_diff_mutants: usize,
    gate_budget_ms: u64,
    strict_cone: bool,
    fail_on: FailOnPolicy,
    max_test_targets: usize,
    exclude_e2e: bool,
    language_filter: Option<String>,
    no_exec: bool,
}

fn usage_error(msg: &str) -> ! {
    eprintln!("usage: test-audit [gate|triage] [-h] [--root ROOT] [--baseline BASELINE] [--check] [--json] [--format text|json|agent-compact] [--fail-on all|deterministic|none|structural,contracts,survived,crash-only,uncovered] [--update-baseline] [--allow-new] [--model-bundle PATH|auto] [--model-tier fast|cascade|deep] [--neural-model-dir DIR] [--suite-rollup|--no-suite-rollup] [--diff REF|staged] [--max-diff-mutants N] [--gate-budget-ms MS] [--strict-cone] [--max-test-targets N] [--exclude-e2e] [--include-reverse-deps] [--max-reverse-dep-files N] [--verify] [--show-unverified-audit] [--harden-json PATH] [files ...]");
    eprintln!("error: {}", msg);
    std::process::exit(2);
}

fn resolve_default_model_bundle(root: &Path) -> Option<PathBuf> {
    const RELS: [&str; 2] = [
        "models/direct_v32_mono_lang_bundle.json",
        "models/direct_v221_mono_lang_bundle.json",
    ];
    if let Ok(env_path) = std::env::var("TEST_AUDIT_MODEL_BUNDLE") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for rel in RELS {
        let root_cand = root.join(rel);
        if root_cand.is_file() {
            return Some(root_cand);
        }
        if let Ok(cwd) = std::env::current_dir() {
            let cand = cwd.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            let mut dir = exe.parent();
            for _ in 0..3 {
                if let Some(d) = dir {
                    let cand = d.join(rel);
                    if cand.is_file() {
                        return Some(cand);
                    }
                    dir = d.parent();
                } else {
                    break;
                }
            }
        }
        let manifest_cand = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        if manifest_cand.is_file() {
            return Some(manifest_cand);
        }
    }
    None
}

fn parse_args() -> Args {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut args = Args {
        root: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        baseline: ".test-audit-baseline.json".into(),
        model_threshold: 0.0,
        verify_top_k: 10,
        verify_null_lang_min_prob: 0.75,
        verify_timeout: 60,
        verify_max_mutants: 5,
        verify_max_blocks: 32,
        max_reverse_dep_files: 25,
        rollup_min_siblings: 2,
        rollup_min_field_cov: 0.75,
        rollup_min_branch_pressure: 0.50,
        max_diff_mutants: 25,
        gate_budget_ms: 60_000,
        max_test_targets: 64,
        ..Default::default()
    };
    let mut i = 0;
    if let Some(first) = raw.first() {
        if first == "gate" {
            args.subcommand = Subcommand::Gate;
            i = 1;
        } else if first == "triage" {
            args.subcommand = Subcommand::Triage;
            i = 1;
        }
    }
    while i < raw.len() {
        let a = &raw[i];
        let mut take_val = |name: &str| -> String {
            i += 1;
            if i >= raw.len() { usage_error(&format!("argument {}: expected one argument", name)); }
            raw[i].clone()
        };
        if a == "--" {
            for rest in raw.iter().skip(i + 1) { args.files.push(rest.clone()); }
            break;
        } else if a == "-h" || a == "--help" {
            println!("Fast structural sanity checks for tests");
            std::process::exit(0);
        } else if a == "--root" {
            args.root = PathBuf::from(take_val("--root"));
        } else if let Some(v) = a.strip_prefix("--root=") {
            args.root = PathBuf::from(v);
        } else if a == "--baseline" {
            args.baseline = take_val("--baseline");
        } else if let Some(v) = a.strip_prefix("--baseline=") {
            args.baseline = v.to_string();
        } else if a == "--check" {
            args.check = true;
        } else if a == "--json" {
            args.json = true;
        } else if a == "--explain" {
            args.explain = true;
        } else if a == "--update-baseline" {
            args.update_baseline = true;
        } else if a == "--allow-new" {
            args.allow_new = true;
        } else if a == "--dump-pairs" {
            args.dump_pairs = true;
        } else if a == "--reextract-records" {
            args.reextract_records = true;
        } else if a == "--repo-id" {
            args.repo_id = Some(take_val("--repo-id"));
        } else if let Some(v) = a.strip_prefix("--repo-id=") {
            args.repo_id = Some(v.to_string());
        } else if a == "--model-endpoint" {
            args.model_endpoint = Some(take_val("--model-endpoint"));
        } else if let Some(v) = a.strip_prefix("--model-endpoint=") {
            args.model_endpoint = Some(v.to_string());
        } else if a == "--model-bundle" {
            args.model_bundle = Some(PathBuf::from(take_val("--model-bundle")));
        } else if let Some(v) = a.strip_prefix("--model-bundle=") {
            args.model_bundle = Some(PathBuf::from(v));
        } else if a == "--model-tier" {
            let v = take_val("--model-tier");
            args.model_tier = Some(ModelTier::parse(&v).unwrap_or_else(|e| usage_error(&e.0)));
        } else if let Some(v) = a.strip_prefix("--model-tier=") {
            args.model_tier = Some(ModelTier::parse(v).unwrap_or_else(|e| usage_error(&e.0)));
        } else if a == "--neural-model-dir" {
            args.neural_model_dir = Some(PathBuf::from(take_val("--neural-model-dir")));
        } else if let Some(v) = a.strip_prefix("--neural-model-dir=") {
            args.neural_model_dir = Some(PathBuf::from(v));
        } else if a == "--model-threshold" {
            let v = take_val("--model-threshold");
            args.model_threshold = v.parse::<f64>().unwrap_or_else(|_| usage_error("invalid float value for --model-threshold"));
        } else if let Some(v) = a.strip_prefix("--model-threshold=") {
            args.model_threshold = v.parse::<f64>().unwrap_or_else(|_| usage_error("invalid float value for --model-threshold"));
        } else if a == "--verify" {
            args.verify = true;
        } else if a == "--verify-top-k" {
            let v = take_val("--verify-top-k");
            args.verify_top_k = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --verify-top-k"));
        } else if let Some(v) = a.strip_prefix("--verify-top-k=") {
            args.verify_top_k = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --verify-top-k"));
        } else if a == "--verify-null-lang-min-prob" {
            let v = take_val("--verify-null-lang-min-prob");
            args.verify_null_lang_min_prob = v.parse::<f64>().unwrap_or_else(|_| usage_error("invalid float value for --verify-null-lang-min-prob"));
        } else if let Some(v) = a.strip_prefix("--verify-null-lang-min-prob=") {
            args.verify_null_lang_min_prob = v.parse::<f64>().unwrap_or_else(|_| usage_error("invalid float value for --verify-null-lang-min-prob"));
        } else if a == "--verify-timeout" {
            let v = take_val("--verify-timeout");
            args.verify_timeout = v.parse::<u64>().unwrap_or_else(|_| usage_error("invalid integer value for --verify-timeout"));
        } else if let Some(v) = a.strip_prefix("--verify-timeout=") {
            args.verify_timeout = v.parse::<u64>().unwrap_or_else(|_| usage_error("invalid integer value for --verify-timeout"));
        } else if a == "--verify-max-mutants" {
            let v = take_val("--verify-max-mutants");
            args.verify_max_mutants = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --verify-max-mutants"));
        } else if let Some(v) = a.strip_prefix("--verify-max-mutants=") {
            args.verify_max_mutants = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --verify-max-mutants"));
        } else if a == "--verify-scores" {
            args.verify_scores = Some(PathBuf::from(take_val("--verify-scores")));
        } else if let Some(v) = a.strip_prefix("--verify-scores=") {
            args.verify_scores = Some(PathBuf::from(v));
        } else if a == "--verify-max-blocks" {
            let v = take_val("--verify-max-blocks");
            args.verify_max_blocks = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --verify-max-blocks"));
        } else if let Some(v) = a.strip_prefix("--verify-max-blocks=") {
            args.verify_max_blocks = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --verify-max-blocks"));
        } else if a == "--strict-unverified" {
            args.strict_unverified = true;
        } else if a == "--verify-best-effort" {
            args.verify_best_effort = true;
        } else if a == "--verified-only" {
            args.verified_only = true;
        } else if a == "--show-unverified-audit" {
            args.show_unverified_audit = true;
        } else if a == "--verify-cache" {
            args.verify_cache = Some(PathBuf::from(take_val("--verify-cache")));
        } else if let Some(v) = a.strip_prefix("--verify-cache=") {
            args.verify_cache = Some(PathBuf::from(v));
        } else if a == "--suite-rollup" {
            args.suite_rollup = true;
        } else if a == "--no-suite-rollup" {
            args.no_suite_rollup = true;
        } else if a == "--format" {
            let v = take_val("--format");
            args.format = Some(OutputFormat::parse(&v).unwrap_or_else(|e| usage_error(&e.0)));
        } else if let Some(v) = a.strip_prefix("--format=") {
            args.format = Some(OutputFormat::parse(v).unwrap_or_else(|e| usage_error(&e.0)));
        } else if a == "--max-diff-mutants" {
            let v = take_val("--max-diff-mutants");
            args.max_diff_mutants = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --max-diff-mutants"));
        } else if let Some(v) = a.strip_prefix("--max-diff-mutants=") {
            args.max_diff_mutants = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --max-diff-mutants"));
        } else if a == "--gate-budget-ms" {
            let v = take_val("--gate-budget-ms");
            args.gate_budget_ms = v.parse::<u64>().unwrap_or_else(|_| usage_error("invalid integer value for --gate-budget-ms"));
        } else if let Some(v) = a.strip_prefix("--gate-budget-ms=") {
            args.gate_budget_ms = v.parse::<u64>().unwrap_or_else(|_| usage_error("invalid integer value for --gate-budget-ms"));
        } else if a == "--strict-cone" {
            args.strict_cone = true;
        } else if a == "--fail-on" {
            let v = take_val("--fail-on");
            args.fail_on = FailOnPolicy::parse(&v).unwrap_or_else(|e| usage_error(&e.0));
        } else if let Some(v) = a.strip_prefix("--fail-on=") {
            args.fail_on = FailOnPolicy::parse(v).unwrap_or_else(|e| usage_error(&e.0));
        } else if a == "--max-test-targets" {
            let v = take_val("--max-test-targets");
            args.max_test_targets = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --max-test-targets"));
        } else if let Some(v) = a.strip_prefix("--max-test-targets=") {
            args.max_test_targets = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --max-test-targets"));
        } else if a == "--exclude-e2e" {
            args.exclude_e2e = true;
        } else if a == "--language" {
            args.language_filter = Some(take_val("--language"));
        } else if let Some(v) = a.strip_prefix("--language=") {
            args.language_filter = Some(v.to_string());
        } else if a == "--no-exec" {
            args.no_exec = true;
        } else if a == "--rollup-min-siblings" {
            let v = take_val("--rollup-min-siblings");
            args.rollup_min_siblings = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --rollup-min-siblings"));
        } else if let Some(v) = a.strip_prefix("--rollup-min-siblings=") {
            args.rollup_min_siblings = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --rollup-min-siblings"));
        } else if a == "--rollup-min-field-cov" {
            let v = take_val("--rollup-min-field-cov");
            let f = v.parse::<f64>().unwrap_or_else(|_| usage_error("invalid float value for --rollup-min-field-cov"));
            if !(0.0..=1.0).contains(&f) { usage_error("--rollup-min-field-cov must be in [0.0, 1.0]"); }
            args.rollup_min_field_cov = f;
        } else if let Some(v) = a.strip_prefix("--rollup-min-field-cov=") {
            let f = v.parse::<f64>().unwrap_or_else(|_| usage_error("invalid float value for --rollup-min-field-cov"));
            if !(0.0..=1.0).contains(&f) { usage_error("--rollup-min-field-cov must be in [0.0, 1.0]"); }
            args.rollup_min_field_cov = f;
        } else if a == "--rollup-min-branch-pressure" {
            let v = take_val("--rollup-min-branch-pressure");
            let f = v.parse::<f64>().unwrap_or_else(|_| usage_error("invalid float value for --rollup-min-branch-pressure"));
            if !(0.0..=1.0).contains(&f) { usage_error("--rollup-min-branch-pressure must be in [0.0, 1.0]"); }
            args.rollup_min_branch_pressure = f;
        } else if let Some(v) = a.strip_prefix("--rollup-min-branch-pressure=") {
            let f = v.parse::<f64>().unwrap_or_else(|_| usage_error("invalid float value for --rollup-min-branch-pressure"));
            if !(0.0..=1.0).contains(&f) { usage_error("--rollup-min-branch-pressure must be in [0.0, 1.0]"); }
            args.rollup_min_branch_pressure = f;
        } else if a == "--site-model" {
            args.site_model = Some(PathBuf::from(take_val("--site-model")));
        } else if let Some(v) = a.strip_prefix("--site-model=") {
            args.site_model = Some(PathBuf::from(v));
        } else if a == "--matrix-mode" {
            args.matrix_mode = true;
        } else if a == "--base-ref" {
            args.base_ref = Some(take_val("--base-ref"));
        } else if let Some(v) = a.strip_prefix("--base-ref=") {
            args.base_ref = Some(v.to_string());
        } else if a == "--harden-json" {
            args.harden_json = Some(PathBuf::from(take_val("--harden-json")));
        } else if let Some(v) = a.strip_prefix("--harden-json=") {
            args.harden_json = Some(PathBuf::from(v));
        } else if a == "--diff" {
            args.diff = Some(take_val("--diff"));
        } else if let Some(v) = a.strip_prefix("--diff=") {
            args.diff = Some(v.to_string());
        } else if a == "--diff-committed-only" {
            args.diff_committed_only = true;
        } else if a == "--diff-strict-sut" {
            args.diff_strict_sut = true;
        } else if a == "--include-reverse-deps" {
            args.include_reverse_deps = true;
        } else if a == "--max-reverse-dep-files" {
            let v = take_val("--max-reverse-dep-files");
            args.max_reverse_dep_files = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --max-reverse-dep-files"));
        } else if let Some(v) = a.strip_prefix("--max-reverse-dep-files=") {
            args.max_reverse_dep_files = v.parse::<usize>().unwrap_or_else(|_| usage_error("invalid integer value for --max-reverse-dep-files"));
        } else if a.starts_with('-') {
            usage_error(&format!("unrecognized arguments: {}", a));
        } else {
            args.files.push(a.clone());
        }
        i += 1;
    }
    args
}

#[derive(Serialize)]
struct JsonFinding {
    path: String,
    test: String,
    line: usize,
    rule: String,
    hint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    category: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verdict: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verdict_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sac_counts: Option<SacCounts>,
    #[serde(skip_serializing_if = "Option::is_none")]
    surviving_diffs: Option<Vec<SurvivingDiff>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elapsed_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasons: Option<Vec<ReasonTag>>,
}

fn reasons_suffix(reasons: &[ReasonTag]) -> String {
    if reasons.is_empty() {
        String::new()
    } else {
        format!(" | reasons: {}", test_audit::native_xgb::format_reason_tags(reasons))
    }
}

fn normalize_lexical(p: &Path) -> PathBuf {
    let mut out: Vec<Component> = Vec::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.last(), Some(Component::Normal(_))) { out.pop(); }
                else if !matches!(out.last(), Some(Component::RootDir)) { out.push(Component::ParentDir); }
            }
            x => out.push(x),
        }
    }
    let mut pb = PathBuf::new();
    for c in out { pb.push(c.as_os_str()); }
    pb
}

fn scan_paths(root: &Path, candidates: &[String]) -> Result<(Vec<Finding>, usize), ToolError> {
    let results: Result<Vec<(Vec<Finding>, usize)>, ToolError> = candidates.par_iter().map(|path| {
        let mut scanner = Scanner::new(root);
        let findings = scanner.scan_file(path)?;
        Ok((findings, scanner.tests))
    }).collect();
    let nested = results?;
    let mut found = Vec::new();
    let mut tests = 0usize;
    for (f, n) in nested {
        found.extend(f);
        tests += n;
    }
    Ok((found, tests))
}

fn normalize_arg_path(arg: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in arg.split('/') {
        if part.is_empty() || part == "." { continue; }
        parts.push(part);
    }
    if parts.is_empty() { ".".to_string() } else { parts.join("/") }
}

fn expand_paths(root: &Path, args: &[String]) -> Result<Option<Vec<String>>, ToolError> {
    if args.is_empty() { return Ok(None); }
    let mut files: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for arg in args {
        let relative = normalize_arg_path(arg);
        if root.join(arg).is_dir() {
            let prefix = if relative == "." { String::new() } else { format!("{}/", relative.trim_end_matches('/')) };
            for path in discover(root)? {
                if path.starts_with(&prefix) && seen.insert(path.clone()) {
                    files.push(path);
                }
            }
        } else if seen.insert(relative.clone()) {
            files.push(relative);
        }
    }
    Ok(Some(files))
}

fn tally(found: &[Finding]) -> (BTreeMap<String, usize>, HashMap<String, Finding>) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut first: HashMap<String, Finding> = HashMap::new();
    for f in found {
        if is_report_only(&f.rule) { continue; }
        let key = format!("{}::{}", f.path, f.rule);
        *counts.entry(key.clone()).or_insert(0) += 1;
        first.entry(key).or_insert_with(|| f.clone());
    }
    (counts, first)
}

#[derive(Default)]
struct Baseline {
    files: BTreeMap<String, usize>,
    model_findings: Option<BTreeMap<String, usize>>,
}

fn parse_baseline_counts(obj: &serde_json::Map<String, serde_json::Value>) -> Result<BTreeMap<String, usize>, ToolError> {
    let mut out = BTreeMap::new();
    for (k, val) in obj {
        let n = val.as_u64().ok_or_else(|| ToolError("invalid baseline count".into()))? as usize;
        out.insert(k.clone(), n);
    }
    Ok(out)
}

fn tau_threshold_non_null(v: Option<&serde_json::Value>) -> bool {
    match v {
        Some(serde_json::Value::Number(n)) => n.as_f64().is_some(),
        Some(serde_json::Value::Object(m)) => m.get("threshold").and_then(|x| x.as_f64()).is_some(),
        _ => false,
    }
}

fn load_null_tau_block_languages(bundle_path: &Path) -> HashSet<String> {
    let Ok(text) = fs::read_to_string(bundle_path) else {
        return HashSet::new();
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return HashSet::new();
    };
    let Some(map) = v.get("tau_by_language").and_then(|x| x.as_object()) else {
        return HashSet::new();
    };
    let global_is_null = !tau_threshold_non_null(v.get("tau_block"));
    let mut any_non_null = false;
    let mut null_langs = HashSet::new();
    for (lang, entry) in map {
        let lang_tau = entry.get("tau_block");
        let is_null = match lang_tau {
            Some(val) => !tau_threshold_non_null(Some(val)),
            None => global_is_null,
        };
        if is_null {
            null_langs.insert(lang.clone());
        } else {
            any_non_null = true;
        }
    }
    if any_non_null {
        null_langs
    } else {
        HashSet::new()
    }
}

fn load_baseline(path: &Path) -> Result<Baseline, ToolError> {
    if !path.is_file() {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        return Err(ToolError(format!("baseline missing: {}; create it with --update-baseline --allow-new", name)));
    }
    let text = fs::read_to_string(path).map_err(|e| ToolError(e.to_string()))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| ToolError(e.to_string()))?;
    let files = v.get("files").and_then(|x| x.as_object()).ok_or_else(|| ToolError("'files'".to_string()))?;
    let model_findings = match v.get("model_findings") {
        Some(x) => {
            let obj = x.as_object().ok_or_else(|| ToolError("'model_findings'".to_string()))?;
            Some(parse_baseline_counts(obj)?)
        }
        None => None,
    };
    Ok(Baseline { files: parse_baseline_counts(files)?, model_findings })
}

fn py_json_escape(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if (c as u32) <= 0x7e => out.push(c),
            c => {
                let cp = c as u32;
                if cp <= 0xffff {
                    out.push_str(&format!("\\u{:04x}", cp));
                } else {
                    let v = cp - 0x10000;
                    let hi = 0xd800 + (v >> 10);
                    let lo = 0xdc00 + (v & 0x3ff);
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", hi, lo));
                }
            }
        }
    }
    out
}

fn write_count_map(s: &mut String, counts: &BTreeMap<String, usize>) {
    if counts.is_empty() {
        s.push_str("{}");
    } else {
        s.push_str("{\n");
        let n = counts.len();
        for (i, (k, v)) in counts.iter().enumerate() {
            s.push_str(&format!("    \"{}\": {}", py_json_escape(k), v));
            if i + 1 < n { s.push(','); }
            s.push('\n');
        }
        s.push_str("  }");
    }
}

fn write_baseline(path: &Path, counts: &BTreeMap<String, usize>, model_counts: Option<&BTreeMap<String, usize>>) -> Result<(), ToolError> {
    if let Some(parent) = path.parent() { fs::create_dir_all(parent).map_err(|e| ToolError(e.to_string()))?; }
    let mut s = String::new();
    s.push_str("{\n  \"version\": 1,\n  \"files\": ");
    write_count_map(&mut s, counts);
    if let Some(mc) = model_counts {
        s.push_str(",\n  \"model_findings\": ");
        write_count_map(&mut s, mc);
    }
    s.push_str("\n}\n");
    fs::write(path, s).map_err(|e| ToolError(e.to_string()))?;
    Ok(())
}

fn model_finding_key(f: &ModelFinding) -> String {
    format!("{}::model-{}", f.file_path, f.tier)
}

fn update_baseline(
    root: &Path,
    allow_new: bool,
    baseline_path: &Path,
    url: Option<&str>,
    native: Option<&test_audit::native_xgb::NativeModel>,
) -> Result<i32, ToolError> {
    let candidates = discover(root)?;
    let (found, tests) = scan_paths(root, &candidates)?;
    if tests == 0 {
        return Err(ToolError("no test functions were found; refusing to write the baseline".into()));
    }
    let (counts, _) = tally(&found);
    let previous = if baseline_path.is_file() { load_baseline(baseline_path)? } else { Baseline::default() };
    let previous_model = previous.model_findings.clone().unwrap_or_default();
    let model_counts: Option<BTreeMap<String, usize>> = if url.is_some() || native.is_some() {
        let eligible = eligible_records_for(root, &candidates)?;
        let findings = match native {
            Some(model) => model.evaluate(&eligible),
            None => evaluate_model_endpoint(url.unwrap(), &eligible)?,
        };
        let mut mc = BTreeMap::new();
        for f in &findings {
            if f.tier != "ok" {
                *mc.entry(model_finding_key(f)).or_insert(0) += 1;
            }
        }
        Some(mc)
    } else {
        None
    };
    let mut raised: Vec<String> = counts
        .iter()
        .filter(|(k, n)| **n > *previous.files.get(*k).unwrap_or(&0))
        .map(|(k, _)| k.clone())
        .collect();
    if let Some(mc) = &model_counts {
        raised.extend(
            mc.iter()
                .filter(|(k, n)| **n > *previous_model.get(*k).unwrap_or(&0))
                .map(|(k, _)| k.clone()),
        );
    }
    if !raised.is_empty() && !allow_new {
        let shown: Vec<String> = raised.iter().take(10).cloned().collect();
        eprintln!("ERROR refusing to raise or add baseline entries for: {}; fix the tests, or pass --allow-new to accept them", shown.join(", "));
        return Ok(2);
    }
    write_baseline(baseline_path, &counts, model_counts.as_ref())?;
    let total: usize = counts.values().sum();
    let model_total: usize = model_counts.as_ref().map(|m| m.values().sum()).unwrap_or(0);
    if model_counts.is_some() {
        println!("{}: baseline now {} findings in {} keys ({} model findings)", CHECK, total, counts.len(), model_total);
    } else {
        println!("{}: baseline now {} findings in {} keys", CHECK, total, counts.len());
    }
    Ok(0)
}

struct Failure {
    path: String,
    message: String,
    remedy: String,
    line: Option<usize>,
}

struct DiffState {
    records: Vec<dump::DumpRecord>,
    file_sibling_records: Vec<dump::DumpRecord>,
    impacted_files: Vec<String>,
    touched_test_files: std::collections::HashSet<String>,
    sut_modified_keys: Vec<(String, String)>,
    strict_sut: bool,
    assertion_weakening: Vec<test_audit::diff::AssertionDelta>,
    deleted_tests: Vec<test_audit::diff::DeletedTestFinding>,
}

fn contains_ident_word(haystack: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let bytes = haystack.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = haystack[pos..].find(ident) {
        let start = pos + rel;
        let end = start + ident.len();
        let before_ok = start == 0 || !is_word(bytes[start - 1]);
        let after_ok = end == bytes.len() || !is_word(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        pos = end;
    }
    false
}

fn lang_bucket(path: &str) -> Option<&'static str> {
    if path.ends_with(".py") {
        Some("py")
    } else if path.ends_with(".cs") {
        Some("cs")
    } else if path.ends_with(".rs") {
        Some("rs")
    } else if path.ends_with(".ts")
        || path.ends_with(".tsx")
        || path.ends_with(".js")
        || path.ends_with(".jsx")
        || path.ends_with(".mjs")
        || path.ends_with(".cjs")
    {
        Some("ts")
    } else {
        None
    }
}

fn is_cross_helper_source(path: &str) -> bool {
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

fn is_potential_test_file(path: &str) -> bool {
    if in_scope(path) {
        return true;
    }
    if path.ends_with(".rs") {
        let parts: Vec<&str> = path.split('/').collect();
        let name = parts.last().copied().unwrap_or(path);
        return parts.contains(&"tests") || name.starts_with("test_") || name.ends_with("_test.rs");
    }
    let name = path.rsplit('/').next().unwrap_or(path);
    name.contains(".test.") || name.contains(".spec.")
}

fn collect_filter_tokens(root: &Path, files: &[String], changed: &BTreeMap<String, Vec<[u32; 2]>>) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    for p in files {
        let abs = root.join(p);
        tokens.extend(test_audit::diff::changed_file_filter_tokens(&abs, &changed[p]));
    }
    tokens.sort();
    tokens.dedup();
    tokens
}

fn collect_meaningful_tokens(root: &Path, files: &[String], changed: &BTreeMap<String, Vec<[u32; 2]>>) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    for p in files {
        let abs = root.join(p);
        let syms = test_audit::diff::changed_symbols(&abs, &changed[p]);
        let long: Vec<String> = syms.iter().filter(|t| t.len() >= 3).cloned().collect();
        if !long.is_empty() {
            tokens.extend(long);
        } else {
            tokens.extend(syms);
        }
    }
    tokens.sort();
    tokens.dedup();
    tokens
}

fn compute_diff_select(
    root: &Path,
    changed: &BTreeMap<String, Vec<[u32; 2]>>,
    deleted_files: &[String],
    strict_sut: bool,
    include_reverse_deps: bool,
    max_reverse_dep_files: usize,
    base_ref: &str,
) -> Result<Option<DiffState>, ToolError> {
    use std::collections::HashSet;
    let effective_reverse_deps = include_reverse_deps || strict_sut;
    // Phase A: classify changed paths and extract modified symbols.
    let changed_test_files: HashSet<String> = changed
        .keys()
        .filter(|p| is_potential_test_file(p) && !test_audit::diff::is_generated_or_ignored_path(p) && root.join(p).is_file())
        .cloned()
        .collect();
    let changed_non_test: Vec<String> = changed
        .keys()
        .filter(|p| {
            test_audit::diff::is_source_file(p)
                && !is_potential_test_file(p)
                && !test_audit::diff::is_generated_or_ignored_path(p)
                && root.join(p).is_file()
        })
        .cloned()
        .collect();
    let mut changed_prod: Vec<String> = Vec::new();
    let mut changed_cross_helpers: Vec<String> = Vec::new();
    let mut scan_langs: HashSet<&'static str> = HashSet::new();
    for p in &changed_non_test {
        if is_cross_helper_source(p) {
            if effective_reverse_deps {
                if let Some(lb) = lang_bucket(p) {
                    scan_langs.insert(lb);
                }
            }
            changed_cross_helpers.push(p.clone());
        } else {
            if effective_reverse_deps {
                if let Some(lb) = lang_bucket(p) {
                    scan_langs.insert(lb);
                }
            }
            changed_prod.push(p.clone());
        }
    }
    // C# files inside *Tests/ dirs without test methods (e.g. Preflight harness helpers
    // or NoOp fakes) act as cross-file helpers; fan-out to unmodified test files is gated
    // behind --include-reverse-deps while direct assertion weakening inside asserting
    // helpers stays active in default --diff.
    for p in &changed_test_files {
        if p.ends_with(".cs") {
            if let Ok(src) = fs::read_to_string(root.join(p)) {
                if test_audit::csharp::count_test_methods_in_csharp(&src) == 0 {
                    changed_cross_helpers.push(p.clone());
                    if effective_reverse_deps {
                        scan_langs.insert("cs");
                    }
                }
            }
        }
    }
    let mut helper_assertion_weakening: Vec<test_audit::diff::AssertionDelta> = Vec::new();
    for p in &changed_cross_helpers {
        let language = match lang_bucket(p) {
            Some("py") => "python",
            Some("cs") => "csharp",
            Some("rs") => "rust",
            Some("ts") => "typescript",
            _ => continue,
        };
        let Some(base_src) = test_audit::diff::git_show_file(root, base_ref, p) else {
            continue;
        };
        let Ok(head_src) = fs::read_to_string(root.join(p)) else {
            continue;
        };
        helper_assertion_weakening.extend(test_audit::diff::detect_helper_assertion_weakening(
            language, p, &base_src, &head_src,
        ));
    }
    let prod_tokens = if effective_reverse_deps {
        collect_meaningful_tokens(root, &changed_prod, changed)
    } else {
        Vec::new()
    };
    let prod_filter_tokens = if effective_reverse_deps {
        collect_filter_tokens(root, &changed_prod, changed)
    } else {
        Vec::new()
    };
    let helper_filter_tokens = if effective_reverse_deps {
        collect_filter_tokens(root, &changed_cross_helpers, changed)
    } else {
        Vec::new()
    };
    let deleted_test_files: Vec<String> = deleted_files
        .iter()
        .filter(|p| is_potential_test_file(p) && !test_audit::diff::is_generated_or_ignored_path(p))
        .cloned()
        .collect();

    // Phase B: parallel byte/identifier pre-filter across repo test files.
    let all_files = test_audit::discover::discover_all_files(root)?;
    let scan_tokens_nonempty = !prod_filter_tokens.is_empty() || !helper_filter_tokens.is_empty();
    let prefilter_hits: Vec<(String, bool, bool)> = if scan_tokens_nonempty && !scan_langs.is_empty() {
        let repo_tests: Vec<&String> = all_files
            .iter()
            .filter(|p| {
                !changed_test_files.contains(*p)
                    && is_potential_test_file(p)
                    && !test_audit::diff::is_generated_or_ignored_path(p)
                    && lang_bucket(p).is_some_and(|lb| scan_langs.contains(lb))
            })
            .collect();
        repo_tests
            .par_iter()
            .filter_map(|p| {
                let bytes = fs::read(root.join(p)).ok()?;
                let text = std::str::from_utf8(&bytes).ok()?;
                let prod_hit = effective_reverse_deps
                    && !prod_filter_tokens.is_empty()
                    && prod_filter_tokens.iter().any(|t| contains_ident_word(text, t));
                let helper_hit = !helper_filter_tokens.is_empty()
                    && helper_filter_tokens.iter().any(|t| contains_ident_word(text, t));
                if prod_hit || helper_hit {
                    Some(((*p).clone(), prod_hit, helper_hit))
                } else {
                    None
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut cross_helper_hit_files: HashSet<String> = HashSet::new();
    let mut candidate_test_files: HashSet<String> = changed_test_files.clone();
    let mut helper_hits: Vec<String> = Vec::new();
    let mut prod_only_hits: Vec<String> = Vec::new();
    if effective_reverse_deps {
        for (p, prod_hit, helper_hit) in prefilter_hits {
            if helper_hit {
                helper_hits.push(p);
            } else if prod_hit {
                prod_only_hits.push(p);
            }
        }
        helper_hits.sort();
        helper_hits.dedup();
        prod_only_hits.sort();
        prod_only_hits.dedup();
        let mut remaining = if max_reverse_dep_files > 0 { max_reverse_dep_files } else { usize::MAX };
        for p in helper_hits.into_iter().take(remaining) {
            cross_helper_hit_files.insert(p.clone());
            candidate_test_files.insert(p);
            remaining = remaining.saturating_sub(1);
        }
        for p in prod_only_hits.into_iter().take(remaining) {
            candidate_test_files.insert(p);
        }
    }

    if candidate_test_files.is_empty() && deleted_test_files.is_empty() && helper_assertion_weakening.is_empty() {
        return Ok(None);
    }

    let extra_prod_files: HashSet<String> = changed_prod.iter().cloned().collect();
    let rid = default_repo_id(root);
    let extracted = if candidate_test_files.is_empty() {
        Vec::new()
    } else {
        dump::build_records_for_files(root, &rid, &all_files, &candidate_test_files, &extra_prod_files)?
    };
    let changed_prod_set: HashSet<&str> = changed_prod.iter().map(|s| s.as_str()).collect();
    let mut selected: Vec<dump::DumpRecord> = Vec::new();
    for rec_ref in &extracted {
        let mut rec = rec_ref.clone();
        let mut reason: Option<&str> = None;
        if changed_test_files.contains(&rec.file_path) {
            let hunks = &changed[&rec.file_path];
            if test_audit::diff::path_overlaps_hunks(&rec.file_path, hunks, rec.span) {
                reason = Some("test_modified");
            } else if rec
                .helper_line_spans
                .iter()
                .any(|hs| test_audit::diff::path_overlaps_hunks(&rec.file_path, hunks, *hs))
            {
                reason = Some("helper_modified");
            }
        }
        if reason.is_none() && cross_helper_hit_files.contains(&rec.file_path) {
            let mut hay = rec.test_code_normalized.clone();
            for h in &rec.inlined_helpers {
                hay.push('\n');
                hay.push_str(h);
            }
            if helper_filter_tokens.iter().any(|t| contains_ident_word(&hay, t)) {
                reason = Some("helper_modified");
            }
        }
        if reason.is_none() && effective_reverse_deps {
            if let (Some(sut), Some(sut_span)) = (rec.sut_file_path.as_deref(), rec.sut_line_span) {
                if let Some(hunks) = changed.get(sut) {
                    if changed_prod_set.contains(sut)
                        && test_audit::diff::path_overlaps_hunks(sut, hunks, sut_span)
                    {
                        let hay = format!(
                            "{}\n{}\n{}",
                            rec.test_code_normalized,
                            rec.resolved_sut.iter().map(|s| s.code.as_str()).collect::<Vec<_>>().join("\n"),
                            rec.resolved_sut_callees.iter().map(|s| s.code.as_str()).collect::<Vec<_>>().join("\n")
                        );
                        if prod_tokens.is_empty() || prod_tokens.iter().any(|t| hay.contains(t.as_str())) {
                            reason = Some("sut_modified");
                        }
                    }
                }
            }
        }
        if let Some(r) = reason {
            rec.diff_reason = Some(r.to_string());
            selected.push(rec);
        }
    }
    let mut impacted_set: std::collections::BTreeSet<String> = selected.iter().map(|r| r.file_path.clone()).collect();
    for p in &changed_test_files {
        impacted_set.insert(p.clone());
    }
    for p in &deleted_test_files {
        impacted_set.insert(p.clone());
    }
    for d in &helper_assertion_weakening {
        impacted_set.insert(d.file_path.clone());
    }
    if impacted_set.is_empty() {
        return Ok(None);
    }
    let impacted_files: Vec<String> = impacted_set.into_iter().collect();
    let touched_test_files: HashSet<String> = selected
        .iter()
        .filter(|r| matches!(r.diff_reason.as_deref(), Some("test_modified") | Some("helper_modified")))
        .map(|r| r.file_path.clone())
        .collect();
    let sut_modified_keys: Vec<(String, String)> = selected
        .iter()
        .filter(|r| r.diff_reason.as_deref() == Some("sut_modified"))
        .map(|r| (r.file_path.clone(), r.test_id.clone()))
        .collect();
    let mut by_file: BTreeMap<String, Vec<dump::DumpRecord>> = BTreeMap::new();
    for rec in &selected {
        if matches!(rec.diff_reason.as_deref(), Some("test_modified") | Some("helper_modified")) {
            by_file.entry(rec.file_path.clone()).or_default().push(rec.clone());
        }
    }
    let all_head_by_file: BTreeMap<String, Vec<dump::DumpRecord>> = {
        let mut m: BTreeMap<String, Vec<dump::DumpRecord>> = BTreeMap::new();
        for rec in &extracted {
            m.entry(rec.file_path.clone()).or_default().push(rec.clone());
        }
        m
    };

    let acknowledgement = test_audit::diff::extract_assert_weakened_trailer(root);
    let mut base_by_file: BTreeMap<String, Vec<dump::DumpRecord>> = BTreeMap::new();
    let mut pr_new_test_records: Vec<dump::DumpRecord> = Vec::new();
    let mut deleted_tests: Vec<test_audit::diff::DeletedTestFinding> = Vec::new();

    for file in &changed_test_files {
        let head_all = all_head_by_file.get(file).map(|v| v.as_slice()).unwrap_or(&[]);
        let Some(base_src) = test_audit::diff::git_show_file(root, base_ref, file) else {
            // Entirely new test file in PR.
            pr_new_test_records.extend(head_all.iter().cloned());
            continue;
        };
        let language = head_all
            .first()
            .map(|r| r.language.as_str())
            .or_else(|| match lang_bucket(file) {
                Some("py") => Some("python"),
                Some("cs") => Some("csharp"),
                Some("rs") => Some("rust"),
                Some("ts") => Some("typescript"),
                _ => None,
            })
            .unwrap_or("");
        if language.is_empty() {
            continue;
        }
        let mut sut_context: Vec<dump::SutEntry> = Vec::new();
        for r in head_all {
            for e in r.resolved_sut.iter().chain(r.resolved_sut_callees.iter()) {
                if !sut_context.iter().any(|x| x.path == e.path && x.symbol == e.symbol) {
                    sut_context.push(e.clone());
                }
            }
        }
        let base_records = dump::extract_test_records_from_str(language, file, &base_src, &sut_context);
        let base_ids: HashSet<&str> = base_records.iter().map(|b| b.test_id.as_str()).collect();
        for hr in head_all {
            if !base_ids.contains(hr.test_id.as_str()) {
                pr_new_test_records.push(hr.clone());
            }
        }
        deleted_tests.extend(test_audit::diff::detect_deleted_tests(
            &base_records,
            head_all,
            acknowledgement.as_deref(),
        ));
        base_by_file.insert(file.clone(), base_records);
    }
    for file in &deleted_test_files {
        let Some(base_src) = test_audit::diff::git_show_file(root, base_ref, file) else {
            continue;
        };
        let language = match lang_bucket(file) {
            Some("py") => "python",
            Some("cs") => "csharp",
            Some("rs") => "rust",
            Some("ts") => "typescript",
            _ => continue,
        };
        let base_records = dump::extract_test_records_from_str(language, file, &base_src, &[]);
        deleted_tests.extend(test_audit::diff::detect_deleted_tests(
            &base_records,
            &[],
            acknowledgement.as_deref(),
        ));
    }
    deleted_tests.sort_by(|a, b| (a.file_path.as_str(), a.test_id.as_str()).cmp(&(b.file_path.as_str(), b.test_id.as_str())));

    let mut assertion_weakening: Vec<test_audit::diff::AssertionDelta> = helper_assertion_weakening;
    for (file, head_records) in &by_file {
        let Some(base_records) = base_by_file.get(file) else { continue };
        let head_all = all_head_by_file.get(file).map(|v| v.as_slice()).unwrap_or(&[]);
        assertion_weakening.extend(test_audit::diff::detect_assertion_weakening_with_context(
            base_records,
            head_records,
            head_all,
            &pr_new_test_records,
        ));
    }
    assertion_weakening.sort_by(|a, b| (a.file_path.as_str(), a.test_id.as_str()).cmp(&(b.file_path.as_str(), b.test_id.as_str())));
    assertion_weakening.dedup_by(|a, b| a.file_path == b.file_path && a.test_id == b.test_id);

    // Keep sibling records only for files represented in selected impacted tests.
    let selected_files: HashSet<String> = selected.iter().map(|r| r.file_path.clone()).collect();
    let file_sibling_records: Vec<dump::DumpRecord> = extracted
        .into_iter()
        .filter(|r| selected_files.contains(&r.file_path))
        .collect();
    Ok(Some(DiffState {
        records: selected,
        file_sibling_records,
        impacted_files,
        touched_test_files,
        sut_modified_keys,
        strict_sut,
        assertion_weakening,
        deleted_tests,
    }))
}

#[allow(clippy::too_many_arguments)]
fn check_mode(
    root: &Path,
    paths: Option<&[String]>,
    baseline_path: &Path,
    zero_items_applies: bool,
    model_endpoint: Option<&str>,
    native_model: Option<&test_audit::native_xgb::NativeModel>,
    tier_rt: Option<&TierRuntime<'_>>,
    verify_cfg: Option<&VerifyConfig>,
    ref_cfg: Option<&test_audit::referee::RefereeConfig>,
    verified_only: bool,
    show_unverified_audit: bool,
    cache_path: Option<&Path>,
    diff_state: Option<&DiffState>,
    suite_rollup: bool,
    rollup_cfg: &RollupConfig,
    harden_json: Option<&Path>,
    explain: bool,
) -> Result<i32, ToolError> {
    let scoped = paths.is_some() || diff_state.is_some();
    let candidates: Vec<String> = if let Some(ds) = diff_state {
        ds.impacted_files.iter().filter(|p| in_scope(p) && root.join(p).is_file()).cloned().collect()
    } else if let Some(ps) = paths {
        ps.iter().filter(|p| in_scope(p) && root.join(p).is_file()).cloned().collect()
    } else {
        discover(root)?
    };
    let (found, tests) = scan_paths(root, &candidates)?;
    let (counts, first) = tally(&found);
    let baseline = load_baseline(baseline_path)?;
    let mut failures: Vec<Failure> = Vec::new();
    for (key, &count) in counts.iter() {
        let path_part = key.rsplit_once("::").map(|(p, _)| p).unwrap_or(key.as_str());
        let exempt_suspended = diff_state
            .map(|ds| ds.touched_test_files.contains(path_part))
            .unwrap_or(false);
        let allowed = if exempt_suspended { 0 } else { *baseline.files.get(key).unwrap_or(&0) };
        if count > allowed {
            let finding = &first[key];
            let rule = key.rsplit("::").next().unwrap_or("");
            failures.push(Failure {
                path: finding.path.clone(),
                message: format!("{}: {} test(s), baseline allows {}; first: {}", rule, count, allowed, finding.test),
                remedy: hint_for(rule).to_string(),
                line: Some(finding.line),
            });
        }
    }
    if !scoped {
        for (key, &allowed) in baseline.files.iter() {
            let actual = *counts.get(key).unwrap_or(&0);
            if actual < allowed {
                let (path, rule) = key.rsplit_once("::").unwrap_or((key.as_str(), ""));
                failures.push(Failure {
                    path: path.to_string(),
                    message: format!("{}: findings fell from {} to {}", rule, allowed, actual),
                    remedy: "lock the gain in: rerun with --update-baseline".into(),
                    line: None,
                });
            }
        }
    }
    let scanned = candidates.len();
    if tests == 0 && zero_items_applies {
        failures = vec![Failure {
            path: ".".into(),
            message: "scanned zero items; the check cannot prove anything".into(),
            remedy: "check the scan root".into(),
            line: None,
        }];
    }
    let mut audit: Vec<ModelFinding> = Vec::new();
    let mut verify_resp: Option<VerifyResponse> = None;
    let mut referee_outcome: Option<test_audit::referee::RefereeOutcome> = None;
    let mut rollup_report: Option<RollupReport> = None;
    let force_tier2 = diff_state
        .map(|ds| ds.strict_sut && !ds.sut_modified_keys.is_empty())
        .unwrap_or(false)
        && verify_cfg.is_some();
    let tier2_active = model_endpoint.is_some()
        || native_model.is_some()
        || tier_rt.is_some_and(|rt| rt.tier == ModelTier::Deep)
        || force_tier2;
    let selected_keys: Option<HashSet<(String, String)>> = diff_state.map(|ds| {
        ds.records
            .iter()
            .map(|r| (r.file_path.clone(), r.test_id.clone()))
            .collect()
    });
    let diff_eligible: Option<Vec<dump::DumpRecord>> = diff_state.map(|ds| {
        let src = if suite_rollup { &ds.file_sibling_records } else { &ds.records };
        src.iter()
            .filter(|r| r.static_signals.rules.iter().all(|rule| !is_blocking_rule(rule)))
            .cloned()
            .collect()
    });
    let diff_selected_eligible: Option<Vec<dump::DumpRecord>> = diff_state.map(|ds| {
        ds.records
            .iter()
            .filter(|r| r.static_signals.rules.iter().all(|rule| !is_blocking_rule(rule)))
            .cloned()
            .collect()
    });
    let diff_touched_keys: Option<HashSet<(String, String)>> = diff_state.map(diff_touched_test_keys);
    let mut model_results: Vec<ModelFinding> = Vec::new();
    let mut model_records: Vec<dump::DumpRecord> = Vec::new();
    if tier2_active {
        let (recs, mfs) = model_findings_for(
            root,
            &candidates,
            model_endpoint,
            native_model,
            tier_rt,
            diff_eligible.as_deref(),
            diff_touched_keys.as_ref(),
            explain,
        )?;
        model_records = recs;
        model_results = mfs;
        if suite_rollup && !model_results.is_empty() {
            let report = rollup_report_for(&model_records, &model_results, rollup_cfg);
            let retained: HashSet<(String, String)> = report
                .retained_findings
                .iter()
                .map(|f| (f.file_path.clone(), f.test_id.clone()))
                .collect();
            for f in &mut model_results {
                if f.tier != "ok" && !retained.contains(&(f.file_path.clone(), f.test_id.clone())) {
                    f.tier = "ok".into();
                }
            }
            rollup_report = Some(report);
        }
        if let Some(sk) = &selected_keys {
            model_results.retain(|f| sk.contains(&(f.file_path.clone(), f.test_id.clone())));
            model_records.retain(|r| sk.contains(&(r.file_path.clone(), r.test_id.clone())));
        }
        if let Some(ds) = diff_state {
            if force_tier2 {
                for (f, t) in &ds.sut_modified_keys {
                    if !model_results.iter().any(|m| &m.file_path == f && &m.test_id == t) {
                        model_results.push(ModelFinding {
                            file_path: f.clone(),
                            test_id: t.clone(),
                            defect_probability: 1.0,
                            category: "sut-modified".into(),
                            tier: "block".into(),
                            reasons: Vec::new(),
                        });
                    }
                }
            }
        }
    }
    let mut model_counts: BTreeMap<String, usize> = BTreeMap::new();
    if tier2_active && baseline.model_findings.is_some() {
        for f in &model_results {
            if f.tier == "block" || (f.tier == "audit" && show_unverified_audit) {
                *model_counts.entry(model_finding_key(f)).or_insert(0) += 1;
            }
        }
    }
    if tier2_active && verify_cfg.is_some() && ref_cfg.is_some() {
        let vcfg = verify_cfg.unwrap();
        let rcfg = ref_cfg.unwrap();
        let recs = &model_records;
        let mut rcfg_eff = rcfg.clone();
        if rcfg_eff.exclude_keys.is_empty() {
            rcfg_eff.exclude_keys = baseline_exempt_keys(&first, &counts, &baseline.files, recs);
        }
        let shortlist = test_audit::referee::build_shortlist(recs, &model_results, &rcfg_eff);
        let mut cache = cache_path.map(test_audit::verify_cache::VerifyCache::load).unwrap_or_default();
        let mut cached_items: Vec<VerifyItem> = Vec::new();
        let mut miss_keys: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
        let mut key_by_test: HashMap<(String, String), String> = HashMap::new();
        let pre_skipped_keys: std::collections::HashSet<(String, String)> = shortlist
            .pre_skipped
            .iter()
            .map(|s| (s.file_path.clone(), s.test_id.clone()))
            .collect();
        for e in &shortlist.entries {
            let k = (e.file_path.clone(), e.test_id.clone());
            if pre_skipped_keys.contains(&k) {
                continue;
            }
            if let Some(rec) = recs.iter().find(|r| r.file_path == e.file_path && r.test_id == e.test_id) {
                let key = test_audit::verify_cache::pair_cache_key(rec);
                key_by_test.insert(k.clone(), key.clone());
                if cache_path.is_some() {
                    if let Some(mut item) = cache.get(&key) {
                        item.cached = true;
                        cached_items.push(item);
                        continue;
                    }
                }
            }
            miss_keys.insert(k);
        }
        let miss_records: Vec<dump::DumpRecord> = recs.iter().filter(|r| miss_keys.contains(&(r.file_path.clone(), r.test_id.clone()))).cloned().collect();
        let mut fresh = VerifyResponse::default();
        if !miss_records.is_empty() {
            let miss_findings: Vec<ModelFinding> = model_results.iter().filter(|f| miss_keys.contains(&(f.file_path.clone(), f.test_id.clone()))).cloned().collect();
            fresh = run_verify(root, &miss_records, &miss_findings, vcfg)?;
            if let Some(cp) = cache_path {
                for item in &fresh.verified {
                    if let Some(key) = key_by_test.get(&(item.file_path.clone(), item.test_id.clone())) {
                        cache.insert(key.clone(), item);
                    }
                }
                cache.version = 1;
                cache.save(cp)?;
            }
        }
        let mut combined = VerifyResponse {
            verified: Vec::new(),
            skipped: fresh.skipped.clone(),
            elapsed_s: fresh.elapsed_s,
            redundant_tests: fresh.redundant_tests.clone(),
            unchecked_outcomes: fresh.unchecked_outcomes.clone(),
            redundancy_valid: fresh.redundancy_valid,
            matrix_complete: fresh.matrix_complete,
            redundancy_status: fresh.redundancy_status.clone(),
        };
        combined.verified.extend(cached_items);
        combined.verified.extend(fresh.verified);
        let outcome = test_audit::referee::adjudicate(&shortlist, &model_results, &combined, &rcfg_eff)?;
        for f in &outcome.failures {
            failures.push(Failure {
                path: f.file_path.clone(),
                message: f.message.clone(),
                remedy: hint_for("verified-defect").to_string(),
                line: if f.line > 0 { Some(f.line) } else { None },
            });
        }
        audit = outcome.audits.clone();
        referee_outcome = Some(outcome);
        verify_resp = Some(combined);
    } else if tier2_active {
        for f in &model_results {
            match f.tier.as_str() {
                "block" => {
                    let key = model_finding_key(f);
                    let baselined = baseline
                        .model_findings
                        .as_ref()
                        .map(|bf| model_counts.get(&key).copied().unwrap_or(0) <= *bf.get(&key).unwrap_or(&0))
                        .unwrap_or(false);
                    if !baselined {
                        failures.push(Failure {
                            path: f.file_path.clone(),
                            message: format!(
                                "model tier block: {} (test {}, probability {:.3}){}",
                                f.category,
                                f.test_id,
                                f.defect_probability,
                                reasons_suffix(&f.reasons)
                            ),
                            remedy: "inspect the named test".into(),
                            line: None,
                        });
                    }
                }
                "audit" => audit.push(f.clone()),
                _ => {}
            }
        }
    } else if let Some(vcfg) = verify_cfg {
        let recs = match &diff_selected_eligible {
            Some(r) => r.clone(),
            None => eligible_records_for(root, &candidates)?,
        };
        let resp = run_verify(root, &recs, &model_results, vcfg)?;
        for v in &resp.verified {
            let has_survivor = v.sac_counts.as_ref().map(|s| s.s >= 1).unwrap_or(!v.surviving_diffs.is_empty());
            if v.verdict == "verified_defect" && has_survivor {
                let sac_str = v.sac_counts.as_ref().map(|s| format!("S={}, A={}, C={}, ", s.s, s.a, s.c)).unwrap_or_default();
                let diffs = format_surviving_diffs(&v.surviving_diffs);
                failures.push(Failure {
                    path: v.file_path.clone(),
                    message: format!("verified-defect: {} {} ({}{:.2}s){}", v.test_id, v.verdict_reason, sac_str, v.elapsed_s, diffs),
                    remedy: hint_for("verified-defect").to_string(),
                    line: if v.line > 0 { Some(v.line) } else { None },
                });
            }
        }
        verify_resp = Some(resp);
    }
    if tier2_active {
        if let Some(bf) = &baseline.model_findings {
            for (key, &count) in &model_counts {
                if !show_unverified_audit && key.ends_with("::model-audit") {
                    continue;
                }
                let allowed = *bf.get(key).unwrap_or(&0);
                if count > allowed {
                    let path = key.rsplit_once("::").map(|(p, _)| p).unwrap_or(key.as_str()).to_string();
                    failures.push(Failure {
                        path,
                        message: format!("{}: {} net-new model finding(s), baseline allows {}", key, count, allowed),
                        remedy: "inspect the named test".into(),
                        line: None,
                    });
                }
            }
            if !scoped {
                for (key, &allowed) in bf {
                    if !show_unverified_audit && key.ends_with("::model-audit") {
                        continue;
                    }
                    let actual = *model_counts.get(key).unwrap_or(&0);
                    if actual < allowed {
                        let path = key.rsplit_once("::").map(|(p, _)| p).unwrap_or(key.as_str()).to_string();
                        failures.push(Failure {
                            path,
                            message: format!("{}: model findings fell from {} to {}", key, allowed, actual),
                            remedy: "lock the gain in: rerun with --update-baseline".into(),
                            line: None,
                        });
                    }
                }
            }
        }
    }
    if let Some(ds) = diff_state {
        for d in &ds.assertion_weakening {
            let reasons = d.reasons.join(", ");
            failures.push(Failure {
                path: d.file_path.clone(),
                message: format!("[diff-assertion-weakened] {} ({})", d.test_id, reasons),
                remedy: "restore the removed or strengthened assertion contract".into(),
                line: None,
            });
        }
        for dt in &ds.deleted_tests {
            if !dt.acknowledged {
                failures.push(Failure {
                    path: dt.file_path.clone(),
                    message: format!("[diff-test-deleted] {} (base assertions: {})", dt.test_id, dt.base_assertions),
                    remedy: "restore the deleted test or acknowledge with an Assert-Weakened: commit trailer".into(),
                    line: None,
                });
            }
        }
    }
    if !show_unverified_audit || (verified_only && verify_resp.is_some()) {
        audit.clear();
    }
    for f in &failures {
        let location = match f.line { Some(l) => format!("{}:{}", f.path, l), None => f.path.clone() };
        println!("FAIL {} - {} {}\nRemedy: {}", CHECK, location, f.message, f.remedy);
    }
    for f in &audit {
        println!("WARN {} {} [model-audit] probability {:.3} {}{}", f.file_path, f.test_id, f.defect_probability, f.category, reasons_suffix(&f.reasons));
    }
    if let Some(resp) = &verify_resp {
        for v in &resp.verified {
            if v.verdict == "verify_crash_only" {
                let sac_str = v.sac_counts.as_ref().map(|s| format!("S={} A={} C={}", s.s, s.a, s.c)).unwrap_or_default();
                println!("INFO {} {} [verify-crash-only] {} ({})", v.file_path, v.test_id, v.verdict_reason, sac_str);
            }
        }
    }
    if let Some(report) = &rollup_report {
        print_rollup_summary(report);
    }
    if let Some(ds) = diff_state {
        for dt in &ds.deleted_tests {
            if dt.acknowledged {
                let ack = dt.acknowledgement.as_deref().unwrap_or("Assert-Weakened:");
                println!("INFO {} {} [diff-test-deleted-acknowledged] {}", dt.file_path, dt.test_id, ack);
            }
        }
        if !ds.strict_sut || !force_tier2 {
            for (f, t) in &ds.sut_modified_keys {
                println!("WARN {} {} [sut-modified-weak-oracle] production SUT changed on diff; verify assertions or rerun with --verify --diff-strict-sut", f, t);
            }
        }
    }
    if tier2_active {
        println!("{}: {} model audit warning(s)", CHECK, audit.len());
    }
    if let Some(o) = &referee_outcome {
        if show_unverified_audit && o.unverified_downgraded > 0 {
            println!("WARN {} test(s) unverified (inconclusive) -> kept as non-blocking [model-audit]", o.unverified_downgraded);
        }
        if o.crash_only_info > 0 {
            println!("INFO {} test(s) killed mutants via crashes only with no surviving mutant (non-blocking [verify-crash-only])", o.crash_only_info);
        }
        let refuted = o.refuted_blocks + o.refuted_audits;
        if refuted > 0 {
            println!("INFO {} model-flagged test(s) refuted by assertion kills ({} block->ok, {} audit->ok)", refuted, o.refuted_blocks, o.refuted_audits);
        }
    }
    if let Some(resp) = &verify_resp {
        println!("{}", summary_line(resp));
    }
    if let (Some(resp), Some(path)) = (verify_resp.as_ref(), harden_json) {
        let base_ref = verify_cfg.and_then(|c| c.base_ref.as_deref());
        let report = build_harden_report(root, &resp.verified, rollup_report.as_ref(), base_ref);
        write_harden_report(path, &report)?;
    }
    println!("{}: scanned {} tests in {} files, violations {}", CHECK, tests, scanned, failures.len());
    Ok(if failures.is_empty() { 0 } else { 1 })
}

fn baseline_exempt_keys(
    first: &HashMap<String, Finding>,
    counts: &BTreeMap<String, usize>,
    baseline: &BTreeMap<String, usize>,
    _recs: &[dump::DumpRecord],
) -> std::collections::HashSet<(String, String)> {
    let mut out = std::collections::HashSet::new();
    for (key, f) in first {
        let rule = key.rsplit("::").next().unwrap_or("");
        if !is_blocking_rule(rule) {
            continue;
        }
        let actual = *counts.get(key).unwrap_or(&0);
        let allowed = *baseline.get(key).unwrap_or(&0);
        if actual <= allowed {
            out.insert((f.path.clone(), f.test.clone()));
        }
    }
    out
}

fn json_findings(
    found: &[Finding],
    verify_by_key: &HashMap<(String, String), test_audit::verify::VerifyItem>,
    reasons_by_key: &HashMap<(String, String), Vec<ReasonTag>>,
) -> String {
    let rows: Vec<JsonFinding> = found.iter().map(|f| {
        let v = if f.rule == "verified-defect" { verify_by_key.get(&(f.path.clone(), f.test.clone())) } else { None };
        let reasons = if f.rule == "model-defect" {
            reasons_by_key.get(&(f.path.clone(), f.test.clone())).filter(|r| !r.is_empty()).cloned()
        } else {
            None
        };
        JsonFinding {
            path: f.path.clone(),
            test: f.test.clone(),
            line: f.line,
            rule: f.rule.clone(),
            hint: f.hint.clone(),
            category: f.category.clone(),
            verdict: v.map(|x| x.verdict.clone()),
            verdict_reason: v.map(|x| x.verdict_reason.clone()),
            sac_counts: v.and_then(|x| x.sac_counts.clone()),
            surviving_diffs: v.map(|x| x.surviving_diffs.clone()),
            elapsed_s: v.map(|x| x.elapsed_s),
            reasons,
        }
    }).collect();
    let mut out = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut out, serde_json::ser::PrettyFormatter::with_indent(b" "));
    rows.serialize(&mut ser).expect("json");
    String::from_utf8(out).expect("utf8")
}

fn py_counts_json(by_rule: &BTreeMap<String, usize>) -> String {
    let mut s = String::from("{");
    for (i, (k, v)) in by_rule.iter().enumerate() {
        if i > 0 { s.push_str(", "); }
        s.push('"');
        s.push_str(&py_json_escape(k));
        s.push_str("\": ");
        s.push_str(&v.to_string());
    }
    s.push('}');
    s
}

fn rollup_report_for(
    records: &[dump::DumpRecord],
    findings: &[ModelFinding],
    cfg: &RollupConfig,
) -> RollupReport {
    let mut by_key: HashMap<(&str, &str), &dump::DumpRecord> = HashMap::new();
    for r in records {
        by_key.entry((r.file_path.as_str(), r.test_id.as_str())).or_insert(r);
    }
    let mut pairs: Vec<(&dump::DumpRecord, &ModelFinding)> = Vec::new();
    let mut unmatched: Vec<&ModelFinding> = Vec::new();
    for f in findings {
        match by_key.get(&(f.file_path.as_str(), f.test_id.as_str())) {
            Some(r) => pairs.push((*r, f)),
            None => unmatched.push(f),
        }
    }
    let mut report = test_audit::rollup::rollup_by_sut(&pairs, cfg);
    for f in unmatched {
        report.retained_findings.push((*f).clone());
    }
    report
}

fn print_rollup_summary(report: &RollupReport) {
    for s in &report.sut_findings {
        println!(
            "ROLLUP {} tests={} field_cov={:.2} branch_pressure={:.2} unobserved_fields=[{}] max_prob={:.3}",
            s.sut_key,
            s.test_count,
            s.field_cov,
            s.branch_pressure,
            s.unobserved_fields.join(", "),
            s.max_defect_probability
        );
    }
    if report.suppressed_count > 0 {
        println!("test-audit: suite rollup suppressed {} focused sibling audit finding(s)", report.suppressed_count);
    }
}

fn write_harden_report(path: &Path, report: &HardenReport) -> Result<(), ToolError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| ToolError(e.to_string()))?;
        }
    }
    let text = serde_json::to_string_pretty(report).map_err(|e| ToolError(e.to_string()))?;
    fs::write(path, format!("{}\n", text)).map_err(|e| ToolError(e.to_string()))?;
    Ok(())
}

fn json_findings_v3(
    found: &[Finding],
    verify_by_key: &HashMap<(String, String), test_audit::verify::VerifyItem>,
    reasons_by_key: &HashMap<(String, String), Vec<ReasonTag>>,
    verify_resp: Option<&VerifyResponse>,
    refuted_by_verify: usize,
    rollup_report: Option<&RollupReport>,
    harden_report: Option<&HardenReport>,
    weakening: Option<&[test_audit::diff::AssertionDelta]>,
    deleted_tests: Option<&[test_audit::diff::DeletedTestFinding]>,
) -> String {
    let mut obj = serde_json::Map::new();
    let findings: serde_json::Value = serde_json::from_str(&json_findings(found, verify_by_key, reasons_by_key))
        .unwrap_or_else(|_| serde_json::Value::Array(Vec::new()));
    obj.insert("findings".to_string(), findings);
    let sut_rollup = rollup_report
        .map(|r| serde_json::to_value(&r.sut_findings).unwrap_or_else(|_| serde_json::Value::Array(Vec::new())))
        .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
    obj.insert("sut_rollup".to_string(), sut_rollup);
    obj.insert(
        "suppressed_by_rollup".to_string(),
        serde_json::json!(rollup_report.map(|r| r.suppressed_count).unwrap_or(0)),
    );
    if let Some(resp) = verify_resp {
        obj.insert("verified".to_string(), serde_json::to_value(&resp.verified).unwrap_or_else(|_| serde_json::Value::Array(Vec::new())));
        obj.insert("skipped".to_string(), serde_json::to_value(&resp.skipped).unwrap_or_else(|_| serde_json::Value::Array(Vec::new())));
        obj.insert("refuted_by_verify".to_string(), serde_json::json!(refuted_by_verify));
        obj.insert("redundant_tests".to_string(), serde_json::json!(resp.redundant_tests.clone()));
        let mut unchecked: Vec<String> = Vec::new();
        for u in &resp.unchecked_outcomes {
            if !unchecked.contains(u) {
                unchecked.push(u.clone());
            }
        }
        for v in &resp.verified {
            for u in &v.unchecked_outcomes {
                if !unchecked.contains(u) {
                    unchecked.push(u.clone());
                }
            }
        }
        obj.insert("unchecked_outcomes".to_string(), serde_json::json!(unchecked));
    }
    if let Some(h) = harden_report {
        obj.insert("harden_report".to_string(), serde_json::to_value(h).unwrap_or(serde_json::Value::Null));
    }
    if let Some(w) = weakening {
        obj.insert("assertion_weakening".to_string(), serde_json::to_value(w).unwrap_or_else(|_| serde_json::Value::Array(Vec::new())));
    }
    if let Some(dt) = deleted_tests {
        obj.insert("test_functions_deleted".to_string(), serde_json::to_value(dt).unwrap_or_else(|_| serde_json::Value::Array(Vec::new())));
    }
    serde_json::to_string_pretty(&serde_json::Value::Object(obj)).unwrap_or_else(|_| "{}".to_string())
}

#[allow(clippy::too_many_arguments)]
fn report_mode_with_findings(
    candidates_len: usize,
    tests: usize,
    found: &[Finding],
    as_json: bool,
    verify_resp: Option<&VerifyResponse>,
    refuted_by_verify: usize,
    reasons_by_key: &HashMap<(String, String), Vec<ReasonTag>>,
    rollup_report: Option<&RollupReport>,
    harden_report: Option<&HardenReport>,
    v3_json: bool,
    weakening: Option<&[test_audit::diff::AssertionDelta]>,
    deleted_tests: Option<&[test_audit::diff::DeletedTestFinding]>,
) -> i32 {
    let mut verify_by_key: HashMap<(String, String), test_audit::verify::VerifyItem> = HashMap::new();
    if let Some(resp) = verify_resp {
        for v in &resp.verified {
            verify_by_key.insert((v.file_path.clone(), v.test_id.clone()), v.clone());
        }
    }
    if as_json {
        if v3_json {
            println!("{}", json_findings_v3(found, &verify_by_key, reasons_by_key, verify_resp, refuted_by_verify, rollup_report, harden_report, weakening, deleted_tests));
        } else if weakening.is_some() || deleted_tests.is_some() {
            let findings: serde_json::Value = serde_json::from_str(&json_findings(found, &verify_by_key, reasons_by_key))
                .unwrap_or_else(|_| serde_json::Value::Array(Vec::new()));
            let mut obj = serde_json::Map::new();
            obj.insert("findings".to_string(), findings);
            if let Some(w) = weakening {
                obj.insert("assertion_weakening".to_string(), serde_json::to_value(w).unwrap_or_else(|_| serde_json::Value::Array(Vec::new())));
            }
            if let Some(dt) = deleted_tests {
                obj.insert("test_functions_deleted".to_string(), serde_json::to_value(dt).unwrap_or_else(|_| serde_json::Value::Array(Vec::new())));
            }
            println!("{}", serde_json::to_string_pretty(&serde_json::Value::Object(obj)).unwrap_or_else(|_| "{}".to_string()));
        } else {
            println!("{}", json_findings(found, &verify_by_key, reasons_by_key));
        }
        return 0;
    }
    let mut by_rule: BTreeMap<String, usize> = BTreeMap::new();
    for f in found {
        if f.rule == "verified-defect" {
            if let Some(v) = verify_by_key.get(&(f.path.clone(), f.test.clone())) {
                let sac_str = v.sac_counts.as_ref().map(|s| format!("S={}, A={}, C={}, ", s.s, s.a, s.c)).unwrap_or_default();
                let diffs = format_surviving_diffs(&v.surviving_diffs);
                println!("{}:{} {} [{}] {} ({}{:.2}s){}", f.path, f.line, f.test, f.rule, v.verdict_reason, sac_str, v.elapsed_s, diffs);
                *by_rule.entry(f.rule.clone()).or_insert(0) += 1;
                continue;
            }
        }
        let reasons = if f.rule == "model-defect" {
            reasons_suffix(reasons_by_key.get(&(f.path.clone(), f.test.clone())).map(|r| r.as_slice()).unwrap_or(&[]))
        } else {
            String::new()
        };
        println!("{}:{} {} [{}] {}{}", f.path, f.line, f.test, f.rule, f.hint, reasons);
        *by_rule.entry(f.rule.clone()).or_insert(0) += 1;
    }
    if let Some(report) = rollup_report {
        print_rollup_summary(report);
    }
    if let Some(w) = weakening {
        for d in w {
            println!("WARN {} {} [diff-assertion-weakened] {}", d.file_path, d.test_id, d.reasons.join(", "));
        }
    }
    if let Some(dt) = deleted_tests {
        for d in dt {
            if d.acknowledged {
                let ack = d.acknowledgement.as_deref().unwrap_or("Assert-Weakened:");
                println!("INFO {} {} [diff-test-deleted-acknowledged] {}", d.file_path, d.test_id, ack);
            } else {
                println!("WARN {} {} [diff-test-deleted] base assertions: {}", d.file_path, d.test_id, d.base_assertions);
            }
        }
    }
    if let Some(resp) = verify_resp {
        for v in &resp.verified {
            if v.verdict == "verify_crash_only" {
                let sac_str = v.sac_counts.as_ref().map(|s| format!("S={} A={} C={}", s.s, s.a, s.c)).unwrap_or_default();
                println!("INFO {} {} [verify-crash-only] {} ({})", v.file_path, v.test_id, v.verdict_reason, sac_str);
            }
        }
        println!("{}", summary_line(resp));
    }
    println!("{}: scanned {} tests in {} files, {} findings {}", CHECK, tests, candidates_len, found.len(), py_counts_json(&by_rule));
    0
}

fn non_python_no_assert_findings(root: &Path, records: &[dump::DumpRecord]) -> Result<Vec<Finding>, ToolError> {
    if !records.iter().any(|r| r.language != "python") {
        return Ok(Vec::new());
    }
    let all_files = test_audit::discover::discover_all_files(root)?;
    let mut out = test_audit::no_assert_cs::find_cs_no_assert(root, records, &all_files);
    out.extend(test_audit::no_assert_rs_ts::find_rs_ts_no_assert(root, records, &all_files));
    Ok(out)
}

fn report_mode(root: &Path, paths: Option<&[String]>, as_json: bool, diff_state: Option<&DiffState>) -> Result<i32, ToolError> {
    let candidates: Vec<String> = if let Some(ps) = paths {
        ps.iter().filter(|p| in_scope(p)).cloned().collect()
    } else {
        discover(root)?
    };
    let (mut found, tests) = scan_paths(root, &candidates)?;
    if let Some(ds) = diff_state {
        found.extend(non_python_no_assert_findings(root, &ds.records)?);
    }
    let weakening = diff_state.map(|d| d.assertion_weakening.as_slice());
    let deleted = diff_state.map(|d| d.deleted_tests.as_slice());
    Ok(report_mode_with_findings(candidates.len(), tests, &found, as_json, None, 0, &HashMap::new(), None, None, false, weakening, deleted))
}

fn run_gate_cli(root: &Path, args: &Args) -> i32 {
    let diff_ref = args
        .diff
        .as_deref()
        .or(args.base_ref.as_deref())
        .unwrap_or("HEAD");
    if args.diff_committed_only && diff_ref == "staged" {
        usage_error("--diff-committed-only cannot be combined with --diff staged");
    }
    let staged = diff_ref == "staged";
    // Short-circuit cleanly when no supported source files changed (and still validate base ref!).
    let changed = match test_audit::diff::collect_changed(root, diff_ref, staged, args.diff_committed_only) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ERROR {}", e);
            return 2;
        }
    };
    let deleted_files = match test_audit::diff::collect_deleted_files(root, diff_ref, staged, args.diff_committed_only) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("ERROR {}", e);
            return 2;
        }
    };
    let fmt = match args.format {
        Some(f) => f,
        None if args.json => OutputFormat::Json,
        None if args.subcommand == Subcommand::Gate => OutputFormat::AgentCompact,
        None => OutputFormat::Text,
    };
    let any_source = changed
        .keys()
        .chain(deleted_files.iter())
        .any(|p| in_scope(p) || test_audit::diff::is_source_file(p));
    if !any_source {
        match fmt {
            OutputFormat::Text => println!("0 impacted tests"),
            OutputFormat::AgentCompact => {
                println!("[PASS] gate ok: diff_sites=0/0 killed (0 arid_suppressed, 0 out_of_scope_warn), delta_tests=0 ok, wall=0ms");
            }
            OutputFormat::Json => {
                let empty = test_audit::gate_report::GateReport {
                    site_results: Vec::new(),
                    delta_test_results: Vec::new(),
                    contract_violations: Vec::new(),
                    contract_renames: Vec::new(),
                    assertion_weakening: Vec::new(),
                    deleted_tests: Vec::new(),
                    arid_suppressed: 0,
                    wall_ms: 0,
                    strict_cone: args.strict_cone,
                    fail_on: args.fail_on,
                    diagnostics: Vec::new(),
                };
                if let Ok(s) = empty.to_json_pretty() {
                    println!("{}", s);
                }
            }
        }
        return 0;
    }
    let cfg = GateConfig {
        base_ref: diff_ref.to_string(),
        staged,
        committed_only: args.diff_committed_only,
        max_diff_mutants: args.max_diff_mutants,
        gate_budget_ms: args.gate_budget_ms,
        strict_cone: args.strict_cone,
        fail_on: args.fail_on,
        max_test_targets: args.max_test_targets,
        exclude_e2e: args.exclude_e2e,
        language_filter: args.language_filter.clone(),
        site_ranker_path: args.site_model.clone(),
        python_override: None,
        no_exec: args.no_exec,
    };
    match run_gate(root, &cfg) {
        Ok(report) => {
            match fmt {
                OutputFormat::AgentCompact => println!("{}", report.format_agent_compact()),
                OutputFormat::Text => println!("{}", report.format_text()),
                OutputFormat::Json => match report.to_json_pretty() {
                    Ok(s) => println!("{}", s),
                    Err(e) => {
                        eprintln!("ERROR {}", e);
                        return 2;
                    }
                },
            }
            report.exit_code()
        }
        Err(e) => {
            eprintln!("ERROR {}", e);
            2
        }
    }
}

fn run() -> i32 {
    let mut args = parse_args();
    if args.reextract_records {
        return match reextract_mode() {
            Ok(code) => code,
            Err(e) => {
                eprintln!("ERROR {}", e);
                2
            }
        };
    }
    if args.update_baseline && !args.files.is_empty() {
        usage_error("--update-baseline performs a full scan; do not pass file arguments");
    }
    if !args.root.is_dir() {
        usage_error("--root must be an existing directory");
    }
    let root = fs::canonicalize(&args.root).unwrap_or_else(|_| args.root.clone());

    // Milestone 4.4 CLI cutover:
    // - `test-audit gate` always runs the deterministic changelist-scoped gate without loading ML weights.
    // - `--diff` + `--check` (without `triage` or explicit v3 static/verify flags) invokes `gate` by default.
    // - `test-audit triage` retains v3.2.1 static scoring with `--suite-rollup` ON by default (`--no-suite-rollup` opt-out).
    let has_legacy_v3_flags = args.model_bundle.is_some()
        || args.model_tier.is_some()
        || args.model_endpoint.is_some()
        || args.verify
        || args.include_reverse_deps
        || args.diff_strict_sut
        || args.suite_rollup;
    let invoke_gate = args.subcommand == Subcommand::Gate
        || (args.subcommand == Subcommand::Default
            && args.diff.is_some()
            && args.check
            && !has_legacy_v3_flags);
    if invoke_gate {
        return run_gate_cli(&root, &args);
    }
    if args.subcommand == Subcommand::Triage {
        if !args.no_suite_rollup {
            args.suite_rollup = true;
        }
        if args.model_bundle.is_none() && args.model_tier.is_none() && args.model_endpoint.is_none() {
            args.model_bundle = Some(PathBuf::from("auto"));
        }
    }
    if Path::new(&args.baseline).is_absolute() {
        // join semantics handle this
    }
    for path in &args.files {
        let pp = Path::new(path);
        if pp.is_absolute() {
            usage_error("files must be repository-relative paths within --root");
        }
        let joined = normalize_lexical(&root.join(pp));
        if !joined.starts_with(&root) {
            usage_error("files must be repository-relative paths within --root");
        }
    }
    let missing: Vec<String> = args.files.iter().filter(|path| !root.join(path).exists()).cloned().collect();
    if !missing.is_empty() {
        usage_error(&format!("no such file or directory: {}", missing.join(", ")));
    }
    let has_dir_arg = args.files.iter().any(|path| root.join(path).is_dir());
    let mut expanded = match expand_paths(&root, &args.files) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ERROR {}", e);
            return 2;
        }
    };
    let baseline_path = root.join(&args.baseline);
    if args.dump_pairs && (args.check || args.update_baseline) {
        usage_error("--dump-pairs cannot be combined with --check or --update-baseline");
    }
    if args.model_endpoint.is_some() && args.dump_pairs {
        usage_error("--model-endpoint cannot be combined with --dump-pairs");
    }
    if args.model_tier.is_some() && args.model_endpoint.is_some() {
        usage_error("--model-tier cannot be combined with --model-endpoint");
    }
    if args.model_tier.is_some() && args.dump_pairs {
        usage_error("--model-tier cannot be combined with --dump-pairs");
    }
    let effective_tier = args.model_tier.unwrap_or(ModelTier::Fast);
    let mut resolved_model_bundle: Option<PathBuf> = None;
    let bundle_spec: Option<PathBuf> = match (&args.model_bundle, args.model_tier) {
        (Some(pb), _) => Some(pb.clone()),
        (None, Some(ModelTier::Fast | ModelTier::Cascade)) => Some(PathBuf::from("auto")),
        (None, Some(ModelTier::Deep)) | (None, None) => None,
    };
    let native_model: Option<test_audit::native_xgb::NativeModel> = match &bundle_spec {
        Some(pb) => {
            if args.model_endpoint.is_some() {
                usage_error("--model-bundle cannot be combined with --model-endpoint");
            }
            if args.dump_pairs {
                usage_error("--model-bundle cannot be combined with --dump-pairs");
            }
            let resolved_pb = if pb == Path::new("auto") {
                resolve_default_model_bundle(&root).unwrap_or_else(|| {
                    usage_error("--model-bundle auto: could not locate models/direct_v32_mono_lang_bundle.json (or v2.2.1 fallback)");
                })
            } else {
                pb.clone()
            };
            if !resolved_pb.is_file() {
                usage_error(&format!("--model-bundle file not found: {}", resolved_pb.display()));
            }
            match test_audit::native_xgb::NativeModel::from_path(&resolved_pb) {
                Ok(m) => {
                    resolved_model_bundle = Some(resolved_pb);
                    Some(m)
                }
                Err(e) => { eprintln!("ERROR {}", e); return 2; }
            }
        }
        None => None,
    };
    let resolved_neural_dir: Option<PathBuf> = if matches!(effective_tier, ModelTier::Cascade | ModelTier::Deep) {
        match neural::resolve_neural_model_dir(args.neural_model_dir.as_deref(), DEFAULT_NEURAL_VERSION) {
            Ok(d) => Some(d),
            Err(e) => { eprintln!("ERROR {}", e); return 2; }
        }
    } else {
        args.neural_model_dir.clone()
    };
    let tier_rt = if args.model_tier.is_some() {
        Some(TierRuntime {
            tier: effective_tier,
            neural_model_dir: resolved_neural_dir.as_deref(),
            cascade_cfg: neural::load_cascade_config(&root),
        })
    } else {
        None
    };
    if args.verify && (args.update_baseline || args.dump_pairs) {
        usage_error("--verify cannot be combined with --update-baseline or --dump-pairs");
    }
    if args.verify_top_k == 0 {
        usage_error("--verify-top-k must be >= 1");
    }
    if !(0.0..=1.0).contains(&args.verify_null_lang_min_prob) {
        usage_error("--verify-null-lang-min-prob must be in [0.0, 1.0]");
    }
    if args.verify_timeout == 0 {
        usage_error("--verify-timeout must be >= 1");
    }
    if args.verify_max_mutants == 0 {
        usage_error("--verify-max-mutants must be >= 1");
    }
    if args.verify_max_blocks == 0 {
        usage_error("--verify-max-blocks must be >= 1");
    }
    if let Some(sp) = &args.verify_scores {
        if !sp.is_file() {
            usage_error(&format!("--verify-scores file not found: {}", sp.display()));
        }
    }
    if let Some(sm) = &args.site_model {
        if !sm.is_file() {
            usage_error(&format!("--site-model file not found: {}", sm.display()));
        }
    }
    let verify_cfg = if args.verify {
        Some(VerifyConfig {
            top_k: args.verify_top_k,
            timeout_sec: args.verify_timeout,
            max_mutants: args.verify_max_mutants,
            scores_path: args.verify_scores.clone(),
            site_model: args.site_model.clone(),
            matrix_mode: args.matrix_mode,
            base_ref: args.base_ref.clone(),
        })
    } else {
        None
    };
    let rollup_cfg = RollupConfig {
        min_siblings: args.rollup_min_siblings,
        min_field_cov: args.rollup_min_field_cov,
        min_branch_pressure: args.rollup_min_branch_pressure,
    };
    let ref_cfg = if args.verify {
        let null_tau_block_languages = resolved_model_bundle
            .as_deref()
            .map(load_null_tau_block_languages)
            .unwrap_or_default();
        Some(test_audit::referee::RefereeConfig {
            top_k: args.verify_top_k,
            max_blocks: args.verify_max_blocks,
            strict_unverified: args.strict_unverified,
            best_effort: args.verify_best_effort,
            exclude_keys: HashSet::new(),
            null_tau_block_languages,
            null_lang_audit_min_prob: args.verify_null_lang_min_prob,
        })
    } else {
        None
    };
    let mut diff_state: Option<DiffState> = None;
    if let Some(diff_ref) = args.diff.as_deref() {
        if args.diff_committed_only && diff_ref == "staged" {
            usage_error("--diff-committed-only cannot be combined with --diff staged");
        }
        let staged = diff_ref == "staged";
        let changed = match test_audit::diff::collect_changed(&root, diff_ref, staged, args.diff_committed_only) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("ERROR {}", e);
                return 2;
            }
        };
        let deleted_files = match test_audit::diff::collect_deleted_files(&root, diff_ref, staged, args.diff_committed_only) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ERROR {}", e);
                return 2;
            }
        };
        let any_source = changed.keys().chain(deleted_files.iter()).any(|p| in_scope(p) || test_audit::diff::is_source_file(p));
        if !any_source {
            println!("0 impacted tests");
            return 0;
        }
        let base_ref = match test_audit::diff::diff_base(&root, diff_ref, staged) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("ERROR {}", e);
                return 2;
            }
        };
        match compute_diff_select(
            &root,
            &changed,
            &deleted_files,
            args.diff_strict_sut,
            args.include_reverse_deps,
            args.max_reverse_dep_files,
            &base_ref,
        ) {
            Ok(Some(ds)) => diff_state = Some(ds),
            Ok(None) => {
                println!("0 impacted tests");
                return 0;
            }
            Err(e) => {
                eprintln!("ERROR {}", e);
                return 2;
            }
        }
    }
    if let Some(ds) = &diff_state {
        expanded = Some(ds.impacted_files.clone());
    }
    let deep_active = tier_rt.as_ref().is_some_and(|rt| rt.tier == ModelTier::Deep);
    let result: Result<i32, ToolError> = if args.dump_pairs {
        dump_mode(&root, args.repo_id.as_deref(), expanded.as_deref())
    } else if args.update_baseline {
        update_baseline(&root, args.allow_new, &baseline_path, args.model_endpoint.as_deref(), native_model.as_ref())
    } else if !args.check {
        if args.model_endpoint.is_some() || native_model.is_some() || deep_active || verify_cfg.is_some() {
            run_report_with_model(
                &root,
                expanded.as_deref(),
                args.json,
                args.model_endpoint.as_deref(),
                native_model.as_ref(),
                tier_rt.as_ref(),
                args.model_threshold,
                verify_cfg.as_ref(),
                ref_cfg.as_ref(),
                args.verified_only,
                args.show_unverified_audit,
                args.suite_rollup,
                &rollup_cfg,
                args.harden_json.as_deref(),
                args.explain,
                diff_state.as_ref(),
            )
        } else {
            report_mode(&root, expanded.as_deref(), args.json, diff_state.as_ref())
        }
    } else {
        check_mode(&root, expanded.as_deref(), &baseline_path, (args.files.is_empty() || has_dir_arg) && diff_state.is_none(), args.model_endpoint.as_deref(), native_model.as_ref(), tier_rt.as_ref(), verify_cfg.as_ref(), ref_cfg.as_ref(), args.verified_only, args.show_unverified_audit, args.verify_cache.as_deref(), diff_state.as_ref(), args.suite_rollup, &rollup_cfg, args.harden_json.as_deref(), args.explain)
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            eprintln!("ERROR {}", e);
            2
        }
    }
}

fn default_repo_id(root: &Path) -> String {
    root.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

fn reextract_mode() -> Result<i32, ToolError> {
    use std::io::{self, BufRead, Write};
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| ToolError(e.to_string()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| ToolError(format!("invalid JSON line: {}", e)))?;
        if let Some(obj) = val.as_object_mut() {
            if let Some(rec_val) = obj.remove("record") {
                let mut rec: dump::DumpRecord = serde_json::from_value(rec_val)
                    .map_err(|e| ToolError(format!("invalid nested record: {}", e)))?;
                dump::reextract_record(&mut rec);
                obj.insert("record".to_string(), serde_json::to_value(&rec).map_err(|e| ToolError(e.to_string()))?);
                writeln!(out, "{}", serde_json::to_string(&val).map_err(|e| ToolError(e.to_string()))?)
                    .map_err(|e| ToolError(e.to_string()))?;
                continue;
            }
        }
        let mut rec: dump::DumpRecord = serde_json::from_value(val)
            .map_err(|e| ToolError(format!("invalid DumpRecord: {}", e)))?;
        dump::reextract_record(&mut rec);
        writeln!(out, "{}", serde_json::to_string(&rec).map_err(|e| ToolError(e.to_string()))?)
            .map_err(|e| ToolError(e.to_string()))?;
    }
    out.flush().map_err(|e| ToolError(e.to_string()))?;
    Ok(0)
}

fn dump_mode(root: &Path, repo_id: Option<&str>, files: Option<&[String]>) -> Result<i32, ToolError> {
    let rid = repo_id.map(|s| s.to_string()).unwrap_or_else(|| default_repo_id(root));
    let records = match files {
        Some(fs) => {
            let all_files = test_audit::discover::discover_all_files(root)?;
            let target_set: HashSet<String> = fs.iter().cloned().collect();
            let empty_prod: HashSet<String> = HashSet::new();
            dump::build_records_for_files(root, &rid, &all_files, &target_set, &empty_prod)?
        }
        None => dump::build_records(root, &rid)?,
    };
    let filter: Option<std::collections::HashSet<&str>> = files.map(|fs| fs.iter().map(|s| s.as_str()).collect());
    for r in &records {
        if let Some(f) = &filter {
            if !f.contains(r.file_path.as_str()) { continue; }
        }
        let line = serde_json::to_string(r).map_err(|e| ToolError(e.to_string()))?;
        println!("{}", line);
    }
    Ok(0)
}

fn eligible_records_for(root: &Path, candidates: &[String]) -> Result<Vec<dump::DumpRecord>, ToolError> {
    let rid = default_repo_id(root);
    let all_files = test_audit::discover::discover_all_files(root)?;
    let candidate_set: HashSet<String> = candidates.iter().cloned().collect();
    let empty_prod: HashSet<String> = HashSet::new();
    let records = dump::build_records_for_files(root, &rid, &all_files, &candidate_set, &empty_prod)?;
    Ok(records.into_iter().filter(|r| {
        candidate_set.contains(r.file_path.as_str()) && r.static_signals.rules.iter().all(|rule| !is_blocking_rule(rule))
    }).collect())
}

struct TierRuntime<'a> {
    tier: ModelTier,
    neural_model_dir: Option<&'a Path>,
    cascade_cfg: CascadeConfig,
}

fn cascade_route_indices(
    eligible: &[dump::DumpRecord],
    fast: &[ModelFinding],
    tau_route: f64,
    neural_allow_keys: Option<&HashSet<(String, String)>>,
) -> Vec<usize> {
    fast.iter()
        .enumerate()
        .filter_map(|(i, f)| {
            let allowed = neural_allow_keys
                .is_none_or(|allow| allow.contains(&(eligible[i].file_path.clone(), eligible[i].test_id.clone())));
            (f.defect_probability >= tau_route && allowed).then_some(i)
        })
        .collect()
}

fn diff_touched_test_keys(ds: &DiffState) -> HashSet<(String, String)> {
    ds.records
        .iter()
        .filter(|r| r.diff_reason.as_deref() == Some("test_modified"))
        .map(|r| (r.file_path.clone(), r.test_id.clone()))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn model_findings_for(
    root: &Path,
    candidates: &[String],
    url: Option<&str>,
    native: Option<&test_audit::native_xgb::NativeModel>,
    tier_rt: Option<&TierRuntime<'_>>,
    override_recs: Option<&[dump::DumpRecord]>,
    neural_allow_keys: Option<&HashSet<(String, String)>>,
    explain: bool,
) -> Result<(Vec<dump::DumpRecord>, Vec<ModelFinding>), ToolError> {
    let eligible = match override_recs {
        Some(r) => r.to_vec(),
        None => eligible_records_for(root, candidates)?,
    };
    let tier = tier_rt.map(|rt| rt.tier).unwrap_or(ModelTier::Fast);
    let findings = match tier {
        ModelTier::Deep => {
            let model_dir = tier_rt
                .and_then(|rt| rt.neural_model_dir)
                .ok_or_else(|| ToolError("neural model directory not resolved for --model-tier deep".into()))?;
            neural::evaluate_neural(root, model_dir, &eligible)?
        }
        ModelTier::Cascade => {
            let model = native.ok_or_else(|| ToolError("--model-tier cascade requires a fast native model bundle".into()))?;
            let model_dir = tier_rt
                .and_then(|rt| rt.neural_model_dir)
                .ok_or_else(|| ToolError("neural model directory not resolved for --model-tier cascade".into()))?;
            let tau_route = tier_rt.map(|rt| rt.cascade_cfg.tau_route_audit).unwrap_or(neural::DEFAULT_TAU_ROUTE_AUDIT);
            let mut fast = model.evaluate_with_options(&eligible, explain, 2);
            let routed_idx = cascade_route_indices(&eligible, &fast, tau_route, neural_allow_keys);
            if !routed_idx.is_empty() {
                let routed_recs: Vec<dump::DumpRecord> = routed_idx.iter().map(|&i| eligible[i].clone()).collect();
                let neural_out = neural::evaluate_neural(root, model_dir, &routed_recs)?;
                for (&i, nf) in routed_idx.iter().zip(neural_out.into_iter()) {
                    fast[i] = nf;
                }
            }
            fast
        }
        ModelTier::Fast => match native {
            Some(model) => model.evaluate_with_options(&eligible, explain, 2),
            None => match url {
                Some(u) => evaluate_model_endpoint(u, &eligible)?,
                None => Vec::new(),
            },
        },
    };
    Ok((eligible, findings))
}

#[allow(clippy::too_many_arguments)]
fn run_report_with_model(
    root: &Path,
    paths: Option<&[String]>,
    as_json: bool,
    url: Option<&str>,
    native: Option<&test_audit::native_xgb::NativeModel>,
    tier_rt: Option<&TierRuntime<'_>>,
    threshold: f64,
    verify_cfg: Option<&VerifyConfig>,
    ref_cfg: Option<&test_audit::referee::RefereeConfig>,
    verified_only: bool,
    show_unverified_audit: bool,
    suite_rollup: bool,
    rollup_cfg: &RollupConfig,
    harden_json: Option<&Path>,
    explain: bool,
    diff_state: Option<&DiffState>,
) -> Result<i32, ToolError> {
    let candidates: Vec<String> = if let Some(ds) = diff_state {
        ds.impacted_files.iter().filter(|p| in_scope(p) && root.join(p).is_file()).cloned().collect()
    } else if let Some(ps) = paths {
        ps.iter().filter(|p| in_scope(p)).cloned().collect()
    } else {
        discover(root)?
    };
    let (mut found, tests) = scan_paths(root, &candidates)?;
    let diff_override: Option<Vec<dump::DumpRecord>> = diff_state.map(|ds| {
        ds.file_sibling_records
            .iter()
            .filter(|r| r.static_signals.rules.iter().all(|rule| !is_blocking_rule(rule)))
            .cloned()
            .collect()
    });
    let selected_keys: Option<HashSet<(String, String)>> = diff_state.map(|ds| {
        ds.records
            .iter()
            .map(|r| (r.file_path.clone(), r.test_id.clone()))
            .collect()
    });
    let diff_touched_keys: Option<HashSet<(String, String)>> = diff_state.map(diff_touched_test_keys);
    let deep_active = tier_rt.is_some_and(|rt| rt.tier == ModelTier::Deep);
    let (records, results) = if url.is_some() || native.is_some() || deep_active {
        model_findings_for(
            root,
            &candidates,
            url,
            native,
            tier_rt,
            diff_override.as_deref(),
            diff_touched_keys.as_ref(),
            explain,
        )?
    } else if let Some(ov) = diff_override {
        (ov, Vec::new())
    } else {
        (eligible_records_for(root, &candidates)?, Vec::new())
    };
    let mut reasons_by_key: HashMap<(String, String), Vec<ReasonTag>> = HashMap::new();
    for r in &results {
        if !r.reasons.is_empty() {
            reasons_by_key.insert((r.file_path.clone(), r.test_id.clone()), r.reasons.clone());
        }
    }
    let mut span_by_test: HashMap<(String, String), usize> = HashMap::new();
    for r in &records {
        span_by_test.insert((r.file_path.clone(), r.test_id.clone()), r.span[0]);
    }
    let no_assert_recs: Vec<dump::DumpRecord> = match &selected_keys {
        Some(sk) => records
            .iter()
            .filter(|r| sk.contains(&(r.file_path.clone(), r.test_id.clone())))
            .cloned()
            .collect(),
        None => records.clone(),
    };
    found.extend(non_python_no_assert_findings(root, &no_assert_recs)?);
    for r in &results {
        if let Some(sk) = &selected_keys {
            if !sk.contains(&(r.file_path.clone(), r.test_id.clone())) {
                continue;
            }
        }
        if (r.tier != "ok" || explain) && r.defect_probability >= threshold {
            let line = *span_by_test.get(&(r.file_path.clone(), r.test_id.clone())).unwrap_or(&1);
            let hint = if r.tier == "ok" {
                "below audit threshold (model-ok)".to_string()
            } else {
                hint_for("model-defect").to_string()
            };
            found.push(Finding {
                path: r.file_path.clone(),
                test: r.test_id.clone(),
                line,
                rule: "model-defect".into(),
                hint,
                category: Some(format!("model-{}", r.tier)),
            });
        }
    }
    let mut rollup_report: Option<RollupReport> = None;
    let mut retained_keys: Option<HashSet<(String, String)>> = None;
    if suite_rollup && !results.is_empty() {
        let report = rollup_report_for(&records, &results, rollup_cfg);
        let retained: HashSet<(String, String)> = report
            .retained_findings
            .iter()
            .map(|f| (f.file_path.clone(), f.test_id.clone()))
            .collect();
        let input: HashSet<(String, String)> = results
            .iter()
            .map(|f| (f.file_path.clone(), f.test_id.clone()))
            .collect();
        found.retain(|f| {
            if f.rule != "model-defect" {
                return true;
            }
            let key = (f.path.clone(), f.test.clone());
            !input.contains(&key) || retained.contains(&key)
        });
        retained_keys = Some(retained);
        rollup_report = Some(report);
    }
    let mut refuted_by_verify = 0usize;
    let verify_resp = match verify_cfg {
        Some(vcfg) => {
            let resp = if !results.is_empty() {
                let verify_findings: Vec<ModelFinding> = results
                    .iter()
                    .filter(|f| {
                        let k = (f.file_path.clone(), f.test_id.clone());
                        if let Some(sk) = &selected_keys {
                            if !sk.contains(&k) {
                                return false;
                            }
                        }
                        if let Some(rk) = &retained_keys {
                            if !rk.contains(&k) {
                                return false;
                            }
                        }
                        f.tier == "block" || f.tier == "audit"
                    })
                    .cloned()
                    .collect();
                let default_ref = test_audit::referee::RefereeConfig {
                    top_k: vcfg.top_k,
                    max_blocks: 32,
                    ..Default::default()
                };
                let rcfg = ref_cfg.unwrap_or(&default_ref);
                let sl = test_audit::referee::build_shortlist(&records, &verify_findings, rcfg);
                let sl_keys: HashSet<(String, String)> = sl
                    .entries
                    .iter()
                    .map(|e| (e.file_path.clone(), e.test_id.clone()))
                    .collect();
                if sl_keys.is_empty() {
                    VerifyResponse::default()
                } else {
                    let sl_recs: Vec<dump::DumpRecord> = records
                        .iter()
                        .filter(|r| sl_keys.contains(&(r.file_path.clone(), r.test_id.clone())))
                        .cloned()
                        .collect();
                    let sl_findings: Vec<ModelFinding> = verify_findings
                        .iter()
                        .filter(|f| sl_keys.contains(&(f.file_path.clone(), f.test_id.clone())))
                        .cloned()
                        .collect();
                    run_verify(root, &sl_recs, &sl_findings, vcfg)?
                }
            } else {
                let target_recs: Vec<dump::DumpRecord> = match &selected_keys {
                    Some(sk) => records
                        .iter()
                        .filter(|r| sk.contains(&(r.file_path.clone(), r.test_id.clone())))
                        .cloned()
                        .collect(),
                    None => records.clone(),
                };
                if target_recs.is_empty() {
                    VerifyResponse::default()
                } else {
                    run_verify(root, &target_recs, &results, vcfg)?
                }
            };
            for v in &resp.verified {
                let has_survivor = v.sac_counts.as_ref().map(|s| s.s >= 1).unwrap_or(!v.surviving_diffs.is_empty());
                if v.verdict == "verified_defect" && has_survivor {
                    let line = if v.line > 0 { v.line } else { *span_by_test.get(&(v.file_path.clone(), v.test_id.clone())).unwrap_or(&1) };
                    if let Some(existing) = found.iter_mut().find(|f| f.rule == "model-defect" && f.path == v.file_path && f.test == v.test_id) {
                        existing.rule = "verified-defect".into();
                        existing.hint = hint_for("verified-defect").to_string();
                        existing.category = Some("verified-defect".into());
                        existing.line = line;
                    } else {
                        found.push(Finding {
                            path: v.file_path.clone(),
                            test: v.test_id.clone(),
                            line,
                            rule: "verified-defect".into(),
                            hint: hint_for("verified-defect").to_string(),
                            category: Some("verified-defect".into()),
                        });
                    }
                } else if v.verdict == "verified_ok" {
                    refuted_by_verify += 1;
                    if explain {
                        if let Some(existing) = found.iter_mut().find(|f| f.rule == "model-defect" && f.path == v.file_path && f.test == v.test_id) {
                            existing.category = Some("verified-ok".into());
                            existing.hint = "verified ok by assertion kill".into();
                        }
                    } else {
                        found.retain(|f| !(f.rule == "model-defect" && f.path == v.file_path && f.test == v.test_id));
                    }
                } else if v.verdict == "verify_crash_only" || (v.verdict == "verified_defect" && !has_survivor) {
                    if explain {
                        if let Some(existing) = found.iter_mut().find(|f| f.rule == "model-defect" && f.path == v.file_path && f.test == v.test_id) {
                            existing.category = Some("verify-crash-only".into());
                            existing.hint = "killed mutants via crashes only with no surviving mutant".into();
                        }
                    } else {
                        found.retain(|f| !(f.rule == "model-defect" && f.path == v.file_path && f.test == v.test_id));
                    }
                }
            }
            Some(resp)
        }
        None => None,
    };
    if verify_resp.is_some() && (verified_only || (!show_unverified_audit && !explain)) {
        found.retain(|f| !(f.rule == "model-defect" && f.category.as_deref() == Some("model-audit")));
    }
    let harden_report = verify_resp.as_ref().map(|resp| {
        let base_ref = verify_cfg.and_then(|c| c.base_ref.as_deref());
        build_harden_report(root, &resp.verified, rollup_report.as_ref(), base_ref)
    });
    if let (Some(report), Some(path)) = (harden_report.as_ref(), harden_json) {
        write_harden_report(path, report)?;
    }
    let v3_json = suite_rollup
        || verified_only
        || harden_json.is_some()
        || verify_cfg
            .map(|c| c.site_model.is_some() || c.matrix_mode || c.base_ref.is_some())
            .unwrap_or(false)
        || diff_state.is_some();
    let weakening = diff_state.map(|d| d.assertion_weakening.as_slice());
    let deleted = diff_state.map(|d| d.deleted_tests.as_slice());
    Ok(report_mode_with_findings(
        candidates.len(),
        tests,
        &found,
        as_json,
        verify_resp.as_ref(),
        refuted_by_verify,
        &reasons_by_key,
        rollup_report.as_ref(),
        harden_report.as_ref(),
        v3_json,
        weakening,
        deleted,
    ))
}

fn main() -> ExitCode {
    ExitCode::from(run() as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_rec(path: &str, test_id: &str) -> dump::DumpRecord {
        serde_json::from_value(serde_json::json!({
            "schema_version": 2,
            "repo_id": "demo",
            "test_id": test_id,
            "test_selector": format!("{path}::{test_id}"),
            "language": "python",
            "file_path": path,
            "span": [1, 5],
            "test_code_normalized": "def test_x(): assert True",
            "inlined_helpers": [],
            "resolved_sut": [],
            "resolved_sut_callees": [],
            "module_ids": [],
            "module_id": "",
            "module_resolved": false,
            "sut_file_path": null,
            "sut_line_span": null,
            "static_signals": {"assertions": 1, "mock_setups": 0, "mock_verifies": 0, "cannot_fail": false, "rules": []},
            "taint_signals": dump::TaintSignals::default(),
            "assertion_sites": []
        }))
        .unwrap()
    }

    fn mk_finding(path: &str, test_id: &str, p: f64) -> ModelFinding {
        ModelFinding {
            file_path: path.to_string(),
            test_id: test_id.to_string(),
            defect_probability: p,
            category: "model-audit".to_string(),
            tier: "audit".to_string(),
            reasons: Vec::new(),
        }
    }

    #[test]
    fn cascade_route_indices_respects_diff_touched_allowlist() {
        let eligible = vec![
            mk_rec("tests/a.py", "test_touched_high"),
            mk_rec("tests/a.py", "test_touched_low"),
            mk_rec("tests/b.py", "test_revdep_high"),
            mk_rec("tests/a.py", "test_sibling_high"),
        ];
        let fast = vec![
            mk_finding("tests/a.py", "test_touched_high", 0.50),
            mk_finding("tests/a.py", "test_touched_low", 0.10),
            mk_finding("tests/b.py", "test_revdep_high", 0.80),
            mk_finding("tests/a.py", "test_sibling_high", 0.70),
        ];
        // Without allowlist (non-diff cascade), all records >= tau_route route.
        assert_eq!(cascade_route_indices(&eligible, &fast, 0.20, None), vec![0, 2, 3]);
        // With diff_touched_keys allowlist, only touched records >= tau_route route.
        let mut allow = HashSet::new();
        allow.insert(("tests/a.py".to_string(), "test_touched_high".to_string()));
        allow.insert(("tests/a.py".to_string(), "test_touched_low".to_string()));
        assert_eq!(cascade_route_indices(&eligible, &fast, 0.20, Some(&allow)), vec![0]);
    }
}
