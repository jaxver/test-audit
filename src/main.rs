#![allow(clippy::all)]
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use test_audit::discover::discover;
use test_audit::dump;
use test_audit::model::{evaluate as evaluate_model_endpoint, ModelFinding};
use test_audit::rules::*;
use test_audit::verify::{format_surviving_diffs, run_verify, summary_line, SacCounts, SurvivingDiff, VerifyConfig, VerifyResponse};
use rayon::prelude::*;

#[derive(Default)]
struct Args {
    files: Vec<String>,
    root: PathBuf,
    baseline: String,
    check: bool,
    json: bool,
    update_baseline: bool,
    allow_new: bool,
    dump_pairs: bool,
    reextract_records: bool,
    repo_id: Option<String>,
    model_endpoint: Option<String>,
    model_bundle: Option<PathBuf>,
    model_threshold: f64,
    verify: bool,
    verify_top_k: usize,
    verify_timeout: u64,
    verify_max_mutants: usize,
    verify_scores: Option<PathBuf>,
}

fn usage_error(msg: &str) -> ! {
    eprintln!("usage: test-audit [-h] [--root ROOT] [--baseline BASELINE] [--check] [--json] [--update-baseline] [--allow-new] [files ...]");
    eprintln!("error: {}", msg);
    std::process::exit(2);
}

fn parse_args() -> Args {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut args = Args {
        root: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        baseline: ".test-audit-baseline.json".into(),
        model_threshold: 0.0,
        verify_top_k: 10,
        verify_timeout: 60,
        verify_max_mutants: 5,
        ..Default::default()
    };
    let mut i = 0;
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

fn load_baseline(path: &Path) -> Result<BTreeMap<String, usize>, ToolError> {
    if !path.is_file() {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        return Err(ToolError(format!("baseline missing: {}; create it with --update-baseline --allow-new", name)));
    }
    let text = fs::read_to_string(path).map_err(|e| ToolError(e.to_string()))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| ToolError(e.to_string()))?;
    let files = v.get("files").and_then(|x| x.as_object()).ok_or_else(|| ToolError("'files'".to_string()))?;
    let mut out = BTreeMap::new();
    for (k, val) in files {
        let n = val.as_u64().ok_or_else(|| ToolError("invalid baseline count".into()))? as usize;
        out.insert(k.clone(), n);
    }
    Ok(out)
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

fn write_baseline(path: &Path, counts: &BTreeMap<String, usize>) -> Result<(), ToolError> {
    if let Some(parent) = path.parent() { fs::create_dir_all(parent).map_err(|e| ToolError(e.to_string()))?; }
    let mut s = String::new();
    s.push_str("{\n  \"version\": 1,\n  \"files\": ");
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
    s.push_str("\n}\n");
    fs::write(path, s).map_err(|e| ToolError(e.to_string()))?;
    Ok(())
}

fn update_baseline(root: &Path, allow_new: bool, baseline_path: &Path) -> Result<i32, ToolError> {
    let candidates = discover(root)?;
    let (found, tests) = scan_paths(root, &candidates)?;
    if tests == 0 {
        return Err(ToolError("no test functions were found; refusing to write the baseline".into()));
    }
    let (counts, _) = tally(&found);
    let current = if baseline_path.is_file() { load_baseline(baseline_path)? } else { BTreeMap::new() };
    let raised: Vec<String> = counts.iter().filter(|(k, n)| **n > *current.get(*k).unwrap_or(&0)).map(|(k, _)| k.clone()).collect();
    if !raised.is_empty() && !allow_new {
        let shown: Vec<String> = raised.iter().take(10).cloned().collect();
        eprintln!("ERROR refusing to raise or add baseline entries for: {}; fix the tests, or pass --allow-new to accept them", shown.join(", "));
        return Ok(2);
    }
    write_baseline(baseline_path, &counts)?;
    let total: usize = counts.values().sum();
    println!("{}: baseline now {} findings in {} keys", CHECK, total, counts.len());
    Ok(0)
}

struct Failure {
    path: String,
    message: String,
    remedy: String,
    line: Option<usize>,
}

fn check_mode(
    root: &Path,
    paths: Option<&[String]>,
    baseline_path: &Path,
    zero_items_applies: bool,
    model_endpoint: Option<&str>,
    native_model: Option<&test_audit::native_xgb::NativeModel>,
    verify_cfg: Option<&VerifyConfig>,
) -> Result<i32, ToolError> {
    let scoped = paths.is_some();
    let candidates: Vec<String> = if let Some(ps) = paths {
        ps.iter().filter(|p| in_scope(p) && root.join(p).is_file()).cloned().collect()
    } else {
        discover(root)?
    };
    let (found, tests) = scan_paths(root, &candidates)?;
    let (counts, first) = tally(&found);
    let baseline = load_baseline(baseline_path)?;
    let mut failures: Vec<Failure> = Vec::new();
    for (key, &count) in counts.iter() {
        let allowed = *baseline.get(key).unwrap_or(&0);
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
        for (key, &allowed) in baseline.iter() {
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
    let mut model_records: Option<Vec<dump::DumpRecord>> = None;
    let mut model_results: Vec<ModelFinding> = Vec::new();
    if model_endpoint.is_some() || native_model.is_some() {
        let (recs, mfs) = model_findings_for(root, &candidates, model_endpoint, native_model)?;
        for f in &mfs {
            match f.tier.as_str() {
                "block" => failures.push(Failure {
                    path: f.file_path.clone(),
                    message: format!("model tier block: {} (test {}, probability {:.3})", f.category, f.test_id, f.defect_probability),
                    remedy: "inspect the named test".into(),
                    line: None,
                }),
                "audit" => audit.push(f.clone()),
                _ => {}
            }
        }
        model_records = Some(recs);
        model_results = mfs;
    }
    if let Some(vcfg) = verify_cfg {
        let recs = match model_records {
            Some(r) => r,
            None => eligible_records_for(root, &candidates)?,
        };
        let resp = run_verify(root, &recs, &model_results, vcfg)?;
        for v in &resp.verified {
            if v.verdict == "verified_defect" {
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
    for f in &failures {
        let location = match f.line { Some(l) => format!("{}:{}", f.path, l), None => f.path.clone() };
        println!("FAIL {} - {} {}\nRemedy: {}", CHECK, location, f.message, f.remedy);
    }
    for f in &audit {
        println!("WARN {} {} [model-audit] probability {:.3} {}", f.file_path, f.test_id, f.defect_probability, f.category);
    }
    if model_endpoint.is_some() || native_model.is_some() {
        println!("{}: {} model audit warning(s)", CHECK, audit.len());
    }
    if let Some(resp) = &verify_resp {
        println!("{}", summary_line(resp));
    }
    println!("{}: scanned {} tests in {} files, violations {}", CHECK, tests, scanned, failures.len());
    Ok(if failures.is_empty() { 0 } else { 1 })
}

fn json_findings(found: &[Finding], verify_by_key: &HashMap<(String, String), test_audit::verify::VerifyItem>) -> String {
    let rows: Vec<JsonFinding> = found.iter().map(|f| {
        let v = if f.rule == "verified-defect" { verify_by_key.get(&(f.path.clone(), f.test.clone())) } else { None };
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

fn report_mode_with_findings(
    candidates_len: usize,
    tests: usize,
    found: &[Finding],
    as_json: bool,
    verify_resp: Option<&VerifyResponse>,
) -> i32 {
    let mut verify_by_key: HashMap<(String, String), test_audit::verify::VerifyItem> = HashMap::new();
    if let Some(resp) = verify_resp {
        for v in &resp.verified {
            verify_by_key.insert((v.file_path.clone(), v.test_id.clone()), v.clone());
        }
    }
    if as_json {
        println!("{}", json_findings(found, &verify_by_key));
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
        println!("{}:{} {} [{}] {}", f.path, f.line, f.test, f.rule, f.hint);
        *by_rule.entry(f.rule.clone()).or_insert(0) += 1;
    }
    if let Some(resp) = verify_resp {
        println!("{}", summary_line(resp));
    }
    println!("{}: scanned {} tests in {} files, {} findings {}", CHECK, tests, candidates_len, found.len(), py_counts_json(&by_rule));
    0
}

fn report_mode(root: &Path, paths: Option<&[String]>, as_json: bool) -> Result<i32, ToolError> {
    let candidates: Vec<String> = if let Some(ps) = paths {
        ps.iter().filter(|p| in_scope(p)).cloned().collect()
    } else {
        discover(root)?
    };
    let (found, tests) = scan_paths(root, &candidates)?;
    Ok(report_mode_with_findings(candidates.len(), tests, &found, as_json, None))
}

fn run() -> i32 {
    let args = parse_args();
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
    let expanded = match expand_paths(&root, &args.files) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ERROR {}", e);
            return 2;
        }
    };
    let baseline_path = root.join(&args.baseline);
    if args.model_endpoint.is_some() && args.update_baseline {
        usage_error("--model-endpoint cannot be combined with --update-baseline");
    }
    if args.dump_pairs && (args.check || args.update_baseline) {
        usage_error("--dump-pairs cannot be combined with --check or --update-baseline");
    }
    if args.model_endpoint.is_some() && args.dump_pairs {
        usage_error("--model-endpoint cannot be combined with --dump-pairs");
    }
    let native_model: Option<test_audit::native_xgb::NativeModel> = match &args.model_bundle {
        Some(pb) => {
            if args.model_endpoint.is_some() {
                usage_error("--model-bundle cannot be combined with --model-endpoint");
            }
            if args.update_baseline {
                usage_error("--model-bundle cannot be combined with --update-baseline");
            }
            if args.dump_pairs {
                usage_error("--model-bundle cannot be combined with --dump-pairs");
            }
            if !pb.is_file() {
                usage_error(&format!("--model-bundle file not found: {}", pb.display()));
            }
            match test_audit::native_xgb::NativeModel::from_path(pb) {
                Ok(m) => Some(m),
                Err(e) => { eprintln!("ERROR {}", e); return 2; }
            }
        }
        None => None,
    };
    if args.verify && (args.update_baseline || args.dump_pairs) {
        usage_error("--verify cannot be combined with --update-baseline or --dump-pairs");
    }
    if args.verify_top_k == 0 {
        usage_error("--verify-top-k must be >= 1");
    }
    if args.verify_timeout == 0 {
        usage_error("--verify-timeout must be >= 1");
    }
    if args.verify_max_mutants == 0 {
        usage_error("--verify-max-mutants must be >= 1");
    }
    if let Some(sp) = &args.verify_scores {
        if !sp.is_file() {
            usage_error(&format!("--verify-scores file not found: {}", sp.display()));
        }
    }
    let verify_cfg = if args.verify {
        Some(VerifyConfig {
            top_k: args.verify_top_k,
            timeout_sec: args.verify_timeout,
            max_mutants: args.verify_max_mutants,
            scores_path: args.verify_scores.clone(),
        })
    } else {
        None
    };
    let result: Result<i32, ToolError> = if args.dump_pairs {
        dump_mode(&root, args.repo_id.as_deref(), expanded.as_deref())
    } else if args.update_baseline {
        update_baseline(&root, args.allow_new, &baseline_path)
    } else if !args.check {
        if args.model_endpoint.is_some() || native_model.is_some() || verify_cfg.is_some() {
            run_report_with_model(
                &root,
                expanded.as_deref(),
                args.json,
                args.model_endpoint.as_deref(),
                native_model.as_ref(),
                args.model_threshold,
                verify_cfg.as_ref(),
            )
        } else {
            report_mode(&root, expanded.as_deref(), args.json)
        }
    } else {
        check_mode(&root, expanded.as_deref(), &baseline_path, args.files.is_empty() || has_dir_arg, args.model_endpoint.as_deref(), native_model.as_ref(), verify_cfg.as_ref())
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
    let records = dump::build_records(root, &rid)?;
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
    let records = dump::build_records(root, &rid)?;
    let candidate_set: std::collections::HashSet<&str> = candidates.iter().map(|s| s.as_str()).collect();
    Ok(records.into_iter().filter(|r| {
        candidate_set.contains(r.file_path.as_str()) && r.static_signals.rules.iter().all(|rule| !is_blocking_rule(rule))
    }).collect())
}

fn model_findings_for(
    root: &Path,
    candidates: &[String],
    url: Option<&str>,
    native: Option<&test_audit::native_xgb::NativeModel>,
) -> Result<(Vec<dump::DumpRecord>, Vec<ModelFinding>), ToolError> {
    let eligible = eligible_records_for(root, candidates)?;
    let findings = match native {
        Some(model) => model.evaluate(&eligible),
        None => match url {
            Some(u) => evaluate_model_endpoint(u, &eligible)?,
            None => Vec::new(),
        },
    };
    Ok((eligible, findings))
}

fn run_report_with_model(
    root: &Path,
    paths: Option<&[String]>,
    as_json: bool,
    url: Option<&str>,
    native: Option<&test_audit::native_xgb::NativeModel>,
    threshold: f64,
    verify_cfg: Option<&VerifyConfig>,
) -> Result<i32, ToolError> {
    let candidates: Vec<String> = if let Some(ps) = paths {
        ps.iter().filter(|p| in_scope(p)).cloned().collect()
    } else {
        discover(root)?
    };
    let (mut found, tests) = scan_paths(root, &candidates)?;
    let (records, results) = if url.is_some() || native.is_some() {
        model_findings_for(root, &candidates, url, native)?
    } else {
        (eligible_records_for(root, &candidates)?, Vec::new())
    };
    let mut span_by_test: HashMap<(String, String), usize> = HashMap::new();
    for r in &records {
        span_by_test.insert((r.file_path.clone(), r.test_id.clone()), r.span[0]);
    }
    for r in &results {
        if r.tier != "ok" && r.defect_probability >= threshold {
            let line = *span_by_test.get(&(r.file_path.clone(), r.test_id.clone())).unwrap_or(&1);
            found.push(Finding {
                path: r.file_path.clone(),
                test: r.test_id.clone(),
                line,
                rule: "model-defect".into(),
                hint: hint_for("model-defect").to_string(),
                category: Some(format!("model-{}", r.tier)),
            });
        }
    }
    let verify_resp = match verify_cfg {
        Some(vcfg) => {
            let resp = run_verify(root, &records, &results, vcfg)?;
            for v in &resp.verified {
                if v.verdict != "verified_defect" {
                    continue;
                }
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
            }
            Some(resp)
        }
        None => None,
    };
    Ok(report_mode_with_findings(candidates.len(), tests, &found, as_json, verify_resp.as_ref()))
}

fn main() -> ExitCode {
    ExitCode::from(run() as u8)
}
