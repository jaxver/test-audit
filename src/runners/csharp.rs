#![warn(clippy::all)]
//! Milestone 4.3: Direct .NET 10/11 MTP / xunit.v3 executable runner with two-tier CLR isolation.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use regex::Regex;
use serde::Deserialize;
use serde_json::json;

use crate::rules::ToolError;
use crate::verdict::{
    classify_raw_outcome, rollup_site_verdict, CellOutcome, DiffSiteVerdict, InconclusiveReason,
    LanguageGateOutput, LanguageGatePlan, ProbeRecord, RawProbeOutcome, SelectedDiffSite,
    SiteGateResult, TestTraceRecord,
};

const TASCHEMATA_CS: &str = include_str!("../../ml/zygote_cs/TaSchemata.cs");
const TAWARMHOST_CS: &str = include_str!("../../ml/zygote_cs/TaWarmHost.cs");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsharpAssemblyKind {
    StatefulOrUi,
    StatelessUnit,
}

/// Classifies a C# test project into the two-tier CLR isolation strategy.
pub fn classify_csharp_assembly(csproj_text: &str, test_sources: &[&str]) -> CsharpAssemblyKind {
    let lower = csproj_text.to_ascii_lowercase();
    if lower.contains("avalonia.")
        || lower.contains("usewpf")
        || lower.contains("system.windows")
    {
        return CsharpAssemblyKind::StatefulOrUi;
    }
    for src in test_sources {
        for marker in ["IClassFixture", "ICollectionFixture", "[CollectionDefinition"] {
            if src.contains(marker) {
                return CsharpAssemblyKind::StatefulOrUi;
            }
        }
        if has_static_field_mutation(src) {
            return CsharpAssemblyKind::StatefulOrUi;
        }
    }
    CsharpAssemblyKind::StatelessUnit
}

fn has_static_field_mutation(src: &str) -> bool {
    let decl = Regex::new(
        r"\bstatic\s+(?:readonly\s+)?[A-Za-z_][\w<>\[\]?, ]*\s+([A-Za-z_]\w*)\s*(?:=[^;]*)?;",
    )
    .expect("static field regex");
    let mut fields: Vec<(String, usize, usize)> = Vec::new();
    for (idx, line) in src.lines().enumerate() {
        if let Some(caps) = decl.captures(line) {
            if let (Some(name), Some(full)) = (caps.get(1), caps.get(0)) {
                fields.push((name.as_str().to_string(), idx, full.end()));
            }
        }
    }
    for (name, decl_line, decl_end) in fields {
        let escaped = regex::escape(&name);
        let assign = Regex::new(&format!(
            r"(?:\b{}\s*(\+\+|--|<<=|>>=|[+\-*/%&|^]=|=)|(?:\+\+|--)\s*{}\b)",
            escaped, escaped
        ))
        .expect("static mutation regex");
        for (idx, line) in src.lines().enumerate() {
            if idx < decl_line {
                continue;
            }
            let code = line.split("//").next().unwrap_or(line);
            let start = if idx == decl_line && decl_end <= code.len() {
                decl_end
            } else if idx == decl_line {
                continue;
            } else {
                0
            };
            let code = &code[start..];
            for caps in assign.captures_iter(code) {
                let op = caps.get(1).map(|m| m.as_str()).unwrap_or("++");
                if op == "=" {
                    let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
                    let next = code[end..].chars().next();
                    if matches!(next, Some('=') | Some('>')) {
                        continue;
                    }
                }
                return true;
            }
        }
    }
    false
}

/// Maps a C# exception type (or timeout) to the shared raw probe outcome.
pub fn classify_csharp_exception(
    exception_type: Option<&str>,
    timed_out: bool,
) -> RawProbeOutcome {
    if timed_out {
        return RawProbeOutcome::TimedOut;
    }
    let Some(raw_type) = exception_type else {
        return RawProbeOutcome::Passed;
    };
    let ty = raw_type.trim();
    if ty.starts_with("Xunit.Sdk.")
        || ty == "NUnit.Framework.AssertionException"
        || ty.ends_with("AssertFailedException")
        || ty.contains("FluentAssertions")
        || ty.contains("Shouldly")
    {
        return RawProbeOutcome::AssertionFailure;
    }
    let simple = ty.rsplit('.').next().unwrap_or(ty);
    if matches!(
        simple,
        "NullReferenceException"
            | "ArgumentNullException"
            | "ArgumentOutOfRangeException"
            | "IndexOutOfRangeException"
    ) {
        return RawProbeOutcome::GuardedDownstreamException;
    }
    RawProbeOutcome::OtherCrash
}

/// True when the persistent worker must immediately re-run the test at TA_MUTANT_ID=0.
pub fn canary_required(raw: RawProbeOutcome, consecutive_survived_including_current: u32) -> bool {
    !matches!(raw, RawProbeOutcome::Passed) || consecutive_survived_including_current >= 8
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanaryOutcome {
    Clean,
    Poisoned,
}

/// Interprets the TA_MUTANT_ID=0 clean re-run result.
pub fn classify_canary_result(canary_passed: bool) -> CanaryOutcome {
    if canary_passed {
        CanaryOutcome::Clean
    } else {
        CanaryOutcome::Poisoned
    }
}

pub fn canary_diagnostic(test_id: &str, worker_id: usize) -> String {
    format!("canary_poison_respawn: worker={} test={}", worker_id, test_id)
}

struct FileRestoreGuard {
    entries: Vec<(PathBuf, Option<Vec<u8>>)>,
}

impl FileRestoreGuard {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn tracked(&self, path: &Path) -> bool {
        self.entries.iter().any(|(p, _)| p == path)
    }

    fn write_injected(&mut self, path: &Path, content: &str) -> Result<(), ToolError> {
        if !self.tracked(path) {
            let orig = if path.exists() {
                Some(fs::read(path).map_err(|e| ToolError(format!("{}: {}", path.display(), e)))?)
            } else {
                None
            };
            self.entries.push((path.to_path_buf(), orig));
        }
        fs::write(path, content).map_err(|e| ToolError(format!("{}: {}", path.display(), e)))
    }

    fn track_modified(&mut self, path: &Path) -> Result<(), ToolError> {
        if self.tracked(path) {
            return Ok(());
        }
        let orig = fs::read(path).map_err(|e| ToolError(format!("{}: {}", path.display(), e)))?;
        self.entries.push((path.to_path_buf(), Some(orig)));
        Ok(())
    }
}

impl Drop for FileRestoreGuard {
    fn drop(&mut self) {
        for (path, orig) in self.entries.drain(..) {
            match orig {
                Some(bytes) => {
                    let _ = fs::write(&path, bytes);
                }
                None => {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
}

fn inject_site(
    guard: &mut FileRestoreGuard,
    root: &Path,
    site: &SelectedDiffSite,
) -> Result<bool, ToolError> {
    let path = root.join(&site.file_path);
    if !path.is_file() {
        return Ok(false);
    }
    guard.track_modified(&path)?;
    let current = fs::read_to_string(&path).map_err(|e| ToolError(format!("{}: {}", path.display(), e)))?;
    let replacement = format!(
        "(__TaSchemata.Reach({}) ? ({}) : ({}))",
        site.site_id, site.after, site.before
    );
    let span = site.byte_span;
    let (start, end) = if span[0] < span[1]
        && span[1] <= current.len()
        && current[span[0]..span[1]] == *site.before
    {
        (span[0], span[1])
    } else if let Some(pos) = current.find(&site.before) {
        (pos, pos + site.before.len())
    } else {
        return Ok(false);
    };
    let mut next = String::with_capacity(current.len() + replacement.len());
    next.push_str(&current[..start]);
    next.push_str(&replacement);
    next.push_str(&current[end..]);
    fs::write(&path, next).map_err(|e| ToolError(format!("{}: {}", path.display(), e)))?;
    Ok(true)
}

fn dotnet_available() -> bool {
    Command::new("dotnet")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn missing_env_output(plan: &LanguageGatePlan, diag: &str) -> LanguageGateOutput {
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

fn find_csproj_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk_projects(root, 0, &mut out);
    out.sort();
    out
}

fn walk_projects(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 5 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for ent in rd.flatten() {
        let path = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            if matches!(name.as_str(), "bin" | "obj" | ".git" | "node_modules" | "target") {
                continue;
            }
            walk_projects(&path, depth + 1, out);
        } else if name.ends_with(".csproj") {
            out.push(path);
        }
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn expand_msbuild_props(raw: &str, props: &std::collections::HashMap<String, String>) -> String {
    let mut s = raw.replace('\\', "/");
    for _ in 0..4 {
        let mut changed = false;
        for (k, v) in props {
            let pat = format!("$({})", k);
            if s.contains(&pat) {
                s = s.replace(&pat, v);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    s
}

fn csproj_compile_entries(proj: &Path, text: &str) -> Vec<(PathBuf, bool)> {
    let proj_dir = proj.parent().unwrap_or(proj);
    let mut props: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let dir_str = format!("{}/", proj_dir.to_string_lossy().replace('\\', "/").trim_end_matches('/'));
    props.insert("MSBuildThisFileDirectory".to_string(), dir_str.clone());
    props.insert("MSBuildProjectDirectory".to_string(), dir_str.trim_end_matches('/').to_string());
    let prop_re = Regex::new(r"<([A-Za-z_][A-Za-z0-9_]*)>([^<\r\n]+)</([A-Za-z_][A-Za-z0-9_]*)>")
        .expect("msbuild prop regex");
    for cap in prop_re.captures_iter(text) {
        if let (Some(k1), Some(val), Some(k2)) = (cap.get(1), cap.get(2), cap.get(3)) {
            if k1.as_str() == k2.as_str() {
                let expanded = expand_msbuild_props(val.as_str().trim(), &props);
                props.insert(k1.as_str().to_string(), expanded);
            }
        }
    }
    let compile_re = Regex::new(r#"<Compile\s+[^>]*Include="([^"]+)""#).expect("compile include regex");
    let mut entries: Vec<(PathBuf, bool)> = Vec::new();
    for cap in compile_re.captures_iter(text) {
        let Some(raw) = cap.get(1).map(|m| m.as_str()) else { continue };
        for part in raw.split(';') {
            let expanded = expand_msbuild_props(part.trim(), &props);
            if expanded.is_empty() || expanded.contains("$(") {
                continue;
            }
            let (base, is_dir) = if let Some(star) = expanded.find('*') {
                let prefix = expanded[..star].trim_end_matches('/');
                (prefix.to_string(), true)
            } else {
                (expanded, false)
            };
            let p = Path::new(&base);
            let joined = if p.is_absolute() {
                p.to_path_buf()
            } else {
                proj_dir.join(p)
            };
            entries.push((normalize_lexical(&joined), is_dir));
        }
    }
    entries
}

fn csproj_owns_file(proj: &Path, text: &str, abs: &Path) -> bool {
    let norm_abs = normalize_lexical(abs);
    if let Some(proj_dir) = proj.parent() {
        if norm_abs.starts_with(normalize_lexical(proj_dir)) {
            return true;
        }
    }
    for (entry, is_dir) in csproj_compile_entries(proj, text) {
        if is_dir {
            if norm_abs.starts_with(&entry) {
                return true;
            }
        } else if norm_abs == entry {
            return true;
        }
    }
    false
}

fn is_test_csproj_text(proj: &Path, lower_text: &str) -> bool {
    let name = proj
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    name.contains("test")
        || lower_text.contains("microsoft.net.test.sdk")
        || lower_text.contains("xunit")
        || lower_text.contains("nunit")
        || lower_text.contains("mstest")
}

fn csproj_project_references(proj: &Path, text: &str) -> Vec<PathBuf> {
    let proj_dir = proj.parent().unwrap_or(proj);
    let re = Regex::new(r#"<ProjectReference\s+[^>]*Include="([^"]+)""#).expect("projref regex");
    let mut out = Vec::new();
    for cap in re.captures_iter(text) {
        let Some(raw) = cap.get(1).map(|m| m.as_str()) else { continue };
        let norm = raw.replace('\\', "/");
        let p = Path::new(&norm);
        let joined = if p.is_absolute() {
            p.to_path_buf()
        } else {
            proj_dir.join(p)
        };
        out.push(normalize_lexical(&joined));
    }
    out
}

fn csproj_transitive_refs(
    start: &Path,
    refs_map: &std::collections::HashMap<PathBuf, Vec<PathBuf>>,
) -> std::collections::HashSet<PathBuf> {
    let mut visited = std::collections::HashSet::new();
    let mut queue = std::collections::VecDeque::new();
    let norm_start = normalize_lexical(start);
    visited.insert(norm_start.clone());
    queue.push_back(norm_start);
    while let Some(cur) = queue.pop_front() {
        if let Some(nexts) = refs_map.get(&cur) {
            for n in nexts {
                if visited.insert(n.clone()) {
                    queue.push_back(n.clone());
                }
            }
        }
    }
    visited
}

fn is_ui_csproj_text(lower_text: &str) -> bool {
    lower_text.contains("avalonia.headless.xunit")
        || lower_text.contains("avalonia.headless.nunit")
        || lower_text.contains("avalonia.desktop")
        || lower_text.contains("usewpf")
        || lower_text.contains("system.windows")
}

fn is_windows_only_csproj_text(lower_text: &str) -> bool {
    lower_text.contains("-windows</targetframework")
        || lower_text.contains("-windows;")
        || lower_text.contains("<usewpf>true</usewpf>")
        || lower_text.contains("<usewindowsforms>true</usewindowsforms>")
}

/// Selects up to `max_projects` cone-matched C# test `.csproj` assemblies in execution order
/// (fast unit test projects before Avalonia/WPF UI assemblies), returning `(selected, skipped)`.
pub fn choose_test_projects(
    projects: &[PathBuf],
    root: &Path,
    trace_test_files: &[String],
    sites: &[SelectedDiffSite],
    max_projects: usize,
) -> (Vec<PathBuf>, Vec<String>) {
    if projects.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let proj_meta: Vec<(PathBuf, String, String, bool, bool)> = projects
        .iter()
        .map(|p| {
            let txt = fs::read_to_string(p).unwrap_or_default();
            let lower = txt.to_ascii_lowercase();
            let is_test = is_test_csproj_text(p, &lower);
            let is_ui = is_ui_csproj_text(&lower);
            (normalize_lexical(p), txt, lower, is_test, is_ui)
        })
        .collect();
    let mut refs_map: std::collections::HashMap<PathBuf, Vec<PathBuf>> =
        std::collections::HashMap::new();
    for (p, txt, _, _, _) in &proj_meta {
        refs_map.insert(p.clone(), csproj_project_references(p, txt));
    }
    let mut site_owner_projs: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    for site in sites {
        let abs = root.join(&site.file_path);
        if let Some((owner_p, _, _, _, _)) = proj_meta
            .iter()
            .filter(|(p, txt, _, _, _)| csproj_owns_file(p, txt, &abs))
            .min_by_key(|(p, _, _, is_test, _)| {
                let depth_key = usize::MAX - p.parent().map(|d| d.as_os_str().len()).unwrap_or(0);
                (if *is_test { 1usize } else { 0usize }, depth_key)
            })
        {
            site_owner_projs.insert(owner_p.clone());
        }
    }

    let abs_traces: Vec<PathBuf> = trace_test_files.iter().map(|f| root.join(f)).collect();
    let mut scored: Vec<(i32, bool, i32, bool, PathBuf, String)> = Vec::new();
    for (orig_idx, (norm_p, txt, lower, is_test, is_ui)) in proj_meta.iter().enumerate() {
        let mut direct_hits = 0i32;
        for (rel, abs) in trace_test_files.iter().zip(abs_traces.iter()) {
            if csproj_owns_file(norm_p, txt, abs) {
                direct_hits += 1;
            } else if let Some(fname) = abs.file_name().and_then(|s| s.to_str()) {
                if txt.contains(fname) || txt.contains(rel.as_str()) {
                    direct_hits += 1;
                }
            }
        }
        let trans_refs = csproj_transitive_refs(norm_p, &refs_map);
        let covers_site = !site_owner_projs.is_empty()
            && site_owner_projs.iter().any(|sp| trans_refs.contains(sp));
        if !*is_test && direct_hits == 0 {
            continue;
        }
        let mut score = direct_hits * 25;
        if covers_site {
            score += 40;
        }
        if (direct_hits > 0 || covers_site) && !*is_ui {
            score += 60;
        }
        if *is_test {
            score += 10;
        }
        if lower.contains("<outputtype>exe</outputtype>")
            || lower.contains("<outputtype>winexe</outputtype>")
        {
            score += 4;
        }
        if lower.contains("xunit") || lower.contains("mstest") || lower.contains("nunit") {
            score += 3;
        }
        if lower.contains("microsoft.testing.platform")
            || lower.contains("usemicrosofttestingplatformrunner")
        {
            score += 2;
        }
        let fname = projects[orig_idx]
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        scored.push((score, *is_ui, direct_hits, covers_site, projects[orig_idx].clone(), fname));
    }

    if scored.is_empty() {
        return (vec![projects[0].clone()], Vec::new());
    }
    // Keep cone-relevant test assemblies (either own trace files or reference mutated projects).
    let has_relevant = scored.iter().any(|(_, _, hits, cov, _, _)| *hits > 0 || *cov);
    if has_relevant {
        scored.retain(|(_, _, hits, cov, _, _)| *hits > 0 || *cov);
    }
    #[cfg(not(target_os = "windows"))]
    {
        let has_cross_platform = scored.iter().any(|(_, _, _, _, p, _)| {
            let l = fs::read_to_string(p).unwrap_or_default().to_ascii_lowercase();
            !is_windows_only_csproj_text(&l)
        });
        if has_cross_platform {
            scored.retain(|(_, _, _, _, p, _)| {
                let l = fs::read_to_string(p).unwrap_or_default().to_ascii_lowercase();
                !is_windows_only_csproj_text(&l)
            });
        }
    }
    // Sort: non-UI unit assemblies with relevance first, then descending score, then path.
    scored.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| b.0.cmp(&a.0))
            .then_with(|| a.4.cmp(&b.4))
    });

    let cap = max_projects.max(1);
    let selected: Vec<PathBuf> = scored.iter().take(cap).map(|x| x.4.clone()).collect();
    let skipped: Vec<String> = scored.iter().skip(cap).map(|x| x.5.clone()).collect();
    (selected, skipped)
}

fn resolve_target_path(root: &Path, proj: &Path, csproj_text: &str) -> Option<PathBuf> {
    let out = Command::new("dotnet")
        .current_dir(root)
        .args(["msbuild", proj.to_str().unwrap_or(""), "-getProperty:TargetPath", "-p:Configuration=Release"])
        .env("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
        .env("DOTNET_NOLOGO", "1")
        .output()
        .ok()?;
    if out.status.success() {
        let stdout = String::from_utf8_lossy(&out.stdout);
        for line in stdout.lines().rev() {
            let line = line.trim();
            if !line.is_empty() && !line.starts_with("MSBuild") {
                let candidate = PathBuf::from(line);
                if candidate.exists() {
                    return Some(candidate);
                }
            }
        }
    }
    let proj_dir = proj.parent()?;
    let asm_name = Regex::new(r"<AssemblyName>([^<]+)</AssemblyName>")
        .ok()
        .and_then(|re| re.captures(csproj_text))
        .and_then(|c| c.get(1).map(|m| m.as_str().trim().to_string()))
        .or_else(|| proj.file_stem().map(|s| s.to_string_lossy().to_string()))?;
    let bin = proj_dir.join("bin").join("Release");
    let rd = fs::read_dir(&bin).ok()?;
    for ent in rd.flatten() {
        let dll = ent.path().join(format!("{}.dll", asm_name));
        if dll.is_file() {
            return Some(dll);
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunnerMode {
    Mtp,
    XunitStandalone,
    VstestLegacy,
}

struct DirectConfig {
    exe: PathBuf,
    dll: PathBuf,
    mode: RunnerMode,
}

fn build_direct_config(root: &Path, csproj_text: &str, target: &Path) -> DirectConfig {
    let lower = csproj_text.to_ascii_lowercase();
    let global_json = fs::read_to_string(root.join("global.json")).unwrap_or_default();
    let (exe, dll) = if target.extension().and_then(|e| e.to_str()) == Some("dll") {
        (target.with_extension(""), target.to_path_buf())
    } else {
        (target.to_path_buf(), target.with_extension("dll"))
    };
    // Probe `dotnet <dll> --help` once to classify xunit.v3 standalone vs MTP vs legacy vstest
    // without relying on apphost DOTNET_ROOT resolution or ambiguous global.json settings.
    if dll.is_file() {
        if let Ok(out) = Command::new("dotnet")
            .arg(&dll)
            .arg("--help")
            .env("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
            .env("DOTNET_NOLOGO", "1")
            .output()
        {
            let help = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            if help.contains("xUnit.net v3") || (help.contains("-class") && help.contains("-method")) {
                return DirectConfig {
                    exe,
                    dll,
                    mode: RunnerMode::XunitStandalone,
                };
            }
            if help.contains("--filter-method") || help.contains("--minimum-expected-tests") {
                return DirectConfig {
                    exe,
                    dll,
                    mode: RunnerMode::Mtp,
                };
            }
        }
    }
    let mtp = lower.contains("usemicrosofttestingplatformrunner")
        || lower.contains("microsoft.testing.platform")
        || global_json.contains("Microsoft.Testing.Platform");
    let standalone = lower.contains("<outputtype>exe</outputtype>")
        || lower.contains("<outputtype>winexe</outputtype>");
    let mode = if mtp && dll.is_file() {
        RunnerMode::Mtp
    } else if standalone && dll.is_file() {
        RunnerMode::XunitStandalone
    } else {
        RunnerMode::VstestLegacy
    };
    DirectConfig { exe, dll, mode }
}

struct CsCandidate {
    id: String,
    class_fqn: String,
    file_path: String,
    is_class_scope: bool,
    touched: bool,
    in_stage_a: bool,
}

fn normalize_delta_cs_id(raw: &str) -> String {
    let mut parts: Vec<&str> = raw.split("::").collect();
    if parts.len() >= 2 && (parts[0].contains('/') || parts[0].ends_with(".cs")) {
        parts.remove(0);
    }
    parts.join(".")
}

fn list_xunit_classes(dc: &DirectConfig) -> Vec<String> {
    if dc.mode != RunnerMode::XunitStandalone || !dc.dll.is_file() {
        return Vec::new();
    }
    let Ok(out) = Command::new("dotnet")
        .arg(&dc.dll)
        .args(["-list", "classes", "-noLogo"])
        .env("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
        .env("DOTNET_NOLOGO", "1")
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.contains(' ') && l.contains('.'))
        .map(str::to_string)
        .collect()
}

fn is_heavy_cs_class(cls: &str) -> bool {
    let low = cls.to_ascii_lowercase();
    low.contains("fullstack")
        || low.contains("endtoend")
        || low.contains("e2e")
        || low.contains("acceptance")
        || low.contains("harness")
        || low.contains("benchmark")
}

fn collect_candidate_tests(
    plan: &LanguageGatePlan,
    root: &Path,
    proj: &Path,
    csproj_text: &str,
    dc: &DirectConfig,
    class_mode: bool,
) -> (Vec<CsCandidate>, bool) {
    let delta_norm: Vec<String> = plan
        .delta_test_ids
        .iter()
        .map(|s| normalize_delta_cs_id(s))
        .collect();
    let delta_files: std::collections::HashSet<String> = plan
        .delta_test_ids
        .iter()
        .filter_map(|s| s.split("::").next().map(|p| p.to_string()))
        .filter(|p| p.ends_with(".cs"))
        .collect();
    let stage_a_set: std::collections::HashSet<&str> = if plan.stage_a_test_files.is_empty() {
        plan.trace_test_files.iter().map(|s| s.as_str()).collect()
    } else {
        plan.stage_a_test_files.iter().map(|s| s.as_str()).collect()
    };
    let attr_re = Regex::new(
        r"(?:\[(?:Fact|Theory|Test|AvaloniaFact|AvaloniaTheory)\b)[^\]]*\]\s*(?:\r?\n\s*(?:\[[^\]]*\]\s*)*)*public\s+(?:static\s+)?(?:async\s+)?(?:Task|void)\s+([A-Za-z_]\w*)",
    )
    .expect("attribute regex");
    let ns_re = Regex::new(r"(?m)^\s*namespace\s+([A-Za-z_][\w.]*)").expect("ns regex");
    let class_re = Regex::new(
        r"(?m)^\s*public\s+(?:sealed\s+|abstract\s+|static\s+|partial\s+)*(?:class|record)\s+([A-Za-z_]\w*)",
    )
    .expect("class regex");

    // For xunit.v3 standalone assemblies, query exact compiled test class FQNs once (~0.5s)
    // so helper classes/records inside test files never produce false missing-class runs.
    let compiled_classes: Vec<String> = if class_mode {
        list_xunit_classes(dc)
    } else {
        Vec::new()
    };

    let mut out: Vec<CsCandidate> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

    for file in &plan.trace_test_files {
        let abs = root.join(file);
        if !csproj_owns_file(proj, csproj_text, &abs) {
            continue;
        }
        let Ok(src) = fs::read_to_string(&abs) else { continue };
        let ns = ns_re
            .captures(&src)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string());
        let file_stem = Path::new(file)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let mut matched_classes: Vec<String> = Vec::new();
        for cap in class_re.captures_iter(&src) {
            let cname = cap.get(1).map(|m| m.as_str()).unwrap_or("");
            if cname.is_empty() {
                continue;
            }
            let fqn = match ns {
                Some(ref n) if !n.is_empty() => format!("{}.{}", n, cname),
                _ => cname.to_string(),
            };
            if compiled_classes.is_empty()
                || compiled_classes
                    .iter()
                    .any(|cc| cc == &fqn || cc.ends_with(&format!(".{}", cname)))
            {
                let resolved = compiled_classes
                    .iter()
                    .find(|cc| *cc == &fqn)
                    .or_else(|| {
                        compiled_classes
                            .iter()
                            .find(|cc| cc.ends_with(&format!(".{}", cname)))
                    })
                    .cloned()
                    .unwrap_or(fqn);
                if !matched_classes.contains(&resolved) {
                    matched_classes.push(resolved);
                }
            }
        }
        if matched_classes.is_empty() && !compiled_classes.is_empty() && !file_stem.is_empty() {
            for cc in &compiled_classes {
                if cc.ends_with(&format!(".{}", file_stem)) || cc == file_stem {
                    matched_classes.push(cc.clone());
                }
            }
        }
        let file_touched = delta_files.contains(file)
            || delta_norm.iter().any(|d| {
                let d_cls = d.split('.').next().unwrap_or("");
                !d_cls.is_empty()
                    && (file_stem == d_cls
                        || matched_classes
                            .iter()
                            .any(|mc| mc.ends_with(&format!(".{}", d_cls)) || mc == d_cls))
            });
        let file_stage_a = file_touched || stage_a_set.contains(file.as_str());
        if class_mode {
            for full_class in matched_classes {
                if !file_touched && is_heavy_cs_class(&full_class) {
                    continue;
                }
                if seen.insert(full_class.clone()) {
                    out.push(CsCandidate {
                        id: full_class.clone(),
                        class_fqn: full_class,
                        file_path: file.clone(),
                        is_class_scope: true,
                        touched: file_touched,
                        in_stage_a: file_stage_a,
                    });
                }
            }
            continue;
        }
        let full_class = matched_classes.into_iter().next().unwrap_or_else(|| {
            match ns {
                Some(ref n) if !n.is_empty() && !file_stem.is_empty() => format!("{}.{}", n, file_stem),
                _ => file_stem.to_string(),
            }
        });
        for cap in attr_re.captures_iter(&src) {
            let method = cap.get(1).map(|m| m.as_str()).unwrap_or("");
            if method.is_empty() {
                continue;
            }
            let id = format!("{}.{}", full_class, method);
            let is_delta = delta_norm
                .iter()
                .any(|d| d == &id || id.ends_with(&format!(".{}", d)));
            if seen.insert(id.clone()) {
                out.push(CsCandidate {
                    id,
                    class_fqn: full_class.clone(),
                    file_path: file.clone(),
                    is_class_scope: false,
                    touched: is_delta || file_touched,
                    in_stage_a: is_delta || file_stage_a,
                });
            }
        }
    }
    if out.is_empty() {
        for raw in &plan.delta_test_ids {
            let id = normalize_delta_cs_id(raw);
            let raw_file = raw.split("::").next().unwrap_or("");
            if raw_file.ends_with(".cs")
                && !csproj_owns_file(proj, csproj_text, &root.join(raw_file))
            {
                continue;
            }
            if !id.is_empty() && seen.insert(id.clone()) {
                let class_fqn = id
                    .rsplit_once('.')
                    .map(|(c, _)| c.to_string())
                    .unwrap_or_else(|| id.clone());
                out.push(CsCandidate {
                    id,
                    class_fqn,
                    file_path: if raw_file.ends_with(".cs") {
                        raw_file.to_string()
                    } else {
                        plan.trace_test_files.first().cloned().unwrap_or_default()
                    },
                    is_class_scope: false,
                    touched: true,
                    in_stage_a: true,
                });
            }
        }
    }
    // Prioritize PR-touched classes first, then Stage A 1-hop matches, then Stage B outer cone.
    out.sort_by(|a, b| {
        (!a.touched)
            .cmp(&!b.touched)
            .then_with(|| (!a.in_stage_a).cmp(&!b.in_stage_a))
            .then_with(|| a.id.cmp(&b.id))
    });
    if class_mode {
        let mut kept = Vec::new();
        let mut non_touched = 0usize;
        let mut truncated = false;
        for c in out {
            if c.touched || non_touched < 10 {
                if !c.touched {
                    non_touched += 1;
                }
                kept.push(c);
            } else {
                truncated = true;
            }
        }
        return (kept, truncated);
    }
    (out, false)
}

fn test_has_static_sut_ref(root: &Path, plan: &LanguageGatePlan, test_id: &str) -> bool {
    if plan.sites.is_empty() && plan.delta_s_files.is_empty() {
        return false;
    }
    let method = test_id.rsplit('.').next().unwrap_or(test_id);
    let mut needles: Vec<String> = Vec::new();
    for site in &plan.sites {
        for part in site.symbol.split('.') {
            let p = part.trim();
            if p.len() >= 3 && !needles.iter().any(|n| n == p) {
                needles.push(p.to_string());
            }
        }
    }
    for f in &plan.delta_s_files {
        if let Some(stem) = Path::new(f).file_stem().and_then(|s| s.to_str()) {
            let base = stem.split('.').next().unwrap_or(stem);
            if base.len() >= 3 && !needles.iter().any(|n| n == base) {
                needles.push(base.to_string());
            }
        }
    }
    if needles.is_empty() {
        return false;
    }
    for file in &plan.trace_test_files {
        if let Ok(src) = fs::read_to_string(root.join(file)) {
            if src.contains(method) && needles.iter().any(|n| src.contains(n.as_str())) {
                return true;
            }
        }
    }
    false
}

#[derive(Deserialize)]
struct WorkerLine {
    ok: bool,
    exception_type: Option<String>,
    prod_frames_hit: u32,
    assertions_executed: u32,
    #[serde(default)]
    reached_site_ids: Vec<u32>,
}

struct WorkerJob {
    ok: bool,
    raw: RawProbeOutcome,
    reached_site_ids: Vec<u32>,
    prod_frames_hit: u32,
    assertions_executed: u32,
    elapsed_ms: u64,
    timed_out: bool,
    alive: bool,
}

impl WorkerJob {
    fn failure(timed_out: bool, elapsed_ms: u64) -> Self {
        Self {
            ok: false,
            raw: if timed_out {
                RawProbeOutcome::TimedOut
            } else {
                RawProbeOutcome::OtherCrash
            },
            reached_site_ids: Vec::new(),
            prod_frames_hit: 0,
            assertions_executed: 0,
            elapsed_ms,
            timed_out,
            alive: false,
        }
    }
}

struct WarmWorker {
    id: usize,
    child: Child,
    stdin: ChildStdin,
    rx: mpsc::Receiver<String>,
}

impl WarmWorker {
    fn spawn(
        id: usize,
        exe: &Path,
        via_dotnet: bool,
        hit_file: &Path,
        one_shot: bool,
        timeout: Duration,
    ) -> Result<Self, ToolError> {
        let mut cmd = if via_dotnet {
            let mut c = Command::new("dotnet");
            c.arg(exe);
            c
        } else {
            Command::new(exe)
        };
        cmd.env("TA_WARM_WORKER", "1")
            .env("TA_MUTANT_ID", "0")
            .env("TA_HIT_FILE", hit_file)
            .env("TA_STANDBY_PIPE", if one_shot { "1" } else { "0" })
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd
            .spawn()
            .map_err(|e| ToolError(format!("failed to spawn C# worker {}: {}", exe.display(), e)))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ToolError("worker stdout unavailable".into()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| ToolError("worker stdin unavailable".into()))?;
        let (tx, rx) = mpsc::channel::<String>();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let ready = rx.recv_timeout(timeout);
        if !matches!(&ready, Ok(line) if line.contains("\"ready\":true")) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ToolError("worker did not reach startup barrier".into()));
        }
        Ok(Self {
            id,
            child,
            stdin,
            rx,
        })
    }

    fn run_job(&mut self, test_id: &str, mutant_id: u32, timeout: Duration) -> WorkerJob {
        let start = Instant::now();
        let req = json!({"test_method": test_id, "mutant_id": mutant_id}).to_string();
        if writeln!(self.stdin, "{}", req).is_err() || self.stdin.flush().is_err() {
            return WorkerJob::failure(false, start.elapsed().as_millis() as u64);
        }
        match self.rx.recv_timeout(timeout) {
            Ok(line) => match serde_json::from_str::<WorkerLine>(&line) {
                Ok(parsed) => {
                    let raw = if parsed.ok {
                        RawProbeOutcome::Passed
                    } else {
                        classify_csharp_exception(parsed.exception_type.as_deref(), false)
                    };
                    WorkerJob {
                        ok: parsed.ok,
                        raw,
                        reached_site_ids: parsed.reached_site_ids,
                        prod_frames_hit: parsed.prod_frames_hit,
                        assertions_executed: parsed.assertions_executed,
                        elapsed_ms: start.elapsed().as_millis() as u64,
                        timed_out: false,
                        alive: true,
                    }
                }
                Err(_) => WorkerJob::failure(false, start.elapsed().as_millis() as u64),
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = self.child.kill();
                WorkerJob::failure(true, start.elapsed().as_millis() as u64)
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                WorkerJob::failure(false, start.elapsed().as_millis() as u64)
            }
        }
    }

    fn kill(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn wait_exit(mut self) {
        let _ = self.child.wait();
    }
}

struct WorkerPool {
    exe: PathBuf,
    via_dotnet: bool,
    hit_dir: PathBuf,
    one_shot: bool,
    next_id: usize,
    workers: Vec<WarmWorker>,
}

impl WorkerPool {
    fn new(exe: PathBuf, via_dotnet: bool, hit_dir: PathBuf, one_shot: bool) -> Self {
        Self {
            exe,
            via_dotnet,
            hit_dir,
            one_shot,
            next_id: 0,
            workers: Vec::new(),
        }
    }

    fn spawn_one(&mut self) -> Result<WarmWorker, ToolError> {
        let id = self.next_id;
        self.next_id += 1;
        let hit_file = self.hit_dir.join(format!("hits_{}.bin", id));
        let _ = fs::remove_file(&hit_file);
        let timeout = Duration::from_secs(15);
        WarmWorker::spawn(id, &self.exe, self.via_dotnet, &hit_file, self.one_shot, timeout)
    }

    fn start(&mut self, n: usize) -> Result<(), ToolError> {
        for _ in 0..n {
            let w = self.spawn_one()?;
            self.workers.push(w);
        }
        Ok(())
    }

    fn checkout(&mut self) -> Result<WarmWorker, ToolError> {
        self.workers
            .pop()
            .ok_or_else(|| ToolError("warm pool exhausted".into()))
    }

    fn checkin(&mut self, worker: WarmWorker) {
        self.workers.push(worker);
    }

    fn discard(&mut self, worker: WarmWorker) -> Result<(), ToolError> {
        worker.kill();
        let replacement = self.spawn_one()?;
        self.workers.push(replacement);
        Ok(())
    }

    fn retire_one_shot(&mut self, worker: WarmWorker) -> Result<(), ToolError> {
        worker.wait_exit();
        let replacement = self.spawn_one()?;
        self.workers.push(replacement);
        Ok(())
    }
}

struct DirectResult {
    ok: bool,
    raw: RawProbeOutcome,
    reached_site_ids: Vec<u32>,
    elapsed_ms: u64,
}

fn read_hit_file(path: &Path) -> Vec<u32> {
    let Ok(bytes) = fs::read(path) else {
        return Vec::new();
    };
    let mut hits = Vec::new();
    for (idx, &b) in bytes.iter().enumerate().skip(1) {
        if b != 0 {
            hits.push(idx as u32);
        }
    }
    hits
}

fn run_direct(
    dc: &DirectConfig,
    test_id: &str,
    class_scope: bool,
    mutant_id: u32,
    hit_file: Option<&Path>,
    timeout: Duration,
) -> DirectResult {
    let start = Instant::now();
    if let Some(hf) = hit_file {
        let _ = fs::remove_file(hf);
    }
    let method_arg = normalize_delta_cs_id(test_id);
    let mut cmd = match dc.mode {
        RunnerMode::Mtp => {
            let mut c = if dc.dll.is_file() {
                let mut d = Command::new("dotnet");
                d.arg(&dc.dll);
                d
            } else {
                Command::new(&dc.exe)
            };
            c.args(["--minimum-expected-tests", "1", "--filter-method", &method_arg]);
            c
        }
        RunnerMode::XunitStandalone => {
            let mut c = if dc.dll.is_file() {
                let mut d = Command::new("dotnet");
                d.arg(&dc.dll);
                d
            } else {
                Command::new(&dc.exe)
            };
            if class_scope {
                c.args(["-class", &method_arg, "-noLogo", "-parallel", "none"]);
                if mutant_id > 0 {
                    c.arg("-stopOnFail");
                }
            } else {
                c.args(["-method", &method_arg, "-noLogo", "-parallel", "none"]);
            }
            c
        }
        RunnerMode::VstestLegacy => {
            let mut c = Command::new("dotnet");
            c.args([
                "vstest",
                dc.dll.to_str().unwrap_or(""),
                &format!("--Tests:{}", method_arg),
            ]);
            c
        }
    };
    cmd.env("TA_MUTANT_ID", mutant_id.to_string())
        .env("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
        .env("DOTNET_NOLOGO", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(hf) = hit_file {
        cmd.env("TA_HIT_FILE", hf);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(_) => {
            return DirectResult {
                ok: false,
                raw: RawProbeOutcome::OtherCrash,
                reached_site_ids: Vec::new(),
                elapsed_ms: start.elapsed().as_millis() as u64,
            }
        }
    };
    let root_pid_poll = Duration::from_millis(5);
    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                thread::sleep(root_pid_poll);
            }
            Err(_) => break,
        }
    }
    let output = child.wait_with_output().ok();
    let elapsed_ms = start.elapsed().as_millis() as u64;
    let reached_site_ids = hit_file.map(read_hit_file).unwrap_or_default();
    if timed_out {
        return DirectResult {
            ok: false,
            raw: RawProbeOutcome::TimedOut,
            reached_site_ids,
            elapsed_ms,
        };
    }
    let (status_ok, text) = match output {
        Some(o) => (
            o.status.success(),
            format!(
                "{}\n{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            ),
        ),
        None => (false, String::new()),
    };
    if status_ok {
        return DirectResult {
            ok: true,
            raw: RawProbeOutcome::Passed,
            reached_site_ids,
            elapsed_ms,
        };
    }
    let is_xunit_assert_failure = text.contains("Assert.")
        && (text.contains("Failure")
            || (text.contains("Expected:") && text.contains("Actual:"))
            || text.contains("Xunit.Sdk."));
    let exc_re = Regex::new(r"([A-Za-z_][A-Za-z0-9_.]*Exception)").ok();
    let mut best_raw: Option<RawProbeOutcome> = None;
    if let Some(re) = exc_re {
        for cap in re.captures_iter(&text) {
            if let Some(m) = cap.get(1) {
                let r = classify_csharp_exception(Some(m.as_str()), false);
                if matches!(r, RawProbeOutcome::AssertionFailure) {
                    best_raw = Some(r);
                    break;
                }
                if matches!(r, RawProbeOutcome::GuardedDownstreamException)
                    || best_raw.is_none()
                {
                    best_raw = Some(r);
                }
            }
        }
    }
    let raw = if is_xunit_assert_failure {
        RawProbeOutcome::AssertionFailure
    } else {
        best_raw.unwrap_or(RawProbeOutcome::OtherCrash)
    };
    DirectResult {
        ok: false,
        raw,
        reached_site_ids,
        elapsed_ms,
    }
}

fn parse_cs_error_locations(build_output: &str) -> Vec<(String, usize)> {
    let re = Regex::new(r"([^\r\n(]+\.cs)\((\d+),\d+\):\s*error\s+CS\d+").expect("cs err regex");
    let mut out = Vec::new();
    for cap in re.captures_iter(build_output) {
        if let (Some(p), Some(l)) = (cap.get(1), cap.get(2)) {
            if let Ok(line) = l.as_str().parse::<usize>() {
                out.push((p.as_str().trim().replace('\\', "/"), line));
            }
        }
    }
    out
}

struct CsSiteAccum {
    reached_tests: Vec<String>,
    probes: Vec<ProbeRecord>,
    elapsed_ms: u64,
    killed: Option<(String, u32)>,
    reached_by_direct_unit_proj: bool,
    compiled_in_any_executed_proj: bool,
    probe_budget_hit: bool,
}

impl CsSiteAccum {
    fn new() -> Self {
        Self {
            reached_tests: Vec::new(),
            probes: Vec::new(),
            elapsed_ms: 0,
            killed: None,
            reached_by_direct_unit_proj: false,
            compiled_in_any_executed_proj: false,
            probe_budget_hit: false,
        }
    }
}

/// Runs the C# multi-assembly two-tier gate: builds up to 3 cone-matched test `.csproj`
/// assemblies (unit tests before UI assemblies), short-circuiting sites once killed, with
/// Stage A -> Stage B tracing, incidental-reach guard, and budget-expiry soundness.
pub fn run_csharp_gate(
    root: &Path,
    plan: &LanguageGatePlan,
) -> Result<LanguageGateOutput, ToolError> {
    if !dotnet_available() {
        return Ok(missing_env_output(plan, "missing_runtime_env: dotnet"));
    }
    let projects = find_csproj_files(root);
    if projects.is_empty() {
        return Err(ToolError(format!(
            "no .csproj found under {}",
            root.display()
        )));
    }
    const MAX_CS_TEST_PROJECTS: usize = 3;
    let (selected_projs, skipped_cap_projs) = choose_test_projects(
        &projects,
        root,
        &plan.trace_test_files,
        &plan.sites,
        MAX_CS_TEST_PROJECTS,
    );

    let proj_texts: Vec<(PathBuf, PathBuf, String, bool, bool)> = projects
        .iter()
        .map(|p| {
            let txt = fs::read_to_string(p).unwrap_or_default();
            let lower = txt.to_ascii_lowercase();
            let is_test = is_test_csproj_text(p, &lower);
            let is_ui = is_ui_csproj_text(&lower);
            (p.clone(), normalize_lexical(p), txt, is_test, is_ui)
        })
        .collect();
    let mut refs_map: std::collections::HashMap<PathBuf, Vec<PathBuf>> =
        std::collections::HashMap::new();
    for (_, norm_p, txt, _, _) in &proj_texts {
        refs_map.insert(norm_p.clone(), csproj_project_references(norm_p, txt));
    }
    let mut site_owner_proj: std::collections::HashMap<u32, Option<PathBuf>> =
        std::collections::HashMap::new();
    for site in &plan.sites {
        let abs = root.join(&site.file_path);
        let owner = proj_texts
            .iter()
            .filter(|(_, norm_p, txt, _, _)| csproj_owns_file(norm_p, txt, &abs))
            .min_by_key(|(_, norm_p, _, is_test, _)| {
                let depth_key =
                    usize::MAX - norm_p.parent().map(|d| d.as_os_str().len()).unwrap_or(0);
                (if *is_test { 1usize } else { 0usize }, depth_key)
            })
            .map(|(_, norm_p, _, _, _)| norm_p.clone());
        site_owner_proj.insert(site.site_id, owner);
    }

    let mut accum_by_site: std::collections::HashMap<u32, CsSiteAccum> = plan
        .sites
        .iter()
        .map(|s| (s.site_id, CsSiteAccum::new()))
        .collect();
    let mut all_traces: Vec<TestTraceRecord> = Vec::new();
    let mut diagnostics: Vec<String> = Vec::new();
    let mut build_ms = 0u64;
    let mut trace_ms = 0u64;
    let mut probe_ms = 0u64;
    let mut any_build_succeeded = false;
    let mut last_build_err = String::new();
    let mut any_baseline_ran = false;
    let mut any_baseline_passed = false;
    let mut trace_budget_hit = false;
    let mut truncated_any_candidates = false;
    let mut budget_skipped_projs: Vec<PathBuf> = Vec::new();
    let mut pruned_ever: std::collections::HashSet<u32> = std::collections::HashSet::new();

    let total_budget = Duration::from_millis(plan.gate_budget_ms.max(1));
    let mut spent_runtime = Duration::ZERO;

    for (proj_idx, proj) in selected_projs.iter().enumerate() {
        let proj_name = proj
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let csproj_text = fs::read_to_string(proj).map_err(|e| ToolError(e.to_string()))?;
        let proj_dir = proj
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| root.to_path_buf());
        let norm_proj = normalize_lexical(proj);
        let trans_refs = csproj_transitive_refs(&norm_proj, &refs_map);
        let is_ui_proj = is_ui_csproj_text(&csproj_text.to_ascii_lowercase());

        // Check if every site owned/referenced by this project is already killed and
        // this project owns no untraced delta tests.
        let open_site_ids: std::collections::HashSet<u32> = plan
            .sites
            .iter()
            .filter(|s| {
                accum_by_site
                    .get(&s.site_id)
                    .map(|a| a.killed.is_none())
                    .unwrap_or(true)
            })
            .map(|s| s.site_id)
            .collect();
        let proj_has_open_relevant_site = plan.sites.iter().any(|s| {
            if !open_site_ids.contains(&s.site_id) {
                return false;
            }
            match site_owner_proj.get(&s.site_id).and_then(|o| o.as_ref()) {
                Some(owner) => trans_refs.contains(owner),
                None => csproj_owns_file(proj, &csproj_text, &root.join(&s.file_path)),
            }
        });
        let owns_untraced_delta = plan.delta_test_ids.iter().any(|raw| {
            let f = raw.split("::").next().unwrap_or("");
            f.ends_with(".cs")
                && csproj_owns_file(proj, &csproj_text, &root.join(f))
                && !all_traces.iter().any(|t| t.file_path == f)
        });
        if proj_idx > 0 && !proj_has_open_relevant_site && !owns_untraced_delta {
            diagnostics.push(format!("cs_proj_skipped_all_killed={}", proj_name));
            continue;
        }
        if proj_idx > 0 && spent_runtime >= total_budget {
            budget_skipped_projs.push(proj.clone());
            diagnostics.push(format!(
                "gate_budget_exceeded: skipped cs_proj={}",
                proj_name
            ));
            continue;
        }

        let proj_test_sources: Vec<String> = plan
            .trace_test_files
            .iter()
            .filter(|f| csproj_owns_file(proj, &csproj_text, &root.join(f)))
            .filter_map(|f| fs::read_to_string(root.join(f)).ok())
            .collect();
        let proj_test_refs: Vec<&str> = proj_test_sources.iter().map(|s| s.as_str()).collect();
        let assembly_kind = classify_csharp_assembly(&csproj_text, &proj_test_refs);

        // Only inject open sites whose owning project is compiled/referenced by this test project.
        let mut pruned_this_proj: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut build_ok = false;
        let mut injected_site_ids: std::collections::HashSet<u32> =
            std::collections::HashSet::new();
        for round in 0..3 {
            let mut guard = FileRestoreGuard::new();
            injected_site_ids.clear();
            let mut cs_sites: Vec<&SelectedDiffSite> = plan
                .sites
                .iter()
                .filter(|s| {
                    (s.language == "csharp" || s.language == "cs")
                        && open_site_ids.contains(&s.site_id)
                        && !pruned_this_proj.contains(&s.site_id)
                        && site_owner_proj
                            .get(&s.site_id)
                            .and_then(|o| o.as_ref())
                            .map(|owner| trans_refs.contains(owner))
                            .unwrap_or(true)
                })
                .collect();
            cs_sites.sort_by(|a, b| {
                a.file_path
                    .cmp(&b.file_path)
                    .then_with(|| b.byte_span[0].cmp(&a.byte_span[0]))
                    .then_with(|| b.site_id.cmp(&a.site_id))
            });
            let mut schemata_proj_dirs: Vec<PathBuf> = Vec::new();
            for site in &cs_sites {
                if inject_site(&mut guard, root, site)? {
                    injected_site_ids.insert(site.site_id);
                    if let Some(Some(owner)) = site_owner_proj.get(&site.site_id) {
                        if let Some(d) = owner.parent() {
                            let dp = d.to_path_buf();
                            if !schemata_proj_dirs.contains(&dp) {
                                schemata_proj_dirs.push(dp);
                            }
                        }
                    }
                }
            }
            if schemata_proj_dirs.is_empty() {
                schemata_proj_dirs.push(proj_dir.clone());
            }
            for d in &schemata_proj_dirs {
                guard.write_injected(&d.join("TaSchemata.g.cs"), TASCHEMATA_CS)?;
            }
            if assembly_kind == CsharpAssemblyKind::StatelessUnit {
                guard.write_injected(&proj_dir.join("TaWarmHost.g.cs"), TAWARMHOST_CS)?;
            }

            let build_start = Instant::now();
            let mut build_cmd = Command::new("dotnet");
            build_cmd
                .current_dir(root)
                .args([
                    "build",
                    proj.to_str().unwrap_or(""),
                    "-c",
                    "Release",
                    "--nologo",
                    "-v",
                    "q",
                    "-p:RunAnalyzers=false",
                    "-p:GenerateDocumentationFile=false",
                    "-p:DebugType=none",
                    "-p:DebugSymbols=false",
                    "-p:TreatWarningsAsErrors=false",
                    "-p:WarningsAsErrors=",
                    "-p:NoWarn=CS8602%3BCS8604%3BCS8600%3BCS8601%3BCS8618%3BCS8625%3BCS0162",
                ])
                .env("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
                .env("DOTNET_NOLOGO", "1");
            if let Ok(extra) = std::env::var("TEST_AUDIT_DOTNET_BUILD_ARGS") {
                for tok in extra.split_whitespace() {
                    build_cmd.arg(tok);
                }
            }
            let build = build_cmd
                .output()
                .map_err(|e| ToolError(format!("failed to run dotnet build: {}", e)))?;
            build_ms += build_start.elapsed().as_millis() as u64;
            // Restore workspace source files immediately after compilation finishes.
            drop(guard);

            if build.status.success() {
                build_ok = true;
                break;
            }
            let stderr = String::from_utf8_lossy(&build.stderr).to_string();
            let stdout = String::from_utf8_lossy(&build.stdout).to_string();
            last_build_err = format!("{} {}", stdout.trim(), stderr.trim());
            if round == 2 {
                break;
            }
            let err_locs = parse_cs_error_locations(&last_build_err);
            let mut newly_pruned = 0usize;
            for site in &cs_sites {
                let norm_site = site.file_path.replace('\\', "/");
                if err_locs.iter().any(|(ep, el)| {
                    (ep.ends_with(&norm_site) || norm_site.ends_with(ep.as_str()))
                        && el.abs_diff(site.line) <= 5
                }) && pruned_this_proj.insert(site.site_id)
                {
                    pruned_ever.insert(site.site_id);
                    newly_pruned += 1;
                }
            }
            if newly_pruned == 0 {
                break;
            }
        }
        if !build_ok {
            diagnostics.push(format!(
                "cs_proj_build_failed={}: {}",
                proj_name, last_build_err
            ));
            continue;
        }
        any_build_succeeded = true;
        for sid in &injected_site_ids {
            if let Some(a) = accum_by_site.get_mut(sid) {
                a.compiled_in_any_executed_proj = true;
            }
        }
        // Also mark sites owned by projects referenced by this test project as compiled (even if 0 sites injected).
        for site in &plan.sites {
            if !pruned_this_proj.contains(&site.site_id) {
                if let Some(Some(owner)) = site_owner_proj.get(&site.site_id) {
                    if trans_refs.contains(owner) {
                        if let Some(a) = accum_by_site.get_mut(&site.site_id) {
                            a.compiled_in_any_executed_proj = true;
                        }
                    }
                }
            }
        }

        let Some(target) = resolve_target_path(root, proj, &csproj_text) else {
            diagnostics.push(format!("cs_proj_no_target={}", proj_name));
            continue;
        };
        let direct_cfg = build_direct_config(root, &csproj_text, &target);
        let via_dotnet = direct_cfg.dll.is_file();
        let worker_target = if via_dotnet {
            direct_cfg.dll.clone()
        } else {
            target.clone()
        };

        let hit_dir = std::env::temp_dir().join(format!(
            "ta_cs_hits_{}_{}",
            std::process::id(),
            proj_idx
        ));
        let _ = fs::create_dir_all(&hit_dir);
        let one_shot = assembly_kind == CsharpAssemblyKind::StatefulOrUi;
        let mut warm_pool: Option<WorkerPool> = if !one_shot {
            let mut pool = WorkerPool::new(worker_target, via_dotnet, hit_dir.clone(), false);
            if pool.start(2).is_ok() {
                Some(pool)
            } else {
                None
            }
        } else {
            None
        };
        let direct_active = warm_pool.is_none();
        let class_mode = direct_active && direct_cfg.mode == RunnerMode::XunitStandalone;

        let (candidates, truncated) =
            collect_candidate_tests(plan, root, proj, &csproj_text, &direct_cfg, class_mode);
        if truncated {
            truncated_any_candidates = true;
        }
        let mut stage_a_cands: Vec<CsCandidate> = Vec::new();
        let mut stage_b_cands: Vec<CsCandidate> = Vec::new();
        for c in candidates {
            if c.in_stage_a {
                stage_a_cands.push(c);
            } else {
                stage_b_cands.push(c);
            }
        }
        if stage_a_cands.is_empty() && !stage_b_cands.is_empty() {
            stage_a_cands = std::mem::take(&mut stage_b_cands);
        }

        let proj_runtime_start = Instant::now();
        let remaining_total = total_budget.saturating_sub(spent_runtime);
        // Cap baseline tracing at 60% of remaining budget, reserving 40% strictly for mutant probing.
        let proj_trace_deadline = proj_runtime_start + remaining_total.mul_f64(0.60);
        let proj_deadline = proj_runtime_start + remaining_total;
        let mut proj_traces: Vec<TestTraceRecord> = Vec::new();
        let mut class_scope_by_id: std::collections::HashMap<String, bool> =
            std::collections::HashMap::new();
        let mut survived_streak: u32 = 0;

        let run_baseline_cands = |cands: &[CsCandidate],
                                  warm_pool: &mut Option<WorkerPool>,
                                  proj_traces: &mut Vec<TestTraceRecord>,
                                  class_scope_by_id: &mut std::collections::HashMap<String, bool>,
                                  trace_ms: &mut u64,
                                  trace_budget_hit: &mut bool|
         -> Result<(), ToolError> {
            let t0 = Instant::now();
            for cand in cands {
                let test_id = &cand.id;
                class_scope_by_id.insert(test_id.clone(), cand.is_class_scope);
                let remaining = proj_trace_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    *trace_budget_hit = true;
                    break;
                }
                let timeout = remaining.min(Duration::from_secs(if cand.is_class_scope {
                    25
                } else {
                    10
                }));
                let job = if let Some(pool) = warm_pool.as_mut() {
                    match pool.checkout() {
                        Ok(mut w) => {
                            let job = w.run_job(test_id, 0, timeout);
                            if job.timed_out || !job.alive {
                                pool.discard(w)?;
                            } else if one_shot {
                                pool.retire_one_shot(w)?;
                            } else {
                                pool.checkin(w);
                            }
                            job
                        }
                        Err(_) => WorkerJob::failure(false, 0),
                    }
                } else {
                    let hf = hit_dir.join(format!("direct_base_{}.bin", proj_traces.len()));
                    let d = run_direct(
                        &direct_cfg,
                        test_id,
                        cand.is_class_scope,
                        0,
                        Some(&hf),
                        timeout,
                    );
                    let _ = fs::remove_file(&hf);
                    let prod_hits = d.reached_site_ids.len() as u32;
                    WorkerJob {
                        ok: d.ok,
                        raw: d.raw,
                        reached_site_ids: d.reached_site_ids,
                        prod_frames_hit: if d.ok { prod_hits.max(1) } else { prod_hits },
                        assertions_executed: if d.ok { 1 } else { 0 },
                        elapsed_ms: d.elapsed_ms,
                        timed_out: matches!(d.raw, RawProbeOutcome::TimedOut),
                        alive: true,
                    }
                };
                proj_traces.push(TestTraceRecord {
                    test_id: test_id.clone(),
                    file_path: cand.file_path.clone(),
                    was_skipped: false,
                    passed: job.ok,
                    baseline_ms: job.elapsed_ms,
                    reached_site_ids: job.reached_site_ids,
                    prod_frames_hit: job.prod_frames_hit,
                    assertions_executed: job.assertions_executed,
                    traced_error_branches: 0,
                    traced_negative_return_branches: 0,
                    has_static_sut_ref: test_has_static_sut_ref(root, plan, &cand.class_fqn),
                });
            }
            *trace_ms += t0.elapsed().as_millis() as u64;
            Ok(())
        };

        let probe_new_traces = |start_trace_idx: usize,
                                    warm_pool: &mut Option<WorkerPool>,
                                    proj_traces: &[TestTraceRecord],
                                    class_scope_by_id: &std::collections::HashMap<String, bool>,
                                    accum_by_site: &mut std::collections::HashMap<u32, CsSiteAccum>,
                                    survived_streak: &mut u32,
                                    probe_ms: &mut u64,
                                    diagnostics: &mut Vec<String>|
         -> Result<(), ToolError> {
            let p0 = Instant::now();
            for site in &plan.sites {
                if !injected_site_ids.contains(&site.site_id) {
                    continue;
                }
                let Some(accum) = accum_by_site.get_mut(&site.site_id) else {
                    continue;
                };
                if accum.killed.is_some() {
                    continue;
                }
                let new_reached: Vec<String> = proj_traces[start_trace_idx..]
                    .iter()
                    .filter(|t| t.passed && t.reached_site_ids.contains(&site.site_id))
                    .map(|t| t.test_id.clone())
                    .filter(|tid| !accum.reached_tests.contains(tid))
                    .collect();
                if new_reached.is_empty() {
                    continue;
                }
                if !is_ui_proj {
                    accum.reached_by_direct_unit_proj = true;
                }
                let site_start = Instant::now();
                for test_id in &new_reached {
                    accum.reached_tests.push(test_id.clone());
                }
                for test_id in &new_reached {
                    let remaining = proj_deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        accum.probe_budget_hit = true;
                        diagnostics.push(format!(
                            "gate_budget_exceeded: site={} test={}",
                            site.site_id, test_id
                        ));
                        break;
                    }
                    let is_cls = class_scope_by_id.get(test_id).copied().unwrap_or(false);
                    let timeout = remaining.min(Duration::from_secs(if is_cls { 25 } else { 10 }));
                    let elapsed_probe;
                    let raw_outcome;
                    if let Some(pool) = warm_pool.as_mut() {
                        let mut w = pool.checkout()?;
                        let mut job = w.run_job(test_id, site.site_id, timeout);
                        let mut worker_alive = job.alive && !job.timed_out;
                        if assembly_kind == CsharpAssemblyKind::StatelessUnit && worker_alive {
                            if matches!(job.raw, RawProbeOutcome::Passed) {
                                *survived_streak += 1;
                            } else {
                                *survived_streak = 0;
                            }
                            if canary_required(job.raw, *survived_streak) {
                                let canary = w.run_job(test_id, 0, timeout);
                                *survived_streak = 0;
                                match classify_canary_result(
                                    canary.raw == RawProbeOutcome::Passed
                                        && canary.alive
                                        && !canary.timed_out,
                                ) {
                                    CanaryOutcome::Clean => {
                                        if canary.timed_out || !canary.alive {
                                            pool.discard(w)?;
                                        } else if one_shot {
                                            pool.retire_one_shot(w)?;
                                        } else {
                                            pool.checkin(w);
                                        }
                                    }
                                    CanaryOutcome::Poisoned => {
                                        diagnostics.push(canary_diagnostic(test_id, w.id));
                                        pool.discard(w)?;
                                        let mut fresh = pool.checkout()?;
                                        let rerun = fresh.run_job(test_id, site.site_id, timeout);
                                        if rerun.timed_out || !rerun.alive {
                                            pool.discard(fresh)?;
                                        } else if one_shot {
                                            pool.retire_one_shot(fresh)?;
                                        } else {
                                            pool.checkin(fresh);
                                        }
                                        job = rerun;
                                        worker_alive = job.alive && !job.timed_out;
                                    }
                                }
                            } else if one_shot {
                                pool.retire_one_shot(w)?;
                            } else {
                                pool.checkin(w);
                            }
                        } else if one_shot {
                            pool.retire_one_shot(w)?;
                        } else if !worker_alive {
                            pool.discard(w)?;
                        } else {
                            pool.checkin(w);
                        }
                        if !worker_alive && matches!(job.raw, RawProbeOutcome::OtherCrash) {
                            diagnostics.push(format!("worker_lost: test={}", test_id));
                        }
                        elapsed_probe = job.elapsed_ms;
                        raw_outcome = job.raw;
                    } else {
                        let d = run_direct(&direct_cfg, test_id, is_cls, site.site_id, None, timeout);
                        elapsed_probe = d.elapsed_ms;
                        raw_outcome = d.raw;
                    }
                    let outcome: CellOutcome = classify_raw_outcome(site.role, raw_outcome);
                    accum.probes.push(ProbeRecord {
                        test_id: test_id.clone(),
                        outcome,
                        elapsed_ms: elapsed_probe,
                    });
                    if matches!(outcome, CellOutcome::AssertKill { .. }) {
                        accum.killed = Some((test_id.clone(), accum.probes.len() as u32));
                        break;
                    }
                }
                accum.elapsed_ms += site_start.elapsed().as_millis() as u64;
            }
            *probe_ms += p0.elapsed().as_millis() as u64;
            Ok(())
        };

        // Stage A: trace + immediately probe reached open sites.
        run_baseline_cands(
            &stage_a_cands,
            &mut warm_pool,
            &mut proj_traces,
            &mut class_scope_by_id,
            &mut trace_ms,
            &mut trace_budget_hit,
        )?;
        probe_new_traces(
            0,
            &mut warm_pool,
            &proj_traces,
            &class_scope_by_id,
            &mut accum_by_site,
            &mut survived_streak,
            &mut probe_ms,
            &mut diagnostics,
        )?;

        // Stage B: only if open sites remain in this project and trace budget ceiling allows.
        let still_open_in_proj = injected_site_ids.iter().any(|sid| {
            accum_by_site
                .get(sid)
                .map(|a| a.killed.is_none())
                .unwrap_or(false)
        });
        if still_open_in_proj && !stage_b_cands.is_empty() {
            if Instant::now() >= proj_trace_deadline {
                trace_budget_hit = true;
            } else {
                let b_start_idx = proj_traces.len();
                run_baseline_cands(
                    &stage_b_cands,
                    &mut warm_pool,
                    &mut proj_traces,
                    &mut class_scope_by_id,
                    &mut trace_ms,
                    &mut trace_budget_hit,
                )?;
                probe_new_traces(
                    b_start_idx,
                    &mut warm_pool,
                    &proj_traces,
                    &class_scope_by_id,
                    &mut accum_by_site,
                    &mut survived_streak,
                    &mut probe_ms,
                    &mut diagnostics,
                )?;
            }
        }

        spent_runtime += proj_runtime_start.elapsed();

        if let Some(pool) = warm_pool {
            for w in pool.workers {
                w.kill();
            }
        }
        let _ = fs::remove_dir_all(&hit_dir);

        if !proj_traces.is_empty() {
            any_baseline_ran = true;
            if proj_traces.iter().any(|t| t.passed) {
                any_baseline_passed = true;
            }
        }
        let failed_baseline = proj_traces.iter().filter(|t| !t.passed).count();
        diagnostics.push(format!(
            "cs_proj={} stage_a={} stage_b={} hits={}",
            proj_name,
            stage_a_cands.len(),
            stage_b_cands.len(),
            proj_traces
                .iter()
                .filter(|t| !t.reached_site_ids.is_empty())
                .count()
        ));
        if direct_active {
            diagnostics.push(if one_shot {
                "stateful_ui_direct_xunit_isolated".to_string()
            } else {
                "warm_ipc_unavailable_fallback_direct".to_string()
            });
        }
        if failed_baseline > 0 {
            diagnostics.push(format!(
                "baseline_partial_failures: {}/{} targets failed ({})",
                failed_baseline,
                proj_traces.len(),
                proj_name
            ));
        }
        all_traces.extend(proj_traces);
    }

    if !any_build_succeeded {
        return Ok(LanguageGateOutput {
            language: plan.language.clone(),
            site_results: plan
                .sites
                .iter()
                .map(|site| SiteGateResult {
                    site: site.clone(),
                    verdict: DiffSiteVerdict::VerificationInconclusive {
                        reason: InconclusiveReason::SchemataCompileFailed,
                    },
                    reached_tests: Vec::new(),
                    probes: Vec::new(),
                    elapsed_ms: 0,
                })
                .collect(),
            test_traces: all_traces,
            build_ms,
            trace_ms,
            probe_ms,
            diagnostics: {
                diagnostics.push(format!("schemata_compile_failed: {}", last_build_err));
                diagnostics
            },
        });
    }

    if any_baseline_ran && !any_baseline_passed {
        return Ok(LanguageGateOutput {
            language: plan.language.clone(),
            site_results: plan
                .sites
                .iter()
                .map(|site| SiteGateResult {
                    site: site.clone(),
                    verdict: DiffSiteVerdict::VerificationInconclusive {
                        reason: InconclusiveReason::BaselineTestFailed,
                    },
                    reached_tests: Vec::new(),
                    probes: Vec::new(),
                    elapsed_ms: 0,
                })
                .collect(),
            test_traces: all_traces,
            build_ms,
            trace_ms,
            probe_ms,
            diagnostics,
        });
    }

    if trace_budget_hit {
        diagnostics.push(format!(
            "gate_budget_exceeded: csharp trace budget {}ms exhausted",
            plan.gate_budget_ms
        ));
    }

    // Build effective cone helper for skipped test assemblies and unreferenced production projects.
    let mut extra_skipped: Vec<String> = skipped_cap_projs;
    for bp in &budget_skipped_projs {
        if let Some(n) = bp.file_name().and_then(|s| s.to_str()) {
            extra_skipped.push(n.to_string());
        }
    }
    if truncated_any_candidates {
        extra_skipped.push("truncated_cs_cone_classes".to_string());
    }
    extra_skipped.sort();
    extra_skipped.dedup();

    let effective_cone = match &plan.cone {
        crate::verdict::ConeCompleteness::Complete if extra_skipped.is_empty() => {
            crate::verdict::ConeCompleteness::Complete
        }
        crate::verdict::ConeCompleteness::Complete => crate::verdict::ConeCompleteness::Partial {
            skipped_targets: extra_skipped.clone(),
        },
        crate::verdict::ConeCompleteness::Partial { skipped_targets } => {
            let mut merged = skipped_targets.clone();
            for s in &extra_skipped {
                if !merged.contains(s) {
                    merged.push(s.clone());
                }
            }
            crate::verdict::ConeCompleteness::Partial {
                skipped_targets: merged,
            }
        }
    };

    let mut site_results: Vec<SiteGateResult> = Vec::new();
    for site in &plan.sites {
        let accum = accum_by_site
            .remove(&site.site_id)
            .unwrap_or_else(CsSiteAccum::new);
        let verdict = if let Some((killer_test, probes_run)) = accum.killed {
            DiffSiteVerdict::Killed {
                killer_test,
                probes_run,
            }
        } else if !accum.compiled_in_any_executed_proj && pruned_ever.contains(&site.site_id) {
            DiffSiteVerdict::VerificationInconclusive {
                reason: InconclusiveReason::SchemataCompileFailed,
            }
        } else if accum.reached_tests.is_empty() {
            if trace_budget_hit || !budget_skipped_projs.is_empty() {
                DiffSiteVerdict::VerificationInconclusive {
                    reason: InconclusiveReason::GateBudgetExceeded,
                }
            } else if !accum.compiled_in_any_executed_proj {
                let owner_label = site_owner_proj
                    .get(&site.site_id)
                    .and_then(|o| o.as_ref())
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .map(|n| format!("unreferenced_project:{}", n))
                    .unwrap_or_else(|| "unreferenced_cs_project".to_string());
                DiffSiteVerdict::UncoveredOutsideScope {
                    skipped_targets: vec![owner_label],
                }
            } else {
                rollup_site_verdict(site.role, 0, &[], &effective_cone)
            }
        } else if accum.probe_budget_hit && accum.probes.is_empty() {
            DiffSiteVerdict::VerificationInconclusive {
                reason: InconclusiveReason::GateBudgetExceeded,
            }
        } else {
            let mut v = rollup_site_verdict(
                site.role,
                accum.reached_tests.len() as u32,
                &accum.probes,
                &effective_cone,
            );
            // Priority 2 incidental-reach guard: if reached only by an indirect UI assembly and a
            // closer non-UI unit test project referencing this site's project was skipped, downgrade.
            if matches!(v, DiffSiteVerdict::PseudoTestedSurvived { .. })
                && !accum.reached_by_direct_unit_proj
            {
                if let Some(Some(owner)) = site_owner_proj.get(&site.site_id) {
                    let budget_skipped_unit = budget_skipped_projs.iter().any(|bp| {
                        let norm_bp = normalize_lexical(bp);
                        let is_ui = proj_texts
                            .iter()
                            .find(|(_, np, _, _, _)| np == &norm_bp)
                            .map(|(_, _, _, _, ui)| *ui)
                            .unwrap_or(false);
                        !is_ui && csproj_transitive_refs(&norm_bp, &refs_map).contains(owner)
                    });
                    if budget_skipped_unit {
                        v = DiffSiteVerdict::VerificationInconclusive {
                            reason: InconclusiveReason::GateBudgetExceeded,
                        };
                    } else if !extra_skipped.is_empty() {
                        v = DiffSiteVerdict::UncoveredOutsideScope {
                            skipped_targets: extra_skipped.clone(),
                        };
                    }
                }
            }
            v
        };
        site_results.push(SiteGateResult {
            site: site.clone(),
            verdict,
            reached_tests: accum.reached_tests,
            probes: accum.probes,
            elapsed_ms: accum.elapsed_ms,
        });
    }

    Ok(LanguageGateOutput {
        language: plan.language.clone(),
        site_results,
        test_traces: all_traces,
        build_ms,
        trace_ms,
        probe_ms,
        diagnostics,
    })
}
