#![warn(clippy::all)]
//! Milestone 4.1: Scoped workspace dependency cone analyzer and sibling-inclusive baseline trace planner.

use crate::diff_hunks::{is_runnable_test_file, is_test_path, language_for_path, DiffSelectionResult};
use crate::rules::ToolError;
use crate::verdict::{ConeCompleteness, LanguageGatePlan, SelectedDiffSite};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConeConfig {
    pub max_test_targets: usize,
    pub exclude_e2e: bool,
    pub language_filter: Option<String>,
    pub gate_budget_ms: u64,
}

impl Default for ConeConfig {
    fn default() -> Self {
        Self {
            max_test_targets: 64,
            exclude_e2e: false,
            language_filter: None,
            gate_budget_ms: 60_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConeAnalysis {
    pub language_plans: Vec<LanguageGatePlan>,
    pub trace_test_files: BTreeSet<String>,
    pub completeness_by_language: BTreeMap<String, ConeCompleteness>,
    pub newly_added_unreferenced_symbols: BTreeSet<(String, String)>,
}

fn add_edge(deps: &mut BTreeMap<String, BTreeSet<String>>, from: &str, to: &str) {
    if from == to {
        return;
    }
    deps.entry(from.to_string())
        .or_default()
        .insert(to.to_string());
}

fn normalize_rel(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for comp in Path::new(path).components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                parts.pop();
            }
            Component::Normal(s) => parts.push(s.to_str().unwrap_or("")),
            _ => {}
        }
    }
    parts.join("/")
}

fn resolve_relative(from_file: &str, spec: &str, all: &BTreeSet<String>) -> Option<String> {
    let dir = Path::new(from_file).parent().unwrap_or_else(|| Path::new(""));
    let joined = normalize_rel(&dir.join(spec).to_string_lossy());
    let candidates = [
        joined.clone(),
        format!("{joined}.ts"),
        format!("{joined}.tsx"),
        format!("{joined}.js"),
        format!("{joined}.jsx"),
        format!("{joined}.mjs"),
        format!("{joined}.cjs"),
        format!("{joined}/index.ts"),
        format!("{joined}/index.tsx"),
        format!("{joined}/index.js"),
        format!("{joined}.py"),
        format!("{joined}/__init__.py"),
    ];
    for c in candidates {
        if all.contains(&c) {
            return Some(c);
        }
    }
    if all.contains(&joined) {
        Some(joined)
    } else {
        None
    }
}

fn parse_rust_deps(
    root: &Path,
    files: &BTreeSet<String>,
    texts: &BTreeMap<String, String>,
    deps: &mut BTreeMap<String, BTreeSet<String>>,
) {
    let rs_files: Vec<&String> = files.iter().filter(|p| p.ends_with(".rs")).collect();
    // Module index: module path -> file.
    let mut module_index: BTreeMap<String, String> = BTreeMap::new();
    for p in &rs_files {
        let mut stem = p.trim_end_matches(".rs").to_string();
        if let Some(rest) = stem.strip_prefix("src/") {
            stem = rest.to_string();
        }
        if let Some(rest) = stem.strip_suffix("/mod") {
            stem = rest.to_string();
        }
        let modname = stem.replace('/', "::");
        module_index.entry(modname).or_insert_with(|| (*p).clone());
        if let Some(last) = stem.rsplit('/').next() {
            module_index
                .entry(last.to_string())
                .or_insert_with(|| (*p).clone());
        }
    }

    for p in &rs_files {
        let Some(src) = texts.get(*p) else { continue };
        for line in src.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("mod ") {
                let name = rest
                    .trim_end_matches(';')
                    .trim_end_matches('{')
                    .trim();
                if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                    let dir = Path::new(p.as_str()).parent().unwrap_or_else(|| Path::new(""));
                    for cand in [
                        format!("{}/mod.rs", joined_str(dir, name)),
                        format!("{}/mod.rs", normalize_rel(&format!("{}/{}", dir.display(), name))),
                        format!("{}.rs", normalize_rel(&format!("{}/{}", dir.display(), name))),
                    ] {
                        if files.contains(&cand) {
                            add_edge(deps, p, &cand);
                            break;
                        }
                    }
                }
            }
            if let Some(use_rest) = t.strip_prefix("use ") {
                let use_rest = use_rest.trim_end_matches(';').trim();
                let path_part = use_rest
                    .split_once('{')
                    .map(|(a, _)| a.trim_end_matches(':').trim())
                    .unwrap_or(use_rest);
                let path_part = path_part.split_once(" as ").map(|(a, _)| a.trim()).unwrap_or(path_part);
                let mut segments: Vec<&str> = path_part.split("::").map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
                if !segments.is_empty() && matches!(segments[0], "crate" | "self" | "super") {
                    let is_super = segments[0] == "super";
                    let is_self = segments[0] == "self";
                    segments.remove(0);
                    if is_self || is_super {
                        let dir = Path::new(p.as_str()).parent().unwrap_or_else(|| Path::new(""));
                        let mut prefix: Vec<String> = dir
                            .components()
                            .filter_map(|c| c.as_os_str().to_str().map(|s| s.to_string()))
                            .collect();
                        if prefix.first().map(|s| s == "src").unwrap_or(false) {
                            prefix.remove(0);
                        }
                        if is_super {
                            prefix.pop();
                        }
                        for seg in &segments {
                            prefix.push((*seg).to_string());
                        }
                        let joined = prefix.join("::");
                        for end in (1..=prefix.len()).rev() {
                            let cand = prefix[..end].join("::");
                            if let Some(f) = module_index.get(&cand) {
                                add_edge(deps, p, f);
                                break;
                            }
                        }
                        let _ = joined;
                    } else {
                        for end in (1..=segments.len()).rev() {
                            let cand = segments[..end].join("::");
                            if let Some(f) = module_index.get(&cand) {
                                add_edge(deps, p, f);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    // Cargo.toml path dependency edges.
    let mut tomls: Vec<String> = files
        .iter()
        .filter(|p| p.ends_with("Cargo.toml") || **p == "Cargo.toml")
        .cloned()
        .collect();
    if files.contains("Cargo.toml") && !tomls.iter().any(|p| p == "Cargo.toml") {
        tomls.push("Cargo.toml".to_string());
    }
    if let Ok(x) = fs::read_to_string(root.join("Cargo.toml")) {
        let _ = x;
    }
    let mut pkg_dirs: Vec<(String, Vec<String>)> = Vec::new();
    for (f, src) in texts {
        if f == "Cargo.toml" || f.ends_with("/Cargo.toml") {
            let pkg_dir = Path::new(f.as_str()).parent().unwrap_or_else(|| Path::new("")).to_string_lossy().to_string();
            let pkg_dir = pkg_dir.trim_matches('/').to_string();
            let mut dep_paths: Vec<String> = Vec::new();
            let mut in_dep_section = false;
            for line in src.lines() {
                let t = line.trim();
                if t.starts_with('[') {
                    in_dep_section = t.contains("dependencies") || t.contains("workspace");
                    continue;
                }
                if in_dep_section && t.contains("path") {
                    if let Some(eq) = t.find('=') {
                        let val = t[eq + 1..].trim().trim_matches('"');
                        if !val.is_empty() {
                            dep_paths.push(val.to_string());
                        }
                    }
                }
            }
            let rs_in_pkg: Vec<String> = rs_files
                .iter()
                .filter(|p| {
                    pkg_dir.is_empty() && !p.contains('/')
                        || !pkg_dir.is_empty() && (p.starts_with(&format!("{pkg_dir}/")) || p.starts_with("src/"))
                })
                .map(|s| (*s).clone())
                .collect();
            let pkg_hub = format!("__rs_pkg__:{pkg_dir}");
            for from in &rs_in_pkg {
                add_edge(deps, from, &pkg_hub);
            }
            for dp in dep_paths {
                let target_dir = if pkg_dir.is_empty() {
                    normalize_rel(&dp)
                } else {
                    normalize_rel(&format!("{pkg_dir}/{dp}"))
                };
                let target_hub = format!("__rs_pkg__:{target_dir}");
                add_edge(deps, &pkg_hub, &target_hub);
                let target_rs: Vec<String> = rs_files
                    .iter()
                    .filter(|p| p.starts_with(&format!("{target_dir}/")) || target_dir.is_empty())
                    .map(|s| (*s).clone())
                    .collect();
                for to in &target_rs {
                    add_edge(deps, &target_hub, to);
                }
            }
            pkg_dirs.push((pkg_dir, Vec::new()));
        }
    }
    let _ = pkg_dirs;
}

fn joined_str(dir: &Path, name: &str) -> String {
    let p = dir.join(name);
    normalize_rel(&p.to_string_lossy())
}

fn parse_csharp_deps(
    files: &BTreeSet<String>,
    texts: &BTreeMap<String, String>,
    deps: &mut BTreeMap<String, BTreeSet<String>>,
) {
    let cs_files: Vec<&String> = files.iter().filter(|p| p.ends_with(".cs")).collect();
    let project_files = |proj_dir: &str| -> Vec<String> {
        cs_files
            .iter()
            .filter(|p| {
                (proj_dir.is_empty() || p.starts_with(&format!("{proj_dir}/")))
                    && !p.contains("/bin/")
                    && !p.contains("/obj/")
            })
            .map(|s| (*s).clone())
            .collect()
    };
    let prop_re =
        regex::Regex::new(r"<([A-Za-z_][A-Za-z0-9_]*)>([^<\r\n]+)</([A-Za-z_][A-Za-z0-9_]*)>")
            .unwrap();
    for (f, src) in texts {
        if !f.ends_with(".csproj") {
            continue;
        }
        let proj_dir = Path::new(f.as_str())
            .parent()
            .unwrap_or_else(|| Path::new(""))
            .to_string_lossy()
            .replace('\\', "/");
        let proj_dir = proj_dir.trim_matches('/').to_string();
        let mut props: BTreeMap<String, String> = BTreeMap::new();
        props.insert(
            "MSBuildThisFileDirectory".to_string(),
            if proj_dir.is_empty() {
                String::new()
            } else {
                format!("{proj_dir}/")
            },
        );
        props.insert("MSBuildProjectDirectory".to_string(), proj_dir.clone());
        for cap in prop_re.captures_iter(src) {
            if cap[1] == cap[3] {
                let mut val = cap[2].trim().replace('\\', "/");
                for (k, v) in &props {
                    val = val.replace(&format!("$({k})"), v);
                }
                props.insert(cap[1].to_string(), val);
            }
        }
        let expand = |raw: &str| -> String {
            let mut s = raw.trim().replace('\\', "/");
            for _ in 0..4 {
                let mut changed = false;
                for (k, v) in &props {
                    let pat = format!("$({k})");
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
        };
        let this_files = project_files(&proj_dir);
        let mut search = 0;
        let mut refs: Vec<String> = Vec::new();
        while let Some(rel) = src[search..].find("<ProjectReference") {
            let start = search + rel;
            let end = src[start..].find('>').map(|x| start + x).unwrap_or(src.len());
            let tag = &src[start..end];
            if let Some(inc) = attr_value(tag, "Include") {
                let inc_norm = expand(&inc);
                let dir = Path::new(&inc_norm)
                    .parent()
                    .unwrap_or_else(|| Path::new(""))
                    .to_string_lossy()
                    .to_string();
                let target_dir = if proj_dir.is_empty() {
                    normalize_rel(&dir)
                } else {
                    normalize_rel(&format!("{proj_dir}/{dir}"))
                };
                refs.push(target_dir);
            }
            search = end.max(start + 1);
        }
        let proj_hub = format!("__cs_proj__:{proj_dir}");
        for f_in in &this_files {
            add_edge(deps, f_in, &proj_hub);
            add_edge(deps, &proj_hub, f_in);
        }
        for td in refs {
            let target_hub = format!("__cs_proj__:{td}");
            add_edge(deps, &proj_hub, &target_hub);
            for to in project_files(&td) {
                add_edge(deps, &target_hub, &to);
            }
        }
        // <Compile Include="..." /> linked files and wildcard globs.
        let mut search = 0;
        while let Some(rel) = src[search..].find("<Compile") {
            let start = search + rel;
            let end = src[start..].find('>').map(|x| start + x).unwrap_or(src.len());
            let tag = &src[start..end];
            if let Some(inc) = attr_value(tag, "Include") {
                for part in inc.split(';') {
                    let expanded = expand(part);
                    if expanded.is_empty() || expanded.contains("$(") {
                        continue;
                    }
                    if let Some(star) = expanded.find('*') {
                        let prefix_raw = expanded[..star].trim_end_matches('/');
                        let dir_prefix = if proj_dir.is_empty()
                            || prefix_raw.starts_with(&format!("{proj_dir}/"))
                        {
                            normalize_rel(prefix_raw)
                        } else {
                            normalize_rel(&format!("{proj_dir}/{prefix_raw}"))
                        };
                        if !dir_prefix.is_empty() {
                            for linked in project_files(&dir_prefix) {
                                add_edge(deps, &proj_hub, &linked);
                                add_edge(deps, &linked, &proj_hub);
                            }
                        }
                    } else {
                        let rel_path = if proj_dir.is_empty()
                            || expanded.starts_with(&format!("{proj_dir}/"))
                        {
                            normalize_rel(&expanded)
                        } else {
                            normalize_rel(&format!("{proj_dir}/{expanded}"))
                        };
                        if files.contains(&rel_path) {
                            add_edge(deps, &proj_hub, &rel_path);
                            add_edge(deps, &rel_path, &proj_hub);
                        }
                    }
                }
            }
            search = end.max(start + 1);
        }
    }
}

fn attr_value(tag: &str, key: &str) -> Option<String> {
    let idx = tag.find(&format!("{key}="))?;
    let rest = &tag[idx + key.len() + 1..];
    let rest = rest.trim_start();
    let quote = rest.chars().next()?;
    if quote == '"' || quote == '\'' {
        let inner = &rest[1..];
        let end = inner.find(quote)?;
        Some(inner[..end].to_string())
    } else {
        None
    }
}

fn parse_python_deps(
    files: &BTreeSet<String>,
    texts: &BTreeMap<String, String>,
    deps: &mut BTreeMap<String, BTreeSet<String>>,
) {
    let py_files: Vec<&String> = files.iter().filter(|p| p.ends_with(".py")).collect();
    let mut module_index: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut stem_counts: BTreeMap<String, usize> = BTreeMap::new();
    for p in &py_files {
        let no_ext = p.trim_end_matches(".py");
        if no_ext.ends_with("/__init__") || no_ext == "__init__" {
            continue;
        }
        let parts: Vec<&str> = no_ext.split('/').collect();
        // Index every dotted suffix of length >= 2 (supports monorepo subproject roots like
        // `subproj/backend/app/services/foo.py` imported as `app.services.foo` or `services.foo`).
        for start in 0..parts.len() {
            let suffix = parts[start..].join(".");
            if parts.len() - start >= 2 {
                module_index.entry(suffix).or_default().insert((*p).clone());
            }
        }
        if let Some(&stem) = parts.last() {
            *stem_counts.entry(stem.to_string()).or_insert(0) += 1;
        }
    }
    // Only index bare 1-segment module stems when unique across the repo and non-generic.
    const GENERIC_STEMS: &[&str] = &[
        "app", "src", "api", "main", "utils", "helpers", "models", "schemas", "config",
        "settings", "types", "common", "core", "client", "server", "routes", "views",
        "service", "services", "conftest", "tests", "test", "cli", "db", "store",
    ];
    for p in &py_files {
        let no_ext = p.trim_end_matches(".py");
        if no_ext.ends_with("/__init__") || no_ext == "__init__" {
            continue;
        }
        if let Some(stem) = no_ext.rsplit('/').next() {
            if !stem.is_empty()
                && !GENERIC_STEMS.contains(&stem)
                && stem_counts.get(stem).copied().unwrap_or(0) == 1
            {
                module_index
                    .entry(stem.to_string())
                    .or_default()
                    .insert((*p).clone());
            }
        }
    }
    let resolve_module = |name: &str| -> Vec<String> {
        if name.is_empty() {
            return Vec::new();
        }
        module_index
            .get(name)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default()
    };
    for p in &py_files {
        let Some(src) = texts.get(*p) else { continue };
        let dir_parts: Vec<String> = Path::new(p.as_str())
            .parent()
            .map(|d| {
                d.components()
                    .filter_map(|c| c.as_os_str().to_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        for line in src.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("from ") {
                let Some((mod_part, names_part)) = rest.split_once(" import ") else { continue };
                let mod_part = mod_part.trim();
                let names_part = names_part.trim().trim_start_matches('(').trim_end_matches(')');
                let mut base = mod_part.to_string();
                let mut dots = 0usize;
                while base.starts_with('.') {
                    dots += 1;
                    base = base[1..].to_string();
                }
                if dots > 0 {
                    let mut pkg = dir_parts.clone();
                    for _ in 1..dots {
                        pkg.pop();
                    }
                    if !base.is_empty() {
                        pkg.push(base.clone());
                    }
                    base = pkg.join(".");
                }
                for target in resolve_module(&base) {
                    add_edge(deps, p, &target);
                }
                for name in names_part.split(',') {
                    let name = name.split_whitespace().next().unwrap_or("");
                    if name.is_empty() || name == "*" {
                        continue;
                    }
                    let qualified = if base.is_empty() {
                        name.to_string()
                    } else {
                        format!("{base}.{name}")
                    };
                    for target in resolve_module(&qualified) {
                        add_edge(deps, p, &target);
                    }
                }
            } else if let Some(rest) = t.strip_prefix("import ") {
                for part in rest.split(',') {
                    let modname = part.split_whitespace().next().unwrap_or("");
                    if modname.is_empty() {
                        continue;
                    }
                    for target in resolve_module(modname) {
                        add_edge(deps, p, &target);
                    }
                }
            }
        }
    }
}

fn parse_ts_deps(
    root: &Path,
    files: &BTreeSet<String>,
    texts: &BTreeMap<String, String>,
    deps: &mut BTreeMap<String, BTreeSet<String>>,
) {
    let ts_files: Vec<&String> = files
        .iter()
        .filter(|p| {
            let l = p.to_lowercase();
            (l.ends_with(".ts") || l.ends_with(".tsx") || l.ends_with(".js") || l.ends_with(".jsx"))
                && !l.ends_with(".d.ts")
        })
        .collect();
    let all_set: BTreeSet<String> = files.iter().cloned().collect();

    // Collect tsconfig path mappings and references.
    let mut path_mappings: Vec<(String, String)> = Vec::new();
    let mut base_url = String::new();
    let mut ref_project_dirs: Vec<String> = Vec::new();
    let base_url_re = regex::Regex::new(r#""baseUrl"\s*:\s*"([^"]+)""#).unwrap();
    let paths_re = regex::Regex::new(r#""([^"]+)"\s*:\s*\[\s*"([^"]+)""#).unwrap();
    let refs_re = regex::Regex::new(r#""references"\s*:\s*\[([^\]]*)\]"#).unwrap();
    let path_re = regex::Regex::new(r#""path"\s*:\s*"([^"]+)""#).unwrap();
    let _ = &ref_project_dirs;
    for (f, src) in texts {
        if !f.ends_with("tsconfig.json") {
            continue;
        }
        let base_dir = Path::new(f.as_str())
            .parent()
            .map(|d| d.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let base_dir = base_dir.trim_matches('/').to_string();
        if let Some(c) = base_url_re.captures(src) {
            base_url = normalize_rel(&format!("{base_dir}/{}", &c[1]));
        }
        for c in paths_re.captures_iter(src) {
            let k = c[1].to_string();
            let v = c[2].to_string();
            if k.contains('*') {
                let prefix = format!("{base_dir}/{}", v.replace('*', ""));
                path_mappings.push((k, normalize_rel(&prefix)));
            }
        }
        if let Some(c) = refs_re.captures(src) {
            let block = &c[1];
            for pc in path_re.captures_iter(block) {
                let dir = normalize_rel(&format!("{base_dir}/{}", &pc[1]));
                ref_project_dirs.push(dir);
            }
        }
    }
    let project_files = |dir: &str| -> Vec<String> {
        ts_files
            .iter()
            .filter(|p| dir.is_empty() || p.starts_with(&format!("{dir}/")))
            .map(|s| (*s).clone())
            .collect()
    };
    for (f, src) in texts {
        if !f.ends_with("tsconfig.json") {
            continue;
        }
        let base_dir = Path::new(f.as_str())
            .parent()
            .map(|d| d.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let base_dir = base_dir.trim_matches('/').to_string();
        if let Some(c) = refs_re.captures(src) {
            let block = &c[1];
            let this_hub = format!("__ts_proj__:{base_dir}");
            for from in project_files(&base_dir) {
                add_edge(deps, &from, &this_hub);
            }
            for pc in path_re.captures_iter(block) {
                let tdir = normalize_rel(&format!("{base_dir}/{}", &pc[1]));
                let target_hub = format!("__ts_proj__:{tdir}");
                add_edge(deps, &this_hub, &target_hub);
                for to in project_files(&tdir) {
                    add_edge(deps, &target_hub, &to);
                }
            }
        }
    }

    let spec_re = regex::Regex::new(r#"(?:from\s+|require\s*\(\s*|import\s*\(\s*)["']([^"']+)["']"#).unwrap();
    for p in &ts_files {
        let Some(src) = texts.get(*p) else { continue };
        for c in spec_re.captures_iter(src) {
            let spec = &c[1];
            if spec.starts_with("./") || spec.starts_with("../") {
                if let Some(t) = resolve_relative(p, spec, &all_set) {
                    add_edge(deps, p, &t);
                }
            } else {
                let mut resolved = false;
                for (pat, target_prefix) in &path_mappings {
                    if let Some(prefix) = pat.strip_suffix('*') {
                        if let Some(rest) = spec.strip_prefix(prefix) {
                            let cand = format!("{target_prefix}{rest}");
                            let joined = normalize_rel(&cand);
                            for ext in ["", ".ts", ".tsx", ".js", "/index.ts", "/index.tsx"] {
                                let c2 = format!("{joined}{ext}");
                                if all_set.contains(&c2) {
                                    add_edge(deps, p, &c2);
                                    resolved = true;
                                    break;
                                }
                            }
                        }
                    }
                    if resolved {
                        break;
                    }
                }
                if !resolved {
                    let base = if base_url.is_empty() {
                        spec.to_string()
                    } else {
                        format!("{base_url}/{spec}")
                    };
                    let joined = normalize_rel(&base);
                    for ext in ["", ".ts", ".tsx", ".js", "/index.ts", "/index.tsx"] {
                        let c2 = format!("{joined}{ext}");
                        if all_set.contains(&c2) {
                            add_edge(deps, p, &c2);
                            break;
                        }
                    }
                }
            }
        }
    }
    let _ = (root, ref_project_dirs);
}

fn count_word_occurrences(hay: &str, needle: &str) -> usize {
    if needle.is_empty() {
        return 0;
    }
    let bytes = hay.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut count = 0usize;
    let mut idx = 0usize;
    while let Some(rel) = hay[idx..].find(needle) {
        let pos = idx + rel;
        let before_ok = pos == 0 || !is_word(bytes[pos - 1]);
        let after = pos + needle.len();
        let after_ok = after >= bytes.len() || !is_word(bytes[after]);
        if before_ok && after_ok {
            count += 1;
        }
        idx = pos + needle.len();
    }
    count
}

fn is_e2e_target(path: &str) -> bool {
    let lower = path.to_lowercase();
    let segs: Vec<&str> = lower.split('/').collect();
    segs.iter().any(|s| *s == "e2e" || s.contains("e2e") || s.contains("endtoend"))
}

fn collect_new_symbols(
    root: &Path,
    selection: &DiffSelectionResult,
    texts: &BTreeMap<String, String>,
    delta_t_text: &str,
) -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    let repo_texts: Vec<(&String, &String)> = texts
        .iter()
        .filter(|(f, _)| !is_test_path(f) && language_for_path(f).is_some())
        .collect();
    let name_re = regex::Regex::new(
        r#"^(?:pub(?:\([^)]*\))?\s+)?(?:export\s+)?(?:async\s+)?(?:public\s+|private\s+|protected\s+|internal\s+|static\s+|virtual\s+|override\s+)*(?:fn|def|function|class|struct|enum|interface)\s+([A-Za-z_][A-Za-z0-9_]*)"#,
    ).unwrap();
    let cs_method_re = regex::Regex::new(
        r#"^(?:public|private|protected|internal)\s+(?:static\s+|async\s+|virtual\s+|override\s+)*[A-Za-z0-9_<>\[\],.?]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("#,
    ).unwrap();
    for (file_path, hunks) in &selection.partition.prod_hunks {
        let Ok(src) = fs::read_to_string(root.join(file_path)) else { continue };
        let lines: Vec<&str> = src.lines().collect();
        let mut names: BTreeSet<String> = BTreeSet::new();
        for &[a, b] in hunks {
            let start = a.max(1) as usize;
            let end = (b as usize).min(lines.len());
            for idx in start..=end {
                let line = lines.get(idx.saturating_sub(1)).copied().unwrap_or("").trim();
                if let Some(c) = name_re.captures(line) {
                    names.insert(c[1].to_string());
                } else if let Some(c) = cs_method_re.captures(line) {
                    names.insert(c[1].to_string());
                }
            }
        }
        for name in names {
            if delta_t_text.contains(&name) {
                continue;
            }
            let mut defs_seen = 0usize;
            let mut refs_outside = 0usize;
            for (f, t) in &repo_texts {
                let count = count_word_occurrences(t, &name);
                if count == 0 {
                    continue;
                }
                if f.as_str() == file_path.as_str() {
                    defs_seen += count;
                } else {
                    refs_outside += count;
                }
            }
            if refs_outside == 0 && defs_seen <= 1 {
                out.insert((file_path.clone(), name));
            }
        }
    }
    out
}

fn is_cone_relevant_file(path: &str, lang_filter: Option<&str>) -> bool {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with("cargo.toml") {
        return lang_filter.is_none_or(|l| l == "rust");
    }
    if lower.ends_with(".csproj") {
        return lang_filter.is_none_or(|l| l == "csharp");
    }
    if lower.ends_with("tsconfig.json") {
        return lang_filter.is_none_or(|l| l == "typescript");
    }
    match language_for_path(path) {
        Some(lang) => lang_filter.is_none_or(|l| l == lang),
        None => false,
    }
}

fn is_heavy_suite_target(path: &str) -> bool {
    let lower = path.replace('\\', "/").to_ascii_lowercase();
    let segs: Vec<&str> = lower.split('/').collect();
    let file = segs.last().copied().unwrap_or("");
    segs.iter().any(|s| {
        *s == "integration_tests"
            || *s == "integrationtests"
            || *s == "performance"
            || *s == "benchmarks"
            || *s == "e2e"
            || s.contains("e2e")
            || s.contains("endtoend")
            || s.contains("integration")
    }) || file.contains("schemathesis")
        || file.contains("_sweep")
        || file.contains("_concurrency")
        || file.contains("_properties")
}

fn stem_matches_seeds(test_path: &str, seed_stems: &BTreeSet<String>) -> bool {
    let file = test_path.rsplit('/').next().unwrap_or(test_path).to_ascii_lowercase();
    let stem = file
        .trim_end_matches(".py")
        .trim_end_matches(".cs")
        .trim_end_matches(".rs")
        .trim_end_matches(".ts")
        .trim_end_matches(".tsx")
        .trim_start_matches("test_")
        .trim_end_matches("_test")
        .trim_end_matches("tests")
        .trim_end_matches("test");
    if stem.len() < 4 {
        return false;
    }
    seed_stems
        .iter()
        .any(|s| s == stem || s.contains(stem) || stem.contains(s.as_str()))
}

pub fn analyze_workspace_cone(
    root: &Path,
    all_files: &[String],
    selection: &DiffSelectionResult,
    delta_test_ids: &BTreeMap<String, Vec<String>>,
    cfg: &ConeConfig,
) -> Result<ConeAnalysis, ToolError> {
    let all_set: BTreeSet<String> = all_files.iter().cloned().collect();
    let active_lang = cfg.language_filter.as_deref();
    let mut texts: BTreeMap<String, String> = BTreeMap::new();
    for f in all_files {
        if !is_cone_relevant_file(f, active_lang) {
            continue;
        }
        let abs = root.join(f);
        if let Ok(meta) = fs::metadata(&abs) {
            if meta.len() > 2 * 1024 * 1024 {
                continue;
            }
        }
        if let Ok(t) = fs::read_to_string(&abs) {
            texts.insert(f.clone(), t);
        }
    }
    let mut deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    if active_lang.is_none_or(|l| l == "rust") {
        parse_rust_deps(root, &all_set, &texts, &mut deps);
    }
    if active_lang.is_none_or(|l| l == "csharp") {
        parse_csharp_deps(&all_set, &texts, &mut deps);
    }
    if active_lang.is_none_or(|l| l == "python") {
        parse_python_deps(&all_set, &texts, &mut deps);
    }
    if active_lang.is_none_or(|l| l == "typescript") {
        parse_ts_deps(root, &all_set, &texts, &mut deps);
    }

    // Reverse dependency map.
    let mut rev: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (from, tos) in &deps {
        for to in tos {
            rev.entry(to.clone()).or_default().insert(from.clone());
        }
    }

    // Reverse closure from files containing selected delta-S sites (falling back to all
    // prod_hunks only when no sites were selected), bounding ultra-high-fanout Python hubs
    // while recording skipped hub targets so ConeCompleteness::Partial remains sound.
    const PY_HUB_FANOUT_LIMIT: usize = 20;
    const PY_CONE_NON_TOUCHED_CAP: usize = 20;
    let mut reachable: BTreeMap<String, usize> = BTreeMap::new();
    let mut hub_skipped_tests: BTreeSet<String> = BTreeSet::new();
    let mut queue: std::collections::VecDeque<(String, usize)> = std::collections::VecDeque::new();
    let mut seed_files: BTreeSet<String> = selection
        .selected_sites
        .iter()
        .filter(|s| active_lang.is_none_or(|lf| lf == s.language))
        .map(|s| s.file_path.clone())
        .collect();
    if seed_files.is_empty() {
        for p in selection.partition.prod_hunks.keys() {
            if active_lang.is_none_or(|lf| language_for_path(p) == Some(lf)) {
                seed_files.insert(p.clone());
            }
        }
    }
    let seed_stems: BTreeSet<String> = seed_files
        .iter()
        .filter_map(|p| {
            let f = p.rsplit('/').next()?;
            let s = f.split('.').next()?.to_ascii_lowercase();
            (s.len() >= 4).then_some(s)
        })
        .collect();
    for p in &seed_files {
        if !reachable.contains_key(p) {
            reachable.insert(p.clone(), 0);
            queue.push_back((p.clone(), 0));
        }
    }
    while let Some((cur, depth)) = queue.pop_front() {
        let Some(parents) = rev.get(&cur) else { continue };
        let is_py_hub = depth >= 1 && cur.ends_with(".py") && parents.len() > PY_HUB_FANOUT_LIMIT;
        if is_py_hub {
            for p in parents {
                if is_runnable_test_file(p) {
                    hub_skipped_tests.insert(p.clone());
                }
            }
            continue;
        }
        for p in parents {
            if !reachable.contains_key(p) {
                reachable.insert(p.clone(), depth + 1);
                queue.push_back((p.clone(), depth + 1));
            }
        }
    }

    // Sibling-inclusive baseline trace targets (executable test files only).
    let mut target_set: BTreeSet<String> = BTreeSet::new();
    for p in selection.partition.test_hunks.keys() {
        if is_runnable_test_file(p) {
            target_set.insert(p.clone());
        }
    }
    for p in reachable.keys() {
        if is_runnable_test_file(p) {
            target_set.insert(p.clone());
        }
    }
    for key in delta_test_ids.keys() {
        if is_runnable_test_file(key) && all_set.contains(key) {
            target_set.insert(key.clone());
        }
    }

    // Apply scope filters, partitioning targets into two concentric rings:
    //   Stage A (tiers 0-1): PR-touched non-heavy test files + 1-hop stem/direct-import unit tests.
    //   Stage B (tiers 2-4): PR-touched heavy/property suites + multi-hop outer reverse cone.
    // Ordering by (tier, dist, file_size_bytes, path) keeps Stage A fast and ensures Stage B
    // runs smallest/closest targets first within any remaining gate budget.
    let mut skipped: Vec<String> = hub_skipped_tests
        .into_iter()
        .filter(|t| !target_set.contains(t))
        .collect();
    let mut prioritized: Vec<(u8, usize, u64, String)> = Vec::new();
    for t in &target_set {
        if let Some(lf) = &cfg.language_filter {
            if language_for_path(t) != Some(lf.as_str()) {
                skipped.push(t.clone());
                continue;
            }
        }
        if cfg.exclude_e2e && is_e2e_target(t) {
            skipped.push(t.clone());
            continue;
        }
        let touched = selection.partition.test_hunks.contains_key(t);
        let heavy = is_heavy_suite_target(t);
        let dist = reachable.get(t).copied().unwrap_or(0);
        let tier = if touched && !heavy {
            0
        } else if !heavy && stem_matches_seeds(t, &seed_stems) {
            1
        } else if !heavy && reachable.contains_key(t) && dist <= 1 {
            2
        } else if touched && heavy {
            3
        } else if !heavy {
            4
        } else {
            5
        };
        let fsize = fs::metadata(root.join(t)).map(|m| m.len()).unwrap_or(u64::MAX);
        prioritized.push((tier, dist, fsize, t.clone()));
    }
    prioritized.sort();
    let mut kept: BTreeSet<String> = BTreeSet::new();
    let mut kept_stage_a_ordered: Vec<String> = Vec::new();
    let mut kept_stage_b_ordered: Vec<String> = Vec::new();
    let mut py_cone_kept = 0usize;
    let mut stage_a_by_lang: BTreeMap<&'static str, usize> = BTreeMap::new();
    const STAGE_A_DIRECT_IMPORT_SOFT_CAP: usize = 8;
    for (tier, _, _, t) in prioritized {
        let is_touched = selection.partition.test_hunks.contains_key(&t);
        let lang_opt = language_for_path(&t);
        let over_py_cone = !is_touched
            && lang_opt == Some("python")
            && py_cone_kept >= PY_CONE_NON_TOUCHED_CAP;
        if kept.len() < cfg.max_test_targets && !over_py_cone {
            if !is_touched && lang_opt == Some("python") {
                py_cone_kept += 1;
            }
            kept.insert(t.clone());
            let cur_a = lang_opt
                .and_then(|l| stage_a_by_lang.get(l).copied())
                .unwrap_or(0);
            let in_stage_a = tier <= 1 || (tier == 2 && cur_a < STAGE_A_DIRECT_IMPORT_SOFT_CAP);
            if in_stage_a {
                if let Some(l) = lang_opt {
                    *stage_a_by_lang.entry(l).or_insert(0) += 1;
                }
                kept_stage_a_ordered.push(t);
            } else {
                kept_stage_b_ordered.push(t);
            }
        } else {
            skipped.push(t);
        }
    }
    skipped.sort();
    skipped.dedup();

    let trace_test_files: BTreeSet<String> = kept.clone();

    // Group selected sites per language, also ensuring languages with PR-touched tests get a plan
    // so baseline tracing still evaluates SilentEarlyReturn and contract verification on test-only PRs.
    let mut by_lang: BTreeMap<String, Vec<SelectedDiffSite>> = BTreeMap::new();
    for site in &selection.selected_sites {
        if cfg
            .language_filter
            .as_deref()
            .is_some_and(|lf| lf != site.language)
        {
            continue;
        }
        by_lang
            .entry(site.language.clone())
            .or_default()
            .push(site.clone());
    }
    for p in selection.partition.test_hunks.keys() {
        if let Some(lang) = language_for_path(p) {
            if cfg.language_filter.as_deref().is_none_or(|lf| lf == lang) {
                by_lang.entry(lang.to_string()).or_default();
            }
        }
    }
    let mut language_plans: Vec<LanguageGatePlan> = Vec::new();
    let mut completeness_by_language: BTreeMap<String, ConeCompleteness> = BTreeMap::new();
    for (lang, mut sites) in by_lang {
        sites.sort_by_key(|s| s.site_id);
        let mut lang_stage_a: Vec<String> = kept_stage_a_ordered
            .iter()
            .filter(|t| language_for_path(t) == Some(lang.as_str()))
            .cloned()
            .collect();
        let mut lang_stage_b: Vec<String> = kept_stage_b_ordered
            .iter()
            .filter(|t| language_for_path(t) == Some(lang.as_str()))
            .cloned()
            .collect();
        // If Stage A is empty (e.g. prod-only PR with no direct stem match), promote up to 6
        // closest/smallest Stage B targets so Stage A still produces fast initial kills.
        if lang_stage_a.is_empty() && !lang_stage_b.is_empty() {
            let take = lang_stage_b.len().min(6);
            lang_stage_a.extend(lang_stage_b.drain(..take));
        }
        let mut lang_traces: Vec<String> = Vec::with_capacity(lang_stage_a.len() + lang_stage_b.len());
        lang_traces.extend(lang_stage_a.iter().cloned());
        lang_traces.extend(lang_stage_b.iter().cloned());
        let lang_skipped: Vec<String> = skipped
            .iter()
            .filter(|t| language_for_path(t) == Some(lang.as_str()))
            .cloned()
            .collect();
        let completeness = if lang_skipped.is_empty() {
            ConeCompleteness::Complete
        } else {
            ConeCompleteness::Partial {
                skipped_targets: lang_skipped,
            }
        };
        let mut ids: BTreeSet<String> = BTreeSet::new();
        for (key, vals) in delta_test_ids {
            let matches = key == &lang
                || key.eq_ignore_ascii_case(&lang)
                || language_for_path(key) == Some(lang.as_str())
                || (!all_set.contains(key) && key == &lang);
            if matches {
                for v in vals {
                    ids.insert(v.clone());
                }
            }
        }
        let lang_delta_s: Vec<String> = selection
            .partition
            .prod_hunks
            .keys()
            .filter(|p| language_for_path(p) == Some(lang.as_str()))
            .cloned()
            .collect();
        completeness_by_language.insert(lang.clone(), completeness.clone());
        language_plans.push(LanguageGatePlan {
            language: lang,
            sites,
            trace_test_files: lang_traces,
            stage_a_test_files: lang_stage_a,
            stage_b_test_files: lang_stage_b,
            delta_s_files: lang_delta_s,
            delta_test_ids: ids.into_iter().collect(),
            cone: completeness,
            gate_budget_ms: cfg.gate_budget_ms,
        });
    }
    for t in &skipped {
        if let Some(lang) = language_for_path(t) {
            completeness_by_language
                .entry(lang.to_string())
                .or_insert_with(|| ConeCompleteness::Partial {
                    skipped_targets: skipped.clone(),
                });
        }
    }
    language_plans.sort_by(|a, b| a.language.cmp(&b.language));

    let newly_added_unreferenced_symbols =
        collect_new_symbols(root, selection, &texts, &selection.partition.delta_t_text);

    Ok(ConeAnalysis {
        language_plans,
        trace_test_files,
        completeness_by_language,
        newly_added_unreferenced_symbols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2e_patterns() {
        assert!(is_e2e_target("tests/e2e/flow.ts"));
        assert!(is_e2e_target("App.HeadlessE2E.Tests/Foo.cs"));
        assert!(is_e2e_target("src/EndToEndTests.cs"));
        assert!(!is_e2e_target("tests/test_core.py"));
    }
}
