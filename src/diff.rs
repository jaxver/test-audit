use crate::rules::ToolError;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

#[derive(Debug)]
pub enum DiffError {
    BadRef(String),
    Tool(ToolError),
}

impl std::fmt::Display for DiffError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DiffError::BadRef(m) => write!(f, "{}", m),
            DiffError::Tool(e) => write!(f, "{}", e),
        }
    }
}

fn git(root: &Path, args: &[&str]) -> Result<String, ToolError> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .map_err(|e| ToolError(format!("failed to run git: {}", e)))?;
    if !out.status.success() {
        return Err(ToolError(format!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn parse_hunk(line: &str) -> Option<(u32, u32)> {
    let plus = line.find('+')?;
    let rest = &line[plus + 1..];
    let tok = rest.split(' ').next()?;
    if let Some((a, b)) = tok.split_once(',') {
        Some((a.parse().ok()?, b.parse().ok()?))
    } else {
        Some((tok.parse().ok()?, 1))
    }
}

fn prefix_strip(path: &str, prefix: &str) -> Option<String> {
    if prefix.is_empty() {
        return Some(path.to_string());
    }
    path.strip_prefix(prefix).map(|s| s.to_string())
}

fn parse_unified(text: &str, prefix: &str, out: &mut BTreeMap<String, Vec<[u32; 2]>>) {
    let mut cur: Option<String> = None;
    for line in text.lines() {
        if line.starts_with("diff --git ") {
            cur = None;
        } else if let Some(p) = line.strip_prefix("+++ b/") {
            cur = prefix_strip(p, prefix);
        } else if line.starts_with("+++ ") || line.starts_with("--- ") {
            if line.starts_with("+++ /dev/null") {
                cur = None;
            }
        } else if line.starts_with("@@ ") {
            if let (Some(p), Some((c, d))) = (&cur, parse_hunk(line)) {
                let range = if d == 0 {
                    [std::cmp::max(1, c), c + 1]
                } else {
                    [std::cmp::max(1, c), c + d - 1]
                };
                out.entry(p.clone()).or_default().push(range);
            }
        }
    }
}

pub fn collect_changed(root: &Path, base: &str, staged: bool, committed_only: bool) -> Result<BTreeMap<String, Vec<[u32; 2]>>, DiffError> {
    let prefix = git(root, &["rev-parse", "--show-prefix"]).map_err(DiffError::Tool)?;
    let prefix = prefix.trim();
    let mut out: BTreeMap<String, Vec<[u32; 2]>> = BTreeMap::new();
    if staged {
        let text = git(root, &["diff", "--cached", "--unified=0", "--no-color", "--no-ext-diff", "-M", "--diff-filter=ACMR"]).map_err(DiffError::Tool)?;
        parse_unified(&text, prefix, &mut out);
        return Ok(out);
    }
    let mb = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["merge-base", base, "HEAD"])
        .output()
        .map_err(|e| DiffError::Tool(ToolError(format!("failed to run git: {}", e))))?;
    if !mb.status.success() {
        return Err(DiffError::BadRef(format!(
            "git merge-base failed for '{}' — in shallow CI clones, set fetch-depth: 0 or run 'git fetch origin main --deepen=100'",
            base
        )));
    }
    let merge_sha = String::from_utf8_lossy(&mb.stdout).trim().to_string();
    let mut args: Vec<&str> = vec!["diff", "--unified=0", "--no-color", "--no-ext-diff", "-M", "--diff-filter=ACMR"];
    args.push(&merge_sha);
    if committed_only {
        args.push("HEAD");
    }
    let text = git(root, &args).map_err(DiffError::Tool)?;
    parse_unified(&text, prefix, &mut out);
    if !committed_only {
        let untracked = git(root, &["ls-files", "--others", "--exclude-standard"]).map_err(DiffError::Tool)?;
        for line in untracked.lines() {
            let p = line.trim();
            if p.is_empty() {
                continue;
            }
            out.entry(p.to_string()).or_insert_with(|| vec![[1, u32::MAX]]);
        }
    }
    Ok(out)
}

pub fn is_source_file(path: &str) -> bool {
    matches!(
        path.rsplit('.').next(),
        Some("py" | "rs" | "cs" | "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs")
    )
}

pub fn path_overlaps_hunks(path: &str, ranges: &[[u32; 2]], span: [usize; 2]) -> bool {
    if span[1] < span[0] {
        return false;
    }
    let _ = path;
    let s = span[0] as u64;
    let e = span[1] as u64;
    ranges.iter().any(|r| (r[0] as u64) <= e && (r[1] as u64) >= s)
}

/// Extract function/method symbols whose spans overlap changed hunks (plus the file stem).
pub fn changed_symbols(abs_path: &Path, ranges: &[[u32; 2]]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(stem) = abs_path.file_stem().and_then(|s| s.to_str()) {
        if !stem.is_empty() {
            out.push(stem.to_string());
        }
    }
    let ext = abs_path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let src = match std::fs::read_to_string(abs_path) {
        Ok(s) => s,
        Err(_) => return out,
    };
    let mut parser = tree_sitter::Parser::new();
    let ok = match ext {
        "rs" => parser.set_language(&tree_sitter_rust::LANGUAGE.into()).is_ok(),
        "py" => parser.set_language(&tree_sitter_python::LANGUAGE.into()).is_ok(),
        "cs" => parser.set_language(&tree_sitter_c_sharp::LANGUAGE.into()).is_ok(),
        "ts" | "tsx" => parser.set_language(&tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()).is_ok(),
        _ => false,
    };
    if !ok {
        return out;
    }
    let Some(tree) = parser.parse(&src, None) else { return out };
    let mut stack = vec![tree.root_node()];
    while let Some(node) = stack.pop() {
        let kind = node.kind();
        let is_fn = kind.contains("function") || kind.contains("method") || kind == "function_item";
        if is_fn {
            let start = (node.start_position().row + 1) as u32;
            let end = (node.end_position().row + 1) as u32;
            if ranges.iter().any(|r| r[0] <= end && r[1] >= start) {
                if let Some(name) = node.child_by_field_name("name") {
                    let txt = src.get(name.byte_range()).unwrap_or("");
                    if !txt.is_empty() {
                        out.push(txt.to_string());
                    }
                }
            }
        }
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            stack.push(child);
        }
    }
    out.sort();
    out.dedup();
    out
}
