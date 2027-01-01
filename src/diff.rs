use crate::dump::DumpRecord;
use crate::rules::ToolError;
use regex::Regex;
use serde::{Deserialize, Serialize};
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

pub fn diff_base(root: &Path, base: &str, staged: bool) -> Result<String, DiffError> {
    if staged {
        return Ok("HEAD".to_string());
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
    Ok(String::from_utf8_lossy(&mb.stdout).trim().to_string())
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


pub fn collect_deleted_files(root: &Path, base: &str, staged: bool, committed_only: bool) -> Result<Vec<String>, DiffError> {
    let prefix = git(root, &["rev-parse", "--show-prefix"]).map_err(DiffError::Tool)?;
    let prefix = prefix.trim();
    let text = if staged {
        git(root, &["diff", "--cached", "--name-only", "--diff-filter=D", "-M"]).map_err(DiffError::Tool)?
    } else {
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
        let mut args: Vec<&str> = vec!["diff", "--name-only", "--diff-filter=D", "-M"];
        args.push(&merge_sha);
        if committed_only {
            args.push("HEAD");
        }
        git(root, &args).map_err(DiffError::Tool)?
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let p = line.trim();
        if p.is_empty() {
            continue;
        }
        if let Some(rel) = prefix_strip(p, prefix) {
            out.push(rel);
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

pub fn extract_assert_weakened_trailer(root: &Path) -> Option<String> {
    let msg = git(root, &["log", "-1", "--format=%B", "HEAD"]).ok()?;
    let lines: Vec<String> = msg
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.starts_with("Assert-Weakened:") {
                Some(trimmed.to_string())
            } else {
                None
            }
        })
        .collect();
    if lines.is_empty() {
        None
    } else {
        Some(lines.join(" | "))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeletedTestFinding {
    pub file_path: String,
    pub test_id: String,
    pub base_assertions: usize,
    pub acknowledged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acknowledgement: Option<String>,
}

pub fn detect_deleted_tests(
    base_records: &[DumpRecord],
    all_file_head_records: &[DumpRecord],
    acknowledgement: Option<&str>,
) -> Vec<DeletedTestFinding> {
    use std::collections::HashSet;
    let base_ids: HashSet<&str> = base_records.iter().map(|r| r.test_id.as_str()).collect();
    let head_ids: HashSet<&str> = all_file_head_records.iter().map(|r| r.test_id.as_str()).collect();
    let new_head_bodies: HashSet<&str> = all_file_head_records
        .iter()
        .filter(|r| !base_ids.contains(r.test_id.as_str()))
        .map(|r| r.test_code_normalized.trim())
        .filter(|b| !b.is_empty())
        .collect();
    let ack_str = acknowledgement.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let acknowledged = ack_str.is_some();
    let mut out = Vec::new();
    for b in base_records {
        if head_ids.contains(b.test_id.as_str()) {
            continue;
        }
        // Pure rename within the same file preserves normalized body verbatim.
        if new_head_bodies.contains(b.test_code_normalized.trim()) {
            continue;
        }
        out.push(DeletedTestFinding {
            file_path: b.file_path.clone(),
            test_id: b.test_id.clone(),
            base_assertions: b.static_signals.assertions,
            acknowledged,
            acknowledgement: ack_str.clone(),
        });
    }
    out.sort_by(|a, b| (a.file_path.as_str(), a.test_id.as_str()).cmp(&(b.file_path.as_str(), b.test_id.as_str())));
    out
}

pub fn git_show_file(root: &Path, git_ref: &str, rel_path: &str) -> Option<String> {
    let mut path = rel_path.to_string();
    if let Ok(prefix_out) = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-parse", "--show-prefix"])
        .output()
    {
        if prefix_out.status.success() {
            let prefix = String::from_utf8_lossy(&prefix_out.stdout).trim().to_string();
            if !prefix.is_empty() && !path.starts_with(&prefix) {
                path = format!("{}{}", prefix, path);
            }
        }
    }
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .arg("show")
        .arg(format!("{}:{}", git_ref, path))
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssertionDelta {
    pub test_id: String,
    pub file_path: String,
    pub reasons: Vec<String>,
    pub base_assertions: usize,
    pub head_assertions: usize,
    pub base_sut_ret_value: usize,
    pub head_sut_ret_value: usize,
    pub base_sut_ret_smoke: usize,
    pub head_sut_ret_smoke: usize,
    pub base_mock_verifies: usize,
    pub head_mock_verifies: usize,
    pub base_mock_passthrough_ratio: f64,
    pub head_mock_passthrough_ratio: f64,
    pub base_exc_specs: Vec<String>,
    pub head_exc_specs: Vec<String>,
}

fn balanced_args(code: &str, open_paren: usize) -> Option<String> {
    let bytes = code.as_bytes();
    if bytes.get(open_paren).copied() != Some(b'(') {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str: Option<u8> = None;
    let mut escape = false;
    let mut i = open_paren;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' || b == b'\x60' {
            in_str = Some(b);
        } else if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                return Some(code[open_paren + 1..i].to_string());
            }
        }
        i += 1;
    }
    None
}

fn split_args_top(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut in_str: Option<char> = None;
    let mut escape = false;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        if let Some(q) = in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' | '\x60' => in_str = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..i].trim().to_string());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() || !out.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn ident_prefix(raw: &str) -> Option<String> {
    let s = raw.trim();
    let stripped = s
        .strip_prefix("new ")
        .or_else(|| s.strip_prefix("global::"))
        .unwrap_or(s)
        .trim();
    let end = stripped
        .char_indices()
        .find(|(_, c)| !(c.is_ascii_alphanumeric() || *c == '_' || *c == '.' || *c == ':'))
        .map(|(i, _)| i)
        .unwrap_or(stripped.len());
    let ident = &stripped[..end];
    let ident = ident.trim_matches(':').trim();
    if ident.is_empty() {
        None
    } else {
        Some(ident.to_string())
    }
}

fn py_exception_specs(code: &str) -> Vec<(Option<String>, bool)> {
    let re = Regex::new(r"\b(?:pytest\.)?(?:raises|warns)\s*\(|\b(?:self\.)?assertRaises[A-Za-z0-9_]*\s*\(|\b(?:self\.)?assertWarns[A-Za-z0-9_]*\s*\(").unwrap();
    let mut out = Vec::new();
    for m in re.find_iter(code) {
        let matched = m.as_str();
        let open = m.start() + matched.rfind('(').unwrap_or(matched.len().saturating_sub(1));
        let Some(args) = balanced_args(code, open) else { continue };
        let name = matched.trim_end_matches('(').trim().to_string();
        let last = name.rsplit('.').next().unwrap_or(&name);
        let parts = split_args_top(&args);
        let mut exc: Option<String> = None;
        for (idx, part) in parts.iter().enumerate() {
            let t = part.trim();
            if idx == 0 && !t.contains('=') {
                exc = ident_prefix(t);
                break;
            }
        }
        let specific = last.contains("Regex")
            || parts.iter().any(|p| p.trim_start().starts_with("match=") || p.trim_start().starts_with("pattern="));
        out.push((exc, specific));
    }
    out
}

fn cs_exception_specs(code: &str) -> Vec<(Option<String>, bool)> {
    let re = Regex::new(r"\b(Throws[A-Za-z]*|ShouldThrow[A-Za-z]*)\b").unwrap();
    let bytes = code.as_bytes();
    let mut out = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel) = re.find_at(code, search_from) {
        let m_end = rel.end();
        search_from = m_end;
        let mut i = m_end;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        let mut exc: Option<String> = None;
        if i < bytes.len() && bytes[i] == b'<' {
            let mut depth = 0i32;
            let start_t = i + 1;
            let mut j = i;
            while j < bytes.len() {
                if bytes[j] == b'<' { depth += 1; }
                else if bytes[j] == b'>' {
                    depth -= 1;
                    if depth == 0 {
                        let inner = code[start_t..j].trim();
                        exc = ident_prefix(inner);
                        i = j + 1;
                        break;
                    }
                }
                j += 1;
            }
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        if i >= bytes.len() || bytes[i] != b'(' {
            if exc.is_some() || rel.as_str().starts_with("Throws") || rel.as_str().starts_with("ShouldThrow") {
                out.push((exc, false));
            }
            continue;
        }
        let Some(args) = balanced_args(code, i) else { continue };
        if exc.is_none() {
            if let Some(pos) = args.find("typeof") {
                let rest = &args[pos + "typeof".len()..];
                let trimmed = rest.trim_start();
                if let Some(r) = trimmed.strip_prefix('(') {
                    if let Some(end) = r.find(')') {
                        exc = ident_prefix(&r[..end]);
                    }
                }
            }
        }
        let parts = split_args_top(&args);
        let after_close = i + args.len() + 2;
        let tail_after: String = code
            .get(after_close..)
            .unwrap_or("")
            .chars()
            .take(90)
            .collect();
        let specific = tail_after.trim_start().starts_with(".WithMessage")
            || tail_after.contains(".WithMessage(")
            || parts.iter().skip(1).any(|p| p.trim().starts_with('"') || p.trim().starts_with('/'));
        out.push((exc, specific));
    }
    out
}

fn ts_exception_specs(code: &str) -> Vec<(Option<String>, bool)> {
    let re = Regex::new(r"\.to(?:Throw|ThrowError)\s*\(").unwrap();
    let mut out = Vec::new();
    for m in re.find_iter(code) {
        let before = &code[..m.start()];
        if before.trim_end().ends_with(".not") {
            continue;
        }
        let open = m.start() + m.as_str().find('(').unwrap_or(0);
        let Some(args) = balanced_args(code, open) else { continue };
        let parts = split_args_top(&args);
        if parts.is_empty() || args.trim().is_empty() {
            out.push((None, false));
            continue;
        }
        let first = parts[0].trim();
        if first.starts_with('"') || first.starts_with('\'') || first.starts_with('\x60') || first.starts_with('/') {
            let rest_specific = parts.iter().skip(1).any(|p| !p.trim().is_empty());
            let _ = rest_specific;
            out.push((None, true));
        } else {
            let exc = ident_prefix(first);
            let first_has_message = first.contains('"')
                || first.contains('\'')
                || first.contains('\x60')
                || first.contains('/');
            let specific = first_has_message
                || parts.iter().skip(1).any(|p| {
                    let t = p.trim();
                    !t.is_empty() && (t.starts_with('"') || t.starts_with('\'') || t.starts_with('/'))
                });
            out.push((exc, specific));
        }
    }
    out
}

fn rust_exception_specs(code: &str) -> Vec<(Option<String>, bool)> {
    let re = Regex::new(r"#\s*\[\s*should_panic\b([^\]]*)\]").unwrap();
    let mut out = Vec::new();
    for cap in re.captures_iter(code) {
        let inner = cap.get(1).map(|m| m.as_str()).unwrap_or("");
        let specific = inner.contains("expected") && (inner.contains('"') || inner.contains('\''));
        out.push((None, specific));
    }
    out
}

pub fn extract_exception_specs(language: &str, code: &str) -> Vec<(Option<String>, bool)> {
    match language {
        "python" | "py" => py_exception_specs(code),
        "csharp" | "cs" => cs_exception_specs(code),
        "typescript" | "ts" | "tsx" => ts_exception_specs(code),
        "rust" | "rs" => rust_exception_specs(code),
        _ => Vec::new(),
    }
}

fn format_exc_spec(spec: &(Option<String>, bool)) -> String {
    format!(
        "{}:{}",
        spec.0.as_deref().unwrap_or("*"),
        if spec.1 { "match" } else { "bare" }
    )
}

fn is_generic_exception(name: &Option<String>) -> bool {
    let Some(n) = name.as_deref() else { return true; };
    let last = n.rsplit('.').next().unwrap_or(n).rsplit("::").next().unwrap_or(n);
    matches!(
        last,
        "Exception" | "BaseException" | "Error" | "Throwable" | "System.Exception" | "std::exception" | "Object" | "any"
    )
}

fn exc_type_short(s: &str) -> &str {
    s.rsplit('.').next().unwrap_or(s).rsplit("::").next().unwrap_or(s)
}

fn spec_satisfies(base: &(Option<String>, bool), head: &(Option<String>, bool)) -> bool {
    let (bt, bm) = base;
    let (ht, hm) = head;
    if *bm && !*hm {
        return false;
    }
    match bt {
        None => true,
        Some(b) => {
            if is_generic_exception(&Some(b.clone())) {
                return ht.is_some();
            }
            let Some(h) = ht else { return false; };
            if is_generic_exception(ht) {
                return false;
            }
            exc_type_short(b) == exc_type_short(h)
        }
    }
}

fn extract_mock_patch_targets(test_code: &str, helpers: &[String]) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    for src in std::iter::once(test_code).chain(helpers.iter().map(|s| s.as_str())) {
        for raw in src.lines() {
            let t = norm(raw);
            if t.is_empty() || t.starts_with('#') || t.starts_with("//") {
                continue;
            }
            let is_mock_line = t.contains("monkeypatch.setattr(")
                || t.contains("patch.object(")
                || t.contains("@patch(")
                || t.contains("with patch(")
                || t.contains("mock.patch(")
                || t.contains("unittest.mock.patch(")
                || t.contains("mocker.patch(")
                || t.contains("MagicMock(")
                || t.contains("AsyncMock(")
                || t.contains("Mock(")
                || t.contains("jest.mock(")
                || t.contains("jest.spyOn(")
                || t.contains("vi.mock(")
                || t.contains("vi.spyOn(")
                || t.contains("new Mock<")
                || t.contains(".Setup(")
                || t.contains(".SetupSequence(");
            if is_mock_line {
                out.insert(t);
            }
        }
    }
    out
}

fn mock_target_added_or_retargeted(base: &DumpRecord, head: &DumpRecord) -> bool {
    let base_mocks = extract_mock_patch_targets(&base.test_code_normalized, &base.inlined_helpers);
    let head_mocks = extract_mock_patch_targets(&head.test_code_normalized, &head.inlined_helpers);
    if head.static_signals.mock_setups > base.static_signals.mock_setups {
        return true;
    }
    if base_mocks.is_empty() && head_mocks.is_empty() {
        // Synthetic or unparsed mock flag transition without explicit mock lines.
        return true;
    }
    head_mocks.iter().any(|m| !base_mocks.contains(m))
}

fn extract_assert_stmts(language: &str, code: &str) -> Vec<String> {
    let mut out = Vec::new();
    let is_assert_line = |lang: &str, t: &str| -> bool {
        match lang {
            "python" | "py" => {
                t.starts_with("assert ")
                    || t.starts_with("assert(")
                    || t.starts_with("self.assert")
                    || t.contains("pytest.raises(")
                    || t.contains("pytest.warns(")
            }
            "csharp" | "cs" => {
                t.starts_with("Assert.")
                    || t.starts_with("StringAssert.")
                    || t.starts_with("CollectionAssert.")
                    || t.contains(".Should()")
                    || t.contains(".ShouldBe")
                    || t.contains(".ShouldNotBe")
                    || t.contains(".ShouldContain")
                    || t.contains(".ShouldThrow")
            }
            "typescript" | "ts" | "tsx" => {
                t.starts_with("expect(") || t.starts_with("assert.") || t.starts_with("assert(")
            }
            "rust" | "rs" => {
                t.starts_with("assert!(")
                    || t.starts_with("assert_eq!(")
                    || t.starts_with("assert_ne!(")
                    || t.starts_with("debug_assert!(")
            }
            _ => false,
        }
    };
    for line in code.lines() {
        let t = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if is_assert_line(language, &t) {
            out.push(t);
        }
    }
    out
}

fn is_existence_or_reflection_assert(language: &str, stmt: &str, full_code: &str) -> bool {
    let s = stmt.trim();
    // Compound assertions with && / and check more than pure existence.
    if s.contains(" && ") || s.contains(" and ") {
        return false;
    }
    let has_reflection_token = s.contains("GetProperty(")
        || s.contains("GetMethod(")
        || s.contains("GetField(")
        || s.contains("GetMember(")
        || s.contains("GetCustomAttribute")
        || s.contains("typeof(")
        || s.contains(".IsStatic")
        || s.contains(".IsPublic")
        || s.contains(".IsPrivate")
        || s.contains("hasattr(")
        || s.contains("inspect.");
    if has_reflection_token {
        return true;
    }
    // Check if the assertion only tests a variable assigned from reflection (e.g. `var property = typeof(...).GetProperty(...)`).
    let is_null_existence = match language {
        "csharp" | "cs" => {
            s.starts_with("Assert.NotNull(")
                || s.starts_with("Assert.IsNotNull(")
                || s.contains(".Should().NotBeNull(")
                || s.contains(".ShouldNotBeNull(")
        }
        "python" | "py" => {
            (s.starts_with("assert ") && (s.ends_with(" is not None") || s.ends_with(" != None")))
                || s.starts_with("self.assertIsNotNone(")
        }
        "typescript" | "ts" | "tsx" => {
            s.contains(".toBeDefined()")
                || s.contains(".not.toBeNull()")
                || s.contains(".not.toBeUndefined()")
        }
        "rust" | "rs" => s.starts_with("assert!(") && s.contains(".is_some()"),
        _ => false,
    };
    if is_null_existence {
        return true;
    }
    let _ = full_code;
    false
}

fn only_redundant_existence_or_reflection_deleted_stmts(
    language: &str,
    base_stmts: &[String],
    head_stmts: &[String],
    base_code: &str,
    head_code: &str,
) -> bool {
    if base_stmts.is_empty() || head_stmts.is_empty() {
        return false;
    }
    let mut head_counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for s in head_stmts {
        *head_counts.entry(s.as_str()).or_insert(0) += 1;
    }
    let mut removed: Vec<&str> = Vec::new();
    for s in base_stmts {
        if let Some(c) = head_counts.get_mut(s.as_str()) {
            if *c > 0 {
                *c -= 1;
                continue;
            }
        }
        removed.push(s.as_str());
    }
    if removed.is_empty() {
        return false;
    }
    if !removed
        .iter()
        .all(|s| is_existence_or_reflection_assert(language, s, base_code))
    {
        return false;
    }
    let base_behavioral = base_stmts
        .iter()
        .filter(|s| !is_existence_or_reflection_assert(language, s, base_code))
        .count();
    let head_behavioral = head_stmts
        .iter()
        .filter(|s| !is_existence_or_reflection_assert(language, s, head_code))
        .count();
    head_behavioral >= 1 && head_behavioral >= base_behavioral
}

fn only_redundant_existence_or_reflection_deleted(base: &DumpRecord, head: &DumpRecord) -> bool {
    if head.static_signals.assertions == 0 {
        return false;
    }
    if head.static_signals.rules.iter().any(|r| r == "py-weak-only") {
        return false;
    }
    let base_stmts = extract_assert_stmts(&base.language, &base.test_code_normalized);
    let head_stmts = extract_assert_stmts(&head.language, &head.test_code_normalized);
    only_redundant_existence_or_reflection_deleted_stmts(
        &base.language,
        &base_stmts,
        &head_stmts,
        &base.test_code_normalized,
        &head.test_code_normalized,
    )
}

fn extract_helper_functions(language: &str, src: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut parser = tree_sitter::Parser::new();
    let ts_lang = match language {
        "python" | "py" => tree_sitter_python::LANGUAGE.into(),
        "csharp" | "cs" => tree_sitter_c_sharp::LANGUAGE.into(),
        "rust" | "rs" => tree_sitter_rust::LANGUAGE.into(),
        "typescript" | "ts" | "tsx" | "javascript" => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
        _ => return out,
    };
    if parser.set_language(&ts_lang).is_err() {
        return out;
    }
    let Some(tree) = parser.parse(src, None) else {
        return out;
    };
    let bytes = src.as_bytes();
    fn visit(
        node: tree_sitter::Node<'_>,
        bytes: &[u8],
        src: &str,
        language: &str,
        enclosing_class: Option<&str>,
        out: &mut BTreeMap<String, String>,
    ) {
        let kind = node.kind();
        let next_class = if matches!(
            kind,
            "class_definition" | "class_declaration" | "struct_declaration" | "record_declaration"
        ) {
            node.child_by_field_name("name")
                .and_then(|n| n.utf8_text(bytes).ok())
                .or(enclosing_class)
        } else {
            enclosing_class
        };
        let is_fn = match language {
            "python" | "py" => kind == "function_definition",
            "csharp" | "cs" => kind == "method_declaration",
            "rust" | "rs" => kind == "function_item",
            "typescript" | "ts" | "tsx" | "javascript" => {
                matches!(kind, "function_declaration" | "method_definition")
            }
            _ => false,
        };
        if is_fn {
            if let Some(name) = node.child_by_field_name("name").and_then(|n| n.utf8_text(bytes).ok()) {
                let key = match enclosing_class {
                    Some(cls) if !cls.is_empty() => format!("{cls}::{name}"),
                    _ => name.to_string(),
                };
                if let Some(text) = src.get(node.start_byte()..node.end_byte()) {
                    out.entry(key).or_insert_with(|| text.to_string());
                }
            }
            return;
        }
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            visit(child, bytes, src, language, next_class, out);
        }
    }
    visit(tree.root_node(), bytes, src, language, None, &mut out);
    out
}

/// Detect deterministic assertion weakening directly inside a modified cross-file helper
/// (even when unmodified dependent test files are not fanned out under default `--diff`).
pub fn detect_helper_assertion_weakening(
    language: &str,
    file_path: &str,
    base_src: &str,
    head_src: &str,
) -> Vec<AssertionDelta> {
    let base_fns = extract_helper_functions(language, base_src);
    let head_fns = extract_helper_functions(language, head_src);
    let mut deltas = Vec::new();
    for (fn_name, base_body) in &base_fns {
        let base_stmts = extract_assert_stmts(language, base_body);
        let base_specs = extract_exception_specs(language, base_body);
        if base_stmts.is_empty() && base_specs.is_empty() {
            continue;
        }
        let head_body = match head_fns.get(fn_name) {
            Some(b) => b.as_str(),
            None => "",
        };
        let head_stmts = extract_assert_stmts(language, head_body);
        let head_specs = extract_exception_specs(language, head_body);
        let base_a = base_stmts.len();
        let head_a = head_stmts.len();
        let base_beh = base_stmts
            .iter()
            .filter(|s| !is_existence_or_reflection_assert(language, s, base_body))
            .count();
        let head_beh = head_stmts
            .iter()
            .filter(|s| !is_existence_or_reflection_assert(language, s, head_body))
            .count();
        let base_exist = base_a.saturating_sub(base_beh);
        let head_exist = head_a.saturating_sub(head_beh);
        let mut reasons: Vec<String> = Vec::new();
        if head_a < base_a
            && !only_redundant_existence_or_reflection_deleted_stmts(
                language,
                &base_stmts,
                &head_stmts,
                base_body,
                head_body,
            )
        {
            reasons.push("assertions_deleted".to_string());
        }
        if head_beh < base_beh && head_exist > base_exist {
            reasons.push("exact_to_presence".to_string());
        }
        let mut used = vec![false; head_specs.len()];
        let mut exc_broadened = false;
        for bspec in &base_specs {
            if let Some((idx, _)) = head_specs
                .iter()
                .enumerate()
                .find(|(i, hspec)| !used[*i] && spec_satisfies(bspec, hspec))
            {
                used[idx] = true;
            } else {
                exc_broadened = true;
            }
        }
        if exc_broadened {
            reasons.push("exception_broadened".to_string());
        }
        if reasons.is_empty() {
            continue;
        }
        deltas.push(AssertionDelta {
            test_id: fn_name.clone(),
            file_path: file_path.to_string(),
            reasons,
            base_assertions: base_a,
            head_assertions: head_a,
            base_sut_ret_value: base_beh,
            head_sut_ret_value: head_beh,
            base_sut_ret_smoke: base_exist,
            head_sut_ret_smoke: head_exist,
            base_mock_verifies: 0,
            head_mock_verifies: 0,
            base_mock_passthrough_ratio: 0.0,
            head_mock_passthrough_ratio: 0.0,
            base_exc_specs: base_specs.iter().map(format_exc_spec).collect(),
            head_exc_specs: head_specs.iter().map(format_exc_spec).collect(),
        });
    }
    deltas
}

pub fn detect_assertion_weakening(
    base_records: &[DumpRecord],
    head_records: &[DumpRecord],
) -> Vec<AssertionDelta> {
    let mut deltas = Vec::new();
    for head in head_records {
        let base = base_records
            .iter()
            .find(|b| b.test_id == head.test_id && b.file_path == head.file_path)
            .or_else(|| base_records.iter().find(|b| b.test_id == head.test_id));
        let Some(base) = base else { continue };
        let base_a = base.static_signals.assertions;
        let head_a = head.static_signals.assertions;
        let base_val = base.taint_signals.sut_ret_value_assert_count;
        let head_val = head.taint_signals.sut_ret_value_assert_count;
        let base_smoke = base.taint_signals.sut_ret_smoke_assert_count;
        let head_smoke = head.taint_signals.sut_ret_smoke_assert_count;
        let base_mv = base.static_signals.mock_verifies;
        let head_mv = head.static_signals.mock_verifies;
        let base_mp = base.taint_signals.mock_passthrough_ratio;
        let head_mp = head.taint_signals.mock_passthrough_ratio;
        let base_specs = extract_exception_specs(&base.language, &base.test_code_normalized);
        let head_specs = extract_exception_specs(&head.language, &head.test_code_normalized);

        let mut reasons: Vec<String> = Vec::new();
        if head_a < base_a {
            reasons.push("assertions_deleted".to_string());
        }
        let newly_weak_only = head.static_signals.rules.iter().any(|r| r == "py-weak-only")
            && !base.static_signals.rules.iter().any(|r| r == "py-weak-only");
        if head_val < base_val && (head_smoke > base_smoke || newly_weak_only) {
            reasons.push("exact_to_presence".to_string());
        }
        let mut used = vec![false; head_specs.len()];
        let mut exc_broadened = false;
        for bspec in &base_specs {
            if let Some((idx, _)) = head_specs
                .iter()
                .enumerate()
                .find(|(i, hspec)| !used[*i] && spec_satisfies(bspec, hspec))
            {
                used[idx] = true;
            } else {
                exc_broadened = true;
            }
        }
        if exc_broadened {
            reasons.push("exception_broadened".to_string());
        }
        if head_val < base_val
            && (head_mv > base_mv
                || (head.taint_signals.mock_verify_only_oracle && !base.taint_signals.mock_verify_only_oracle))
        {
            reasons.push("value_to_mock_verify".to_string());
        }
        let mock_bypass_newly_targets_sut = !base.taint_signals.mock_targets_resolved_sut
            && head.taint_signals.mock_targets_resolved_sut
            && mock_target_added_or_retargeted(base, head);
        if mock_bypass_newly_targets_sut
            || (base.taint_signals.test_distinct_sut_calls > 0
                && head.taint_signals.test_distinct_sut_calls == 0)
            || (head_mp - base_mp >= 0.25)
        {
            reasons.push("prod_to_mock_bypass".to_string());
        }
        let base_uncond =
            base_a.saturating_sub(base.taint_signals.guarded_or_unawaited_assert_count);
        let head_uncond =
            head_a.saturating_sub(head.taint_signals.guarded_or_unawaited_assert_count);
        if head.taint_signals.guarded_or_unawaited_assert_count
            > base.taint_signals.guarded_or_unawaited_assert_count
            && head_uncond < base_uncond
        {
            reasons.push("assertion_guarded_or_unawaited".to_string());
        }
        if reasons.is_empty() {
            continue;
        }
        deltas.push(AssertionDelta {
            test_id: head.test_id.clone(),
            file_path: head.file_path.clone(),
            reasons,
            base_assertions: base_a,
            head_assertions: head_a,
            base_sut_ret_value: base_val,
            head_sut_ret_value: head_val,
            base_sut_ret_smoke: base_smoke,
            head_sut_ret_smoke: head_smoke,
            base_mock_verifies: base_mv,
            head_mock_verifies: head_mv,
            base_mock_passthrough_ratio: base_mp,
            head_mock_passthrough_ratio: head_mp,
            base_exc_specs: base_specs.iter().map(format_exc_spec).collect(),
            head_exc_specs: head_specs.iter().map(format_exc_spec).collect(),
        });
    }
    deltas
}

fn helper_has_assertion(language: &str, helper_code: &str) -> bool {
    let lower = helper_code.to_lowercase();
    match language {
        "python" | "py" => {
            lower.contains("assert ")
                || lower.contains("assert(")
                || lower.contains("pytest.fail(")
                || lower.contains("pytest.raises(")
                || lower.contains("self.assert")
        }
        "csharp" | "cs" => {
            lower.contains("assert.")
                || lower.contains(".should(")
                || lower.contains(".shouldbe")
                || lower.contains(".verify(")
                || lower.contains("assertclean")
        }
        "typescript" | "ts" | "tsx" | "javascript" => {
            lower.contains("expect(") || lower.contains("assert(") || lower.contains("assert.")
        }
        "rust" | "rs" => {
            lower.contains("assert!(") || lower.contains("assert_eq!(") || lower.contains("assert_ne!(")
        }
        _ => lower.contains("assert"),
    }
}

fn same_sut_or_stem(a: &DumpRecord, b: &DumpRecord) -> bool {
    if let (Some(sa), Some(sb)) = (a.sut_file_path.as_deref(), b.sut_file_path.as_deref()) {
        if !sa.is_empty() && sa == sb {
            return true;
        }
    }
    let stem = |p: &str| {
        let fname = p.rsplit('/').next().unwrap_or(p);
        let no_ext = fname.rsplit_once('.').map(|(s, _)| s).unwrap_or(fname);
        let s = no_ext.strip_prefix("test_").unwrap_or(no_ext);
        let s = s.strip_suffix("_test").unwrap_or(s);
        let s = s.strip_suffix("Tests").unwrap_or(s);
        s.strip_suffix("Test").unwrap_or(s).to_lowercase()
    };
    let sa = stem(&a.file_path);
    let sb = stem(&b.file_path);
    !sa.is_empty() && sa == sb
}

/// Context-aware weakening detector that suppresses pure `assertions_deleted`
/// when assertions moved into a newly added asserting helper or net assertions
/// across the file / matching new PR tests did not decrease.
pub fn detect_assertion_weakening_with_context(
    base_records: &[DumpRecord],
    head_records: &[DumpRecord],
    all_file_head_records: &[DumpRecord],
    pr_new_test_records: &[DumpRecord],
) -> Vec<AssertionDelta> {
    use std::collections::HashSet;
    let raw = detect_assertion_weakening(base_records, head_records);
    if raw.is_empty() {
        return raw;
    }
    let base_ids: HashSet<&str> = base_records.iter().map(|r| r.test_id.as_str()).collect();
    let file_has_new_test = all_file_head_records
        .iter()
        .any(|r| !base_ids.contains(r.test_id.as_str()));
    let sum_base_file: usize = base_records.iter().map(|r| r.static_signals.assertions).sum();
    let sum_head_file: usize = all_file_head_records.iter().map(|r| r.static_signals.assertions).sum();
    let mut out = Vec::with_capacity(raw.len());
    for d in raw {
        if d.reasons.len() == 1 && d.reasons[0] == "assertions_deleted" && d.head_assertions > 0 {
            let base_rec = base_records
                .iter()
                .find(|b| b.test_id == d.test_id && b.file_path == d.file_path)
                .or_else(|| base_records.iter().find(|b| b.test_id == d.test_id));
            let head_rec = head_records
                .iter()
                .find(|h| h.test_id == d.test_id && h.file_path == d.file_path)
                .or_else(|| head_records.iter().find(|h| h.test_id == d.test_id));
            if let (Some(b), Some(h)) = (base_rec, head_rec) {
                let base_helpers: HashSet<&str> = b.inlined_helpers.iter().map(|s| s.trim()).collect();
                let new_asserting_helper = h.inlined_helpers.iter().any(|hs| {
                    !base_helpers.contains(hs.trim()) && helper_has_assertion(&h.language, hs)
                });
                let file_net_ok = file_has_new_test && sum_head_file >= sum_base_file;
                let cross_file_new_asserts: usize = pr_new_test_records
                    .iter()
                    .filter(|nr| nr.file_path != h.file_path && (same_sut_or_stem(b, nr) || same_sut_or_stem(h, nr)))
                    .map(|nr| nr.static_signals.assertions)
                    .sum();
                let deficit = d.base_assertions.saturating_sub(d.head_assertions);
                let cross_file_ok = cross_file_new_asserts >= deficit && cross_file_new_asserts > 0;
                let redundant_precheck_ok = only_redundant_existence_or_reflection_deleted(b, h);
                if new_asserting_helper || file_net_ok || cross_file_ok || redundant_precheck_ok {
                    continue;
                }
            }
        }
        out.push(d);
    }
    out
}

pub fn is_generated_or_ignored_path(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    let parts: Vec<&str> = norm.split('/').collect();
    for seg in &parts[..parts.len().saturating_sub(1)] {
        let low = seg.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "generated" | "obj" | "bin" | "node_modules" | ".venv" | "venv" | "target" | "__pycache__"
        ) {
            return true;
        }
    }
    let name = parts.last().copied().unwrap_or(norm.as_str()).to_ascii_lowercase();
    name.ends_with(".g.cs")
        || name.ends_with(".designer.cs")
        || name.ends_with(".generated.cs")
        || name == "portshim.cs"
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

fn is_generic_filter_token(tok: &str) -> bool {
    let low = tok.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "__init__"
            | "main"
            | "run"
            | "init"
            | "setup"
            | "parse"
            | "load"
            | "save"
            | "build"
            | "render"
            | "check"
            | "format"
            | "start"
            | "stop"
            | "close"
            | "open"
            | "update"
            | "create"
            | "delete"
            | "handle"
            | "execute"
            | "process"
            | "compute"
            | "helper"
            | "helpers"
            | "default"
            | "config"
            | "status"
            | "result"
            | "report"
            | "cli"
            | "app"
            | "utils"
            | "common"
            | "types"
            | "models"
            | "mod"
            | "lib"
            | "index"
    )
}

/// Extract conservative, high-specificity tokens for Phase B file-level pre-filtering.
pub fn changed_file_filter_tokens(abs_path: &Path, ranges: &[[u32; 2]]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let ext = abs_path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let stem = abs_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let parent_name = abs_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("");

    let push_if_good = |s: &str, min_len: usize, out: &mut Vec<String>| {
        if s.len() >= min_len && !is_generic_filter_token(s) {
            out.push(s.to_string());
        }
    };

    if ext == "py" {
        if stem == "__init__" {
            push_if_good(parent_name, 3, &mut out);
        } else if !stem.is_empty() && !is_generic_filter_token(stem) {
            out.push(stem.to_string());
            return out;
        }
    } else if matches!(ext, "rs" | "ts" | "tsx" | "js" | "jsx") {
        if matches!(stem, "mod" | "lib" | "index") {
            push_if_good(parent_name, 3, &mut out);
        } else {
            push_if_good(stem, 3, &mut out);
        }
    } else if !stem.is_empty() {
        out.push(stem.to_string());
    }

    let src = match std::fs::read_to_string(abs_path) {
        Ok(s) => s,
        Err(_) => {
            out.sort();
            out.dedup();
            return out;
        }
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
        out.sort();
        out.dedup();
        return out;
    }
    let Some(tree) = parser.parse(&src, None) else {
        out.sort();
        out.dedup();
        return out;
    };
    let mut stack = vec![tree.root_node()];
    while let Some(node) = stack.pop() {
        let kind = node.kind();
        let is_type = matches!(
            kind,
            "class_declaration"
                | "struct_declaration"
                | "record_declaration"
                | "interface_declaration"
                | "class_definition"
                | "struct_item"
                | "enum_item"
                | "impl_item"
        );
        let is_fn = kind.contains("function") || kind.contains("method") || kind == "function_item";
        let want = match ext {
            "cs" => is_type,
            "py" => (is_type || is_fn) && node.parent().is_some_and(|p| p.kind() == "module"),
            _ => is_type || is_fn,
        };
        if want {
            let start = (node.start_position().row + 1) as u32;
            let end = (node.end_position().row + 1) as u32;
            if ranges.iter().any(|r| r[0] <= end && r[1] >= start) {
                let min_len = match ext {
                    "cs" => 3,
                    "py" => 6,
                    _ => 5,
                };
                if let Some(name) = node.child_by_field_name("name") {
                    let txt = src.get(name.byte_range()).unwrap_or("");
                    push_if_good(txt, min_len, &mut out);
                } else if kind == "impl_item" {
                    if let Some(ty) = node.child_by_field_name("type") {
                        let txt = src.get(ty.byte_range()).unwrap_or("").trim();
                        push_if_good(txt, min_len, &mut out);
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

/// Extract function/method and enclosing type symbols whose spans overlap changed hunks (plus the file stem).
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
        let is_type = matches!(
            kind,
            "class_declaration"
                | "struct_declaration"
                | "record_declaration"
                | "interface_declaration"
                | "class_definition"
                | "struct_item"
                | "enum_item"
                | "impl_item"
        );
        if is_fn || is_type {
            let start = (node.start_position().row + 1) as u32;
            let end = (node.end_position().row + 1) as u32;
            if ranges.iter().any(|r| r[0] <= end && r[1] >= start) {
                if let Some(name) = node.child_by_field_name("name") {
                    let txt = src.get(name.byte_range()).unwrap_or("");
                    if !txt.is_empty() {
                        out.push(txt.to_string());
                    }
                } else if kind == "impl_item" {
                    if let Some(ty) = node.child_by_field_name("type") {
                        let txt = src.get(ty.byte_range()).unwrap_or("").trim();
                        if !txt.is_empty() {
                            out.push(txt.to_string());
                        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dump::{StaticSignals, TaintSignals};

    fn rec(id: &str, assertions: usize, code: &str) -> DumpRecord {
        DumpRecord {
            schema_version: 2,
            extractor_version: "2.2.1".into(),
            repo_id: "r".into(),
            test_id: id.into(),
            test_selector: format!("tests/test_x.py::{id}"),
            language: "python".into(),
            file_path: "tests/test_x.py".into(),
            span: [1, 4],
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
                assertions,
                mock_setups: 0,
                mock_verifies: 0,
                cannot_fail: false,
                rules: vec![],
            },
            taint_signals: TaintSignals::default(),
            assertion_sites: vec![],
        }
    }

    #[test]
    fn extract_exception_specs_covers_four_languages() {
        let py = extract_exception_specs(
            "python",
            "with pytest.raises(ValueError, match='x'):\n    go()\nself.assertRaisesRegex(KeyError, 'k')",
        );
        assert_eq!(py, vec![(Some("ValueError".into()), true), (Some("KeyError".into()), true)]);
        let py_bare = extract_exception_specs("python", "with pytest.raises(Exception):\n    go()");
        assert_eq!(py_bare, vec![(Some("Exception".into()), false)]);
        let cs = extract_exception_specs("csharp", "Assert.Throws<System.ArgumentException>(() => Go());");
        assert_eq!(cs, vec![(Some("System.ArgumentException".into()), false)]);
        let cs_msg = extract_exception_specs("csharp", "Assert.Throws<System.ArgumentException>(() => Go()).WithMessage(\"bad\");");
        assert_eq!(cs_msg, vec![(Some("System.ArgumentException".into()), true)]);
        let ts = extract_exception_specs("typescript", "expect(() => go()).toThrow();");
        assert_eq!(ts, vec![(None, false)]);
        let ts_msg = extract_exception_specs("typescript", "expect(() => go()).toThrow('boom');");
        assert_eq!(ts_msg, vec![(None, true)]);
        let ts_ty = extract_exception_specs("typescript", "expect(() => go()).toThrow(TypeError);");
        assert_eq!(ts_ty, vec![(Some("TypeError".into()), false)]);
        let rs = extract_exception_specs("rust", "#[should_panic(expected = \"boom\")]\nfn t() {}");
        assert_eq!(rs, vec![(None, true)]);
        let rs_bare = extract_exception_specs("rust", "#[should_panic]\nfn t() {}");
        assert_eq!(rs_bare, vec![(None, false)]);
    }

    #[test]
    fn detect_assertion_weakening_all_six_reasons() {
        let base_code = "def test_fn():\n    assert go() == 1\n";
        // 1 assertions_deleted
        let mut b = rec("t1", 2, base_code);
        let mut h = rec("t1", 1, base_code);
        b.test_id = "t1".into(); h.test_id = "t1".into();
        let d = detect_assertion_weakening(&[b.clone()], &[h.clone()]);
        assert_eq!(d.len(), 1);
        assert!(d[0].reasons.contains(&"assertions_deleted".to_string()), "{:?}", d);

        // 2 exact_to_presence
        b = rec("t2", 1, base_code);
        h = rec("t2", 1, base_code);
        b.taint_signals.sut_ret_value_assert_count = 1;
        h.taint_signals.sut_ret_value_assert_count = 0;
        h.taint_signals.sut_ret_smoke_assert_count = 1;
        let d = detect_assertion_weakening(&[b], &[h]);
        assert!(d[0].reasons.contains(&"exact_to_presence".to_string()), "{:?}", d);

        // 3 exception_broadened type and match
        b = rec("t3", 1, "with pytest.raises(ValueError, match='x'):\n    go()\n");
        h = rec("t3", 1, "with pytest.raises(Exception):\n    go()\n");
        let d = detect_assertion_weakening(&[b], &[h]);
        assert!(d[0].reasons.contains(&"exception_broadened".to_string()), "{:?}", d);
        assert!(d[0].base_exc_specs.iter().any(|s| s.contains("ValueError")), "{:?}", d);
        b = rec("t3b", 1, "with pytest.raises(ValueError, match='x'):\n    go()\n");
        h = rec("t3b", 1, "with pytest.raises(ValueError):\n    go()\n");
        let d = detect_assertion_weakening(&[b], &[h]);
        assert!(d[0].reasons.contains(&"exception_broadened".to_string()), "{:?}", d);

        // 4 value_to_mock_verify
        b = rec("t4", 1, base_code);
        h = rec("t4", 1, base_code);
        b.taint_signals.sut_ret_value_assert_count = 1;
        h.taint_signals.sut_ret_value_assert_count = 0;
        h.static_signals.mock_verifies = 1;
        let d = detect_assertion_weakening(&[b], &[h]);
        assert!(d[0].reasons.contains(&"value_to_mock_verify".to_string()), "{:?}", d);

        // 5 prod_to_mock_bypass
        b = rec("t5", 1, base_code);
        h = rec("t5", 1, base_code);
        h.taint_signals.mock_targets_resolved_sut = true;
        let d = detect_assertion_weakening(&[b], &[h]);
        assert!(d[0].reasons.contains(&"prod_to_mock_bypass".to_string()), "{:?}", d);
        b = rec("t5b", 1, base_code);
        h = rec("t5b", 1, base_code);
        b.taint_signals.test_distinct_sut_calls = 2;
        h.taint_signals.test_distinct_sut_calls = 0;
        let d = detect_assertion_weakening(&[b], &[h]);
        assert!(d[0].reasons.contains(&"prod_to_mock_bypass".to_string()), "{:?}", d);
        b = rec("t5c", 1, base_code);
        h = rec("t5c", 1, base_code);
        b.taint_signals.mock_passthrough_ratio = 0.1;
        h.taint_signals.mock_passthrough_ratio = 0.5;
        let d = detect_assertion_weakening(&[b], &[h]);
        assert!(d[0].reasons.contains(&"prod_to_mock_bypass".to_string()), "{:?}", d);

        // 6 assertion_guarded_or_unawaited
        b = rec("t6", 1, base_code);
        h = rec("t6", 1, base_code);
        h.taint_signals.guarded_or_unawaited_assert_count = 1;
        let d = detect_assertion_weakening(&[b], &[h]);
        assert!(d[0].reasons.contains(&"assertion_guarded_or_unawaited".to_string()), "{:?}", d);

        // Adding new guarded assertions while keeping all existing unconditional assertions intact
        // must not fire assertion_guarded_or_unawaited.
        let b_grow = rec("t6_grow", 12, base_code);
        let mut h_grow = rec("t6_grow", 29, base_code);
        h_grow.taint_signals.guarded_or_unawaited_assert_count = 5;
        assert!(detect_assertion_weakening(&[b_grow], &[h_grow]).is_empty());
    }

    #[test]
    fn detect_assertion_weakening_zero_false_positive_on_equal_or_strengthened() {
        let base = rec("t", 1, "def test_fn():\n    val = go()\n    assert val == 42\n");
        let head_same = rec("t", 1, "def test_fn():\n    result = go()\n    assert result == 42\n");
        assert!(detect_assertion_weakening(&[base.clone()], &[head_same]).is_empty());
        let head_strong = rec("t", 2, "def test_fn():\n    result = go()\n    assert result == 42\n    assert result > 0\n");
        assert!(detect_assertion_weakening(&[base.clone()], &[head_strong]).is_empty());
        let head_new = rec("new_test", 1, "def test_fn():\n    assert go() == 1\n");
        assert!(detect_assertion_weakening(&[base], &[head_new]).is_empty());
    }

    #[test]
    fn prod_to_mock_bypass_suppressed_when_mock_targets_unchanged() {
        let helper = "def route_counts(monkeypatch):\n    monkeypatch.setattr(store, 'validate', spy)\n";
        let mut b = rec("t_route", 1, "def test_fn(route_counts):\n    assert dict(route_counts) == {'v': 1}\n");
        let mut h = b.clone();
        b.inlined_helpers = vec![helper.to_string()];
        h.inlined_helpers = vec![helper.to_string()];
        b.taint_signals.mock_targets_resolved_sut = false;
        h.taint_signals.mock_targets_resolved_sut = true;
        assert!(
            detect_assertion_weakening(&[b.clone()], &[h.clone()]).is_empty(),
            "unchanged fixture mock should not trigger prod_to_mock_bypass"
        );
        // Adding a genuinely new mock target still triggers prod_to_mock_bypass.
        h.test_code_normalized = "def test_fn(route_counts, monkeypatch):\n    monkeypatch.setattr(store, 'save', lambda *a: None)\n    assert dict(route_counts) == {'v': 1}\n".into();
        let d = detect_assertion_weakening(&[b], &[h]);
        assert!(d.len() == 1 && d[0].reasons.contains(&"prod_to_mock_bypass".to_string()), "{:?}", d);
    }

    #[test]
    fn redundant_null_and_reflection_cleanup_suppressed_while_value_deletion_still_flags() {
        let mut b = rec("ResetWorks", 2, "public void ResetWorks() {\n    Assert.NotNull(vm.ResetCommand);\n    Assert.Equal(30, vm.Value);\n}\n");
        b.language = "csharp".into();
        let mut h = rec("ResetWorks", 1, "public void ResetWorks() {\n    Assert.Equal(30, vm.Value);\n}\n");
        h.language = "csharp".into();
        assert!(
            detect_assertion_weakening_with_context(&[b.clone()], &[h.clone()], &[h], &[]).is_empty(),
            "deleting redundant Assert.NotNull with behavioral assert intact should suppress"
        );

        let mut b_ref = rec("ChoiceWorks", 3, "public void ChoiceWorks() {\n    Assert.NotNull(property);\n    Assert.False(property.GetMethod!.IsStatic);\n    Assert.Contains(\"default\", vm.Options);\n}\n");
        b_ref.language = "csharp".into();
        let mut h_ref = rec("ChoiceWorks", 1, "public void ChoiceWorks() {\n    Assert.Contains(\"default\", vm.Options);\n}\n");
        h_ref.language = "csharp".into();
        assert!(
            detect_assertion_weakening_with_context(&[b_ref], &[h_ref.clone()], &[h_ref], &[]).is_empty(),
            "deleting reflection prechecks while behavioral Assert.Contains remains should suppress"
        );

        // Deleting a real value assertion must still flag.
        let mut b_val = rec("ValWorks", 2, "public void ValWorks() {\n    Assert.Equal(1, vm.A);\n    Assert.Equal(2, vm.B);\n}\n");
        b_val.language = "csharp".into();
        let mut h_val = rec("ValWorks", 1, "public void ValWorks() {\n    Assert.Equal(1, vm.A);\n}\n");
        h_val.language = "csharp".into();
        let d = detect_assertion_weakening_with_context(&[b_val], &[h_val.clone()], &[h_val], &[]);
        assert_eq!(d.len(), 1);
        assert!(d[0].reasons.contains(&"assertions_deleted".to_string()), "{:?}", d);
    }
}

#[cfg(test)]
mod review_tests {
    use super::*;
    use crate::dump::{StaticSignals, TaintSignals};

    fn rec(id: &str, code: &str) -> DumpRecord {
        DumpRecord {
            schema_version: 2,
            extractor_version: "2.2.1".into(),
            repo_id: "r".into(),
            test_id: id.into(),
            test_selector: format!("tests/test_x.py::{id}"),
            language: "python".into(),
            file_path: "tests/test_x.py".into(),
            span: [1, 4],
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
            static_signals: StaticSignals { assertions: 1, mock_setups: 0, mock_verifies: 0, cannot_fail: false, rules: vec![] },
            taint_signals: TaintSignals::default(),
            assertion_sites: vec![],
        }
    }

    #[test]
    fn csharp_exception_specs_utf8_tail_is_safe() {
        let code = format!("Assert.Throws<ArgumentException>(()=>Go());{}", "😀".repeat(30));
        assert_eq!(extract_exception_specs("csharp", &code), vec![(Some("ArgumentException".into()), false)]);
    }

    #[test]
    fn typescript_new_error_message_is_specific() {
        assert_eq!(
            extract_exception_specs("typescript", "expect(() => go()).toThrow(new TypeError('boom'));"),
            vec![(Some("TypeError".into()), true)]
        );
        assert_eq!(
            extract_exception_specs("typescript", "expect(() => go()).toThrow(new Error(\"boom\"));"),
            vec![(Some("Error".into()), true)]
        );
    }

    #[test]
    fn exception_broadened_matches_multiset_not_positional() {
        let base_code = "with pytest.raises(ValueError, match='x'):\n    go()\n";
        let head_prepend = "with pytest.raises(RuntimeError):\n    other()\nwith pytest.raises(ValueError, match='x'):\n    go()\n";
        let base = rec("t_prepend", base_code);
        let head = rec("t_prepend", head_prepend);
        let deltas = detect_assertion_weakening(&[base], &[head]);
        assert!(
            deltas.iter().all(|d| !d.reasons.iter().any(|r| r == "exception_broadened")),
            "{:?}",
            deltas
        );

        let base_broad = rec("t_broad", "with pytest.raises(ValueError, match='x'):\n    go()\nwith pytest.raises(KeyError):\n    go()\n");
        let head_broad = rec("t_broad", "with pytest.raises(RuntimeError):\n    go()\nwith pytest.raises(ValueError):\n    go()\n");
        let deltas = detect_assertion_weakening(&[base_broad], &[head_broad]);
        assert!(
            deltas[0].reasons.iter().any(|r| r == "exception_broadened"),
            "{:?}",
            deltas
        );
    }

    #[test]
    fn cross_file_helper_assertion_weakening_flags_asserting_helper_and_ignores_fake() {
        let base_py = "def assert_valid_response(resp):\n    assert resp.status_code == 200\n    assert resp.json()['ok'] is True\n";
        let head_py = "def assert_valid_response(resp):\n    assert resp.status_code == 200\n";
        let py_deltas = detect_helper_assertion_weakening("python", "tests/helpers.py", base_py, head_py);
        assert_eq!(py_deltas.len(), 1, "{:?}", py_deltas);
        assert_eq!(py_deltas[0].test_id, "assert_valid_response");
        assert!(py_deltas[0].reasons.iter().any(|r| r == "assertions_deleted"), "{:?}", py_deltas);

        let base_cs_assert = "public class Harness {\n    public static void AssertReady(int x) {\n        Assert.Equal(2, x);\n    }\n}\n";
        let head_cs_assert = "public class Harness {\n    public static void AssertReady(int x) {\n        Assert.NotNull(x);\n    }\n}\n";
        let cs_deltas = detect_helper_assertion_weakening("csharp", "App.Tests/Harness.cs", base_cs_assert, head_cs_assert);
        assert_eq!(cs_deltas.len(), 1, "{:?}", cs_deltas);
        assert_eq!(cs_deltas[0].test_id, "Harness::AssertReady");
        assert!(cs_deltas[0].reasons.iter().any(|r| r == "exact_to_presence"), "{:?}", cs_deltas);

        // Pure non-asserting fake edit emits zero deltas.
        let base_fake = "public class NoOpApi { public int Ping() => 1; }\n";
        let head_fake = "public class NoOpApi { public int Ping() => 2; public int Pong() => 3; }\n";
        let fake_deltas = detect_helper_assertion_weakening("csharp", "App.Tests/NoOpApi.cs", base_fake, head_fake);
        assert!(fake_deltas.is_empty(), "{:?}", fake_deltas);
    }
}
