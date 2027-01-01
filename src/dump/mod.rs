#![warn(clippy::all)]

mod csharp;
pub mod fields;
mod python;
mod rust;
pub mod rollup;
mod taint;
mod typescript;

pub use taint::TaintSignals;

use crate::discover::discover_all_files;
use crate::rules::ToolError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::Path;
use tree_sitter::Node;

fn default_extractor_version() -> String {
    "2.1".to_string()
}

pub const CURRENT_EXTRACTOR_VERSION: &str = "3.2";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssertionSite {
    pub file: String,
    pub line_span: [usize; 2],
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_group_id: Option<u32>,
    #[serde(default)]
    pub inside_raises_body: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DumpRecord {
    pub schema_version: u32,
    #[serde(default = "default_extractor_version")]
    pub extractor_version: String,
    pub repo_id: String,
    pub test_id: String,
    pub test_selector: String,
    pub language: String,
    pub file_path: String,
    pub span: [usize; 2],
    pub test_code_normalized: String,
    #[serde(default)]
    pub inlined_helpers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub helper_line_spans: Vec<[usize; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff_reason: Option<String>,
    #[serde(default)]
    pub resolved_sut: Vec<SutEntry>,
    #[serde(default)]
    pub resolved_sut_callees: Vec<SutEntry>,
    #[serde(default)]
    pub module_ids: Vec<String>,
    #[serde(default)]
    pub module_id: String,
    #[serde(default)]
    pub module_resolved: bool,
    #[serde(default)]
    pub sut_file_path: Option<String>,
    #[serde(default)]
    pub sut_line_span: Option<[usize; 2]>,
    pub static_signals: StaticSignals,
    #[serde(default)]
    pub taint_signals: TaintSignals,
    #[serde(default)]
    pub assertion_sites: Vec<AssertionSite>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SutEntry {
    pub path: String,
    pub symbol: String,
    pub code: String,
    pub line_span: [usize; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StaticSignals {
    pub assertions: usize,
    pub mock_setups: usize,
    pub mock_verifies: usize,
    pub cannot_fail: bool,
    #[serde(default)]
    pub rules: Vec<String>,
}

/// Upgrade an existing DumpRecord in-place to v2.1 (`948a3c9`) static + taint semantics.
/// Preserves raw test/SUT code, spans, IDs, and rules while filtering non-prod C# SUTs
/// and recomputing C#/Rust static_signals and all-language taint_signals.
pub fn reextract_record(rec: &mut DumpRecord) {
    match rec.language.as_str() {
        "csharp" => {
            rec.resolved_sut.retain(|s| !python::is_non_production_cs(&s.path));
            rec.resolved_sut_callees.retain(|s| !python::is_non_production_cs(&s.path));
            if let Some(sfp) = rec.sut_file_path.as_deref() {
                if python::is_non_production_cs(sfp) {
                    if let Some(first) = rec.resolved_sut.first() {
                        rec.sut_file_path = Some(first.path.clone());
                        rec.sut_line_span = Some(first.line_span);
                    } else {
                        rec.sut_file_path = None;
                        rec.sut_line_span = None;
                    }
                }
            }
            if let Some((a, ms, mv, cf)) = csharp::recompute_cs_static_signals(&rec.test_code_normalized) {
                rec.static_signals.assertions = a;
                rec.static_signals.mock_setups = ms;
                rec.static_signals.mock_verifies = mv;
                rec.static_signals.cannot_fail = cf;
            }
        }
        "rust" => {
            if let Some(ss) = rust::recompute_rust_static_signals(&rec.test_code_normalized, &rec.inlined_helpers) {
                rec.static_signals.assertions = ss.assertions;
                rec.static_signals.mock_setups = ss.mock_setups;
                rec.static_signals.mock_verifies = ss.mock_verifies;
                rec.static_signals.cannot_fail = ss.cannot_fail;
            }
        }
        _ => {}
    }
    rec.taint_signals = taint::compute_taint_signals(
        &rec.language,
        &rec.test_code_normalized,
        &rec.inlined_helpers,
        &rec.resolved_sut,
        &rec.resolved_sut_callees,
        rec.sut_file_path.as_deref(),
        &rec.static_signals,
    );
    rec.extractor_version = CURRENT_EXTRACTOR_VERSION.to_string();
}

pub(super) fn collect_node_ranges(root: Node, kind: &str) -> Vec<(usize, usize)> {
    collect_node_ranges_multi(root, &[kind])
}

pub(super) fn collect_node_ranges_multi(root: Node, kinds: &[&str]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if kinds.contains(&n.kind()) {
            out.push((n.start_byte(), n.end_byte()));
        }
        let mut cur = n.walk();
        for c in n.children(&mut cur) {
            stack.push(c);
        }
    }
    out.sort();
    out
}

pub(super) fn named_noncomment<'t>(n: Node<'t>) -> Vec<Node<'t>> {
    let mut out = Vec::new();
    let mut cur = n.walk();
    for c in n.named_children(&mut cur) {
        if !matches!(c.kind(), "comment" | "line_comment" | "block_comment" | "line_continuation") {
            out.push(c);
        }
    }
    out
}

pub(super) fn slice_without(
    source: &str,
    start: usize,
    end: usize,
    ranges: &[(usize, usize)],
) -> String {
    let mut rs: Vec<(usize, usize)> = ranges
        .iter()
        .filter_map(|(a, b)| {
            let s = (*a).max(start);
            let e = (*b).min(end);
            if e > s {
                Some((s, e))
            } else {
                None
            }
        })
        .collect();
    rs.sort();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in rs {
        if let Some(last) = merged.last_mut() {
            if a <= last.1 {
                last.1 = last.1.max(b);
                continue;
            }
        }
        merged.push((a, b));
    }
    let mut out = String::new();
    let mut pos = start;
    for (a, b) in merged {
        if a > pos {
            out.push_str(&source[pos..a]);
        }
        pos = b.max(pos);
    }
    if pos < end {
        out.push_str(&source[pos..end]);
    }
    out
}

pub(super) fn walk_tree_nodes<'a>(root: Node<'a>) -> Vec<Node<'a>> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        out.push(n);
        let mut cur = n.walk();
        let children: Vec<Node> = n.children(&mut cur).collect();
        for c in children.into_iter().rev() {
            stack.push(c);
        }
    }
    out
}

pub(super) fn node_text<'a>(n: &Node, src: &'a str) -> &'a str {
    &src[n.byte_range()]
}

pub(super) fn line_span(n: Node) -> [usize; 2] {
    let start = n.start_position().row + 1;
    let end_pos = n.end_position();
    let end = if end_pos.column == 0 && end_pos.row > n.start_position().row {
        end_pos.row
    } else {
        end_pos.row + 1
    };
    [start, end.max(start)]
}

pub(super) fn is_thin_wrapper(code: &str) -> bool {
    let n = code.lines().filter(|l| !l.trim().is_empty()).count();
    n > 0 && n <= 12
}

pub(super) fn cap_callees(
    resolved_sut: &[SutEntry],
    mut callees: Vec<SutEntry>,
) -> Vec<SutEntry> {
    let existing: HashSet<(String, String)> = resolved_sut
        .iter()
        .map(|e| (e.path.clone(), e.symbol.clone()))
        .collect();
    let mut seen = existing;
    callees.sort_by(|a, b| (a.path.as_str(), a.symbol.as_str()).cmp(&(b.path.as_str(), b.symbol.as_str())));
    let mut out = Vec::new();
    let mut total_bytes = 0usize;
    for c in callees {
        let key = (c.path.clone(), c.symbol.clone());
        if !seen.insert(key) {
            continue;
        }
        if out.len() >= 4 {
            break;
        }
        let len = c.code.len();
        if total_bytes + len > 2000 && !out.is_empty() {
            break;
        }
        total_bytes += len;
        out.push(c);
    }
    out
}

/// Stateful receiver co-invocation: find `recv.query` uses paired with a `recv.action(` call to resolved SUT.
pub(super) fn observer_queries(
    test_code: &str,
    resolved_sut: &[SutEntry],
    callees: &[SutEntry],
    assert_line_markers: &[&str],
) -> Vec<String> {
    use regex::Regex;
    let short = |symbol: &str| {
        symbol.rsplit('.').next().unwrap_or(symbol).rsplit("::").next().unwrap_or(symbol).to_string()
    };
    let action_names: Vec<String> = resolved_sut.iter().map(|e| short(&e.symbol)).collect();
    let known: HashSet<String> = callees
        .iter()
        .flat_map(|e| [e.symbol.clone(), short(&e.symbol)])
        .collect();
    let mut receivers: BTreeSet<String> = BTreeSet::new();
    for entry in resolved_sut {
        let act = short(&entry.symbol);
        if act.is_empty() { continue; }
        let pat = Regex::new(&format!(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*{}\s*\(", regex::escape(&act))).unwrap();
        for c in pat.captures_iter(test_code) {
            receivers.insert(c[1].to_string());
        }
    }
    if receivers.is_empty() { return Vec::new(); }
    let is_assertive_line = |line: &str| assert_line_markers.iter().any(|m| line.contains(m));
    let mut non_assert_actions: BTreeSet<(String, String)> = BTreeSet::new();
    for line in test_code.lines() {
        if is_assertive_line(line) { continue; }
        for r in &receivers {
            for name in &action_names {
                let pat = Regex::new(&format!(r"\b{}\s*\.\s*{}\s*\(", regex::escape(r), regex::escape(name))).unwrap();
                if pat.is_match(line) {
                    non_assert_actions.insert((r.clone(), name.clone()));
                }
            }
        }
    }
    let action_receivers: BTreeSet<String> = non_assert_actions.iter().map(|(r, _)| r.clone()).collect();
    if action_receivers.is_empty() { return Vec::new(); }
    const SKIP: &[&str] = &["toBe","toEqual","toStrictEqual","toContain","toMatch","toBeTruthy","toBeFalsy","toBeDefined","toBeUndefined","toBeNull","toThrow","toHaveBeenCalled","toHaveBeenCalledWith","Should","ShouldBe","ShouldNotBe","ShouldContain","ShouldThrow","ShouldNotThrow","is_none","is_some","is_ok","is_err","unwrap","expect","unwrap_err","expect_err","clone","to_string","toString","GetHashCode","Equals"];
    let mut priority: Vec<String> = Vec::new();
    let mut other: Vec<String> = Vec::new();
    for line in test_code.lines() {
        let assertive = is_assertive_line(line);
        for r in &action_receivers {
            let pat = Regex::new(&format!(r"\b{}\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)", regex::escape(r))).unwrap();
            for c in pat.captures_iter(line) {
                let q = c[1].to_string();
                if q == *r
                    || non_assert_actions.contains(&(r.clone(), q.clone()))
                    || SKIP.contains(&q.as_str())
                    || known.contains(&q)
                {
                    continue;
                }
                let dst = if assertive { &mut priority } else { &mut other };
                if !dst.contains(&q) { dst.push(q); }
            }
        }
    }
    for q in other {
        if !priority.contains(&q) { priority.push(q); }
    }
    priority
}

/// Move receiver-observer methods already resolved as SUT into callees so the
/// full state contract is visible without duplicating primary action entries.
pub(super) fn take_resolved_observers(
    resolved_sut: &mut Vec<SutEntry>,
    queries: &[String],
) -> Vec<SutEntry> {
    let mut moved = Vec::new();
    resolved_sut.retain(|e| {
        let short = e
            .symbol
            .rsplit('.')
            .next()
            .unwrap_or(&e.symbol)
            .rsplit("::")
            .next()
            .unwrap_or(&e.symbol);
        let is_member = e.symbol.contains('.') || e.symbol.contains("::");
        if is_member && queries.iter().any(|q| q == short) {
            moved.push(e.clone());
            false
        } else {
            true
        }
    });
    moved
}

pub(super) fn extract_callee_tokens(code: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = code.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let q = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == q {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_word(bytes[i]) {
                i += 1;
            }
            let name = &code[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len()
                && bytes[j] == b'('
                && !matches!(
                    name,
                    "if" | "for" | "while" | "match" | "switch" | "catch" | "return" | "def" | "fn" | "function" | "super"
                )
            {
                out.push(name.to_string());
            }
        } else {
            i += 1;
        }
    }
    out
}

pub(super) fn is_skipped_build_dir(path: &str, skip: &[&str]) -> bool {
    path.split('/').any(|seg| skip.contains(&seg))
}

pub(super) fn read_utf8_strip_bom(root: &Path, rel: &str) -> Result<String, ToolError> {
    let full = root.join(rel);
    let bytes = fs::read(&full).map_err(|e| ToolError(format!("{rel}: {e}")))?;
    let text_owned = String::from_utf8_lossy(&bytes).into_owned();
    Ok(text_owned
        .strip_prefix('\u{feff}')
        .unwrap_or(&text_owned)
        .to_string())
}

pub(super) fn replace_ident(src: &str, ident: &str, repl: &str) -> String {
    if ident.is_empty() {
        return src.to_string();
    }
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = src[pos..].find(ident) {
        let start = pos + rel;
        let end = start + ident.len();
        let before_ok = start == 0 || !is_word(bytes[start - 1]);
        let after_ok = end == bytes.len() || !is_word(bytes[end]);
        out.push_str(&src[pos..start]);
        if before_ok && after_ok {
            out.push_str(repl);
        } else {
            out.push_str(ident);
        }
        pos = end;
    }
    out.push_str(&src[pos..]);
    out
}

pub(super) fn sut_fields(
    resolved: &[SutEntry],
    counts: &HashMap<(String, String), usize>,
    module_id: &str,
    module_resolved: bool,
) -> (Option<String>, Option<[usize; 2]>) {
    if !module_resolved {
        return (None, None);
    }
    let file = Some(module_id.to_string());
    let mut best: Option<(&SutEntry, usize)> = None;
    for e in resolved.iter().filter(|e| e.path == module_id) {
        let c = *counts.get(&(e.path.clone(), e.symbol.clone())).unwrap_or(&0);
        let replace = match best {
            None => true,
            Some((b, bc)) => c > bc || (c == bc && e.symbol < b.symbol),
        };
        if replace {
            best = Some((e, c));
        }
    }
    let span = best.map(|(e, _)| e.line_span);
    (file, span)
}

pub(super) fn module_fields(resolved: &[SutEntry], file_path: &str) -> (Vec<String>, String, bool) {
    if resolved.is_empty() {
        return (vec![file_path.to_string()], file_path.to_string(), false);
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut ids: Vec<String> = Vec::new();
    for e in resolved {
        *counts.entry(e.path.clone()).or_insert(0) += 1;
        if !ids.contains(&e.path) {
            ids.push(e.path.clone());
        }
    }
    ids.sort();
    let mut best = ids[0].clone();
    let mut best_n = *counts.get(&best).unwrap_or(&0);
    for p in ids.iter().skip(1) {
        let n = *counts.get(p).unwrap_or(&0);
        if n > best_n || (n == best_n && p < &best) {
            best = p.clone();
            best_n = n;
        }
    }
    (ids, best, true)
}

pub(super) fn parse_assertion_tree(language: &str, file: &str, src: &str) -> Option<tree_sitter::Tree> {
    let mut parser = tree_sitter::Parser::new();
    let ok = match language {
        "python" | "py" => parser.set_language(&tree_sitter_python::LANGUAGE.into()).is_ok(),
        "csharp" | "cs" => parser.set_language(&tree_sitter_c_sharp::LANGUAGE.into()).is_ok(),
        "rust" | "rs" => parser.set_language(&tree_sitter_rust::LANGUAGE.into()).is_ok(),
        "typescript" | "ts" | "tsx" => {
            if language == "tsx" || file.ends_with(".tsx") {
                parser.set_language(&tree_sitter_typescript::LANGUAGE_TSX.into()).is_ok()
            } else {
                parser.set_language(&tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()).is_ok()
            }
        }
        _ => false,
    };
    if !ok {
        return None;
    }
    parser.parse(src, None)
}

fn call_function_node<'t>(language: &str, n: Node<'t>) -> Option<Node<'t>> {
    let ok = match language {
        "python" | "py" => n.kind() == "call",
        "csharp" | "cs" => n.kind() == "invocation_expression",
        "rust" | "rs" | "typescript" | "ts" | "tsx" => n.kind() == "call_expression",
        _ => false,
    };
    if !ok {
        return None;
    }
    n.child_by_field_name("function")
}

fn local_helper_name(language: &str, func: Node, src: &str) -> Option<String> {
    let mut txt = node_text(&func, src).trim().to_string();
    if language == "csharp" || language == "cs" {
        if let Some(pos) = txt.find('<') {
            txt = txt[..pos].to_string();
        }
    }
    let txt = txt.trim().trim_end_matches('!').trim();
    let local_ok = match language {
        "python" | "py" => {
            if !txt.contains('.') {
                true
            } else {
                txt.strip_prefix("self.")
                    .or_else(|| txt.strip_prefix("cls."))
                    .is_some_and(|rest| !rest.contains('.'))
            }
        }
        "csharp" | "cs" => {
            if !txt.contains('.') {
                true
            } else {
                txt.strip_prefix("this.").is_some_and(|rest| !rest.contains('.'))
            }
        }
        "rust" | "rs" => !txt.contains('.') && !txt.contains("::"),
        "typescript" | "ts" | "tsx" => {
            if !txt.contains('.') {
                true
            } else {
                txt.strip_prefix("this.").is_some_and(|rest| !rest.contains('.'))
            }
        }
        _ => false,
    };
    if !local_ok {
        return None;
    }
    let last = txt.rsplit('.').next().unwrap_or(txt).trim();
    if !last.is_empty() && last.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        Some(last.to_string())
    } else {
        None
    }
}

fn cs_invocation_parts(func: Node, src: &str) -> (String, String) {
    let clean_member = |raw: &str| {
        let s = raw.trim();
        s.split('<').next().unwrap_or(s).trim().to_string()
    };
    if func.kind() == "member_access_expression" {
        let recv = func
            .child_by_field_name("expression")
            .map(|n| node_text(&n, src).trim().to_lowercase())
            .unwrap_or_default();
        let member = func
            .child_by_field_name("name")
            .map(|n| clean_member(node_text(&n, src)))
            .unwrap_or_default();
        (recv, member)
    } else {
        let member = clean_member(node_text(&func, src));
        (String::new(), member)
    }
}

fn classify_assertion_node(language: &str, n: Node, src: &str, file: &str) -> Option<AssertionSite> {
    let span = line_span(n);
    let mk = |kind: &str| {
        Some(AssertionSite {
            file: file.to_string(),
            line_span: span,
            kind: kind.to_string(),
            branch_group_id: None,
            inside_raises_body: false,
        })
    };
    match language {
        "python" | "py" => match n.kind() {
            "assert_statement" => {
                let txt = node_text(&n, src).trim();
                let rest = txt.strip_prefix("assert").unwrap_or("").trim_start();
                let is_false = rest.strip_prefix("False").is_some_and(|tail| {
                    tail.is_empty()
                        || tail.starts_with(',')
                        || tail.starts_with('#')
                        || tail.chars().next().is_some_and(|c| c.is_whitespace())
                });
                if is_false {
                    return None;
                }
                mk("direct")
            }
            "call" => {
                let func = n.child_by_field_name("function")?;
                let dotted = node_text(&func, src).trim();
                let last = dotted.rsplit('.').next().unwrap_or(dotted).trim();
                if matches!(last, "fail" | "skip" | "skipTest") {
                    return None;
                }
                if matches!(last, "raises" | "warns")
                    || last.starts_with("assertRaises")
                    || last.starts_with("assertWarns")
                    || dotted.ends_with("pytest.raises")
                    || dotted.ends_with("pytest.warns")
                {
                    return mk("expected_exception");
                }
                if last.starts_with("assert") && last != "assert" {
                    return mk("direct");
                }
                None
            }
            _ => None,
        },
        "csharp" | "cs" => match n.kind() {
            "invocation_expression" => {
                let func = n.child_by_field_name("function")?;
                let (recv, member) = cs_invocation_parts(func, src);
                if member == "Fail" || member == "Skip" || member.eq_ignore_ascii_case("fail") {
                    return None;
                }
                let is_assert_recv = recv == "assert"
                    || recv.ends_with(".assert")
                    || recv == "stringassert"
                    || recv.ends_with(".stringassert")
                    || recv == "collectionassert"
                    || recv.ends_with(".collectionassert")
                    || recv == "classicassert"
                    || recv.ends_with(".classicassert");
                let assert_names: &[&str] = &[
                    "Equal", "NotEqual", "True", "False", "Null", "NotNull", "Same", "NotSame",
                    "Throws", "ThrowsAsync", "ThrowsAny", "ThrowsAnyAsync", "DoesNotThrow",
                    "DoesNotThrowAsync", "Catch", "CatchAsync", "Contains", "DoesNotContain",
                    "Empty", "NotEmpty", "Greater", "GreaterOrEqual", "Less", "LessOrEqual",
                    "StartsWith", "EndsWith", "Matches", "Single", "IsType", "IsNotType",
                    "InRange", "NotInRange", "Subset", "ProperSubset", "Superset",
                    "ProperSuperset", "Equivalent", "Collection", "Property", "That",
                    "AreEqual", "AreNotEqual", "AreSame", "AreNotSame", "IsTrue", "IsFalse",
                    "IsNull", "IsNotNull", "IsEmpty", "IsNotEmpty", "IsInstanceOf",
                    "IsNotInstanceOf", "IsInstanceOfType", "IsNotInstanceOfType",
                ];
                if is_assert_recv && assert_names.contains(&member.as_str()) {
                    if member.starts_with("Throws") || matches!(member.as_str(), "Catch" | "CatchAsync") {
                        return mk("expected_exception");
                    }
                    return mk("direct");
                }
                if member.starts_with("ShouldThrow") {
                    return mk("expected_exception");
                }
                if recv.contains("should()")
                    && (member == "Throw"
                        || member == "ThrowExactly"
                        || member == "ThrowAsync"
                        || member == "ThrowExactlyAsync")
                {
                    return mk("expected_exception");
                }
                if recv.contains("should()") && matches!(member.as_str(), "NotThrow" | "NotThrowAsync") {
                    return mk("direct");
                }
                if member == "Should"
                    || member.starts_with("ShouldBe")
                    || member.starts_with("ShouldNotBe")
                    || member.starts_with("ShouldContain")
                    || member.starts_with("ShouldNotContain")
                    || member.starts_with("ShouldNotThrow")
                {
                    if member == "Should" && n.parent().map(|p| p.kind()) == Some("member_access_expression") {
                        return None;
                    }
                    return mk("direct");
                }
                if recv.ends_with("should()") || recv.contains("should()") {
                    return mk("direct");
                }
                None
            }
            _ => None,
        },
        "rust" | "rs" => match n.kind() {
            "macro_invocation" => {
                let mname = n
                    .child_by_field_name("macro")
                    .map(|m| node_text(&m, src).trim().to_string())
                    .unwrap_or_default();
                let short = mname.rsplit("::").next().unwrap_or(&mname).trim();
                if matches!(
                    short,
                    "assert"
                        | "assert_eq"
                        | "assert_ne"
                        | "debug_assert"
                        | "debug_assert_eq"
                        | "debug_assert_ne"
                        | "assert_matches"
                        | "prop_assert"
                        | "prop_assert_eq"
                        | "prop_assert_ne"
                        | "assert_snapshot"
                        | "assert_debug_snapshot"
                        | "assert_json_snapshot"
                        | "assert_yaml_snapshot"
                        | "assert_ron_snapshot"
                        | "assert_toml_snapshot"
                        | "assert_display_snapshot"
                ) {
                    if short == "assert" {
                        if let Some(tt) = named_noncomment(n).into_iter().find(|c| c.kind() == "token_tree") {
                            let inner = node_text(&tt, src)
                                .trim()
                                .trim_start_matches('(')
                                .trim_end_matches(')')
                                .trim()
                                .trim_start_matches('[')
                                .trim_end_matches(']')
                                .trim();
                            if inner == "false" {
                                return None;
                            }
                        }
                    }
                    return mk("direct");
                }
                None
            }
            "attribute_item" => {
                let txt = node_text(&n, src);
                if txt.contains("should_panic") { mk("expected_exception") } else { None }
            }
            _ => None,
        },
        "typescript" | "ts" | "tsx" => match n.kind() {
            "call_expression" => {
                let func = n.child_by_field_name("function")?;
                let ftxt = node_text(&func, src).trim();
                if func.kind() == "identifier" {
                    if matches!(ftxt, "fail" | "skip") {
                        return None;
                    }
                    if ftxt == "assert" || ftxt.starts_with("assert.") {
                        return mk("direct");
                    }
                    return None;
                }
                if func.kind() == "member_expression" {
                    let prop = func
                        .child_by_field_name("property")
                        .map(|p| node_text(&p, src).trim())
                        .unwrap_or("");
                    let obj_txt = func
                        .child_by_field_name("object")
                        .map(|o| node_text(&o, src).trim())
                        .unwrap_or("");
                    if matches!(prop, "fail" | "skip") {
                        return None;
                    }
                    let expect_chain = ftxt.contains("expect(") || obj_txt.starts_with("expect(") || obj_txt.contains("expect(");
                    if prop.starts_with("to") && expect_chain {
                        if prop.starts_with("toThrow") {
                            if ftxt.contains(".not.") {
                                return mk("direct");
                            }
                            return mk("expected_exception");
                        }
                        return mk("direct");
                    }
                    if ftxt.starts_with("assert.") {
                        if prop.contains("throws") || prop.contains("rejects") {
                            return mk("expected_exception");
                        }
                        return mk("direct");
                    }
                }
                None
            }
            _ => None,
        },
        _ => None,
    }
}

fn is_inside_raises(language: &str, n: Node, src: &str) -> bool {
    let mut cur = n.parent();
    while let Some(p) = cur {
        match language {
            "python" | "py" => {
                if p.kind() == "with_statement" {
                    if let Some(clause) = named_noncomment(p).into_iter().find(|c| c.kind() == "with_clause") {
                        let txt = node_text(&clause, src);
                        if txt.contains("pytest.raises") || txt.contains("assertRaises") || txt.contains("raises(") {
                            return true;
                        }
                    }
                }
            }
            "csharp" | "cs" => {
                if p.kind() == "invocation_expression" {
                    if let Some(func) = p.child_by_field_name("function") {
                        let (_, member) = cs_invocation_parts(func, src);
                        if member.starts_with("Throws") || member.starts_with("ShouldThrow") {
                            return true;
                        }
                    }
                }
            }
            "typescript" | "ts" | "tsx" if p.kind() == "call_expression" => {
                let ftxt = p
                    .child_by_field_name("function")
                    .map(|f| node_text(&f, src))
                    .unwrap_or("");
                if ftxt.contains("toThrow") && !ftxt.contains(".not.") {
                    return true;
                }
            }
            _ => {}
        }
        cur = p.parent();
    }
    false
}

pub(super) fn collect_assertion_helpers<'t>(language: &str, root: Node<'t>, src: &str) -> HashMap<String, Node<'t>> {
    let mut out: HashMap<String, Node<'t>> = HashMap::new();
    for n in walk_tree_nodes(root) {
        let (is_fn, name_node) = match language {
            "python" | "py" => (n.kind() == "function_definition", n.child_by_field_name("name")),
            "csharp" | "cs" => (
                matches!(n.kind(), "method_declaration" | "local_function_statement"),
                n.child_by_field_name("name"),
            ),
            "rust" | "rs" => (n.kind() == "function_item", n.child_by_field_name("name")),
            "typescript" | "ts" | "tsx" => match n.kind() {
                "function_declaration" | "generator_function_declaration" | "method_definition" => {
                    (true, n.child_by_field_name("name"))
                }
                "variable_declarator" => {
                    let ok = n
                        .child_by_field_name("value")
                        .map(|v| matches!(v.kind(), "arrow_function" | "function_expression" | "function"))
                        .unwrap_or(false);
                    (ok, n.child_by_field_name("name"))
                }
                _ => (false, None),
            },
            _ => (false, None),
        };
        if !is_fn {
            continue;
        }
        let Some(nn) = name_node else { continue };
        let name = node_text(&nn, src).trim().to_string();
        if name.is_empty() || out.contains_key(&name) {
            continue;
        }
        let mut has_assert = false;
        for sub in walk_tree_nodes(n) {
            if classify_assertion_node(language, sub, src, "").is_some() {
                has_assert = true;
                break;
            }
        }
        if has_assert {
            out.insert(name, n);
        }
    }
    out
}

fn collect_arm_ranges(node: Node, out: &mut Vec<(usize, usize)>) {
    let arm_markers = ["match_arm", "case_clause", "switch_section", "switch_case", "switch_default", "switch_expression_arm", "default_case"];
    for c in named_noncomment(node) {
        let k = c.kind();
        if arm_markers.iter().any(|m| k.contains(m)) {
            out.push((c.start_byte(), c.end_byte()));
        } else {
            collect_arm_ranges(c, out);
        }
    }
}

fn branch_children(node: Node) -> Vec<(usize, usize)> {
    let cond = node
        .child_by_field_name("condition")
        .or_else(|| node.child_by_field_name("subject"))
        .or_else(|| node.child_by_field_name("value"));
    let cond_range = cond.map(|c| (c.start_byte(), c.end_byte()));
    let kind = node.kind();
    let mut arms = Vec::new();
    if kind.contains("match") || kind.contains("switch") {
        collect_arm_ranges(node, &mut arms);
    }
    if arms.len() >= 2 {
        return arms;
    }
    let mut out = Vec::new();
    for k in named_noncomment(node) {
        let r = (k.start_byte(), k.end_byte());
        if Some(r) == cond_range || cond_range.map(|(cs, ce)| r.0 >= cs && r.1 <= ce).unwrap_or(false) {
            continue;
        }
        out.push(r);
    }
    out
}

fn collect_nodes_in_span<'t>(root: Node<'t>, span: [usize; 2]) -> Vec<Node<'t>> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        let ls = line_span(n);
        if ls[0] > span[1] || ls[1] < span[0] {
            continue;
        }
        if ls[0] >= span[0] && ls[1] <= span[1] {
            out.extend(walk_tree_nodes(n));
            continue;
        }
        let mut cur = n.walk();
        let children: Vec<Node> = n.children(&mut cur).collect();
        for c in children.into_iter().rev() {
            stack.push(c);
        }
    }
    out
}

pub(super) fn extract_assertion_sites_in_tree<'t>(
    language: &str,
    file: &str,
    src: &str,
    root: Node<'t>,
    span: [usize; 2],
    helpers: &HashMap<String, Node<'t>>,
) -> Vec<AssertionSite> {
    let nodes = collect_nodes_in_span(root, span);
    let mut temp: Vec<(usize, usize, AssertionSite)> = Vec::new();
    let mut helper_queue: Vec<String> = Vec::new();
    let mut seen_helpers: HashSet<String> = HashSet::new();

    for n in nodes.iter().copied() {
        let ls = line_span(n);
        let helper_name = call_function_node(language, n)
            .and_then(|func| local_helper_name(language, func, src))
            .filter(|name| helpers.contains_key(name));
        if let Some(name) = helper_name {
            let site = AssertionSite {
                file: file.to_string(),
                line_span: ls,
                kind: "helper_call".to_string(),
                branch_group_id: None,
                inside_raises_body: false,
            };
            temp.push((n.start_byte(), n.end_byte(), site));
            if seen_helpers.insert(name.clone()) {
                helper_queue.push(name);
            }
            continue;
        }
        let classified = classify_assertion_node(language, n, src, file);
        if let Some(mut site) = classified {
            if site.kind == "direct" && is_inside_raises(language, n, src) {
                site.inside_raises_body = true;
            }
            temp.push((n.start_byte(), n.end_byte(), site));
        }
    }

    let mut qi = 0usize;
    while qi < helper_queue.len() {
        let hname = helper_queue[qi].clone();
        qi += 1;
        let Some(hnode) = helpers.get(&hname).copied() else { continue };
        for hn in walk_tree_nodes(hnode) {
            let nested_helper = call_function_node(language, hn)
                .and_then(|hf| local_helper_name(language, hf, src))
                .filter(|name| helpers.contains_key(name));
            if let Some(n2) = nested_helper {
                if seen_helpers.insert(n2.clone()) {
                    helper_queue.push(n2);
                }
                continue;
            }
            if let Some(mut site) = classify_assertion_node(language, hn, src, file) {
                let was_direct = site.kind == "direct";
                site.kind = "in_helper".to_string();
                site.branch_group_id = None;
                site.inside_raises_body = false;
                if was_direct && is_inside_raises(language, hn, src) {
                    site.inside_raises_body = true;
                }
                temp.push((hn.start_byte(), hn.end_byte(), site));
            }
        }
    }

    let branch_kinds = ["if_statement", "if_expression", "match_statement", "match_expression", "switch_statement", "switch_expression"];
    let mut group_id = 1u32;
    for b in nodes.iter().copied() {
        if !branch_kinds.contains(&b.kind()) {
            continue;
        }
        let branches = branch_children(b);
        if branches.len() < 2 {
            continue;
        }
        let mut hits: Vec<Vec<usize>> = Vec::new();
        for (bs, be) in branches {
            let idxs: Vec<usize> = temp
                .iter()
                .enumerate()
                .filter(|(_, (s, e, site))| site.kind != "in_helper" && *s >= bs && *e <= be)
                .map(|(i, _)| i)
                .collect();
            if !idxs.is_empty() {
                hits.push(idxs);
            }
        }
        if hits.len() >= 2 {
            for idxs in hits {
                for i in idxs {
                    if temp[i].2.branch_group_id.is_none() {
                        temp[i].2.branch_group_id = Some(group_id);
                    }
                }
            }
            group_id += 1;
        }
    }

    let mut sites: Vec<AssertionSite> = temp.into_iter().map(|(_, _, s)| s).collect();
    sites.sort_by(|a, b| (a.line_span, a.kind.as_str(), a.file.as_str()).cmp(&(b.line_span, b.kind.as_str(), b.file.as_str())));
    sites
}

pub fn build_records(root: &Path, repo_id: &str) -> Result<Vec<DumpRecord>, ToolError> {
    let all_files = discover_all_files(root)?;
    build_records_inner(root, repo_id, &all_files, None, None)
}

pub fn build_records_for_files(
    root: &Path,
    repo_id: &str,
    all_files: &[String],
    target_test_files: &HashSet<String>,
    extra_prod_files: &HashSet<String>,
) -> Result<Vec<DumpRecord>, ToolError> {
    build_records_inner(
        root,
        repo_id,
        all_files,
        Some(target_test_files),
        Some(extra_prod_files),
    )
}

fn build_records_inner(
    root: &Path,
    repo_id: &str,
    all_files: &[String],
    target_tests: Option<&HashSet<String>>,
    extra_prod: Option<&HashSet<String>>,
) -> Result<Vec<DumpRecord>, ToolError> {
    let mut records = Vec::new();
    let run_py = target_tests.is_none_or(|s| s.iter().any(|p| p.ends_with(".py")));
    let run_cs = target_tests.is_none_or(|s| s.iter().any(|p| p.ends_with(".cs")));
    let run_rs = target_tests.is_none_or(|s| s.iter().any(|p| p.ends_with(".rs")));
    let run_ts = target_tests.is_none_or(|s| {
        s.iter().any(|p| {
            p.ends_with(".ts")
                || p.ends_with(".tsx")
                || p.ends_with(".js")
                || p.ends_with(".jsx")
                || p.ends_with(".mjs")
                || p.ends_with(".cjs")
        })
    });
    if run_py {
        records.extend(python::collect_records_filtered(root, repo_id, all_files, target_tests, extra_prod)?);
    }
    if run_cs {
        records.extend(csharp::collect_records_filtered(root, repo_id, all_files, target_tests, extra_prod)?);
    }
    if run_rs {
        records.extend(rust::collect_records_filtered(root, repo_id, all_files, target_tests, extra_prod)?);
    }
    if run_ts {
        records.extend(typescript::collect_records_filtered(root, repo_id, all_files, target_tests, extra_prod)?);
    }
    records.sort_by(|a, b| {
        (a.file_path.as_str(), a.span[0], a.test_id.as_str()).cmp(&(
            b.file_path.as_str(),
            b.span[0],
            b.test_id.as_str(),
        ))
    });
    Ok(records)
}

fn contains_ident(haystack: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let is_ident_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let bytes = haystack.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = haystack[pos..].find(ident) {
        let start = pos + rel;
        let end = start + ident.len();
        let before_ok = start == 0 || !is_ident_char(bytes[start - 1]);
        let after_ok = end == bytes.len() || !is_ident_char(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        pos = end;
    }
    false
}

pub fn extract_test_records_from_str(
    language: &str,
    file_path: &str,
    src: &str,
    sut_context: &[SutEntry],
) -> Vec<DumpRecord> {
    let repo_id = "base";
    let mut recs = match language {
        "python" | "py" => python::extract_records_from_str(file_path, src, repo_id),
        "csharp" | "cs" => csharp::extract_records_from_str(file_path, src, repo_id),
        "rust" | "rs" => rust::extract_records_from_str(file_path, src, repo_id),
        "typescript" | "ts" | "tsx" => typescript::extract_records_from_str(file_path, src, repo_id),
        _ => Vec::new(),
    };
    if !sut_context.is_empty() {
        let counts: HashMap<(String, String), usize> = HashMap::new();
        for rec in &mut recs {
            let mut body = rec.test_code_normalized.clone();
            for h in &rec.inlined_helpers {
                body.push('\n');
                body.push_str(h);
            }
            let matching: Vec<SutEntry> = sut_context
                .iter()
                .filter(|e| {
                    let short = e
                        .symbol
                        .rsplit('.')
                        .next()
                        .unwrap_or(&e.symbol)
                        .rsplit("::")
                        .next()
                        .unwrap_or(&e.symbol);
                    !short.is_empty() && contains_ident(&body, short)
                })
                .cloned()
                .collect();
            rec.resolved_sut = matching;
            let (module_ids, module_id, module_resolved) = module_fields(&rec.resolved_sut, &rec.file_path);
            let (sut_file_path, sut_line_span) = sut_fields(&rec.resolved_sut, &counts, &module_id, module_resolved);
            rec.module_ids = module_ids;
            rec.module_id = module_id;
            rec.module_resolved = module_resolved;
            rec.sut_file_path = sut_file_path;
            rec.sut_line_span = sut_line_span;
            rec.taint_signals = taint::compute_taint_signals(
                &rec.language,
                &rec.test_code_normalized,
                &rec.inlined_helpers,
                &rec.resolved_sut,
                &rec.resolved_sut_callees,
                rec.sut_file_path.as_deref(),
                &rec.static_signals,
            );
        }
    }
    recs
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_repo(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("test-audit-{}-{}-{}", name, std::process::id(), nanos));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_file(root: &Path, rel: &str, body: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() { fs::create_dir_all(parent).unwrap(); }
        fs::write(p, body).unwrap();
    }

    #[test]
    fn dump_pairs_python_normalisation_helpers_and_sut() {
        let root = temp_repo("py-dump");
        write_file(&root, "pkg/service.py", "def run(x):\n    return x\n\nclass Calc:\n    def add(self, a, b):\n        # internal comment\n        return a + b\n");
        write_file(&root, "pkg/tests/conftest.py", "def check_value(v):\n    assert v == 1\n");
        write_file(&root, "pkg/tests/test_service.py", "from pkg.service import Calc, run\n\ndef _assert_ok(x):\n    # helper comment\n    assert run(x) == x\n\ndef test_original_name():\n    \"\"\"docstring should vanish\"\"\"\n    # comment should vanish\n    c = Calc()\n    assert c.add(1, 2) == 3\n    _assert_ok(2)\n");
        let records = build_records(&root, "my-repo").unwrap();
        let rec = records.iter().find(|r| r.test_id == "test_original_name").expect("record");
        assert_eq!(rec.repo_id, "my-repo");
        assert_eq!(rec.language, "python");
        assert_eq!(rec.file_path, "pkg/tests/test_service.py");
        assert!(rec.test_code_normalized.contains("test_fn"));
        assert!(!rec.test_code_normalized.contains("test_original_name"));
        assert!(!rec.test_code_normalized.contains("comment should vanish"));
        assert!(!rec.test_code_normalized.contains("docstring should vanish"));
        assert!(rec.test_code_normalized.contains("def test_fn"));
        assert!(rec.inlined_helpers.iter().any(|h| h.contains("_assert_ok") && !h.contains("helper comment") && !h.contains("test_original_name")));
        assert!(!rec.resolved_sut.iter().any(|s| s.path == "pkg/service.py" && s.symbol == "Calc"), "should slice to method, not whole class: {:?}", rec.resolved_sut);
        assert!(rec.resolved_sut.iter().any(|s| s.path == "pkg/service.py" && s.symbol == "Calc.add" && !s.code.contains("internal comment")));
        assert!(rec.resolved_sut.iter().any(|s| s.path == "pkg/service.py" && s.symbol == "run"));
        assert_eq!(rec.module_id, "pkg/service.py");
        assert_eq!(rec.module_ids, vec!["pkg/service.py".to_string()]);
        assert!(rec.module_resolved);
        assert!(!rec.static_signals.rules.contains(&"py-no-assert".to_string()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dump_pairs_python_slices_class_to_init_methods_properties_and_private_callees() {
        let root = temp_repo("py-class-slice");
        write_file(
            &root,
            "pkg/store.py",
            "class Store:\n    def __init__(self, path):\n        self.path = path\n    @property\n    def version(self):\n        return 2\n    def save(self, x):\n        return self._write_atomic(x)\n    def _write_atomic(self, x):\n        return x + 1\n    def huge_uncalled_method(self):\n        a = 1\n        b = 2\n        return a + b\n",
        );
        write_file(
            &root,
            "pkg/tests/test_store.py",
            "import pytest\nfrom pkg.store import Store\n\n@pytest.fixture\ndef store_fixture():\n    return Store('/tmp/x')\n\ndef _make_store_pair():\n    return Store('/tmp/y'), 'meta'\n\ndef test_direct_and_fixture(store_fixture):\n    assert store_fixture.save(1) == 2\n    assert store_fixture.version == 2\n\ndef test_tuple_factory():\n    st, meta = _make_store_pair()\n    assert st.save(3) == 4\n    assert meta == 'meta'\n",
        );
        let records = build_records(&root, "my-repo").unwrap();
        for tid in ["test_direct_and_fixture", "test_tuple_factory"] {
            let rec = records.iter().find(|r| r.test_id == tid).expect(tid);
            assert!(
                !rec.resolved_sut.iter().any(|s| s.symbol == "Store"),
                "{tid} should not attach whole Store class: {:?}",
                rec.resolved_sut
            );
            assert!(
                rec.resolved_sut.iter().any(|s| s.symbol == "Store.__init__"),
                "{tid} missing Store.__init__: {:?}",
                rec.resolved_sut
            );
            assert!(
                rec.resolved_sut.iter().any(|s| s.symbol == "Store.save"),
                "{tid} missing Store.save: {:?}",
                rec.resolved_sut
            );
            assert!(
                !rec.resolved_sut.iter().any(|s| s.symbol == "Store.huge_uncalled_method"),
                "{tid} should not include uncalled method: {:?}",
                rec.resolved_sut
            );
            assert!(
                rec.resolved_sut_callees.iter().any(|s| s.symbol == "Store._write_atomic"),
                "{tid} missing 1-hop private callee Store._write_atomic: {:?}",
                rec.resolved_sut_callees
            );
        }
        let rec_fix = records.iter().find(|r| r.test_id == "test_direct_and_fixture").unwrap();
        assert!(
            rec_fix.resolved_sut.iter().any(|s| s.symbol == "Store.version"),
            "missing @property Store.version: {:?}",
            rec_fix.resolved_sut
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dump_pairs_csharp_sut_resolution_through_fields_and_setup() {
        let root = temp_repo("cs-dump");
        write_file(&root, "App/Calculator.cs", "using System;\nnamespace App\n{\n    public class Calculator\n    {\n        // add comment\n        public int Add(int a, int b) => a + b;\n        public int Sub(int a, int b) { return a - b; }\n    }\n}\n");
        write_file(&root, "App.Tests/CalcTests.cs", "using Xunit;\nusing App;\nnamespace App.Tests\n{\n    public class CalcTests\n    {\n        private readonly Calculator _sut = new Calculator();\n        // test comment\n        [Fact]\n        public void AddWorks()\n        {\n            var text = @\"raw // string\";\n            Assert.Equal(3, _sut.Add(1, 2));\n        }\n    }\n}\n");
        let records = build_records(&root, "cs-repo").unwrap();
        let rec = records.iter().find(|r| r.test_id == "CalcTests::AddWorks").expect("cs record");
        assert_eq!(rec.language, "csharp");
        assert!(rec.test_code_normalized.contains("test_fn"));
        assert!(!rec.test_code_normalized.contains("AddWorks"));
        assert!(!rec.test_code_normalized.contains("test comment"));
        assert!(rec.test_code_normalized.contains("raw // string"));
        assert!(rec.resolved_sut.iter().any(|s| s.path == "App/Calculator.cs" && s.symbol == "Calculator.Add"));
        assert!(rec.module_resolved);
        assert_eq!(rec.module_id, "App/Calculator.cs");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dump_pairs_selector_line_spans_and_sut_summary() {
        let root = temp_repo("dump-selector");
        write_file(&root, "pkg/service.py", "def helper(x):\n    return x\n\nclass Calc:\n    def add(self, a, b):\n        return a + b\n    def sub(self, a, b):\n        return a - b\n");
        write_file(&root, "pkg/tests/test_calc.py", "from pkg.service import Calc, helper\n\nclass TestCalc:\n    def test_add(self):\n        c = Calc()\n        assert c.add(1, 2) == 3\n        assert c.add(2, 3) == 5\n        assert helper(1) == 1\n");
        write_file(&root, "App/Calculator.cs", "namespace App;\npublic class Calculator\n{\n    public int Add(int a, int b) => a + b;\n    public int Sub(int a, int b) => a - b;\n}\n");
        write_file(&root, "App.Tests/CalcTests.cs", "using App;\nnamespace App.Tests;\npublic class Outer\n{\n    public class Inner\n    {\n        [Fact]\n        public void AddWorks()\n        {\n            var c = new Calculator();\n            Assert.Equal(3, c.Add(1, 2));\n            Assert.Equal(5, c.Add(2, 3));\n        }\n    }\n}\n");
        let records = build_records(&root, "repo").unwrap();
        let py = records.iter().find(|r| r.test_id == "TestCalc::test_add").expect("py record");
        assert_eq!(py.test_selector, "pkg/tests/test_calc.py::TestCalc::test_add");
        assert_eq!(py.sut_file_path.as_deref(), Some("pkg/service.py"));
        assert_eq!(py.sut_line_span, Some([5, 6]));
        let add = py.resolved_sut.iter().find(|s| s.symbol == "Calc.add").expect("add symbol");
        assert_eq!(add.line_span, [5, 6]);
        assert!(!py.test_code_normalized.contains(&py.test_id));
        assert!(!py.test_code_normalized.contains(&py.test_selector));
        for h in &py.inlined_helpers {
            assert!(!h.contains(&py.test_id));
            assert!(!h.contains(&py.test_selector));
        }
        let cs = records.iter().find(|r| r.test_id == "Outer+Inner::AddWorks").expect("cs record");
        assert_eq!(cs.test_selector, "App.Tests.Outer+Inner.AddWorks");
        assert_eq!(cs.sut_file_path.as_deref(), Some("App/Calculator.cs"));
        assert_eq!(cs.sut_line_span, Some([4, 4]));
        let cs_add = cs.resolved_sut.iter().find(|s| s.symbol == "Calculator.Add").expect("cs add symbol");
        assert_eq!(cs_add.line_span, [4, 4]);
        assert!(!cs.test_code_normalized.contains(&cs.test_id));
        assert!(!cs.test_code_normalized.contains(&cs.test_selector));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dump_pairs_python_resolves_layouts_reexports_setup_fixtures_and_helpers() {
        let root = temp_repo("py-resolve");
        write_file(&root, "src/pkg/__init__.py", "from .core import Engine\n");
        write_file(&root, "src/pkg/core.py", "class Engine:\n    def run(self):\n        return 1\n\n    def stop(self):\n        return 2\n\ndef boot():\n    return 3\n");
        write_file(&root, "scripts/oneshot.py", "def go():\n    return 1\n");
        write_file(&root, "a/src/dup.py", "def f():\n    return 1\n");
        write_file(&root, "b/src/dup.py", "def f():\n    return 2\n");
        write_file(&root, "other/logging.py", "def getLogger():\n    return 1\n");
        write_file(&root, "tests/conftest.py", "import pytest\nfrom pkg import Engine\n\n@pytest.fixture\ndef engine():\n    value = Engine()\n    yield value\n");
        write_file(&root, "tests/test_engine.py", "import logging\nimport unittest\nimport dup\nimport oneshot\nfrom pkg import Engine\nfrom pkg import core as c\n\ndef _drive():\n    return c.boot()\n\ndef test_reexport():\n    assert Engine().run() == 1\n\ndef test_fixture(engine):\n    assert engine.stop() == 2\n\ndef test_helper():\n    assert _drive() == 3\n\ndef test_script():\n    assert oneshot.go() == 1\n\ndef test_ambiguous():\n    assert dup.f() == 1\n\ndef test_stdlib():\n    assert logging.getLogger()\n\nclass EngineTests(unittest.TestCase):\n    def setUp(self):\n        self.sut = Engine()\n\n    def test_setup(self):\n        self.assertEqual(self.sut.stop(), 2)\n");
        let records = build_records(&root, "repo").unwrap();
        let symbols = |id: &str| -> Vec<String> {
            records.iter().find(|r| r.test_id == id).expect(id).resolved_sut.iter().map(|s| format!("{}:{}", s.path, s.symbol)).collect()
        };
        let has = |id: &str, want: &str| assert!(symbols(id).contains(&want.to_string()), "{id}: {:?}", symbols(id));
        has("test_reexport", "src/pkg/core.py:Engine.run");
        has("test_fixture", "src/pkg/core.py:Engine.stop");
        has("test_helper", "src/pkg/core.py:boot");
        has("test_script", "scripts/oneshot.py:go");
        has("EngineTests::test_setup", "src/pkg/core.py:Engine.stop");
        assert!(symbols("test_ambiguous").is_empty(), "{:?}", symbols("test_ambiguous"));
        assert!(symbols("test_stdlib").is_empty(), "{:?}", symbols("test_stdlib"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dump_pairs_rust_unit_and_integration_tests() {
        let root = temp_repo("rs-dump");
        write_file(
            &root,
            "src/calc.rs",
            "pub struct Calc {\n    pub base: i32,\n}\nimpl Calc {\n    pub fn new(base: i32) -> Self { Self { base } }\n    // add comment\n    pub fn add(&self, x: i32) -> i32 { self.base + x }\n}\npub fn double(x: i32) -> i32 { x * 2 }\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n    fn assert_eq_val(got: i32, want: i32) {\n        // helper comment\n        assert_eq!(got, want);\n    }\n    /// doc comment\n    #[test]\n    fn adds_correctly() {\n        let c = Calc::new(10);\n        assert_eq_val(c.add(5), 15);\n        assert_eq!(double(3), 6);\n    }\n    #[tokio::test]\n    async fn trivial_true() {\n        assert!(true);\n    }\n}\n",
        );
        write_file(
            &root,
            "tests/integration.rs",
            "use mycrate::calc::double;\n#[test]\nfn integrates_double() {\n    assert_eq!(double(4), 8);\n}\n",
        );
        let records = build_records(&root, "rs-repo").unwrap();
        let unit = records
            .iter()
            .find(|r| r.test_id == "tests::adds_correctly")
            .expect("rust unit record");
        assert_eq!(unit.language, "rust");
        assert_eq!(unit.test_selector, "calc::tests::adds_correctly");
        assert!(unit.test_code_normalized.contains("fn test_fn()"));
        assert!(!unit.test_code_normalized.contains("adds_correctly"));
        assert!(!unit.test_code_normalized.contains("doc comment"));
        assert!(unit.inlined_helpers.iter().any(|h| h.contains("assert_eq_val") && !h.contains("helper comment")));
        assert!(unit.resolved_sut.iter().any(|s| s.path == "src/calc.rs" && s.symbol == "Calc.add"));
        assert!(unit.resolved_sut.iter().any(|s| s.path == "src/calc.rs" && s.symbol == "double"));
        assert!(unit.module_resolved);
        assert_eq!(unit.module_id, "src/calc.rs");
        assert_eq!(unit.sut_file_path.as_deref(), Some("src/calc.rs"));
        assert!(unit.static_signals.assertions >= 1);

        let trivial = records
            .iter()
            .find(|r| r.test_id == "tests::trivial_true")
            .expect("trivial rust test");
        assert!(trivial.static_signals.cannot_fail);

        let integ = records
            .iter()
            .find(|r| r.test_id == "integrates_double")
            .expect("integration record");
        assert_eq!(integ.test_selector, "integration::integrates_double");
        assert!(integ.resolved_sut.iter().any(|s| s.path == "src/calc.rs" && s.symbol == "double"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dump_pairs_typescript_and_tsx_vitest_with_mocks() {
        let root = temp_repo("ts-dump");
        write_file(
            &root,
            "src/math.ts",
            "export class Adder {\n  // method comment\n  add(a: number, b: number): number { return a + b; }\n}\nexport function mul(a: number, b: number): number {\n  return a * b;\n}\n",
        );
        write_file(
            &root,
            "src/Widget.tsx",
            "export function Widget(props: { label: string }) {\n  return <div>{props.label}</div>;\n}\n",
        );
        write_file(
            &root,
            "src/__tests__/math.test.ts",
            "import { describe, it, expect, vi } from 'vitest';\nimport { Adder, mul } from '../math';\n// top mock comment\nvi.mock('../telemetry', () => ({ track: vi.fn() }));\n\ndescribe('math suite', () => {\n  it('computes sum and product correctly', () => {\n    // inline comment\n    const a = new Adder();\n    expect(a.add(2, 3)).toBe(5);\n    expect(mul(2, 4)).toBe(8);\n  });\n  it('always passes tautology', () => {\n    expect(true).toBe(true);\n  });\n});\n",
        );
        write_file(
            &root,
            "src/__tests__/Widget.spec.tsx",
            "import { describe, it, expect } from 'vitest';\nimport { Widget } from '../Widget';\ndescribe('Widget', () => {\n  it('renders label', () => {\n    const el = <Widget label=\"ok\" />;\n    expect(el).toBeTruthy();\n  });\n});\n",
        );
        let records = build_records(&root, "ts-repo").unwrap();
        let rec = records
            .iter()
            .find(|r| r.test_id == "math suite > computes sum and product correctly")
            .expect("ts record");
        assert_eq!(rec.language, "typescript");
        assert_eq!(rec.test_selector, "src/__tests__/math.test.ts::math suite > computes sum and product correctly");
        assert!(rec.test_code_normalized.contains("\"test_fn\""));
        assert!(!rec.test_code_normalized.contains("computes sum and product correctly"));
        assert!(!rec.test_code_normalized.contains("inline comment"));
        assert!(rec.inlined_helpers.iter().any(|h| h.contains("vi.mock(") && !h.contains("top mock comment")));
        assert!(rec.resolved_sut.iter().any(|s| s.path == "src/math.ts" && s.symbol == "Adder.add"));
        assert!(rec.resolved_sut.iter().any(|s| s.path == "src/math.ts" && s.symbol == "mul"));
        assert!(rec.module_resolved);
        assert_eq!(rec.sut_file_path.as_deref(), Some("src/math.ts"));
        assert!(rec.sut_line_span.is_some());
        assert!(rec.static_signals.assertions >= 2);
        assert!(rec.static_signals.mock_setups >= 1);

        let taut = records
            .iter()
            .find(|r| r.test_id == "math suite > always passes tautology")
            .expect("tautology record");
        assert!(taut.static_signals.cannot_fail);

        let tsx = records
            .iter()
            .find(|r| r.test_id == "Widget > renders label")
            .expect("tsx record");
        assert_eq!(tsx.language, "typescript");
        assert!(tsx.resolved_sut.iter().any(|s| s.path == "src/Widget.tsx" && s.symbol == "Widget"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v2_taint_mock_echo_and_env_roundtrip_python() {
        let root = temp_repo("v2-py-taint");
        write_file(
            &root,
            "pkg/client.py",
            "def _inner(v):\n    return v + 1\n\ndef fetch(dep):\n    return dep.call()\n\ndef wrap(v):\n    return _inner(v)\n",
        );
        write_file(
            &root,
            "pkg/tests/test_client.py",
            "from unittest.mock import MagicMock\nimport os\nfrom pkg.client import fetch, wrap\n\ndef test_mock_echo():\n    dep = MagicMock()\n    dep.call.return_value = 42\n    res = fetch(dep)\n    assert res == 42\n\ndef test_env_roundtrip(monkeypatch):\n    monkeypatch.setenv('APP_MODE', 'dev')\n    assert os.environ.get('APP_MODE') == 'dev'\n\ndef test_real_value():\n    got = wrap(4)\n    assert got == 5\n",
        );
        let records = build_records(&root, "repo").unwrap();

        let echo = records.iter().find(|r| r.test_id == "test_mock_echo").expect("echo");
        assert_eq!(echo.schema_version, 2);
        assert!(echo.taint_signals.mock_passthrough_assert_count >= 1, "{:?}", echo.taint_signals);
        assert!(echo.taint_signals.mock_passthrough_ratio > 0.0);

        let env_rt = records.iter().find(|r| r.test_id == "test_env_roundtrip").expect("env_rt");
        assert!(env_rt.taint_signals.untouched_literal_assert_count >= 1, "{:?}", env_rt.taint_signals);
        assert_eq!(env_rt.taint_signals.sut_ret_value_assert_count, 0);

        let real = records.iter().find(|r| r.test_id == "test_real_value").expect("real");
        assert!(real.resolved_sut_callees.iter().any(|c| c.symbol == "_inner"), "{:?}", real.resolved_sut_callees);
        assert!(real.taint_signals.sut_ret_value_assert_count >= 1, "{:?}", real.taint_signals);
        assert_eq!(real.taint_signals.mock_passthrough_assert_count, 0);
        assert!(!real.taint_signals.mock_verify_only_oracle);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v2_ts_skip_alias_barrel_before_each_and_smoke() {
        let root = temp_repo("v2-ts-taint");
        write_file(
            &root,
            "tsconfig.json",
            "{\n  // comment\n  \"compilerOptions\": { \"baseUrl\": \".\", \"paths\": { \"@/*\": [\"src/*\"] } }\n}\n",
        );
        write_file(&root, "src/core/inner.ts", "export function compute(x: number): number { return x * 2; }\n");
        write_file(&root, "src/core/api.ts", "import { compute } from './inner';\nexport function runJob(x: number): number { return compute(x); }\n");
        write_file(&root, "src/core/index.ts", "export { runJob } from './api';\n");
        write_file(&root, "src/__mocks__/api.mock.ts", "export function runJob() { return 0; }\n");
        write_file(
            &root,
            "src/__tests__/api.test.ts",
            "import { describe, it, expect, beforeEach, vi, expectTypeOf } from 'vitest';\nimport { runJob } from '@/core';\ndescribe('suite', () => {\n  beforeEach(() => { vi.clearAllMocks(); });\n  it.skip('skipped', () => { expect(runJob(1)).toBe(2); });\n  it.todo('todo later');\n  it('type only', () => { expectTypeOf<string>().toBeString(); });\n  it('smoke no throw', () => {\n    expect(() => runJob(1)).not.toThrow();\n  });\n  it('value check', () => {\n    const out = runJob(3);\n    expect(out).toBe(6);\n  });\n  it('mock echo', async () => {\n    const dep = { load: vi.fn().mockResolvedValue('hello') };\n    const got = await dep.load();\n    expect(got).toBe('hello');\n  });\n});\n",
        );
        let records = build_records(&root, "ts-v2").unwrap();
        assert!(records.iter().all(|r| r.test_id != "suite > skipped"));
        assert!(records.iter().all(|r| r.test_id != "suite > todo later"));
        assert!(records.iter().all(|r| r.test_id != "suite > type only"));
        assert!(records.iter().all(|r| r.sut_file_path.as_deref() != Some("src/__mocks__/api.mock.ts")));

        let smoke = records.iter().find(|r| r.test_id == "suite > smoke no throw").expect("smoke");
        assert_eq!(smoke.schema_version, 2);
        assert!(smoke.resolved_sut.iter().any(|s| s.path == "src/core/api.ts" && s.symbol == "runJob"), "{:?}", smoke.resolved_sut);
        assert!(smoke.resolved_sut_callees.iter().any(|c| c.path == "src/core/inner.ts" && c.symbol == "compute"), "{:?}", smoke.resolved_sut_callees);
        assert!(smoke.inlined_helpers.iter().any(|h| h.contains("beforeEach(")), "{:?}", smoke.inlined_helpers);
        assert!(smoke.taint_signals.sut_ret_smoke_assert_count >= 1, "{:?}", smoke.taint_signals);
        assert_eq!(smoke.taint_signals.sut_ret_value_assert_count, 0);

        let val = records.iter().find(|r| r.test_id == "suite > value check").expect("val");
        assert!(val.taint_signals.sut_ret_value_assert_count >= 1, "{:?}", val.taint_signals);
        assert_eq!(val.taint_signals.mock_passthrough_assert_count, 0);

        let me = records.iter().find(|r| r.test_id == "suite > mock echo").expect("mock echo");
        assert!(me.taint_signals.mock_passthrough_assert_count >= 1, "{:?}", me.taint_signals);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v2_csharp_interface_di_and_one_hop_callee() {
        let root = temp_repo("v2-cs-di");
        write_file(
            &root,
            "App/IFooService.cs",
            "namespace App;\npublic interface IFooService\n{\n    int Compute(int x);\n}\n",
        );
        write_file(
            &root,
            "App/FooService.cs",
            "namespace App;\npublic class FooService : IFooService\n{\n    public int Compute(int x) => Helper(x);\n    private int Helper(int x) => x * 3;\n}\n",
        );
        write_file(
            &root,
            "App.Tests/FooTests.cs",
            "using Xunit;\nusing App;\nnamespace App.Tests;\npublic class FooTests\n{\n    private readonly IFooService _sut = new FooService();\n    [Fact]\n    public void ComputesValue()\n    {\n        var result = _sut.Compute(4);\n        Assert.Equal(12, result);\n    }\n    private IFooService CreateSut() => new FooService();\n    [Fact]\n    public void FactorySmoke()\n    {\n        var s = CreateSut();\n        var r = s.Compute(2);\n        Assert.NotNull(r);\n    }\n}\n",
        );
        let records = build_records(&root, "cs-v2").unwrap();
        let val = records.iter().find(|r| r.test_id == "FooTests::ComputesValue").expect("cs val");
        assert_eq!(val.schema_version, 2);
        assert!(val.resolved_sut.iter().any(|s| s.path == "App/FooService.cs" && s.symbol == "FooService.Compute"), "{:?}", val.resolved_sut);
        assert!(val.resolved_sut_callees.iter().any(|c| c.symbol == "FooService.Helper"), "{:?}", val.resolved_sut_callees);
        assert!(val.taint_signals.sut_ret_value_assert_count >= 1, "{:?}", val.taint_signals);
        assert_eq!(val.taint_signals.mock_passthrough_assert_count, 0);

        let smoke = records.iter().find(|r| r.test_id == "FooTests::FactorySmoke").expect("cs smoke");
        assert!(smoke.resolved_sut.iter().any(|s| s.path == "App/FooService.cs" && s.symbol == "FooService.Compute"), "{:?}", smoke.resolved_sut);
        assert!(smoke.taint_signals.sut_ret_smoke_assert_count >= 1, "{:?}", smoke.taint_signals);
        assert_eq!(smoke.taint_signals.sut_ret_value_assert_count, 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v2_rust_unwrap_constructor_one_hop_and_smoke() {
        let root = temp_repo("v2-rs-taint");
        write_file(
            &root,
            "src/calc.rs",
            "fn inner_add(a: i32, b: i32) -> i32 { a + b }\npub struct Calc { base: i32 }\nimpl Calc {\n    pub fn new(base: i32) -> Result<Self, ()> { Ok(Self { base }) }\n    pub fn add(&self, x: i32) -> Option<i32> { Some(inner_add(self.base, x)) }\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn weak_is_none() {\n        let c = Calc::new(1).unwrap();\n        assert!(c.add(2).is_none());\n    }\n    #[test]\n    fn strong_value() {\n        let c = Calc::new(10).unwrap();\n        let got = c.add(5);\n        assert_eq!(got, Some(15));\n    }\n}\n",
        );
        let records = build_records(&root, "rs-v2").unwrap();
        let weak = records.iter().find(|r| r.test_id == "tests::weak_is_none").expect("weak");
        assert_eq!(weak.schema_version, 2);
        assert!(weak.resolved_sut.iter().any(|s| s.symbol == "Calc.add"), "{:?}", weak.resolved_sut);
        assert!(weak.resolved_sut_callees.iter().any(|c| c.symbol == "inner_add"), "{:?}", weak.resolved_sut_callees);
        assert!(weak.taint_signals.sut_ret_smoke_assert_count >= 1, "{:?}", weak.taint_signals);
        assert_eq!(weak.taint_signals.sut_ret_value_assert_count, 0);

        let strong = records.iter().find(|r| r.test_id == "tests::strong_value").expect("strong");
        assert!(strong.taint_signals.sut_ret_value_assert_count >= 1, "{:?}", strong.taint_signals);
        assert_eq!(strong.taint_signals.mock_passthrough_assert_count, 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v2_ts_inline_callback_mock_echo_passthrough() {
        let root = temp_repo("v2-ts-inline-echo");
        write_file(
            &root,
            "src/svc.test.ts",
            "import { it, expect, vi } from 'vitest';\nit('mock echo', () => { const m = vi.fn().mockReturnValue(42); const x = m(); expect(x).toBe(42); });\n",
        );
        let records = build_records(&root, "ts-inline").unwrap();
        let me = records.iter().find(|r| r.test_id == "mock echo").expect("mock echo");
        assert_eq!(me.taint_signals.mock_passthrough_assert_count, 1, "{:?}", me.taint_signals);
        assert_eq!(me.taint_signals.mock_passthrough_ratio, 1.0, "{:?}", me.taint_signals);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v2_mock_callable_alias_propagation_all_langs() {
        // Python: m = MagicMock(return_value=42); x = m(); assert x == 42
        let py_root = temp_repo("v2-py-mock-alias");
        write_file(
            &py_root,
            "tests/test_alias.py",
            "from unittest.mock import MagicMock\ndef test_alias():\n    m = MagicMock(return_value=42)\n    x = m()\n    assert x == 42\n",
        );
        let py_recs = build_records(&py_root, "py-alias").unwrap();
        let py_r = py_recs.iter().find(|r| r.test_id == "test_alias").expect("py alias");
        assert_eq!(py_r.taint_signals.mock_passthrough_assert_count, 1, "{:?}", py_r.taint_signals);
        let _ = fs::remove_dir_all(&py_root);

        // C#: Substitute.For<IFoo>() echo vs Moq new Mock<IDep>() hard negative
        let cs_root = temp_repo("v2-cs-mock-alias");
        write_file(
            &cs_root,
            "App/FooService.cs",
            "namespace App;\npublic interface IDep { int Val(); }\npublic interface IFoo { int Compute(int x); }\npublic class FooService : IFoo {\n    private readonly IDep _d;\n    public FooService(IDep d) { _d = d; }\n    public int Compute(int x) => x * 3;\n}\n",
        );
        write_file(
            &cs_root,
            "App.Tests/AliasTests.cs",
            "using Xunit;\nusing App;\nnamespace App.Tests;\npublic class AliasTests {\n    [Fact]\n    public void NSubEcho() {\n        var dep = Substitute.For<IFoo>();\n        dep.Compute(1).Returns(42);\n        var x = dep.Compute(1);\n        Assert.Equal(42, x);\n    }\n    [Fact]\n    public void MoqRealSut() {\n        var mock = new Mock<IDep>();\n        var sut = new FooService(mock.Object);\n        var r = sut.Compute(4);\n        Assert.Equal(12, r);\n    }\n}\n",
        );
        let cs_recs = build_records(&cs_root, "cs-alias").unwrap();
        let nsub = cs_recs.iter().find(|r| r.test_id == "AliasTests::NSubEcho").expect("nsub");
        assert_eq!(nsub.taint_signals.mock_passthrough_assert_count, 1, "{:?}", nsub.taint_signals);
        let moq = cs_recs.iter().find(|r| r.test_id == "AliasTests::MoqRealSut").expect("moq");
        assert_eq!(moq.taint_signals.mock_passthrough_assert_count, 0, "{:?}", moq.taint_signals);
        assert!(moq.taint_signals.sut_ret_value_assert_count >= 1, "{:?}", moq.taint_signals);
        let _ = fs::remove_dir_all(&cs_root);

        // Rust: let mock = Mock::new(); let x = mock.fetch(); assert_eq!(x, 42);
        let rs_root = temp_repo("v2-rs-mock-alias");
        write_file(
            &rs_root,
            "src/lib.rs",
            "#[cfg(test)]\nmod tests {\n    #[test]\n    fn mock_alias() {\n        let mock = Mock::new();\n        let x = mock.fetch();\n        assert_eq!(x, 42);\n    }\n}\n",
        );
        let rs_recs = build_records(&rs_root, "rs-alias").unwrap();
        let rs_r = rs_recs.iter().find(|r| r.test_id == "tests::mock_alias").expect("rs alias");
        assert_eq!(rs_r.taint_signals.mock_passthrough_assert_count, 1, "{:?}", rs_r.taint_signals);
        let _ = fs::remove_dir_all(&rs_root);
    }

    #[test]
    fn v2_1_csharp_assertions_nonprod_filter_mock_domain_and_multiline() {
        let cs_root = temp_repo("v21-cs-fixes");
        write_file(
            &cs_root,
            "App/Calc.cs",
            "namespace App;\npublic class Calc {\n    public int Add(int x) => x + 1;\n    public string Format(int x) => x.ToString();\n}\n",
        );
        write_file(
            &cs_root,
            "App.Tests/MockClock.cs",
            "namespace App.Tests;\npublic class MockClock { public int Now() => 1; }\n",
        );
        write_file(
            &cs_root,
            "App.Tests/CalcTests.cs",
            "using Xunit;\nusing App;\nnamespace App.Tests;\npublic class CalcTests {\n    [Fact]\n    public void MultilineFluentAndDomainMock() {\n        var clock = new MockClock();\n        var calc = new Calc();\n        var val =\n            calc.Add(clock.Now());\n        val.Should().Be(2);\n    }\n    [Fact]\n    public void NUnitAndShouldly() {\n        var calc = new Calc();\n        var s = calc.Format(3);\n        Assert.AreEqual(\"3\", s);\n        s.ShouldBe(\"3\");\n        StringAssert.Contains(\"3\", s);\n    }\n    [Fact]\n    public void SmokeFluentAndNull() {\n        var calc = new Calc();\n        var s = calc.Format(3);\n        s.Should().NotBeNull();\n        Assert.IsNull(s);\n    }\n}\n",
        );
        let recs = build_records(&cs_root, "cs-v21").unwrap();
        let ml = recs.iter().find(|r| r.test_id == "CalcTests::MultilineFluentAndDomainMock").expect("ml");
        assert_eq!(ml.static_signals.mock_setups, 0, "MockClock domain class must not count as mock: {:?}", ml.static_signals);
        assert!(ml.static_signals.assertions >= 1, "FluentAssertions .Should() must count: {:?}", ml.static_signals);
        assert!(ml.resolved_sut.iter().all(|s| !s.path.contains(".Tests/")), "Tests/ fake leaked: {:?}", ml.resolved_sut);
        assert!(ml.taint_signals.sut_ret_value_assert_count >= 1, "multiline assign lost SUT taint: {:?}", ml.taint_signals);

        let nu = recs.iter().find(|r| r.test_id == "CalcTests::NUnitAndShouldly").expect("nu");
        assert_eq!(nu.static_signals.assertions, 3, "NUnit + Shouldly + StringAssert: {:?}", nu.static_signals);
        assert!(nu.taint_signals.sut_ret_value_assert_count >= 1, "{:?}", nu.taint_signals);

        let sm = recs.iter().find(|r| r.test_id == "CalcTests::SmokeFluentAndNull").expect("sm");
        assert!(sm.taint_signals.sut_ret_smoke_assert_count >= 2, "{:?}", sm.taint_signals);
        let _ = fs::remove_dir_all(&cs_root);
    }

    #[test]
    fn v2_1_rust_multiline_format_helper_smoke_and_unwrap() {
        let rs_root = temp_repo("v21-rs-fixes");
        write_file(
            &rs_root,
            "src/lib.rs",
            "pub fn parse_item(s: &str) -> Result<Vec<i32>, &'static str> {\n    if s.is_empty() { Err(\"empty\") } else { Ok(vec![1]) }\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n    fn run_parse(s: &str) -> Vec<i32> { parse_item(s).unwrap() }\n    #[test]\n    fn multiline_and_is_err_not_smoke() {\n        let err =\n            parse_item(\"\").unwrap_err();\n        assert!(parse_item(\"\").is_err());\n        assert_eq!(err, \"empty\");\n    }\n    #[test]\n    fn format_and_helper_taint() {\n        let _direct = parse_item(\"a\");\n        let out = run_parse(\"ok\");\n        let view = format!(\"{out:?}\");\n        assert!(view.contains(\"1\"));\n    }\n    #[test]\n    fn matches_wildcard_and_len_gt_zero_smoke() {\n        let out = parse_item(\"ok\");\n        assert!(matches!(out, Ok(_)));\n        assert!(out.unwrap().len() > 0);\n    }\n    #[test]\n    fn unwrap_only_zero_assertions() {\n        let _ = parse_item(\"ok\").unwrap();\n    }\n}\n",
        );
        let recs = build_records(&rs_root, "rs-v21").unwrap();
        let ml = recs.iter().find(|r| r.test_id == "tests::multiline_and_is_err_not_smoke").expect("ml");
        assert!(ml.taint_signals.sut_ret_value_assert_count >= 1, "multiline + is_err: {:?}", ml.taint_signals);
        assert_eq!(ml.taint_signals.weak_variant_only_asserts, 1, "v3.2 is_err is weak variant-only: {:?}", ml.taint_signals);
        assert_eq!(ml.taint_signals.sut_ret_smoke_assert_count, 1, "v3.2 is_err counts as smoke: {:?}", ml.taint_signals);

        let fh = recs.iter().find(|r| r.test_id == "tests::format_and_helper_taint").expect("fh");
        assert!(fh.taint_signals.sut_ret_value_assert_count >= 1, "format!/helper taint: {:?}", fh.taint_signals);

        let sw = recs.iter().find(|r| r.test_id == "tests::matches_wildcard_and_len_gt_zero_smoke").expect("sw");
        assert!(sw.taint_signals.sut_ret_smoke_assert_count >= 2, "matches!/len>0 smoke: {:?}", sw.taint_signals);

        let uo = recs.iter().find(|r| r.test_id == "tests::unwrap_only_zero_assertions").expect("uo");
        assert_eq!(uo.static_signals.assertions, 0, ".unwrap() must not inflate assertions: {:?}", uo.static_signals);
        let _ = fs::remove_dir_all(&rs_root);
    }

    #[test]
    fn reextract_record_upgrades_v2_to_v2_1_semantics() {
        let mut cs_rec = DumpRecord {
            schema_version: 2,
            extractor_version: "2.2".into(),
            repo_id: "r".into(),
            test_id: "T::M".into(),
            test_selector: "T.M".into(),
            language: "csharp".into(),
            file_path: "App.Tests/T.cs".into(),
            span: [1, 10],
            test_code_normalized: "[Fact]\npublic void test_fn() {\n    var clock = new MockClock();\n    var val =\n        calc.Add(clock.Now());\n    Assert.AreEqual(2, val);\n    val.Should().Be(2);\n    StringAssert.Contains(\"2\", val.ToString());\n}".into(),
            inlined_helpers: vec![],
            resolved_sut: vec![
                SutEntry { path: "App.Tests/MockClock.cs".into(), symbol: "MockClock".into(), code: "class MockClock {}".into(), line_span: [1, 1] },
                SutEntry { path: "App/Calc.cs".into(), symbol: "Calc.Add".into(), code: "public int Add(int x) => x + 1;".into(), line_span: [1, 1] },
            ],
            resolved_sut_callees: vec![],
            module_ids: vec![],
            module_id: "App/Calc.cs".into(),
            module_resolved: true,
            sut_file_path: Some("App.Tests/MockClock.cs".into()),
            sut_line_span: Some([1, 1]),
            static_signals: StaticSignals { assertions: 0, mock_setups: 1, mock_verifies: 0, cannot_fail: false, rules: vec![] },
            helper_line_spans: vec![],
            diff_reason: None,
            taint_signals: TaintSignals::default(),
            assertion_sites: vec![],
        };
        reextract_record(&mut cs_rec);
        assert_eq!(cs_rec.resolved_sut.len(), 1);
        assert_eq!(cs_rec.sut_file_path.as_deref(), Some("App/Calc.cs"));
        assert_eq!(cs_rec.static_signals.assertions, 3, "{:?}", cs_rec.static_signals);
        assert_eq!(cs_rec.static_signals.mock_setups, 0, "{:?}", cs_rec.static_signals);
        assert!(cs_rec.taint_signals.sut_ret_value_assert_count >= 1, "{:?}", cs_rec.taint_signals);

        let mut rs_rec = DumpRecord {
            schema_version: 2,
            extractor_version: "2.2".into(),
            repo_id: "r".into(),
            test_id: "tests::f".into(),
            test_selector: "tests::f".into(),
            language: "rust".into(),
            file_path: "src/lib.rs".into(),
            span: [1, 10],
            test_code_normalized: "#[test]\nfn test_fn() {\n    let err =\n        parse(\"\").unwrap_err();\n    assert!(parse(\"\").is_err());\n    let out = parse(\"x\").unwrap();\n    let view = format!(\"{out:?}\");\n    assert!(view.contains(\"1\"));\n    assert!(matches!(parse(\"x\"), Ok(_)));\n}".into(),
            inlined_helpers: vec![],
            resolved_sut: vec![SutEntry { path: "src/lib.rs".into(), symbol: "parse".into(), code: "pub fn parse(s: &str) -> Result<i32, &str> { Ok(1) }".into(), line_span: [1, 1] }],
            resolved_sut_callees: vec![],
            module_ids: vec![],
            module_id: "src/lib.rs".into(),
            module_resolved: true,
            sut_file_path: Some("src/lib.rs".into()),
            sut_line_span: Some([1, 1]),
            static_signals: StaticSignals { assertions: 9, mock_setups: 0, mock_verifies: 0, cannot_fail: false, rules: vec![] },
            helper_line_spans: vec![],
            diff_reason: None,
            taint_signals: TaintSignals::default(),
            assertion_sites: vec![],
        };
        reextract_record(&mut rs_rec);
        assert_eq!(rs_rec.static_signals.assertions, 3, "unwrap/unwrap_err excluded: {:?}", rs_rec.static_signals);
        assert!(rs_rec.taint_signals.sut_ret_value_assert_count >= 1, "{:?}", rs_rec.taint_signals);
        assert!(rs_rec.taint_signals.sut_ret_smoke_assert_count >= 1, "{:?}", rs_rec.taint_signals);
    }

    #[test]
    fn stateful_receiver_coinvocation_csharp_add_get_count() {
        let root = temp_repo("cs-coinvoke");
        write_file(
            &root,
            "App/Store.cs",
            "namespace App;
public class Store
{
    private int count;
    public void Add(int x) { count += x; }
    public int Get() => count;
    public int Count => count;
}
",
        );
        write_file(
            &root,
            "App.Tests/StoreTests.cs",
            "using Xunit;
using App;
namespace App.Tests;
public class StoreTests
{
    [Fact]
    public void StatefulAddObserver()
    {
        var store = new Store();
        store.Add(1);
        Assert.Equal(1, store.Get());
        Assert.Equal(1, store.Count);
    }
}
",
        );
        let records = build_records(&root, "cs-coinvoke").unwrap();
        let rec = records
            .iter()
            .find(|r| r.test_id == "StoreTests::StatefulAddObserver")
            .expect("cs stateful record");
        assert!(rec.resolved_sut.iter().any(|s| s.symbol == "Store.Add"), "{:?}", rec.resolved_sut);
        assert!(
            rec.resolved_sut_callees.iter().any(|c| c.path == "App/Store.cs" && c.symbol == "Store.Get"),
            "observer Get() must be bundled as callee: callees={:?} sut={:?}",
            rec.resolved_sut_callees,
            rec.resolved_sut
        );
        assert!(
            rec.taint_signals.sut_stateful_observer_assert_count >= 1,
            "{:?}",
            rec.taint_signals
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stateful_receiver_coinvocation_rust_push_len_get() {
        let root = temp_repo("rs-coinvoke");
        write_file(
            &root,
            "src/buffer.rs",
            "pub struct Buffer { items: Vec<i32> }
impl Buffer {
    pub fn new() -> Self { Self { items: Vec::new() } }
    pub fn push_item(&mut self, x: i32) { self.items.push(x); }
    pub fn len(&self) -> usize { self.items.len() }
    pub fn get(&self, i: usize) -> Option<i32> { self.items.get(i).copied() }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stateful_push_observer() {
        let mut buf = Buffer::new();
        buf.push_item(1);
        assert_eq!(buf.len(), 1);
        assert_eq!(buf.get(0), Some(1));
    }
}
",
        );
        let records = build_records(&root, "rs-coinvoke").unwrap();
        let rec = records
            .iter()
            .find(|r| r.test_id == "tests::stateful_push_observer")
            .expect("rs stateful record");
        assert!(rec.resolved_sut.iter().any(|s| s.symbol == "Buffer.push_item"), "{:?}", rec.resolved_sut);
        assert!(
            rec.resolved_sut_callees.iter().any(|c| c.symbol == "Buffer.len"),
            "observer len() must be bundled as callee: callees={:?} sut={:?}",
            rec.resolved_sut_callees,
            rec.resolved_sut
        );
        assert!(
            rec.resolved_sut_callees.iter().any(|c| c.symbol == "Buffer.get"),
            "observer get() must be bundled as callee: {:?}",
            rec.resolved_sut_callees
        );
        assert!(
            rec.taint_signals.sut_stateful_observer_assert_count >= 1,
            "{:?}",
            rec.taint_signals
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn wildcard_mock_verify_signals_across_csharp_ts_python() {
        // C# It.IsAny
        let cs = temp_repo("wild-cs");
        write_file(
            &cs,
            "App/IClock.cs",
            "namespace App;
public interface IClock { int Now(); string Say(string s); }
",
        );
        write_file(
            &cs,
            "App.Tests/ClockTests.cs",
            "using Moq;
using Xunit;
using App;
namespace App.Tests;
public class ClockTests
{
    [Fact]
    public void WildcardVerify()
    {
        var mock = new Mock<IClock>();
        mock.Setup(x => x.Now()).Returns(1);
        mock.Verify(x => x.Say(It.IsAny<string>()), Times.Once);
    }
}
",
        );
        let cs_recs = build_records(&cs, "wild-cs").unwrap();
        let cs_rec = cs_recs
            .iter()
            .find(|r| r.test_id == "ClockTests::WildcardVerify")
            .expect("cs wildcard record");
        assert_eq!(cs_rec.taint_signals.wildcard_mock_verify_count, 1, "{:?}", cs_rec.taint_signals);
        let _ = fs::remove_dir_all(&cs);

        // TypeScript expect.anything / expect.any
        let ts = temp_repo("wild-ts");
        write_file(
            &ts,
            "src/store.ts",
            "export class Store {
  items: number[] = [];
  add(x: number) { this.items.push(x); }
}
",
        );
        write_file(
            &ts,
            "src/__tests__/store.test.ts",
            "import { describe, it, expect, vi } from 'vitest';
import { Store } from '../store';
describe('store', () => {
  it('wildcard verify', () => {
    const spy = vi.fn();
    spy('x');
    expect(spy).toHaveBeenCalledWith(expect.anything());
    expect(spy).toHaveBeenCalledWith(expect.any(String));
  });
});
",
        );
        let ts_recs = build_records(&ts, "wild-ts").unwrap();
        let ts_rec = ts_recs
            .iter()
            .find(|r| r.test_id.contains("wildcard verify"))
            .expect("ts wildcard record");
        assert_eq!(ts_rec.taint_signals.wildcard_mock_verify_count, 2, "{:?}", ts_rec.taint_signals);
        let _ = fs::remove_dir_all(&ts);

        // Python ANY positive and COMPANY negative
        let py = temp_repo("wild-py");
        write_file(
            &py,
            "pkg/client.py",
            "class Client:
    def send(self, name: str) -> int:
        return len(name)
",
        );
        write_file(
            &py,
            "tests/test_client.py",
            "from pkg.client import Client

def test_wildcard_any(mock_client):
    mock_client.send.return_value = 1
    mock_client.send.assert_called_with(ANY)
    assert mock_client.send('x') == 1

def test_company_not_wildcard(mock_client):
    mock_client.send.assert_called_with('COMPANY')
",
        );
        let py_recs = build_records(&py, "wild-py").unwrap();
        let py_any = py_recs
            .iter()
            .find(|r| r.test_id.contains("test_wildcard_any"))
            .expect("py wildcard record");
        assert_eq!(py_any.taint_signals.wildcard_mock_verify_count, 1, "{:?}", py_any.taint_signals);
        let py_neg = py_recs
            .iter()
            .find(|r| r.test_id.contains("test_company_not_wildcard"))
            .expect("py negative record");
        assert_eq!(py_neg.taint_signals.wildcard_mock_verify_count, 0, "COMPANY must not trigger ANY: {:?}", py_neg.taint_signals);
        let _ = fs::remove_dir_all(&py);
    }

    fn taint_for(lang: &str, code: &str, sym: &str) -> TaintSignals {
        let sut = vec![SutEntry {
            path: "src/sut.py".into(),
            symbol: sym.into(),
            code: String::new(),
            line_span: [1, 1],
        }];
        let ss = StaticSignals { assertions: 1, mock_setups: 0, mock_verifies: 0, cannot_fail: false, rules: vec![] };
        taint::compute_taint_signals(lang, code, &[], &sut, &[], None, &ss)
    }

    #[test]
    fn phantom_python_guarded_loop_and_try_except() {
        let loop_t = taint_for(
            "python",
            "def test_loop(sut):\n    for item in sut():\n        assert item.price == 42",
            "sut",
        );
        assert!(loop_t.guarded_or_unawaited_assert_count >= 1, "{:?}", loop_t);
        assert_eq!(loop_t.sut_ret_value_assert_count, 0, "{:?}", loop_t);

        let try_t = taint_for(
            "python",
            "def test_try(sut):\n    try:\n        sut()\n    except ValueError as e:\n        assert \"bad\" in str(e)",
            "sut",
        );
        assert!(try_t.guarded_or_unawaited_assert_count >= 1, "{:?}", try_t);
        assert_eq!(try_t.sut_ret_value_assert_count, 0, "{:?}", try_t);
    }

    #[test]
    fn phantom_python_exempt_guards_and_match_raises() {
        let raises_t = taint_for(
            "python",
            "def test_raises(sut):\n    with pytest.raises(ValueError, match=\"bad\"):\n        sut()",
            "sut",
        );
        assert_eq!(raises_t.guarded_or_unawaited_assert_count, 0, "{:?}", raises_t);

        let if_else_t = taint_for(
            "python",
            "def test_if_else():\n    if cond:\n        assert x == 1\n    else:\n        pytest.fail(\"missing\")",
            "sut",
        );
        assert_eq!(if_else_t.guarded_or_unawaited_assert_count, 0, "{:?}", if_else_t);
    }

    #[test]
    fn phantom_python_broad_multi_statement_raises() {
        let t = taint_for(
            "python",
            "def test_broad(sut):\n    with pytest.raises(Exception):\n        a = prep()\n        sut(a)",
            "sut",
        );
        assert!(t.guarded_or_unawaited_assert_count >= 1, "{:?}", t);
    }

    #[test]
    fn phantom_ts_floating_unawaited_expect() {
        let t = taint_for(
            "typescript",
            "expect(asyncSut()).resolves.toEqual(expected);",
            "asyncSut",
        );
        assert_eq!(t.guarded_or_unawaited_assert_count, 1, "{:?}", t);
        assert_eq!(t.sut_ret_value_assert_count, 0, "{:?}", t);
    }

    #[test]
    fn phantom_ts_exempt_awaited_returned_and_count_guard() {
        let awaited = taint_for(
            "typescript",
            "await expect(asyncSut()).resolves.toEqual(expected);",
            "asyncSut",
        );
        assert_eq!(awaited.guarded_or_unawaited_assert_count, 0, "{:?}", awaited);

        let returned = taint_for(
            "typescript",
            "return expect(asyncSut()).resolves.toEqual(expected);",
            "asyncSut",
        );
        assert_eq!(returned.guarded_or_unawaited_assert_count, 0, "{:?}", returned);

        let guarded = taint_for(
            "typescript",
            "expect.assertions(1);\nif (x) { expect(sut()).toBe(1); }",
            "sut",
        );
        assert_eq!(guarded.guarded_or_unawaited_assert_count, 0, "{:?}", guarded);
    }

    #[test]
    fn phantom_ts_broad_multi_statement_tothrow() {
        let t = taint_for(
            "typescript",
            "expect(() => { setup(); sut(); }).toThrow()",
            "sut",
        );
        assert!(t.guarded_or_unawaited_assert_count >= 1, "{:?}", t);
    }

    #[test]
    fn phantom_csharp_throws_and_catch_guarded() {
        let throws = taint_for(
            "csharp",
            "Assert.Throws<Exception>(() => { Setup(); Sut(); });",
            "Sut",
        );
        assert!(throws.guarded_or_unawaited_assert_count >= 1, "{:?}", throws);
        assert_eq!(throws.sut_ret_value_assert_count, 0, "{:?}", throws);

        let caught = taint_for(
            "csharp",
            "try { Sut(); } catch (Exception ex) { Assert.Equal(\"x\", ex.Message); }",
            "Sut",
        );
        assert!(caught.guarded_or_unawaited_assert_count >= 1, "{:?}", caught);
        assert_eq!(caught.sut_ret_value_assert_count, 0, "{:?}", caught);
    }

    #[test]
    fn phantom_rust_for_and_if_let_guarded() {
        let for_t = taint_for(
            "rust",
            "for item in sut() { assert_eq!(item.price, 42); }",
            "sut",
        );
        assert!(for_t.guarded_or_unawaited_assert_count >= 1, "{:?}", for_t);
        assert_eq!(for_t.sut_ret_value_assert_count, 0, "{:?}", for_t);

        let if_t = taint_for(
            "rust",
            "if let Some(v) = sut() { assert_eq!(v, 1); }",
            "sut",
        );
        assert!(if_t.guarded_or_unawaited_assert_count >= 1, "{:?}", if_t);
        assert_eq!(if_t.sut_ret_value_assert_count, 0, "{:?}", if_t);
    }

    #[test]
    fn legacy_v2_1_defaults_and_v2_2_reextract() {
        let legacy = r#"{"schema_version":2,"repo_id":"r","test_id":"t","test_selector":"t","language":"python","file_path":"t.py","span":[1,2],"test_code_normalized":"def test_x():\n    assert x == 1","static_signals":{"assertions":1,"mock_setups":0,"mock_verifies":0,"cannot_fail":false},"taint_signals":{"mock_passthrough_assert_count":0,"mock_passthrough_ratio":0.0,"untouched_literal_assert_count":0,"sut_ret_value_assert_count":0,"sut_ret_smoke_assert_count":0,"mock_targets_resolved_sut":false,"mock_verify_only_oracle":false,"sut_return_arity_vs_asserted":0.0,"sut_branch_count":0,"test_distinct_sut_calls":0}}"#;
        let mut rec: DumpRecord = serde_json::from_str(legacy).unwrap();
        assert_eq!(rec.schema_version, 2);
        assert_eq!(rec.extractor_version, "2.1");
        assert_eq!(rec.taint_signals.guarded_or_unawaited_assert_count, 0);
        reextract_record(&mut rec);
        assert_eq!(rec.schema_version, 2);
        assert_eq!(rec.extractor_version, "3.2");
    }

    #[test]
    fn delegated_helper_and_expanded_phantom_signals() {
        let delegated = taint_for(
            "python",
            "def test_delegated(sut):\n    sut_out = sut()\n    AssertPreserved(expected, sut_out)",
            "sut",
        );
        assert!(delegated.delegated_helper_assert_count >= 1, "{:?}", delegated);
        assert!(delegated.sut_ret_value_assert_count >= 1, "{:?}", delegated);

        let implication = taint_for("python", "def test_impl(x, y):\n    assert not x or y", "sut");
        assert!(implication.guarded_or_unawaited_assert_count >= 1, "{:?}", implication);

        let discarded = taint_for(
            "csharp",
            "async Task Test() {\n    _ = sut.RunAsync();\n}",
            "sut",
        );
        assert!(discarded.guarded_or_unawaited_assert_count >= 1, "{:?}", discarded);

        let silent_catch = taint_for(
            "csharp",
            "try { sut(); } catch (Exception) {}",
            "sut",
        );
        assert!(silent_catch.guarded_or_unawaited_assert_count >= 1, "{:?}", silent_catch);
    }

    #[test]
    fn expanded_weak_oracle_structural_signals() {
        let read_verify = taint_for(
            "csharp",
            "mock.Verify(x => x.GetUser(1));",
            "sut",
        );
        assert!(read_verify.read_mock_verify_count >= 1, "{:?}", read_verify);

        let reflection = taint_for(
            "csharp",
            "Assert.NotNull(typeof(Foo).GetProperty(\"Bar\"));",
            "sut",
        );
        assert!(reflection.reflection_metadata_only, "{:?}", reflection);

        let dto = taint_for(
            "csharp",
            "var dto = new Dto(\"alice\", 42);\nAssert.Equal(\"alice\", dto.Name);\nAssert.Equal(42, dto.Age);",
            "sut",
        );
        assert!(dto.constructor_getter_tautology, "{:?}", dto);
    }

    #[test]
    fn v221_rust_match_and_if_let_exhaustive_guards() {
        for fail_arm in [
            "panic!(\"unexpected\")",
            "unreachable!()",
            "todo!()",
            "unimplemented!()",
            "assert!(false, \"unexpected\")",
        ] {
            let match_ok = taint_for(
                "rust",
                &format!("match sut() {{ Ok(v) => assert_eq!(v, 1), Err(_) => {fail_arm}, }}"),
                "sut",
            );
            assert_eq!(match_ok.guarded_or_unawaited_assert_count, 0, "{fail_arm}: {match_ok:?}");
            assert!(match_ok.sut_ret_value_assert_count >= 1, "{fail_arm}: {match_ok:?}");

            let if_let_ok = taint_for(
                "rust",
                &format!("if let Some(v) = sut() {{ assert_eq!(v, 1); }} else {{ {fail_arm}; }}"),
                "sut",
            );
            assert_eq!(if_let_ok.guarded_or_unawaited_assert_count, 0, "{fail_arm}: {if_let_ok:?}");
            assert!(if_let_ok.sut_ret_value_assert_count >= 1, "{fail_arm}: {if_let_ok:?}");
        }

        let silent_match = taint_for(
            "rust",
            "match sut() { Ok(v) => assert_eq!(v, 1), _ => {} }",
            "sut",
        );
        assert!(silent_match.guarded_or_unawaited_assert_count >= 1, "{silent_match:?}");
        assert_eq!(silent_match.sut_ret_value_assert_count, 0, "{silent_match:?}");

        let silent_match_with_other_panic = taint_for(
            "rust",
            "fn t() { let _ = panic!(\"elsewhere\"); match sut() { Ok(v) => assert_eq!(v, 1), _ => {} } }",
            "sut",
        );
        assert!(silent_match_with_other_panic.guarded_or_unawaited_assert_count >= 1, "{silent_match_with_other_panic:?}");

        let unguarded_if_let = taint_for(
            "rust",
            "if let Some(v) = sut() { assert_eq!(v, 1); }",
            "sut",
        );
        assert!(unguarded_if_let.guarded_or_unawaited_assert_count >= 1, "{unguarded_if_let:?}");

        let unguarded_if_let_with_unrelated_panic = taint_for(
            "rust",
            "if let Some(v) = sut() { assert_eq!(v, 1); }\nlet _ = || panic!(\"other\");",
            "sut",
        );
        assert!(unguarded_if_let_with_unrelated_panic.guarded_or_unawaited_assert_count >= 1, "{unguarded_if_let_with_unrelated_panic:?}");
    }

    #[test]
    fn v221_nonempty_literal_for_loops_exempt() {
        let rs_arr = taint_for(
            "rust",
            "for x in [\"a\", \"b\"] { assert_eq!(sut(x), 1); }",
            "sut",
        );
        assert_eq!(rs_arr.guarded_or_unawaited_assert_count, 0, "{rs_arr:?}");
        assert!(rs_arr.sut_ret_value_assert_count >= 1, "{rs_arr:?}");

        let rs_range = taint_for(
            "rust",
            "for i in 0..3 { assert_eq!(sut(i), i); }",
            "sut",
        );
        assert_eq!(rs_range.guarded_or_unawaited_assert_count, 0, "{rs_range:?}");
        assert!(rs_range.sut_ret_value_assert_count >= 1, "{rs_range:?}");

        let py_lit = taint_for(
            "python",
            "def test_lit(sut):\n    for x in [1, 2]:\n        assert sut(x) == x",
            "sut",
        );
        assert_eq!(py_lit.guarded_or_unawaited_assert_count, 0, "{py_lit:?}");
        assert!(py_lit.sut_ret_value_assert_count >= 1, "{py_lit:?}");

        let ts_lit = taint_for(
            "typescript",
            "for (const x of [1, 2]) { expect(sut(x)).toBe(x); }",
            "sut",
        );
        assert_eq!(ts_lit.guarded_or_unawaited_assert_count, 0, "{ts_lit:?}");
        assert!(ts_lit.sut_ret_value_assert_count >= 1, "{ts_lit:?}");

        let dyn_rs = taint_for(
            "rust",
            "for item in sut() { assert_eq!(item.price, 42); }",
            "sut",
        );
        assert!(dyn_rs.guarded_or_unawaited_assert_count >= 1, "{dyn_rs:?}");
        assert_eq!(dyn_rs.sut_ret_value_assert_count, 0, "{dyn_rs:?}");
    }

    #[test]
    fn v221_rust_closure_vs_logical_or() {
        let closure_t = taint_for(
            "rust",
            "assert!(std::panic::catch_unwind(|| sut()).is_err());",
            "sut",
        );
        assert_eq!(closure_t.guarded_or_unawaited_assert_count, 0, "{closure_t:?}");

        let move_closure_t = taint_for(
            "rust",
            "assert!(std::panic::catch_unwind(move || sut()).is_err());",
            "sut",
        );
        assert_eq!(move_closure_t.guarded_or_unawaited_assert_count, 0, "{move_closure_t:?}");

        let logical_or_t = taint_for(
            "rust",
            "assert!(!ok || sut() == 1);",
            "sut",
        );
        assert!(logical_or_t.guarded_or_unawaited_assert_count >= 1, "{logical_or_t:?}");
    }

    #[test]
    fn v221_ts_camelcase_delegated_helpers_and_sut_exclusion() {
        let solver = taint_for(
            "typescript",
            "const problem = sut();\nverifySolverCompletes(problem);",
            "sut",
        );
        assert!(solver.delegated_helper_assert_count >= 1, "{solver:?}");
        assert!(solver.sut_ret_value_assert_count >= 1, "{solver:?}");

        let resp = taint_for(
            "typescript",
            "const res = await sut();\nawait assertResponseValid(res, 200);",
            "sut",
        );
        assert!(resp.delegated_helper_assert_count >= 1, "{resp:?}");
        assert!(resp.sut_ret_value_assert_count >= 1, "{resp:?}");

        let html = taint_for(
            "typescript",
            "const out = sut();\nexpectRenderedHtml(out, \"<p>\");",
            "sut",
        );
        assert!(html.delegated_helper_assert_count >= 1, "{html:?}");
        assert!(html.sut_ret_value_assert_count >= 1, "{html:?}");

        let builtin = taint_for(
            "typescript",
            "const out = sut();\nexpect(out).toBe(1);",
            "sut",
        );
        assert_eq!(builtin.delegated_helper_assert_count, 0, "{builtin:?}");
        assert!(builtin.sut_ret_value_assert_count >= 1, "{builtin:?}");

        let type_only = taint_for(
            "typescript",
            "expectTypeOf(sut()).toBeString();\nassertType<string>(sut());",
            "sut",
        );
        assert_eq!(type_only.delegated_helper_assert_count, 0, "{type_only:?}");

        let sut_self = taint_for(
            "typescript",
            "expect(verifyTime(a, b)).toBe(true);",
            "verifyTime",
        );
        assert_eq!(sut_self.delegated_helper_assert_count, 0, "{sut_self:?}");
        assert!(sut_self.sut_ret_value_assert_count >= 1, "{sut_self:?}");

        let sut_method = taint_for(
            "typescript",
            "const ok = monitor.checkSufficient(100);\nexpect(ok).toBe(true);",
            "checkSufficient",
        );
        assert_eq!(sut_method.delegated_helper_assert_count, 0, "{sut_method:?}");
        assert!(sut_method.sut_ret_value_assert_count >= 1, "{sut_method:?}");

        let to_throw = taint_for(
            "typescript",
            "expect(() => assertDefined(x)).toThrow();",
            "assertDefined",
        );
        assert_eq!(to_throw.delegated_helper_assert_count, 0, "{to_throw:?}");
    }

    #[test]
    fn v3_return_field_projection_populates_taint_signals() {
        let root = temp_repo("v3-fields");
        write_file(
            &root,
            "src/summary.rs",
            "pub struct OrderSummary {\n    pub total: i32,\n    pub tax: i32,\n    pub currency: String,\n}\npub fn build(total: i32, tax: i32) -> OrderSummary {\n    OrderSummary { total, tax, currency: \"USD\".into() }\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn checks_summary() {\n        let res = build(1, 2);\n        assert_eq!(res.total, 1);\n        assert_eq!(res.tax, 2);\n    }\n}\n",
        );
        let records = build_records(&root, "repo").unwrap();
        let rec = records
            .iter()
            .find(|r| r.test_id == "tests::checks_summary")
            .expect("summary test");
        assert_eq!(rec.taint_signals.sut_return_fields, vec!["currency", "tax", "total"]);
        assert_eq!(rec.taint_signals.observed_return_fields, vec!["tax", "total"]);
        assert_eq!(rec.schema_version, 2);
        assert_eq!(rec.extractor_version, CURRENT_EXTRACTOR_VERSION);
        let _ = fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod w25b_tests {
    use super::*;
    use std::fs;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_repo(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("test-audit-{}-{}-{}", name, std::process::id(), nanos));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_file(root: &Path, rel: &str, body: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() { fs::create_dir_all(parent).unwrap(); }
        fs::write(p, body).unwrap();
    }

    #[test]
    fn assertion_sites_python_raw_lines_raises_branch_helper() {
        let root = temp_repo("as-py");
        write_file(
            &root,
            "tests/test_sites.py",
            "import pytest\n\ndef _check_positive(v):\n    assert v > 0\n\ndef test_sites():\n    # raw comment line\n    assert 1 == 1\n    if True:\n        assert 2 == 2\n    else:\n        assert 3 == 3\n    with pytest.raises(ValueError):\n        int('x')\n        assert True\n    _check_positive(2)\n    with pytest.raises(ValueError):\n        assert False\n    self.fail('boom')\n",
        );
        let records = build_records(&root, "as-py").unwrap();
        let rec = records.iter().find(|r| r.test_id == "test_sites").expect("py record");
        let direct: Vec<_> = rec.assertion_sites.iter().filter(|s| s.kind == "direct").collect();
        assert!(direct.iter().any(|s| s.line_span == [8, 8]), "{:?}", rec.assertion_sites);
        assert!(direct.iter().any(|s| s.line_span == [15, 15] && s.inside_raises_body), "{:?}", rec.assertion_sites);
        assert!(!direct.iter().any(|s| s.line_span[0] == 18), "assert False excluded: {:?}", rec.assertion_sites);
        assert!(!rec.assertion_sites.iter().any(|s| s.line_span[0] == 19), "fail excluded: {:?}", rec.assertion_sites);
        let exp: Vec<_> = rec.assertion_sites.iter().filter(|s| s.kind == "expected_exception").collect();
        assert!(exp.iter().any(|s| s.line_span[0] == 13), "{:?}", rec.assertion_sites);
        let g10 = rec.assertion_sites.iter().find(|s| s.line_span == [10, 10]).expect("line10");
        let g12 = rec.assertion_sites.iter().find(|s| s.line_span == [12, 12]).expect("line12");
        assert!(g10.branch_group_id.is_some(), "{:?}", rec.assertion_sites);
        assert_eq!(g10.branch_group_id, g12.branch_group_id);
        assert!(rec.assertion_sites.iter().any(|s| s.kind == "helper_call" && s.line_span[0] == 16), "{:?}", rec.assertion_sites);
        assert!(rec.assertion_sites.iter().any(|s| s.kind == "in_helper" && s.line_span == [4, 4]), "{:?}", rec.assertion_sites);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn assertion_sites_csharp_rust_typescript_raw_lines() {
        let root = temp_repo("as-multi");
        write_file(
            &root,
            "App.Tests/SiteTests.cs",
            "using Xunit;\npublic class SiteTests {\n    [Fact]\n    public void M() {\n        Assert.Equal(1, 1);\n        if (true) { Assert.Equal(2, 2); } else { Assert.Equal(3, 3); }\n        Assert.Throws<System.ArgumentException>(() => { throw new System.ArgumentException(); });\n        Assert.Throws<System.ArgumentException>(() => { Assert.Equal(4, 4); });\n        Assert.Fail(\"no\");\n    }\n}\n",
        );
        write_file(
            &root,
            "src/lib.rs",
            "#[cfg(test)]\nmod tests {\n    fn check(v: i32) { assert!(v > 0); }\n    #[test]\n    fn test_sites() {\n        assert_eq!(1, 1);\n        if true { assert!(true); } else { assert_eq!(1, 1); }\n        check(1);\n        panic!(\"no\");\n    }\n    #[test]\n    #[should_panic(expected = \"boom\")]\n    fn test_panic() { panic!(\"boom\"); }\n}\n",
        );
        write_file(
            &root,
            "src/sites.test.ts",
            "import { describe, it, expect } from 'vitest';\nfunction helper(v: number) { expect(v).toBeGreaterThan(0); }\ndescribe('s', () => {\n  it('t', () => {\n    expect(1).toBe(1);\n    if (true) { expect(2).toBe(2); } else { expect(3).toBe(3); }\n    expect(() => { throw new Error('x'); }).toThrow();\n    expect(() => { expect(1).toBe(1); }).toThrow();\n    helper(1);\n  });\n});\n",
        );
        let records = build_records(&root, "as-multi").unwrap();
        let cs = records.iter().find(|r| r.test_id == "SiteTests::M").expect("cs record");
        assert!(cs.assertion_sites.iter().any(|s| s.kind == "direct" && s.line_span[0] == 5), "{:?}", cs.assertion_sites);
        let cs6: Vec<_> = cs.assertion_sites.iter().filter(|s| s.line_span[0] == 6 && s.kind == "direct").collect();
        assert!(cs6.len() >= 2 && cs6[0].branch_group_id.is_some(), "{:?}", cs.assertion_sites);
        assert!(cs.assertion_sites.iter().any(|s| s.kind == "expected_exception" && s.line_span[0] == 7), "{:?}", cs.assertion_sites);
        assert!(cs.assertion_sites.iter().any(|s| s.kind == "direct" && s.line_span[0] == 8 && s.inside_raises_body), "{:?}", cs.assertion_sites);
        assert!(!cs.assertion_sites.iter().any(|s| s.line_span[0] == 9), "Assert.Fail excluded: {:?}", cs.assertion_sites);

        let rs = records.iter().find(|r| r.test_id == "tests::test_sites").expect("rs record");
        assert!(rs.assertion_sites.iter().any(|s| s.kind == "direct" && s.line_span[0] == 6), "{:?}", rs.assertion_sites);
        let rs7: Vec<_> = rs.assertion_sites.iter().filter(|s| s.line_span[0] == 7 && s.kind == "direct").collect();
        assert!(rs7.len() >= 2 && rs7[0].branch_group_id.is_some(), "{:?}", rs.assertion_sites);
        assert!(rs.assertion_sites.iter().any(|s| s.kind == "helper_call" && s.line_span[0] == 8), "{:?}", rs.assertion_sites);
        assert!(rs.assertion_sites.iter().any(|s| s.kind == "in_helper" && s.line_span[0] == 3), "{:?}", rs.assertion_sites);
        assert!(!rs.assertion_sites.iter().any(|s| s.line_span[0] == 9), "panic excluded: {:?}", rs.assertion_sites);
        let rs_panic = records.iter().find(|r| r.test_id == "tests::test_panic").expect("rs panic");
        assert!(rs_panic.assertion_sites.iter().any(|s| s.kind == "expected_exception" && s.line_span[0] == 12), "{:?}", rs_panic.assertion_sites);

        let ts = records.iter().find(|r| r.test_id == "s > t").expect("ts record");
        assert!(ts.assertion_sites.iter().any(|s| s.kind == "direct" && s.line_span[0] == 5), "{:?}", ts.assertion_sites);
        let ts6: Vec<_> = ts.assertion_sites.iter().filter(|s| s.line_span[0] == 6 && s.kind == "direct").collect();
        assert!(ts6.len() >= 2 && ts6[0].branch_group_id.is_some(), "{:?}", ts.assertion_sites);
        assert!(ts.assertion_sites.iter().any(|s| s.kind == "expected_exception" && s.line_span[0] == 7), "{:?}", ts.assertion_sites);
        assert!(ts.assertion_sites.iter().any(|s| s.kind == "direct" && s.line_span[0] == 8 && s.inside_raises_body), "{:?}", ts.assertion_sites);
        assert!(ts.assertion_sites.iter().any(|s| s.kind == "helper_call" && s.line_span[0] == 9), "{:?}", ts.assertion_sites);
        assert!(ts.assertion_sites.iter().any(|s| s.kind == "in_helper" && s.line_span[0] == 2), "{:?}", ts.assertion_sites);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn outside_method_sut_indexing_python_ts_csharp() {
        let root = temp_repo("outside");
        write_file(&root, "pkg/config.py", "MAX_RETRIES = 3\nSECRET = 'x'\n");
        write_file(
            &root,
            "pkg/tests/test_cfg.py",
            "from pkg.config import MAX_RETRIES\n\ndef test_cfg():\n    assert MAX_RETRIES == 3\n",
        );
        write_file(
            &root,
            "src/config.ts",
            "export const SETTINGS = { retries: 3 };\nexport enum Mode { Fast = 1, Slow = 2 }\n",
        );
        write_file(
            &root,
            "src/config.test.ts",
            "import { describe, it, expect } from 'vitest';\nimport { SETTINGS, Mode } from './config';\ndescribe('cfg', () => {\n  it('loads', () => {\n    expect(SETTINGS.retries).toBe(3);\n    expect(Mode.Fast).toBe(1);\n  });\n});\n",
        );
        write_file(
            &root,
            "App/Config.cs",
            "namespace App;\npublic class Config\n{\n    public const int MaxRetries = 3;\n    public static readonly string Name = \"app\";\n    public int Limit { get; } = 5;\n}\n",
        );
        write_file(
            &root,
            "App.Tests/ConfigTests.cs",
            "using Xunit;\nusing App;\nnamespace App.Tests;\npublic class ConfigTests\n{\n    [Fact]\n    public void ReadsConfig()\n    {\n        Assert.Equal(3, Config.MaxRetries);\n        Assert.Equal(\"app\", Config.Name);\n        Assert.Equal(5, new Config().Limit);\n    }\n}\n",
        );
        let records = build_records(&root, "outside").unwrap();
        let py = records.iter().find(|r| r.test_id == "test_cfg").expect("py");
        assert!(py.resolved_sut.iter().any(|s| s.path == "pkg/config.py" && s.symbol == "MAX_RETRIES"), "{:?}", py.resolved_sut);
        let ts = records.iter().find(|r| r.test_id == "cfg > loads").expect("ts");
        assert!(ts.resolved_sut.iter().any(|s| s.path == "src/config.ts" && s.symbol == "SETTINGS"), "{:?}", ts.resolved_sut);
        assert!(ts.resolved_sut.iter().any(|s| s.path == "src/config.ts" && s.symbol == "Mode"), "{:?}", ts.resolved_sut);
        let cs = records.iter().find(|r| r.test_id == "ConfigTests::ReadsConfig").expect("cs");
        assert!(cs.resolved_sut.iter().any(|s| s.path == "App/Config.cs" && s.symbol == "Config.MaxRetries"), "{:?}", cs.resolved_sut);
        assert!(cs.resolved_sut.iter().any(|s| s.path == "App/Config.cs" && s.symbol == "Config.Name"), "{:?}", cs.resolved_sut);
        assert!(cs.resolved_sut.iter().any(|s| s.path == "App/Config.cs" && s.symbol == "Config.Limit"), "{:?}", cs.resolved_sut);
        let _ = fs::remove_dir_all(&root);
    }

}

#[cfg(test)]
mod w25b_from_str_tests {
    use super::{extract_test_records_from_str, SutEntry};

    #[test]
    fn extract_test_records_from_str_attaches_matching_sut_context() {
        let src = "def test_fn():\n    assert compute(1) == 2\n";
        let sut = vec![SutEntry {
            path: "src/calc.py".into(),
            symbol: "compute".into(),
            code: "def compute(x):\n    return x + 1\n".into(),
            line_span: [1, 2],
        }];
        let recs = extract_test_records_from_str("python", "tests/test_x.py", src, &sut);
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].test_id, "test_fn");
        assert_eq!(recs[0].assertion_sites.len(), 1);
        assert_eq!(recs[0].assertion_sites[0].line_span, [2, 2]);
        assert!(recs[0].resolved_sut.iter().any(|s| s.symbol == "compute"));
        assert!(recs[0].taint_signals.sut_ret_value_assert_count >= 1, "{:?}", recs[0].taint_signals);
    }
}

#[cfg(test)]
mod w25b_review_tests {
    use super::*;
    use std::fs;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_repo(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("test-audit-{}-{}-{}", name, std::process::id(), nanos));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_file(root: &Path, rel: &str, body: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() { fs::create_dir_all(parent).unwrap(); }
        fs::write(p, body).unwrap();
    }

    #[test]
    fn fluent_should_chain_emits_direct_assertion_site() {
        let root = temp_repo("fluent");
        write_file(
            &root,
            "App.Tests/FluentTests.cs",
            "using FluentAssertions;\npublic class FluentTests {\n    [Fact]\n    public void Checks() {\n        var v = 2;\n        v.Should().Be(2);\n        Assert.Fail(\"no\");\n    }\n}\n",
        );
        let records = build_records(&root, "fluent").unwrap();
        let rec = records.iter().find(|r| r.test_id == "FluentTests::Checks").expect("rec");
        assert!(rec.assertion_sites.iter().any(|s| s.kind == "direct" && s.line_span[0] == 6), "{:?}", rec.assertion_sites);
        assert!(!rec.assertion_sites.iter().any(|s| s.line_span[0] == 7), "{:?}", rec.assertion_sites);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn raises_scope_and_helper_sites_are_tightened() {
        let root = temp_repo("raises-scope");
        write_file(
            &root,
            "tests/test_scope.py",
            "import pytest\nfrom unittest import mock\n\ndef _expect_raises():\n    with pytest.raises(ValueError):\n        go()\n\ndef test_nested():\n    with mock.patch('x.y'):\n        with pytest.raises(ValueError):\n            go()\n        assert sibling == 1\n        with pytest.raises(ValueError):\n            go()\n            assert after == 2\n    _expect_raises()\n",
        );
        write_file(
            &root,
            "src/not.test.ts",
            "import { describe, it, expect } from 'vitest';\ndescribe('n', () => {\n  it('x', () => {\n    expect(() => { expect(1).toBe(1); }).not.toThrow();\n    expect(() => { expect(2).toBe(2); }).toThrow();\n  });\n});\n",
        );
        write_file(
            &root,
            "src/Comp.test.tsx",
            "import { describe, it, expect } from 'vitest';\nfunction Badge() { return <div>ok</div>; }\ndescribe('tsx', () => {\n  it('renders', () => {\n    const el = <Badge />;\n    expect(el).toBeTruthy();\n  });\n});\n",
        );
        let records = build_records(&root, "raises-scope").unwrap();
        let py = records.iter().find(|r| r.test_id == "test_nested").expect("py");
        assert!(py.assertion_sites.iter().any(|s| s.kind == "direct" && s.line_span[0] == 12 && !s.inside_raises_body), "{:?}", py.assertion_sites);
        assert!(py.assertion_sites.iter().any(|s| s.kind == "direct" && s.line_span[0] == 15 && s.inside_raises_body), "{:?}", py.assertion_sites);
        assert!(py.assertion_sites.iter().any(|s| s.kind == "in_helper" && s.line_span[0] == 5 && !s.inside_raises_body), "{:?}", py.assertion_sites);
        let ts = records.iter().find(|r| r.test_id == "n > x").expect("ts");
        assert!(ts.assertion_sites.iter().filter(|s| s.kind == "direct" && s.line_span[0] == 4).all(|s| !s.inside_raises_body), "{:?}", ts.assertion_sites);
        assert!(ts.assertion_sites.iter().any(|s| s.kind == "direct" && s.line_span[0] == 5 && s.inside_raises_body), "{:?}", ts.assertion_sites);
        let tsx = records.iter().find(|r| r.test_id == "tsx > renders").expect("tsx");
        assert!(tsx.assertion_sites.iter().any(|s| s.kind == "direct" && s.line_span[0] == 6), "{:?}", tsx.assertion_sites);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn python_local_assert_helpers_win_only_for_bare_and_receiver_calls() {
        let root = temp_repo("local-helper");
        write_file(
            &root,
            "tests/test_local.py",
            "def assert_ok(v):\n    assert v\ndef check(v):\n    assert v\ndef test_helpers():\n    assert_ok(1)\n    check(1)\n    service.check(1)\n    service.assert_ok(1)\n",
        );
        let records = build_records(&root, "local-helper").unwrap();
        let rec = records.iter().find(|r| r.test_id == "test_helpers").expect("rec");
        assert!(rec.assertion_sites.iter().any(|s| s.kind == "helper_call" && s.line_span[0] == 6), "{:?}", rec.assertion_sites);
        assert!(rec.assertion_sites.iter().any(|s| s.kind == "helper_call" && s.line_span[0] == 7), "{:?}", rec.assertion_sites);
        assert!(rec.assertion_sites.iter().any(|s| s.kind == "in_helper" && s.line_span[0] == 2), "{:?}", rec.assertion_sites);
        assert!(rec.assertion_sites.iter().any(|s| s.kind == "in_helper" && s.line_span[0] == 4), "{:?}", rec.assertion_sites);
        assert!(!rec.assertion_sites.iter().any(|s| s.line_span[0] == 8), "{:?}", rec.assertion_sites);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn csharp_field_indexing_uses_modifier_ast_not_string_text() {
        let root = temp_repo("cs-mods");
        write_file(
            &root,
            "App/Consts.cs",
            "namespace App;\npublic class Consts\n{\n    public static readonly int Real = 1;\n    public string Note = \"static const readonly\";\n    public const int Num = 2;\n}\n",
        );
        write_file(
            &root,
            "App.Tests/ConstsTests.cs",
            "using Xunit;\nusing App;\nnamespace App.Tests;\npublic class ConstsTests\n{\n    [Fact]\n    public void Loads()\n    {\n        Assert.Equal(1, Consts.Real);\n        Assert.Equal(2, Consts.Num);\n        Assert.Equal(\"x\", new Consts().Note);\n    }\n}\n",
        );
        let records = build_records(&root, "cs-mods").unwrap();
        let rec = records.iter().find(|r| r.test_id == "ConstsTests::Loads").expect("cs");
        assert!(rec.resolved_sut.iter().any(|s| s.symbol == "Consts.Real"), "{:?}", rec.resolved_sut);
        assert!(rec.resolved_sut.iter().any(|s| s.symbol == "Consts.Num"), "{:?}", rec.resolved_sut);
        assert!(!rec.resolved_sut.iter().any(|s| s.symbol == "Consts.Note"), "{:?}", rec.resolved_sut);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn extract_test_records_from_str_uses_identifier_boundaries() {
        let sut = vec![SutEntry {
            path: "src/calc.py".into(),
            symbol: "compute".into(),
            code: "def compute(x):\n    return x\n".into(),
            line_span: [1, 2],
        }];
        let recs = extract_test_records_from_str(
            "python",
            "tests/test_x.py",
            "def test_x():\n    assert recompute(1) == 2\n",
            &sut,
        );
        assert_eq!(recs.len(), 1);
        assert!(recs[0].resolved_sut.is_empty(), "{:?}", recs[0].resolved_sut);
    }

    #[test]
    fn dump_pairs_python_dataclass_with_helper_method_keeps_class_fallback() {
        let root = temp_repo("py-dataclass-helper-fallback");
        write_file(
            &root,
            "src/score.py",
            "from dataclasses import dataclass\n\n@dataclass\nclass Score:\n    points: int\n    def label(self) -> str:\n        return str(self.points)\n",
        );
        write_file(
            &root,
            "tests/test_score.py",
            "from score import Score\n\ndef test_fields_only():\n    s = Score(points=7)\n    assert s.points == 7\n",
        );
        let recs = build_records(&root, "py-dc").unwrap();
        let rec = recs.iter().find(|r| r.test_id == "test_fields_only").expect("rec");
        let syms: Vec<&str> = rec.resolved_sut.iter().map(|s| s.symbol.as_str()).collect();
        assert_eq!(syms, vec!["Score"], "expected class fallback when no __init__/method resolved: {:?}", syms);
        let _ = fs::remove_dir_all(&root);
    }
}
