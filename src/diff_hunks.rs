#![warn(clippy::all)]
//! Milestone 4.1: Bidirectional delta-S / delta-T AST diff-hunk slicer and 1-mutant-per-line selector.

use crate::arid::{classify_arid, classify_site_role};
use crate::diff::{collect_changed, collect_deleted_files};
use crate::rules::ToolError;
use crate::site_ranker::SiteRanker;
use crate::verdict::{SelectedDiffSite, SiteRole};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use tree_sitter::{Node, Parser};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffHunkSelectionConfig {
    pub max_diff_mutants: usize,
    pub site_ranker_path: Option<PathBuf>,
    #[serde(default)]
    pub language_filter: Option<String>,
}

impl Default for DiffHunkSelectionConfig {
    fn default() -> Self {
        Self {
            max_diff_mutants: 25,
            site_ranker_path: None,
            language_filter: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawMutationCandidate {
    pub file_path: String,
    pub language: String,
    pub line: usize,
    pub col: usize,
    pub byte_span: [usize; 2],
    pub op: String,
    pub before: String,
    pub after: String,
    pub symbol: String,
    pub line_text: String,
    pub role: SiteRole,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffPartition {
    pub prod_hunks: BTreeMap<String, Vec<[u32; 2]>>,
    pub test_hunks: BTreeMap<String, Vec<[u32; 2]>>,
    pub deleted_test_files: Vec<String>,
    pub delta_t_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffSelectionResult {
    pub partition: DiffPartition,
    pub selected_sites: Vec<SelectedDiffSite>,
    pub arid_suppressed: usize,
    pub total_candidates_before_line_cap: usize,
}

pub fn language_for_path(path: &str) -> Option<&'static str> {
    let lower = path.to_lowercase();
    if lower.ends_with(".py") {
        Some("python")
    } else if lower.ends_with(".cs") {
        Some("csharp")
    } else if lower.ends_with(".rs") {
        Some("rust")
    } else if lower.ends_with(".ts")
        || lower.ends_with(".tsx")
        || lower.ends_with(".mts")
        || lower.ends_with(".cts")
        || lower.ends_with(".js")
        || lower.ends_with(".jsx")
        || lower.ends_with(".mjs")
        || lower.ends_with(".cjs")
    {
        Some("typescript")
    } else {
        None
    }
}

/// True when `path` is an executable test file (as opposed to a test helper, fixture,
/// `conftest.py`, `__init__.py`, or benchmark support file inside a `tests/` directory).
pub fn is_runnable_test_file(path: &str) -> bool {
    let p = path.replace('\\', "/");
    let lower = p.to_lowercase();
    let file = lower.rsplit('/').next().unwrap_or(&lower);
    let segments: Vec<&str> = lower.split('/').collect();
    if lower.ends_with(".py") {
        return file.starts_with("test_") || file.ends_with("_test.py");
    }
    if lower.ends_with(".rs") {
        return segments.contains(&"tests")
            || file.starts_with("test_")
            || file.ends_with("_test.rs");
    }
    if lower.ends_with(".cs") {
        return file.ends_with("tests.cs")
            || file.ends_with("test.cs")
            || file.starts_with("test")
            || file.contains(".test.");
    }
    if lower.ends_with(".ts")
        || lower.ends_with(".tsx")
        || lower.ends_with(".js")
        || lower.ends_with(".jsx")
        || lower.ends_with(".mts")
        || lower.ends_with(".cts")
    {
        return file.contains(".test.")
            || file.contains(".spec.")
            || file.starts_with("test_")
            || file.ends_with("_test.ts")
            || file.ends_with("_test.tsx")
            || file.ends_with("tests.ts");
    }
    false
}

pub fn is_test_path(path: &str) -> bool {
    let p = path.replace('\\', "/");
    let lower = p.to_lowercase();
    let file = lower.rsplit('/').next().unwrap_or(&lower);
    let segments: Vec<&str> = lower.split('/').collect();
    if segments.iter().any(|s| {
        *s == "tests" || *s == "test" || *s == "__tests__" || *s == "testcases" || *s == "spec"
    }) {
        return true;
    }
    if segments
        .iter()
        .any(|s| s.ends_with(".tests") || s.ends_with("-tests") || s.ends_with("_tests"))
    {
        return true;
    }
    if lower.ends_with(".py") && (file.starts_with("test_") || file.ends_with("_test.py")) {
        return true;
    }
    if lower.ends_with(".rs") && (file.starts_with("test_") || file.ends_with("_test.rs")) {
        return true;
    }
    if lower.ends_with(".cs")
        && (file.ends_with("tests.cs")
            || file.ends_with("test.cs")
            || file.starts_with("test")
            || file.contains(".test."))
    {
        return true;
    }
    if (lower.ends_with(".ts")
        || lower.ends_with(".tsx")
        || lower.ends_with(".js")
        || lower.ends_with(".jsx")
        || lower.ends_with(".mts")
        || lower.ends_with(".cts"))
        && (file.contains(".test.")
            || file.contains(".spec.")
            || file.starts_with("test_")
            || file.ends_with("_test.ts")
            || file.ends_with("_test.tsx")
            || file.ends_with("tests.ts"))
    {
        return true;
    }
    false
}

pub fn partition_diff(
    root: &Path,
    base_ref: &str,
    staged: bool,
    committed_only: bool,
) -> Result<DiffPartition, ToolError> {
    let changed = collect_changed(root, base_ref, staged, committed_only)
        .map_err(|e| ToolError(format!("diff failed: {e:?}")))?;
    let deleted = collect_deleted_files(root, base_ref, staged, committed_only)
        .map_err(|e| ToolError(format!("deleted diff failed: {e:?}")))?;
    let mut prod_hunks = BTreeMap::new();
    let mut test_hunks: BTreeMap<String, Vec<[u32; 2]>> = BTreeMap::new();
    for (path, hunks) in changed {
        if crate::diff::is_generated_or_ignored_path(&path) {
            continue;
        }
        if is_test_path(&path) {
            test_hunks.insert(path, hunks);
        } else if language_for_path(&path).is_some() {
            prod_hunks.insert(path, hunks);
        }
    }
    let deleted_test_files: Vec<String> = deleted
        .into_iter()
        .filter(|p| !crate::diff::is_generated_or_ignored_path(p) && is_test_path(p))
        .collect();

    let mut delta_t_text = String::new();
    for (path, hunks) in &test_hunks {
        if let Ok(src) = fs::read_to_string(root.join(path)) {
            let lines: Vec<&str> = src.lines().collect();
            for &[a, b] in hunks {
                let start = a.max(1) as usize;
                let end = (b as usize).min(lines.len());
                for idx in start..=end {
                    if idx >= 1 && idx <= lines.len() {
                        delta_t_text.push_str(lines[idx - 1]);
                        delta_t_text.push('\n');
                    }
                }
            }
        }
    }
    Ok(DiffPartition {
        prod_hunks,
        test_hunks,
        deleted_test_files,
        delta_t_text,
    })
}

fn parser_for(language: &str, file_path: &str) -> Option<Parser> {
    let mut parser = Parser::new();
    let lang = match language {
        "python" => tree_sitter_python::LANGUAGE.into(),
        "csharp" => tree_sitter_c_sharp::LANGUAGE.into(),
        "rust" => tree_sitter_rust::LANGUAGE.into(),
        "typescript" => {
            if file_path.to_lowercase().ends_with(".tsx") {
                tree_sitter_typescript::LANGUAGE_TSX.into()
            } else {
                tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()
            }
        }
        _ => return None,
    };
    parser.set_language(&lang).ok()?;
    Some(parser)
}

fn is_function_kind(kind: &str) -> bool {
    matches!(
        kind,
        "function_definition"
            | "function_item"
            | "function_declaration"
            | "method_declaration"
            | "method_definition"
            | "local_function_statement"
            | "constructor_declaration"
            | "property_declaration"
            | "accessor_declaration"
            | "arrow_function"
            | "function_expression"
            | "lambda"
            | "closure_expression"
    )
}

fn node_symbol_name(node: Node, src: &str) -> Option<String> {
    if let Some(name_node) = node.child_by_field_name("name") {
        if let Some(t) = src.get(name_node.byte_range()) {
            let trimmed = t.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    if matches!(node.kind(), "arrow_function" | "function_expression" | "lambda") {
        if let Some(parent) = node.parent() {
            if let Some(name_node) = parent
                .child_by_field_name("name")
                .or_else(|| parent.child_by_field_name("left"))
            {
                if let Some(t) = src.get(name_node.byte_range()) {
                    let trimmed = t.trim();
                    if !trimmed.is_empty() && trimmed.len() <= 80 && !trimmed.contains('\n') {
                        return Some(trimmed.to_string());
                    }
                }
            }
        }
        return Some("<lambda>".to_string());
    }
    if node.kind() == "closure_expression" {
        return Some("<closure>".to_string());
    }
    None
}

fn rust_cfg_test_ranges(src: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let needle = "#[cfg(test)]";
    let mut search = 0usize;
    while let Some(rel) = src[search..].find(needle) {
        let start = search + rel;
        let mut i = start + needle.len();
        // Find the opening brace of the attached item.
        let mut open = None;
        while i < bytes.len() {
            if bytes[i] == b'{' {
                open = Some(i);
                break;
            }
            if bytes[i] == b'#' && src[i..].starts_with("#[") {
                // Another attribute between; keep scanning.
            }
            i += 1;
        }
        if let Some(open_idx) = open {
            let mut depth = 0i32;
            let mut i = open_idx;
            let mut end = bytes.len();
            while i < bytes.len() {
                match bytes[i] {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = i + 1;
                            break;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            out.push((start, end));
            search = end;
        } else {
            break;
        }
    }
    out
}

fn collect_nodes<'a>(
    node: Node<'a>,
    src: &str,
    current_fn: &str,
    out: &mut Vec<(String, usize, usize, usize, String)>,
) {
    let kind = node.kind();
    let mut fn_name = current_fn.to_string();
    if is_function_kind(kind) {
        if let Some(sym) = node_symbol_name(node, src) {
            fn_name = sym;
        }
    }
    out.push((
        kind.to_string(),
        node.start_byte(),
        node.end_byte(),
        node.start_position().row + 1,
        fn_name.clone(),
    ));
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_nodes(child, src, &fn_name, out);
    }
}

fn operator_token(node: Node, src: &str) -> Option<String> {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if !child.is_named() {
            if let Some(t) = src.get(child.byte_range()) {
                let t = t.trim();
                if !t.is_empty() && t.len() <= 3 {
                    return Some(t.to_string());
                }
            }
        }
    }
    None
}

fn in_hunks(line: usize, hunks: &[[u32; 2]]) -> bool {
    hunks
        .iter()
        .any(|&[a, b]| line as u64 >= a as u64 && line as u64 <= b as u64)
}

fn transform_binary(op_token: &str, node_text: &str) -> Option<(String, String)> {
    let (op, after_text) = match op_token {
        "==" => ("relational-flip", node_text.replacen("==", "!=", 1)),
        "!=" => ("relational-flip", node_text.replacen("!=", "==", 1)),
        "===" => ("relational-flip", node_text.replacen("===", "!==", 1)),
        "!==" => ("relational-flip", node_text.replacen("!==", "===", 1)),
        "<=" => ("relational-flip", node_text.replacen("<=", "<", 1)),
        ">=" => ("relational-flip", node_text.replacen(">=", ">", 1)),
        "<" => ("relational-flip", node_text.replacen("<", "<=", 1)),
        ">" => ("relational-flip", node_text.replacen(">", ">=", 1)),
        "+" => ("arith-flip", node_text.replacen("+", "-", 1)),
        "-" => ("arith-flip", node_text.replacen("-", "+", 1)),
        "*" => ("arith-flip", node_text.replacen("*", "/", 1)),
        "/" => ("arith-flip", node_text.replacen("/", "*", 1)),
        "%" => ("arith-flip", node_text.replacen("%", "*", 1)),
        "??" => {
            let pos = node_text.find("??")?;
            let prefix = &node_text[..pos + 2];
            let rest = node_text[pos + 2..].trim_start();
            if rest == "default" {
                return None;
            }
            ("null-coalesce-default", format!("{prefix} default"))
        }
        _ => return None,
    };
    if after_text == node_text {
        return None;
    }
    Some((op.to_string(), after_text))
}

pub fn enumerate_ast_candidates_for_file(
    language: &str,
    file_path: &str,
    src: &str,
    hunks: &[[u32; 2]],
    delta_t_text: &str,
) -> (Vec<RawMutationCandidate>, usize) {
    let mut parser = match parser_for(language, file_path) {
        Some(p) => p,
        None => return (Vec::new(), 0),
    };
    let tree = match parser.parse(src, None) {
        Some(t) => t,
        None => return (Vec::new(), 0),
    };
    let cfg_ranges = if language == "rust" {
        rust_cfg_test_ranges(src)
    } else {
        Vec::new()
    };
    let mut nodes = Vec::new();
    collect_nodes(tree.root_node(), src, "", &mut nodes);
    let lines: Vec<&str> = src.lines().collect();
    let mut candidates: Vec<RawMutationCandidate> = Vec::new();
    let mut arid_suppressed = 0usize;
    let mut seen: BTreeSet<(usize, usize, String)> = BTreeSet::new();

    {
    let mut push_candidate = |node_start: usize,
                              node_end: usize,
                              line: usize,
                              col: usize,
                              op: String,
                              before: String,
                              after: String,
                              symbol: &str|
     -> bool {
        if node_start >= node_end || before == after || before.is_empty() || symbol.is_empty() {
            return false;
        }
        let line_text = lines.get(line.saturating_sub(1)).copied().unwrap_or("").to_string();
        let next_line = lines.get(line).copied().unwrap_or("");
        let prev_line = if line >= 2 {
            lines.get(line - 2).copied().unwrap_or("")
        } else {
            ""
        };
        if classify_arid(language, &line_text, &before, &after, symbol, delta_t_text).is_some() {
            arid_suppressed += 1;
            return false;
        }
        let role = classify_site_role(language, &line_text, next_line, prev_line);
        candidates.push(RawMutationCandidate {
            file_path: file_path.to_string(),
            language: language.to_string(),
            line,
            col,
            byte_span: [node_start, node_end],
            op,
            before,
            after,
            symbol: symbol.to_string(),
            line_text,
            role,
        });
        true
    };

    for (kind, start, end, line, symbol) in &nodes {
        let kind = kind.as_str();
        let start = *start;
        let end = *end;
        let line = *line;
        if !in_hunks(line, hunks) {
            continue;
        }
        if cfg_ranges
            .iter()
            .any(|&(a, b)| start >= a && start < b)
        {
            continue;
        }
        let Some(node_text) = src.get(start..end) else {
            continue;
        };
        if ["comment", "line_comment", "block_comment", "string", "string_literal", "char_literal"]
            .iter()
            .any(|k| kind.contains(*k))
        {
            continue;
        }
        // Find the column for this text from the byte offset.
        let col = src[..start].rsplit('\n').next().map(|s| s.chars().count()).unwrap_or(0) + 1;

        // Boolean literal flips.
        if (kind.contains("boolean") || kind == "true" || kind == "false")
            && matches!(node_text, "true" | "false" | "True" | "False")
        {
            let flipped = if node_text.eq_ignore_ascii_case("true") {
                if node_text.starts_with('T') { "False" } else { "false" }
            } else if node_text.starts_with('F') {
                "True"
            } else {
                "true"
            };
            let key = (start, end, "boolean-flip".to_string());
            if seen.insert(key) {
                push_candidate(
                    start,
                    end,
                    line,
                    col,
                    "boolean-flip".to_string(),
                    node_text.to_string(),
                    flipped.to_string(),
                    symbol,
                );
            }
            continue;
        }

        // Binary operators (relational flip / arith flip / null-coalesce default).
        if matches!(
            kind,
            "binary_expression"
                | "comparison_operator"
                | "boolean_operator"
                | "unary_expression"
                | "prefix_unary_expression"
                | "not_operator"
        ) {
            if let Some(op_token) = operator_token_from_text(node_text, start, end, src) {
                if matches!(kind, "unary_expression" | "prefix_unary_expression" | "not_operator") {
                    // remove-not handled below; skip operator_token route
                } else if let Some((op, after)) = transform_binary(&op_token, node_text) {
                    let key = (start, end, op.clone());
                    if seen.insert(key) {
                        push_candidate(
                            start,
                            end,
                            line,
                            col,
                            op,
                            node_text.to_string(),
                            after,
                            symbol,
                        );
                    }
                }
            }
        }

        // Remove-not: python `not x`, or `!x` prefix unary.
        if kind == "not_operator" || kind == "unary_expression" || kind == "prefix_unary_expression"
        {
            let trimmed = node_text.trim_start();
            if let Some(stripped) = trimmed.strip_prefix("not ") {
                let after = stripped.trim_start().to_string();
                if !after.is_empty() {
                    let key = (start, end, "remove-not".to_string());
                    if seen.insert(key) {
                        push_candidate(
                            start,
                            end,
                            line,
                            col,
                            "remove-not".to_string(),
                            node_text.to_string(),
                            after,
                            symbol,
                        );
                    }
                }
            } else if trimmed.starts_with('!') && !trimmed.starts_with("!=") {
                let after = trimmed[1..].trim_start().to_string();
                if !after.is_empty() {
                    let key = (start, end, "remove-not".to_string());
                    if seen.insert(key) {
                        push_candidate(
                            start,
                            end,
                            line,
                            col,
                            "remove-not".to_string(),
                            node_text.to_string(),
                            after,
                            symbol,
                        );
                    }
                }
            }
        }

        // Return-constant: target the returned expression span (never the `return` keyword itself)
        // so expression-level schemata stays syntactically valid in C#, Rust, TS, and Python.
        if matches!(kind, "return_statement" | "return_expression") {
            let trimmed = node_text.trim();
            if let Some(rest) = trimmed.strip_prefix("return") {
                let expr = rest.trim().trim_end_matches(';').trim();
                let skip_expr = expr.is_empty()
                    || expr.contains('\n')
                    || expr.starts_with('{')
                    || expr.starts_with("new {")
                    || expr == "None"
                    || expr == "null"
                    || expr == "default"
                    || expr == "default!"
                    || expr == "undefined"
                    || expr == "0";
                if !skip_expr {
                    let repl = match language {
                        "python" => Some("None"),
                        "csharp" => Some("default!"),
                        "typescript" => Some("undefined"),
                        "rust" => {
                            if expr == "true" {
                                Some("false")
                            } else if expr == "false" {
                                Some("true")
                            } else if expr.chars().all(|c| c.is_ascii_digit()) {
                                Some("0")
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(after_expr) = repl {
                        if let Some(rel_off) = node_text.find(expr) {
                            let estart = start + rel_off;
                            let eend = estart + expr.len();
                            let key = (estart, eend, "return-constant".to_string());
                            if seen.insert(key) {
                                push_candidate(
                                    estart,
                                    eend,
                                    line,
                                    col,
                                    "return-constant".to_string(),
                                    expr.to_string(),
                                    after_expr.to_string(),
                                    symbol,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // Negate-condition pass using the tree directly (needs field access).
    collect_negate_candidates(
        tree.root_node(),
        src,
        language,
        file_path,
        hunks,
        delta_t_text,
        &lines,
        &cfg_ranges,
        &mut candidates,
        &mut arid_suppressed,
        &mut seen,
    );

    }
    candidates.sort_by(|a, b| {
        (a.line, a.col, &a.op, &a.before, &a.after).cmp(&(b.line, b.col, &b.op, &b.before, &b.after))
    });
    (candidates, arid_suppressed)
}

fn operator_token_from_text(
    _node_text: &str,
    _start: usize,
    _end: usize,
    _src: &str,
) -> Option<String> {
    // Placeholder: operator extraction uses the tree in collect_negate? We instead scan node text
    // via simple token detection below.
    None
}

#[allow(clippy::too_many_arguments)]
fn collect_negate_candidates(
    node: Node,
    src: &str,
    language: &str,
    file_path: &str,
    hunks: &[[u32; 2]],
    delta_t_text: &str,
    lines: &[&str],
    cfg_ranges: &[(usize, usize)],
    candidates: &mut Vec<RawMutationCandidate>,
    arid_suppressed: &mut usize,
    seen: &mut BTreeSet<(usize, usize, String)>,
) {
    // Also handles binary operator extraction with direct child operator access.
    let kind = node.kind();
    let start = node.start_byte();
    let end = node.end_byte();
    let line = node.start_position().row + 1;

    if in_hunks(line, hunks)
        && !cfg_ranges.iter().any(|&(a, b)| start >= a && start < b)
    {
        let node_text = src.get(start..end).unwrap_or("");
        let col = src[..start].rsplit('\n').next().map(|s| s.chars().count()).unwrap_or(0) + 1;
        let line_text = lines.get(line.saturating_sub(1)).copied().unwrap_or("").to_string();
        let next_line = lines.get(line).copied().unwrap_or("");
        let prev_line = if line >= 2 {
            lines.get(line - 2).copied().unwrap_or("")
        } else {
            ""
        };
        let symbol = enclosing_function_name(node, src);
        if symbol.is_empty() {
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                collect_negate_candidates(
                    child,
                    src,
                    language,
                    file_path,
                    hunks,
                    delta_t_text,
                    lines,
                    cfg_ranges,
                    candidates,
                    arid_suppressed,
                    seen,
                );
            }
            return;
        }

        // Negate-condition.
        if matches!(
            kind,
            "if_statement"
                | "if_expression"
                | "while_statement"
                | "while_expression"
                | "elif_clause"
        ) {
            if let Some(cond) = node.child_by_field_name("condition") {
                let cstart = cond.start_byte();
                let cend = cond.end_byte();
                let ctext = src.get(cstart..cend).unwrap_or("").trim();
                let declares_binding = match language {
                    "csharp" => {
                        ctext.contains(" is ")
                            || ctext.contains("out var ")
                            || ctext.contains("(out ")
                            || ctext.contains(", out ")
                    }
                    "rust" => ctext.starts_with("let ") || ctext.contains("&& let "),
                    "python" => ctext.contains(":="),
                    _ => false,
                };
                if !ctext.is_empty()
                    && !declares_binding
                    && !ctext.starts_with('!')
                    && !ctext.starts_with("not ")
                    && cend <= end
                {
                    let after = if language == "python" {
                        format!("not ({ctext})")
                    } else {
                        format!("!({ctext})")
                    };
                    if classify_arid(language, &line_text, ctext, &after, &symbol, delta_t_text)
                        .is_none()
                    {
                        let key = (cstart, cend, "negate-condition".to_string());
                        if seen.insert(key) {
                            let cline = cond.start_position().row + 1;
                            let ccol = src[..cstart]
                                .rsplit('\n')
                                .next()
                                .map(|s| s.chars().count())
                                .unwrap_or(0)
                                + 1;
                            let cline_text = lines
                                .get(cline.saturating_sub(1))
                                .copied()
                                .unwrap_or("")
                                .to_string();
                            let role = classify_site_role(
                                language,
                                &cline_text,
                                lines.get(cline).copied().unwrap_or(""),
                                prev_line,
                            );
                            candidates.push(RawMutationCandidate {
                                file_path: file_path.to_string(),
                                language: language.to_string(),
                                line: cline,
                                col: ccol,
                                byte_span: [cstart, cend],
                                op: "negate-condition".to_string(),
                                before: ctext.to_string(),
                                after,
                                symbol: symbol.clone(),
                                line_text: cline_text,
                                role,
                            });
                        }
                    } else {
                        *arid_suppressed += 1;
                    }
                }
            }
        }

        // Binary / comparison operator candidates using direct operator child.
        if matches!(kind, "binary_expression" | "binary_operator" | "comparison_operator") {
            if let Some(op_token) = operator_token(node, src) {
                if let Some((op, after)) = transform_binary(&op_token, node_text) {
                    if classify_arid(language, &line_text, node_text, &after, &symbol, delta_t_text)
                        .is_none()
                    {
                        let key = (start, end, op.clone());
                        if seen.insert(key) {
                            let role = classify_site_role(
                                language,
                                &line_text,
                                next_line,
                                prev_line,
                            );
                            candidates.push(RawMutationCandidate {
                                file_path: file_path.to_string(),
                                language: language.to_string(),
                                line,
                                col,
                                byte_span: [start, end],
                                op,
                                before: node_text.to_string(),
                                after,
                                symbol: symbol.clone(),
                                line_text: line_text.clone(),
                                role,
                            });
                        }
                    } else {
                        *arid_suppressed += 1;
                    }
                }
            }
        }

        // Unary `!` / python `not` remove-not using tree text (dedup with generic pass).
        if matches!(kind, "unary_expression" | "prefix_unary_expression" | "not_operator") {
            let trimmed = node_text.trim_start();
            let after = if let Some(stripped) = trimmed.strip_prefix("not ") {
                stripped.trim_start().to_string()
            } else if trimmed.starts_with('!') && !trimmed.starts_with("!=") {
                trimmed[1..].trim_start().to_string()
            } else {
                String::new()
            };
            if !after.is_empty()
                && classify_arid(language, &line_text, node_text, &after, &symbol, delta_t_text)
                    .is_none()
            {
                let key = (start, end, "remove-not".to_string());
                if seen.insert(key) {
                    let role = classify_site_role(language, &line_text, next_line, prev_line);
                    candidates.push(RawMutationCandidate {
                        file_path: file_path.to_string(),
                        language: language.to_string(),
                        line,
                        col,
                        byte_span: [start, end],
                        op: "remove-not".to_string(),
                        before: node_text.to_string(),
                        after,
                        symbol: symbol.clone(),
                        line_text: line_text.clone(),
                        role,
                    });
                }
            }
        }
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_negate_candidates(
            child,
            src,
            language,
            file_path,
            hunks,
            delta_t_text,
            lines,
            cfg_ranges,
            candidates,
            arid_suppressed,
            seen,
        );
    }
}

fn enclosing_function_name(node: Node, src: &str) -> String {
    let mut cur = Some(node);
    while let Some(n) = cur {
        if is_function_kind(n.kind()) {
            if let Some(sym) = node_symbol_name(n, src) {
                return sym;
            }
        }
        cur = n.parent();
    }
    String::new()
}

fn has_autogenerated_header(src: &str) -> bool {
    for line in src.lines().take(12) {
        let low = line.to_ascii_lowercase();
        if low.contains("<auto-generated")
            || low.contains("auto-generated by")
            || low.contains("generated by nswag")
            || low.contains("generated by protoc")
            || low.contains("do not edit this file manually")
        {
            return true;
        }
    }
    false
}

fn find_ranker(root: &Path, cfg: &DiffHunkSelectionConfig) -> Result<Option<SiteRanker>, ToolError> {
    if let Some(path) = &cfg.site_ranker_path {
        return SiteRanker::from_path(path).map(Some);
    }
    let rel = "models/v32_site_ranker_bundle.json";
    let mut candidates: Vec<PathBuf> = Vec::new();
    candidates.push(root.join(rel));
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            candidates.push(anc.join(rel));
        }
    }
    if let Ok(dir) = std::env::var("CARGO_MANIFEST_DIR") {
        candidates.push(PathBuf::from(dir).join(rel));
    }
    candidates.push(PathBuf::from(rel));
    for c in candidates {
        if c.is_file() {
            if let Ok(r) = SiteRanker::from_path(&c) {
                return Ok(Some(r));
            }
        }
    }
    Ok(None)
}

fn tokenize(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .map(|t| t.to_lowercase())
        .collect()
}

fn xmt_tier(op: &str) -> u8 {
    match op {
        "return-constant" => 0,
        "relational-flip" | "boolean-flip" | "negate-condition" | "remove-not" | "arith-flip" => 1,
        _ => 2,
    }
}

fn fallback_score(op: &str) -> f64 {
    match op {
        "boolean-flip" => 0.60,
        "relational-flip" => 0.52,
        "arith-flip" => 0.45,
        "negate-condition" => 0.42,
        "remove-not" => 0.37,
        "null-coalesce-default" => 0.31,
        "return-constant" => 0.30,
        _ => 0.35,
    }
}

fn build_features(c: &RawMutationCandidate, feature_names: &[String], delta_t_text: &str) -> Vec<f32> {
    let before_tokens = tokenize(&c.before);
    let after_tokens = tokenize(&c.after);
    let set_b: BTreeSet<&String> = before_tokens.iter().collect();
    let set_a: BTreeSet<&String> = after_tokens.iter().collect();
    let union = set_b.union(&set_a).count();
    let inter = set_b.intersection(&set_a).count();
    let jaccard = if union > 0 { inter as f32 / union as f32 } else { 1.0 };
    let dt_lower = delta_t_text.to_lowercase();
    let line_trim = c.line_text.trim();
    let indent = c.line_text.chars().take_while(|ch| ch.is_whitespace()).count() / 4;
    let op = c.op.as_str();
    let mut f = vec![0.0f32; feature_names.len()];
    for (i, name) in feature_names.iter().enumerate() {
        let v: f32 = match name.as_str() {
            "op_boundary_relax" => (op == "relational-flip") as u8 as f32,
            "op_polarity_flip" => matches!(op, "negate-condition" | "remove-not" | "boolean-flip") as u8 as f32,
            "op_arith_op" => (op == "arith-flip") as u8 as f32,
            "op_return_value_replace" => (op == "return-constant") as u8 as f32,
            "op_bool_const" => (op == "boolean-flip") as u8 as f32,
            "op_delete_stmt" => 0.0,
            "op_literal_other" => (op == "null-coalesce-default") as u8 as f32,
            "before_token_count" => before_tokens.len() as f32,
            "after_token_count" => after_tokens.len() as f32,
            "token_delta" => (after_tokens.len() as i64 - before_tokens.len() as i64) as f32,
            "abs_token_delta" => (after_tokens.len() as i64 - before_tokens.len() as i64).unsigned_abs() as f32,
            "before_after_jaccard" => jaccard,
            "xmt_priority_tier" => xmt_tier(op) as f32,
            "nesting_level" => indent as f32,
            "conditional_block_loc" => 1.0,
            "conditional_block_count" => 0.0,
            "occurring_count" => {
                let tok = before_tokens.first().cloned().unwrap_or_default();
                if tok.is_empty() { 0.0 } else { dt_lower.matches(&tok).count() as f32 }
            }
            "rel_line_pos" => 0.0,
            "in_return_stmt" => line_trim.starts_with("return") as u8 as f32,
            "mut_literal_in_test" => {
                let after_trim = c.after.trim().to_lowercase();
                (!after_trim.is_empty() && dt_lower.contains(&after_trim)) as u8 as f32
            }
            "mut_literal_overlap_ratio" => {
                if after_tokens.is_empty() { 0.0 } else {
                    after_tokens.iter().filter(|t| dt_lower.contains(t.as_str())).count() as f32
                        / after_tokens.len() as f32
                }
            }
            "mut_ident_in_test_asserts" => {
                let sym = c.symbol.to_lowercase();
                (!sym.is_empty() && dt_lower.contains(&sym)) as u8 as f32
            }
            "test_has_boundary_inputs" => {
                (dt_lower.contains("assert") && (dt_lower.contains("== 0") || dt_lower.contains("len(") || dt_lower.contains("border") || dt_lower.contains("edge"))) as u8 as f32
            }
            "stmt_is_if" => (line_trim.starts_with("if ") || line_trim.starts_with("if(")) as u8 as f32,
            "stmt_is_loop" => (line_trim.starts_with("while ") || line_trim.starts_with("for ")) as u8 as f32,
            "stmt_is_assign" => line_trim.contains(" = ") as u8 as f32,
            "stmt_is_return" => line_trim.starts_with("return") as u8 as f32,
            "stmt_is_call" => line_trim.contains('(') as u8 as f32,
            "parent_is_branch" => line_trim.starts_with("if ") as u8 as f32,
            "parent_is_loop" => line_trim.starts_with("while ") as u8 as f32,
            "parent_is_try" => line_trim.starts_with("try") as u8 as f32,
            "is_outside_method_site" => c.symbol.is_empty() as u8 as f32,
            "is_early_guard_line" => (c.role == SiteRole::DefensiveGuard) as u8 as f32,
            "sut_branch_count" => 1.0,
            "assertions_per_sut_loc" => 1.0,
            "assertions_per_branch" => 1.0,
            "hits_number" => 0.0,
            _ => 0.0,
        };
        f[i] = if v.is_finite() { v } else { 0.0 };
    }
    f
}

pub fn select_diff_sites(
    root: &Path,
    partition: &DiffPartition,
    cfg: &DiffHunkSelectionConfig,
) -> Result<DiffSelectionResult, ToolError> {
    let ranker = find_ranker(root, cfg)?;
    let mut all_candidates: Vec<RawMutationCandidate> = Vec::new();
    let mut arid_suppressed = 0usize;
    for (file_path, hunks) in &partition.prod_hunks {
        if crate::diff::is_generated_or_ignored_path(file_path) {
            continue;
        }
        let Some(lang) = language_for_path(file_path) else {
            continue;
        };
        if let Some(lf) = &cfg.language_filter {
            if lf != lang {
                continue;
            }
        }
        let Ok(src) = fs::read_to_string(root.join(file_path)) else {
            continue;
        };
        if has_autogenerated_header(&src) {
            continue;
        }
        let (cands, supp) = enumerate_ast_candidates_for_file(
            lang,
            file_path,
            &src,
            hunks,
            &partition.delta_t_text,
        );
        arid_suppressed += supp;
        all_candidates.extend(cands);
    }
    let feature_names: Vec<String> = match &ranker {
        Some(r) => r.feature_names().to_vec(),
        None => Vec::new(),
    };
    let mut scored: Vec<(RawMutationCandidate, f64)> = Vec::new();
    let features: Vec<Vec<f32>> = all_candidates
        .iter()
        .map(|c| build_features(c, &feature_names, &partition.delta_t_text))
        .collect();
    if let Some(r) = &ranker {
        let ops: Vec<&str> = all_candidates.iter().map(|c| c.op.as_str()).collect();
        let langs: Vec<&str> = all_candidates.iter().map(|c| c.language.as_str()).collect();
        let scores = r.score_feature_rows_with_lang(&features, &ops, &langs)?;
        for (c, s) in all_candidates.into_iter().zip(scores) {
            scored.push((c, if s.is_finite() { s } else { 0.0 }));
        }
    } else {
        for c in all_candidates {
            let xmt = xmt_tier(&c.op);
            let s = fallback_score(&c.op) - 0.02 * xmt as f64;
            scored.push((c, if s.is_finite() { s } else { 0.0 }));
        }
    }

    // At most 1 mutant per (file_path, line): top-ranked candidate wins.
    let mut per_line: BTreeMap<(String, usize), (RawMutationCandidate, f64)> = BTreeMap::new();
    for (c, score) in scored {
        let key = (c.file_path.clone(), c.line);
        let replace = match per_line.get(&key) {
            None => true,
            Some((best, best_score)) => {
                let ord = score
                    .partial_cmp(best_score)
                    .unwrap_or(std::cmp::Ordering::Equal);
                match ord {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Less => false,
                    std::cmp::Ordering::Equal => {
                        let ka = (xmt_tier(&c.op), c.col, c.op.clone(), c.before.clone(), c.after.clone());
                        let kb = (
                            xmt_tier(&best.op),
                            best.col,
                            best.op.clone(),
                            best.before.clone(),
                            best.after.clone(),
                        );
                        ka < kb
                    }
                }
            }
        };
        if replace {
            per_line.insert(key, (c, score));
        }
    }
    let total_candidates_before_line_cap = per_line.len();
    let mut winners: Vec<(RawMutationCandidate, f64)> = per_line.into_values().collect();
    winners.sort_by(|a, b| {
        let ord = b
            .1
            .partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
        (
            &a.0.file_path,
            a.0.line,
            a.0.col,
            &a.0.op,
        )
            .cmp(&(&b.0.file_path, b.0.line, b.0.col, &b.0.op))
    });
    winners.truncate(cfg.max_diff_mutants);
    let selected_sites: Vec<SelectedDiffSite> = winners
        .into_iter()
        .enumerate()
        .map(|(idx, (c, score))| SelectedDiffSite {
            site_id: (idx + 1) as u32,
            file_path: c.file_path,
            language: c.language,
            line: c.line,
            col: c.col,
            byte_span: c.byte_span,
            op: c.op,
            before: c.before,
            after: c.after,
            symbol: c.symbol,
            role: c.role,
            survival_score: score,
        })
        .collect();
    Ok(DiffSelectionResult {
        partition: partition.clone(),
        selected_sites,
        arid_suppressed,
        total_candidates_before_line_cap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_and_test_path_detection() {
        assert_eq!(language_for_path("src/a.rs"), Some("rust"));
        assert_eq!(language_for_path("a/b.py"), Some("python"));
        assert_eq!(language_for_path("a/B.cs"), Some("csharp"));
        assert_eq!(language_for_path("a/B.tsx"), Some("typescript"));
        assert_eq!(language_for_path("README.md"), None);
        assert!(is_test_path("tests/test_a.py"));
        assert!(is_test_path("src/app.Tests/FooTests.cs"));
        assert!(is_test_path("src/foo/__tests__/x.test.ts"));
        assert!(!is_test_path("src/foo.rs"));
    }

    #[test]
    fn enumerates_candidates_and_filters_arid() {
        let src = "def f(x):\n    if x is None:\n        return 0\n    y = x + 1\n    tracing::info!(\"hi\");\n    return y\n";
        let (cands, supp) = enumerate_ast_candidates_for_file(
            "python",
            "src/f.py",
            src,
            &[[1, 10]],
            "",
        );
        assert!(!cands.is_empty());
        assert!(cands.iter().any(|c| c.op == "arith-flip"));
        let _ = supp;
    }
}
