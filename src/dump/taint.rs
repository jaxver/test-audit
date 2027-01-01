#![warn(clippy::all)]

use super::{fields, StaticSignals, SutEntry};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub(super) const TAINT_MOCK_VAL: u8 = 1;
pub(super) const TAINT_LITERAL: u8 = 2;
pub(super) const TAINT_SUT_RET: u8 = 4;
pub(super) const TAINT_SUT_MUTATED_ARG: u8 = 8;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct TaintSignals {
    pub mock_passthrough_assert_count: usize,
    pub mock_passthrough_ratio: f64,
    pub untouched_literal_assert_count: usize,
    pub sut_ret_value_assert_count: usize,
    pub sut_ret_smoke_assert_count: usize,
    pub mock_targets_resolved_sut: bool,
    pub mock_verify_only_oracle: bool,
    pub sut_return_arity_vs_asserted: f64,
    pub sut_branch_count: usize,
    pub test_distinct_sut_calls: usize,
    #[serde(default)]
    pub wildcard_mock_verify_count: usize,
    #[serde(default)]
    pub sut_stateful_observer_assert_count: usize,
    #[serde(default)]
    pub guarded_or_unawaited_assert_count: usize,
    #[serde(default)]
    pub delegated_helper_assert_count: usize,
    #[serde(default)]
    pub read_mock_verify_count: usize,
    #[serde(default)]
    pub reflection_metadata_only: bool,
    #[serde(default)]
    pub constructor_getter_tautology: bool,
    #[serde(default)]
    pub sut_return_fields: Vec<String>,
    #[serde(default)]
    pub observed_return_fields: Vec<String>,
    #[serde(default)]
    pub passthrough_return_fields: Vec<String>,
    #[serde(default)]
    pub sut_field_slice_lines: BTreeMap<String, Vec<usize>>,
    #[serde(default)]
    pub broad_exception_assert_count: usize,
    #[serde(default)]
    pub exact_value_assert_count: usize,
    #[serde(default)]
    pub relational_assert_count: usize,
    #[serde(default)]
    pub presence_only_assert_count: usize,
    #[serde(default)]
    pub mock_scope_external: usize,
    #[serde(default)]
    pub mock_scope_infra: usize,
    #[serde(default)]
    pub mock_scope_logic: usize,
    #[serde(default)]
    pub pbt_empty_property_count: usize,
    #[serde(default)]
    pub mock_verify_predicate_count: usize,
    #[serde(default)]
    pub param_case_count: usize,
    #[serde(default)]
    pub test_has_boundary_inputs: bool,
    #[serde(default)]
    pub weak_variant_only_asserts: usize,
    #[serde(default)]
    pub expected_error_assert_count: usize,
}

const IGNORED_IDENTIFIERS: &[&str] = &[
    "self", "cls", "this", "super", "crate", "let", "mut", "const", "var", "fn", "def", "async",
    "await", "return", "true", "false", "True", "False", "None", "null", "undefined", "if", "else",
    "elif", "for", "in", "while", "match", "new", "assert", "assert_eq", "assert_ne",
    "assert_matches", "expect", "Assert", "pytest", "vi", "jest", "os", "environ", "get", "len",
    "isinstance", "not", "and", "or", "is", "as", "pub", "use", "from", "import", "string", "int",
    "bool", "str", "float", "void", "Ok", "Err", "Some", "vec", "format", "println", "toBe",
    "toEqual", "toStrictEqual", "toBeTruthy", "toBeFalsy", "toBeDefined", "toBeUndefined",
    "toBeNull", "toThrow", "toContain", "toMatch", "toHaveBeenCalled", "toHaveBeenCalledWith",
    "toHaveBeenCalledTimes", "Equal", "NotEqual", "True", "False", "NotNull", "Null", "Contains",
    "Empty", "NotEmpty", "Throws", "ThrowsAsync", "Should", "unwrap", "expect_err", "unwrap_err",
    "is_ok", "is_some", "is_none", "is_err", "clone", "to_string", "toString", "resolves",
    "rejects", "it", "test", "mockReturnValue", "mockResolvedValue", "mockRejectedValue",
    "mockImplementation", "return_value", "side_effect", "Returns", "ReturnsAsync", "Setup",
    "Verify", "monkeypatch", "setenv", "setattr", "patch", "Mock", "MagicMock", "AsyncMock",
];

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_ident(haystack: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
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

fn extract_identifiers(expr: &str) -> Vec<String> {
    let bytes = expr.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let in_format_macro = expr.contains("format!(");
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let q = b;
            i += 1;
            let s_start = i;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == q {
                    break;
                }
                i += 1;
            }
            if in_format_macro && q == b'"' && i <= bytes.len() {
                // Capture `{ident}` / `{ident:...}` placeholders inside format! strings
                let lit = &expr[s_start..i];
                let lb = lit.as_bytes();
                let mut j = 0usize;
                while j < lb.len() {
                    if lb[j] == b'{' {
                        if j + 1 < lb.len() && lb[j + 1] == b'{' {
                            j += 2;
                            continue;
                        }
                        j += 1;
                        if j < lb.len() && (lb[j].is_ascii_alphabetic() || lb[j] == b'_') {
                            let id_s = j;
                            j += 1;
                            while j < lb.len() && is_ident_char(lb[j]) {
                                j += 1;
                            }
                            if j < lb.len() && matches!(lb[j], b'}' | b':') {
                                out.push(lit[id_s..j].to_string());
                            }
                        }
                        continue;
                    }
                    j += 1;
                }
            }
            if i < bytes.len() {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            let tok = &expr[start..i];
            if !IGNORED_IDENTIFIERS.contains(&tok) {
                out.push(tok.to_string());
            }
        } else {
            i += 1;
        }
    }
    out
}

fn extract_quoted_strings(s: &str) -> Vec<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let q = b;
            let start = i + 1;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == q {
                    out.push(s[start..i].to_string());
                    i += 1;
                    break;
                }
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

fn extract_call_arg(s: &str, marker: &str) -> Option<String> {
    let idx = s.find(marker)?;
    let rest = &s[idx + marker.len()..];
    let bytes = rest.as_bytes();
    let mut depth = 1i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if b == b'"' || b == b'\'' {
            in_str = b;
        } else if b == b'(' || b == b'[' || b == b'{' {
            depth += 1;
        } else if b == b')' || b == b']' || b == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(rest[..i].trim().to_string());
            }
        }
        prev = b;
    }
    None
}

fn split_inline_callback_body(stmt: &str) -> Option<Vec<String>> {
    let trimmed = stmt.trim();
    if !(trimmed.contains("=> {") || trimmed.contains("=>{")) {
        return None;
    }
    let is_cb_wrapper = trimmed.starts_with("it(")
        || trimmed.starts_with("it.")
        || trimmed.starts_with("test(")
        || trimmed.starts_with("test.")
        || trimmed.starts_with("beforeEach(")
        || trimmed.starts_with("beforeAll(");
    if !is_cb_wrapper {
        return None;
    }
    let open = trimmed.find('{')?;
    let bytes = trimmed.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    let mut close_opt = None;
    for (i, &b) in bytes.iter().enumerate().skip(open) {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'' | b'`') {
            in_str = b;
        } else if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                close_opt = Some(i);
                break;
            }
        }
        prev = b;
    }
    let close = close_opt?;
    let tail = trimmed[close + 1..].trim();
    if !matches!(tail, "" | ")" | ");") {
        return None;
    }
    let body = &trimmed[open + 1..close];
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut p_depth = 0i32;
    in_str = 0;
    prev = 0;
    for (i, &b) in body.as_bytes().iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'' | b'`') {
            in_str = b;
        } else if matches!(b, b'(' | b'[' | b'{') {
            p_depth += 1;
        } else if matches!(b, b')' | b']' | b'}') {
            p_depth = (p_depth - 1).max(0);
        } else if b == b';' && p_depth == 0 {
            let piece = body[start..i].trim();
            if !piece.is_empty() {
                parts.push(piece.to_string());
            }
            start = i + 1;
        }
        prev = b;
    }
    let rem = body[start..].trim();
    if !rem.is_empty() {
        parts.push(rem.to_string());
    }
    if parts.is_empty() { None } else { Some(parts) }
}

#[derive(Clone, Debug)]
struct LogicalStmt {
    text: String,
    indent: usize,
    brace_depth: usize,
}

fn scan_brace_delta(s: &str) -> i32 {
    let mut delta = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    for &b in s.as_bytes() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'' | b'`') {
            in_str = b;
        } else if b == b'{' {
            delta += 1;
        } else if b == b'}' {
            delta -= 1;
        }
        prev = b;
    }
    delta
}

fn push_logical_stmt(
    stmts: &mut Vec<LogicalStmt>,
    raw: &str,
    indent: usize,
    brace_depth: usize,
) {
    let cleaned = raw.trim().trim_end_matches(';').trim();
    if cleaned.is_empty() {
        return;
    }
    if let Some(inner) = split_inline_callback_body(cleaned) {
        for part in inner {
            stmts.push(LogicalStmt {
                text: part,
                indent,
                brace_depth,
            });
        }
    } else {
        stmts.push(LogicalStmt {
            text: cleaned.to_string(),
            indent,
            brace_depth,
        });
    }
}

fn join_logical_statements(src: &str) -> Vec<LogicalStmt> {
    let mut stmts = Vec::new();
    let mut buf = String::new();
    let mut depth = 0i32;
    let mut brace_depth = 0i32;
    let mut stmt_indent = 0usize;
    let mut stmt_brace_depth = 0usize;
    let raw_lines: Vec<&str> = src.lines().collect();
    for (idx, line) in raw_lines.iter().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let line_indent = line.len() - line.trim_start().len();
        if t.starts_with('@') || t.starts_with("#[") {
            continue;
        }
        if buf.is_empty()
            && t.ends_with('{')
            && (t.contains("=> {") || t.contains("=>{") || t.starts_with("beforeEach(") || t.starts_with("beforeAll("))
        {
            depth = 0;
            brace_depth += scan_brace_delta(t);
            continue;
        }
        if buf.is_empty() && t == "{" {
            depth = 0;
            brace_depth = (brace_depth + scan_brace_delta(t)).max(0);
            continue;
        }
        if buf.is_empty() && matches!(t, "}" | "})" | "});") {
            depth = 0;
            brace_depth = (brace_depth + scan_brace_delta(t)).max(0);
            continue;
        }
        if buf.is_empty() {
            stmt_indent = line_indent;
            stmt_brace_depth = brace_depth.max(0) as usize;
            buf.push_str(t);
        } else {
            buf.push(' ');
            buf.push_str(t);
        }
        let mut in_str: u8 = 0;
        let mut prev = 0u8;
        for &b in t.as_bytes() {
            if in_str != 0 {
                if b == in_str && prev != b'\\' {
                    in_str = 0;
                }
            } else if b == b'"' || b == b'\'' {
                in_str = b;
            } else if matches!(b, b'(' | b'[') {
                depth += 1;
            } else if matches!(b, b')' | b']') {
                depth -= 1;
            }
            prev = b;
        }
        let next_starts_dot = raw_lines[idx + 1..]
            .iter()
            .map(|l| l.trim())
            .find(|l| !l.is_empty())
            .map(|l| l.starts_with('.'))
            .unwrap_or(false);
        let ends_eq = t.ends_with('=') && !t.ends_with("==") && !t.ends_with("!=") && !t.ends_with("<=") && !t.ends_with(">=");
        if depth <= 0 && !ends_eq && !next_starts_dot {
            depth = 0;
            push_logical_stmt(&mut stmts, &buf, stmt_indent, stmt_brace_depth);
            buf.clear();
        }
        if !t.starts_with("//") && !t.starts_with('#') {
            brace_depth = (brace_depth + scan_brace_delta(t)).max(0);
        }
    }
    if !buf.trim().is_empty() {
        push_logical_stmt(&mut stmts, &buf, stmt_indent, stmt_brace_depth);
    }
    stmts
}

fn split_assignment(stmt: &str) -> Option<(Vec<String>, String)> {
    let bytes = stmt.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    for i in 0..bytes.len() {
        let b = bytes[i];
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
            prev = b;
            continue;
        }
        match b {
            b'"' | b'\'' => in_str = b,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = (depth - 1).max(0),
            b'=' if depth == 0 => {
                let next = bytes.get(i + 1).copied().unwrap_or(0);
                // Ignore ==, ===, !=, <=, >=, =>
                if matches!(prev, b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/')
                    || matches!(next, b'=' | b'>')
                {
                    prev = b;
                    continue;
                }
                let lhs_raw = stmt[..i].trim();
                let rhs = stmt[i + 1..].trim();
                if lhs_raw.is_empty() || rhs.is_empty() {
                    return None;
                }
                let mut lhs_clean = lhs_raw;
                for pfx in ["const ", "let mut ", "let ", "var ", "final "] {
                    if let Some(rest) = lhs_clean.strip_prefix(pfx) {
                        lhs_clean = rest.trim();
                    }
                }
                // Strip simple type annotation (`x: int` or `Foo x`)
                let before_colon = lhs_clean.split(':').next().unwrap_or(lhs_clean).trim();
                let vars = if before_colon.starts_with('{')
                    || before_colon.starts_with('[')
                    || before_colon.starts_with('(')
                {
                    extract_identifiers(before_colon)
                } else if let Some(last) = before_colon.split_whitespace().last() {
                    let clean = last.trim_start_matches("self.").trim_start_matches("this.");
                    if clean.bytes().all(is_ident_char) && !clean.is_empty() {
                        vec![clean.to_string()]
                    } else if before_colon.contains('.') {
                        // attribute assignment like `mock.return_value = X`
                        vec![before_colon.to_string()]
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                if vars.is_empty() {
                    return None;
                }
                return Some((vars, rhs.to_string()));
            }
            _ => {}
        }
        prev = b;
    }
    None
}

fn is_mock_setup_expr(s: &str) -> bool {
    [
        "Mock(",
        "MagicMock(",
        "AsyncMock(",
        "vi.fn(",
        "jest.fn(",
        "vi.spyOn(",
        "jest.spyOn(",
        "vi.mock(",
        "jest.mock(",
        "new Mock<",
        "Mock::given(",
        "Mock::new",
        "monkeypatch.setattr(",
        "patch(",
        "patch.object(",
        "mockReturnValue",
        "mockResolvedValue",
        "mockRejectedValue",
        "mockImplementation",
        ".Returns(",
        ".ReturnsAsync(",
        "Substitute.For<",
        "return_value",
        "returning(",
    ]
    .iter()
    .any(|m| s.contains(m))
}

fn is_mock_verify_stmt(s: &str) -> bool {
    [
        "assert_called",
        "assert_not_called",
        "assert_awaited",
        "assert_any_call",
        "assert_has_calls",
        "toHaveBeenCalled",
        "toHaveReturned",
        ".Verify(",
        ".VerifyAll(",
        ".VerifyNoOtherCalls(",
        ".Received(",
        ".call_count",
        ".called",
        ".await_count",
        ".assert_hits(",
        ".received_requests(",
    ]
    .iter()
    .any(|m| s.contains(m))
}

fn is_smoke_assertion(s: &str) -> bool {
    let matches_wildcard = s.contains("matches!(")
        && extract_matches_pattern(s).is_some_and(rust_matches_is_wildcard_only);
    [
        "is not None",
        "is None",
        "isinstance(",
        ".is_ok()",
        ".is_some()",
        ".is_none()",
        ".is_err()",
        ".len() > 0",
        "!is_empty()",
        "!.is_empty()",
        ".is::<",
        ".not.toThrow(",
        ".toThrow(",
        ".toBeDefined(",
        ".toBeTruthy(",
        ".toBeFalsy(",
        ".toBeNull(",
        ".toBeUndefined(",
        ".resolves.toBeUndefined(",
        "Assert.NotNull(",
        "Assert.Null(",
        "Assert.IsNull(",
        "Assert.IsNotNull(",
        "Is.Null",
        ".NotBeNull(",
        ".BeNull(",
        ".BeOfType<",
        ".BeAssignableTo<",
        ".ShouldNotBeNull(",
        ".ShouldBeNull(",
        ".NotThrow(",
        ".NotThrowAsync(",
        ".HaveCountGreaterThan(0)",
        "!= null",
        "== null",
        "!= None",
        "== None",
        "assertNotNull(",
        "assertIsNotNone(",
        "assertIsNone(",
    ]
    .iter()
    .any(|m| s.contains(m))
        || matches_wildcard
        || (s.contains("len(") && s.contains(">= 0"))
}

fn is_rust_snapshot_or_prop_exact(s: &str) -> bool {
    [
        "assert_snapshot!(",
        "assert_debug_snapshot!(",
        "assert_json_snapshot!(",
        "assert_yaml_snapshot!(",
        "assert_ron_snapshot!(",
        "assert_toml_snapshot!(",
        "assert_display_snapshot!(",
        "prop_assert_eq!(",
        "prop_assert_ne!(",
    ]
    .iter()
    .any(|m| s.contains(m))
}

fn is_assertion_stmt(language: &str, s: &str) -> bool {
    if s.starts_with("def ")
        || s.starts_with("fn ")
        || s.starts_with("async fn ")
        || s.starts_with("public ")
        || s.starts_with("private ")
    {
        return false;
    }
    match language {
        "python" => {
            s.starts_with("assert ")
                || s.starts_with("assert(")
                || s.contains("self.assert")
                || s.contains("pytest.raises(")
                || s.contains(".assert_called")
                || s.contains(".assert_not_called")
                || s.contains(".assert_awaited")
        }
        "typescript" => s.contains("expect(") || s.starts_with("assert(") || s.starts_with("assert."),
        "rust" => {
            s.contains("assert!(")
                || s.contains("assert_eq!(")
                || s.contains("assert_ne!(")
                || s.contains("assert_matches!(")
                || s.contains("debug_assert")
                || s.contains("prop_assert")
                || is_rust_snapshot_or_prop_exact(s)
                || s.contains(".assert_hits(")
        }
        "csharp" => {
            s.contains("Assert.")
                || s.contains("StringAssert.")
                || s.contains("CollectionAssert.")
                || s.contains(".Should(")
                || s.contains(".ShouldBe")
                || s.contains(".ShouldNotBe")
                || s.contains(".ShouldThrow")
                || s.contains(".ShouldNotThrow")
                || s.contains(".ShouldContain")
                || s.contains(".ShouldStartWith")
                || s.contains(".ShouldEndWith")
                || s.contains(".ShouldMatch")
                || s.contains(".ShouldNotBeNull")
                || s.contains(".Verify(")
                || s.contains(".Received(")
        }
        _ => s.starts_with("assert ") || s.contains("expect(") || s.contains("Assert."),
    }
}

fn is_pure_literal_expr(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return false;
    }
    if matches!(
        t,
        "true" | "false" | "True" | "False" | "None" | "null" | "undefined" | "[]" | "{}" | "()"
    ) {
        return true;
    }
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"'))
            || (t.starts_with('\'') && t.ends_with('\''))
            || (t.starts_with('`') && t.ends_with('`')))
    {
        return true;
    }
    if t.parse::<f64>().is_ok() {
        return true;
    }
    if (t.starts_with('{') && t.ends_with('}')) || (t.starts_with('[') && t.ends_with(']')) {
        return extract_identifiers(t).is_empty();
    }
    false
}

fn normalize_mock_val_token(raw: &str) -> Option<String> {
    let t = raw.trim().trim_end_matches(',').trim();
    if t.is_empty() || matches!(t, "None" | "null" | "undefined" | "()" | "{}" | "[]") {
        return None;
    }
    if t.len() > 60 {
        return None;
    }
    Some(t.to_string())
}

fn sut_symbol_names(resolved_sut: &[SutEntry], callees: &[SutEntry]) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut call_names = BTreeSet::new();
    let mut full_names = BTreeSet::new();
    for entry in resolved_sut.iter().chain(callees.iter()) {
        full_names.insert(entry.symbol.clone());
        let short = entry
            .symbol
            .rsplit('.')
            .next()
            .unwrap_or(&entry.symbol)
            .rsplit("::")
            .next()
            .unwrap_or(&entry.symbol);
        if short.len() >= 2 && !matches!(short, "new" | "get" | "set" | "run" | "default" | "from" | "clone" | "main" | "init") {
            call_names.insert(short.to_string());
        } else if short.len() >= 2 && (entry.symbol.contains('.') || entry.symbol.contains("::")) {
            // Keep qualified method like `Calc.run` and owner name too
            call_names.insert(entry.symbol.clone());
        }
        // Also add short name for exact match when we have explicit resolved_sut
        if !short.is_empty() && !matches!(short, "get" | "set") {
            call_names.insert(short.to_string());
        }
    }
    (call_names, full_names)
}

fn wildcard_verify_hits(language: &str, stmt: &str) -> usize {
    const MARKERS: &[&str] = &[
        "Verify(",
        "Received(",
        "toHaveBeenCalledWith(",
        "toHaveBeenNthCalledWith(",
        "toHaveBeenLastCalledWith(",
        "assert_called_with(",
        "assert_called_once_with(",
        "assert_any_call(",
    ];
    let mut count = 0usize;
    for marker in MARKERS {
        let Some(arg) = extract_call_arg(stmt, marker) else { continue };
        let hit = match language {
            "csharp" => {
                arg.contains("It.IsAny<")
                    || arg.contains("It.IsAnyType")
                    || arg.contains("Arg.Any<")
            }
            "typescript" => arg.contains("expect.anything(") || arg.contains("expect.any("),
            "python" => {
                arg.contains("mock.ANY")
                    || arg.contains("unittest.mock.ANY")
                    || contains_ident(&arg, "ANY")
            }
            _ => false,
        };
        if hit {
            count += 1;
        }
    }
    count
}

// ---------------------------------------------------------------------------
// v3.2 C# FluentAssertions / Shouldly / Moq / NSubstitute helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct CsMockVerifyInfo {
    predicate_count: usize,
    pure_wildcard_count: usize,
    accessed_properties: BTreeSet<String>,
}

fn extract_lambda_param_props(lambda: &str, out: &mut BTreeSet<String>) {
    let Some(arrow) = lambda.find("=>") else { return };
    let param_raw = lambda[..arrow].trim();
    let param = param_raw
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split(',')
        .next()
        .unwrap_or("")
        .split_whitespace()
        .last()
        .unwrap_or("")
        .trim();
    if param.is_empty() || !param.bytes().all(is_ident_char) {
        return;
    }
    let body = &lambda[arrow + 2..];
    let dot = format!("{param}.");
    let mut pos = 0usize;
    while let Some(rel) = body[pos..].find(&dot) {
        let s = pos + rel + dot.len();
        let rest = &body[s..];
        let end = rest
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(rest.len());
        let prop = &rest[..end];
        if !prop.is_empty() && prop.bytes().next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_') {
            out.insert(prop.to_string());
        }
        pos = s;
    }
}

fn lambda_compares_values(lambda: &str) -> bool {
    let Some(arrow) = lambda.find("=>") else { return false };
    let body = &lambda[arrow + 2..];
    has_equality_operator(body)
        || has_bang_equals(body)
        || has_relational_operator(body)
        || [
            ".Equals(",
            ".Contains(",
            ".StartsWith(",
            ".EndsWith(",
            ".SequenceEqual(",
            ".Any(",
            ".All(",
            ".Count",
        ]
        .iter()
        .any(|m| body.contains(m))
}

fn analyze_cs_mock_verify(stmt: &str) -> CsMockVerifyInfo {
    let mut info = CsMockVerifyInfo::default();
    let mut scope_parts: Vec<String> = Vec::new();
    for marker in ["Verify(", "VerifySet(", "VerifyGet("] {
        for idx in find_marker_positions(stmt, marker) {
            if let Some(arg) = call_args_at(stmt, idx, marker) {
                scope_parts.push(arg);
            }
        }
    }
    if let Some(rpos) = stmt.find(".Received(") {
        // NSubstitute chains `.Received([n]).Method(Arg.Is<...>(...))`
        scope_parts.push(stmt[rpos..].to_string());
    }
    if scope_parts.is_empty() {
        return info;
    }
    for scope in &scope_parts {
        for marker in ["It.Is<", "Arg.Is<"] {
            let mut pos = 0usize;
            while let Some(rel) = scope[pos..].find(marker) {
                let start = pos + rel;
                let after = &scope[start + marker.len()..];
                if let Some(gt_rel) = after.find('>') {
                    let tail = after[gt_rel + 1..].trim_start();
                    if tail.starts_with('(') {
                        let open_abs = start + marker.len() + gt_rel + 1
                            + (after[gt_rel + 1..].len() - tail.len());
                        if let Some(close) = matching_close(scope, open_abs, b'(', b')') {
                            let arg = scope[open_abs + 1..close].trim();
                            if arg.contains("=>") && lambda_compares_values(arg) {
                                info.predicate_count += 1;
                                extract_lambda_param_props(arg, &mut info.accessed_properties);
                            } else if !arg.contains("=>") && !arg.is_empty() {
                                // NSubstitute `Arg.Is<T>(exactVal)`
                                info.predicate_count += 1;
                            }
                            pos = close + 1;
                            continue;
                        }
                    }
                }
                pos = start + marker.len();
            }
        }
        // Also handle non-generic `Arg.Is(x => x.Total == 42)`
        for marker in ["Arg.Is(", "It.Is("] {
            for idx in find_marker_positions(scope, marker) {
                if let Some(arg) = call_args_at(scope, idx, marker) {
                    if arg.contains("=>") && lambda_compares_values(&arg) {
                        info.predicate_count += 1;
                        extract_lambda_param_props(&arg, &mut info.accessed_properties);
                    }
                }
            }
        }
        let has_wildcard = scope.contains("It.IsAny<")
            || scope.contains("It.IsAnyType")
            || scope.contains("Arg.Any<");
        if has_wildcard && info.predicate_count == 0 {
            info.pure_wildcard_count += 1;
        }
    }
    info
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CsFluentKind {
    Value,
    ThrowWithDetail,
    Existence,
    BoolFlag,
    None,
}

fn classify_cs_fluent_stmt(stmt: &str) -> (CsFluentKind, BTreeSet<String>) {
    let mut props = BTreeSet::new();
    // Extract receiver expression before `.Should()` or `.Should*(`
    let extract_recv_props = |recv: &str, out: &mut BTreeSet<String>| {
        let cleaned = recv.trim().trim_start_matches("await ").trim_start_matches('(').trim();
        let bytes = cleaned.as_bytes();
        let mut pos = 0usize;
        while let Some(rel) = cleaned[pos..].find('.') {
            let s = pos + rel + 1;
            let rest = &cleaned[s..];
            let end = rest
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .unwrap_or(rest.len());
            let name = &rest[..end];
            if !name.is_empty()
                && !matches!(name, "Should" | "Result" | "Value" | "Object" | "ToString")
                && !rest[end..].trim_start().starts_with('(')
                && bytes.get(s).is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
            {
                out.insert(name.to_string());
            }
            pos = s;
        }
    };

    if let Some(spos) = stmt.find(".Should()") {
        extract_recv_props(&stmt[..spos], &mut props);
        let after = stmt[spos + ".Should().".len().min(stmt.len() - spos)..].trim_start();
        let verb_end = after
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(after.len());
        let verb = &after[..verb_end];
        let kind = if matches!(verb, "Throw" | "ThrowAsync" | "ThrowExactly" | "ThrowExactlyAsync") {
            if after.contains(".WithMessage(")
                || after.contains(".WithParameterName(")
                || after.contains(".Where(")
            {
                CsFluentKind::ThrowWithDetail
            } else {
                CsFluentKind::Existence
            }
        } else if matches!(
            verb,
            "Be" | "BeEquivalentTo"
                | "Equal"
                | "ContainSingle"
                | "Contain"
                | "HaveCount"
                | "BeGreaterThan"
                | "BeGreaterThanOrEqualTo"
                | "BeLessThan"
                | "BeLessThanOrEqualTo"
                | "BeInRange"
                | "BeApproximately"
                | "Match"
                | "StartWith"
                | "EndWith"
        ) {
            CsFluentKind::Value
        } else if matches!(verb, "BeTrue" | "BeFalse") {
            CsFluentKind::BoolFlag
        } else if matches!(verb, "NotBeNull" | "BeNull" | "BeOfType" | "BeAssignableTo") {
            CsFluentKind::Existence
        } else if verb == "RaisePropertyChangeFor" {
            CsFluentKind::Value
        } else {
            CsFluentKind::None
        };
        return (kind, props);
    }

    // Shouldly verbs: `actual.ShouldBe(expected)`
    for (verb, kind) in [
        (".ShouldBeEquivalentTo(", CsFluentKind::Value),
        (".ShouldContain(", CsFluentKind::Value),
        (".ShouldStartWith(", CsFluentKind::Value),
        (".ShouldEndWith(", CsFluentKind::Value),
        (".ShouldMatch(", CsFluentKind::Value),
        (".ShouldBeGreaterThan(", CsFluentKind::Value),
        (".ShouldBeLessThan(", CsFluentKind::Value),
        (".ShouldBeInRange(", CsFluentKind::Value),
        (".ShouldNotBeNull(", CsFluentKind::Existence),
        (".ShouldBeNull(", CsFluentKind::Existence),
        (".ShouldBeOfType(", CsFluentKind::Existence),
        (".ShouldBeOfType<", CsFluentKind::Existence),
        (".ShouldBeAssignableTo(", CsFluentKind::Existence),
        (".ShouldBeAssignableTo<", CsFluentKind::Existence),
        (".ShouldBeTrue(", CsFluentKind::BoolFlag),
        (".ShouldBeFalse(", CsFluentKind::BoolFlag),
        (".ShouldBe(", CsFluentKind::Value),
    ] {
        if let Some(pos) = stmt.find(verb) {
            extract_recv_props(&stmt[..pos], &mut props);
            return (kind, props);
        }
    }

    if let Some(pos) = stmt.find(".ShouldThrow") {
        extract_recv_props(&stmt[..pos], &mut props);
        if stmt.contains(".Message") || stmt.contains(".ParamName") {
            return (CsFluentKind::ThrowWithDetail, props);
        }
        return (CsFluentKind::Existence, props);
    }

    (CsFluentKind::None, props)
}

// ---------------------------------------------------------------------------
// v3.2 Rust macro token-tree walking helpers
// ---------------------------------------------------------------------------

fn extract_macro_inner(stmt: &str, name: &str) -> Option<String> {
    let needle = format!("{name}!");
    let mut pos = 0usize;
    let bytes = stmt.as_bytes();
    while let Some(rel) = stmt[pos..].find(&needle) {
        let idx = pos + rel;
        let before_ok = idx == 0 || !is_ident_char(bytes[idx - 1]);
        if before_ok {
            let mut j = idx + needle.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if let Some(&open_ch) = bytes.get(j) {
                let close_ch = match open_ch {
                    b'(' => b')',
                    b'[' => b']',
                    b'{' => b'}',
                    _ => {
                        pos = idx + needle.len();
                        continue;
                    }
                };
                if let Some(close) = matching_close(stmt, j, open_ch, close_ch) {
                    return Some(stmt[j + 1..close].trim().to_string());
                }
            }
        }
        pos = idx + needle.len();
    }
    None
}

fn extract_matches_pattern(stmt: &str) -> Option<&str> {
    let needle = "matches!(";
    let idx = stmt.find(needle)?;
    let open = idx + needle.len() - 1;
    let close = matching_close(stmt, open, b'(', b')')?;
    let inner = &stmt[open + 1..close];
    let comma = find_top_level_comma_pos(inner)?;
    Some(inner[comma + 1..].trim())
}

fn find_top_level_comma_pos(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'') {
            in_str = b;
        } else if matches!(b, b'(' | b'[' | b'{') {
            depth += 1;
        } else if matches!(b, b')' | b']' | b'}') {
            depth -= 1;
        } else if b == b',' && depth == 0 {
            return Some(i);
        }
        prev = b;
    }
    None
}

fn has_top_level_if_guard(pat: &str) -> bool {
    let bytes = pat.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'') {
            in_str = b;
        } else if matches!(b, b'(' | b'[' | b'{') {
            depth += 1;
        } else if matches!(b, b')' | b']' | b'}') {
            depth -= 1;
        } else if depth == 0 && b == b'i' && bytes.get(i + 1) == Some(&b'f') {
            let before_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            let after_ok = bytes
                .get(i + 2)
                .is_some_and(|c| c.is_ascii_whitespace() || *c == b'(');
            if before_ok && after_ok {
                return true;
            }
        }
        prev = b;
    }
    false
}

fn split_top_level_pipes(pat: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = pat.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'') {
            in_str = b;
        } else if matches!(b, b'(' | b'[' | b'{') {
            depth += 1;
        } else if matches!(b, b')' | b']' | b'}') {
            depth -= 1;
        } else if b == b'|' && depth == 0 {
            out.push(pat[start..i].trim());
            start = i + 1;
        }
        prev = b;
    }
    out.push(pat[start..].trim());
    out
}

fn rust_single_pattern_is_wildcard(alt: &str) -> bool {
    let p = alt.trim();
    if p.is_empty() || p == "_" || p == ".." {
        return true;
    }
    // Check `Variant(..)` / `Variant(_)` / `Ok(_, _)` / `Err(_)`
    if let Some(open) = p.find('(') {
        if let Some(close) = matching_close(p, open, b'(', b')') {
            if close + 1 == p.len() {
                let inner = p[open + 1..close].trim();
                let items = split_top_level_args(inner);
                return items
                    .iter()
                    .all(|it| matches!(it.trim(), "_" | ".." | "") || rust_single_pattern_is_wildcard(it));
            }
        }
    }
    // Check `Struct { .. }` / `Struct { field: _, .. }`
    if let Some(open) = p.find('{') {
        if let Some(close) = matching_close(p, open, b'{', b'}') {
            if close + 1 == p.len() {
                let inner = p[open + 1..close].trim();
                let items = split_top_level_args(inner);
                return items.iter().all(|it| {
                    let t = it.trim();
                    if t.is_empty() || t == ".." || t == "_" {
                        return true;
                    }
                    if let Some((_, rhs)) = t.split_once(':') {
                        return rust_single_pattern_is_wildcard(rhs);
                    }
                    false
                });
            }
        }
    }
    // Bare identifier variant (e.g. `None`, `MyEnum::Foo`) — treat as variant-only if no payload
    if p == "None" || (p.contains("::") && !p.contains('(') && !p.contains('{')) {
        return true;
    }
    false
}

fn rust_matches_is_wildcard_only(pat: &str) -> bool {
    let p = pat.trim();
    if has_top_level_if_guard(p) {
        return false;
    }
    split_top_level_pipes(p)
        .into_iter()
        .all(rust_single_pattern_is_wildcard)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RustAssertMacroKind {
    WeakVariantOnly,
    StrongValue,
    None,
}

fn classify_rust_assert_macro(stmt: &str) -> RustAssertMacroKind {
    if is_rust_snapshot_or_prop_exact(stmt)
        || stmt.contains("assert_eq!(")
        || stmt.contains("assert_ne!(")
        || stmt.contains("debug_assert_eq!(")
        || stmt.contains("debug_assert_ne!(")
    {
        return RustAssertMacroKind::StrongValue;
    }
    if let Some(inner) = extract_macro_inner(stmt, "assert_matches") {
        if let Some(comma) = find_top_level_comma_pos(&inner) {
            let pat = inner[comma + 1..].trim();
            return if rust_matches_is_wildcard_only(pat) {
                RustAssertMacroKind::WeakVariantOnly
            } else {
                RustAssertMacroKind::StrongValue
            };
        }
    }
    for macro_name in ["assert", "debug_assert"] {
        if let Some(inner) = extract_macro_inner(stmt, macro_name) {
            let expr = if let Some(comma) = find_top_level_comma_pos(&inner) {
                inner[..comma].trim()
            } else {
                inner.as_str()
            };
            if let Some(pat) = extract_matches_pattern(expr) {
                return if rust_matches_is_wildcard_only(pat) {
                    RustAssertMacroKind::WeakVariantOnly
                } else {
                    RustAssertMacroKind::StrongValue
                };
            }
            let compact = compact_ws(expr);
            if [".is_ok()", ".is_some()", ".is_err()", ".is_none()"]
                .iter()
                .any(|m| compact.ends_with(m))
            {
                return RustAssertMacroKind::WeakVariantOnly;
            }
            if has_equality_operator(expr) || has_bang_equals(expr) {
                return RustAssertMacroKind::StrongValue;
            }
        }
    }
    RustAssertMacroKind::None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShouldPanicKind {
    None,
    Bare,
    Expected,
}

fn classify_should_panic_attr(attr: &str) -> ShouldPanicKind {
    if !attr.contains("should_panic") {
        return ShouldPanicKind::None;
    }
    let has_nonempty_expected = attr.find("expected").is_some_and(|ep| {
        let after = attr[ep + "expected".len()..].trim_start();
        let Some(after_eq) = after.strip_prefix('=') else { return false };
        let after_eq = after_eq.trim_start();
        if let Some(rest) = after_eq.strip_prefix('"') {
            rest.find('"').is_some_and(|q| q > 0)
        } else {
            false
        }
    });
    if has_nonempty_expected {
        ShouldPanicKind::Expected
    } else {
        ShouldPanicKind::Bare
    }
}

fn scan_should_panic_attrs(code: &str) -> (usize, usize) {
    let mut bare = 0usize;
    let mut expected = 0usize;
    let mut pos = 0usize;
    while let Some(rel) = code[pos..].find("#[should_panic") {
        let idx = pos + rel;
        let end = code[idx..].find(']').map(|e| idx + e + 1).unwrap_or(code.len());
        match classify_should_panic_attr(&code[idx..end]) {
            ShouldPanicKind::Expected => expected += 1,
            ShouldPanicKind::Bare => bare += 1,
            ShouldPanicKind::None => {}
        }
        pos = end;
    }
    (bare, expected)
}

fn has_boundary_literal_text(language: &str, code: &str) -> bool {
    let tokens: &[&str] = match language {
        "csharp" => &[
            "\"\"",
            "string.Empty",
            "int.MaxValue",
            "int.MinValue",
            "double.NaN",
            "decimal.Zero",
            "null",
        ],
        "rust" => &[
            "\"\"",
            "None",
            "usize::MAX",
            "usize::MIN",
            "i32::MIN",
            "i32::MAX",
            "i64::MIN",
            "i64::MAX",
            "&[]",
        ],
        _ => &["\"\"", "null", "None"],
    };
    if tokens.iter().any(|t| {
        if t.bytes().all(is_ident_char) {
            contains_ident(code, t)
        } else {
            code.contains(t)
        }
    }) {
        return true;
    }
    // Check standalone numeric boundary literals 0, -1, 1 (outside identifiers)
    let bytes = code.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'0' || b == b'1' {
            let before_ok = i == 0 || (!is_ident_char(bytes[i - 1]) && bytes[i - 1] != b'.');
            let after_ok = i + 1 >= bytes.len()
                || (!is_ident_char(bytes[i + 1]) && bytes[i + 1] != b'.');
            if before_ok && after_ok {
                return true;
            }
        }
    }
    false
}

fn extract_mutated_member_fields(stmt: &str, var: &str, out: &mut BTreeSet<String>) {
    let dot = format!("{var}.");
    let mut pos = 0usize;
    while let Some(rel) = stmt[pos..].find(&dot) {
        let s = pos + rel + dot.len();
        let rest = &stmt[s..];
        let end = rest
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(rest.len());
        let field = &rest[..end];
        if !field.is_empty()
            && !matches!(
                field,
                "is_ok" | "is_some" | "is_none" | "is_err" | "unwrap" | "expect" | "Should" | "ToString"
            )
        {
            out.insert(field.to_string());
        }
        pos = s;
    }
}

fn split_rust_let_destructure(stmt: &str) -> Option<(Vec<String>, String)> {
    let trimmed = stmt.trim();
    let rest = trimmed
        .strip_prefix("if let ")
        .or_else(|| trimmed.strip_prefix("let "))?;
    let eq = top_level_equals(rest)?;
    let lhs = rest[..eq].trim();
    let rhs = rest[eq + 1..].trim();
    let (wrapper, inner) = if let Some(s) = lhs.strip_prefix("Ok(") {
        ("Ok", s.strip_suffix(')')?)
    } else if let Some(s) = lhs.strip_prefix("Some(") {
        ("Some", s.strip_suffix(')')?)
    } else {
        let s = lhs.strip_prefix("Err(")?;
        ("Err", s.strip_suffix(')')?)
    };
    let _ = wrapper;
    let var = inner.trim().trim_start_matches("mut ").trim();
    if !var.is_empty() && var.bytes().all(is_ident_char) && var != "_" {
        Some((vec![var.to_string()], rhs.to_string()))
    } else {
        None
    }
}

fn receiver_before_call(expr: &str, fn_short: &str) -> Option<String> {
    let pat = format!("{fn_short}(");
    let pos = expr.find(&pat)?;
    let bytes = expr.as_bytes();
    let mut j = pos;
    while j > 0 && bytes[j - 1].is_ascii_whitespace() {
        j -= 1;
    }
    if j == 0 || bytes[j - 1] != b'.' {
        return None;
    }
    j -= 1;
    while j > 0 && bytes[j - 1].is_ascii_whitespace() {
        j -= 1;
    }
    let end = j;
    while j > 0 && is_ident_char(bytes[j - 1]) {
        j -= 1;
    }
    let recv = &expr[j..end];
    if recv.is_empty() || matches!(recv, "self" | "this" | "cls") {
        None
    } else {
        Some(recv.to_string())
    }
}

fn contains_member_access(stmt: &str, var: &str) -> bool {
    let dot = format!("{var}.");
    let mut pos = 0usize;
    while let Some(rel) = stmt[pos..].find(&dot) {
        let after = pos + rel + dot.len();
        if stmt.as_bytes().get(after).is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_') {
            return true;
        }
        pos = after;
    }
    false
}

fn expr_calls_sut(expr: &str, sut_names: &BTreeSet<String>) -> Option<String> {
    let bytes = expr.as_bytes();
    let mut best: Option<(usize, String)> = None;
    for name in sut_names {
        let short = name
            .rsplit('.')
            .next()
            .unwrap_or(name)
            .rsplit("::")
            .next()
            .unwrap_or(name);
        if short.is_empty() {
            continue;
        }
        for suffix in ["(", "<"] {
            let pat = format!("{short}{suffix}");
            let mut offset = 0usize;
            while let Some(rel) = expr[offset..].find(&pat) {
                let pos = offset + rel;
                let before_ok = pos == 0 || !is_ident_char(bytes[pos - 1]);
                if before_ok {
                    let replace = match &best {
                        None => true,
                        Some((bp, bs)) => pos < *bp || (pos == *bp && short < bs.as_str()),
                    };
                    if replace {
                        best = Some((pos, short.to_string()));
                    }
                    break;
                }
                offset = pos + short.len();
            }
        }
    }
    best.map(|(_, s)| s)
}

fn split_top_level_args(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = args.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'' | b'`') {
            in_str = b;
        } else if matches!(b, b'(' | b'[' | b'{') {
            depth += 1;
        } else if matches!(b, b')' | b']' | b'}') {
            depth -= 1;
        } else if b == b',' && depth == 0 {
            out.push(args[start..i].trim().to_string());
            start = i + 1;
        }
        prev = b;
    }
    if !args.trim().is_empty() {
        out.push(args[start..].trim().to_string());
    }
    out
}

fn top_level_equals(arg: &str) -> Option<usize> {
    let bytes = arg.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'') {
            in_str = b;
        } else if matches!(b, b'(' | b'[' | b'{') {
            depth += 1;
        } else if matches!(b, b')' | b']' | b'}') {
            depth -= 1;
        } else if b == b'=' && depth == 0 {
            let next = bytes.get(i + 1).copied().unwrap_or(0);
            if next != b'=' && next != b'>' && !matches!(prev, b'!' | b'<' | b'>' | b'=') {
                return Some(i);
            }
        }
        prev = b;
    }
    None
}

fn arg_base_ident(arg: &str) -> String {
    let mut a = arg.trim();
    if let Some(eq) = top_level_equals(a) {
        let lhs = a[..eq].trim();
        if !lhs.is_empty() && lhs.bytes().all(|b| is_ident_char(b) || b == b'.') {
            a = a[eq + 1..].trim();
        }
    }
    loop {
        let before_len = a.len();
        a = a.trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, '&' | '*' | '(' | '!' | '[')
        });
        let mut stripped = false;
        for kw in ["mut ", "ref ", "out ", "var ", "in "] {
            if let Some(rest) = a.strip_prefix(kw) {
                a = rest.trim_start();
                stripped = true;
                break;
            }
        }
        if a.len() == before_len && !stripped {
            break;
        }
    }
    let bytes = a.as_bytes();
    if bytes.is_empty() || !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return String::new();
    }
    let mut i = 1usize;
    while i < bytes.len() && is_ident_char(bytes[i]) {
        i += 1;
    }
    let tok = &a[..i];
    if matches!(
        tok,
        "new" | "this" | "self" | "cls" | "await" | "null" | "undefined" | "None" | "true" | "false"
    ) {
        String::new()
    } else {
        tok.to_string()
    }
}

fn extract_call_arg_base_idents(expr: &str, fn_short: &str) -> Vec<String> {
    let marker = format!("{fn_short}(");
    let Some(arg_str) = extract_call_arg(expr, &marker) else {
        return Vec::new();
    };
    split_top_level_args(&arg_str)
        .into_iter()
        .map(|arg| arg_base_ident(&arg))
        .collect()
}

fn count_sut_branches(resolved_sut: &[SutEntry]) -> usize {
    let mut branches = 0usize;
    for entry in resolved_sut {
        for tok in entry.code.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if matches!(tok, "if" | "elif" | "match" | "case" | "switch" | "catch" | "except" | "and" | "or") {
                branches += 1;
            }
        }
        branches += entry.code.matches("&&").count();
        branches += entry.code.matches("||").count();
        // Count Rust `?` or ternary `?` loosely while ignoring `?.` and `??`
        let bytes = entry.code.as_bytes();
        for i in 0..bytes.len() {
            if bytes[i] == b'?' {
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                let next = bytes.get(i + 1).copied().unwrap_or(0);
                if prev != b'?' && next != b'?' && next != b'.' && next != b':' {
                    branches += 1;
                }
            }
        }
    }
    branches
}

fn count_sut_return_arity(resolved_sut: &[SutEntry]) -> usize {
    let mut fields: BTreeSet<String> = BTreeSet::new();
    let mut saw_return = false;
    for entry in resolved_sut {
        for line in entry.code.lines() {
            let t = line.trim();
            let rhs = if let Some(rest) = t.strip_prefix("return ") {
                saw_return = true;
                rest.trim().trim_end_matches(';').trim()
            } else if t.starts_with("Ok(") || t.starts_with("Some(") || t.starts_with("Self {") {
                saw_return = true;
                t
            } else {
                continue;
            };
            // Dict / JS object / Rust struct fields `foo:` or `"foo":`
            for part in rhs.split(',') {
                let p = part.trim().trim_start_matches('{').trim_start_matches('(').trim();
                if let Some((k, _)) = p.split_once(':') {
                    let key = k.trim().trim_matches('"').trim_matches('\'');
                    if !key.is_empty() && key.len() <= 40 && !key.contains(' ') {
                        fields.insert(key.to_string());
                    }
                } else if p.starts_with("self.") || p.starts_with("this.") {
                    fields.insert(p.to_string());
                }
            }
            // Tuple arity `(a, b, c)`
            if fields.is_empty() && rhs.starts_with('(') && rhs.ends_with(')') && rhs.contains(',') {
                let slots = rhs[1..rhs.len() - 1].split(',').filter(|x| !x.trim().is_empty()).count();
                for idx in 0..slots {
                    fields.insert(format!("_slot_{idx}"));
                }
            }
        }
    }
    if !fields.is_empty() {
        fields.len()
    } else if saw_return {
        1
    } else {
        0
    }
}

fn collect_asserted_sut_fields(stmt: &str, sut_ret_vars: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    for var in sut_ret_vars {
        // var.field
        let dot = format!("{var}.");
        let mut pos = 0usize;
        while let Some(rel) = stmt[pos..].find(&dot) {
            let s = pos + rel + dot.len();
            let rest = &stmt[s..];
            let end = rest
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .unwrap_or(rest.len());
            let field = &rest[..end];
            if !field.is_empty()
                && !matches!(field, "is_ok" | "is_some" | "is_none" | "is_err" | "unwrap" | "expect" | "toString" | "len")
            {
                out.insert(field.to_string());
            }
            pos = s;
        }
        // var["key"] or var['key']
        let br = format!("{var}[");
        let mut bpos = 0usize;
        while let Some(rel) = stmt[bpos..].find(&br) {
            let s = bpos + rel + br.len();
            if let Some(close) = stmt[s..].find(']') {
                let inner = stmt[s..s + close].trim().trim_matches('"').trim_matches('\'');
                if !inner.is_empty() {
                    out.insert(inner.to_string());
                }
            }
            bpos = s;
        }
    }
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn compact_ws(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn phantom_parse(language: &str, code: &str) -> Option<(tree_sitter::Tree, String)> {
    let lang: tree_sitter::Language = match language {
        "python" => tree_sitter_python::LANGUAGE.into(),
        "csharp" => tree_sitter_c_sharp::LANGUAGE.into(),
        "typescript" => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
        "rust" => tree_sitter_rust::LANGUAGE.into(),
        _ => return None,
    };
    let mut parser = tree_sitter::Parser::new();
    parser.set_language(&lang).ok()?;
    let mut candidates: Vec<String> = vec![code.to_string()];
    match language {
        "python" => {
            let indented = code.lines().map(|l| format!("    {l}")).collect::<Vec<_>>().join("\n");
            candidates.push(format!("def __phantom_wrap__():\n{indented}"));
        }
        "typescript" => candidates.push(format!("function __phantom_wrap__() {{\n{code}\n}}")),
        "csharp" => {
            candidates.push(format!("class __P {{\n{code}\n}}"));
            candidates.push(format!("class __P {{ void __M() {{\n{code}\n}} }}"));
        }
        "rust" => candidates.push(format!("fn __phantom_wrap__() {{\n{code}\n}}")),
        _ => {}
    }
    let mut fallback: Option<(tree_sitter::Tree, String)> = None;
    for c in candidates {
        let Some(t) = parser.parse(&c, None) else { continue };
        if !t.root_node().has_error() {
            return Some((t, c));
        }
        if fallback.is_none() {
            fallback = Some((t, c));
        }
    }
    fallback
}

fn ntext(node: tree_sitter::Node, src: &str) -> String {
    node.utf8_text(src.as_bytes()).unwrap_or("").to_string()
}

fn is_phantom_assert_node(language: &str, node: tree_sitter::Node<'_>, src: &str) -> bool {
    let t = ntext(node, src);
    match language {
        "python" => {
            node.kind() == "assert_statement"
                || (node.kind() == "call" && {
                    let callee = node
                        .child_by_field_name("function")
                        .map(|f| ntext(f, src))
                        .unwrap_or_else(|| t.clone());
                    callee.starts_with("assert") || callee.contains(".assert")
                })
        }
        "typescript" => {
            node.kind() == "call_expression"
                && (t.starts_with("expect(") || t.starts_with("assert(") || t.starts_with("assert."))
        }
        "csharp" => {
            node.kind() == "invocation_expression"
                && (t.starts_with("Assert.")
                    || t.contains(".Should(")
                    || t.contains("StringAssert.")
                    || t.contains("CollectionAssert."))
        }
        "rust" => {
            node.kind() == "macro_invocation"
                && (t.starts_with("assert!")
                    || t.starts_with("assert_eq!")
                    || t.starts_with("assert_ne!")
                    || t.starts_with("assert_matches!")
                    || t.starts_with("debug_assert"))
        }
        _ => false,
    }
}

fn is_guarded_kind(language: &str, kind: &str) -> bool {
    match language {
        "python" => matches!(kind, "if_statement" | "for_statement" | "while_statement" | "except_clause"),
        "typescript" => matches!(
            kind,
            "if_statement" | "for_statement" | "for_in_statement" | "while_statement" | "do_statement" | "catch_clause" | "switch_statement"
        ),
        "csharp" => matches!(
            kind,
            "if_statement" | "for_statement" | "foreach_statement" | "while_statement" | "do_statement" | "catch_clause" | "switch_statement" | "switch_expression"
        ),
        "rust" => matches!(
            kind,
            "if_expression" | "for_expression" | "while_expression" | "loop_expression" | "match_arm"
        ),
        _ => false,
    }
}

fn subtree_has_assert_or_fail(language: &str, node: tree_sitter::Node<'_>, src: &str) -> bool {
    if is_phantom_assert_node(language, node, src) {
        return true;
    }
    let t = ntext(node, src);
    let compact = compact_ws(&t);
    if t.contains("pytest.fail")
        || t.contains("self.fail")
        || t.contains("Assert.Fail")
        || t.contains("panic!")
        || t.contains("unreachable!")
        || t.contains("todo!")
        || t.contains("unimplemented!")
        || compact.contains("assert!(false")
        || t.contains("throw new")
    {
        return true;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if subtree_has_assert_or_fail(language, child, src) {
            return true;
        }
    }
    false
}

fn parse_int_literal(node: tree_sitter::Node<'_>, src: &str) -> Option<i128> {
    let raw = ntext(node, src).replace('_', "");
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<i128>().ok()
}

fn is_nonempty_literal_loop(language: &str, loop_node: tree_sitter::Node<'_>, src: &str) -> bool {
    match language {
        "rust" if loop_node.kind() == "for_expression" => {
            let Some(mut val) = loop_node.child_by_field_name("value") else {
                return false;
            };
            loop {
                match val.kind() {
                    "reference_expression" | "parenthesized_expression" => {
                        if let Some(inner) = val.child_by_field_name("value").or_else(|| val.named_child(0)) {
                            val = inner;
                            continue;
                        }
                        return false;
                    }
                    "call_expression" => {
                        let Some(func) = val.child_by_field_name("function") else {
                            break;
                        };
                        if func.kind() == "field_expression" {
                            let method = func.child_by_field_name("field").map(|f| ntext(f, src)).unwrap_or_default();
                            if matches!(method.as_str(), "iter" | "into_iter") {
                                if let Some(recv) = func.child_by_field_name("value") {
                                    val = recv;
                                    continue;
                                }
                            }
                        }
                        break;
                    }
                    _ => break,
                }
            }
            match val.kind() {
                "array_expression" => val.named_child_count() >= 1,
                "macro_invocation" => {
                    let is_vec = val
                        .child_by_field_name("macro")
                        .map(|m| ntext(m, src) == "vec")
                        .unwrap_or(false);
                    if !is_vec {
                        return false;
                    }
                    let mut cur = val.walk();
                    let ok = val
                        .children(&mut cur)
                        .find(|c| c.kind() == "token_tree")
                        .is_some_and(|tt| ntext(tt, src).trim().len() > 2);
                    ok
                }
                "range_expression" => {
                    let txt = ntext(val, src);
                    let inclusive = txt.contains("..=");
                    let (Some(a), Some(b)) = (val.named_child(0), val.named_child(1)) else {
                        return false;
                    };
                    let (Some(start), Some(end)) = (parse_int_literal(a, src), parse_int_literal(b, src)) else {
                        return false;
                    };
                    if inclusive { start <= end } else { start < end }
                }
                _ => false,
            }
        }
        "python" if loop_node.kind() == "for_statement" => {
            let Some(right) = loop_node.child_by_field_name("right") else {
                return false;
            };
            match right.kind() {
                "list" | "tuple" | "set" => right.named_child_count() >= 1,
                "call" => {
                    let is_range = right
                        .child_by_field_name("function")
                        .map(|f| ntext(f, src) == "range")
                        .unwrap_or(false);
                    if !is_range {
                        return false;
                    }
                    let Some(args) = right.child_by_field_name("arguments") else {
                        return false;
                    };
                    let nargs = args.named_child_count();
                    if nargs == 1 {
                        args.named_child(0)
                            .and_then(|n| parse_int_literal(n, src))
                            .is_some_and(|end| end > 0)
                    } else if nargs == 2 {
                        match (
                            args.named_child(0).and_then(|n| parse_int_literal(n, src)),
                            args.named_child(1).and_then(|n| parse_int_literal(n, src)),
                        ) {
                            (Some(start), Some(end)) => start < end,
                            _ => false,
                        }
                    } else {
                        false
                    }
                }
                _ => false,
            }
        }
        "typescript" if loop_node.kind() == "for_in_statement" => {
            let Some(right) = loop_node.child_by_field_name("right") else {
                return false;
            };
            right.kind() == "array" && right.named_child_count() >= 1
        }
        "csharp" if loop_node.kind() == "foreach_statement" => {
            let Some(right) = loop_node.child_by_field_name("right") else {
                return false;
            };
            match right.kind() {
                "array_creation_expression" | "implicit_array_creation_expression" => {
                    let mut cur = right.walk();
                    let ok = right
                        .children(&mut cur)
                        .find(|c| c.kind() == "initializer_expression")
                        .is_some_and(|init| init.named_child_count() >= 1);
                    ok
                }
                "collection_expression" => right.named_child_count() >= 1,
                _ => false,
            }
        }
        _ => false,
    }
}

fn rust_if_branch_exhaustive(node: tree_sitter::Node<'_>, src: &str) -> bool {
    if node.kind() == "if_expression" {
        if let (Some(c), Some(al)) = (
            node.child_by_field_name("consequence"),
            node.child_by_field_name("alternative"),
        ) {
            return subtree_has_assert_or_fail("rust", c, src)
                && rust_if_branch_exhaustive(al, src);
        }
        return false;
    }
    if node.kind() == "else_clause" {
        if let Some(child) = node.named_child(0) {
            if child.kind() == "if_expression" {
                return rust_if_branch_exhaustive(child, src);
            }
            return subtree_has_assert_or_fail("rust", child, src);
        }
        return false;
    }
    subtree_has_assert_or_fail("rust", node, src)
}

fn is_guarded_assertion(
    language: &str,
    node: tree_sitter::Node<'_>,
    src: &str,
    code_has_fail_guard: bool,
    ts_count_guard: bool,
) -> bool {
    if language == "typescript" && ts_count_guard {
        return false;
    }
    let mut cur = node.parent();
    while let Some(a) = cur {
        let kind = a.kind();
        if is_guarded_kind(language, kind) {
            let mut exempt = false;
            if is_nonempty_literal_loop(language, a, src) {
                exempt = true;
            }
            if matches!(kind, "if_statement" | "if_expression") {
                if language == "rust" {
                    exempt = rust_if_branch_exhaustive(a, src);
                } else if let (Some(c), Some(al)) = (
                    a.child_by_field_name("consequence"),
                    a.child_by_field_name("alternative"),
                ) {
                    if subtree_has_assert_or_fail(language, c, src)
                        && subtree_has_assert_or_fail(language, al, src)
                    {
                        exempt = true;
                    }
                }
            }
            if kind == "match_arm" && language == "rust" {
                let mut p = a.parent();
                while let Some(m) = p {
                    if m.kind() == "match_expression" {
                        let block = m.child_by_field_name("body").or_else(|| {
                            let mut c = m.walk();
                            let found = m.children(&mut c).find(|ch| ch.kind() == "match_block");
                            found
                        });
                        if let Some(mb) = block {
                            let mut c = mb.walk();
                            let arms: Vec<_> = mb
                                .named_children(&mut c)
                                .filter(|ch| ch.kind() == "match_arm")
                                .collect();
                            if arms.len() >= 2
                                && arms.iter().all(|arm| {
                                    let arm_val = arm.child_by_field_name("value").unwrap_or(*arm);
                                    subtree_has_assert_or_fail(language, arm_val, src)
                                })
                            {
                                exempt = true;
                            }
                        }
                        break;
                    }
                    p = m.parent();
                }
            }
            if language != "rust" && code_has_fail_guard {
                exempt = true;
            }
            if !exempt {
                return true;
            }
        }
        cur = a.parent();
    }
    false
}

fn is_floating_ts_expect(node: tree_sitter::Node<'_>, src: &str) -> bool {
    if node.kind() != "call_expression" {
        return false;
    }
    let t = ntext(node, src);
    if !(t.starts_with("expect(") && (t.contains(".resolves") || t.contains(".rejects"))) {
        return false;
    }
    let mut cur = node.parent();
    while let Some(a) = cur {
        if matches!(a.kind(), "await_expression" | "return_statement") {
            return false;
        }
        cur = a.parent();
    }
    if let Some(p) = node.parent() {
        let name = match p.kind() {
            "variable_declarator" => p.child_by_field_name("name").map(|n| ntext(n, src)),
            "assignment_expression" => p.child_by_field_name("left").map(|n| ntext(n, src)),
            _ => None,
        };
        if let Some(n) = name {
            let cn = compact_ws(&n);
            let cc = compact_ws(src);
            if !cn.is_empty() && (cc.contains(&format!("await{cn}")) || cc.contains(&format!("return{cn}"))) {
                return false;
            }
        }
    }
    true
}

fn is_broad_python_raises(node: tree_sitter::Node<'_>, src: &str) -> bool {
    if node.kind() != "call" {
        return false;
    }
    let Some(f) = node.child_by_field_name("function") else { return false };
    if compact_ws(&ntext(f, src)) != "pytest.raises" {
        return false;
    }
    let t = compact_ws(&ntext(node, src));
    if t.contains("match=") || t.contains("check=") {
        return false;
    }
    let Some(args) = node.child_by_field_name("arguments") else { return false };
    let Some(first) = args.named_child(0) else {
        return false;
    };
    let arg = compact_ws(&ntext(first, src));
    if arg != "Exception" && arg != "BaseException" {
        return false;
    }
    let mut p = node.parent();
    while let Some(a) = p {
        if a.kind() == "with_statement" {
            return a
                .child_by_field_name("body")
                .is_some_and(|b| b.named_child_count() > 1);
        }
        p = a.parent();
    }
    false
}

fn is_broad_ts_tothrow(node: tree_sitter::Node<'_>, src: &str) -> bool {
    if node.kind() != "call_expression" {
        return false;
    }
    let t = ntext(node, src);
    if !(t.contains(".toThrow()") || t.contains(".toThrowError()")) {
        return false;
    }
    let Some(func) = node.child_by_field_name("function") else { return false };
    if func.kind() != "member_expression" {
        return false;
    }
    let Some(obj) = func.child_by_field_name("object") else { return false };
    if obj.kind() != "call_expression" {
        return false;
    }
    let Some(args) = obj.child_by_field_name("arguments") else { return false };
    let Some(cb) = args.named_child(0) else {
        return false;
    };
    if !matches!(cb.kind(), "arrow_function" | "function_expression") {
        return false;
    }
    let Some(body) = cb.child_by_field_name("body") else { return false };
    body.kind() == "statement_block" && body.named_child_count() > 1
}

fn is_broad_csharp_throws(node: tree_sitter::Node<'_>, src: &str) -> bool {
    if node.kind() != "invocation_expression" {
        return false;
    }
    let t = compact_ws(&ntext(node, src));
    if !(t.starts_with("Assert.Throws<Exception>") || t.starts_with("Assert.ThrowsAsync<Exception>")) {
        return false;
    }
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        if n.kind() == "lambda_expression" {
            if let Some(body) = n.child_by_field_name("body") {
                return body.kind() == "block" && body.named_child_count() > 1;
            }
        }
        let mut cursor = n.walk();
        for c in n.children(&mut cursor) {
            stack.push(c);
        }
    }
    false
}

fn rust_assert_has_logical_or(t: &str) -> bool {
    let bytes = t.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b'|' && bytes.get(i + 1) == Some(&b'|') {
            let mut j = i;
            while j > 0 && bytes[j - 1].is_ascii_whitespace() {
                j -= 1;
            }
            if j > 0 {
                let prev = bytes[j - 1];
                if prev.is_ascii_alphanumeric() || matches!(prev, b'_' | b')' | b']') {
                    let mut start = j;
                    while start > 0 && is_ident_char(bytes[start - 1]) {
                        start -= 1;
                    }
                    let word = &t[start..j];
                    if word != "move" {
                        return true;
                    }
                }
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    false
}

fn python_assert_has_logical_or(node: tree_sitter::Node<'_>, src: &str) -> bool {
    // Only inspect the assertion condition (first named child), never the optional message
    // or string literals like `assert "payment or credit error" in text`.
    let Some(cond) = node.named_child(0) else {
        return false;
    };
    let mut stack = vec![cond];
    while let Some(n) = stack.pop() {
        if matches!(n.kind(), "string" | "concatenated_string" | "comment") {
            continue;
        }
        if n.kind() == "boolean_operator" {
            if let Some(op) = n.child_by_field_name("operator") {
                if ntext(op, src).trim() == "or" {
                    return true;
                }
            }
        }
        let mut cursor = n.walk();
        for c in n.children(&mut cursor) {
            stack.push(c);
        }
    }
    false
}

fn ast_has_binary_or(node: tree_sitter::Node<'_>, src: &str) -> bool {
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        if matches!(
            n.kind(),
            "string"
                | "string_literal"
                | "verbatim_string_literal"
                | "raw_string_literal"
                | "interpolated_string_expression"
                | "template_string"
                | "comment"
        ) {
            continue;
        }
        if n.kind() == "binary_expression" {
            if let Some(op) = n.child_by_field_name("operator") {
                if ntext(op, src).trim() == "||" {
                    return true;
                }
            }
        }
        let mut cursor = n.walk();
        for c in n.children(&mut cursor) {
            stack.push(c);
        }
    }
    false
}

fn is_boolean_implication_assertion(language: &str, node: tree_sitter::Node<'_>, src: &str) -> bool {
    if !is_phantom_assert_node(language, node, src) {
        return false;
    }
    let t = ntext(node, src);
    match language {
        "python" => node.kind() == "assert_statement" && python_assert_has_logical_or(node, src),
        "csharp" => t.starts_with("Assert.True(") && ast_has_binary_or(node, src),
        "typescript" => t.starts_with("expect(") && t.contains(".toBe(true)") && ast_has_binary_or(node, src),
        "rust" => t.starts_with("assert!(") && rust_assert_has_logical_or(&t),
        _ => false,
    }
}

fn is_silent_handler(language: &str, node: tree_sitter::Node<'_>, src: &str) -> bool {
    let matches_lang = match language {
        "python" => node.kind() == "except_clause",
        "typescript" | "csharp" => node.kind() == "catch_clause",
        _ => false,
    };
    if !matches_lang {
        return false;
    }
    let mut block: Option<tree_sitter::Node> = None;
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        if matches!(n.kind(), "block" | "statement_block") {
            block = Some(n);
            break;
        }
        let mut cursor = n.walk();
        for c in n.children(&mut cursor) {
            stack.push(c);
        }
    }
    let Some(block) = block else { return true };
    let mut cursor = block.walk();
    let mut any_stmt = false;
    for child in block.named_children(&mut cursor) {
        let k = child.kind();
        if k.contains("comment") {
            continue;
        }
        any_stmt = true;
        let t = compact_ws(&ntext(child, src));
        let benign = t == "pass"
            || t.starts_with("print(")
            || t.starts_with("logging.")
            || t.starts_with("logger.")
            || t.starts_with("console.")
            || t.starts_with("Console.")
            || t.starts_with("log.")
            || t.starts_with("log(");
        if !benign {
            return false;
        }
    }
    let _ = any_stmt;
    true
}

fn phantom_assertion_analysis(language: &str, test_code: &str) -> (usize, Vec<String>) {
    let Some((tree, src)) = phantom_parse(language, test_code) else {
        return (0, Vec::new());
    };
    let code_has_fail_guard = test_code.contains("pytest.fail")
        || test_code.contains("self.fail")
        || test_code.contains("Assert.Fail")
        || test_code.contains("panic!")
        || test_code.contains("unreachable!")
        || test_code.contains("throw new");
    let ts_count_guard =
        test_code.contains("expect.assertions(") || test_code.contains("expect.hasAssertions(");
    let mut found: BTreeMap<(usize, usize), String> = BTreeMap::new();
    let mut stack = vec![tree.root_node()];
    while let Some(n) = stack.pop() {
        let range = (n.start_byte(), n.end_byte());
        if is_phantom_assert_node(language, n, &src)
            && (is_guarded_assertion(language, n, &src, code_has_fail_guard, ts_count_guard)
                || is_boolean_implication_assertion(language, n, &src))
        {
            found.insert(range, compact_ws(&ntext(n, &src)));
        }
        if is_silent_handler(language, n, &src) {
            found.insert(range, compact_ws(&ntext(n, &src)));
        }
        if language == "typescript" && is_floating_ts_expect(n, &src) {
            found.insert(range, compact_ws(&ntext(n, &src)));
        }
        if language == "typescript" && is_broad_ts_tothrow(n, &src) {
            found.insert(range, compact_ws(&ntext(n, &src)));
        }
        if language == "python" && is_broad_python_raises(n, &src) {
            found.insert(range, compact_ws(&ntext(n, &src)));
        }
        if language == "csharp" && is_broad_csharp_throws(n, &src) {
            found.insert(range, compact_ws(&ntext(n, &src)));
        }
        let mut cursor = n.walk();
        for c in n.children(&mut cursor) {
            stack.push(c);
        }
    }
    let mut texts: Vec<String> = found.values().cloned().collect();
    texts.sort();
    (texts.len(), texts)
}

fn is_query_method_name(name: &str) -> bool {
    let n = name.trim_start_matches('.');
    if n.starts_with("Get") || n.starts_with("Find") || n.starts_with("Read") || n.starts_with("Fetch")
        || n.starts_with("Is") || n.starts_with("Has") || n.starts_with("get_") || n.starts_with("find_")
        || n.starts_with("read_") || n.starts_with("fetch_") || n.starts_with("is_") || n.starts_with("has_")
    {
        return true;
    }
    for p in ["get", "find", "read", "fetch", "is", "has"] {
        if let Some(rest) = n.strip_prefix(p) {
            if rest.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                return true;
            }
        }
    }
    false
}

fn find_ident_before_paren(s: &str, paren: usize) -> Option<(usize, &str)> {
    let bytes = s.as_bytes();
    let mut end = paren;
    while end > 0 && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let mut start = end;
    while start > 0 && is_ident_char(bytes[start - 1]) {
        start -= 1;
    }
    if start == end {
        return None;
    }
    Some((start, &s[start..end]))
}

fn extract_balanced_args(s: &str, open_paren: usize) -> String {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut i = open_paren;
    let mut in_str: u8 = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str != 0 {
            if b == in_str && (i == 0 || bytes[i - 1] != b'\\') {
                in_str = 0;
            }
        } else if b == b'"' || b == b'\'' {
            in_str = b;
        } else if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                return s[open_paren + 1..i].to_string();
            }
        }
        i += 1;
    }
    s[open_paren + 1..].to_string()
}

fn count_top_level_args(args: &str) -> usize {
    let bytes = args.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut count = if args.trim().is_empty() { 0 } else { 1 };
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str != 0 {
            if b == in_str && (i == 0 || bytes[i - 1] != b'\\') {
                in_str = 0;
            }
        } else if b == b'"' || b == b'\'' {
            in_str = b;
        } else if matches!(b, b'(' | b'[' | b'{') {
            depth += 1;
        } else if matches!(b, b')' | b']' | b'}') {
            depth -= 1;
        } else if b == b',' && depth == 0 {
            count += 1;
        }
        i += 1;
    }
    count
}

fn is_delegated_helper_name(name: &str) -> bool {
    if matches!(
        name,
        "expect" | "assert" | "expectTypeOf" | "assertType" | "assert_eq" | "assert_ne" | "assert_matches"
    ) || name.starts_with("assert_called")
    {
        return false;
    }
    if name.starts_with("Assert")
        || name.starts_with("Verify")
        || name.starts_with("Check")
        || name.starts_with("Expect")
        || name.starts_with("Ensure")
        || name.starts_with("assert_")
        || name.starts_with("check_")
        || name.starts_with("verify_")
        || name.starts_with("expect_")
        || name.starts_with("ensure_")
    {
        return true;
    }
    for pfx in ["assert", "expect", "verify", "check", "ensure"] {
        if let Some(rest) = name.strip_prefix(pfx) {
            if rest.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                return true;
            }
        }
    }
    false
}

fn helper_body_has_assertion(language: &str, code: &str) -> bool {
    let lower = code.to_lowercase();
    match language {
        "python" => {
            lower.contains("assert ")
                || lower.contains("assert(")
                || lower.contains("pytest.fail(")
                || lower.contains("pytest.raises(")
                || lower.contains("self.assert")
        }
        "csharp" => {
            lower.contains("assert.")
                || lower.contains(".should(")
                || lower.contains(".shouldbe")
                || lower.contains(".verify(")
                || lower.contains("assertclean")
                || lower.contains("throws<")
                || lower.contains("throwsasync<")
        }
        "typescript" => {
            lower.contains("expect(") || lower.contains("assert(") || lower.contains("assert.")
        }
        "rust" => {
            lower.contains("assert!(") || lower.contains("assert_eq!(") || lower.contains("assert_ne!(")
        }
        _ => lower.contains("assert"),
    }
}

fn extract_helper_def_name(language: &str, code: &str) -> Option<String> {
    let first_line = code.lines().find(|l| {
        let t = l.trim();
        !t.is_empty() && !t.starts_with('@') && !t.starts_with('[') && !t.starts_with('#')
    })?;
    let trimmed = first_line.trim();
    match language {
        "python" => {
            let rest = trimmed
                .strip_prefix("async def ")
                .or_else(|| trimmed.strip_prefix("def "))?;
            let name = rest.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').next()?;
            (!name.is_empty()).then(|| name.to_string())
        }
        "rust" => {
            let pos = trimmed.find("fn ")?;
            let rest = &trimmed[pos + 3..];
            let name = rest.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').next()?;
            (!name.is_empty()).then(|| name.to_string())
        }
        "typescript" => {
            let rest = if let Some(p) = trimmed.find("function ") {
                &trimmed[p + 9..]
            } else {
                let p = trimmed.find("const ")?;
                &trimmed[p + 6..]
            };
            let name = rest.trim_start().split(|c: char| !c.is_ascii_alphanumeric() && c != '_').next()?;
            (!name.is_empty()).then(|| name.to_string())
        }
        "csharp" => {
            // Method signature: `... MethodName<T>(...)` or `... MethodName(...)`
            let paren = trimmed.find('(')?;
            let before = trimmed[..paren].trim_end();
            let before = if let Some(lt) = before.find('<') {
                before[..lt].trim_end()
            } else {
                before
            };
            let name = before.rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '_').next()?;
            (!name.is_empty()).then(|| name.to_string())
        }
        _ => None,
    }
}

fn extract_asserting_helper_names(language: &str, inlined_helpers: &[String]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for h in inlined_helpers {
        if helper_body_has_assertion(language, h) {
            if let Some(name) = extract_helper_def_name(language, h) {
                if !matches!(
                    name.as_str(),
                    "expect" | "assert" | "test_fn" | "main"
                ) {
                    out.insert(name);
                }
            }
        }
    }
    out
}

fn is_upper_snake_case(s: &str) -> bool {
    let clean = s.trim();
    if clean.len() < 2 {
        return false;
    }
    let mut has_upper = false;
    for b in clean.bytes() {
        if b.is_ascii_uppercase() {
            has_upper = true;
        } else if b.is_ascii_digit() || b == b'_' {
            // ok
        } else {
            return false;
        }
    }
    has_upper
}

fn is_mock_or_callable_patch_val(val: &str) -> bool {
    let v = val.trim();
    v.contains("Mock(")
        || v.contains("MagicMock(")
        || v.contains("AsyncMock(")
        || v.starts_with("lambda ")
        || v.starts_with("lambda:")
}

fn is_non_callable_config_literal(val: &str) -> bool {
    let v = val.trim();
    if v.is_empty() || is_mock_or_callable_patch_val(v) {
        return false;
    }
    if (v.starts_with('"') && v.ends_with('"'))
        || (v.starts_with('\'') && v.ends_with('\''))
        || v.starts_with("Path(")
        || v.starts_with("pathlib.Path(")
        || v.contains("tmp_path")
        || matches!(v, "True" | "False" | "None")
    {
        return true;
    }
    let num = v.strip_prefix('-').unwrap_or(v);
    !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit() || b == b'.')
}

fn unquote_simple(s: &str) -> &str {
    let t = s.trim();
    if t.len() >= 2 && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\''))) {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

fn is_constant_or_config_patch(marker: &str, arg: &str) -> bool {
    if !matches!(marker, "monkeypatch.setattr(" | "patch.object(" | "patch(") {
        return false;
    }
    let parts = split_top_level_args(arg);
    if parts.len() == 3 {
        let attr = unquote_simple(&parts[1]);
        let val = &parts[2];
        if is_mock_or_callable_patch_val(val) {
            return false;
        }
        return is_upper_snake_case(attr) || is_non_callable_config_literal(val);
    }
    if parts.len() == 2 {
        let target = unquote_simple(&parts[0]);
        let val = &parts[1];
        if is_mock_or_callable_patch_val(val) {
            return false;
        }
        let last = target.rsplit('.').next().unwrap_or(target);
        return is_upper_snake_case(last) || is_non_callable_config_literal(val);
    }
    false
}

fn delegated_helper_call_args(
    stmt: &str,
    sut_names: &BTreeSet<String>,
    asserting_helpers: &BTreeSet<String>,
) -> Vec<(String, bool)> {
    let sut_short_names: BTreeSet<&str> = sut_names
        .iter()
        .map(|n| n.rsplit('.').next().unwrap_or(n).rsplit("::").next().unwrap_or(n))
        .collect();
    let mut out = Vec::new();
    let bytes = stmt.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'(' {
            if let Some((start, name)) = find_ident_before_paren(stmt, i) {
                let receiver = {
                    if start > 0 && bytes[start - 1] == b'.' {
                        let mut r = start - 1;
                        while r > 0 && is_ident_char(bytes[r - 1]) {
                            r -= 1;
                        }
                        Some(&stmt[r..start - 1])
                    } else {
                        None
                    }
                };
                let framework_receiver = matches!(
                    receiver,
                    Some("Assert") | Some("StringAssert") | Some("CollectionAssert") | Some("expect") | Some("pytest")
                );
                let is_mock_verify = name == "Verify" && receiver.is_some();
                let is_sut_call = sut_names.contains(name) || sut_short_names.contains(name);
                let from_body = asserting_helpers.contains(name);
                if (is_delegated_helper_name(name) || from_body)
                    && !framework_receiver
                    && !is_mock_verify
                    && !is_sut_call
                {
                    out.push((extract_balanced_args(stmt, i), from_body));
                }
            }
        }
        i += 1;
    }
    out
}

fn count_read_mock_verifies(language: &str, stmt: &str) -> usize {
    match language {
        "python" => {
            if let Some(pos) = stmt.find(".assert_called") {
                let before = &stmt[..pos];
                let trimmed = before.trim_end();
                let start = trimmed
                    .rfind(|c: char| !is_ident_char(c as u8))
                    .map(|i| i + 1)
                    .unwrap_or(0);
                let target = &trimmed[start..];
                if is_query_method_name(target) {
                    return 1;
                }
            }
            0
        }
        "typescript" => {
            if !stmt.contains("toHaveBeenCalled") {
                return 0;
            }
            if let Some(epos) = stmt.find("expect(") {
                let inner = extract_balanced_args(stmt, epos + "expect".len());
                let mut i = 0usize;
                let bytes = inner.as_bytes();
                while i < bytes.len() {
                    if bytes[i] == b'.' {
                        let mut s = i + 1;
                        while s < bytes.len() && is_ident_char(bytes[s]) {
                            s += 1;
                        }
                        let name = &inner[i + 1..s];
                        if is_query_method_name(name) {
                            return 1;
                        }
                        i = s;
                        continue;
                    }
                    i += 1;
                }
            }
            0
        }
        "csharp" => {
            if let Some(vpos) = stmt.find("Verify(") {
                let arg_start = vpos + "Verify".len();
                let args = extract_balanced_args(stmt, arg_start);
                let mut i = 0usize;
                let bytes = args.as_bytes();
                while i < bytes.len() {
                    if bytes[i] == b'(' {
                        if let Some((_s, name)) = find_ident_before_paren(&args, i) {
                            if is_query_method_name(name) {
                                return 1;
                            }
                        }
                    }
                    i += 1;
                }
            }
            0
        }
        _ => 0,
    }
}

fn is_discarded_async_stmt(language: &str, stmt: &str, test_code: &str, sut_names: &BTreeSet<String>) -> bool {
    let c = compact_ws(stmt);
    match language {
        "csharp" => c.starts_with("_=") && (c.contains("Async(") || c.contains("Task.Run(")),
        "typescript" => c.starts_with("void") && (c.contains("Async(") || c.contains(".then(")),
        "python" => {
            if c.contains("asyncio.create_task(") && !c.starts_with("await") {
                return true;
            }
            test_code.contains("async def test")
                && expr_calls_sut(stmt, sut_names).is_some()
                && !c.starts_with("await")
                && !c.starts_with("return")
                && !c.contains('=')
        }
        _ => false,
    }
}

fn has_reflection_metadata_assertions(code: &str) -> bool {
    code.contains("typeof") || code.contains("GetProperty") || code.contains("GetMethod")
        || code.contains("GetField") || code.contains("GetCustomAttribute") || code.contains("hasattr")
        || code.contains("getattr") || code.contains("inspect.")
}

fn has_constructor_getter_tautology(code: &str) -> bool {
    let mut ctor_literals: Vec<String> = Vec::new();
    let mut ctor_lines: Vec<usize> = Vec::new();
    for (idx, line) in code.lines().enumerate() {
        let t = line.trim();
        let looks_ctor = (t.contains("new ") || {
            if let Some(eq) = t.find('=') {
                let rhs = t[eq + 1..].trim_start();
                rhs.chars().next().is_some_and(|c| c.is_ascii_uppercase()) && rhs.contains('(')
            } else {
                false
            }
        }) && t.contains('(');
        if looks_ctor {
            let mut lits = extract_quoted_strings(t);
            for tok in t.split(|c: char| !c.is_ascii_alphanumeric()) {
                if !tok.is_empty() && tok.chars().all(|c| c.is_ascii_digit()) {
                    lits.push(tok.to_string());
                }
            }
            if !lits.is_empty() {
                ctor_literals.extend(lits);
                ctor_lines.push(idx);
            }
        }
    }
    if ctor_literals.is_empty() {
        return false;
    }
    for (idx, line) in code.lines().enumerate() {
        if ctor_lines.contains(&idx) {
            continue;
        }
        let t = line.trim();
        let is_assert = t.contains("assert") || t.contains("Assert") || t.contains("expect(");
        if !is_assert || !t.contains('.') {
            continue;
        }
        if ctor_literals.iter().any(|lit| !lit.is_empty() && t.contains(lit.as_str())) {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ControlKind {
    If,
    Else,
    Match,
}

struct ControlHeader {
    kind: ControlKind,
    cond: String,
    header_text: String,
    inline_body: Option<String>,
}

fn find_colon_outside(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'') {
            in_str = b;
        } else if matches!(b, b'(' | b'[' | b'{') {
            depth += 1;
        } else if matches!(b, b')' | b']' | b'}') {
            depth -= 1;
        } else if b == b':' && depth == 0 {
            return Some(i);
        }
        prev = b;
    }
    None
}

fn matching_close(s: &str, open: usize, open_ch: u8, close_ch: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    let mut i = open;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'') {
            in_str = b;
        } else if b == open_ch {
            depth += 1;
        } else if b == close_ch {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        prev = b;
        i += 1;
    }
    None
}

fn find_body_brace(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'') {
            in_str = b;
        } else if b == b'{' {
            return Some(i);
        }
        prev = b;
    }
    None
}

fn parse_brace_control(t: &str) -> Option<ControlHeader> {
    let trimmed = t.trim();
    let owned;
    let s: &str = if let Some(rest) = trimmed.strip_prefix("} else") {
        owned = format!("else{rest}");
        &owned
    } else if let Some(rest) = trimmed.strip_prefix("}else") {
        owned = format!("else{rest}");
        &owned
    } else {
        trimmed
    };
    let (kind, keyword_len) = if s.starts_with("else if ") || s.starts_with("else if(") {
        (ControlKind::If, 7usize)
    } else if s.starts_with("if ") || s.starts_with("if(") {
        (ControlKind::If, 2)
    } else if s.starts_with("match ") || s.starts_with("match(") {
        (ControlKind::Match, 5)
    } else if s.starts_with("switch ") || s.starts_with("switch(") {
        (ControlKind::Match, 6)
    } else if s == "else"
        || s.starts_with("else ")
        || s.starts_with("else{")
        || s.starts_with("else(")
    {
        (ControlKind::Else, 4)
    } else {
        return None;
    };
    if kind == ControlKind::Else {
        let rest = s[keyword_len..].trim();
        let inline_body = if rest.is_empty() || rest == "{" {
            None
        } else if let Some(open) = rest.find('{') {
            matching_close(rest, open, b'{', b'}').and_then(|close| {
                let body = rest[open + 1..close].trim();
                if body.is_empty() {
                    None
                } else {
                    Some(body.to_string())
                }
            })
        } else {
            Some(rest.trim_end_matches(';').trim().to_string())
        };
        let header_text = match rest.strip_prefix('{') {
            Some(_) => "else {".to_string(),
            None => "else".to_string(),
        };
        return Some(ControlHeader {
            kind,
            cond: String::new(),
            header_text,
            inline_body,
        });
    }
    let after_kw = &s[keyword_len..];
    let trimmed_after = after_kw.trim_start();
    let cond;
    let rest_after_cond: String;
    if trimmed_after.starts_with('(') {
        let open = s.len() - trimmed_after.len();
        let close = matching_close(s, open, b'(', b')')?;
        cond = s[open + 1..close].trim().to_string();
        rest_after_cond = s[close + 1..].trim().to_string();
    } else if let Some(brace) = find_body_brace(s) {
        cond = s[keyword_len..brace].trim().to_string();
        rest_after_cond = s[brace..].trim().to_string();
    } else {
        cond = after_kw.trim().to_string();
        rest_after_cond = String::new();
    }
    let mut inline_body = None;
    if let Some(open) = rest_after_cond.find('{') {
        if let Some(close) = matching_close(&rest_after_cond, open, b'{', b'}') {
            let body = rest_after_cond[open + 1..close].trim();
            if !body.is_empty() {
                inline_body = Some(body.to_string());
            }
        }
    } else if !rest_after_cond.is_empty() && kind != ControlKind::Else {
        inline_body = Some(rest_after_cond.trim_end_matches(';').trim().to_string());
    }
    let kw_end = if trimmed_after.starts_with('(') {
        let open = s.len() - trimmed_after.len();
        matching_close(s, open, b'(', b')').map(|i| i + 1).unwrap_or(s.len())
    } else if let Some(brace) = find_body_brace(s) {
        brace + 1
    } else {
        s.len()
    };
    let header_text = s[..kw_end].trim().to_string();
    Some(ControlHeader {
        kind,
        cond,
        header_text,
        inline_body,
    })
}

fn parse_control_header(language: &str, stmt: &str) -> Option<ControlHeader> {
    let t = stmt.trim();
    if language == "python" {
        let (kind, kw_len) = if t.starts_with("if ") || t.starts_with("elif ") {
            (ControlKind::If, t.find(' ').unwrap_or(2))
        } else if t.starts_with("match ") {
            (ControlKind::Match, 5)
        } else if t == "else:" || t.starts_with("else :") {
            (ControlKind::Else, 4)
        } else {
            return None;
        };
        let colon = find_colon_outside(t)?;
        let cond = if kind == ControlKind::Else {
            String::new()
        } else {
            t[kw_len..colon].trim().to_string()
        };
        let after = t[colon + 1..].trim();
        let inline_body = if after.is_empty() || after.starts_with('#') {
            None
        } else {
            Some(after.to_string())
        };
        Some(ControlHeader {
            kind,
            cond,
            header_text: t[..=colon].trim().to_string(),
            inline_body,
        })
    } else {
        parse_brace_control(t)
    }
}

fn split_simple_statements(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = body.as_bytes();
    let mut depth = 0i32;
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'') {
            in_str = b;
        } else if matches!(b, b'(' | b'[' | b'{') {
            depth += 1;
        } else if matches!(b, b')' | b']' | b'}') {
            depth -= 1;
        } else if b == b';' && depth == 0 {
            let piece = body[start..i].trim();
            if !piece.is_empty() {
                out.push(piece.to_string());
            }
            start = i + 1;
        }
        prev = b;
    }
    let rem = body[start..].trim().trim_end_matches(';').trim();
    if !rem.is_empty() {
        out.push(rem.to_string());
    }
    out
}

fn expand_control_statements(stmts: Vec<LogicalStmt>, language: &str) -> Vec<LogicalStmt> {
    let mut out = Vec::new();
    for st in stmts {
        if let Some(h) = parse_control_header(language, &st.text) {
            if let Some(body) = h.inline_body {
                let parts = split_simple_statements(&body);
                if parts.iter().any(|p| split_assignment(p).is_some()) {
                    out.push(LogicalStmt {
                        text: h.header_text,
                        indent: st.indent,
                        brace_depth: st.brace_depth,
                    });
                    for part in parts {
                        out.push(LogicalStmt {
                            text: part,
                            indent: st.indent + 1,
                            brace_depth: st.brace_depth + 1,
                        });
                    }
                    continue;
                }
            }
        }
        out.push(st);
    }
    out
}

fn condition_sut_taint(cond: &str, env: &BTreeMap<String, u8>, sut_names: &BTreeSet<String>) -> u8 {
    let mut taint = 0u8;
    if expr_calls_sut(cond, sut_names).is_some() {
        taint |= TAINT_SUT_RET;
    }
    for id in extract_identifiers(cond) {
        if let Some(&f) = env.get(&id) {
            if (f & TAINT_SUT_RET) != 0 {
                taint |= TAINT_SUT_RET;
            }
        }
    }
    taint
}


fn first_ident_token(expr: &str) -> Option<String> {
    let mut s = expr.trim();
    loop {
        let before_len = s.len();
        s = s.trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, '&' | '*' | '!' | '(' | '[')
        });
        let mut stripped = false;
        if let Some(pos) = s
            .find(|c: char| c.is_whitespace() || matches!(c, '(' | '<' | '[' | ':' | '='))
        {
            let word = &s[..pos];
            if matches!(
                word,
                "let"
                    | "mut"
                    | "var"
                    | "const"
                    | "final"
                    | "ref"
                    | "out"
                    | "static"
                    | "readonly"
                    | "public"
                    | "private"
                    | "protected"
                    | "internal"
                    | "export"
                    | "return"
            ) && s[pos..].chars().next().is_some_and(char::is_whitespace)
            {
                s = s[pos..].trim_start();
                stripped = true;
            }
        }
        if s.len() == before_len && !stripped {
            break;
        }
    }
    let bytes = s.as_bytes();
    if bytes.is_empty() || !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return None;
    }
    let mut i = 1usize;
    while i < bytes.len() && is_ident_char(bytes[i]) {
        i += 1;
    }
    Some(s[..i].to_string())
}

fn is_self_like(name: &str) -> bool {
    matches!(name, "self" | "this" | "cls" | "super" | "crate" | "Self")
}

fn is_mutating_method_name(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    matches!(
        l.as_str(),
        "append"
            | "extend"
            | "insert"
            | "add"
            | "addrange"
            | "put"
            | "set"
            | "update"
            | "remove"
            | "removewhere"
            | "pop"
            | "clear"
            | "push"
            | "push_str"
            | "sort"
            | "sort_by"
            | "sortby"
            | "reverse"
            | "resize"
            | "truncate"
            | "retain"
            | "drain"
            | "dedup"
            | "fill"
            | "swap"
            | "shift"
            | "unshift"
            | "splice"
            | "delete"
            | "discard"
            | "enqueue"
            | "dequeue"
            | "tryadd"
            | "unionwith"
            | "exceptwith"
    )
}

fn expression_segment_before(s: &str, end: usize) -> &str {
    let bytes = s.as_bytes();
    let mut start = end;
    while start > 0 {
        let b = bytes[start - 1];
        if b.is_ascii_alphanumeric()
            || b == b'_'
            || b == b'.'
            || b == b'['
            || b == b']'
            || b == b'"'
            || b == b'\''
            || b == b'\x60'
            || b == b')'
        {
            start -= 1;
        } else {
            break;
        }
    }
    &s[start..end]
}

fn collect_mutable_ref_idents(language: &str, code: &str, out: &mut BTreeSet<String>) {
    let bytes = code.as_bytes();
    if language == "rust" {
        let mut pos = 0usize;
        while let Some(rel) = code[pos..].find("&mut") {
            let idx = pos + rel;
            let after = idx + 4;
            if after < bytes.len() && bytes[after].is_ascii_whitespace() {
                let mut k = after;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                let mut p = idx;
                while p > 0 && bytes[p - 1].is_ascii_whitespace() {
                    p -= 1;
                }
                if p > 0 && bytes[p - 1] == b':' {
                    let mut end = p - 1;
                    while end > 0 && bytes[end - 1].is_ascii_whitespace() {
                        end -= 1;
                    }
                    let mut start = end;
                    while start > 0 && is_ident_char(bytes[start - 1]) {
                        start -= 1;
                    }
                    if start < end {
                        let name = &code[start..end];
                        if !is_self_like(name) {
                            out.insert(name.to_string());
                        }
                    }
                } else if k < bytes.len() && (bytes[k].is_ascii_alphabetic() || bytes[k] == b'_') {
                    let mut e = k + 1;
                    while e < bytes.len() && is_ident_char(bytes[e]) {
                        e += 1;
                    }
                    let name = &code[k..e];
                    if !is_self_like(name) {
                        out.insert(name.to_string());
                    }
                }
            }
            pos = idx + 4;
        }
    } else if language == "csharp" {
        for word in ["ref", "out"] {
            let mut pos = 0usize;
            while let Some(rel) = code[pos..].find(word) {
                let idx = pos + rel;
                let before_ok = idx == 0 || !is_ident_char(bytes[idx - 1]);
                let after_idx = idx + word.len();
                let after_ok = after_idx < bytes.len()
                    && bytes[after_idx].is_ascii_whitespace();
                if before_ok && after_ok {
                    let mut e = after_idx;
                    while e < bytes.len()
                        && !matches!(bytes[e], b',' | b')' | b';' | b'\n' | b'{' | b'}')
                    {
                        e += 1;
                    }
                    let seg = &code[after_idx..e];
                    if let Some(name) = last_ident_token(seg) {
                        if !is_self_like(&name) {
                            out.insert(name);
                        }
                    }
                }
                pos = idx + word.len();
            }
        }
    }
}

fn collect_mutated_idents(language: &str, code: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    collect_mutable_ref_idents(language, code, &mut out);
    for line in code.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('#') {
            continue;
        }
        let bytes = t.as_bytes();
        let mut i = 0usize;
        let mut in_str: u8 = 0;
        let mut prev = 0u8;
        while i < bytes.len() {
            let b = bytes[i];
            if in_str != 0 {
                if b == in_str && prev != b'\\' {
                    in_str = 0;
                }
                prev = b;
                i += 1;
                continue;
            }
            if matches!(b, b'"' | b'\'' | b'\x60') {
                in_str = b;
                prev = b;
                i += 1;
                continue;
            }
            if b == b'.' {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let start = j;
                if j < bytes.len() && (bytes[j].is_ascii_alphabetic() || bytes[j] == b'_') {
                    j += 1;
                    while j < bytes.len() && is_ident_char(bytes[j]) {
                        j += 1;
                    }
                    let name = &t[start..j];
                    if is_mutating_method_name(name) {
                        let mut k = j;
                        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if k < bytes.len() && bytes[k] == b'(' {
                            let seg = expression_segment_before(t, i);
                            if let Some(base) = first_ident_token(seg) {
                                if !is_self_like(&base) {
                                    out.insert(base);
                                }
                            }
                        }
                    }
                }
            }
            if b == b'=' {
                let next = bytes.get(i + 1).copied().unwrap_or(0);
                if next == b'=' || next == b'>' {
                    prev = b;
                    i += 1;
                    continue;
                }
                if matches!(prev, b'!' | b'<' | b'>' | b'=' | b':') {
                    prev = b;
                    i += 1;
                    continue;
                }
                let op_start = if matches!(
                    prev,
                    b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^'
                ) {
                    i - 1
                } else {
                    i
                };
                let mut lhs = t[..op_start].trim();
                if let Some(colon) = lhs.rfind(':') {
                    let prefix = lhs[..colon].trim_start();
                    if prefix.starts_with("if ")
                        || prefix.starts_with("elif ")
                        || prefix.starts_with("while ")
                        || prefix.starts_with("for ")
                        || prefix.starts_with("else")
                        || prefix.starts_with("case ")
                    {
                        lhs = lhs[colon + 1..].trim();
                    }
                }
                let lhs_trim = lhs.trim();
                let mutation_shape = lhs_trim.contains('.')
                    || lhs_trim.contains('[')
                    || lhs_trim.trim_start().starts_with('*')
                    || lhs_trim.contains("(*");
                if mutation_shape {
                    if let Some(base) = first_ident_token(lhs_trim) {
                        if !is_self_like(&base) {
                            out.insert(base);
                        }
                    }
                }
            }
            prev = b;
            i += 1;
        }
    }
    out
}

fn last_ident_token(s: &str) -> Option<String> {
    let mut last: Option<String> = None;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            let tok = &s[start..i];
            if !matches!(tok, "mut" | "ref" | "out" | "in" | "const") {
                last = Some(tok.to_string());
            }
        } else {
            i += 1;
        }
    }
    last
}

fn parse_signature_params(language: &str, raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for param in split_top_level_args(raw) {
        let p = param.trim();
        if p.is_empty() {
            continue;
        }
        let name = match language {
            "python" => {
                let before_eq = p.split('=').next().unwrap_or(p).trim();
                let before_colon = before_eq.split(':').next().unwrap_or(before_eq).trim();
                before_colon.trim_start_matches('*').trim().to_string()
            }
            "rust" => {
                if contains_ident(p, "self") {
                    continue;
                }
                let before_colon = p.split(':').next().unwrap_or(p).trim();
                last_ident_token(before_colon).unwrap_or_default()
            }
            "typescript" => {
                let before_eq = p.split('=').next().unwrap_or(p).trim();
                let before_colon = before_eq.split(':').next().unwrap_or(before_eq).trim();
                let cleaned = before_colon.trim_start_matches("...").trim();
                if cleaned.starts_with('{') || cleaned.starts_with('[') {
                    String::new()
                } else {
                    cleaned.to_string()
                }
            }
            "csharp" => {
                let before_eq = p.split('=').next().unwrap_or(p).trim();
                last_ident_token(before_eq).unwrap_or_default()
            }
            _ => String::new(),
        };
        if name.is_empty() || matches!(name.as_str(), "self" | "cls" | "this") {
            continue;
        }
        out.push(name);
    }
    out
}

fn extract_signature_params(language: &str, code: &str, short: &str) -> Option<Vec<String>> {
    if short.is_empty() {
        return None;
    }
    let bytes = code.as_bytes();
    let mut search = 0usize;
    while let Some(rel) = code[search..].find(short) {
        let idx = search + rel;
        let before_ok =
            idx == 0 || (!is_ident_char(bytes[idx - 1]) && bytes[idx - 1] != b'.');
        let mut j = idx + short.len();
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if language == "typescript" && j < bytes.len() && bytes[j] == b'=' {
            j += 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
        }
        if before_ok && j < bytes.len() && bytes[j] == b'(' {
            if let Some(close) = matching_close(code, j, b'(', b')') {
                return Some(parse_signature_params(language, &code[j + 1..close]));
            }
        }
        search = idx + short.len();
    }
    None
}

#[derive(Default)]
struct SutMutationInfo {
    functions: Vec<(String, Option<Vec<String>>)>,
    mutated_idents: BTreeSet<String>,
}

impl SutMutationInfo {
    fn arg_is_mutated(&self, sut_fn: &str, idx: usize, arg_id: &str) -> bool {
        if self.mutated_idents.is_empty() || arg_id.is_empty() {
            return false;
        }
        if let Some((_, params)) = self.functions.iter().find(|(name, _)| name == sut_fn) {
            return match params {
                Some(params) => params
                    .get(idx)
                    .is_some_and(|p| self.mutated_idents.contains(p)),
                None => self.mutated_idents.contains(arg_id),
            };
        }
        if self.mutated_idents.contains(arg_id) {
            return true;
        }
        self.functions.iter().any(|(_, params)| {
            params
                .as_ref()
                .is_some_and(|ps| ps.get(idx).is_some_and(|p| self.mutated_idents.contains(p)))
        })
    }
}

fn build_sut_mutation_info(language: &str, resolved_sut: &[SutEntry]) -> SutMutationInfo {
    let mut info = SutMutationInfo::default();
    for entry in resolved_sut {
        info.mutated_idents
            .extend(collect_mutated_idents(language, &entry.code));
        let short = entry
            .symbol
            .rsplit('.')
            .next()
            .unwrap_or(&entry.symbol)
            .rsplit("::")
            .next()
            .unwrap_or(&entry.symbol)
            .to_string();
        let params = extract_signature_params(language, &entry.code, &short);
        info.functions.push((short, params));
    }
    info
}

fn mark_sut_call_targets(
    language: &str,
    expr: &str,
    sut_fn: &str,
    env: &mut BTreeMap<String, u8>,
    info: &SutMutationInfo,
    has_resolved_sut: bool,
) {
    if !has_resolved_sut {
        return;
    }
    if let Some(recv) = receiver_before_call(expr, sut_fn) {
        *env.entry(recv).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
    }
    let marker = format!("{sut_fn}(");
    if language == "rust" {
        if let Some(arg_str) = extract_call_arg(expr, &marker) {
            for arg in split_top_level_args(&arg_str) {
                let t = arg.trim();
                if let Some(rest) = t.strip_prefix("&mut ") {
                    let id = arg_base_ident(rest);
                    if !id.is_empty() {
                        *env.entry(id).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
                    }
                }
            }
        }
    }
    for (idx, arg_id) in extract_call_arg_base_idents(expr, sut_fn)
        .into_iter()
        .enumerate()
    {
        if !arg_id.is_empty() && info.arg_is_mutated(sut_fn, idx, &arg_id) {
            *env.entry(arg_id).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
        }
    }
}

fn find_marker_positions(code: &str, marker: &str) -> Vec<usize> {
    let mut out = Vec::new();
    if marker.is_empty() {
        return out;
    }
    let first = marker.as_bytes()[0];
    let needs_boundary = first.is_ascii_alphanumeric() || first == b'_';
    let mut pos = 0usize;
    while let Some(rel) = code[pos..].find(marker) {
        let idx = pos + rel;
        let ok = !needs_boundary || idx == 0 || !is_ident_char(code.as_bytes()[idx - 1]);
        if ok {
            out.push(idx);
        }
        pos = idx + marker.len();
    }
    out
}

fn call_args_at(code: &str, idx: usize, marker: &str) -> Option<String> {
    if !marker.ends_with('(') {
        return None;
    }
    let open = idx + marker.len() - 1;
    matching_close(code, open, b'(', b')').map(|close| code[open + 1..close].to_string())
}

fn count_broad_exception_assertions(
    language: &str,
    test_code: &str,
    inlined_helpers: &[String],
) -> usize {
    let mut count = 0usize;
    for code in std::iter::once(test_code).chain(inlined_helpers.iter().map(String::as_str)) {
        match language {
            "python" => {
                for marker in ["pytest.raises(", "assertRaises("] {
                    for idx in find_marker_positions(code, marker) {
                        let Some(args) = call_args_at(code, idx, marker) else { continue };
                        let broad = (contains_ident(&args, "Exception")
                            || contains_ident(&args, "BaseException"))
                            && !args.contains("match");
                        if broad {
                            count += 1;
                        }
                    }
                }
            }
            "typescript" => {
                for idx in find_marker_positions(code, ".toThrow(") {
                    let before = code[..idx].trim_end();
                    if before.ends_with(".not") {
                        continue;
                    }
                    let Some(args) = call_args_at(code, idx, ".toThrow(") else { continue };
                    let t = args.trim();
                    if t.is_empty() || matches!(t, "Error" | "new Error" | "new Error()") {
                        count += 1;
                    }
                }
            }
            "csharp" => {
                for marker in [
                    "Throws<Exception>",
                    "ThrowsAsync<Exception>",
                    "Throw<Exception>",
                    "ThrowAsync<Exception>",
                ] {
                    count += find_marker_positions(code, marker).len();
                }
            }
            "rust" => {
                for idx in find_marker_positions(code, "#[should_panic") {
                    if let Some(rel) = code[idx..].find(']') {
                        let attr = &code[idx..idx + rel];
                        if !attr.contains("expected") {
                            count += 1;
                        }
                    } else {
                        count += 1;
                    }
                }
            }
            _ => {}
        }
    }
    count
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AssertionTier {
    Exact,
    Relational,
    Presence,
    Other,
}

fn has_equality_operator(stmt: &str) -> bool {
    let bytes = stmt.as_bytes();
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
        } else if matches!(b, b'"' | b'\'') {
            in_str = b;
        } else if b == b'=' {
            let next = bytes.get(i + 1).copied().unwrap_or(0);
            if next == b'=' && !matches!(prev, b'!' | b'<' | b'>' | b'=') {
                return true;
            }
        }
        prev = b;
    }
    false
}

fn has_relational_operator(stmt: &str) -> bool {
    let bytes = stmt.as_bytes();
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
            prev = b;
            i += 1;
            continue;
        }
        if matches!(b, b'"' | b'\'') {
            in_str = b;
            prev = b;
            i += 1;
            continue;
        }
        if b == b'=' && bytes.get(i + 1) == Some(&b'>') {
            prev = b'>';
            i += 2;
            continue;
        }
        if b == b'-' && bytes.get(i + 1) == Some(&b'>') {
            prev = b'>';
            i += 2;
            continue;
        }
        if b == b'<' || b == b'>' {
            let next = bytes.get(i + 1).copied().unwrap_or(0);
            let next_is_ident = next != 0 && is_ident_char(next);
            if i > 0 && is_ident_char(bytes[i - 1]) {
                let mut start = i;
                while start > 0 && is_ident_char(bytes[start - 1]) {
                    start -= 1;
                }
                let prev_upper = bytes[start].is_ascii_uppercase();
                if b == b'<' && next_is_ident && (prev_upper || next.is_ascii_uppercase()) {
                    let mut depth = 1usize;
                    let mut j = i + 1;
                    let mut valid = true;
                    while j < bytes.len() && depth > 0 {
                        match bytes[j] {
                            b'<' => depth += 1,
                            b'>' => depth -= 1,
                            b'&' if bytes.get(j + 1) == Some(&b'&') => {
                                valid = false;
                                break;
                            }
                            b'|' if bytes.get(j + 1) == Some(&b'|') => {
                                valid = false;
                                break;
                            }
                            b'=' if bytes.get(j + 1) == Some(&b'=') => {
                                valid = false;
                                break;
                            }
                            b'\n' | b';' | b'{' | b'}' => {
                                valid = false;
                                break;
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                    if valid && depth == 0 {
                        i = j;
                        prev = b'>';
                        continue;
                    }
                }
            }
            let double = (b == b'>' && next == b'>') || (b == b'<' && next == b'<');
            let arrow_tail = b == b'<' && prev == b'-';
            if !double && !arrow_tail {
                return true;
            }
        }
        prev = b;
        i += 1;
    }
    false
}

fn classify_assertion_tier(stmt: &str) -> AssertionTier {
    let lower = stmt.to_ascii_lowercase();
    let compact: String = lower.chars().filter(|c| !c.is_whitespace()).collect();
    let presence = lower.contains("is not none")
        || lower.contains(".tobedefined(")
        || lower.contains(".tobetruthy(")
        || lower.contains(".tobefalsy(")
        || lower.contains(".tobeundefined(")
        || lower.contains(".not.tobeundefined(")
        || lower.contains("assert.notnull(")
        || lower.contains("assert.isnotnull(")
        || lower.contains(".is_some()")
        || lower.contains(".is_ok()")
        || lower.contains(".is_err()")
        || (compact.contains("len(")
            && (compact.contains(")>0") || compact.contains(")>=1")));
    if presence {
        return AssertionTier::Presence;
    }
    let tobe_exact = {
        let needle = ".tobe(";
        let mut found = false;
        let mut search = 0usize;
        while let Some(rel) = lower[search..].find(needle) {
            let idx = search + rel;
            if !lower[..idx].ends_with(".not") {
                found = true;
                break;
            }
            search = idx + needle.len();
        }
        found
    };
    let exact = lower.contains("assert_eq!(")
        || lower.contains("assertequal(")
        || lower.contains("assert.areequal(")
        || lower.contains("assert.equal(")
        || tobe_exact
        || lower.contains(".toequal(")
        || lower.contains(".tostrictequal(")
        || lower.contains("is none")
        || lower.contains(".tobenull(")
        || lower.contains(".not.tobenull(")
        || lower.contains("assert.null(")
        || lower.contains("assert.isnull(")
        || lower.contains(".notbenull(")
        || lower.contains(".benull(")
        || lower.contains(".is_none()")
        || compact.contains("should().be(")
        || has_equality_operator(stmt);
    if exact {
        return AssertionTier::Exact;
    }
    let relational = lower.contains(".tocontain(")
        || lower.contains(".tomatch(")
        || lower.contains("startswith(")
        || lower.contains("endswith(")
        || lower.contains("contains(")
        || lower.contains("regex")
        || lower.contains("assert.contains")
        || compact.contains("begreaterthan(")
        || compact.contains("belessthan(")
        || lower.contains(" in ")
        || has_relational_operator(stmt);
    if relational {
        return AssertionTier::Relational;
    }
    AssertionTier::Other
}

fn mock_tokens(lower: &str) -> Vec<String> {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn is_generic_entrypoint_stem(stem: &str) -> bool {
    matches!(stem, "lib" | "mod" | "index" | "main" | "__init__") || stem.len() < 3
}

fn classify_mock_target(
    target: &str,
    resolved_sut: &[SutEntry],
    sut_file_stem: Option<&str>,
) -> Option<usize> {
    let lower = target.to_ascii_lowercase();
    for entry in resolved_sut {
        let raw_short = entry
            .symbol
            .rsplit('.')
            .next()
            .unwrap_or(&entry.symbol)
            .rsplit("::")
            .next()
            .unwrap_or(&entry.symbol);
        let short = raw_short.to_ascii_lowercase();
        let generic = matches!(
            short.as_str(),
            "get" | "set" | "run" | "new" | "call" | "load" | "save" | "read" | "write"
                | "find" | "add" | "remove" | "update" | "delete" | "list" | "open"
                | "close" | "start" | "stop" | "next" | "map" | "filter" | "parse"
                | "format" | "main" | "init" | "default" | "from" | "clone" | "apply"
                | "build" | "create" | "exec" | "execute" | "process" | "handle"
                | "lib" | "mod" | "index" | "__init__"
        );
        if !generic && short.len() >= 3 && contains_ident(&lower, &short) {
            return Some(2);
        }
        let sym = entry.symbol.to_ascii_lowercase();
        if sym.len() >= 3 && contains_ident(&lower, &sym) {
            return Some(2);
        }
        if let Some(stem) = Path::new(&entry.path).file_stem().and_then(|s| s.to_str()) {
            let st = stem.to_ascii_lowercase();
            if !is_generic_entrypoint_stem(&st) && contains_ident(&lower, &st) {
                return Some(2);
            }
        }
    }
    if let Some(stem) = sut_file_stem {
        let st = stem.to_ascii_lowercase();
        if !is_generic_entrypoint_stem(&st) && contains_ident(&lower, &st) {
            return Some(2);
        }
    }
    let tokens = mock_tokens(&lower);
    let any_sub = |subs: &[&str]| subs.iter().any(|s| lower.contains(s));
    let external = any_sub(&[
        "requests",
        "axios",
        "httpx",
        "aiohttp",
        "urllib",
        "sqlalchemy",
        "psycopg",
        "postgres",
        "mysql",
        "sqlite",
        "mongo",
        "redis",
        "memcache",
        "entityframework",
        "dbcontext",
        "dbconnection",
        "stripe",
        "twilio",
        "sendgrid",
        "openai",
        "smtp",
        "amazonaws",
        "filesystem",
        "ioutil",
        "timeprovider",
        "datetime",
        "stopwatch",
        "pathlib",
        "shutil",
        "builtins.open",
        "io.open",
        "os.remove",
        "os.path",
        "os.listdir",
    ]) || tokens.iter().any(|t| {
        t.contains("http")
            || t.contains("clock")
            || t == "fetch"
            || t == "api"
            || t == "client"
            || t.ends_with("client")
            || t == "sdk"
            || t == "fs"
            || t == "file"
            || t == "files"
            || t.starts_with("file")
            || t == "open"
            || t == "pathlib"
            || t == "shutil"
            || t == "google"
            || t == "cloud"
            || t == "gcs"
            || t == "directory"
            || t == "path"
            || t == "sql"
            || t == "database"
            || t == "db"
            || t == "s3"
            || t == "aws"
            || t == "azure"
            || t == "gcp"
            || t == "boto"
            || t == "boto3"
            || t == "network"
            || t == "socket"
            || t == "grpc"
            || t == "external"
            || t == "thirdparty"
            || t == "time"
            || t == "timer"
            || t == "stopwatch"
            || t == "payment"
            || t == "payments"
            || t == "gateway"
            || t == "mail"
            || t == "email"
            || t == "cache"
    });
    if external {
        return Some(0);
    }
    let infra = any_sub(&[
        "config",
        "settings",
        "logger",
        "logging",
        "telemetry",
        "metrics",
        "tracer",
        "tracing",
        "environment",
        "appsettings",
        "featureflag",
        "secrets",
        "vault",
    ]) || tokens.iter().any(|t| {
        t.contains("config")
            || t == "env"
            || t.contains("environ")
            || t == "getenv"
            || t == "log"
            || t == "logs"
            || t.starts_with("log")
            || t.contains("logger")
            || t == "audit"
            || t == "metric"
            || t == "tracer"
            || t.contains("storage")
            || t == "blob"
            || t == "bucket"
            || t.contains("session")
    });
    if infra {
        return Some(1);
    }
    let logic = tokens.iter().any(|t| {
        t.contains("service")
            || t.contains("repository")
            || t == "repo"
            || t.contains("handler")
            || t.contains("manager")
            || t.contains("controller")
            || t.contains("usecase")
            || t.contains("domain")
            || t.contains("business")
            || t.contains("logic")
            || t.contains("validator")
            || t.contains("calculator")
            || t.contains("processor")
            || t.contains("coordinator")
            || t.contains("orchestrator")
            || t.contains("workflow")
            || t.contains("policy")
            || t.contains("order")
            || t.contains("billing")
            || t.contains("inventory")
            || t.contains("account")
            || t.contains("engine")
    }) || lower.contains("./")
        || lower.contains("../")
        || lower.contains("@/")
        || lower.contains("src/")
        || lower.contains("app/");
    if logic {
        return Some(2);
    }
    None
}

fn count_mock_scopes(
    test_code: &str,
    inlined_helpers: &[String],
    resolved_sut: &[SutEntry],
    sut_file_stem: Option<&str>,
) -> (usize, usize, usize) {
    let mut counts = [0usize; 3];
    for code in std::iter::once(test_code).chain(inlined_helpers.iter().map(String::as_str)) {
        let mut record = |target: &str| {
            if let Some(idx) = classify_mock_target(target, resolved_sut, sut_file_stem) {
                counts[idx] += 1;
            }
        };
        for marker in [
            "patch.object(",
            "patch.dict(",
            "patch(",
            "monkeypatch.setattr(",
            "vi.mock(",
            "jest.mock(",
            "vi.spyOn(",
            "jest.spyOn(",
            "MagicMock(",
            "AsyncMock(",
            "Mock(",
            "vi.fn(",
            "jest.fn(",
        ] {
            for idx in find_marker_positions(code, marker) {
                if marker == "patch(" {
                    let after = idx + "patch".len();
                    if code[after..].starts_with(".object(") || code[after..].starts_with(".dict(") {
                        continue;
                    }
                }
                let Some(args) = call_args_at(code, idx, marker) else { continue };
                if !args.trim().is_empty() {
                    record(&args);
                }
            }
        }
        for idx in find_marker_positions(code, "Mock<") {
            let open = idx + "Mock".len();
            if let Some(rel) = code[open..].find('>') {
                record(&code[open + 1..open + rel]);
            }
        }
        for idx in find_marker_positions(code, "Substitute.For<") {
            let open = idx + "Substitute.For".len();
            if let Some(rel) = code[open..].find('>') {
                record(&code[open + 1..open + rel]);
            }
        }
        drop(record);
        for marker in [
            "monkeypatch.setenv(",
            "monkeypatch.delenv(",
            "vi.stubEnv(",
            "std::env::set_var(",
        ] {
            counts[1] += find_marker_positions(code, marker).len();
        }
    }
    (counts[0], counts[1], counts[2])
}

fn has_any_assertion_text(text: &str) -> bool {
    text.contains("assert")
        || text.contains("expect(")
        || text.contains("invariant")
        || text.contains("should")
}

fn has_bang_equals(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut in_str: u8 = 0;
    let mut prev = 0u8;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str != 0 {
            if b == in_str && prev != b'\\' {
                in_str = 0;
            }
            prev = b;
            i += 1;
            continue;
        }
        if matches!(b, b'"' | b'\'') {
            in_str = b;
            prev = b;
            i += 1;
            continue;
        }
        if b == b'!' && bytes.get(i + 1) == Some(&b'=') {
            return true;
        }
        prev = b;
        i += 1;
    }
    false
}

fn has_fc_predicate_assertion(content: &str) -> bool {
    has_any_assertion_text(content)
        || has_equality_operator(content)
        || has_relational_operator(content)
        || has_bang_equals(content)
}

fn count_empty_pbt(test_code: &str, inlined_helpers: &[String]) -> usize {
    let mut count = 0usize;
    for code in std::iter::once(test_code).chain(inlined_helpers.iter().map(String::as_str)) {
        for idx in find_marker_positions(code, "fc.assert(") {
            let marker = "fc.assert(";
            let open = idx + marker.len() - 1;
            let Some(close) = matching_close(code, open, b'(', b')') else { continue };
            let content = &code[open + 1..close];
            let has_property = content.contains("fc.property(")
                || content.contains("fc.asyncProperty(")
                || content.contains("property(")
                || content.contains("asyncProperty(");
            if has_property && !has_fc_predicate_assertion(content) {
                count += 1;
            }
        }
        let lines: Vec<&str> = code.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let t = line.trim();
            if !t.starts_with("@given(") {
                continue;
            }
            let def_idx = lines[i + 1..].iter().position(|l| {
                let lt = l.trim();
                lt.starts_with("def ") || lt.starts_with("async def ")
            });
            let Some(def_rel) = def_idx else { continue };
            let def_line_idx = i + 1 + def_rel;
            let def_indent = lines[def_line_idx].len() - lines[def_line_idx].trim_start().len();
            let mut body = String::new();
            for l in lines[def_line_idx + 1..].iter() {
                let lt = l.trim();
                if lt.is_empty() || lt.starts_with('#') {
                    continue;
                }
                let indent = l.len() - l.trim_start().len();
                if indent <= def_indent {
                    break;
                }
                body.push_str(lt);
                body.push('\n');
            }
            if !has_any_assertion_text(&body) {
                count += 1;
            }
        }
        for idx in find_marker_positions(code, "proptest!") {
            let Some(open_rel) = code[idx + "proptest!".len()..].find('{') else { continue };
            let open = idx + "proptest!".len() + open_rel;
            let Some(close) = matching_close(code, open, b'{', b'}') else { continue };
            let block = &code[open + 1..close];
            let mut found_fn = false;
            let mut search = 0usize;
            while let Some(rel) = block[search..].find("fn ") {
                let fn_idx = search + rel;
                let before_ok = fn_idx == 0 || !is_ident_char(block.as_bytes()[fn_idx - 1]);
                if !before_ok {
                    search = fn_idx + 3;
                    continue;
                }
                let Some(brace_rel) = block[fn_idx..].find('{') else { break };
                let fn_open = fn_idx + brace_rel;
                let Some(fn_close) = matching_close(block, fn_open, b'{', b'}') else { break };
                found_fn = true;
                let body = &block[fn_open + 1..fn_close];
                if !has_any_assertion_text(body) {
                    count += 1;
                }
                search = fn_close + 1;
            }
            if !found_fn && !has_any_assertion_text(block) {
                count += 1;
            }
        }
    }
    count
}

pub(super) fn compute_taint_signals(
    language: &str,
    test_code: &str,
    inlined_helpers: &[String],
    resolved_sut: &[SutEntry],
    resolved_sut_callees: &[SutEntry],
    sut_file_path: Option<&str>,
    static_signals: &StaticSignals,
) -> TaintSignals {
    let (phantom_count, phantom_texts) = phantom_assertion_analysis(language, test_code);
    let mut matched_phantom = vec![false; phantom_texts.len()];
    let (mut sut_names, _full_names) = sut_symbol_names(resolved_sut, resolved_sut_callees);
    // Pre-seed inlined helper functions whose body calls a resolved SUT symbol
    for h in inlined_helpers {
        if let Some(pos) = h.find("fn ") {
            let after = &h[pos + 3..];
            let name_end = after.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(after.len());
            let hname = &after[..name_end];
            if hname.len() >= 2 && expr_calls_sut(h, &sut_names).is_some() {
                sut_names.insert(hname.to_string());
            }
        }
    }
    let sut_file_stem = sut_file_path
        .and_then(|p| Path::new(p).file_stem().and_then(|s| s.to_str()))
        .filter(|s| s.len() >= 3 && !matches!(*s, "__init__" | "mod" | "index" | "lib" | "main"))
        .map(str::to_string);
    let sut_code: String = resolved_sut
        .iter()
        .map(|s| s.code.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let has_resolved_sut = !resolved_sut.is_empty();
    let sut_mutation = build_sut_mutation_info(language, resolved_sut);

    let mut env: BTreeMap<String, u8> = BTreeMap::new();
    let mut mock_callables: BTreeSet<String> = BTreeSet::new();
    let mut mock_configured_vals: BTreeSet<String> = BTreeSet::new();
    let mut setenv_keys: BTreeSet<String> = BTreeSet::new();
    let mut mock_targets_resolved_sut = false;
    let mut distinct_sut_calls: BTreeSet<String> = BTreeSet::new();

    let mut mock_passthrough_assert_count = 0usize;
    let mut untouched_literal_assert_count = 0usize;
    let mut sut_ret_value_assert_count = 0usize;
    let mut sut_ret_smoke_assert_count = 0usize;
    let mut total_asserts = 0usize;
    let mut asserted_fields: BTreeSet<String> = BTreeSet::new();
    let mut wildcard_mock_verify_count = 0usize;
    let mut sut_stateful_observer_assert_count = 0usize;
    let mut delegated_helper_assert_count = 0usize;
    let mut read_mock_verify_count = 0usize;
    let mut discarded_async_count = 0usize;
    let mut exact_value_assert_count = 0usize;
    let mut relational_assert_count = 0usize;
    let mut presence_only_assert_count = 0usize;
    let mut mock_verify_predicate_count = 0usize;
    let mut weak_variant_only_asserts = 0usize;
    let mut expected_error_assert_count = 0usize;
    let mut reactive_event_buffers: BTreeSet<String> = BTreeSet::new();
    let mut extra_observed_fields: BTreeSet<String> = BTreeSet::new();

    let asserting_helpers = extract_asserting_helper_names(language, inlined_helpers);
    let all_stmts: Vec<LogicalStmt> = expand_control_statements(
        inlined_helpers
            .iter()
            .flat_map(|h| join_logical_statements(h))
            .chain(join_logical_statements(test_code))
            .collect(),
        language,
    );
    let mut active_controls: Vec<(usize, usize, u8)> = Vec::new();
    let mut last_cond_taint: BTreeMap<(usize, usize), u8> = BTreeMap::new();

    for st in &all_stmts {
        let stmt: &str = &st.text;
        let scope_indent = st.indent;
        let scope_depth = st.brace_depth;
        if language == "python" {
            while let Some(&(indent, _, _)) = active_controls.last() {
                if scope_indent <= indent {
                    active_controls.pop();
                } else {
                    break;
                }
            }
        } else {
            while let Some(&(_, depth, _)) = active_controls.last() {
                if scope_depth <= depth {
                    active_controls.pop();
                } else {
                    break;
                }
            }
        }
        let control_taint = active_controls
            .iter()
            .fold(0u8, |acc, &(_, _, tainty)| acc | tainty);
        if let Some(hdr) = parse_control_header(language, stmt) {
            let header_taint = if hdr.kind == ControlKind::Else {
                last_cond_taint
                    .get(&(scope_indent, scope_depth))
                    .copied()
                    .unwrap_or(0)
            } else {
                let t = condition_sut_taint(&hdr.cond, &env, &sut_names);
                last_cond_taint.insert((scope_indent, scope_depth), t);
                t
            };
            if (header_taint & TAINT_SUT_RET) != 0 {
                active_controls.push((scope_indent, scope_depth, TAINT_SUT_RET));
            }
        }
        if is_discarded_async_stmt(language, stmt, test_code, &sut_names) {
            discarded_async_count += 1;
        }
        read_mock_verify_count += count_read_mock_verifies(language, stmt);
        let mut delegated_matched = false;
        if !is_assertion_stmt(language, stmt) && split_assignment(stmt).is_none() {
            for (args, from_body) in delegated_helper_call_args(stmt, &sut_names, &asserting_helpers) {
                let tainted = expr_calls_sut(&args, &sut_names).is_some()
                    || extract_identifiers(&args)
                        .iter()
                        .any(|id| env.get(id).is_some_and(|f| (f & TAINT_SUT_RET) != 0));
                if from_body || tainted || count_top_level_args(&args) >= 2 {
                    delegated_helper_assert_count += 1;
                    delegated_matched = true;
                    if tainted {
                        sut_ret_value_assert_count += 1;
                    }
                }
            }
        }
        if delegated_matched {
            continue;
        }
        // 1. Check if mock/patch/spy targets the resolved SUT or SUT file itself
        if !mock_targets_resolved_sut {
            for marker in [
                "patch(",
                "patch.object(",
                "monkeypatch.setattr(",
                "vi.mock(",
                "jest.mock(",
                "vi.spyOn(",
                "jest.spyOn(",
                "Mock::given(",
            ] {
                if let Some(arg) = extract_call_arg(stmt, marker) {
                    if is_constant_or_config_patch(marker, &arg) {
                        continue;
                    }
                    let hit_sym = sut_names.iter().any(|n| {
                        let short = n.rsplit('.').next().unwrap_or(n).rsplit("::").next().unwrap_or(n);
                        short.len() >= 3 && contains_ident(&arg, short)
                    });
                    let hit_file = sut_file_stem
                        .as_deref()
                        .is_some_and(|stem| arg.contains(stem));
                    if hit_sym || hit_file {
                        mock_targets_resolved_sut = true;
                        break;
                    }
                }
            }
        }

        // 2. Track setenv/stubEnv keys for untouched literal env round-trips
        for marker in ["monkeypatch.setenv(", "vi.stubEnv(", "std::env::set_var("] {
            if let Some(arg) = extract_call_arg(stmt, marker) {
                if let Some(key) = extract_quoted_strings(&arg).into_iter().next() {
                    setenv_keys.insert(key);
                }
            }
        }

        // 3. Track mock configured return/resolve values
        for marker in [
            "mockReturnValue(",
            "mockReturnValueOnce(",
            "mockResolvedValue(",
            "mockResolvedValueOnce(",
            ".Returns(",
            ".ReturnsAsync(",
            "returning(",
        ] {
            if let Some(arg) = extract_call_arg(stmt, marker) {
                let clean = arg.trim_start_matches("||").trim();
                if let Some(tok) = normalize_mock_val_token(clean) {
                    mock_configured_vals.insert(tok);
                }
            }
        }

        // 4. Assignments & def-use taint propagation
        if !is_assertion_stmt(language, stmt) {
            // C# reactive event wiring: `_vm.PropertyChanged += (_, e) => events.Add(e.PropertyName)`
            if language == "csharp" {
                if stmt.contains("PropertyChanged") && stmt.contains("+=") {
                    if let Some(arrow) = stmt.find("=>") {
                        let body = &stmt[arrow + 2..];
                        if let Some(add_pos) = body.find(".Add(") {
                            if let Some(buf) = last_ident_token(&body[..add_pos]) {
                                reactive_event_buffers.insert(buf.clone());
                                *env.entry(buf).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
                            }
                        }
                    }
                }
                if stmt.contains(".Monitor(") || stmt.contains(".MonitorEvents(") {
                    if let Some((vars, rhs)) = split_assignment(stmt) {
                        if let Some(mrecv) = receiver_before_call(&rhs, "Monitor")
                            .or_else(|| receiver_before_call(&rhs, "MonitorEvents"))
                        {
                            for v in vars {
                                reactive_event_buffers.insert(v.clone());
                                *env.entry(v).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
                            }
                            *env.entry(mrecv).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
                        }
                    }
                }
            }
            let rust_destr = if language == "rust" {
                split_rust_let_destructure(stmt)
            } else {
                None
            };
            if let Some((vars, rhs)) = rust_destr.or_else(|| split_assignment(stmt)) {
                // e.g. `mock_fn.return_value = 42`
                if vars.iter().any(|v| v.contains("return_value")) {
                    if let Some(tok) = normalize_mock_val_token(&rhs) {
                        mock_configured_vals.insert(tok);
                    }
                    continue;
                }
                let mut taint = 0u8;
                if let Some(sut_fn) = expr_calls_sut(&rhs, &sut_names) {
                    taint |= TAINT_SUT_RET;
                    distinct_sut_calls.insert(format!("{sut_fn}:{}", rhs.len()));
                    mark_sut_call_targets(
                        language,
                        &rhs,
                        &sut_fn,
                        &mut env,
                        &sut_mutation,
                        has_resolved_sut,
                    );
                } else {
                    for id in extract_identifiers(&rhs) {
                        if let Some(&f) = env.get(&id) {
                            taint |= f;
                        }
                    }
                    if is_mock_setup_expr(&rhs) || expr_invokes_mock_callable(&rhs, &mock_callables) {
                        taint |= TAINT_MOCK_VAL;
                    }
                    if taint == 0 && (is_pure_literal_expr(&rhs) || reads_setenv_key(&rhs, &setenv_keys)) {
                        taint |= TAINT_LITERAL;
                    }
                }
                if (control_taint & TAINT_SUT_RET) != 0 {
                    let rhs_lit = rhs.trim().trim_end_matches(',').trim();
                    if is_pure_literal_expr(rhs_lit) {
                        taint |= TAINT_SUT_RET;
                    }
                }
                let assigns_mock = is_mock_setup_expr(&rhs);
                for v in vars {
                    let clean = v.rsplit('.').next().unwrap_or(&v).to_string();
                    if assigns_mock && !clean.is_empty() && !matches!(clean.as_str(), "return_value" | "side_effect") {
                        mock_callables.insert(clean.clone());
                    }
                    if taint != 0 {
                        env.insert(clean, taint);
                    } else {
                        env.remove(&clean);
                    }
                }
            } else if let Some(sut_fn) = expr_calls_sut(stmt, &sut_names) {
                // Bare call statement to SUT
                distinct_sut_calls.insert(format!("{sut_fn}:{}", stmt.len()));
                mark_sut_call_targets(
                    language,
                    stmt,
                    &sut_fn,
                    &mut env,
                    &sut_mutation,
                    has_resolved_sut,
                );
            }
            continue;
        }

        // 5. Assertion classification
        total_asserts += 1;
        let compact_stmt = compact_ws(stmt);
        let mut phantom_this_stmt = false;
        for (i, p) in phantom_texts.iter().enumerate() {
            if (p.len() >= 8 && compact_stmt.contains(p.as_str()))
                || (compact_stmt.len() >= 8 && p.contains(compact_stmt.as_str()))
            {
                matched_phantom[i] = true;
                phantom_this_stmt = true;
            }
        }
        if phantom_this_stmt {
            continue;
        }

        // C# Moq / NSubstitute `.Verify(...)` / `.Received(...)` predicate vs wildcard analysis
        if language == "csharp" && is_mock_verify_stmt(stmt) {
            let vinfo = analyze_cs_mock_verify(stmt);
            if vinfo.predicate_count > 0 {
                mock_verify_predicate_count += vinfo.predicate_count;
                exact_value_assert_count += vinfo.predicate_count;
                sut_ret_value_assert_count += vinfo.predicate_count;
                extra_observed_fields.extend(vinfo.accessed_properties);
                continue;
            }
            if vinfo.pure_wildcard_count > 0 {
                wildcard_mock_verify_count += vinfo.pure_wildcard_count;
                presence_only_assert_count += vinfo.pure_wildcard_count;
                continue;
            }
        } else {
            wildcard_mock_verify_count += wildcard_verify_hits(language, stmt);
        }

        let mutated_observer_hit = env.iter().any(|(v, &f)| {
            (f & TAINT_SUT_MUTATED_ARG) != 0
                && (contains_member_access(stmt, v) || reactive_event_buffers.contains(v))
        });
        if mutated_observer_hit && !is_smoke_assertion(stmt) && !is_mock_verify_stmt(stmt) {
            sut_stateful_observer_assert_count += 1;
            for (v, &f) in &env {
                if (f & TAINT_SUT_MUTATED_ARG) != 0 && contains_member_access(stmt, v) {
                    extract_mutated_member_fields(stmt, v, &mut extra_observed_fields);
                }
            }
        }
        let mut taint = 0u8;
        let mut inline_sut_call = false;
        if let Some(sut_fn) = expr_calls_sut(stmt, &sut_names) {
            taint |= TAINT_SUT_RET;
            inline_sut_call = true;
            distinct_sut_calls.insert(format!("{sut_fn}:{}", stmt.len()));
            mark_sut_call_targets(
                language,
                stmt,
                &sut_fn,
                &mut env,
                &sut_mutation,
                has_resolved_sut,
            );
        }
        for id in extract_identifiers(stmt) {
            if let Some(&f) = env.get(&id) {
                taint |= f;
            }
        }
        if !inline_sut_call && expr_invokes_mock_callable(stmt, &mock_callables) {
            taint |= TAINT_MOCK_VAL;
        }

        let is_env_roundtrip = reads_setenv_key(stmt, &setenv_keys) && !inline_sut_call;
        let is_verify_stmt = is_mock_verify_stmt(stmt);
        let has_sut = (taint & (TAINT_SUT_RET | TAINT_SUT_MUTATED_ARG)) != 0;
        let has_mock = (taint & TAINT_MOCK_VAL) != 0;
        let echoes_configured_mock = static_signals.mock_setups > 0
            && !mock_configured_vals.is_empty()
            && mock_configured_vals.iter().any(|mv| {
                if mv.bytes().all(is_ident_char) {
                    contains_ident(stmt, mv)
                } else {
                    stmt.contains(mv.as_str())
                }
            });

        if is_verify_stmt && !has_sut {
            // Pure mock call verification (tracked by mock_verify_only_oracle)
            continue;
        }

        // Rust macro token-tree specificity classification
        if language == "rust" {
            match classify_rust_assert_macro(stmt) {
                RustAssertMacroKind::WeakVariantOnly => {
                    weak_variant_only_asserts += 1;
                    presence_only_assert_count += 1;
                    if has_sut {
                        sut_ret_smoke_assert_count += 1;
                    }
                    continue;
                }
                RustAssertMacroKind::StrongValue => {
                    exact_value_assert_count += 1;
                    if (has_mock && (taint & TAINT_SUT_RET) == 0 && !is_env_roundtrip)
                        || (has_sut && echoes_configured_mock)
                    {
                        mock_passthrough_assert_count += 1;
                    } else if !has_sut || is_env_roundtrip {
                        if is_env_roundtrip
                            || (taint & TAINT_LITERAL) != 0
                            || has_quoted_or_numeric_literal(stmt)
                        {
                            untouched_literal_assert_count += 1;
                        }
                    } else {
                        sut_ret_value_assert_count += 1;
                    }
                    if has_sut {
                        let sut_vars: BTreeSet<String> = env
                            .iter()
                            .filter(|(_, &f)| (f & TAINT_SUT_RET) != 0)
                            .map(|(k, _)| k.clone())
                            .collect();
                        collect_asserted_sut_fields(stmt, &sut_vars, &mut asserted_fields);
                        extra_observed_fields.extend(asserted_fields.iter().cloned());
                    }
                    continue;
                }
                RustAssertMacroKind::None => {}
            }
        }

        // C# FluentAssertions / Shouldly verb specificity classification
        if language == "csharp" {
            let (fkind, fprops) = classify_cs_fluent_stmt(stmt);
            match fkind {
                CsFluentKind::ThrowWithDetail => {
                    expected_error_assert_count += 1;
                    exact_value_assert_count += 1;
                    if has_sut {
                        sut_ret_value_assert_count += 1;
                    }
                    extra_observed_fields.extend(fprops);
                    continue;
                }
                CsFluentKind::Value => {
                    exact_value_assert_count += 1;
                    extra_observed_fields.extend(fprops);
                    if (has_mock && (taint & TAINT_SUT_RET) == 0 && !is_env_roundtrip)
                        || (has_sut && echoes_configured_mock)
                    {
                        mock_passthrough_assert_count += 1;
                    } else if !has_sut || is_env_roundtrip {
                        if is_env_roundtrip
                            || (taint & TAINT_LITERAL) != 0
                            || has_quoted_or_numeric_literal(stmt)
                        {
                            untouched_literal_assert_count += 1;
                        }
                    } else {
                        sut_ret_value_assert_count += 1;
                    }
                    if has_sut {
                        let sut_vars: BTreeSet<String> = env
                            .iter()
                            .filter(|(_, &f)| (f & TAINT_SUT_RET) != 0)
                            .map(|(k, _)| k.clone())
                            .collect();
                        collect_asserted_sut_fields(stmt, &sut_vars, &mut asserted_fields);
                        extra_observed_fields.extend(asserted_fields.iter().cloned());
                    }
                    continue;
                }
                CsFluentKind::Existence => {
                    presence_only_assert_count += 1;
                    if has_sut {
                        sut_ret_smoke_assert_count += 1;
                    }
                    continue;
                }
                CsFluentKind::BoolFlag => {
                    if has_sut {
                        exact_value_assert_count += 1;
                        sut_ret_value_assert_count += 1;
                        extra_observed_fields.extend(fprops);
                    } else {
                        presence_only_assert_count += 1;
                    }
                    continue;
                }
                CsFluentKind::None => {}
            }
        }

        match classify_assertion_tier(stmt) {
            AssertionTier::Exact => exact_value_assert_count += 1,
            AssertionTier::Relational => relational_assert_count += 1,
            AssertionTier::Presence => presence_only_assert_count += 1,
            AssertionTier::Other => {}
        }

        if (has_mock && (taint & TAINT_SUT_RET) == 0 && !is_env_roundtrip)
            || (has_sut && echoes_configured_mock && !is_smoke_assertion(stmt))
        {
            mock_passthrough_assert_count += 1;
        } else if !has_sut || is_env_roundtrip {
            if is_env_roundtrip || (taint & TAINT_LITERAL) != 0 || has_quoted_or_numeric_literal(stmt) {
                untouched_literal_assert_count += 1;
            }
        } else if is_smoke_assertion(stmt) {
            sut_ret_smoke_assert_count += 1;
        } else {
            sut_ret_value_assert_count += 1;
        }

        if has_sut {
            let sut_vars: BTreeSet<String> = env
                .iter()
                .filter(|(_, &f)| (f & TAINT_SUT_RET) != 0)
                .map(|(k, _)| k.clone())
                .collect();
            collect_asserted_sut_fields(stmt, &sut_vars, &mut asserted_fields);
        }
    }

    // Rust `#[should_panic]` attribute classification
    if language == "rust" {
        let (bare_panics, expected_panics) = scan_should_panic_attrs(test_code);
        expected_error_assert_count += expected_panics;
        exact_value_assert_count += expected_panics;
        if bare_panics > 0 {
            presence_only_assert_count += bare_panics;
            if has_resolved_sut || !distinct_sut_calls.is_empty() {
                sut_ret_smoke_assert_count += bare_panics;
            }
        }
    }

    let sut_branch_count = count_sut_branches(resolved_sut);
    let ret_arity = count_sut_return_arity(resolved_sut);
    let sut_return_arity_vs_asserted = if ret_arity == 0 {
        0.0
    } else {
        round4((asserted_fields.len() as f64 / ret_arity as f64).clamp(0.0, 1.0))
    };
    let unmatched_phantom = matched_phantom.iter().filter(|m| !**m).count();
    let sut_ret_value_assert_count = sut_ret_value_assert_count.saturating_sub(unmatched_phantom);
    let reflection_metadata_only = has_reflection_metadata_assertions(test_code) && distinct_sut_calls.is_empty();
    let constructor_getter_tautology = distinct_sut_calls.is_empty() && has_constructor_getter_tautology(test_code);
    let mock_passthrough_ratio = round4(mock_passthrough_assert_count as f64 / total_asserts.max(1) as f64);
    let mock_verify_only_oracle = static_signals.mock_verifies >= 1 && sut_ret_value_assert_count == 0;
    let sut_return_fields: Vec<String> = fields::extract_sut_return_fields(language, &sut_code)
        .into_iter()
        .collect();
    let observed_vars = fields::identify_sut_ret_vars(language, test_code, &fields::sut_short_symbols(resolved_sut));
    let mut observed_set =
        fields::extract_observed_ret_fields(language, test_code, inlined_helpers, &observed_vars);
    observed_set.extend(extra_observed_fields);
    let observed_return_fields: Vec<String> = observed_set.into_iter().collect();
    let test_has_boundary_inputs = has_boundary_literal_text(language, test_code);
    let (passthrough_set, sut_field_slice_lines) =
        fields::extract_sut_field_slices(language, &sut_code);
    let passthrough_return_fields: Vec<String> = passthrough_set.into_iter().collect();
    let broad_exception_assert_count =
        count_broad_exception_assertions(language, test_code, inlined_helpers);
    let (mock_scope_external, mock_scope_infra, mock_scope_logic) = count_mock_scopes(
        test_code,
        inlined_helpers,
        resolved_sut,
        sut_file_stem.as_deref(),
    );
    let pbt_empty_property_count = count_empty_pbt(test_code, inlined_helpers);

    TaintSignals {
        mock_passthrough_assert_count,
        mock_passthrough_ratio,
        untouched_literal_assert_count,
        sut_ret_value_assert_count,
        sut_ret_smoke_assert_count,
        mock_targets_resolved_sut,
        mock_verify_only_oracle,
        sut_return_arity_vs_asserted,
        sut_branch_count,
        test_distinct_sut_calls: distinct_sut_calls.len(),
        wildcard_mock_verify_count,
        sut_stateful_observer_assert_count,
        guarded_or_unawaited_assert_count: phantom_count + discarded_async_count,
        delegated_helper_assert_count,
        read_mock_verify_count,
        reflection_metadata_only,
        constructor_getter_tautology,
        sut_return_fields,
        observed_return_fields,
        passthrough_return_fields,
        sut_field_slice_lines,
        broad_exception_assert_count,
        exact_value_assert_count,
        relational_assert_count,
        presence_only_assert_count,
        mock_scope_external,
        mock_scope_infra,
        mock_scope_logic,
        pbt_empty_property_count,
        mock_verify_predicate_count,
        param_case_count: 0,
        test_has_boundary_inputs,
        weak_variant_only_asserts,
        expected_error_assert_count,
    }
}

fn expr_invokes_mock_callable(expr: &str, mock_callables: &BTreeSet<String>) -> bool {
    if mock_callables.is_empty() {
        return false;
    }
    let bytes = expr.as_bytes();
    for m in mock_callables {
        if m.is_empty() {
            continue;
        }
        let mut pos = 0usize;
        while let Some(rel) = expr[pos..].find(m.as_str()) {
            let start = pos + rel;
            let end = start + m.len();
            let before_ok = start == 0 || !is_ident_char(bytes[start - 1]);
            if before_ok {
                let after = &expr[end..];
                if after.starts_with('(') {
                    return true;
                }
                if let Some(rest) = after.strip_prefix('.') {
                    // Explicitly exclude Moq `.Object` wrappers passed into real SUT constructors
                    if !rest.starts_with("Object") && rest.contains('(') {
                        return true;
                    }
                }
            }
            pos = end;
        }
    }
    false
}

fn reads_setenv_key(expr: &str, setenv_keys: &BTreeSet<String>) -> bool {
    if setenv_keys.is_empty() {
        return false;
    }
    let is_env_read = expr.contains("os.environ")
        || expr.contains("os.getenv(")
        || expr.contains("process.env")
        || expr.contains("std::env::var(");
    if !is_env_read {
        return false;
    }
    setenv_keys.iter().any(|k| expr.contains(k.as_str()))
}

fn has_quoted_or_numeric_literal(s: &str) -> bool {
    !extract_quoted_strings(s).is_empty()
        || s.bytes().any(|b| b.is_ascii_digit())
        || s.contains("true")
        || s.contains("false")
        || s.contains("True")
        || s.contains("False")
        || s.contains("None")
        || s.contains("null")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dump::{StaticSignals, SutEntry};

    fn sut_entry(symbol: &str, code: &str) -> SutEntry {
        SutEntry {
            path: "src/sut.py".into(),
            symbol: symbol.into(),
            code: code.into(),
            line_span: [1, 1],
        }
    }

    fn taint_with(
        language: &str,
        code: &str,
        sut_symbol: &str,
        sut_code: &str,
        helpers: &[String],
    ) -> TaintSignals {
        let sut = vec![sut_entry(sut_symbol, sut_code)];
        let ss = StaticSignals {
            assertions: 1,
            mock_setups: 0,
            mock_verifies: 0,
            cannot_fail: false,
            rules: vec![],
        };
        compute_taint_signals(language, code, helpers, &sut, &[], None, &ss)
    }

    #[test]
    fn overwrite_clears_stale_sut_taint() {
        let code = "def test():
    res = sut()
    res = dummy
    assert res.total == 1
";
        let ts = taint_with("python", code, "sut", "def sut():
    return {\"total\": 1}\n", &[]);
        assert_eq!(ts.sut_ret_value_assert_count, 0, "{:?}", ts);
        assert!(ts.untouched_literal_assert_count >= 1, "{:?}", ts);
    }

    #[test]
    fn readonly_argument_is_not_marked_as_mutated() {
        let code = "def test():
    process(input_fixture)
    assert input_fixture.currency == \"USD\"\n";
        let sut = "def process(input_fixture):
    return input_fixture.currency
";
        let ts = taint_with("python", code, "process", sut, &[]);
        assert_eq!(ts.sut_stateful_observer_assert_count, 0, "{:?}", ts);
    }

    #[test]
    fn mutated_argument_is_marked_via_param_mapping() {
        let code = "def test():
    process(input_fixture)
    assert input_fixture.currency == \"USD\"\n";
        let sut = "def process(items):
    items.append(1)
    return items
";
        let ts = taint_with("python", code, "process", sut, &[]);
        assert!(ts.sut_stateful_observer_assert_count >= 1, "{:?}", ts);
    }

    #[test]
    fn empty_resolved_sut_does_not_mark_mutated_args() {
        let code = "def test():
    process(input_fixture)
    assert input_fixture.currency == \"USD\"\n";
        let callees = vec![sut_entry("process", "def process(items):\n    items.append(1)\n")];
        let ss = StaticSignals {
            assertions: 1,
            mock_setups: 0,
            mock_verifies: 0,
            cannot_fail: false,
            rules: vec![],
        };
        let ts = compute_taint_signals("python", code, &[], &[], &callees, None, &ss);
        assert_eq!(ts.sut_stateful_observer_assert_count, 0, "{:?}", ts);
    }

    #[test]
    fn if_condition_taint_propagates_to_literal_flag() {
        let py = "def test():
    if sut():
        ok = True
    assert ok == True
";
        let ts = taint_with("python", py, "sut", "def sut():\n    return 1\n", &[]);
        assert!(ts.sut_ret_value_assert_count >= 1, "{:?}", ts);
        assert_eq!(ts.untouched_literal_assert_count, 0, "{:?}", ts);

        let ts_code = "it('x', () => {
  if (sut()) { ok = true; }
  expect(ok).toBe(true);
});
";
        let tsr = taint_with("typescript", ts_code, "sut", "export function sut() { return 1; }", &[]);
        assert!(tsr.sut_ret_value_assert_count >= 1, "{:?}", tsr);

        let rs = "fn t() {\n    if sut() { ok = true; }\n    assert!(ok);\n}\n";
        let rsr = taint_with("rust", rs, "sut", "pub fn sut() -> bool { true }", &[]);
        assert!(rsr.sut_ret_value_assert_count >= 1, "{:?}", rsr);
    }

    #[test]
    fn assertion_specificity_tiers_keep_exact_zero_null_false_empty() {
        let code = "def test():
    assert x == 0
    assert x == None
    assert y == False
    assert s == \"\"
    assert x > 0
    assert x is not None
    assert len(x) > 0
";
        let ts = taint_with("python", code, "sut", "", &[]);
        assert_eq!(ts.exact_value_assert_count, 4, "{:?}", ts);
        assert_eq!(ts.relational_assert_count, 1, "{:?}", ts);
        assert_eq!(ts.presence_only_assert_count, 2, "{:?}", ts);
    }

    #[test]
    fn broad_exception_assertions_are_counted_per_language() {
        let py = "def test_a():
    with pytest.raises(Exception):
        sut()
    with pytest.raises(ValueError):
        sut()
    with pytest.raises(Exception, match='x'):
        sut()
";
        let py_sig = taint_with("python", py, "sut", "", &[]);
        assert_eq!(py_sig.broad_exception_assert_count, 1, "{:?}", py_sig);

        let ts = "it('a', () => { expect(() => sut()).toThrow(); expect(() => sut()).toThrow(Error); expect(() => sut()).toThrow('msg'); expect(() => sut()).not.toThrow(); });";
        let ts_sig = taint_with("typescript", ts, "sut", "", &[]);
        assert_eq!(ts_sig.broad_exception_assert_count, 2, "{:?}", ts_sig);

        let cs = "public void T() { Assert.Throws<Exception>(() => Sut()); Assert.Throws<ValueError>(() => Sut()); }";
        let cs_sig = taint_with("csharp", cs, "Sut", "", &[]);
        assert_eq!(cs_sig.broad_exception_assert_count, 1, "{:?}", cs_sig);

        let rs = "#[test]\n#[should_panic]\nfn a() { sut(); }\n#[test]\n#[should_panic(expected = \"bad\")]\nfn b() { sut(); }\n";
        let rs_sig = taint_with("rust", rs, "sut", "", &[]);
        assert_eq!(rs_sig.broad_exception_assert_count, 1, "{:?}", rs_sig);
    }

    #[test]
    fn mock_scope_classifies_external_infra_and_logic() {
        let code = "def test():
    patch(\"requests.get\")\n    patch(\"myproj.config.settings\")\n    patch(\"myproj.calc.compute\")
";
        let sut = vec![sut_entry("Calc.compute", "def compute():\n    return 1\n")];
        let ss = StaticSignals {
            assertions: 1,
            mock_setups: 3,
            mock_verifies: 0,
            cannot_fail: false,
            rules: vec![],
        };
        let ts = compute_taint_signals("python", code, &[], &sut, &[], None, &ss);
        assert_eq!(ts.mock_scope_external, 1, "{:?}", ts);
        assert_eq!(ts.mock_scope_infra, 1, "{:?}", ts);
        assert_eq!(ts.mock_scope_logic, 1, "{:?}", ts);
    }

    #[test]
    fn pbt_empty_property_count_detects_smoke_properties() {
        let ts = "it('empty', () => { fc.assert(fc.property(fc.integer(), (x) => { return x; })); }); it('ok', () => { fc.assert(fc.property(fc.integer(), (x) => { expect(x).toBe(x); })); });";
        let ts_sig = taint_with("typescript", ts, "sut", "", &[]);
        assert_eq!(ts_sig.pbt_empty_property_count, 1, "{:?}", ts_sig);

        let py = "@given(st.integers())\ndef test_p(x):\n    pass\n\n@given(st.integers())\ndef test_q(x):\n    assert x == x\n";
        let py_sig = taint_with("python", py, "sut", "", &[]);
        assert_eq!(py_sig.pbt_empty_property_count, 1, "{:?}", py_sig);

        let rs = "proptest! {\n    #[test]\n    fn empty(x in 0..10) { let _ = x; }\n    #[test]\n    fn ok(x in 0..10) { prop_assert!(x < 10); }\n}\n";
        let rs_sig = taint_with("rust", rs, "sut", "", &[]);
        assert_eq!(rs_sig.pbt_empty_property_count, 1, "{:?}", rs_sig);
    }

    #[test]
    fn compute_emits_field_slices_and_passthrough_fields() {
        let sut = "def make(total):\n    tax = total * 0.1\n    return {\"total\": total, \"tax\": tax}\n";
        let ts = taint_with("python", "def test():\n    res = make(1)\n    assert res.total == 1\n", "make", sut, &[]);
        assert_eq!(ts.passthrough_return_fields, vec!["total".to_string()], "{:?}", ts);
        assert_eq!(ts.sut_field_slice_lines.get("total"), Some(&vec![2]), "{:?}", ts);
        assert_eq!(ts.sut_field_slice_lines.get("tax"), Some(&vec![1, 2]), "{:?}", ts);
    }

    #[test]
    fn legacy_json_deserializes_new_taint_fields_defaulted() {
        let legacy = r#"{"mock_passthrough_assert_count":0,"mock_passthrough_ratio":0.0,"untouched_literal_assert_count":0,"sut_ret_value_assert_count":1,"sut_ret_smoke_assert_count":0,"mock_targets_resolved_sut":false,"mock_verify_only_oracle":false,"sut_return_arity_vs_asserted":0.0,"sut_branch_count":0,"test_distinct_sut_calls":1}"#;
        let ts: TaintSignals = serde_json::from_str(legacy).expect("legacy json");
        assert_eq!(ts.sut_ret_value_assert_count, 1);
        assert!(ts.passthrough_return_fields.is_empty());
        assert!(ts.sut_field_slice_lines.is_empty());
        assert_eq!(ts.exact_value_assert_count, 0);
        assert_eq!(ts.mock_scope_logic, 0);
        assert_eq!(ts.pbt_empty_property_count, 0);
    }
    #[test]
    fn empty_call_arg_id_does_not_poison_dotted_assertions() {
        let code = "def test():\n    process([1, 2])\n    assert other.value == 1\n";
        let sut = "def process(items):\n    items.append(1)\n    return items\n";
        let ts = taint_with("python", code, "process", sut, &[]);
        assert_eq!(ts.sut_stateful_observer_assert_count, 0, "{:?}", ts);
    }

    #[test]
    fn readonly_named_arg_not_marked_by_unrelated_local_mutation() {
        let code = "def test():\n    total = make()\n    process(total)\n    assert total.currency == \"USD\"\n";
        let sut = "def process(input_fixture):\n    total = input_fixture.currency\n    return total\n";
        let ts = taint_with("python", code, "process", sut, &[]);
        assert_eq!(ts.sut_stateful_observer_assert_count, 0, "{:?}", ts);

        let code2 = "def test():\n    input_fixture = []\n    process(input_fixture)\n    assert input_fixture.currency == \"USD\"\n";
        let sut2 = "def process(items):\n    input_fixture = items.copy()\n    input_fixture.append(1)\n    return input_fixture\n";
        let ts2 = taint_with("python", code2, "process", sut2, &[]);
        assert_eq!(ts2.sut_stateful_observer_assert_count, 0, "{:?}", ts2);
    }

    #[test]
    fn collect_mutated_idents_only_tracks_actual_mutations() {
        let muts = collect_mutated_idents(
            "python",
            "def process(total, data):\n    total = total + 1\n    data['x'] = total\n",
        );
        assert!(!muts.contains("total"), "{:?}", muts);
        assert!(muts.contains("data"), "{:?}", muts);

        let muts = collect_mutated_idents(
            "rust",
            "pub fn process(items: &mut Vec<i32>) {\n    let mut total = 0;\n    total = 1;\n    items.push(1);\n}\n",
        );
        assert!(muts.contains("items"), "{:?}", muts);
        assert!(!muts.contains("total"), "{:?}", muts);

        let muts = collect_mutated_idents(
            "csharp",
            "public void Process(ref Foo input, out Bar bar, int readonlyVal) {\n    input.X = 1;\n}\n",
        );
        assert!(muts.contains("input"), "{:?}", muts);
        assert!(muts.contains("bar"), "{:?}", muts);
        assert!(!muts.contains("readonlyVal"), "{:?}", muts);
    }

    #[test]
    fn assertion_tier_ignores_arrows_and_generics_and_null_checks_are_exact() {
        assert!(!has_relational_operator("const f = (x) => x"));
        assert!(!has_relational_operator("fn f() -> bool { true }"));
        assert!(!has_relational_operator("let x: Option<Vec<String>> = None;"));
        assert!(has_relational_operator("assert x > 5"));
        assert_eq!(classify_assertion_tier("assert_ne!(a, b)"), AssertionTier::Other);
        assert_eq!(classify_assertion_tier("expect(x).not.toBe(1)"), AssertionTier::Other);
        assert_eq!(classify_assertion_tier("assert x is None"), AssertionTier::Exact);
        assert_eq!(classify_assertion_tier("expect(x).toBeNull()"), AssertionTier::Exact);
        assert_eq!(classify_assertion_tier("Assert.Null(x);"), AssertionTier::Exact);
        assert_eq!(classify_assertion_tier("x.Should().BeNull();"), AssertionTier::Exact);
        assert_eq!(classify_assertion_tier("assert!(x.is_none());"), AssertionTier::Exact);
        assert_eq!(classify_assertion_tier("assert x is not None"), AssertionTier::Presence);
    }

    #[test]
    fn mock_verify_skip_happens_before_assertion_tier_classification() {
        let code = "it('t', () => { expect(mockFn).toHaveBeenCalledWith(1 === 1); });";
        let ts = taint_with("typescript", code, "sut", "", &[]);
        assert_eq!(ts.exact_value_assert_count, 0, "{:?}", ts);
        assert_eq!(ts.relational_assert_count, 0, "{:?}", ts);
    }

    #[test]
    fn classify_mock_target_skips_generic_stems_and_matches_token_boundaries() {
        let lib_sut = vec![SutEntry {
            path: "src/lib.rs".into(),
            symbol: "pathlib::Read".into(),
            code: "pub fn read() {}".into(),
            line_span: [1, 1],
        }];
        assert_eq!(
            classify_mock_target("pathlib.Path.read_text", &lib_sut, Some("lib")),
            Some(0)
        );
        let calc_sut = vec![sut_entry("Calc", "def Calc():\n    return 1\n")];
        assert_eq!(
            classify_mock_target("myproj.recalculate.reader", &calc_sut, None),
            None
        );
        assert_eq!(
            classify_mock_target("myproj.calc.compute", &calc_sut, None),
            Some(2)
        );
    }

    #[test]
    fn fast_check_comparison_predicates_are_not_empty() {
        let pred = "it('pred', () => { fc.assert(fc.property(fc.integer(), (x) => decode(encode(x)) === x)); });";
        let ts = taint_with("typescript", pred, "sut", "", &[]);
        assert_eq!(ts.pbt_empty_property_count, 0, "{:?}", ts);

        let async_pred = "it('pred', () => { fc.assert(fc.asyncProperty(fc.integer(), async (x) => x >= 0)); });";
        let ts = taint_with("typescript", async_pred, "sut", "", &[]);
        assert_eq!(ts.pbt_empty_property_count, 0, "{:?}", ts);

        let bang = "it('pred', () => { fc.assert(fc.property(fc.integer(), (x) => x !== 0)); });";
        let ts = taint_with("typescript", bang, "sut", "", &[]);
        assert_eq!(ts.pbt_empty_property_count, 0, "{:?}", ts);

        let empty = "it('empty', () => { fc.assert(fc.property(fc.integer(), (x) => { return x; })); });";
        let ts = taint_with("typescript", empty, "sut", "", &[]);
        assert_eq!(ts.pbt_empty_property_count, 1, "{:?}", ts);
    }

    #[test]
    fn join_logical_statements_skips_allman_brace_and_else_if_condition_is_correct() {
        let stmts = join_logical_statements("if (flag)\n{\n    run();\n}\n");
        assert!(!stmts.iter().any(|s| s.text == "{"), "{:?}", stmts);
        assert!(stmts.iter().any(|s| s.text == "if (flag)"), "{:?}", stmts);
        let hdr = parse_brace_control("} else if (x) {").expect("else-if header");
        assert!(matches!(hdr.kind, ControlKind::If));
        assert_eq!(hdr.cond, "x");
    }

    #[test]
    fn expr_calls_sut_and_taint_are_deterministic_across_symbol_order() {
        let test_code = "def test_multi():\n    runner = Runner(cfg).upgrade()\n    assert runner is not None\n    assert cfg.version == 2\n";
        let s1 = sut_entry("Runner", "class Runner:\n    def __init__(self, c):\n        c.version = 2\n");
        let s2 = sut_entry("upgrade", "def upgrade(self):\n    return self\n");
        let ss = StaticSignals {
            assertions: 2,
            mock_setups: 0,
            mock_verifies: 0,
            cannot_fail: false,
            rules: vec![],
        };
        let baseline = compute_taint_signals("python", test_code, &[], &[s1.clone(), s2.clone()], &[], None, &ss);
        let reversed = compute_taint_signals("python", test_code, &[], &[s2, s1], &[], None, &ss);
        for _ in 0..20 {
            let cur = compute_taint_signals("python", test_code, &[], &[sut_entry("Runner", "class Runner:\n    def __init__(self, c):\n        c.version = 2\n"), sut_entry("upgrade", "def upgrade(self):\n    return self\n")], &[], None, &ss);
            assert_eq!(cur.sut_ret_value_assert_count, baseline.sut_ret_value_assert_count);
            assert_eq!(cur.sut_stateful_observer_assert_count, baseline.sut_stateful_observer_assert_count);
            assert_eq!(cur.untouched_literal_assert_count, baseline.untouched_literal_assert_count);
            assert_eq!(cur.test_distinct_sut_calls, baseline.test_distinct_sut_calls);
        }
        assert_eq!(reversed.sut_ret_value_assert_count, baseline.sut_ret_value_assert_count);
        assert_eq!(reversed.sut_stateful_observer_assert_count, baseline.sut_stateful_observer_assert_count);
        assert_eq!(reversed.untouched_literal_assert_count, baseline.untouched_literal_assert_count);
        assert_eq!(reversed.test_distinct_sut_calls, baseline.test_distinct_sut_calls);
    }

    #[test]
    fn v32_legacy_json_defaults_new_fields() {
        let legacy = r#"{"mock_passthrough_assert_count":0,"mock_passthrough_ratio":0.0,"untouched_literal_assert_count":0,"sut_ret_value_assert_count":1,"sut_ret_smoke_assert_count":0,"mock_targets_resolved_sut":false,"mock_verify_only_oracle":false,"sut_return_arity_vs_asserted":0.0,"sut_branch_count":0,"test_distinct_sut_calls":1}"#;
        let ts: TaintSignals = serde_json::from_str(legacy).expect("legacy json");
        assert_eq!(ts.mock_verify_predicate_count, 0);
        assert_eq!(ts.param_case_count, 0);
        assert!(!ts.test_has_boundary_inputs);
        assert_eq!(ts.weak_variant_only_asserts, 0);
        assert_eq!(ts.expected_error_assert_count, 0);
    }

    #[test]
    fn cs_fluent_value_verbs_credit_exact_and_observed_fields() {
        let code = r#"
public void Test() {
    var order = sut.Build(5);
    order.Total.Should().Be(42);
    order.Items.Should().HaveCount(3);
    order.Name.Should().StartWith("Ord");
    order.Tag.Should().EndWith("ok");
    order.Score.Should().BeGreaterThan(10);
    order.Ratio.Should().BeApproximately(0.5, 0.01);
    order.Should().BeEquivalentTo(expected);
}
"#;
        let ts = taint_with("csharp", code, "Build", "public Order Build(int n) { return new Order(); }", &[]);
        assert_eq!(ts.exact_value_assert_count, 7, "{:?}", ts);
        assert_eq!(ts.sut_ret_value_assert_count, 7, "{:?}", ts);
        assert_eq!(ts.sut_ret_smoke_assert_count, 0, "{:?}", ts);
        assert!(ts.observed_return_fields.contains(&"Total".to_string()), "{:?}", ts.observed_return_fields);
        assert!(ts.observed_return_fields.contains(&"Items".to_string()), "{:?}", ts.observed_return_fields);
    }

    #[test]
    fn cs_shouldly_verbs_distinguish_value_from_existence() {
        let code = r#"
public void Test() {
    var res = sut.Compute(2);
    res.ShouldBe(10);
    res.Items.ShouldContain("a");
    res.ShouldNotBeNull();
}
"#;
        let ts = taint_with("csharp", code, "Compute", "public Res Compute(int x) { return new Res(); }", &[]);
        assert_eq!(ts.exact_value_assert_count, 2, "{:?}", ts);
        assert_eq!(ts.presence_only_assert_count, 1, "{:?}", ts);
        assert_eq!(ts.sut_ret_value_assert_count, 2, "{:?}", ts);
        assert_eq!(ts.sut_ret_smoke_assert_count, 1, "{:?}", ts);
    }

    #[test]
    fn cs_fluent_existence_and_untainted_bool_flags_are_presence_only() {
        let code = r#"
public void Test() {
    var res = sut.Compute(2);
    res.Should().NotBeNull();
    res.Should().BeNull();
    res.Should().BeOfType<Order>();
    res.Should().BeAssignableTo<IOrder>();
    localFlag.Should().BeTrue();
    otherFlag.Should().BeFalse();
}
"#;
        let ts = taint_with("csharp", code, "Compute", "public object Compute(int x) { return null; }", &[]);
        assert_eq!(ts.exact_value_assert_count, 0, "{:?}", ts);
        assert_eq!(ts.presence_only_assert_count, 6, "{:?}", ts);
        assert_eq!(ts.sut_ret_smoke_assert_count, 4, "{:?}", ts);
        assert_eq!(ts.sut_ret_value_assert_count, 0, "{:?}", ts);

        // Tainted bool flag is credited as exact value assertion
        let code2 = "public void Test() {\n    var ok = sut.IsValid();\n    ok.Should().BeTrue();\n}";
        let ts2 = taint_with("csharp", code2, "IsValid", "public bool IsValid() { return true; }", &[]);
        assert_eq!(ts2.exact_value_assert_count, 1, "{:?}", ts2);
        assert_eq!(ts2.sut_ret_value_assert_count, 1, "{:?}", ts2);
    }

    #[test]
    fn cs_fluent_throw_with_detail_vs_bare_throw() {
        let code = r#"
public void Test() {
    Action act = () => sut.Parse("bad");
    act.Should().Throw<FormatException>().WithMessage("*invalid*");
    act.Should().ThrowAsync<ArgumentException>().WithParameterName("raw");
    act.Should().Throw<InvalidOperationException>();
}
"#;
        let ts = taint_with("csharp", code, "Parse", "public void Parse(string s) {}", &[]);
        assert_eq!(ts.expected_error_assert_count, 2, "{:?}", ts);
        assert_eq!(ts.exact_value_assert_count, 2, "{:?}", ts);
        assert_eq!(ts.presence_only_assert_count, 1, "{:?}", ts);
    }

    #[test]
    fn cs_moq_predicate_vs_wildcard_verify() {
        let pred_code = r#"
public void Test() {
    sut.Submit(order);
    _repo.Verify(r => r.Save(It.Is<Order>(o => o.Total == 42 && o.Currency == "USD")), Times.Once);
}
"#;
        let ts_pred = taint_with("csharp", pred_code, "Submit", "public void Submit(Order o) {}", &[]);
        assert_eq!(ts_pred.mock_verify_predicate_count, 1, "{:?}", ts_pred);
        assert_eq!(ts_pred.exact_value_assert_count, 1, "{:?}", ts_pred);
        assert_eq!(ts_pred.sut_ret_value_assert_count, 1, "{:?}", ts_pred);
        assert_eq!(ts_pred.wildcard_mock_verify_count, 0, "{:?}", ts_pred);
        assert!(ts_pred.observed_return_fields.contains(&"Total".to_string()), "{:?}", ts_pred.observed_return_fields);
        assert!(ts_pred.observed_return_fields.contains(&"Currency".to_string()), "{:?}", ts_pred.observed_return_fields);

        let wild_code = r#"
public void Test() {
    sut.Submit(order);
    _repo.Verify(r => r.Save(It.IsAny<Order>()), Times.Once);
}
"#;
        let ts_wild = taint_with("csharp", wild_code, "Submit", "public void Submit(Order o) {}", &[]);
        assert_eq!(ts_wild.mock_verify_predicate_count, 0, "{:?}", ts_wild);
        assert_eq!(ts_wild.wildcard_mock_verify_count, 1, "{:?}", ts_wild);
        assert_eq!(ts_wild.presence_only_assert_count, 1, "{:?}", ts_wild);
        assert_eq!(ts_wild.exact_value_assert_count, 0, "{:?}", ts_wild);
    }

    #[test]
    fn cs_nsubstitute_predicate_vs_wildcard_received() {
        let pred_code = r#"
public void Test() {
    sut.Place(order);
    _repo.Received(1).Save(Arg.Is<Order>(o => o.Status == "Paid"));
}
"#;
        let ts_pred = taint_with("csharp", pred_code, "Place", "public void Place(Order o) {}", &[]);
        assert_eq!(ts_pred.mock_verify_predicate_count, 1, "{:?}", ts_pred);
        assert_eq!(ts_pred.exact_value_assert_count, 1, "{:?}", ts_pred);
        assert_eq!(ts_pred.wildcard_mock_verify_count, 0, "{:?}", ts_pred);
        assert!(ts_pred.observed_return_fields.contains(&"Status".to_string()), "{:?}", ts_pred.observed_return_fields);

        let wild_code = r#"
public void Test() {
    sut.Place(order);
    _repo.Received(1).Save(Arg.Any<Order>());
}
"#;
        let ts_wild = taint_with("csharp", wild_code, "Place", "public void Place(Order o) {}", &[]);
        assert_eq!(ts_wild.mock_verify_predicate_count, 0, "{:?}", ts_wild);
        assert_eq!(ts_wild.wildcard_mock_verify_count, 1, "{:?}", ts_wild);
        assert_eq!(ts_wild.presence_only_assert_count, 1, "{:?}", ts_wild);
        assert_eq!(ts_wild.exact_value_assert_count, 0, "{:?}", ts_wild);
    }

    #[test]
    fn cs_reactive_property_changed_and_monitor_events_propagate_state_taint() {
        let code = r#"
public void Test() {
    var events = new List<string>();
    _vm.PropertyChanged += (_, e) => events.Add(e.PropertyName);
    _vm.SelectTab(2);
    events.Should().Contain("ActiveTab");
    _vm.ActiveTab.Should().Be(2);
}
"#;
        let ts = taint_with("csharp", code, "SelectTab", "public void SelectTab(int idx) { ActiveTab = idx; }", &[]);
        assert!(ts.sut_stateful_observer_assert_count >= 2, "{:?}", ts);

        let code2 = r#"
public void Test() {
    using var monitored = _vm.Monitor();
    _vm.SelectTab(2);
    monitored.Should().RaisePropertyChangeFor(x => x.ActiveTab);
}
"#;
        let ts2 = taint_with("csharp", code2, "SelectTab", "public void SelectTab(int idx) { ActiveTab = idx; }", &[]);
        assert!(ts2.sut_stateful_observer_assert_count >= 1, "{:?}", ts2);
    }

    #[test]
    fn rust_weak_variant_only_asserts_are_not_exact() {
        let code = r#"
fn test_weak() {
    let res = parse(input);
    assert!(res.is_ok());
    assert!(res.is_some());
    assert!(res.is_err());
    assert!(res.is_none());
    assert!(matches!(res, Ok(_)));
    assert!(matches!(res, Some(_) | Err(_)));
    assert!(matches!(res, Ok(..)));
    assert!(matches!(res, MyStruct { .. }));
}
"#;
        let ts = taint_with("rust", code, "parse", "pub fn parse(s: &str) -> Result<i32, E> { Ok(1) }", &[]);
        assert_eq!(ts.weak_variant_only_asserts, 8, "{:?}", ts);
        assert_eq!(ts.presence_only_assert_count, 8, "{:?}", ts);
        assert_eq!(ts.exact_value_assert_count, 0, "{:?}", ts);
        assert_eq!(ts.sut_ret_smoke_assert_count, 8, "{:?}", ts);
        assert_eq!(ts.sut_ret_value_assert_count, 0, "{:?}", ts);
    }

    #[test]
    fn rust_matches_with_value_or_guard_is_exact() {
        let code = r#"
fn test_strong() {
    let res = parse(input);
    assert!(matches!(res, Ok(42)));
    assert!(matches!(res, Ok(v) if v.total == 42));
    assert_eq!(res.unwrap(), 42);
    assert_ne!(res.unwrap(), 0);
}
"#;
        let ts = taint_with("rust", code, "parse", "pub fn parse(s: &str) -> Result<Order, E> { Ok(o) }", &[]);
        assert_eq!(ts.weak_variant_only_asserts, 0, "{:?}", ts);
        assert_eq!(ts.exact_value_assert_count, 4, "{:?}", ts);
        assert_eq!(ts.sut_ret_value_assert_count, 4, "{:?}", ts);
    }

    #[test]
    fn rust_let_ok_destructure_propagates_sut_taint() {
        let code = r#"
fn test_let_ok() {
    let res = parse(input);
    let Ok(val) = res;
    assert_eq!(val.total, 42);
}
"#;
        let ts = taint_with("rust", code, "parse", "pub fn parse(s: &str) -> Result<Order, E> { Ok(o) }", &[]);
        assert_eq!(ts.exact_value_assert_count, 1, "{:?}", ts);
        assert_eq!(ts.sut_ret_value_assert_count, 1, "{:?}", ts);
        assert!(ts.observed_return_fields.contains(&"total".to_string()), "{:?}", ts.observed_return_fields);
    }

    #[test]
    fn rust_mut_arg_and_mut_self_propagate_state_taint() {
        let code = r#"
fn test_mut() {
    let mut buf = Vec::new();
    fill(&mut buf);
    assert_eq!(buf.len(), 3);
    sut.apply(1);
    assert_eq!(sut.state(), Ready);
}
"#;
        let ts = taint_with("rust", code, "fill", "pub fn fill(b: &mut Vec<i32>) { b.push(1); }", &[]);
        assert!(ts.sut_stateful_observer_assert_count >= 1, "{:?}", ts);
        assert!(ts.observed_return_fields.contains(&"len".to_string()), "{:?}", ts.observed_return_fields);

        let code_self = r#"
fn test_self() {
    sut.advance(2);
    assert_eq!(sut.state(), 2);
}
"#;
        let ts_self = taint_with("rust", code_self, "advance", "pub fn advance(&mut self, n: i32) {}", &[]);
        assert_eq!(ts_self.sut_stateful_observer_assert_count, 1, "{:?}", ts_self);
        assert!(ts_self.observed_return_fields.contains(&"state".to_string()), "{:?}", ts_self.observed_return_fields);
    }

    #[test]
    fn rust_snapshots_proptest_and_should_panic_distinction() {
        let snap = r#"
fn test_snaps() {
    let out = render(item);
    insta::assert_snapshot!(out);
    assert_json_snapshot!(out);
    prop_assert_eq!(out, expected);
}
"#;
        let ts = taint_with("rust", snap, "render", "pub fn render(i: Item) -> String { String::new() }", &[]);
        assert_eq!(ts.exact_value_assert_count, 3, "{:?}", ts);
        assert_eq!(ts.sut_ret_value_assert_count, 3, "{:?}", ts);

        let sp_exp = "#[test]\n#[should_panic(expected = \"overflow\")]\nfn t() { calc(999); }";
        let ts_exp = taint_with("rust", sp_exp, "calc", "pub fn calc(x: i32) { panic!(\"overflow\"); }", &[]);
        assert_eq!(ts_exp.expected_error_assert_count, 1, "{:?}", ts_exp);
        assert_eq!(ts_exp.exact_value_assert_count, 1, "{:?}", ts_exp);
        assert_eq!(ts_exp.broad_exception_assert_count, 0, "{:?}", ts_exp);
        assert_eq!(ts_exp.sut_ret_smoke_assert_count, 0, "{:?}", ts_exp);

        let sp_bare = "#[test]\n#[should_panic]\nfn t() { calc(999); }";
        let ts_bare = taint_with("rust", sp_bare, "calc", "pub fn calc(x: i32) { panic!(\"overflow\"); }", &[]);
        assert_eq!(ts_bare.expected_error_assert_count, 0, "{:?}", ts_bare);
        assert_eq!(ts_bare.broad_exception_assert_count, 1, "{:?}", ts_bare);
        assert_eq!(ts_bare.presence_only_assert_count, 1, "{:?}", ts_bare);
        assert_eq!(ts_bare.sut_ret_smoke_assert_count, 1, "{:?}", ts_bare);
    }

    #[test]
    fn python_or_in_string_literal_is_not_guarded_assert() {
        let benign = r#"
def test_fn():
    text = render()
    assert "::warning::payment or credit error" in text
    assert "::error::payment or credit error" not in text
"#;
        let ts_ok = taint_with("python", benign, "render", "def render(): return 'ok'", &[]);
        assert_eq!(ts_ok.guarded_or_unawaited_assert_count, 0, "{:?}", ts_ok);

        let disj = r#"
def test_fn():
    val = render()
    assert val == "a" or val == "b"
"#;
        let ts_or = taint_with("python", disj, "render", "def render(): return 'a'", &[]);
        assert_eq!(ts_or.guarded_or_unawaited_assert_count, 1, "{:?}", ts_or);
    }
}
