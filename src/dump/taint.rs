#![warn(clippy::all)]

use super::{fields, StaticSignals, SutEntry};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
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

fn push_logical_stmt(stmts: &mut Vec<String>, raw: &str) {
    let cleaned = raw.trim().trim_end_matches(';').trim();
    if cleaned.is_empty() {
        return;
    }
    if let Some(inner) = split_inline_callback_body(cleaned) {
        for part in inner {
            stmts.push(part);
        }
    } else {
        stmts.push(cleaned.to_string());
    }
}

fn join_logical_statements(src: &str) -> Vec<String> {
    let mut stmts = Vec::new();
    let mut buf = String::new();
    let mut depth = 0i32;
    let raw_lines: Vec<&str> = src.lines().collect();
    for (idx, line) in raw_lines.iter().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        // Skip bare decorator/attribute lines
        if t.starts_with('@') || t.starts_with("#[") {
            continue;
        }
        // Unwrap TS/JS callback headers (`it("test_fn", async () => {`, `beforeEach(() => {`)
        // so inner statements are tracked individually rather than joined at paren depth=1.
        if buf.is_empty()
            && t.ends_with('{')
            && (t.contains("=> {") || t.contains("=>{") || t.starts_with("beforeEach(") || t.starts_with("beforeAll("))
        {
            depth = 0;
            continue;
        }
        if buf.is_empty() && matches!(t, "}" | "})" | "});") {
            depth = 0;
            continue;
        }
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(t);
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
        // Keep buffering multi-line `x =\n  sut().chain();` assignments and fluent `.method()` chains
        let next_starts_dot = raw_lines[idx + 1..]
            .iter()
            .map(|l| l.trim())
            .find(|l| !l.is_empty())
            .map(|l| l.starts_with('.'))
            .unwrap_or(false);
        let ends_eq = t.ends_with('=') && !t.ends_with("==") && !t.ends_with("!=") && !t.ends_with("<=") && !t.ends_with(">=");
        if depth <= 0 && !ends_eq && !next_starts_dot {
            depth = 0;
            push_logical_stmt(&mut stmts, &buf);
            buf.clear();
        }
    }
    if !buf.trim().is_empty() {
        push_logical_stmt(&mut stmts, &buf);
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
        && (s.contains("Ok(_)") || s.contains("Err(_)") || s.contains("Some(_)") || s.contains("{ .. }"));
    [
        "is not None",
        "is None",
        "isinstance(",
        ".is_ok()",
        ".is_some()",
        ".is_none()",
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
        ".BeOfType<",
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
                || s.contains(".Verify(")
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

fn sut_symbol_names(resolved_sut: &[SutEntry], callees: &[SutEntry]) -> (HashSet<String>, HashSet<String>) {
    let mut call_names = HashSet::new();
    let mut full_names = HashSet::new();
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
                    || arg.contains("Arg.Is<")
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

fn expr_calls_sut(expr: &str, sut_names: &HashSet<String>) -> Option<String> {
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
        let call_pat = format!("{short}(");
        let generic_pat = format!("{short}<");
        if let Some(pos) = expr.find(&call_pat) {
            let before_ok = pos == 0 || !is_ident_char(expr.as_bytes()[pos - 1]);
            if before_ok {
                return Some(short.to_string());
            }
        }
        if let Some(pos) = expr.find(&generic_pat) {
            let before_ok = pos == 0 || !is_ident_char(expr.as_bytes()[pos - 1]);
            if before_ok {
                return Some(short.to_string());
            }
        }
    }
    None
}

fn extract_call_arg_idents(expr: &str, fn_short: &str) -> Vec<String> {
    let marker = format!("{fn_short}(");
    let Some(arg_str) = extract_call_arg(expr, &marker) else {
        return Vec::new();
    };
    extract_identifiers(&arg_str)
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
    let mut fields: HashSet<String> = HashSet::new();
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

fn collect_asserted_sut_fields(stmt: &str, sut_ret_vars: &HashSet<String>, out: &mut HashSet<String>) {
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

fn is_boolean_implication_assertion(language: &str, node: tree_sitter::Node<'_>, src: &str) -> bool {
    if !is_phantom_assert_node(language, node, src) {
        return false;
    }
    let t = ntext(node, src);
    match language {
        "python" => node.kind() == "assert_statement" && t.contains(" or "),
        "csharp" => t.starts_with("Assert.True(") && t.contains("||"),
        "typescript" => t.starts_with("expect(") && t.contains("||") && t.contains(".toBe(true)"),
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
    let mut found: HashMap<(usize, usize), String> = HashMap::new();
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

fn delegated_helper_call_args(stmt: &str, sut_names: &HashSet<String>) -> Vec<String> {
    let sut_short_names: HashSet<&str> = sut_names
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
                if is_delegated_helper_name(name) && !framework_receiver && !is_mock_verify && !is_sut_call {
                    out.push(extract_balanced_args(stmt, i));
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

fn is_discarded_async_stmt(language: &str, stmt: &str, test_code: &str, sut_names: &HashSet<String>) -> bool {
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

    let mut env: HashMap<String, u8> = HashMap::new();
    let mut mock_callables: HashSet<String> = HashSet::new();
    let mut mock_configured_vals: HashSet<String> = HashSet::new();
    let mut setenv_keys: HashSet<String> = HashSet::new();
    let mut mock_targets_resolved_sut = false;
    let mut distinct_sut_calls: HashSet<String> = HashSet::new();

    let mut mock_passthrough_assert_count = 0usize;
    let mut untouched_literal_assert_count = 0usize;
    let mut sut_ret_value_assert_count = 0usize;
    let mut sut_ret_smoke_assert_count = 0usize;
    let mut total_asserts = 0usize;
    let mut asserted_fields: HashSet<String> = HashSet::new();
    let mut wildcard_mock_verify_count = 0usize;
    let mut sut_stateful_observer_assert_count = 0usize;
    let mut delegated_helper_assert_count = 0usize;
    let mut read_mock_verify_count = 0usize;
    let mut discarded_async_count = 0usize;

    let all_stmts: Vec<String> = inlined_helpers
        .iter()
        .flat_map(|h| join_logical_statements(h))
        .chain(join_logical_statements(test_code))
        .collect();

    for stmt in &all_stmts {
        if is_discarded_async_stmt(language, stmt, test_code, &sut_names) {
            discarded_async_count += 1;
        }
        read_mock_verify_count += count_read_mock_verifies(language, stmt);
        let mut delegated_matched = false;
        if !is_assertion_stmt(language, stmt) && split_assignment(stmt).is_none() {
            for args in delegated_helper_call_args(stmt, &sut_names) {
                let tainted = expr_calls_sut(&args, &sut_names).is_some()
                    || extract_identifiers(&args)
                        .iter()
                        .any(|id| env.get(id).is_some_and(|f| (f & TAINT_SUT_RET) != 0));
                if tainted || count_top_level_args(&args) >= 2 {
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
            if let Some((vars, rhs)) = split_assignment(stmt) {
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
                    for arg_id in extract_call_arg_idents(&rhs, &sut_fn) {
                        *env.entry(arg_id).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
                    }
                    if let Some(recv) = receiver_before_call(&rhs, &sut_fn) {
                        *env.entry(recv).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
                    }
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
                let assigns_mock = is_mock_setup_expr(&rhs);
                for v in vars {
                    let clean = v.rsplit('.').next().unwrap_or(&v).to_string();
                    if assigns_mock && !clean.is_empty() && !matches!(clean.as_str(), "return_value" | "side_effect") {
                        mock_callables.insert(clean.clone());
                    }
                    if taint != 0 {
                        env.insert(clean, taint);
                    }
                }
            } else if let Some(sut_fn) = expr_calls_sut(stmt, &sut_names) {
                // Bare call statement to SUT
                distinct_sut_calls.insert(format!("{sut_fn}:{}", stmt.len()));
                for arg_id in extract_call_arg_idents(stmt, &sut_fn) {
                    *env.entry(arg_id).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
                }
                if let Some(recv) = receiver_before_call(stmt, &sut_fn) {
                    *env.entry(recv).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
                }
            }
            continue;
        }

        // 5. Assertion classification
        total_asserts += 1;
        wildcard_mock_verify_count += wildcard_verify_hits(language, stmt);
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
        if env.iter().any(|(v, &f)| (f & TAINT_SUT_MUTATED_ARG) != 0 && contains_member_access(stmt, v))
            && !is_smoke_assertion(stmt)
            && !is_mock_verify_stmt(stmt)
        {
            sut_stateful_observer_assert_count += 1;
        }
        let mut taint = 0u8;
        let mut inline_sut_call = false;
        if let Some(sut_fn) = expr_calls_sut(stmt, &sut_names) {
            taint |= TAINT_SUT_RET;
            inline_sut_call = true;
            distinct_sut_calls.insert(format!("{sut_fn}:{}", stmt.len()));
            for arg_id in extract_call_arg_idents(stmt, &sut_fn) {
                *env.entry(arg_id).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
            }
            if let Some(recv) = receiver_before_call(stmt, &sut_fn) {
                *env.entry(recv).or_insert(0) |= TAINT_SUT_MUTATED_ARG;
            }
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
            let sut_vars: HashSet<String> = env
                .iter()
                .filter(|(_, &f)| (f & TAINT_SUT_RET) != 0)
                .map(|(k, _)| k.clone())
                .collect();
            collect_asserted_sut_fields(stmt, &sut_vars, &mut asserted_fields);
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
    let sut_code: String = resolved_sut
        .iter()
        .map(|s| s.code.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let sut_return_fields: Vec<String> = fields::extract_sut_return_fields(language, &sut_code)
        .into_iter()
        .collect();
    let observed_vars = fields::identify_sut_ret_vars(language, test_code, &fields::sut_short_symbols(resolved_sut));
    let observed_return_fields =
        fields::extract_observed_ret_fields(language, test_code, inlined_helpers, &observed_vars)
            .into_iter()
            .collect();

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
    }
}

fn expr_invokes_mock_callable(expr: &str, mock_callables: &HashSet<String>) -> bool {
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

fn reads_setenv_key(expr: &str, setenv_keys: &HashSet<String>) -> bool {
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
