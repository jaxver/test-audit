#![warn(clippy::all)]

use super::{StaticSignals, SutEntry};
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

pub(super) fn compute_taint_signals(
    language: &str,
    test_code: &str,
    inlined_helpers: &[String],
    resolved_sut: &[SutEntry],
    resolved_sut_callees: &[SutEntry],
    sut_file_path: Option<&str>,
    static_signals: &StaticSignals,
) -> TaintSignals {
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

    let all_stmts: Vec<String> = inlined_helpers
        .iter()
        .flat_map(|h| join_logical_statements(h))
        .chain(join_logical_statements(test_code))
        .collect();

    for stmt in &all_stmts {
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
    let mock_passthrough_ratio = round4(mock_passthrough_assert_count as f64 / total_asserts.max(1) as f64);
    let mock_verify_only_oracle = static_signals.mock_verifies >= 1 && sut_ret_value_assert_count == 0;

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
