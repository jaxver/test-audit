#![warn(clippy::all)]

use super::SutEntry;
use std::collections::{BTreeSet, HashSet};
use tree_sitter::{Node, Parser, Tree};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lang {
    Python,
    CSharp,
    Rust,
    TypeScript,
}

fn lang_of(language: &str) -> Option<Lang> {
    match language.to_ascii_lowercase().as_str() {
        "python" | "py" => Some(Lang::Python),
        "csharp" | "c_sharp" | "cs" => Some(Lang::CSharp),
        "rust" | "rs" => Some(Lang::Rust),
        "typescript" | "ts" | "tsx" | "javascript" | "js" | "jsx" => Some(Lang::TypeScript),
        _ => None,
    }
}

fn parse_for(language: &str, lang: Lang, src: &str) -> Option<Tree> {
    let mut parser = Parser::new();
    match lang {
        Lang::Python => {
            parser.set_language(&tree_sitter_python::LANGUAGE.into()).ok()?;
        }
        Lang::CSharp => {
            parser.set_language(&tree_sitter_c_sharp::LANGUAGE.into()).ok()?;
        }
        Lang::Rust => {
            parser.set_language(&tree_sitter_rust::LANGUAGE.into()).ok()?;
        }
        Lang::TypeScript => {
            let l = language.to_ascii_lowercase();
            if l.ends_with("tsx") || l.ends_with("jsx") {
                parser.set_language(&tree_sitter_typescript::LANGUAGE_TSX.into()).ok()?;
            } else {
                parser.set_language(&tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()).ok()?;
            }
        }
    }
    parser.parse(src, None)
}

fn text<'a>(node: Node, src: &'a str) -> &'a str {
    &src[node.byte_range()]
}

fn named_vec<'t>(node: Node<'t>) -> Vec<Node<'t>> {
    let mut cursor = node.walk();
    node.named_children(&mut cursor).collect()
}

fn walk<'t>(node: Node<'t>, f: &mut impl FnMut(Node<'t>)) {
    f(node);
    for child in named_vec(node) {
        walk(child, f);
    }
}

fn unquote(raw: &str) -> String {
    let t = raw.trim();
    if t.len() >= 2 {
        let b = t.as_bytes();
        if (b[0] == b'"' && b[t.len() - 1] == b'"')
            || (b[0] == b'\'' && b[t.len() - 1] == b'\'')
            || (b[0] == b'`' && b[t.len() - 1] == b'`')
        {
            return t[1..t.len() - 1].to_string();
        }
    }
    t.to_string()
}

fn key_name(raw: &str) -> Option<String> {
    let s = unquote(raw);
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.len() > 64 || trimmed.chars().any(|c| c.is_whitespace()) {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

/// Short symbol names from resolved SUT entries, used to recognize SUT calls.
pub fn sut_short_symbols(resolved_sut: &[SutEntry]) -> HashSet<String> {
    let mut out = HashSet::new();
    for entry in resolved_sut {
        let short = entry
            .symbol
            .rsplit('.')
            .next()
            .unwrap_or(&entry.symbol)
            .rsplit("::")
            .next()
            .unwrap_or(&entry.symbol);
        let short = short.trim();
        if short.len() >= 2 {
            out.insert(short.to_string());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// SUT return-field projection
// ---------------------------------------------------------------------------

/// Extract populated return field/key names from a SUT snippet along non-error
/// return paths. Covers Python, C#, TypeScript/TSX, and Rust.
pub fn extract_sut_return_fields(language: &str, sut_code: &str) -> BTreeSet<String> {
    let Some(lang) = lang_of(language) else { return BTreeSet::new() };
    let Some(tree) = parse_for(language, lang, sut_code) else { return BTreeSet::new() };
    let root = tree.root_node();
    let mut out = BTreeSet::new();
    let mut classes: HashSet<String> = HashSet::new();
    if lang == Lang::Python {
        walk(root, &mut |n| {
            if n.kind() == "class_definition" {
                if let Some(name) = n.child_by_field_name("name") {
                    classes.insert(text(name, sut_code).trim().to_string());
                }
            }
        });
    }
    walk(root, &mut |n| match lang {
        Lang::Python => {
            if n.kind() == "return_statement" {
                for child in named_vec(n) {
                    collect_python_value(child, sut_code, &classes, &mut out);
                }
            }
        }
        Lang::Rust => match n.kind() {
            "return_expression" => {
                if let Some(expr) = n.named_child(0) {
                    collect_rust_value(expr, sut_code, &mut out);
                }
            }
            "block" => {
                let count = n.named_child_count();
                if count > 0 {
                    if let Some(last) = n.named_child((count - 1) as u32) {
                        if matches!(
                            last.kind(),
                            "struct_expression" | "call_expression" | "parenthesized_expression" | "if_expression" | "match_expression"
                        ) {
                            collect_rust_value(last, sut_code, &mut out);
                        }
                    }
                }
            }
            _ => {}
        },
        Lang::TypeScript => match n.kind() {
            "return_statement" => {
                if let Some(expr) = n.named_child(0) {
                    collect_ts_value(expr, sut_code, &mut out);
                }
            }
            "arrow_function" => {
                if let Some(body) = n.child_by_field_name("body") {
                    if body.kind() != "statement_block" {
                        collect_ts_value(body, sut_code, &mut out);
                    }
                }
            }
            _ => {}
        },
        Lang::CSharp => match n.kind() {
            "return_statement" => {
                if let Some(expr) = n.named_child(0) {
                    collect_cs_value(expr, sut_code, &mut out);
                }
            }
            "arrow_expression_clause" => {
                if let Some(expr) = n.named_child(0) {
                    collect_cs_value(expr, sut_code, &mut out);
                }
            }
            _ => {}
        },
    });
    out
}

fn collect_python_value(node: Node, src: &str, classes: &HashSet<String>, out: &mut BTreeSet<String>) {
    match node.kind() {
        "dictionary" => {
            for child in named_vec(node) {
                if child.kind() == "pair" {
                    if let Some(key) = child.named_child(0) {
                        if matches!(key.kind(), "string" | "identifier") {
                            if let Some(k) = key_name(text(key, src)) {
                                out.insert(k);
                            }
                        }
                    }
                }
            }
        }
        "call" => {
            let fname = node.child_by_field_name("function").map(|f| text(f, src).trim()).unwrap_or("");
            let base = fname.rsplit('.').next().unwrap_or(fname);
            let looks_ctor = base == "dict"
                || classes.contains(base)
                || base.chars().next().is_some_and(|c| c.is_ascii_uppercase());
            if looks_ctor {
                for child in named_vec(node) {
                    if child.kind() == "argument_list" {
                        for arg in named_vec(child) {
                            if arg.kind() == "keyword_argument" {
                                if let Some(name) = arg.child_by_field_name("name").or_else(|| arg.named_child(0)) {
                                    if let Some(k) = key_name(text(name, src)) {
                                        out.insert(k);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        "parenthesized_expression" => {
            if let Some(inner) = node.named_child(0) {
                collect_python_value(inner, src, classes, out);
            }
        }
        "conditional_expression" | "tuple" | "list" => {
            for child in named_vec(node) {
                collect_python_value(child, src, classes, out);
            }
        }
        _ => {}
    }
}

fn collect_rust_value(node: Node, src: &str, out: &mut BTreeSet<String>) {
    match node.kind() {
        "struct_expression" => collect_rust_struct_fields(node, src, out),
        "call_expression" => {
            let Some(func) = node.child_by_field_name("function") else { return };
            let func = if func.kind() == "generic_function" {
                func.child_by_field_name("function").unwrap_or(func)
            } else {
                func
            };
            let fname = text(func, src).trim();
            let base = fname.rsplit("::").next().unwrap_or(fname).rsplit('.').next().unwrap_or(fname);
            match base {
                "Ok" | "Some" => {
                    if let Some(args) = node.child_by_field_name("arguments") {
                        if let Some(first) = args.named_child(0) {
                            collect_rust_value(first, src, out);
                        }
                    }
                }
                "Err" | "None" | "panic" | "todo" | "unreachable" => {}
                _ => {}
            }
        }
        "parenthesized_expression" => {
            if let Some(inner) = node.named_child(0) {
                collect_rust_value(inner, src, out);
            }
        }
        "if_expression" | "match_expression" | "match_arm" | "block" | "else_clause" => {
            for child in named_vec(node) {
                collect_rust_value(child, src, out);
            }
        }
        _ => {}
    }
}

fn collect_rust_struct_fields(node: Node, src: &str, out: &mut BTreeSet<String>) {
    for child in named_vec(node) {
        if child.kind() != "field_initializer_list" {
            continue;
        }
        for field in named_vec(child) {
            match field.kind() {
                "field_initializer" => {
                    let name_node = field
                        .child_by_field_name("field")
                        .or_else(|| field.child_by_field_name("name"))
                        .or_else(|| field.named_child(0));
                    if let Some(name) = name_node {
                        if let Some(k) = key_name(text(name, src)) {
                            out.insert(k);
                        }
                    }
                }
                "shorthand_field_initializer" | "shorthand_field_identifier" | "field_identifier" => {
                    let name_node = field.named_child(0).unwrap_or(field);
                    if let Some(k) = key_name(text(name_node, src)) {
                        out.insert(k);
                    }
                }
                _ => {}
            }
        }
    }
}

fn collect_ts_value(node: Node, src: &str, out: &mut BTreeSet<String>) {
    match node.kind() {
        "object" => {
            for child in named_vec(node) {
                match child.kind() {
                    "pair" => {
                        if let Some(key) = child.child_by_field_name("key").or_else(|| child.named_child(0)) {
                            if key.kind() != "computed_property_name" {
                                if let Some(k) = key_name(text(key, src)) {
                                    out.insert(k);
                                }
                            }
                        }
                    }
                    "shorthand_property_identifier" | "shorthand_property_identifier_pattern" => {
                        if let Some(k) = key_name(text(child, src)) {
                            out.insert(k);
                        }
                    }
                    "method_definition" => {
                        if let Some(name) = child.child_by_field_name("name") {
                            if let Some(k) = key_name(text(name, src)) {
                                out.insert(k);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        "parenthesized_expression" | "as_expression" | "satisfies_expression" | "non_null_expression" => {
            if let Some(inner) = node.named_child(0) {
                collect_ts_value(inner, src, out);
            }
        }
        "ternary_expression" | "conditional_expression" => {
            for child in named_vec(node) {
                collect_ts_value(child, src, out);
            }
        }
        _ => {}
    }
}

fn collect_cs_value(node: Node, src: &str, out: &mut BTreeSet<String>) {
    match node.kind() {
        "object_creation_expression" | "implicit_object_creation_expression" => {
            for child in named_vec(node) {
                match child.kind() {
                    "initializer_expression" => {
                        for item in named_vec(child) {
                            if item.kind() == "assignment_expression" {
                                if let Some(left) = item.child_by_field_name("left").or_else(|| item.named_child(0)) {
                                    if let Some(k) = key_name(text(left, src)) {
                                        out.insert(k);
                                    }
                                }
                            }
                        }
                    }
                    "argument_list" => {
                        for arg in named_vec(child) {
                            if arg.kind() == "argument" {
                                if let Some(name) = arg.child_by_field_name("name") {
                                    if let Some(k) = key_name(text(name, src)) {
                                        out.insert(k);
                                    }
                                }
                                for part in named_vec(arg) {
                                    if part.kind() == "name_colon" {
                                        for id in named_vec(part) {
                                            if let Some(k) = key_name(text(id, src)) {
                                                out.insert(k);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        "anonymous_object_creation_expression" => {
            for child in named_vec(node) {
                if child.kind() == "anonymous_object_member_declarator" {
                    if let Some(name) = child.named_child(0) {
                        if let Some(k) = key_name(text(name, src)) {
                            out.insert(k);
                        }
                    }
                }
            }
        }
        "parenthesized_expression" | "cast_expression" => {
            if let Some(inner) = named_vec(node).last().copied() {
                collect_cs_value(inner, src, out);
            }
        }
        "conditional_expression" => {
            for child in named_vec(node) {
                collect_cs_value(child, src, out);
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Observed return-field projection from test code
// ---------------------------------------------------------------------------

/// Identify local variables assigned from a resolved SUT call (or aliases of one).
pub fn identify_sut_ret_vars(language: &str, test_code: &str, sut_symbols: &HashSet<String>) -> HashSet<String> {
    let Some(lang) = lang_of(language) else { return HashSet::new() };
    let Some(tree) = parse_for(language, lang, test_code) else { return HashSet::new() };
    let root = tree.root_node();
    let mut candidates: Vec<(String, Node)> = Vec::new();
    walk(root, &mut |n| {
        if let Some((name, value)) = assignment_parts(lang, n, test_code) {
            candidates.push((name, value));
        }
    });
    let mut vars = HashSet::new();
    loop {
        let mut changed = false;
        for (name, value) in &candidates {
            if !vars.contains(name) && expr_has_sut_call(lang, *value, test_code, sut_symbols, &vars) {
                vars.insert(name.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    vars
}

fn assignment_parts<'t>(lang: Lang, n: Node<'t>, src: &str) -> Option<(String, Node<'t>)> {
    match lang {
        Lang::Rust => {
            if n.kind() != "let_declaration" {
                return None;
            }
            let pattern = n.child_by_field_name("pattern")?;
            let value = n.child_by_field_name("value")?;
            let name = match pattern.kind() {
                "identifier" => text(pattern, src).trim().to_string(),
                "mut_pattern" => named_vec(pattern)
                    .into_iter()
                    .find(|c| c.kind() == "identifier")
                    .map(|c| text(c, src).trim().to_string())?,
                _ => return None,
            };
            if name.is_empty() {
                None
            } else {
                Some((name, value))
            }
        }
        Lang::TypeScript => {
            if n.kind() != "variable_declarator" {
                return None;
            }
            let name_node = n.child_by_field_name("name")?;
            if name_node.kind() != "identifier" {
                return None;
            }
            let value = n.child_by_field_name("value")?;
            Some((text(name_node, src).trim().to_string(), value))
        }
        Lang::Python => {
            if n.kind() != "assignment" {
                return None;
            }
            let left = n.child_by_field_name("left")?;
            if left.kind() != "identifier" {
                return None;
            }
            let right = n.child_by_field_name("right")?;
            Some((text(left, src).trim().to_string(), right))
        }
        Lang::CSharp => {
            if n.kind() == "variable_declarator" {
                let name_node = n.child_by_field_name("name").or_else(|| n.named_child(0))?;
                if name_node.kind() != "identifier" {
                    return None;
                }
                let value = value_of_cs_declarator(n, name_node)?;
                Some((text(name_node, src).trim().to_string(), value))
            } else if n.kind() == "assignment_expression" {
                let left = n.child_by_field_name("left")?;
                if left.kind() != "identifier" {
                    return None;
                }
                let right = n.child_by_field_name("right")?;
                Some((text(left, src).trim().to_string(), right))
            } else {
                None
            }
        }
    }
}

fn value_of_cs_declarator<'t>(n: Node<'t>, name_node: Node<'t>) -> Option<Node<'t>> {
    for child in named_vec(n) {
        if child.kind() == "equals_value_clause" {
            if let Some(inner) = child.named_child(0) {
                return Some(inner);
            }
        }
    }
    named_vec(n)
        .into_iter()
        .rfind(|c| c.id() != name_node.id())
        .or_else(|| n.child_by_field_name("value"))
}

fn expr_has_sut_call(
    lang: Lang,
    node: Node,
    src: &str,
    sut_symbols: &HashSet<String>,
    vars: &HashSet<String>,
) -> bool {
    let mut found = false;
    walk(node, &mut |n| {
        if found {
            return;
        }
        if is_call_node(lang, n) {
            if let Some(callee) = call_name(lang, n, src) {
                let base = callee.rsplit('.').next().unwrap_or(&callee);
                let base = base.rsplit("::").next().unwrap_or(base);
                if sut_symbols.contains(&callee) || sut_symbols.contains(base) {
                    found = true;
                    return;
                }
            }
        }
        if is_identifier_node(lang, n) {
            let id = text(n, src).trim();
            if vars.contains(id) {
                found = true;
            }
        }
    });
    found
}

fn is_identifier_node(lang: Lang, n: Node) -> bool {
    match lang {
        Lang::TypeScript => matches!(n.kind(), "identifier" | "property_identifier"),
        Lang::CSharp => n.kind() == "identifier",
        _ => n.kind() == "identifier",
    }
}

fn is_call_node(lang: Lang, n: Node) -> bool {
    match lang {
        Lang::Python | Lang::TypeScript | Lang::Rust => n.kind() == "call_expression" || n.kind() == "call",
        Lang::CSharp => n.kind() == "invocation_expression",
    }
}

fn call_name(lang: Lang, n: Node, src: &str) -> Option<String> {
    match lang {
        Lang::CSharp => n
            .child_by_field_name("function")
            .map(|f| text(f, src).trim().to_string()),
        _ => n
            .child_by_field_name("function")
            .map(|f| text(f, src).trim().to_string()),
    }
}

/// Extract member/key accesses and destructured field bindings on SUT-return
/// variables inside assertions across all four languages.
pub fn extract_observed_ret_fields(
    language: &str,
    test_code: &str,
    inlined_helpers: &[String],
    sut_ret_vars: &HashSet<String>,
) -> BTreeSet<String> {
    let Some(lang) = lang_of(language) else { return BTreeSet::new() };
    let mut out = BTreeSet::new();
    if sut_ret_vars.is_empty() {
        return out;
    }
    let sources: Vec<&str> = std::iter::once(test_code)
        .chain(inlined_helpers.iter().map(String::as_str))
        .collect();
    for src in sources {
        let Some(tree) = parse_for(language, lang, src) else { continue };
        let root = tree.root_node();
        walk(root, &mut |n| {
            collect_destructured_fields(lang, n, src, sut_ret_vars, &mut out);
            if is_assertion_node(lang, n, src) {
                let body = text(n, src);
                scan_assertion_text(body, sut_ret_vars, &mut out);
            }
        });
    }
    out
}

fn is_assertion_node(lang: Lang, n: Node, src: &str) -> bool {
    match lang {
        Lang::Python => match n.kind() {
            "assert_statement" => true,
            "call" => {
                let f = n.child_by_field_name("function").map(|f| text(f, src).trim()).unwrap_or("");
                let base = f.rsplit('.').next().unwrap_or(f);
                base.starts_with("assert")
            }
            _ => false,
        },
        Lang::Rust => {
            if n.kind() == "macro_invocation" {
                let m = n.child_by_field_name("macro").map(|m| text(m, src).trim()).unwrap_or("");
                let base = m.rsplit("::").next().unwrap_or(m);
                base.starts_with("assert") || base.starts_with("debug_assert") || base.starts_with("prop_assert")
            } else {
                false
            }
        }
        Lang::TypeScript => {
            if n.kind() == "call_expression" {
                let f = n.child_by_field_name("function").map(|f| text(f, src).trim()).unwrap_or("");
                let base = f.rsplit('.').next().unwrap_or(f);
                base == "expect"
                    || base == "assert"
                    || base.starts_with("assert")
                    || f.starts_with("assert")
                    || base == "should"
                    || f.contains(".should")
            } else {
                false
            }
        }
        Lang::CSharp => {
            if n.kind() == "invocation_expression" {
                let f = n.child_by_field_name("function").map(|f| text(f, src).trim()).unwrap_or("");
                let base = f.rsplit('.').next().unwrap_or(f);
                f.contains("Assert") || base == "Should" || f.ends_with(".Should")
            } else {
                false
            }
        }
    }
}

const METHOD_IGNORE: &[&str] = &[
    "is_ok",
    "is_none",
    "is_some",
    "is_err",
    "len",
    "length",
    "is_empty",
    "toString",
    "contains",
    "containsKey",
    "get",
    "unwrap_err",
    "expect_err",
];

const METHOD_TRANSPARENT: &[&str] = &[
    "unwrap",
    "expect",
    "clone",
    "as_ref",
    "as_mut",
    "borrow",
    "to_owned",
    "to_string",
    "to_vec",
];

fn scan_assertion_text(body: &str, sut_vars: &HashSet<String>, out: &mut BTreeSet<String>) {
    let bytes = body.as_bytes();
    for var in sut_vars {
        if var.is_empty() {
            continue;
        }
        let vb = var.as_bytes();
        let mut pos = 0usize;
        while let Some(rel) = body[pos..].find(var.as_str()) {
            let start = pos + rel;
            let end = start + vb.len();
            let before_ok = start == 0 || !is_ident_char(bytes[start - 1]);
            let after_ok = end == bytes.len() || !is_ident_char(bytes[end]);
            if !(before_ok && after_ok) {
                pos = end;
                continue;
            }
            let mut i = end;
            loop {
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= bytes.len() {
                    break;
                }
                if bytes[i] == b'?' {
                    if i + 1 < bytes.len() && (bytes[i + 1] == b'.' || bytes[i + 1] == b'[') {
                        i += 1;
                        continue;
                    }
                    break;
                }
                if bytes[i] == b'!' && i + 1 < bytes.len() && (bytes[i + 1] == b'.' || bytes[i + 1] == b'[') {
                    i += 1;
                    continue;
                }
                if bytes[i] == b'[' {
                    if let Some(key) = bracket_key(body, i) {
                        if let Some(k) = key_name(&key) {
                            out.insert(k);
                        }
                    }
                    break;
                }
                if bytes[i] != b'.' {
                    break;
                }
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                let name_start = i;
                if i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                    i += 1;
                    while i < bytes.len() && is_ident_char(bytes[i]) {
                        i += 1;
                    }
                }
                if i == name_start {
                    break;
                }
                let name = &body[name_start..i];
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let is_call = j < bytes.len() && bytes[j] == b'(';
                if is_call {
                    if METHOD_TRANSPARENT.contains(&name) {
                        i = skip_balanced(body, j);
                        // Continue chain only if a member access follows.
                        let mut k = i;
                        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                            k += 1;
                        }
                        if k < bytes.len() && (bytes[k] == b'.' || bytes[k] == b'?') {
                            i = k;
                            continue;
                        }
                        break;
                    }
                    if METHOD_IGNORE.contains(&name) {
                        break;
                    }
                    // Plain method call is not a field access; stop here.
                    break;
                }
                if !METHOD_IGNORE.contains(&name) && !METHOD_TRANSPARENT.contains(&name) {
                    if let Some(k) = key_name(name) {
                        out.insert(k);
                    }
                }
                break;
            }
            pos = end;
        }
    }
}

fn bracket_key(body: &str, open: usize) -> Option<String> {
    let bytes = body.as_bytes();
    let mut i = open + 1;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let q = bytes[i];
    if q != b'"' && q != b'\'' && q != b'`' {
        return None;
    }
    let start = i + 1;
    i = start;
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
    if i >= bytes.len() {
        return None;
    }
    let key = body[start..i].to_string();
    let mut j = i + 1;
    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b']' {
        Some(key)
    } else {
        None
    }
}

fn skip_balanced(body: &str, open_paren: usize) -> usize {
    let bytes = body.as_bytes();
    let mut depth = 0i32;
    let mut i = open_paren;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    bytes.len()
}

fn expr_is_sut_var(lang: Lang, node: Node, src: &str, sut_vars: &HashSet<String>) -> bool {
    match node.kind() {
        "identifier" => sut_vars.contains(text(node, src).trim()),
        "parenthesized_expression" | "non_null_expression" => node
            .named_child(0)
            .is_some_and(|inner| expr_is_sut_var(lang, inner, src, sut_vars)),
        "call_expression" => {
            let Some(func) = node.child_by_field_name("function") else { return false };
            if lang == Lang::Rust && func.kind() == "field_expression" {
                let field = func
                    .child_by_field_name("field")
                    .map(|f| text(f, src).trim().to_string())
                    .unwrap_or_default();
                let Some(v) = func.child_by_field_name("value") else { return false };
                if matches!(field.as_str(), "unwrap" | "expect" | "unwrap_or" | "unwrap_or_default" | "clone") {
                    return expr_is_sut_var(lang, v, src, sut_vars);
                }
                return false;
            }
            let fname = text(func, src).trim();
            let base = fname.rsplit('.').next().unwrap_or(fname);
            sut_vars.contains(base)
        }
        _ => false,
    }
}

fn collect_destructured_fields(lang: Lang, n: Node, src: &str, sut_vars: &HashSet<String>, out: &mut BTreeSet<String>) {
    match lang {
        Lang::TypeScript => {
            if n.kind() == "variable_declarator" {
                let Some(name) = n.child_by_field_name("name") else { return };
                if name.kind() != "object_pattern" {
                    return;
                }
                let Some(value) = n.child_by_field_name("value") else { return };
                if !expr_is_sut_var(lang, value, src, sut_vars) {
                    return;
                }
                collect_ts_object_pattern(name, src, out);
            }
        }
        Lang::Rust => {
            if n.kind() == "let_declaration" {
                let Some(pattern) = n.child_by_field_name("pattern") else { return };
                if pattern.kind() != "struct_pattern" {
                    return;
                }
                let Some(value) = n.child_by_field_name("value") else { return };
                if !expr_is_sut_var(lang, value, src, sut_vars) {
                    return;
                }
                for child in named_vec(pattern) {
                    match child.kind() {
                        "field_pattern" => {
                            let name_node = child.child_by_field_name("name").or_else(|| child.named_child(0));
                            if let Some(name) = name_node {
                                if let Some(k) = key_name(text(name, src)) {
                                    out.insert(k);
                                }
                            }
                        }
                        "shorthand_field_identifier" | "field_identifier" => {
                            if let Some(k) = key_name(text(child, src)) {
                                out.insert(k);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Lang::Python => {
            if n.kind() == "assignment" {
                let Some(left) = n.child_by_field_name("left") else { return };
                if !matches!(left.kind(), "pattern_list" | "tuple_pattern") {
                    return;
                }
                let Some(right) = n.child_by_field_name("right") else { return };
                if !expr_is_sut_var(lang, right, src, sut_vars) {
                    return;
                }
                for id in named_vec(left) {
                    if id.kind() == "identifier" && text(id, src).trim() != "_" {
                        if let Some(k) = key_name(text(id, src)) {
                            out.insert(k);
                        }
                    }
                }
            }
        }
        Lang::CSharp => {}
    }
}

fn collect_ts_object_pattern(pattern: Node, src: &str, out: &mut BTreeSet<String>) {
    for child in named_vec(pattern) {
        match child.kind() {
            "shorthand_property_identifier_pattern" => {
                if let Some(k) = key_name(text(child, src)) {
                    out.insert(k);
                }
            }
            "pair_pattern" => {
                let key = child.child_by_field_name("key").or_else(|| child.named_child(0));
                if let Some(key) = key {
                    if let Some(k) = key_name(text(key, src)) {
                        out.insert(k);
                    }
                }
            }
            "object_assignment_pattern" => {
                let key = child.child_by_field_name("left").or_else(|| child.named_child(0));
                if let Some(key) = key {
                    if let Some(k) = key_name(text(key, src)) {
                        out.insert(k);
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbols(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn rust_sut_return_fields_ok_and_tail_skip_err_none() {
        let code = r#"
pub fn build(d: i32) -> Result<OrderSummary, &'static str> {
    if d < 0 { return Err("bad"); }
    if d == 0 { return Ok(OrderSummary { total: 0, tax: 0, discount: 0, currency: "USD".into() }); }
    return Ok(OrderSummary { total, tax, discount: d, currency: "USD".into() });
}
pub fn tail() -> Option<OrderSummary> {
    if x { return None; }
    OrderSummary { total, tax }
}
"#;
        let got = extract_sut_return_fields("rust", code);
        let want: BTreeSet<String> = ["currency", "discount", "tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn rust_observed_return_fields_member_index_and_pattern() {
        let code = r#"
#[test]
fn checks() {
    let res = build_order(1).unwrap();
    assert_eq!(res.total, 10);
    assert!(res.tax > 0);
    let OrderSummary { discount, .. } = res;
    assert_eq!(res["currency"], "USD");
}
"#;
        let vars = identify_sut_ret_vars("rust", code, &symbols(&["build_order"]));
        assert!(vars.contains("res"), "{:?}", vars);
        let got = extract_observed_ret_fields("rust", code, &[], &vars);
        let want: BTreeSet<String> = ["currency", "discount", "tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn typescript_sut_return_fields_object_literal_skip_null_throw() {
        let code = r#"
export function summarize(total: number, tax: number) {
    if (total < 0) { return null; }
    if (tax < 0) { throw new Error("tax"); }
    return { total, tax: calc(), currency: 'USD' };
}
"#;
        let got = extract_sut_return_fields("typescript", code);
        let want: BTreeSet<String> = ["currency", "tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn typescript_observed_return_fields_optional_chain_index_and_destructure() {
        let code = r#"
it('checks summary', () => {
    const res = summarize(1, 2);
    const { total, tax } = res;
    expect(res?.currency).toBe('USD');
    expect(res['discount']).toBe(0);
    expect(res.total).toBe(1);
    expect(total).toBe(1);
});
"#;
        let vars = identify_sut_ret_vars("typescript", code, &symbols(&["summarize"]));
        assert!(vars.contains("res"), "{:?}", vars);
        let got = extract_observed_ret_fields("typescript", code, &[], &vars);
        let want: BTreeSet<String> = ["currency", "discount", "tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn python_sut_return_fields_dict_and_kwargs_skip_none() {
        let code = r#"
class OrderSummary:
    pass

def make(total, tax):
    if total < 0:
        return None
    return {"total": total, "tax": tax}

def make2(total, tax):
    return OrderSummary(total=total, tax=tax)
"#;
        let got = extract_sut_return_fields("python", code);
        let want: BTreeSet<String> = ["tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn python_observed_return_fields_keys_and_attributes() {
        let code = r#"
def test_make():
    res = make(1, 2)
    assert res["total"] == 1
    assert res['tax'] == 2
    assert res.currency == "USD"
    assert res["discount"] == 0
"#;
        let vars = identify_sut_ret_vars("python", code, &symbols(&["make"]));
        assert!(vars.contains("res"), "{:?}", vars);
        let got = extract_observed_ret_fields("python", code, &[], &vars);
        let want: BTreeSet<String> = ["currency", "discount", "tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn csharp_sut_return_fields_initializer_and_named_args_skip_null() {
        let code = r#"
public class Calc {
    public OrderSummary Build(int total, int tax) {
        if (total < 0) return null;
        return new OrderSummary { Total = total, Tax = tax };
    }
    public OrderSummary Named(int total, int tax) {
        return new OrderSummary(total: total, tax: tax);
    }
}
"#;
        let got = extract_sut_return_fields("csharp", code);
        let want: BTreeSet<String> = ["Tax", "Total", "tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn csharp_observed_return_fields_member_and_index() {
        let code = r#"
public class T {
    [Fact]
    public void Works() {
        var res = new Calc().Build(1, 2);
        Assert.Equal(1, res.Total);
        Assert.Equal(2, res["tax"]);
        Assert.Equal(3, res.Discount);
    }
}
"#;
        let vars = identify_sut_ret_vars("csharp", code, &symbols(&["Build"]));
        assert!(vars.contains("res"), "{:?}", vars);
        let got = extract_observed_ret_fields("csharp", code, &[], &vars);
        let want: BTreeSet<String> = ["Discount", "Total", "tax"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn unknown_language_or_empty_sut_yields_empty() {
        assert!(extract_sut_return_fields("ruby", "return { a: 1 }").is_empty());
        assert!(extract_sut_return_fields("rust", "").is_empty());
        let vars = identify_sut_ret_vars("rust", "", &HashSet::new());
        assert!(vars.is_empty());
    }
}
