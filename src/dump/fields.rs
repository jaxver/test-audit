#![warn(clippy::all)]

use super::SutEntry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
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
                            "struct_expression" | "call_expression" | "parenthesized_expression" | "if_expression" | "match_expression" | "identifier"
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

fn is_scope_function_kind(lang: Lang, kind: &str) -> bool {
    match lang {
        Lang::Python => matches!(kind, "function_definition" | "lambda"),
        Lang::Rust => matches!(kind, "function_item" | "closure_expression"),
        Lang::TypeScript => matches!(
            kind,
            "function_declaration"
                | "function_expression"
                | "method_definition"
                | "arrow_function"
                | "generator_function_declaration"
                | "generator_function"
        ),
        Lang::CSharp => matches!(
            kind,
            "method_declaration"
                | "local_function_statement"
                | "constructor_declaration"
                | "destructor_declaration"
                | "accessor_declaration"
                | "operator_declaration"
                | "conversion_operator_declaration"
        ),
    }
}

fn walk_scope<'t>(lang: Lang, node: Node<'t>, is_root: bool, f: &mut impl FnMut(Node<'t>)) {
    if !is_root && is_scope_function_kind(lang, node.kind()) {
        return;
    }
    f(node);
    for child in named_vec(node) {
        walk_scope(lang, child, false, f);
    }
}

fn enclosing_scope<'t>(lang: Lang, node: Node<'t>) -> Node<'t> {
    let mut cur = node;
    while let Some(p) = cur.parent() {
        if is_scope_function_kind(lang, p.kind()) {
            return p;
        }
        cur = p;
    }
    let mut top = node;
    while let Some(p) = top.parent() {
        top = p;
    }
    top
}

fn python_lvalue_field(node: Node, src: &str) -> Option<(String, String)> {
    match node.kind() {
        "subscript" => {
            let obj = node.child_by_field_name("value")?;
            if obj.kind() != "identifier" {
                return None;
            }
            let key = node.child_by_field_name("subscript")?;
            if key.kind() != "string" {
                return None;
            }
            let key = key_name(text(key, src))?;
            Some((text(obj, src).trim().to_string(), key))
        }
        "attribute" => {
            let obj = node.child_by_field_name("object")?;
            if obj.kind() != "identifier" {
                return None;
            }
            let attr = node.child_by_field_name("attribute")?;
            let key = key_name(text(attr, src))?;
            Some((text(obj, src).trim().to_string(), key))
        }
        _ => None,
    }
}

fn rust_lvalue_field(node: Node, src: &str) -> Option<(String, String)> {
    if node.kind() != "field_expression" {
        return None;
    }
    let base = node.child_by_field_name("value")?;
    if base.kind() != "identifier" {
        return None;
    }
    let field = node.child_by_field_name("field")?;
    let key = key_name(text(field, src))?;
    Some((text(base, src).trim().to_string(), key))
}

fn ts_lvalue_field(node: Node, src: &str) -> Option<(String, String)> {
    match node.kind() {
        "member_expression" => {
            let obj = node.child_by_field_name("object")?;
            if obj.kind() != "identifier" {
                return None;
            }
            let prop = node.child_by_field_name("property")?;
            let key = key_name(text(prop, src))?;
            Some((text(obj, src).trim().to_string(), key))
        }
        "subscript_expression" => {
            let obj = node.child_by_field_name("object")?;
            if obj.kind() != "identifier" {
                return None;
            }
            let index = node.child_by_field_name("index")?;
            if index.kind() != "string" {
                return None;
            }
            let key = key_name(text(index, src))?;
            Some((text(obj, src).trim().to_string(), key))
        }
        _ => None,
    }
}

fn cs_lvalue_field(node: Node, src: &str) -> Option<(String, String)> {
    match node.kind() {
        "member_access_expression" => {
            let base = node.child_by_field_name("expression")?;
            if base.kind() != "identifier" {
                return None;
            }
            let name = node.child_by_field_name("name")?;
            let key = key_name(text(name, src))?;
            Some((text(base, src).trim().to_string(), key))
        }
        "element_access_expression" => {
            let base = node.child_by_field_name("expression")?;
            if base.kind() != "identifier" {
                return None;
            }
            let sub = node.child_by_field_name("subscript")?;
            let raw = text(sub, src).trim().trim_start_matches('[').trim_end_matches(']').trim();
            let key = key_name(raw)?;
            Some((text(base, src).trim().to_string(), key))
        }
        _ => None,
    }
}

fn mutated_fields_for_var(lang: Lang, at_node: Node, var: &str, src: &str) -> BTreeSet<String> {
    use std::cell::RefCell;
    thread_local! {
        static ACTIVE_VARS: RefCell<HashSet<(usize, String)>> = RefCell::new(HashSet::new());
    }
    let scope = enclosing_scope(lang, at_node);
    let key = (scope.id(), var.to_string());
    let inserted = ACTIVE_VARS.with(|set| set.borrow_mut().insert(key.clone()));
    if !inserted {
        return BTreeSet::new();
    }
    let mut out = BTreeSet::new();
    let empty_classes: HashSet<String> = HashSet::new();
    walk_scope(lang, scope, true, &mut |n| match lang {
        Lang::Python => {
            if matches!(n.kind(), "assignment" | "augmented_assignment") {
                if let Some(left) = n.child_by_field_name("left") {
                    if let Some((base, key)) = python_lvalue_field(left, src) {
                        if base == var {
                            out.insert(key);
                        }
                    } else if left.kind() == "identifier"
                        && text(left, src).trim() == var
                        && n.kind() == "assignment"
                    {
                        if let Some(right) = n.child_by_field_name("right") {
                            if right.kind() != "identifier" {
                                collect_python_value(right, src, &empty_classes, &mut out);
                            }
                        }
                    }
                }
            }
        }
        Lang::Rust => {
            if matches!(n.kind(), "assignment_expression" | "compound_assignment_expr") {
                if let Some(left) = n.child_by_field_name("left") {
                    if let Some((base, key)) = rust_lvalue_field(left, src) {
                        if base == var {
                            out.insert(key);
                        }
                    } else if left.kind() == "identifier"
                        && text(left, src).trim() == var
                        && n.kind() == "assignment_expression"
                    {
                        if let Some(right) = n.child_by_field_name("right") {
                            if right.kind() != "identifier" {
                                collect_rust_value(right, src, &mut out);
                            }
                        }
                    }
                }
            }
            if n.kind() == "let_declaration" {
                if let (Some(pat), Some(value)) = (
                    n.child_by_field_name("pattern"),
                    n.child_by_field_name("value"),
                ) {
                    let is_var = match pat.kind() {
                        "identifier" => text(pat, src).trim() == var,
                        "mut_pattern" => named_vec(pat)
                            .into_iter()
                            .find(|c| c.kind() == "identifier")
                            .is_some_and(|c| text(c, src).trim() == var),
                        _ => false,
                    };
                    if is_var && value.kind() != "identifier" {
                        collect_rust_value(value, src, &mut out);
                    }
                }
            }
        }
        Lang::TypeScript => {
            if matches!(n.kind(), "assignment_expression" | "augmented_assignment_expression") {
                if let Some(left) = n.child_by_field_name("left") {
                    if let Some((base, key)) = ts_lvalue_field(left, src) {
                        if base == var {
                            out.insert(key);
                        }
                    } else if left.kind() == "identifier" && text(left, src).trim() == var {
                        if let Some(right) = n.child_by_field_name("right") {
                            if right.kind() != "identifier" {
                                collect_ts_value(right, src, &mut out);
                            }
                        }
                    }
                }
            }
            if n.kind() == "variable_declarator" {
                if let (Some(name), Some(value)) = (
                    n.child_by_field_name("name"),
                    n.child_by_field_name("value"),
                ) {
                    if name.kind() == "identifier"
                        && text(name, src).trim() == var
                        && value.kind() != "identifier"
                    {
                        collect_ts_value(value, src, &mut out);
                    }
                }
            }
        }
        Lang::CSharp => {
            if n.kind() == "assignment_expression" {
                if let Some(left) = n.child_by_field_name("left") {
                    if let Some((base, key)) = cs_lvalue_field(left, src) {
                        if base == var {
                            out.insert(key);
                        }
                    } else if left.kind() == "identifier" && text(left, src).trim() == var {
                        if let Some(right) = n.child_by_field_name("right") {
                            if right.kind() != "identifier" {
                                collect_cs_value(right, src, &mut out);
                            }
                        }
                    }
                }
            }
            if n.kind() == "variable_declarator" {
                if let Some(name) = n.child_by_field_name("name").or_else(|| n.named_child(0)) {
                    if name.kind() == "identifier" && text(name, src).trim() == var {
                        if let Some(value) = value_of_cs_declarator(n, name) {
                            if value.kind() != "identifier" {
                                collect_cs_value(value, src, &mut out);
                            }
                        }
                    }
                }
            }
        }
    });
    ACTIVE_VARS.with(|set| {
        set.borrow_mut().remove(&key);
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
        "identifier" => {
            let var = text(node, src).trim();
            out.extend(mutated_fields_for_var(Lang::Python, node, var, src));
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
        "identifier" => {
            let var = text(node, src).trim();
            out.extend(mutated_fields_for_var(Lang::Rust, node, var, src));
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
        "identifier" => {
            let var = text(node, src).trim();
            out.extend(mutated_fields_for_var(Lang::TypeScript, node, var, src));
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
        "identifier" => {
            let var = text(node, src).trim();
            out.extend(mutated_fields_for_var(Lang::CSharp, node, var, src));
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Observed return-field projection from test code
// ---------------------------------------------------------------------------

enum VarEvent<'t> {
    Assign {
        start: usize,
        name: String,
        value: Node<'t>,
    },
    Destructure {
        start: usize,
        bindings: Vec<String>,
        value: Node<'t>,
    },
}

fn destructured_bindings_at<'t>(
    lang: Lang,
    n: Node<'t>,
    src: &str,
) -> Option<(Vec<String>, Node<'t>)> {
    match lang {
        Lang::TypeScript => {
            if n.kind() != "variable_declarator" {
                return None;
            }
            let name = n.child_by_field_name("name")?;
            if name.kind() != "object_pattern" {
                return None;
            }
            let value = n.child_by_field_name("value")?;
            let mut pairs = Vec::new();
            collect_ts_object_bindings(name, src, &mut pairs);
            let bindings: Vec<String> = pairs.into_iter().map(|(_, b)| b).collect();
            if bindings.is_empty() {
                None
            } else {
                Some((bindings, value))
            }
        }
        Lang::Rust => {
            if n.kind() != "let_declaration" {
                return None;
            }
            let pattern = n.child_by_field_name("pattern")?;
            if pattern.kind() != "struct_pattern" {
                return None;
            }
            let value = n.child_by_field_name("value")?;
            let mut bindings = Vec::new();
            for child in named_vec(pattern) {
                match child.kind() {
                    "field_pattern" => {
                        let name_node = child
                            .child_by_field_name("name")
                            .or_else(|| child.named_child(0));
                        if let Some(name_node) = name_node {
                            let binding = child
                                .child_by_field_name("pattern")
                                .and_then(|p| binding_identifier_from_pattern(p, src))
                                .unwrap_or_else(|| text(name_node, src).trim().to_string());
                            if !binding.is_empty() && binding != "_" {
                                bindings.push(binding);
                            }
                        }
                    }
                    "shorthand_field_identifier" | "field_identifier" => {
                        let raw = text(child, src).trim().to_string();
                        if !raw.is_empty() && raw != "_" {
                            bindings.push(raw);
                        }
                    }
                    _ => {}
                }
            }
            if bindings.is_empty() {
                None
            } else {
                Some((bindings, value))
            }
        }
        Lang::Python => {
            if n.kind() != "assignment" {
                return None;
            }
            let left = n.child_by_field_name("left")?;
            if !matches!(left.kind(), "pattern_list" | "tuple_pattern") {
                return None;
            }
            let right = n.child_by_field_name("right")?;
            let bindings: Vec<String> = named_vec(left)
                .into_iter()
                .filter(|id| id.kind() == "identifier" && text(*id, src).trim() != "_")
                .map(|id| text(id, src).trim().to_string())
                .collect();
            if bindings.is_empty() {
                None
            } else {
                Some((bindings, right))
            }
        }
        Lang::CSharp => None,
    }
}

/// Identify local variables assigned from a resolved SUT call (or aliases of one).
pub fn identify_sut_ret_vars(language: &str, test_code: &str, sut_symbols: &HashSet<String>) -> HashSet<String> {
    let Some(lang) = lang_of(language) else { return HashSet::new() };
    let Some(tree) = parse_for(language, lang, test_code) else { return HashSet::new() };
    let root = tree.root_node();
    let mut events: Vec<VarEvent> = Vec::new();
    walk(root, &mut |n| {
        if let Some((name, value)) = assignment_parts(lang, n, test_code) {
            events.push(VarEvent::Assign {
                start: n.start_byte(),
                name,
                value,
            });
        } else if let Some((bindings, value)) = destructured_bindings_at(lang, n, test_code) {
            events.push(VarEvent::Destructure {
                start: n.start_byte(),
                bindings,
                value,
            });
        }
    });
    events.sort_by_key(|event| match event {
        VarEvent::Assign { start, .. } | VarEvent::Destructure { start, .. } => *start,
    });
    let mut vars = HashSet::new();
    for event in events {
        match event {
            VarEvent::Assign { name, value, .. } => {
                if expr_has_sut_call(lang, value, test_code, sut_symbols, &vars) {
                    vars.insert(name);
                } else {
                    vars.remove(&name);
                }
            }
            VarEvent::Destructure { bindings, value, .. } => {
                let is_sut = expr_has_sut_call(lang, value, test_code, sut_symbols, &vars);
                for binding in bindings {
                    if is_sut {
                        vars.insert(binding);
                    } else {
                        vars.remove(&binding);
                    }
                }
            }
        }
    }
    vars
}

fn assignment_parts<'t>(lang: Lang, n: Node<'t>, src: &str) -> Option<(String, Node<'t>)> {
    match lang {
        Lang::Rust => {
            if n.kind() == "let_declaration" {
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
        Lang::TypeScript => {
            if n.kind() == "variable_declarator" {
                let name_node = n.child_by_field_name("name")?;
                if name_node.kind() != "identifier" {
                    return None;
                }
                let value = n.child_by_field_name("value")?;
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
    let mut candidates: Vec<(String, String)> = Vec::new();
    let mut assertion_bodies: Vec<String> = Vec::new();
    for src in sources {
        let Some(tree) = parse_for(language, lang, src) else { continue };
        let root = tree.root_node();
        walk(root, &mut |n| {
            collect_destructured_bindings(lang, n, src, sut_ret_vars, &mut candidates);
            if is_assertion_node(lang, n, src) {
                let body = text(n, src);
                scan_assertion_text(body, sut_ret_vars, &mut out);
                assertion_bodies.push(body.to_string());
            }
        });
    }
    for (field, binding) in candidates {
        if assertion_bodies.iter().any(|body| contains_ident(body, &binding)) {
            out.insert(field);
        }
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

fn collect_destructured_bindings(
    lang: Lang,
    n: Node,
    src: &str,
    sut_vars: &HashSet<String>,
    out: &mut Vec<(String, String)>,
) {
    let mut pairs: Vec<(String, String)> = Vec::new();
    let value = match lang {
        Lang::TypeScript => {
            if n.kind() != "variable_declarator" {
                return;
            }
            let Some(name) = n.child_by_field_name("name") else { return };
            if name.kind() != "object_pattern" {
                return;
            }
            let Some(value) = n.child_by_field_name("value") else { return };
            collect_ts_object_bindings(name, src, &mut pairs);
            value
        }
        Lang::Rust => {
            if n.kind() != "let_declaration" {
                return;
            }
            let Some(pattern) = n.child_by_field_name("pattern") else { return };
            if pattern.kind() != "struct_pattern" {
                return;
            }
            let Some(value) = n.child_by_field_name("value") else { return };
            for child in named_vec(pattern) {
                match child.kind() {
                    "field_pattern" => {
                        let Some(name_node) =
                            child.child_by_field_name("name").or_else(|| child.named_child(0))
                        else {
                            continue;
                        };
                        let Some(field) = key_name(text(name_node, src)) else { continue };
                        let binding = child
                            .child_by_field_name("pattern")
                            .and_then(|p| binding_identifier_from_pattern(p, src))
                            .unwrap_or_else(|| text(name_node, src).trim().to_string());
                        if !binding.is_empty() && binding != "_" {
                            pairs.push((field, binding));
                        }
                    }
                    "shorthand_field_identifier" | "field_identifier" => {
                        let raw = text(child, src).trim();
                        if let Some(k) = key_name(raw) {
                            if !k.is_empty() && k != "_" {
                                pairs.push((k.clone(), k));
                            }
                        }
                    }
                    _ => {}
                }
            }
            value
        }
        Lang::Python => {
            if n.kind() != "assignment" {
                return;
            }
            let Some(left) = n.child_by_field_name("left") else { return };
            if !matches!(left.kind(), "pattern_list" | "tuple_pattern") {
                return;
            }
            let Some(right) = n.child_by_field_name("right") else { return };
            for id in named_vec(left) {
                if id.kind() == "identifier" && text(id, src).trim() != "_" {
                    if let Some(k) = key_name(text(id, src)) {
                        pairs.push((k.clone(), k));
                    }
                }
            }
            right
        }
        Lang::CSharp => return,
    };
    let accept = expr_is_sut_var(lang, value, src, sut_vars)
        || pairs.iter().any(|(_, binding)| sut_vars.contains(binding));
    if accept {
        out.extend(pairs);
    }
}

fn binding_identifier_from_pattern(node: Node, src: &str) -> Option<String> {
    match node.kind() {
        "identifier" | "shorthand_property_identifier_pattern" => {
            Some(text(node, src).trim().to_string())
        }
        "assignment_pattern" | "object_assignment_pattern" => node
            .child_by_field_name("left")
            .or_else(|| node.named_child(0))
            .and_then(|inner| binding_identifier_from_pattern(inner, src)),
        "mut_pattern" => named_vec(node)
            .into_iter()
            .find(|c| c.kind() == "identifier")
            .map(|c| text(c, src).trim().to_string()),
        "rest_pattern" => node
            .named_child(0)
            .and_then(|inner| binding_identifier_from_pattern(inner, src)),
        _ => None,
    }
}

fn collect_ts_object_bindings(pattern: Node, src: &str, out: &mut Vec<(String, String)>) {
    for child in named_vec(pattern) {
        match child.kind() {
            "shorthand_property_identifier_pattern" => {
                if let Some(k) = key_name(text(child, src)) {
                    out.push((k.clone(), k));
                }
            }
            "pair_pattern" => {
                let key_node = child.child_by_field_name("key").or_else(|| child.named_child(0));
                let Some(key_node) = key_node else { continue };
                if key_node.kind() == "computed_property_name" {
                    continue;
                }
                let Some(key) = key_name(text(key_node, src)) else { continue };
                let value_node = child.child_by_field_name("value").or_else(|| child.named_child(1));
                let Some(binding) = value_node.and_then(|v| binding_identifier_from_pattern(v, src)) else {
                    continue;
                };
                if !binding.is_empty() && binding != "_" {
                    out.push((key, binding));
                }
            }
            "object_assignment_pattern" => {
                let key_node = child.child_by_field_name("left").or_else(|| child.named_child(0));
                let Some(key_node) = key_node else { continue };
                let Some(k) = key_name(text(key_node, src)) else { continue };
                if !k.is_empty() && k != "_" {
                    out.push((k.clone(), k));
                }
            }
            _ => {}
        }
    }
}

#[derive(Clone)]
struct DefRecord<'t> {
    line: usize,
    rhs: Option<Node<'t>>,
    control_lines: Vec<usize>,
}

#[derive(Clone)]
struct FieldSourceInfo<'t> {
    lines: Vec<usize>,
    rhs: Option<Node<'t>>,
    control_lines: Vec<usize>,
}

#[derive(Default)]
struct ScopeData<'t> {
    defs: HashMap<String, Vec<DefRecord<'t>>>,
    field_defs: HashMap<String, BTreeMap<String, Vec<FieldSourceInfo<'t>>>>,
    var_returns: Vec<(String, usize, Vec<usize>)>,
    sources: BTreeMap<String, Vec<FieldSourceInfo<'t>>>,
}

fn collect_python_field_nodes<'t>(
    node: Node<'t>,
    src: &str,
    classes: &HashSet<String>,
    out: &mut Vec<(String, Node<'t>)>,
) {
    match node.kind() {
        "dictionary" => {
            for child in named_vec(node) {
                if child.kind() == "pair" {
                    let key = child.named_child(0);
                    let value = child.named_child(1);
                    if let (Some(key), Some(value)) = (key, value) {
                        if matches!(key.kind(), "string" | "identifier") {
                            if let Some(k) = key_name(text(key, src)) {
                                out.push((k, value));
                            }
                        }
                    }
                }
            }
        }
        "call" => {
            let fname = node
                .child_by_field_name("function")
                .map(|f| text(f, src).trim())
                .unwrap_or("");
            let base = fname.rsplit('.').next().unwrap_or(fname);
            let looks_ctor = base == "dict"
                || classes.contains(base)
                || base.chars().next().is_some_and(|c| c.is_ascii_uppercase());
            if looks_ctor {
                for child in named_vec(node) {
                    if child.kind() == "argument_list" {
                        for arg in named_vec(child) {
                            if arg.kind() == "keyword_argument" {
                                let name = arg
                                    .child_by_field_name("name")
                                    .or_else(|| arg.named_child(0));
                                let value = arg
                                    .child_by_field_name("value")
                                    .or_else(|| arg.named_child(1));
                                if let (Some(name), Some(value)) = (name, value) {
                                    if let Some(k) = key_name(text(name, src)) {
                                        out.push((k, value));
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
                collect_python_field_nodes(inner, src, classes, out);
            }
        }
        "conditional_expression" | "tuple" | "list" => {
            for child in named_vec(node) {
                collect_python_field_nodes(child, src, classes, out);
            }
        }
        _ => {}
    }
}

fn collect_rust_field_nodes<'t>(node: Node<'t>, src: &str, out: &mut Vec<(String, Node<'t>)>) {
    match node.kind() {
        "struct_expression" => {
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
                            let value = field
                                .child_by_field_name("value")
                                .or_else(|| field.named_child(1));
                            if let (Some(name_node), Some(value)) = (name_node, value) {
                                if let Some(k) = key_name(text(name_node, src)) {
                                    out.push((k, value));
                                }
                            }
                        }
                        "shorthand_field_initializer" => {
                            let value = named_vec(field)
                                .into_iter()
                                .find(|c| c.kind() == "identifier")
                                .unwrap_or(field);
                            if let Some(k) = key_name(text(value, src)) {
                                out.push((k, value));
                            }
                        }
                        "shorthand_field_identifier" | "field_identifier" => {
                            if let Some(k) = key_name(text(field, src)) {
                                out.push((k, field));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        "call_expression" => {
            let Some(func) = node.child_by_field_name("function") else { return };
            let func = if func.kind() == "generic_function" {
                func.child_by_field_name("function").unwrap_or(func)
            } else {
                func
            };
            let fname = text(func, src).trim();
            let base = fname
                .rsplit("::")
                .next()
                .unwrap_or(fname)
                .rsplit('.')
                .next()
                .unwrap_or(fname);
            if matches!(base, "Ok" | "Some") {
                if let Some(args) = node.child_by_field_name("arguments") {
                    if let Some(first) = args.named_child(0) {
                        collect_rust_field_nodes(first, src, out);
                    }
                }
            }
        }
        "parenthesized_expression" => {
            if let Some(inner) = node.named_child(0) {
                collect_rust_field_nodes(inner, src, out);
            }
        }
        "if_expression" | "match_expression" | "match_arm" | "block" | "else_clause" => {
            for child in named_vec(node) {
                collect_rust_field_nodes(child, src, out);
            }
        }
        _ => {}
    }
}

fn collect_ts_field_nodes<'t>(node: Node<'t>, src: &str, out: &mut Vec<(String, Node<'t>)>) {
    match node.kind() {
        "object" => {
            for child in named_vec(node) {
                match child.kind() {
                    "pair" => {
                        let key = child
                            .child_by_field_name("key")
                            .or_else(|| child.named_child(0));
                        let value = child
                            .child_by_field_name("value")
                            .or_else(|| child.named_child(1));
                        if let (Some(key), Some(value)) = (key, value) {
                            if key.kind() != "computed_property_name" {
                                if let Some(k) = key_name(text(key, src)) {
                                    out.push((k, value));
                                }
                            }
                        }
                    }
                    "shorthand_property_identifier"
                    | "shorthand_property_identifier_pattern" => {
                        if let Some(k) = key_name(text(child, src)) {
                            out.push((k, child));
                        }
                    }
                    "method_definition" => {
                        if let Some(name) = child.child_by_field_name("name") {
                            if let Some(k) = key_name(text(name, src)) {
                                out.push((k, child));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        "parenthesized_expression"
        | "as_expression"
        | "satisfies_expression"
        | "non_null_expression" => {
            if let Some(inner) = node.named_child(0) {
                collect_ts_field_nodes(inner, src, out);
            }
        }
        "ternary_expression" | "conditional_expression" => {
            for child in named_vec(node) {
                collect_ts_field_nodes(child, src, out);
            }
        }
        _ => {}
    }
}

fn collect_cs_field_nodes<'t>(node: Node<'t>, src: &str, out: &mut Vec<(String, Node<'t>)>) {
    match node.kind() {
        "object_creation_expression" | "implicit_object_creation_expression" => {
            for child in named_vec(node) {
                match child.kind() {
                    "initializer_expression" => {
                        for item in named_vec(child) {
                            if item.kind() == "assignment_expression" {
                                let left = item
                                    .child_by_field_name("left")
                                    .or_else(|| item.named_child(0));
                                let right = item
                                    .child_by_field_name("right")
                                    .or_else(|| item.named_child(1));
                                if let (Some(left), Some(right)) = (left, right) {
                                    if let Some(k) = key_name(text(left, src)) {
                                        out.push((k, right));
                                    }
                                }
                            }
                        }
                    }
                    "argument_list" => {
                        for arg in named_vec(child) {
                            if arg.kind() == "argument" {
                                if let Some(name) = arg.child_by_field_name("name") {
                                    let value = named_vec(arg)
                                        .into_iter()
                                        .find(|c| c.id() != name.id())
                                        .unwrap_or(arg);
                                    if let Some(k) = key_name(text(name, src)) {
                                        out.push((k, value));
                                    }
                                }
                                for part in named_vec(arg) {
                                    if part.kind() == "name_colon" {
                                        let parts = named_vec(part);
                                        if let Some(name) = parts.first() {
                                            if let Some(value) = parts.get(1) {
                                                if let Some(k) = key_name(text(*name, src)) {
                                                    out.push((k, *value));
                                                }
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
                    let name = child.named_child(0);
                    let value = child.named_child(1).or(name);
                    if let (Some(name), Some(value)) = (name, value) {
                        if let Some(k) = key_name(text(name, src)) {
                            out.push((k, value));
                        }
                    }
                }
            }
        }
        "parenthesized_expression" | "cast_expression" => {
            if let Some(inner) = named_vec(node).last().copied() {
                collect_cs_field_nodes(inner, src, out);
            }
        }
        "conditional_expression" => {
            for child in named_vec(node) {
                collect_cs_field_nodes(child, src, out);
            }
        }
        _ => {}
    }
}

fn identifier_text(lang: Lang, node: Node, src: &str) -> Option<String> {
    let ok = match lang {
        Lang::Python => node.kind() == "identifier",
        Lang::Rust => node.kind() == "identifier",
        Lang::TypeScript => matches!(
            node.kind(),
            "identifier" | "shorthand_property_identifier" | "shorthand_property_identifier_pattern"
        ),
        Lang::CSharp => node.kind() == "identifier",
    };
    if ok {
        Some(text(node, src).trim().to_string())
    } else {
        None
    }
}

fn identifier_is_value_reference(lang: Lang, node: Node) -> bool {
    let Some(parent) = node.parent() else { return true };
    let is_field = |field: Option<Node>| field.is_some_and(|n| n.id() == node.id());
    match (lang, parent.kind()) {
        (Lang::Python, "attribute") => !is_field(parent.child_by_field_name("attribute")),
        (Lang::Python, "call") => !is_field(parent.child_by_field_name("function")),
        (Lang::Python, "keyword_argument") => !is_field(parent.child_by_field_name("name")),
        (Lang::Python, "pair") => !is_field(parent.named_child(0)),
        (Lang::TypeScript, "member_expression") => {
            !is_field(parent.child_by_field_name("property"))
        }
        (Lang::TypeScript, "call_expression") => {
            !is_field(parent.child_by_field_name("function"))
        }
        (Lang::TypeScript, "pair") => !is_field(parent.child_by_field_name("key")),
        (Lang::Rust, "field_expression") => !is_field(parent.child_by_field_name("field")),
        (Lang::Rust, "call_expression") => !is_field(parent.child_by_field_name("function")),
        (Lang::CSharp, "member_access_expression") => {
            !is_field(parent.child_by_field_name("name"))
        }
        (Lang::CSharp, "invocation_expression") => {
            !is_field(parent.child_by_field_name("function"))
        }
        (Lang::CSharp, "argument") => !is_field(parent.child_by_field_name("name")),
        _ => true,
    }
}

fn collect_expr_identifiers(
    lang: Lang,
    node: Node,
    src: &str,
    out: &mut HashSet<String>,
) {
    if let Some(id) = identifier_text(lang, node, src) {
        if identifier_is_value_reference(lang, node) && !id.is_empty() {
            out.insert(id);
        }
        return;
    }
    for child in named_vec(node) {
        collect_expr_identifiers(lang, child, src, out);
    }
}

fn is_literal_like(node: Node, src: &str) -> bool {
    let kind = node.kind();
    if kind.contains("literal")
        || matches!(
            kind,
            "string" | "integer" | "float" | "number" | "true" | "false" | "none" | "null"
                | "undefined" | "boolean" | "char"
        )
    {
        return true;
    }
    let t = text(node, src).trim();
    matches!(
        t,
        "true" | "false" | "True" | "False" | "None" | "null" | "undefined" | "nil"
    ) || t.parse::<f64>().is_ok()
}

fn is_simple_passthrough_expr(
    lang: Lang,
    node: Node,
    params: &HashSet<String>,
    defs: &HashMap<String, Vec<DefRecord>>,
    src: &str,
) -> bool {
    if node.kind() == "parenthesized_expression" {
        return node
            .named_child(0)
            .is_some_and(|inner| is_simple_passthrough_expr(lang, inner, params, defs, src));
    }
    if is_literal_like(node, src) {
        return true;
    }
    if let Some(id) = identifier_text(lang, node, src) {
        return params.contains(&id) || defs.contains_key(&id);
    }
    match (lang, node.kind()) {
        (Lang::Python, "attribute") => node
            .child_by_field_name("object")
            .is_some_and(|base| is_simple_passthrough_expr(lang, base, params, defs, src)),
        (Lang::Python, "subscript") => {
            node.child_by_field_name("value")
                .is_some_and(|base| is_simple_passthrough_expr(lang, base, params, defs, src))
                && node
                    .child_by_field_name("subscript")
                    .is_some_and(|idx| is_literal_like(idx, src))
        }
        (Lang::TypeScript, "member_expression") => node
            .child_by_field_name("object")
            .is_some_and(|base| is_simple_passthrough_expr(lang, base, params, defs, src)),
        (Lang::TypeScript, "subscript_expression") => {
            node.child_by_field_name("object")
                .is_some_and(|base| is_simple_passthrough_expr(lang, base, params, defs, src))
                && node
                    .child_by_field_name("index")
                    .is_some_and(|idx| is_literal_like(idx, src))
        }
        (Lang::Rust, "field_expression") => node
            .child_by_field_name("value")
            .is_some_and(|base| is_simple_passthrough_expr(lang, base, params, defs, src)),
        (Lang::CSharp, "member_access_expression") => node
            .child_by_field_name("expression")
            .is_some_and(|base| is_simple_passthrough_expr(lang, base, params, defs, src)),
        _ => false,
    }
}

fn control_header_lines(lang: Lang, node: Node) -> Vec<usize> {
    let mut lines = Vec::new();
    let mut cur = node.parent();
    while let Some(p) = cur {
        let kind = p.kind();
        let is_header = match lang {
            Lang::Python => matches!(
                kind,
                "if_statement" | "elif_clause" | "else_clause" | "match_statement" | "case_clause"
            ),
            Lang::Rust => matches!(
                kind,
                "if_expression" | "else_clause" | "match_expression" | "match_arm"
            ),
            Lang::TypeScript => matches!(
                kind,
                "if_statement" | "else_clause" | "switch_statement" | "switch_case" | "switch_default"
            ),
            Lang::CSharp => matches!(
                kind,
                "if_statement"
                    | "else_clause"
                    | "switch_statement"
                    | "switch_section"
                    | "switch_expression"
                    | "switch_expression_arm"
            ),
        };
        if is_header {
            lines.push(p.start_position().row);
        }
        cur = p.parent();
    }
    lines.sort_unstable();
    lines.dedup();
    lines
}

fn ts_param_identifier(node: Node, src: &str) -> Option<String> {
    if node.kind() == "identifier" {
        return Some(text(node, src).trim().to_string());
    }
    for child in named_vec(node) {
        if matches!(
            child.kind(),
            "type_annotation" | "predefined_type" | "type_identifier" | "generic_type"
        ) {
            continue;
        }
        if let Some(id) = ts_param_identifier(child, src) {
            return Some(id);
        }
    }
    None
}

fn collect_pattern_idents(node: Node, src: &str, out: &mut HashSet<String>) {
    if node.kind() == "identifier" {
        let t = text(node, src).trim();
        if !t.is_empty() {
            out.insert(t.to_string());
        }
        return;
    }
    for child in named_vec(node) {
        collect_pattern_idents(child, src, out);
    }
}

fn extract_param_names(lang: Lang, scope: Node, src: &str) -> HashSet<String> {
    let params_node = match lang {
        Lang::Python | Lang::Rust | Lang::CSharp => scope.child_by_field_name("parameters"),
        Lang::TypeScript => scope
            .child_by_field_name("parameters")
            .or_else(|| scope.child_by_field_name("parameter")),
    };
    let Some(pn) = params_node else {
        return HashSet::new();
    };
    let mut out = HashSet::new();
    match lang {
        Lang::Python => {
            for p in named_vec(pn) {
                let name = match p.kind() {
                    "identifier" => Some(text(p, src).trim().to_string()),
                    "default_parameter" | "typed_default_parameter" => p
                        .child_by_field_name("name")
                        .filter(|n| n.kind() == "identifier")
                        .map(|n| text(n, src).trim().to_string()),
                    "typed_parameter" => named_vec(p).into_iter().find_map(|c| match c.kind() {
                        "identifier" => Some(text(c, src).trim().to_string()),
                        "list_splat_pattern" | "dictionary_splat_pattern" => named_vec(c)
                            .into_iter()
                            .find(|x| x.kind() == "identifier")
                            .map(|x| text(x, src).trim().to_string()),
                        _ => None,
                    }),
                    "list_splat_pattern" | "dictionary_splat_pattern" => named_vec(p)
                        .into_iter()
                        .find(|c| c.kind() == "identifier")
                        .map(|c| text(c, src).trim().to_string()),
                    _ => None,
                };
                if let Some(name) = name {
                    if !matches!(name.as_str(), "self" | "cls") {
                        out.insert(name);
                    }
                }
            }
        }
        Lang::Rust => {
            for p in named_vec(pn) {
                if p.kind() != "parameter" {
                    continue;
                }
                if let Some(pat) = p.child_by_field_name("pattern") {
                    let mut ids = HashSet::new();
                    collect_pattern_idents(pat, src, &mut ids);
                    for id in ids {
                        if !matches!(id.as_str(), "self") {
                            out.insert(id);
                        }
                    }
                }
            }
        }
        Lang::TypeScript => {
            for p in named_vec(pn) {
                if let Some(id) = ts_param_identifier(p, src) {
                    if !matches!(id.as_str(), "this") {
                        out.insert(id);
                    }
                }
            }
        }
        Lang::CSharp => {
            for p in named_vec(pn) {
                if p.kind() == "parameter" {
                    if let Some(n) = p.child_by_field_name("name") {
                        out.insert(text(n, src).trim().to_string());
                    }
                }
            }
        }
    }
    out
}

fn pattern_identifier(node: Node, src: &str) -> Option<String> {
    match node.kind() {
        "identifier" => Some(text(node, src).trim().to_string()),
        "mut_pattern" => named_vec(node)
            .into_iter()
            .find(|c| c.kind() == "identifier")
            .map(|c| text(c, src).trim().to_string()),
        _ => None,
    }
}

fn unwrap_parenthesized<'t>(mut node: Node<'t>) -> Node<'t> {
    while node.kind() == "parenthesized_expression" {
        let Some(inner) = node.named_child(0) else { break };
        node = inner;
    }
    node
}

fn unwrap_return_wrapper<'t>(lang: Lang, node: Node<'t>, src: &str) -> Option<Node<'t>> {
    match lang {
        Lang::Rust => {
            if node.kind() == "parenthesized_expression" {
                return node.named_child(0);
            }
            if node.kind() == "call_expression" {
                let func = node.child_by_field_name("function")?;
                let func = if func.kind() == "generic_function" {
                    func.child_by_field_name("function").unwrap_or(func)
                } else {
                    func
                };
                let fname = text(func, src).trim();
                let base = fname.rsplit("::").next().unwrap_or(fname);
                if matches!(base, "Ok" | "Some") {
                    let args = node.child_by_field_name("arguments")?;
                    return args.named_child(0);
                }
            }
            None
        }
        Lang::TypeScript => match node.kind() {
            "parenthesized_expression"
            | "as_expression"
            | "satisfies_expression"
            | "non_null_expression" => node.named_child(0),
            _ => None,
        },
        Lang::CSharp => match node.kind() {
            "parenthesized_expression" => node.named_child(0),
            "cast_expression" => node
                .child_by_field_name("value")
                .or_else(|| named_vec(node).last().copied()),
            _ => None,
        },
        Lang::Python => {
            if node.kind() == "parenthesized_expression" {
                node.named_child(0)
            } else {
                None
            }
        }
    }
}

fn record_return_expr<'t>(
    lang: Lang,
    expr: Node<'t>,
    return_line: usize,
    control: Vec<usize>,
    src: &'t str,
    classes: &HashSet<String>,
    data: &mut ScopeData<'t>,
) {
    let mut work = vec![expr];
    let mut terminals: Vec<Node<'t>> = Vec::new();
    while let Some(mut node) = work.pop() {
        while let Some(inner) = unwrap_return_wrapper(lang, node, src) {
            node = inner;
        }
        if lang == Lang::TypeScript
            && matches!(node.kind(), "ternary_expression" | "conditional_expression")
        {
            if let Some(cons) = node.child_by_field_name("consequence") {
                work.push(cons);
            }
            if let Some(alt) = node.child_by_field_name("alternative") {
                work.push(alt);
            }
            continue;
        }
        terminals.push(node);
    }
    for node in terminals {
        if let Some(var) = identifier_text(lang, node, src) {
            data.var_returns.push((var, return_line, control.clone()));
            continue;
        }
        let mut fields = Vec::new();
        match lang {
            Lang::Python => collect_python_field_nodes(node, src, classes, &mut fields),
            Lang::Rust => collect_rust_field_nodes(node, src, &mut fields),
            Lang::TypeScript => collect_ts_field_nodes(node, src, &mut fields),
            Lang::CSharp => collect_cs_field_nodes(node, src, &mut fields),
        }
        for (field, rhs) in fields {
            data.sources.entry(field).or_default().push(FieldSourceInfo {
                lines: vec![return_line, rhs.start_position().row],
                rhs: Some(rhs),
                control_lines: control.clone(),
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_local_field_defs<'t>(
    lang: Lang,
    rhs: Node<'t>,
    line: usize,
    control: &[usize],
    src: &'t str,
    classes: &HashSet<String>,
    name: &str,
    data: &mut ScopeData<'t>,
) {
    let mut fields = Vec::new();
    match lang {
        Lang::Python => collect_python_field_nodes(rhs, src, classes, &mut fields),
        Lang::Rust => collect_rust_field_nodes(rhs, src, &mut fields),
        Lang::TypeScript => collect_ts_field_nodes(rhs, src, &mut fields),
        Lang::CSharp => collect_cs_field_nodes(rhs, src, &mut fields),
    }
    for (field, rhs_node) in fields {
        data.field_defs
            .entry(name.to_string())
            .or_default()
            .entry(field)
            .or_default()
            .push(FieldSourceInfo {
                lines: vec![line, rhs_node.start_position().row],
                rhs: Some(rhs_node),
                control_lines: control.to_vec(),
            });
    }
    let rhs = unwrap_parenthesized(rhs);
    if let Some(other) = identifier_text(lang, rhs, src) {
        if other != name {
            if let Some(existing) = data.field_defs.get(&other).cloned() {
                for (field, srcs) in existing {
                    for mut s in srcs {
                        s.lines.push(line);
                        s.control_lines.extend(control.iter().copied());
                        data.field_defs
                            .entry(name.to_string())
                            .or_default()
                            .entry(field.clone())
                            .or_default()
                            .push(s);
                    }
                }
            }
        }
    }
}

fn compute_field_slice(
    lang: Lang,
    sources: &[FieldSourceInfo],
    defs: &HashMap<String, Vec<DefRecord>>,
    params: &HashSet<String>,
    src: &str,
) -> (Vec<usize>, bool) {
    let mut lines = BTreeSet::new();
    let mut passthrough = true;
    let mut work: Vec<Node> = Vec::new();
    for source in sources {
        for &l in &source.lines {
            lines.insert(l);
        }
        for &l in &source.control_lines {
            lines.insert(l);
        }
        if !source.control_lines.is_empty() {
            passthrough = false;
        }
        if let Some(rhs) = source.rhs {
            work.push(rhs);
        }
    }
    let mut visited_defs: HashSet<(usize, usize)> = HashSet::new();
    while let Some(node) = work.pop() {
        if node.kind() == "parenthesized_expression" {
            if let Some(inner) = node.named_child(0) {
                work.push(inner);
                continue;
            }
        }
        if !is_simple_passthrough_expr(lang, node, params, defs, src) {
            passthrough = false;
        }
        let mut ids = HashSet::new();
        collect_expr_identifiers(lang, node, src, &mut ids);
        for id in ids {
            let Some(def_list) = defs.get(&id) else { continue };
            for d in def_list {
                let key = (d.line, d.rhs.map(|r| r.id()).unwrap_or(0));
                if !visited_defs.insert(key) {
                    continue;
                }
                lines.insert(d.line);
                for &l in &d.control_lines {
                    lines.insert(l);
                }
                if !d.control_lines.is_empty() {
                    passthrough = false;
                }
                if let Some(rhs) = d.rhs {
                    work.push(rhs);
                }
            }
        }
    }
    (lines.into_iter().collect(), passthrough)
}

/// Lightweight intra-procedural backward slice per return field.
/// Returns (passthrough_fields, field_slice_rel_lines).
pub fn extract_sut_field_slices(
    language: &str,
    sut_code: &str,
) -> (BTreeSet<String>, BTreeMap<String, Vec<usize>>) {
    let Some(lang) = lang_of(language) else {
        return (BTreeSet::new(), BTreeMap::new());
    };
    let Some(tree) = parse_for(language, lang, sut_code) else {
        return (BTreeSet::new(), BTreeMap::new());
    };
    let root = tree.root_node();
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
    let mut scopes: Vec<Node> = Vec::new();
    walk(root, &mut |n| {
        if is_scope_function_kind(lang, n.kind()) {
            scopes.push(n);
        }
    });
    if scopes.is_empty() {
        scopes.push(root);
    }
    let mut slice_map: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut passthrough_flags: BTreeMap<String, bool> = BTreeMap::new();
    for scope in scopes {
        let params = extract_param_names(lang, scope, sut_code);
        let mut data: ScopeData = ScopeData::default();
        walk_scope(lang, scope, true, &mut |n| {
            if !matches!(
                n.kind(),
                "assignment"
                    | "augmented_assignment"
                    | "let_declaration"
                    | "assignment_expression"
                    | "compound_assignment_expr"
                    | "augmented_assignment_expression"
                    | "variable_declarator"
                    | "return_statement"
                    | "return_expression"
                    | "arrow_expression_clause"
            ) {
                return;
            }
            let line = n.start_position().row;
            let control = control_header_lines(lang, n);
            match lang {
                Lang::Python => {
                    if matches!(n.kind(), "assignment" | "augmented_assignment") {
                        let left = n.child_by_field_name("left");
                        let right = n.child_by_field_name("right");
                        let Some(left) = left else { return };
                        if left.kind() == "identifier" {
                            let name = text(left, sut_code).trim().to_string();
                            let rhs_node = if n.kind() == "assignment" {
                                right
                            } else {
                                Some(n)
                            };
                            if let Some(rhs_node) = rhs_node {
                                data.defs.entry(name.clone()).or_default().push(DefRecord {
                                    line,
                                    rhs: Some(rhs_node),
                                    control_lines: control.clone(),
                                });
                                if n.kind() == "assignment" {
                                    push_local_field_defs(
                                        lang,
                                        rhs_node,
                                        line,
                                        &control,
                                        sut_code,
                                        &classes,
                                        &name,
                                        &mut data,
                                    );
                                }
                            }
                        } else if let Some((base, key)) = python_lvalue_field(left, sut_code) {
                            let rhs = if n.kind() == "assignment" {
                                right
                            } else {
                                Some(n)
                            };
                            data.field_defs
                                .entry(base)
                                .or_default()
                                .entry(key)
                                .or_default()
                                .push(FieldSourceInfo {
                                    lines: vec![line],
                                    rhs,
                                    control_lines: control.clone(),
                                });
                        }
                    }
                    if n.kind() == "return_statement" {
                        if let Some(expr) = n.named_child(0) {
                            let rline = n.start_position().row;
                            let rcontrol = control_header_lines(lang, n);
                            record_return_expr(
                                lang,
                                expr,
                                rline,
                                rcontrol,
                                sut_code,
                                &classes,
                                &mut data,
                            );
                        }
                    }
                }
                Lang::Rust => {
                    if n.kind() == "let_declaration" {
                        if let (Some(pat), Some(value)) = (
                            n.child_by_field_name("pattern"),
                            n.child_by_field_name("value"),
                        ) {
                            if let Some(name) = pattern_identifier(pat, sut_code) {
                                data.defs.entry(name.clone()).or_default().push(DefRecord {
                                    line,
                                    rhs: Some(value),
                                    control_lines: control.clone(),
                                });
                                push_local_field_defs(
                                    lang,
                                    value,
                                    line,
                                    &control,
                                    sut_code,
                                    &classes,
                                    &name,
                                    &mut data,
                                );
                            }
                        }
                    }
                    if matches!(n.kind(), "assignment_expression" | "compound_assignment_expr")
                    {
                        let left = n.child_by_field_name("left");
                        let right = n.child_by_field_name("right");
                        if let Some(left) = left {
                            if let Some((base, key)) = rust_lvalue_field(left, sut_code) {
                                let rhs = if n.kind() == "assignment_expression" {
                                    right
                                } else {
                                    Some(n)
                                };
                                data.field_defs
                                    .entry(base)
                                    .or_default()
                                    .entry(key)
                                    .or_default()
                                    .push(FieldSourceInfo {
                                        lines: vec![line],
                                        rhs,
                                        control_lines: control.clone(),
                                    });
                            } else if left.kind() == "identifier" {
                                let name = text(left, sut_code).trim().to_string();
                                let rhs_node = if n.kind() == "assignment_expression" {
                                    right
                                } else {
                                    Some(n)
                                };
                                if let Some(rhs_node) = rhs_node {
                                    data.defs.entry(name).or_default().push(DefRecord {
                                        line,
                                        rhs: Some(rhs_node),
                                        control_lines: control.clone(),
                                    });
                                }
                            }
                        }
                    }
                    if n.kind() == "return_expression" {
                        if let Some(expr) = n.named_child(0) {
                            let rline = n.start_position().row;
                            let rcontrol = control_header_lines(lang, n);
                            record_return_expr(
                                lang,
                                expr,
                                rline,
                                rcontrol,
                                sut_code,
                                &classes,
                                &mut data,
                            );
                        }
                    }
                }
                Lang::TypeScript => {
                    if n.kind() == "variable_declarator" {
                        if let (Some(name_node), Some(value)) = (
                            n.child_by_field_name("name"),
                            n.child_by_field_name("value"),
                        ) {
                            if name_node.kind() == "identifier" {
                                let name = text(name_node, sut_code).trim().to_string();
                                data.defs.entry(name.clone()).or_default().push(DefRecord {
                                    line,
                                    rhs: Some(value),
                                    control_lines: control.clone(),
                                });
                                push_local_field_defs(
                                    lang,
                                    value,
                                    line,
                                    &control,
                                    sut_code,
                                    &classes,
                                    &name,
                                    &mut data,
                                );
                            }
                        }
                    }
                    if matches!(n.kind(), "assignment_expression" | "augmented_assignment_expression") {
                        let left = n.child_by_field_name("left");
                        let right = n.child_by_field_name("right");
                        let is_plain = n.kind() == "assignment_expression";
                        if let Some(left) = left {
                            if let Some((base, key)) = ts_lvalue_field(left, sut_code) {
                                let rhs = if is_plain { right } else { Some(n) };
                                data.field_defs
                                    .entry(base)
                                    .or_default()
                                    .entry(key)
                                    .or_default()
                                    .push(FieldSourceInfo {
                                        lines: vec![line],
                                        rhs,
                                        control_lines: control.clone(),
                                    });
                            } else if left.kind() == "identifier" {
                                let name = text(left, sut_code).trim().to_string();
                                let rhs_node = if is_plain { right } else { Some(n) };
                                if let Some(rhs_node) = rhs_node {
                                    data.defs.entry(name).or_default().push(DefRecord {
                                        line,
                                        rhs: Some(rhs_node),
                                        control_lines: control.clone(),
                                    });
                                }
                            }
                        }
                    }
                    if n.kind() == "return_statement" {
                        if let Some(expr) = n.named_child(0) {
                            let rline = n.start_position().row;
                            let rcontrol = control_header_lines(lang, n);
                            record_return_expr(
                                lang,
                                expr,
                                rline,
                                rcontrol,
                                sut_code,
                                &classes,
                                &mut data,
                            );
                        }
                    }
                }
                Lang::CSharp => {
                    if n.kind() == "variable_declarator" {
                        let name_node = n
                            .child_by_field_name("name")
                            .or_else(|| n.named_child(0));
                        if let Some(name_node) = name_node {
                            if name_node.kind() == "identifier" {
                                if let Some(value) = value_of_cs_declarator(n, name_node) {
                                    let name = text(name_node, sut_code).trim().to_string();
                                    data.defs.entry(name.clone()).or_default().push(DefRecord {
                                        line,
                                        rhs: Some(value),
                                        control_lines: control.clone(),
                                    });
                                    push_local_field_defs(
                                        lang,
                                        value,
                                        line,
                                        &control,
                                        sut_code,
                                        &classes,
                                        &name,
                                        &mut data,
                                    );
                                }
                            }
                        }
                    }
                    if n.kind() == "assignment_expression" {
                        let left = n.child_by_field_name("left");
                        let right = n.child_by_field_name("right");
                        if let Some(left) = left {
                            if let Some((base, key)) = cs_lvalue_field(left, sut_code) {
                                data.field_defs
                                    .entry(base)
                                    .or_default()
                                    .entry(key)
                                    .or_default()
                                    .push(FieldSourceInfo {
                                        lines: vec![line],
                                        rhs: right,
                                        control_lines: control.clone(),
                                    });
                            } else if left.kind() == "identifier" {
                                let name = text(left, sut_code).trim().to_string();
                                if let Some(right) = right {
                                    data.defs.entry(name).or_default().push(DefRecord {
                                        line,
                                        rhs: Some(right),
                                        control_lines: control.clone(),
                                    });
                                }
                            }
                        }
                    }
                    if n.kind() == "return_statement" {
                        if let Some(expr) = n.named_child(0) {
                            let rline = n.start_position().row;
                            let rcontrol = control_header_lines(lang, n);
                            record_return_expr(
                                lang,
                                expr,
                                rline,
                                rcontrol,
                                sut_code,
                                &classes,
                                &mut data,
                            );
                        }
                    }
                    if n.kind() == "arrow_expression_clause" {
                        if let Some(expr) = n.named_child(0) {
                            let rline = n.start_position().row;
                            let rcontrol = control_header_lines(lang, n);
                            record_return_expr(
                                lang,
                                expr,
                                rline,
                                rcontrol,
                                sut_code,
                                &classes,
                                &mut data,
                            );
                        }
                    }
                }
            }
        });
        match lang {
            Lang::Rust => {
                if let Some(body) = scope.child_by_field_name("body") {
                    let count = body.named_child_count();
                    if count > 0 {
                        if let Some(last) = body.named_child((count - 1) as u32) {
                            if matches!(
                                last.kind(),
                                "struct_expression"
                                    | "call_expression"
                                    | "parenthesized_expression"
                                    | "if_expression"
                                    | "match_expression"
                                    | "identifier"
                                    | "block"
                            ) {
                                let rline = last.start_position().row;
                                let rcontrol = control_header_lines(lang, last);
                                record_return_expr(
                                    lang,
                                    last,
                                    rline,
                                    rcontrol,
                                    sut_code,
                                    &classes,
                                    &mut data,
                                );
                            }
                        }
                    }
                }
            }
            Lang::TypeScript if scope.kind() == "arrow_function" => {
                if let Some(body) = scope.child_by_field_name("body") {
                    if body.kind() != "statement_block" {
                        let rline = body.start_position().row;
                        let rcontrol = control_header_lines(lang, body);
                        record_return_expr(
                            lang,
                            body,
                            rline,
                            rcontrol,
                            sut_code,
                            &classes,
                            &mut data,
                        );
                    }
                }
            }
            _ => {}
        }
        let var_returns = std::mem::take(&mut data.var_returns);
        for (var, ret_line, ret_control) in var_returns {
            if let Some(fmap) = data.field_defs.get(&var).cloned() {
                for (field, srcs) in fmap {
                    for mut s in srcs {
                        s.lines.push(ret_line);
                        s.control_lines.extend(ret_control.iter().copied());
                        data.sources.entry(field.clone()).or_default().push(s);
                    }
                }
            }
        }
        for (field, srcs) in &data.sources {
            let (lines, simple) =
                compute_field_slice(lang, srcs, &data.defs, &params, sut_code);
            let entry = slice_map.entry(field.clone()).or_default();
            entry.extend(lines);
            let flag = passthrough_flags.entry(field.clone()).or_insert(true);
            *flag = *flag && simple;
        }
    }
    let passthrough = passthrough_flags
        .into_iter()
        .filter_map(|(field, is_pass)| if is_pass { Some(field) } else { None })
        .collect();
    let slice_lines = slice_map
        .into_iter()
        .map(|(field, set)| (field, set.into_iter().collect()))
        .collect();
    (passthrough, slice_lines)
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
        let want: BTreeSet<String> = ["currency", "tax", "total"].into_iter().map(str::to_string).collect();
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
        let want: BTreeSet<String> = ["currency", "discount", "total"].into_iter().map(str::to_string).collect();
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

    #[test]
    fn destructured_bindings_only_credited_when_used_in_assertion() {
        let ts = r#"
it('checks summary', () => {
    const res = summarize(1, 2);
    const { total, tax } = res;
    const { currency: cur, discount } = res;
    expect(total).toBe(1);
    expect(cur).toBe('USD');
});
"#;
        let vars = identify_sut_ret_vars("typescript", ts, &symbols(&["summarize"]));
        let got = extract_observed_ret_fields("typescript", ts, &[], &vars);
        let want: BTreeSet<String> = ["currency", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);

        let direct = "it('checks direct', () => {\n    const { total, tax } = summarize(1, 2);\n    expect(total).toBe(1);\n});";
        let vars = identify_sut_ret_vars("typescript", direct, &symbols(&["summarize"]));
        let got = extract_observed_ret_fields("typescript", direct, &[], &vars);
        let want: BTreeSet<String> = ["total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn python_unpack_only_credited_when_used_in_assertion() {
        let code = r#"
def test_unpack():
    total, tax = make(1, 2)
    assert total == 1
"#;
        let vars = identify_sut_ret_vars("python", code, &symbols(&["make"]));
        assert!(vars.contains("total"), "{:?}", vars);
        let got = extract_observed_ret_fields("python", code, &[], &vars);
        let want: BTreeSet<String> = ["total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn sut_return_fields_include_local_mutations_all_languages() {
        let py = r#"
def make(total, tax):
    res = {}
    res["total"] = total
    res["tax"] = tax
    return res
"#;
        let got = extract_sut_return_fields("python", py);
        let want: BTreeSet<String> = ["tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);

        let rs = r#"
pub fn build(total: i32) -> Out {
    let mut out = Out { total: 0 };
    out.total = total;
    out.extra = 1;
    return out;
}
"#;
        let got = extract_sut_return_fields("rust", rs);
        let want: BTreeSet<String> = ["extra", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);

        let ts = r#"
export function summarize(total: number) {
    const out: any = {};
    out.total = total;
    out.tax = 1;
    return out;
}
"#;
        let got = extract_sut_return_fields("typescript", ts);
        let want: BTreeSet<String> = ["tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);

        let cs = r#"
public class T {
    public OrderSummary Build(int total) {
        var out = new OrderSummary();
        out.Total = total;
        out.Tax = 1;
        return out;
    }
}
"#;
        let got = extract_sut_return_fields("csharp", cs);
        let want: BTreeSet<String> = ["Tax", "Total"].into_iter().map(str::to_string).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn identify_sut_ret_vars_kills_overwritten_variable() {
        let code = r#"
def test_overwrite():
    res = make(1)
    res = dummy
    assert res.total == 1
"#;
        let vars = identify_sut_ret_vars("python", code, &symbols(&["make"]));
        assert!(!vars.contains("res"), "{:?}", vars);
    }

    #[test]
    fn identify_sut_ret_vars_keeps_alias_chain_in_order() {
        let code = r#"
def test_alias():
    res = make(1)
    copy = res
    res = copy
    assert res.total == 1
"#;
        let vars = identify_sut_ret_vars("python", code, &symbols(&["make"]));
        assert!(vars.contains("res"), "{:?}", vars);
        assert!(vars.contains("copy"), "{:?}", vars);
    }

    #[test]
    fn sut_field_slices_and_passthrough_python() {
        let code = "def make(total, tax):\n    discount = total * 0.1\n    out = {\"total\": total, \"tax\": tax, \"discount\": discount}\n    if total > 0:\n        out[\"note\"] = \"ok\"\n    return out\n";
        let (pass, slices) = extract_sut_field_slices("python", code);
        let want_pass: BTreeSet<String> = ["tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(pass, want_pass);
        assert_eq!(slices.get("total"), Some(&vec![2, 5]));
        assert_eq!(slices.get("tax"), Some(&vec![2, 5]));
        assert_eq!(slices.get("discount"), Some(&vec![1, 2, 5]));
        assert_eq!(slices.get("note"), Some(&vec![3, 4, 5]));
    }

    #[test]
    fn sut_field_slices_and_passthrough_rust() {
        let code = "pub fn build(total: i32, tax: i32) -> Out {\n    let mut out = Out { total, tax };\n    out.extra = total + tax;\n    if total > 0 {\n        out.flag = true;\n    }\n    return out;\n}";
        let (pass, slices) = extract_sut_field_slices("rust", code);
        let want_pass: BTreeSet<String> = ["tax", "total"].into_iter().map(str::to_string).collect();
        assert_eq!(pass, want_pass);
        assert_eq!(slices.get("total"), Some(&vec![1, 6]));
        assert_eq!(slices.get("tax"), Some(&vec![1, 6]));
        assert_eq!(slices.get("extra"), Some(&vec![2, 6]));
        assert_eq!(slices.get("flag"), Some(&vec![3, 4, 6]));
    }

    #[test]
    fn sut_field_slices_unknown_language_empty() {
        assert!(extract_sut_field_slices("ruby", "def x; end").0.is_empty());
        assert!(extract_sut_field_slices("rust", "").1.is_empty());
    }

    #[test]
    fn sut_field_slices_typescript_and_csharp_mutations() {
        let ts = "export function summarize(total: number, tax: number) {\n    const out: any = {};\n    out.total = total;\n    out.tax = tax + 1;\n    if (total > 0) {\n        out.discount = 0;\n    }\n    return out;\n}";
        let (pass, slices) = extract_sut_field_slices("typescript", ts);
        let want_pass: BTreeSet<String> = ["total"].into_iter().map(str::to_string).collect();
        assert_eq!(pass, want_pass, "{:?}", slices);
        assert_eq!(slices.get("total"), Some(&vec![2, 7]));
        assert_eq!(slices.get("tax"), Some(&vec![3, 7]));
        assert_eq!(slices.get("discount"), Some(&vec![4, 5, 7]));

        let cs = "public class T {\n    public OrderSummary Build(int total) {\n        var out = new OrderSummary();\n        out.Total = total;\n        out.Tax = total + 1;\n        return out;\n    }\n}";
        let (pass, slices) = extract_sut_field_slices("csharp", cs);
        let want_pass: BTreeSet<String> = ["Total"].into_iter().map(str::to_string).collect();
        assert_eq!(pass, want_pass, "{:?}", slices);
        assert_eq!(slices.get("Total"), Some(&vec![3, 5]));
        assert_eq!(slices.get("Tax"), Some(&vec![4, 5]));
    }
    #[test]
    fn compute_field_slice_keeps_self_referential_and_branch_mutations() {
        let code = "def calc(total, tax):\n    total = total * 2\n    if total < 0:\n        total = 0\n    out = {\"total\": total, \"tax\": tax}\n    return out\n";
        let (pass, slices) = extract_sut_field_slices("python", code);
        assert!(!pass.contains("total"), "{:?}", pass);
        assert!(pass.contains("tax"), "{:?}", pass);
        let total = slices.get("total").expect("total slice");
        for line in [1usize, 2, 3, 4, 5] {
            assert!(total.contains(&line), "{:?}", total);
        }
    }

    #[test]
    fn rust_tail_identifier_populates_return_fields() {
        let code = "pub fn build(total: i32) -> Out {\n    let mut out = Out::default();\n    out.total = total;\n    out\n}";
        let got = extract_sut_return_fields("rust", code);
        assert!(got.contains("total"), "{:?}", got);
    }

    #[test]
    fn identify_sut_ret_vars_kills_rust_and_ts_reassignment() {
        let rs = "fn test() {\n    let res = make();\n    res = dummy;\n    assert_eq!(res.total, 1);\n}\n";
        let vars = identify_sut_ret_vars("rust", rs, &symbols(&["make"]));
        assert!(!vars.contains("res"), "{:?}", vars);

        let ts = "test('x', () => {\n    let res = make();\n    res = dummy;\n    expect(res.total).toBe(1);\n});\n";
        let vars = identify_sut_ret_vars("typescript", ts, &symbols(&["make"]));
        assert!(!vars.contains("res"), "{:?}", vars);
    }

    #[test]
    fn sut_field_slices_recognize_typed_default_parameters() {
        let py = "def make(total: int, tax: int = 2):\n    out = {\"total\": total, \"tax\": tax}\n    return out\n";
        let (pass, _) = extract_sut_field_slices("python", py);
        assert!(pass.contains("total"), "{:?}", pass);
        assert!(pass.contains("tax"), "{:?}", pass);

        let py2 = "def make(total: Widget):\n    out = {\"total\": total, \"widget\": Widget}\n    return out\n";
        let (pass2, _) = extract_sut_field_slices("python", py2);
        assert!(pass2.contains("total"), "{:?}", pass2);
        assert!(!pass2.contains("widget"), "{:?}", pass2);
    }

    #[test]
    fn sut_field_slices_unwrap_common_return_wrappers() {
        let rs_ok = "pub fn build(total: i32) -> Result<Out, Err> {\n    let mut out = Out::default();\n    out.total = total;\n    Ok(out)\n}";
        let (_, rs_slices) = extract_sut_field_slices("rust", rs_ok);
        assert!(rs_slices.contains_key("total"), "{:?}", rs_slices);

        let rs_some = "pub fn build(total: i32) -> Option<Out> {\n    let mut out = Out::default();\n    out.total = total;\n    Some(out)\n}";
        let (_, rs_slices) = extract_sut_field_slices("rust", rs_some);
        assert!(rs_slices.contains_key("total"), "{:?}", rs_slices);

        let ts_as = "export function summarize(total: number) {\n    const out: any = {};\n    out.total = total;\n    return out as any;\n}";
        let (_, ts_slices) = extract_sut_field_slices("typescript", ts_as);
        assert!(ts_slices.contains_key("total"), "{:?}", ts_slices);

        let ts_tern = "export function summarize(total: number) {\n    const out: any = {};\n    out.total = total;\n    return total > 0 ? out : out;\n}";
        let (_, ts_slices) = extract_sut_field_slices("typescript", ts_tern);
        assert!(ts_slices.contains_key("total"), "{:?}", ts_slices);

        let cs = "public class T {\n    public OrderSummary Build(int total) {\n        var out = new OrderSummary();\n        out.Total = total;\n        return (OrderSummary)out;\n    }\n}";
        let (_, cs_slices) = extract_sut_field_slices("csharp", cs);
        assert!(cs_slices.contains_key("Total"), "{:?}", cs_slices);
    }

    #[test]
    fn sut_field_slices_track_augmented_and_compound_assignments() {
        let py = "def make(total):\n    out = {\"total\": 0}\n    out[\"total\"] += total\n    total += 1\n    out[\"tax\"] = total\n    return out\n";
        let (pass, slices) = extract_sut_field_slices("python", py);
        assert!(!pass.contains("total"), "{:?}", pass);
        assert!(slices.contains_key("total"), "{:?}", slices);
        assert!(slices.contains_key("tax"), "{:?}", slices);
        assert!(slices.get("total").unwrap().contains(&2), "{:?}", slices);

        let rs = "pub fn build(total: i32) -> Out {\n    let mut out = Out { total: 0, tax: 0 };\n    out.total += total;\n    total += 1;\n    out.tax = total;\n    out\n}";
        let (pass, slices) = extract_sut_field_slices("rust", rs);
        assert!(!pass.contains("total"), "{:?}", pass);
        assert!(slices.contains_key("total"), "{:?}", slices);
        assert!(slices.contains_key("tax"), "{:?}", slices);
        assert!(slices.get("total").unwrap().contains(&2), "{:?}", slices);

        let ts = "export function summarize(total: number) {\n    const out: any = {};\n    out.total += total;\n    total += 1;\n    out.tax = total;\n    return out;\n}";
        let (pass, slices) = extract_sut_field_slices("typescript", ts);
        assert!(!pass.contains("total"), "{:?}", pass);
        assert!(slices.contains_key("total"), "{:?}", slices);
        assert!(slices.contains_key("tax"), "{:?}", slices);
        assert!(slices.get("total").unwrap().contains(&2), "{:?}", slices);
    }
}
