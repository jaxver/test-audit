#![warn(clippy::all)]

use super::{
    cap_callees, collect_node_ranges_multi, extract_callee_tokens, is_skipped_build_dir,
    is_thin_wrapper, line_span, module_fields, named_noncomment, node_text, observer_queries,
    read_utf8_strip_bom, replace_ident, slice_without, sut_fields, taint::compute_taint_signals,
    take_resolved_observers, walk_tree_nodes, AssertionSite, DumpRecord, StaticSignals, SutEntry,
};
use crate::rules::ToolError;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use tree_sitter::{Node, Parser, Tree};

const SKIP_DIRS: &[&str] = &["target", "vendor", ".git"];
const NON_PROD_DIRS: &[&str] = &["tests", "benches", "examples", "target", "vendor"];

fn parse_rust_tree(src: &str) -> Option<Tree> {
    let mut parser = Parser::new();
    let lang = tree_sitter_rust::LANGUAGE;
    parser.set_language(&lang.into()).ok()?;
    parser.parse(src, None)
}

fn is_rust_source(path: &str) -> bool {
    path.ends_with(".rs") && !is_skipped_build_dir(path, SKIP_DIRS)
}

fn is_non_prod_rust(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').collect();
    if parts.iter().any(|p| NON_PROD_DIRS.contains(p)) {
        return true;
    }
    let name = parts.last().copied().unwrap_or(path);
    name.starts_with("test_") || name.ends_with("_test.rs")
}

fn is_rust_test_file_path(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').collect();
    if parts.contains(&"tests") {
        return true;
    }
    let name = parts.last().copied().unwrap_or(path);
    name.starts_with("test_") || name.ends_with("_test.rs")
}

/// Collect preceding `attribute_item` siblings of a node (tree-sitter-rust places attributes as siblings).
fn preceding_attributes<'t>(node: Node<'t>) -> Vec<Node<'t>> {
    let mut attrs = Vec::new();
    let mut prev = node.prev_sibling();
    while let Some(p) = prev {
        match p.kind() {
            "attribute_item" => attrs.push(p),
            "line_comment" | "block_comment" => {}
            _ => break,
        }
        prev = p.prev_sibling();
    }
    attrs.reverse();
    attrs
}

fn is_test_attr_text(text: &str) -> bool {
    let inner = text
        .trim()
        .strip_prefix("#[")
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or("")
        .trim();
    let path = inner.split('(').next().unwrap_or(inner).trim();
    if matches!(path, "rstest" | "test_case") {
        return true;
    }
    let last = path.rsplit("::").next().unwrap_or(path).trim();
    matches!(last, "test" | "wasm_bindgen_test" | "rstest" | "test_case")
}

fn is_cfg_test_attr(text: &str) -> bool {
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    compact.starts_with("#[cfg(") && compact.contains("test")
}

fn is_should_panic_attr(text: &str) -> bool {
    let inner = text
        .trim()
        .strip_prefix("#[")
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or("")
        .trim();
    let path = inner.split('(').next().unwrap_or(inner).trim();
    path.rsplit("::").next().unwrap_or(path) == "should_panic"
}

fn node_ident_name(node: Node, src: &str) -> Option<String> {
    node.child_by_field_name("name")
        .map(|n| node_text(&n, src).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn fn_start_byte_with_attrs(node: Node) -> usize {
    preceding_attributes(node)
        .first()
        .map_or(node.start_byte(), |a| a.start_byte())
}

fn fn_span_with_attrs(node: Node) -> [usize; 2] {
    let base = line_span(node);
    let start = preceding_attributes(node)
        .first()
        .map_or(base[0], |a| a.start_position().row + 1);
    [start, base[1].max(start)]
}

fn strip_rust_comments(src: &str, start: usize, end: usize, comments: &[(usize, usize)]) -> String {
    slice_without(src, start, end, comments)
}

fn cargo_test_selector(file_path: &str, test_id: &str) -> String {
    let norm = file_path.replace('\\', "/");
    if let Some(pos) = norm.find("/tests/") {
        let rest = &norm[pos + "/tests/".len()..];
        let stem = rest.strip_suffix(".rs").unwrap_or(rest).replace('/', "::");
        return format!("{stem}::{test_id}");
    }
    if let Some(rest) = norm.strip_prefix("tests/") {
        let stem = rest.strip_suffix(".rs").unwrap_or(rest).replace('/', "::");
        return format!("{stem}::{test_id}");
    }
    let after_src = if let Some(rest) = norm.strip_prefix("src/") {
        Some(rest)
    } else {
        norm.find("/src/").map(|pos| &norm[pos + "/src/".len()..])
    };
    if let Some(rest) = after_src {
        let stem = rest.strip_suffix(".rs").unwrap_or(rest);
        if stem == "lib" || stem == "main" {
            return test_id.to_string();
        }
        let mod_stem = stem.strip_suffix("/mod").unwrap_or(stem);
        let mod_path = mod_stem.replace('/', "::");
        return format!("{mod_path}::{test_id}");
    }
    format!("{norm}::{test_id}")
}

fn rust_module_path_from_file(path: &str) -> Vec<String> {
    let norm = path.replace('\\', "/");
    let after_src = if let Some(rest) = norm.strip_prefix("src/") {
        rest
    } else if let Some(pos) = norm.find("/src/") {
        &norm[pos + "/src/".len()..]
    } else {
        &norm
    };
    let stem = after_src.strip_suffix(".rs").unwrap_or(after_src);
    if stem == "lib" || stem == "main" {
        return Vec::new();
    }
    let stem = stem.strip_suffix("/mod").unwrap_or(stem);
    stem.split('/')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn expand_use_tree(node: Node, src: &str, prefix: &str, bindings: &mut HashMap<String, String>, wildcards: &mut Vec<String>) {
    match node.kind() {
        "scoped_identifier" => {
            let full = join_path(prefix, node_text(&node, src).trim());
            if let Some(local) = full.rsplit("::").next() {
                if !local.is_empty() && local != "self" {
                    bindings.insert(local.to_string(), full);
                }
            }
        }
        "identifier" => {
            let name = node_text(&node, src).trim();
            if name != "self" {
                let full = join_path(prefix, name);
                bindings.insert(name.to_string(), full);
            }
        }
        "use_as_clause" => {
            let path = node
                .child_by_field_name("path")
                .map(|p| join_path(prefix, node_text(&p, src).trim()));
            let alias = node
                .child_by_field_name("alias")
                .map(|a| node_text(&a, src).trim().to_string());
            if let (Some(full), Some(local)) = (path, alias) {
                if !local.is_empty() && local != "_" {
                    bindings.insert(local, full);
                }
            }
        }
        "use_wildcard" => {
            let base = node
                .named_child(0)
                .map(|c| join_path(prefix, node_text(&c, src).trim()))
                .unwrap_or_else(|| prefix.to_string());
            if !base.is_empty() {
                wildcards.push(base);
            }
        }
        "scoped_use_list" => {
            let new_prefix = node
                .child_by_field_name("path")
                .map(|p| join_path(prefix, node_text(&p, src).trim()))
                .unwrap_or_else(|| prefix.to_string());
            if let Some(list) = node.child_by_field_name("list") {
                for item in named_noncomment(list) {
                    expand_use_tree(item, src, &new_prefix, bindings, wildcards);
                }
            }
        }
        "use_list" => {
            for item in named_noncomment(node) {
                expand_use_tree(item, src, prefix, bindings, wildcards);
            }
        }
        "crate" | "super" | "self" => {}
        _ => {
            for item in named_noncomment(node) {
                expand_use_tree(item, src, prefix, bindings, wildcards);
            }
        }
    }
}

fn join_path(prefix: &str, seg: &str) -> String {
    let seg = seg.trim();
    if prefix.is_empty() {
        seg.to_string()
    } else if seg.is_empty() || seg == "self" {
        prefix.to_string()
    } else {
        format!("{prefix}::{seg}")
    }
}

fn collect_uses(container: Node, src: &str, bindings: &mut HashMap<String, String>, wildcards: &mut Vec<String>) {
    for child in named_noncomment(container) {
        if child.kind() == "use_declaration" {
            if let Some(arg) = child.child_by_field_name("argument") {
                expand_use_tree(arg, src, "", bindings, wildcards);
            }
        }
    }
}

struct RustSymbol {
    path: String,
    symbol: String,
    code: String,
    line_span: [usize; 2],
}

struct RustProdIndex {
    symbols: Vec<RustSymbol>,
    /// (file_path, symbol_name) -> symbol id
    file_top: HashMap<String, HashMap<String, usize>>,
    /// (file_path, TypeName) -> method_name -> symbol id
    file_methods: HashMap<(String, String), HashMap<String, usize>>,
    /// module path string (e.g. "foo::bar") -> file paths
    mod_to_files: HashMap<String, Vec<String>>,
    /// simple type name -> (file_path, TypeName, sym_id)
    types_by_name: HashMap<String, Vec<(String, String, usize)>>,
    /// simple free fn name -> sym ids
    fns_by_name: HashMap<String, Vec<usize>>,
}

impl RustProdIndex {
    fn build(root: &Path, all_files: &[String]) -> Result<Self, ToolError> {
        let mut idx = Self {
            symbols: Vec::new(),
            file_top: HashMap::new(),
            file_methods: HashMap::new(),
            mod_to_files: HashMap::new(),
            types_by_name: HashMap::new(),
            fns_by_name: HashMap::new(),
        };
        for path in all_files {
            if !is_rust_source(path) || is_non_prod_rust(path) {
                continue;
            }
            let src = read_utf8_strip_bom(root, path)?;
            let Some(tree) = parse_rust_tree(&src) else {
                continue;
            };
            let comments = collect_node_ranges_multi(tree.root_node(), &["line_comment", "block_comment"]);
            let mod_path = rust_module_path_from_file(path).join("::");
            idx.mod_to_files.entry(mod_path).or_default().push(path.clone());
            idx.index_container(tree.root_node(), &src, path, &comments, "");
        }
        Ok(idx)
    }

    fn add_symbol(&mut self, path: &str, symbol: String, code: String, span: [usize; 2]) -> usize {
        let id = self.symbols.len();
        self.symbols.push(RustSymbol {
            path: path.to_string(),
            symbol,
            code,
            line_span: span,
        });
        id
    }

    fn index_container(
        &mut self,
        container: Node,
        src: &str,
        path: &str,
        comments: &[(usize, usize)],
        mod_prefix: &str,
    ) {
        for child in named_noncomment(container) {
            let attrs = preceding_attributes(child);
            if attrs.iter().any(|a| is_cfg_test_attr(node_text(a, src))) {
                continue;
            }
            match child.kind() {
                "function_item" => {
                    if attrs.iter().any(|a| is_test_attr_text(node_text(a, src))) {
                        continue;
                    }
                    let Some(name) = node_ident_name(child, src) else {
                        continue;
                    };
                    let code = strip_rust_comments(src, child.start_byte(), child.end_byte(), comments);
                    let display = if mod_prefix.is_empty() {
                        name.clone()
                    } else {
                        format!("{mod_prefix}::{name}")
                    };
                    let id = self.add_symbol(path, display, code, line_span(child));
                    self.file_top.entry(path.to_string()).or_default().entry(name.clone()).or_insert(id);
                    self.fns_by_name.entry(name).or_default().push(id);
                }
                "struct_item" | "enum_item" | "trait_item" => {
                    let Some(name) = node_ident_name(child, src) else {
                        continue;
                    };
                    let code = strip_rust_comments(src, child.start_byte(), child.end_byte(), comments);
                    let display = if mod_prefix.is_empty() {
                        name.clone()
                    } else {
                        format!("{mod_prefix}::{name}")
                    };
                    let id = self.add_symbol(path, display, code, line_span(child));
                    self.file_top.entry(path.to_string()).or_default().entry(name.clone()).or_insert(id);
                    self.types_by_name
                        .entry(name.clone())
                        .or_default()
                        .push((path.to_string(), name, id));
                }
                "impl_item" => {
                    let type_name = child
                        .child_by_field_name("type")
                        .map(|t| rust_base_type_name(node_text(&t, src)))
                        .unwrap_or_default();
                    if type_name.is_empty() {
                        continue;
                    }
                    if let Some(body) = child.child_by_field_name("body") {
                        for item in named_noncomment(body) {
                            if item.kind() != "function_item" {
                                continue;
                            }
                            let Some(mname) = node_ident_name(item, src) else {
                                continue;
                            };
                            let code = strip_rust_comments(src, item.start_byte(), item.end_byte(), comments);
                            let sym = format!("{type_name}.{mname}");
                            let id = self.add_symbol(path, sym, code, line_span(item));
                            self.file_methods
                                .entry((path.to_string(), type_name.clone()))
                                .or_default()
                                .entry(mname)
                                .or_insert(id);
                        }
                    }
                }
                "mod_item" => {
                    if let (Some(name), Some(body)) = (node_ident_name(child, src), child.child_by_field_name("body")) {
                        let next_prefix = if mod_prefix.is_empty() {
                            name
                        } else {
                            format!("{mod_prefix}::{name}")
                        };
                        self.index_container(body, src, path, comments, &next_prefix);
                    }
                }
                _ => {}
            }
        }
    }

    fn resolve_symbol_in_file(&self, file: &str, name: &str) -> Option<usize> {
        self.file_top.get(file).and_then(|m| m.get(name)).copied()
    }

    fn resolve_method_in_file(&self, file: &str, ty: &str, method: &str) -> Option<usize> {
        self.file_methods
            .get(&(file.to_string(), ty.to_string()))
            .and_then(|m| m.get(method))
            .copied()
    }

    fn resolve_full_path(&self, current_file: &str, full_path: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let clean = full_path
            .strip_prefix("crate::")
            .or_else(|| full_path.strip_prefix("::"))
            .unwrap_or(full_path);
        let parts: Vec<&str> = clean.split("::").filter(|s| !s.is_empty()).collect();
        if parts.is_empty() {
            return out;
        }
        // Check `super::sym` or `super::Type::method` in same file
        if parts[0] == "super" && parts.len() >= 2 {
            if let Some(id) = self.resolve_symbol_in_file(current_file, parts[1]) {
                out.push(id);
            }
            if parts.len() >= 3 {
                if let Some(mid) = self.resolve_method_in_file(current_file, parts[1], parts[2]) {
                    out.push(mid);
                }
            }
            if !out.is_empty() {
                return out;
            }
        }
        // Drop crate name prefix if it didn't match directly
        for start in 0..parts.len().min(2) {
            let slice = &parts[start..];
            for k in (0..slice.len()).rev() {
                let mod_key = slice[..k].join("::");
                let rem = &slice[k..];
                if let Some(files) = self.mod_to_files.get(&mod_key) {
                    for f in files {
                        if rem.len() == 1 {
                            if let Some(id) = self.resolve_symbol_in_file(f, rem[0]) {
                                out.push(id);
                            }
                        } else if rem.len() >= 2 {
                            if let Some(mid) = self.resolve_method_in_file(f, rem[0], rem[1]) {
                                out.push(mid);
                            }
                            if let Some(id) = self.resolve_symbol_in_file(f, rem[0]) {
                                out.push(id);
                            }
                        }
                    }
                    if !out.is_empty() {
                        return out;
                    }
                }
            }
        }
        out
    }
}

fn rust_base_type_name(raw: &str) -> String {
    let s = raw.trim().trim_start_matches('&').trim_start_matches("mut ").trim();
    let no_gen = s.split('<').next().unwrap_or(s);
    no_gen.rsplit("::").next().unwrap_or(no_gen).trim().to_string()
}

struct RustTestRaw {
    file_path: String,
    test_id: String,
    test_selector: String,
    span: [usize; 2],
    normalized: String,
    inlined_helpers: Vec<String>,
    helper_line_spans: Vec<[usize; 2]>,
    fn_text: String,
    body_node_calls: Vec<String>,
    scoped_calls: Vec<String>,
    method_calls: Vec<(String, String)>,
    struct_lits: Vec<String>,
    var_types: HashMap<String, String>,
    bindings: HashMap<String, String>,
    wildcards: Vec<String>,
    signals: StaticSignals,
    assertion_sites: Vec<AssertionSite>,
}

fn helper_is_candidate(name: &str, body_text: &str) -> bool {
    let lname = name.to_lowercase();
    if ["assert", "check", "verify", "expect", "helper", "setup", "make_", "build_", "fixture"]
        .iter()
        .any(|k| lname.contains(k))
    {
        return true;
    }
    ["assert!", "assert_eq!", "assert_ne!", "assert_matches!", "panic!", ".unwrap(", ".expect("]
        .iter()
        .any(|k| body_text.contains(k))
}

pub(super) fn recompute_rust_static_signals(test_code: &str, helpers_text: &[String]) -> Option<StaticSignals> {
    let mut parser = tree_sitter::Parser::new();
    parser.set_language(&tree_sitter_rust::LANGUAGE.into()).ok()?;
    let tree = parser.parse(test_code, None)?;
    let root = tree.root_node();
    let mut attrs: Vec<Node> = Vec::new();
    let mut target = root;
    for n in walk_tree_nodes(root) {
        if n.kind() == "attribute_item" {
            attrs.push(n);
        } else if n.kind() == "function_item" {
            target = n;
            break;
        }
    }
    Some(collect_rust_signals(target, helpers_text, &attrs, test_code))
}

fn collect_rust_signals(fn_node: Node, helpers_text: &[String], attrs: &[Node], src: &str) -> StaticSignals {
    let mut assertions = 0usize;
    let mut mock_setups = 0usize;
    let mut mock_verifies = 0usize;
    let mut cannot_fail = false;

    if attrs.iter().any(|a| is_should_panic_attr(node_text(a, src))) {
        assertions += 1;
    }

    for n in walk_tree_nodes(fn_node) {
        match n.kind() {
            "macro_invocation" => {
                let mname = n
                    .child_by_field_name("macro")
                    .map(|m| node_text(&m, src).trim().to_string())
                    .unwrap_or_default();
                let short = mname.rsplit("::").next().unwrap_or(&mname);
                if matches!(
                    short,
                    "assert"
                        | "assert_eq"
                        | "assert_ne"
                        | "debug_assert"
                        | "debug_assert_eq"
                        | "debug_assert_ne"
                        | "assert_matches"
                        | "panic"
                        | "prop_assert"
                        | "prop_assert_eq"
                        | "prop_assert_ne"
                ) {
                    assertions += 1;
                    if let Some(tt) = named_noncomment(n).into_iter().find(|c| c.kind() == "token_tree") {
                        let inner = node_text(&tt, src)
                            .trim()
                            .trim_start_matches('(')
                            .trim_end_matches(')')
                            .trim();
                        if short == "assert" && inner == "true" {
                            cannot_fail = true;
                        } else if matches!(short, "assert_eq" | "debug_assert_eq") {
                            if let Some((lhs, rhs)) = split_top_level_comma(inner) {
                                if !lhs.is_empty() && lhs == rhs {
                                    cannot_fail = true;
                                }
                            }
                        }
                    }
                }
            }
            "call_expression" => {
                if let Some(func) = n.child_by_field_name("function") {
                    let ftxt = node_text(&func, src).trim();
                    if func.kind() == "field_expression" {
                        let field = func
                            .child_by_field_name("field")
                            .map(|f| node_text(&f, src).trim())
                            .unwrap_or("");
                        if matches!(field, "unwrap" | "expect" | "unwrap_err" | "expect_err") {
                            // Do not inflate static_signals.assertions with panic/unwrap plumbing.
                        } else if field.starts_with("expect_") {
                            mock_setups += 1;
                        } else if matches!(field, "times" | "checkpoint" | "received_requests" | "assert_hits" | "verify") {
                            mock_verifies += 1;
                        }
                    } else if ftxt.contains("Mock::given")
                        || ftxt.contains("mockito::mock")
                        || (ftxt.contains("Mock") && ftxt.ends_with("::new"))
                        || ftxt.contains("MockServer")
                    {
                        mock_setups += 1;
                    }
                }
            }
            _ => {}
        }
    }

    for h in helpers_text {
        assertions += h.matches("assert!").count()
            + h.matches("assert_eq!").count()
            + h.matches("assert_ne!").count()
            + h.matches("panic!").count();
    }

    StaticSignals {
        assertions,
        mock_setups,
        mock_verifies,
        cannot_fail,
        rules: Vec::new(),
    }
}

fn split_top_level_comma(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut prev = '\0';
    for (idx, ch) in s.char_indices() {
        if ch == '"' && prev != '\\' {
            in_str = !in_str;
        } else if !in_str {
            match ch {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                ',' if depth == 0 => {
                    let lhs = s[..idx].trim();
                    let rest = s[idx + 1..].trim();
                    // Ignore optional 3rd format-message arg if there is a 2nd comma
                    let rhs = if let Some((second, _)) = split_top_level_comma_inner(rest) {
                        second
                    } else {
                        rest
                    };
                    return Some((lhs, rhs));
                }
                _ => {}
            }
        }
        prev = ch;
    }
    None
}

fn split_top_level_comma_inner(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut prev = '\0';
    for (idx, ch) in s.char_indices() {
        if ch == '"' && prev != '\\' {
            in_str = !in_str;
        } else if !in_str {
            match ch {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                ',' if depth == 0 => return Some((s[..idx].trim(), s[idx + 1..].trim())),
                _ => {}
            }
        }
        prev = ch;
    }
    None
}

struct RustCallInfo {
    free_calls: Vec<String>,
    scoped_calls: Vec<String>,
    method_calls: Vec<(String, String)>,
    struct_lits: Vec<String>,
    var_types: HashMap<String, String>,
}

fn extract_calls_and_types(fn_node: Node, src: &str) -> RustCallInfo {
    let mut free_calls = Vec::new();
    let mut scoped_calls = Vec::new();
    let mut method_calls = Vec::new();
    let mut struct_lits = Vec::new();
    let mut var_types: HashMap<String, String> = HashMap::new();

    for n in walk_tree_nodes(fn_node) {
        match n.kind() {
            "let_declaration" => {
                let pat_name = n
                    .child_by_field_name("pattern")
                    .map(|p| node_text(&p, src).trim().trim_start_matches("mut ").trim().to_string());
                let declared = n
                    .child_by_field_name("type")
                    .map(|t| rust_base_type_name(node_text(&t, src)));
                let inferred = n.child_by_field_name("value").and_then(|v| infer_rust_expr_type(v, src));
                if let Some(var) = pat_name {
                    if let Some(ty) = declared.or(inferred).filter(|t| !t.is_empty()) {
                        var_types.insert(var, ty);
                    }
                }
            }
            "call_expression" => {
                if let Some(func) = n.child_by_field_name("function") {
                    match func.kind() {
                        "identifier" => free_calls.push(node_text(&func, src).trim().to_string()),
                        "scoped_identifier" => scoped_calls.push(node_text(&func, src).trim().to_string()),
                        "field_expression" => {
                            let recv = func
                                .child_by_field_name("value")
                                .map(|v| node_text(&v, src).trim().to_string())
                                .unwrap_or_default();
                            let field = func
                                .child_by_field_name("field")
                                .map(|f| node_text(&f, src).trim().to_string())
                                .unwrap_or_default();
                            if !recv.is_empty() && !field.is_empty() {
                                method_calls.push((recv, field));
                            }
                        }
                        _ => {}
                    }
                }
            }
            "struct_expression" => {
                if let Some(name) = n.child_by_field_name("name") {
                    let ty = rust_base_type_name(node_text(&name, src));
                    if !ty.is_empty() {
                        struct_lits.push(ty);
                    }
                }
            }
            "macro_invocation" => {
                if let Some(tt) = named_noncomment(n).into_iter().find(|c| c.kind() == "token_tree") {
                    extract_calls_from_token_tree(
                        node_text(&tt, src),
                        &mut free_calls,
                        &mut scoped_calls,
                        &mut method_calls,
                    );
                }
            }
            _ => {}
        }
    }
    RustCallInfo {
        free_calls,
        scoped_calls,
        method_calls,
        struct_lits,
        var_types,
    }
}

/// Extract `foo(`, `Type::bar(`, and `recv.method(` call patterns inside macro token trees
/// such as `assert_eq!(double(3), 6)`.
fn extract_calls_from_token_tree(
    text: &str,
    free_calls: &mut Vec<String>,
    scoped_calls: &mut Vec<String>,
    method_calls: &mut Vec<(String, String)>,
) {
    #[derive(Clone, Debug)]
    enum Tok {
        Ident(String),
        ColonColon,
        Dot,
        LParen,
        Other,
    }
    let bytes = text.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            toks.push(Tok::Other);
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Tok::Ident(text[start..i].to_string()));
        } else if b == b':' && i + 1 < bytes.len() && bytes[i + 1] == b':' {
            toks.push(Tok::ColonColon);
            i += 2;
        } else if b == b'.' {
            toks.push(Tok::Dot);
            i += 1;
        } else if b == b'(' {
            toks.push(Tok::LParen);
            i += 1;
        } else if b.is_ascii_whitespace() {
            i += 1;
        } else {
            toks.push(Tok::Other);
            i += 1;
        }
    }

    let mut k = 0usize;
    while k < toks.len() {
        if let Tok::Ident(ref name) = toks[k] {
            if k + 2 < toks.len() && matches!(toks[k + 1], Tok::ColonColon) {
                let mut parts = vec![name.clone()];
                let mut j = k + 1;
                while j + 1 < toks.len() && matches!(toks[j], Tok::ColonColon) {
                    if let Tok::Ident(ref seg) = toks[j + 1] {
                        parts.push(seg.clone());
                        j += 2;
                    } else {
                        break;
                    }
                }
                if j < toks.len() && matches!(toks[j], Tok::LParen) && parts.len() >= 2 {
                    scoped_calls.push(parts.join("::"));
                    k = j + 1;
                    continue;
                }
                k = j;
                continue;
            }
            if k + 3 < toks.len() && matches!(toks[k + 1], Tok::Dot) {
                if let (Tok::Ident(ref method), Tok::LParen) = (&toks[k + 2], &toks[k + 3]) {
                    method_calls.push((name.clone(), method.clone()));
                    k += 4;
                    continue;
                }
            }
            if k + 1 < toks.len() && matches!(toks[k + 1], Tok::LParen) {
                free_calls.push(name.clone());
                k += 2;
                continue;
            }
        }
        k += 1;
    }
}

fn infer_rust_expr_type(expr: Node, src: &str) -> Option<String> {
    match expr.kind() {
        "struct_expression" => expr
            .child_by_field_name("name")
            .map(|n| rust_base_type_name(node_text(&n, src))),
        "try_expression" | "await_expression" | "reference_expression" | "parenthesized_expression" => {
            named_noncomment(expr)
                .into_iter()
                .next()
                .and_then(|inner| infer_rust_expr_type(inner, src))
        }
        "call_expression" => {
            let func = expr.child_by_field_name("function")?;
            if func.kind() == "field_expression" {
                let field = func
                    .child_by_field_name("field")
                    .map(|f| node_text(&f, src).trim())
                    .unwrap_or("");
                if matches!(field, "unwrap" | "expect" | "unwrap_or_default" | "clone" | "ok" | "as_ref" | "as_mut") {
                    if let Some(recv) = func.child_by_field_name("value") {
                        return infer_rust_expr_type(recv, src);
                    }
                }
            }
            if func.kind() == "identifier" {
                let nm = node_text(&func, src).trim();
                if matches!(nm, "Ok" | "Some") {
                    if let Some(args) = expr.child_by_field_name("arguments") {
                        return named_noncomment(args)
                            .into_iter()
                            .next()
                            .and_then(|inner| infer_rust_expr_type(inner, src));
                    }
                }
            }
            if func.kind() == "scoped_identifier" {
                let txt = node_text(&func, src).trim();
                let parts: Vec<&str> = txt.split("::").collect();
                if parts.len() >= 2 {
                    let ty = parts[parts.len() - 2];
                    if ty.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                        return Some(rust_base_type_name(ty));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_rust_tests_in_container(
    container: Node,
    src: &str,
    path: &str,
    comments: &[(usize, usize)],
    mod_stack: &[String],
    in_cfg_test: bool,
    outer_bindings: &HashMap<String, String>,
    outer_wildcards: &[String],
    out: &mut Vec<RustTestRaw>,
) {
    let mut bindings = outer_bindings.clone();
    let mut wildcards = outer_wildcards.to_vec();
    collect_uses(container, src, &mut bindings, &mut wildcards);

    // Local non-test helper functions inside this container
    let mut local_helpers: HashMap<String, (Node, Vec<String>)> = HashMap::new();
    let children = named_noncomment(container);
    for child in &children {
        if child.kind() == "function_item" {
            let attrs = preceding_attributes(*child);
            if attrs.iter().any(|a| is_test_attr_text(node_text(a, src))) {
                continue;
            }
            if let Some(name) = node_ident_name(*child, src) {
                let info = extract_calls_and_types(*child, src);
                local_helpers.insert(name, (*child, info.free_calls));
            }
        }
    }

    let is_test_file = is_rust_test_file_path(path);
    for child in children {
        let attrs = preceding_attributes(child);
        match child.kind() {
            "mod_item" => {
                if let (Some(name), Some(body)) = (node_ident_name(child, src), child.child_by_field_name("body")) {
                    let next_cfg_test = in_cfg_test || attrs.iter().any(|a| is_cfg_test_attr(node_text(a, src)));
                    let mut next_stack = mod_stack.to_vec();
                    next_stack.push(name);
                    collect_rust_tests_in_container(
                        body,
                        src,
                        path,
                        comments,
                        &next_stack,
                        next_cfg_test,
                        &bindings,
                        &wildcards,
                        out,
                    );
                }
            }
            "function_item" => {
                if !attrs.iter().any(|a| is_test_attr_text(node_text(a, src))) {
                    continue;
                }
                if !in_cfg_test && !is_test_file {
                    // Standalone #[test] in src/ is still a valid Rust unit test
                }
                let Some(fn_name) = node_ident_name(child, src) else {
                    continue;
                };
                let test_id = if mod_stack.is_empty() {
                    fn_name.clone()
                } else {
                    format!("{}::{fn_name}", mod_stack.join("::"))
                };
                let test_selector = cargo_test_selector(path, &test_id);
                let start_b = fn_start_byte_with_attrs(child);
                let raw_code = strip_rust_comments(src, start_b, child.end_byte(), comments);
                let normalized = replace_ident(&raw_code, &fn_name, "test_fn");
                let RustCallInfo {
                    free_calls,
                    scoped_calls,
                    method_calls,
                    struct_lits,
                    var_types,
                } = extract_calls_and_types(child, src);

                // Collect transitive helper functions in same module/file
                let mut inlined_helpers = Vec::new();
                let mut helper_line_spans: Vec<[usize; 2]> = Vec::new();
                let mut seen: HashSet<String> = HashSet::new();
                let mut queue: VecDeque<String> = free_calls.iter().cloned().collect();
                while let Some(cname) = queue.pop_front() {
                    if !seen.insert(cname.clone()) {
                        continue;
                    }
                    if let Some((hnode, hcalls)) = local_helpers.get(&cname) {
                        let hraw = strip_rust_comments(src, hnode.start_byte(), hnode.end_byte(), comments);
                        if helper_is_candidate(&cname, &hraw) {
                            inlined_helpers.push(replace_ident(&hraw, &fn_name, "test_fn"));
                            helper_line_spans.push([hnode.start_position().row + 1, hnode.end_position().row + 1]);
                            for sub in hcalls {
                                queue.push_back(sub.clone());
                            }
                        }
                    }
                }
                let signals = collect_rust_signals(child, &inlined_helpers, &attrs, src);
                let span = fn_span_with_attrs(child);
                out.push(RustTestRaw {
                    file_path: path.to_string(),
                    test_id,
                    test_selector,
                    span,
                    normalized,
                    inlined_helpers,
                    helper_line_spans,
                    fn_text: fn_name,
                    body_node_calls: free_calls,
                    scoped_calls,
                    method_calls,
                    struct_lits,
                    var_types,
                    bindings: bindings.clone(),
                    wildcards: wildcards.clone(),
                    signals,
                    assertion_sites: Vec::new(),
                });
            }
            _ => {}
        }
    }
}

fn resolve_rust_test(raw: &RustTestRaw, idx: &RustProdIndex) -> (Vec<SutEntry>, HashMap<(String, String), usize>) {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    let mut add = |id: usize| {
        *counts.entry(id).or_insert(0) += 1;
    };
    let has_super_glob = raw.wildcards.iter().any(|w| w == "super" || w.ends_with("::super"));

    // 1. Free calls
    for name in &raw.body_node_calls {
        if name == &raw.fn_text {
            continue;
        }
        if let Some(target) = raw.bindings.get(name) {
            for id in idx.resolve_full_path(&raw.file_path, target) {
                add(id);
            }
        } else if has_super_glob {
            if let Some(id) = idx.resolve_symbol_in_file(&raw.file_path, name) {
                add(id);
            }
        } else {
            for w in &raw.wildcards {
                for id in idx.resolve_full_path(&raw.file_path, &format!("{w}::{name}")) {
                    add(id);
                }
            }
            if let Some(ids) = idx.fns_by_name.get(name) {
                if ids.len() == 1 {
                    add(ids[0]);
                }
            }
        }
    }

    // 2. Scoped calls (Type::method, super::foo, crate::mod::fn)
    for sc in &raw.scoped_calls {
        let expanded = if let Some((head, rest)) = sc.split_once("::") {
            raw.bindings
                .get(head)
                .map(|t| format!("{t}::{rest}"))
                .unwrap_or_else(|| sc.clone())
        } else {
            sc.clone()
        };
        let resolved = idx.resolve_full_path(&raw.file_path, &expanded);
        if !resolved.is_empty() {
            for id in resolved {
                add(id);
            }
            continue;
        }
        // Fallback: associated call `Type::method` where `Type` is in scope
        let parts: Vec<&str> = expanded.split("::").collect();
        if parts.len() == 2 {
            let (ty, method) = (parts[0], parts[1]);
            if has_super_glob {
                if let Some(mid) = idx.resolve_method_in_file(&raw.file_path, ty, method) {
                    add(mid);
                    continue;
                }
            }
            if let Some(entries) = idx.types_by_name.get(ty) {
                if entries.len() == 1 {
                    let (ref tfile, ref tname, tid) = entries[0];
                    if let Some(mid) = idx.resolve_method_in_file(tfile, tname, method) {
                        add(mid);
                    } else {
                        add(tid);
                    }
                }
            }
        }
    }

    // 3. Method calls on typed locals
    for (recv, method) in &raw.method_calls {
        let clean_recv = recv.trim_start_matches('&').trim_start_matches("mut ").trim();
        let Some(ty) = raw.var_types.get(clean_recv) else {
            continue;
        };
        if let Some(target) = raw.bindings.get(ty) {
            let resolved = idx.resolve_full_path(&raw.file_path, &format!("{target}::{method}"));
            if !resolved.is_empty() {
                for id in resolved {
                    add(id);
                }
                continue;
            }
        }
        if has_super_glob {
            if let Some(mid) = idx.resolve_method_in_file(&raw.file_path, ty, method) {
                add(mid);
                continue;
            }
        }
        if let Some(entries) = idx.types_by_name.get(ty) {
            if entries.len() == 1 {
                let (ref tfile, ref tname, _) = entries[0];
                if let Some(mid) = idx.resolve_method_in_file(tfile, tname, method) {
                    add(mid);
                }
            }
        }
    }

    // 4. Struct literals
    for ty in &raw.struct_lits {
        if let Some(target) = raw.bindings.get(ty) {
            for id in idx.resolve_full_path(&raw.file_path, target) {
                add(id);
            }
        } else if has_super_glob {
            if let Some(id) = idx.resolve_symbol_in_file(&raw.file_path, ty) {
                add(id);
            }
        }
    }

    let mut map: HashMap<(String, String), SutEntry> = HashMap::new();
    let mut key_counts: HashMap<(String, String), usize> = HashMap::new();
    for (id, cnt) in counts {
        let sym = &idx.symbols[id];
        let key = (sym.path.clone(), sym.symbol.clone());
        *key_counts.entry(key.clone()).or_insert(0) += cnt;
        map.entry(key).or_insert_with(|| SutEntry {
            path: sym.path.clone(),
            symbol: sym.symbol.clone(),
            code: sym.code.clone(),
            line_span: sym.line_span,
        });
    }
    let mut out: Vec<SutEntry> = map.into_values().collect();
    out.sort_by(|a, b| (a.path.as_str(), a.symbol.as_str()).cmp(&(b.path.as_str(), b.symbol.as_str())));
    (out, key_counts)
}

#[allow(dead_code)]
pub(super) fn collect_records(
    root: &Path,
    repo_id: &str,
    all_files: &[String],
) -> Result<Vec<DumpRecord>, ToolError> {
    collect_records_filtered(root, repo_id, all_files, None, None)
}

pub(super) fn collect_records_filtered(
    root: &Path,
    repo_id: &str,
    all_files: &[String],
    target_tests: Option<&HashSet<String>>,
    extra_prod: Option<&HashSet<String>>,
) -> Result<Vec<DumpRecord>, ToolError> {
    let filtered_files: Vec<String>;
    let index_files: &[String] = match target_tests {
        Some(tset) => {
            let mut dirs: HashSet<String> = HashSet::new();
            for p in tset.iter().filter(|p| p.ends_with(".rs")) {
                if let Some((parent, _)) = p.rsplit_once('/') {
                    dirs.insert(parent.to_string());
                    if let Some((gp, _)) = parent.rsplit_once('/') {
                        dirs.insert(gp.to_string());
                    }
                } else {
                    dirs.insert(String::new());
                }
            }
            filtered_files = all_files
                .iter()
                .filter(|p| {
                    if !is_rust_source(p) || crate::diff::is_generated_or_ignored_path(p) {
                        return false;
                    }
                    if tset.contains(*p) || extra_prod.is_some_and(|ep| ep.contains(*p)) {
                        return true;
                    }
                    dirs.iter().any(|d| d.is_empty() || p.starts_with(&format!("{d}/")))
                })
                .cloned()
                .collect();
            &filtered_files
        }
        None => all_files,
    };
    let idx = RustProdIndex::build(root, index_files)?;
    let mut raw_tests: Vec<RustTestRaw> = Vec::new();
    for path in all_files {
        if !is_rust_source(path) {
            continue;
        }
        if let Some(tset) = target_tests {
            if !tset.contains(path) {
                continue;
            }
        }
        let src = read_utf8_strip_bom(root, path)?;
        let Some(tree) = parse_rust_tree(&src) else {
            continue;
        };
        let comments = collect_node_ranges_multi(tree.root_node(), &["line_comment", "block_comment"]);
        let start_len = raw_tests.len();
        collect_rust_tests_in_container(
            tree.root_node(),
            &src,
            path,
            &comments,
            &[],
            false,
            &HashMap::new(),
            &[],
            &mut raw_tests,
        );
        let assert_root = tree.root_node();
        let assert_helpers = super::collect_assertion_helpers("rust", assert_root, &src);
        for raw in &mut raw_tests[start_len..] {
            let span = raw.span;
            raw.assertion_sites = super::extract_assertion_sites_in_tree(
                "rust",
                path,
                &src,
                assert_root,
                span,
                &assert_helpers,
            );
        }
    }

    let mut records = Vec::with_capacity(raw_tests.len());
    for raw in &raw_tests {
        let (mut resolved_sut, sut_counts) = resolve_rust_test(raw, &idx);
        let mut raw_callees: Vec<SutEntry> = Vec::new();
        for entry in &resolved_sut {
            if !is_thin_wrapper(&entry.code) {
                continue;
            }
            let owner_ty = entry.symbol.split_once('.').map(|(t, _)| t);
            for tok in extract_callee_tokens(&entry.code) {
                if entry.symbol == tok || entry.symbol.ends_with(&format!(".{tok}")) {
                    continue;
                }
                let mut hit_id: Option<usize> = None;
                if let Some(ty) = owner_ty {
                    hit_id = idx.resolve_method_in_file(&entry.path, ty, &tok);
                }
                if hit_id.is_none() {
                    hit_id = idx.resolve_symbol_in_file(&entry.path, &tok);
                }
                if hit_id.is_none() {
                    if let Some(target) = raw.bindings.get(&tok) {
                        hit_id = idx.resolve_full_path(&entry.path, target).into_iter().next();
                    }
                }
                if let Some(cid) = hit_id {
                    let sym = &idx.symbols[cid];
                    raw_callees.push(SutEntry {
                        path: sym.path.clone(),
                        symbol: sym.symbol.clone(),
                        code: sym.code.clone(),
                        line_span: sym.line_span,
                    });
                }
            }
        }
        let queries = observer_queries(&raw.normalized, &resolved_sut, &raw_callees, &["assert"]);
        raw_callees.extend(take_resolved_observers(&mut resolved_sut, &queries));
        for q in queries {
            for entry in &resolved_sut {
                let owner_ty = entry.symbol.split_once('.').map(|(t, _)| t);
                let mut hit_id = owner_ty.and_then(|ty| idx.resolve_method_in_file(&entry.path, ty, &q));
                if hit_id.is_none() {
                    hit_id = idx.resolve_symbol_in_file(&entry.path, &q);
                }
                if hit_id.is_none() {
                    hit_id = idx
                        .symbols
                        .iter()
                        .position(|s| s.path == entry.path && s.symbol.ends_with(&format!(".{q}")));
                }
                if let Some(cid) = hit_id {
                    let sym = &idx.symbols[cid];
                    raw_callees.push(SutEntry {
                        path: sym.path.clone(),
                        symbol: sym.symbol.clone(),
                        code: sym.code.clone(),
                        line_span: sym.line_span,
                    });
                }
            }
        }
        let resolved_sut_callees = cap_callees(&resolved_sut, raw_callees);
        let (module_ids, module_id, module_resolved) = module_fields(&resolved_sut, &raw.file_path);
        let (sut_file_path, sut_line_span) =
            sut_fields(&resolved_sut, &sut_counts, &module_id, module_resolved);
        let taint_signals = compute_taint_signals(
            "rust",
            &raw.normalized,
            &raw.inlined_helpers,
            &resolved_sut,
            &resolved_sut_callees,
            sut_file_path.as_deref(),
            &raw.signals,
        );
        records.push(DumpRecord {
            schema_version: 2,
            extractor_version: crate::dump::CURRENT_EXTRACTOR_VERSION.to_string(),
            repo_id: repo_id.to_string(),
            test_id: raw.test_id.clone(),
            test_selector: raw.test_selector.clone(),
            language: "rust".into(),
            file_path: raw.file_path.clone(),
            span: raw.span,
            test_code_normalized: raw.normalized.clone(),
            inlined_helpers: raw.inlined_helpers.clone(),
            helper_line_spans: raw.helper_line_spans.clone(),
            diff_reason: None,
            resolved_sut,
            resolved_sut_callees,
            module_ids,
            module_id,
            module_resolved,
            sut_file_path,
            sut_line_span,
            static_signals: raw.signals.clone(),
            taint_signals,
            assertion_sites: raw.assertion_sites.clone(),
        });
    }
    Ok(records)
}

pub(super) fn extract_records_from_str(file_path: &str, src: &str, repo_id: &str) -> Vec<DumpRecord> {
    let Some(tree) = parse_rust_tree(src) else { return Vec::new(); };
    let comments = collect_node_ranges_multi(tree.root_node(), &["line_comment", "block_comment"]);
    let mut raw_tests: Vec<RustTestRaw> = Vec::new();
    collect_rust_tests_in_container(
        tree.root_node(),
        src,
        file_path,
        &comments,
        &[],
        false,
        &HashMap::new(),
        &[],
        &mut raw_tests,
    );
    let assert_root = tree.root_node();
    let assert_helpers = super::collect_assertion_helpers("rust", assert_root, src);
    for raw in &mut raw_tests {
        let span = raw.span;
        raw.assertion_sites = super::extract_assertion_sites_in_tree(
            "rust",
            file_path,
            src,
            assert_root,
            span,
            &assert_helpers,
        );
    }
    let mut records = Vec::with_capacity(raw_tests.len());
    for raw in &raw_tests {
        let resolved_sut: Vec<SutEntry> = Vec::new();
        let resolved_sut_callees: Vec<SutEntry> = Vec::new();
        let (module_ids, module_id, module_resolved) = module_fields(&resolved_sut, &raw.file_path);
        let (sut_file_path, sut_line_span) = sut_fields(&resolved_sut, &HashMap::new(), &module_id, module_resolved);
        let taint_signals = compute_taint_signals(
            "rust",
            &raw.normalized,
            &raw.inlined_helpers,
            &resolved_sut,
            &resolved_sut_callees,
            sut_file_path.as_deref(),
            &raw.signals,
        );
        records.push(DumpRecord {
            schema_version: 2,
            extractor_version: crate::dump::CURRENT_EXTRACTOR_VERSION.to_string(),
            repo_id: repo_id.to_string(),
            test_id: raw.test_id.clone(),
            test_selector: raw.test_selector.clone(),
            language: "rust".into(),
            file_path: raw.file_path.clone(),
            span: raw.span,
            test_code_normalized: raw.normalized.clone(),
            inlined_helpers: raw.inlined_helpers.clone(),
            helper_line_spans: raw.helper_line_spans.clone(),
            diff_reason: None,
            resolved_sut,
            resolved_sut_callees,
            module_ids,
            module_id,
            module_resolved,
            sut_file_path,
            sut_line_span,
            static_signals: raw.signals.clone(),
            taint_signals,
            assertion_sites: raw.assertion_sites.clone(),
        });
    }
    records
}
