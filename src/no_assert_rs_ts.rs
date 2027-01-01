use crate::dump::DumpRecord;
use crate::rules::Finding;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use tree_sitter::{Node, Parser, Tree};

const HINT: &str = "nothing can fail this test; assert the outcome, or delete it";

struct Parsed {
    src: String,
    tree: Tree,
}

fn parse_rust(src: &str) -> Option<Parsed> {
    let mut parser = Parser::new();
    parser.set_language(&tree_sitter_rust::LANGUAGE.into()).ok()?;
    let tree = parser.parse(src, None)?;
    Some(Parsed { src: src.to_string(), tree })
}

fn parse_ts(path: &str, src: &str) -> Option<Parsed> {
    let mut parser = Parser::new();
    let lower = path.to_lowercase();
    let lang = if lower.ends_with(".tsx") || lower.ends_with(".jsx") {
        tree_sitter_typescript::LANGUAGE_TSX
    } else {
        tree_sitter_typescript::LANGUAGE_TYPESCRIPT
    };
    parser.set_language(&lang.into()).ok()?;
    let tree = parser.parse(src, None)?;
    Some(Parsed { src: src.to_string(), tree })
}

fn is_ts_path(path: &str) -> bool {
    let lower = path.to_lowercase();
    !lower.ends_with(".d.ts")
        && [".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts"]
            .iter()
            .any(|ext| lower.ends_with(ext))
}

fn load_file(root: &Path, rel: &str) -> Option<Parsed> {
    let raw = fs::read_to_string(root.join(rel)).ok()?;
    let src = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    if rel.to_lowercase().ends_with(".rs") {
        parse_rust(src)
    } else if is_ts_path(rel) {
        parse_ts(rel, src)
    } else {
        None
    }
}

fn ensure_parsed(cache: &mut HashMap<String, Option<Parsed>>, root: &Path, path: &str) {
    if cache.contains_key(path) {
        return;
    }
    let parsed = load_file(root, path);
    cache.insert(path.to_string(), parsed);
}

fn parse_record_snippet(rec: &DumpRecord) -> Option<Parsed> {
    let src = rec.test_code_normalized.as_str();
    if rec.language == "rust" {
        parse_rust(src)
    } else if rec.language == "typescript" {
        parse_ts(&rec.file_path, src)
    } else {
        None
    }
}

fn node_text<'a>(node: &Node, src: &'a str) -> &'a str {
    &src[node.start_byte()..node.end_byte()]
}

fn walk_nodes<'t>(root: Node<'t>) -> Vec<Node<'t>> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        out.push(n);
        for i in (0..n.named_child_count()).rev() {
            if let Some(c) = n.named_child(i as u32) {
                stack.push(c);
            }
        }
    }
    out
}

fn named_children<'t>(node: Node<'t>) -> Vec<Node<'t>> {
    (0..node.named_child_count())
        .filter_map(|i| node.named_child(i as u32))
        .collect()
}

fn compact_text(node: Node, src: &str) -> String {
    node_text(&node, src)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

// ---------- Rust ----------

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

fn attr_path_last(text: &str) -> String {
    let t = text.trim();
    let inner = t
        .strip_prefix("#[")
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t)
        .trim();
    let path = inner
        .split(|c| matches!(c, '(' | '=' | '{' | '['))
        .next()
        .unwrap_or(inner)
        .trim();
    path.rsplit("::").next().unwrap_or(path).trim().to_string()
}

fn rust_is_test_attr(text: &str) -> bool {
    let last = attr_path_last(text);
    matches!(
        last.as_str(),
        "test" | "wasm_bindgen_test" | "rstest" | "test_case"
    )
}

fn rust_is_should_panic_attr(text: &str) -> bool {
    attr_path_last(text) == "should_panic"
}

fn rust_macro_asserts(name: &str) -> bool {
    let short = name.trim().trim_end_matches('!');
    matches!(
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
            | "panic"
            | "unreachable"
            | "todo"
            | "unimplemented"
    ) || short.starts_with("assert_")
        || short.ends_with("_assert")
        || short.ends_with("_assert_eq")
        || short.ends_with("_assert_ne")
}

fn rust_direct_assertion(node: Node, src: &str) -> bool {
    for n in walk_nodes(node) {
        match n.kind() {
            "macro_invocation" => {
                if let Some(m) = n.child_by_field_name("macro") {
                    let raw = node_text(&m, src).trim();
                    let short = raw.rsplit("::").next().unwrap_or(raw);
                    if rust_macro_asserts(short) {
                        return true;
                    }
                }
            }
            "call_expression" => {
                if let Some(f) = n.child_by_field_name("function") {
                    if f.kind() == "field_expression" {
                        if let Some(field) = f.child_by_field_name("field") {
                            let name = node_text(&field, src).trim();
                            if matches!(name, "assert" | "assert_hits" | "checkpoint" | "verify") {
                                return true;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    false
}

fn rust_fn_name(node: Node, src: &str) -> Option<String> {
    node.child_by_field_name("name")
        .map(|n| node_text(&n, src).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn locate_rust_test<'t>(
    root: Node<'t>,
    src: &str,
    rec: &DumpRecord,
    fallback: bool,
) -> Option<Node<'t>> {
    let short = rec.test_id.rsplit("::").next().unwrap_or(&rec.test_id);
    let mut by_line: Option<Node<'t>> = None;
    let mut by_name: Option<Node<'t>> = None;
    let mut snippet_fn: Option<Node<'t>> = None;
    let mut first_fn: Option<Node<'t>> = None;

    for n in walk_nodes(root) {
        if n.kind() != "function_item" {
            continue;
        }
        if first_fn.is_none() {
            first_fn = Some(n);
        }
        let line = n.start_position().row + 1;
        let attrs = preceding_attributes(n);
        let attr_start = attrs.first().map(|a| a.start_position().row + 1);
        if by_line.is_none() && (line == rec.span[0] || attr_start == Some(rec.span[0])) {
            by_line = Some(n);
        }
        if let Some(name) = rust_fn_name(n, src) {
            if by_name.is_none() && name == short {
                by_name = Some(n);
            }
            if snippet_fn.is_none() && name == "test_fn" {
                snippet_fn = Some(n);
            }
        }
    }

    by_line
        .or(by_name)
        .or_else(|| if fallback { snippet_fn.or(first_fn) } else { None })
}

fn rust_body<'t>(fn_node: Node<'t>) -> Node<'t> {
    fn_node.child_by_field_name("body").unwrap_or(fn_node)
}

fn rust_result_with_try(fn_node: Node, src: &str) -> bool {
    let has_result = fn_node
        .child_by_field_name("return_type")
        .map(|rt| node_text(&rt, src).contains("Result"))
        .unwrap_or(false);
    if !has_result {
        return false;
    }
    walk_nodes(rust_body(fn_node))
        .into_iter()
        .any(|n| n.kind() == "try_expression")
}

fn rust_helpers_in_file(
    root: Node,
    src: &str,
    skip: Option<(usize, usize)>,
) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    for n in walk_nodes(root) {
        if n.kind() != "function_item" {
            continue;
        }
        if let Some((start, end)) = skip {
            if n.start_byte() == start && n.end_byte() == end {
                continue;
            }
        }
        let attrs = preceding_attributes(n);
        if attrs
            .iter()
            .any(|a| rust_is_test_attr(node_text(a, src)))
        {
            continue;
        }
        let Some(name) = rust_fn_name(n, src) else {
            continue;
        };
        let direct = rust_direct_assertion(rust_body(n), src);
        out.push((name, direct));
    }
    out
}

fn rust_helper_refs(
    root: Node,
    src: &str,
    targets: &HashSet<String>,
    skip: Option<(usize, usize)>,
) -> HashMap<String, HashSet<String>> {
    let mut out: HashMap<String, HashSet<String>> = HashMap::new();
    for n in walk_nodes(root) {
        if n.kind() != "function_item" {
            continue;
        }
        if let Some((start, end)) = skip {
            if n.start_byte() == start && n.end_byte() == end {
                continue;
            }
        }
        let attrs = preceding_attributes(n);
        if attrs
            .iter()
            .any(|a| rust_is_test_attr(node_text(a, src)))
        {
            continue;
        }
        let Some(name) = rust_fn_name(n, src) else {
            continue;
        };
        let entry = out.entry(name.clone()).or_default();
        for d in walk_nodes(rust_body(n)) {
            if matches!(d.kind(), "identifier" | "field_identifier") {
                let txt = node_text(&d, src).trim();
                if txt != name && targets.contains(txt) {
                    entry.insert(txt.to_string());
                }
            }
        }
    }
    out
}

fn propagate_asserting(
    refs: &HashMap<String, HashSet<String>>,
    direct: &HashSet<String>,
) -> HashSet<String> {
    let mut asserting = direct.clone();
    for _ in 0..4 {
        let mut next = Vec::new();
        for (name, targets) in refs {
            if asserting.contains(name) {
                continue;
            }
            if targets.iter().any(|t| asserting.contains(t)) {
                next.push(name.clone());
            }
        }
        if next.is_empty() {
            break;
        }
        for name in next {
            asserting.insert(name);
        }
    }
    asserting
}

fn rust_ident_refs(node: Node, src: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    for n in walk_nodes(node) {
        if matches!(n.kind(), "identifier" | "field_identifier") {
            let txt = node_text(&n, src).trim();
            if !txt.is_empty() {
                out.insert(txt.to_string());
            }
        }
    }
    out
}

fn eval_rust_record(
    root: &Path,
    cache: &mut HashMap<String, Option<Parsed>>,
    rec: &DumpRecord,
) -> Option<HashSet<String>> {
    ensure_parsed(cache, root, &rec.file_path);
    let from_file = cache
        .get(&rec.file_path)
        .and_then(|o| o.as_ref())
        .is_some();
    let fallback = if from_file {
        None
    } else {
        parse_record_snippet(rec)
    };
    let parsed = cache
        .get(&rec.file_path)
        .and_then(|o| o.as_ref())
        .or(fallback.as_ref())?;
    let tree_root = parsed.tree.root_node();
    let src = parsed.src.as_str();
    let fn_node = locate_rust_test(tree_root, src, rec, !from_file)?;

    let attrs = preceding_attributes(fn_node);
    if attrs
        .iter()
        .any(|a| rust_is_should_panic_attr(node_text(a, src)))
    {
        return None;
    }
    let body = rust_body(fn_node);
    if rust_direct_assertion(body, src) || rust_result_with_try(fn_node, src) {
        return None;
    }

    let skip = (fn_node.start_byte(), fn_node.end_byte());
    let helpers = rust_helpers_in_file(tree_root, src, Some(skip));
    let helper_names: HashSet<String> = helpers.iter().map(|(n, _)| n.clone()).collect();
    let direct: HashSet<String> = helpers
        .iter()
        .filter(|(_, d)| *d)
        .map(|(n, _)| n.clone())
        .collect();
    let refs = rust_helper_refs(tree_root, src, &helper_names, Some(skip));
    let asserting = propagate_asserting(&refs, &direct);

    let test_refs = rust_ident_refs(body, src);
    if test_refs.iter().any(|r| asserting.contains(r)) {
        return None;
    }
    Some(test_refs)
}

fn is_rust_cross_candidate(path: &str) -> bool {
    if !path.to_lowercase().ends_with(".rs") {
        return false;
    }
    let norm = path.replace('\\', "/").to_lowercase();
    let name = norm.rsplit('/').next().unwrap_or(&norm);
    norm.split('/').any(|seg| matches!(seg, "tests" | "test"))
        || ["helper", "support", "common", "assert", "fixture", "util"]
            .iter()
            .any(|k| name.contains(k))
        || name.starts_with("test_")
        || name.ends_with("_test.rs")
}

fn cross_rust_asserting(
    root: &Path,
    all_files: &[String],
    cache: &mut HashMap<String, Option<Parsed>>,
) -> HashSet<String> {
    let candidates: Vec<String> = all_files
        .iter()
        .filter(|p| is_rust_cross_candidate(p))
        .cloned()
        .collect();
    for p in &candidates {
        ensure_parsed(cache, root, p);
    }
    let mut helpers: Vec<(String, bool)> = Vec::new();
    for p in &candidates {
        if let Some(parsed) = cache.get(p).and_then(|o| o.as_ref()) {
            helpers.extend(rust_helpers_in_file(
                parsed.tree.root_node(),
                &parsed.src,
                None,
            ));
        }
    }
    let names: HashSet<String> = helpers.iter().map(|(n, _)| n.clone()).collect();
    let direct: HashSet<String> = helpers
        .iter()
        .filter(|(_, d)| *d)
        .map(|(n, _)| n.clone())
        .collect();
    let mut refs: HashMap<String, HashSet<String>> = HashMap::new();
    for p in &candidates {
        if let Some(parsed) = cache.get(p).and_then(|o| o.as_ref()) {
            let file_refs =
                rust_helper_refs(parsed.tree.root_node(), &parsed.src, &names, None);
            for (name, rs) in file_refs {
                refs.entry(name).or_default().extend(rs);
            }
        }
    }
    propagate_asserting(&refs, &direct)
}

// ---------- TypeScript ----------

fn ts_is_test_call_like(node: Node, src: &str) -> bool {
    let Some(func) = node.child_by_field_name("function") else {
        return false;
    };
    match func.kind() {
        "identifier" => matches!(node_text(&func, src).trim(), "it" | "test"),
        "member_expression" => {
            let obj = func
                .child_by_field_name("object")
                .map(|o| node_text(&o, src).trim().to_string())
                .unwrap_or_default();
            let prop = func
                .child_by_field_name("property")
                .map(|p| node_text(&p, src).trim().to_string())
                .unwrap_or_default();
            (matches!(obj.as_str(), "it" | "test")
                && matches!(
                    prop.as_str(),
                    "only" | "skip" | "concurrent" | "each" | "fails"
                ))
                || (obj == "Deno" && prop == "test")
        }
        "call_expression" => {
            if let Some(inner_fn) = func.child_by_field_name("function") {
                if inner_fn.kind() == "member_expression" {
                    let obj = inner_fn
                        .child_by_field_name("object")
                        .map(|o| node_text(&o, src).trim().to_string())
                        .unwrap_or_default();
                    let prop = inner_fn
                        .child_by_field_name("property")
                        .map(|p| node_text(&p, src).trim().to_string())
                        .unwrap_or_default();
                    return matches!(obj.as_str(), "it" | "test")
                        && matches!(prop.as_str(), "each" | "only" | "skip");
                }
            }
            false
        }
        _ => false,
    }
}

fn ts_callback_body<'t>(call: Node<'t>) -> Option<Node<'t>> {
    let args = call.child_by_field_name("arguments")?;
    for k in named_children(args) {
        if matches!(
            k.kind(),
            "arrow_function" | "function_expression" | "function"
        ) {
            return Some(k.child_by_field_name("body").unwrap_or(k));
        }
    }
    None
}

fn locate_ts_test<'t>(
    root: Node<'t>,
    src: &str,
    rec: &DumpRecord,
    fallback: bool,
) -> Option<(Node<'t>, Option<Node<'t>>)> {
    let calls = walk_nodes(root);
    let mut line_test_like: Option<Node<'t>> = None;
    let mut line_any_cb: Option<Node<'t>> = None;
    let mut first_test_like: Option<Node<'t>> = None;
    let mut first_cb: Option<Node<'t>> = None;
    let mut containing_test_like: Option<Node<'t>> = None;

    for n in &calls {
        if n.kind() != "call_expression" {
            continue;
        }
        let call = *n;
        let start_line = call.start_position().row + 1;
        let end_line = call.end_position().row + 1;
        let test_like = ts_is_test_call_like(call, src);
        let has_cb = ts_callback_body(call).is_some();

        if test_like && first_test_like.is_none() {
            first_test_like = Some(call);
        }
        if has_cb && first_cb.is_none() {
            first_cb = Some(call);
        }
        if start_line == rec.span[0] {
            if test_like {
                if line_test_like
                    .map(|cur| call.end_byte() > cur.end_byte())
                    .unwrap_or(true)
                {
                    line_test_like = Some(call);
                }
            }
            if has_cb {
                if line_any_cb
                    .map(|cur| call.end_byte() > cur.end_byte())
                    .unwrap_or(true)
                {
                    line_any_cb = Some(call);
                }
            }
        } else if test_like && start_line <= rec.span[0] && rec.span[0] <= end_line {
            let better = containing_test_like
                .map(|cur| {
                    (call.end_byte() - call.start_byte()) < (cur.end_byte() - cur.start_byte())
                })
                .unwrap_or(true);
            if better {
                containing_test_like = Some(call);
            }
        }
    }

    let chosen = line_test_like
        .or(line_any_cb)
        .or(containing_test_like)
        .or_else(|| {
            if fallback {
                first_test_like.or(first_cb)
            } else {
                None
            }
        })?;
    Some((chosen, ts_callback_body(chosen)))
}

const TS_ASSERT_IDENTS: &[&str] = &[
    "expect",
    "expectTypeOf",
    "assertType",
    "assert",
    "fail",
    "should",
    "assertEquals",
    "assertStrictEquals",
    "assertNotEquals",
    "assertThrows",
    "assertRejects",
    "assertMatch",
    "assertObjectMatch",
    "assertExists",
    "assertArrayIncludes",
    "assertInstanceOf",
];

fn ts_callee_is_assertion(func: Node, src: &str) -> bool {
    match func.kind() {
        "identifier" => {
            let name = node_text(&func, src).trim();
            TS_ASSERT_IDENTS.contains(&name)
        }
        "member_expression" => {
            let obj = func
                .child_by_field_name("object")
                .map(|o| compact_text(o, src))
                .unwrap_or_default();
            let prop = func
                .child_by_field_name("property")
                .map(|p| node_text(&p, src).trim().to_string())
                .unwrap_or_default();
            let whole = format!("{obj}.{prop}");
            if obj == "assert" {
                return true;
            }
            if obj == "expect"
                && matches!(prop.as_str(), "assertions" | "hasAssertions" | "soft" | "poll")
            {
                return true;
            }
            if obj == "vi" && prop == "waitFor" {
                return true;
            }
            if obj == "fc" && prop == "assert" {
                return true;
            }
            if obj == "td" && prop == "verify" {
                return true;
            }
            if obj == "test" && prop == "fail" {
                return true;
            }
            if prop.starts_with("toHaveBeenCalled")
                || prop == "toThrow"
                || prop == "toThrowError"
                || (obj.ends_with(".rejects") && prop.starts_with("toThrow"))
            {
                return true;
            }
            if obj == "should" || prop == "should" {
                return true;
            }
            whole.starts_with("sinon.assert.")
        }
        _ => false,
    }
}

fn ts_direct_assertion(node: Node, src: &str) -> bool {
    for n in walk_nodes(node) {
        match n.kind() {
            "call_expression" => {
                if let Some(func) = n.child_by_field_name("function") {
                    if ts_callee_is_assertion(func, src) {
                        return true;
                    }
                }
            }
            "member_expression" => {
                let prop = n
                    .child_by_field_name("property")
                    .map(|p| node_text(&p, src).trim().to_string())
                    .unwrap_or_default();
                let obj = n
                    .child_by_field_name("object")
                    .map(|o| node_text(&o, src).trim().to_string())
                    .unwrap_or_default();
                if prop == "should" || obj == "should" {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn ts_helper_decl_name<'t>(node: Node<'t>, src: &str) -> Option<String> {
    match node.kind() {
        "function_declaration" | "generator_function_declaration" | "method_definition" => {
            node.child_by_field_name("name")
                .map(|n| node_text(&n, src).trim().to_string())
                .filter(|s| !s.is_empty())
        }
        "variable_declarator" => {
            let value = node.child_by_field_name("value")?;
            if !matches!(
                value.kind(),
                "arrow_function" | "function_expression" | "function"
            ) {
                return None;
            }
            let name = node.child_by_field_name("name")?;
            if name.kind() != "identifier" {
                return None;
            }
            let txt = node_text(&name, src).trim();
            if txt.is_empty() {
                None
            } else {
                Some(txt.to_string())
            }
        }
        _ => None,
    }
}

fn ts_helpers_in_file(
    root: Node,
    src: &str,
    skip: Option<(usize, usize)>,
) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    for n in walk_nodes(root) {
        if let Some((start, end)) = skip {
            if n.start_byte() == start && n.end_byte() == end {
                continue;
            }
        }
        let Some(name) = ts_helper_decl_name(n, src) else {
            continue;
        };
        let direct = ts_direct_assertion(n, src);
        out.push((name, direct));
    }
    out
}

fn ts_ident_refs(node: Node, src: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    for n in walk_nodes(node) {
        if matches!(
            n.kind(),
            "identifier"
                | "property_identifier"
                | "shorthand_property_identifier"
                | "shorthand_property_identifier_pattern"
                | "private_property_identifier"
        ) {
            let txt = node_text(&n, src).trim();
            if !txt.is_empty() {
                out.insert(txt.to_string());
            }
        }
    }
    out
}

fn ts_helper_refs(
    root: Node,
    src: &str,
    targets: &HashSet<String>,
    skip: Option<(usize, usize)>,
) -> HashMap<String, HashSet<String>> {
    let mut out: HashMap<String, HashSet<String>> = HashMap::new();
    for n in walk_nodes(root) {
        if let Some((start, end)) = skip {
            if n.start_byte() == start && n.end_byte() == end {
                continue;
            }
        }
        let Some(name) = ts_helper_decl_name(n, src) else {
            continue;
        };
        let entry = out.entry(name.clone()).or_default();
        for ident in ts_ident_refs(n, src) {
            if ident != name && targets.contains(&ident) {
                entry.insert(ident);
            }
        }
    }
    out
}

fn eval_ts_record(
    root: &Path,
    cache: &mut HashMap<String, Option<Parsed>>,
    rec: &DumpRecord,
) -> Option<HashSet<String>> {
    ensure_parsed(cache, root, &rec.file_path);
    let from_file = cache
        .get(&rec.file_path)
        .and_then(|o| o.as_ref())
        .is_some();
    let fallback = if from_file {
        None
    } else {
        parse_record_snippet(rec)
    };
    let parsed = cache
        .get(&rec.file_path)
        .and_then(|o| o.as_ref())
        .or(fallback.as_ref())?;
    let tree_root = parsed.tree.root_node();
    let src = parsed.src.as_str();
    let (test_call, callback_body) = locate_ts_test(tree_root, src, rec, !from_file)?;

    if let Some(body) = callback_body {
        if ts_direct_assertion(body, src) {
            return None;
        }
    }

    let helpers = ts_helpers_in_file(tree_root, src, None);
    let helper_names: HashSet<String> = helpers.iter().map(|(n, _)| n.clone()).collect();
    let direct: HashSet<String> = helpers
        .iter()
        .filter(|(_, d)| *d)
        .map(|(n, _)| n.clone())
        .collect();
    let refs = ts_helper_refs(tree_root, src, &helper_names, None);
    let asserting = propagate_asserting(&refs, &direct);

    let test_refs = ts_ident_refs(test_call, src);
    if test_refs.iter().any(|r| asserting.contains(r)) {
        return None;
    }
    Some(test_refs)
}

fn is_ts_cross_candidate(path: &str) -> bool {
    if !is_ts_path(path) {
        return false;
    }
    let norm = path.replace('\\', "/").to_lowercase();
    let segs: Vec<&str> = norm.split('/').collect();
    if segs
        .iter()
        .any(|s| matches!(*s, "test" | "tests" | "__tests__"))
    {
        return true;
    }
    let filename = segs.last().copied().unwrap_or("");
    ["test", "spec", "helper", "assert"]
        .iter()
        .any(|k| filename.contains(k))
}

fn cross_ts_asserting(
    root: &Path,
    all_files: &[String],
    cache: &mut HashMap<String, Option<Parsed>>,
) -> HashSet<String> {
    let candidates: Vec<String> = all_files
        .iter()
        .filter(|p| is_ts_cross_candidate(p))
        .cloned()
        .collect();
    for p in &candidates {
        ensure_parsed(cache, root, p);
    }
    let mut helpers: Vec<(String, bool)> = Vec::new();
    for p in &candidates {
        if let Some(parsed) = cache.get(p).and_then(|o| o.as_ref()) {
            helpers.extend(ts_helpers_in_file(
                parsed.tree.root_node(),
                &parsed.src,
                None,
            ));
        }
    }
    let names: HashSet<String> = helpers.iter().map(|(n, _)| n.clone()).collect();
    let direct: HashSet<String> = helpers
        .iter()
        .filter(|(_, d)| *d)
        .map(|(n, _)| n.clone())
        .collect();
    let mut refs: HashMap<String, HashSet<String>> = HashMap::new();
    for p in &candidates {
        if let Some(parsed) = cache.get(p).and_then(|o| o.as_ref()) {
            let file_refs = ts_helper_refs(parsed.tree.root_node(), &parsed.src, &names, None);
            for (name, rs) in file_refs {
                refs.entry(name).or_default().extend(rs);
            }
        }
    }
    propagate_asserting(&refs, &direct)
}

// ---------- Public API ----------

pub fn find_rs_ts_no_assert(
    root: &Path,
    records: &[DumpRecord],
    all_files: &[String],
) -> Vec<Finding> {
    let mut cache: HashMap<String, Option<Parsed>> = HashMap::new();
    let mut rust_refs: Vec<Option<HashSet<String>>> = vec![None; records.len()];
    let mut ts_refs: Vec<Option<HashSet<String>>> = vec![None; records.len()];
    let mut rust_pending = Vec::new();
    let mut ts_pending = Vec::new();

    for (idx, rec) in records.iter().enumerate() {
        match rec.language.as_str() {
            "rust" => {
                if let Some(refs) = eval_rust_record(root, &mut cache, rec) {
                    rust_pending.push(idx);
                    rust_refs[idx] = Some(refs);
                }
            }
            "typescript" => {
                if let Some(refs) = eval_ts_record(root, &mut cache, rec) {
                    ts_pending.push(idx);
                    ts_refs[idx] = Some(refs);
                }
            }
            _ => {}
        }
    }

    let mut rust_cross_suppressed = HashSet::new();
    if !rust_pending.is_empty() {
        let asserting = cross_rust_asserting(root, all_files, &mut cache);
        for &idx in &rust_pending {
            if let Some(refs) = &rust_refs[idx] {
                if refs.iter().any(|r| asserting.contains(r)) {
                    rust_cross_suppressed.insert(idx);
                }
            }
        }
    }

    let mut ts_cross_suppressed = HashSet::new();
    if !ts_pending.is_empty() {
        let asserting = cross_ts_asserting(root, all_files, &mut cache);
        for &idx in &ts_pending {
            if let Some(refs) = &ts_refs[idx] {
                if refs.iter().any(|r| asserting.contains(r)) {
                    ts_cross_suppressed.insert(idx);
                }
            }
        }
    }

    let mut findings = Vec::new();
    for (idx, rec) in records.iter().enumerate() {
        let emit = match rec.language.as_str() {
            "rust" => rust_refs[idx].is_some() && !rust_cross_suppressed.contains(&idx),
            "typescript" => ts_refs[idx].is_some() && !ts_cross_suppressed.contains(&idx),
            _ => false,
        };
        if !emit {
            continue;
        }
        findings.push(Finding {
            path: rec.file_path.clone(),
            test: rec.test_id.clone(),
            line: rec.span[0],
            rule: if rec.language == "rust" {
                "rs-no-assert"
            } else {
                "ts-no-assert"
            }
            .into(),
            hint: HINT.into(),
            category: Some("no-outcome".into()),
        });
    }
    findings
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dump::{StaticSignals, TaintSignals};
    use std::path::PathBuf;

    fn mk_rec(
        language: &str,
        file: &str,
        test_id: &str,
        span: [usize; 2],
        normalized: &str,
    ) -> DumpRecord {
        DumpRecord {
            schema_version: 2,
            extractor_version: "3.2".into(),
            repo_id: "r".into(),
            test_id: test_id.into(),
            test_selector: format!("{file}::{test_id}"),
            language: language.into(),
            file_path: file.into(),
            span,
            test_code_normalized: normalized.into(),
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
                assertions: 0,
                mock_setups: 0,
                mock_verifies: 0,
                cannot_fail: false,
                rules: vec![],
            },
            taint_signals: TaintSignals::default(),
            assertion_sites: vec![],
        }
    }

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "test-audit-no-assert-{}-{name}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_file(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, content).unwrap();
    }

    fn line_of(src: &str, needle: &str) -> usize {
        src.lines()
            .position(|l| l.contains(needle))
            .map(|i| i + 1)
            .unwrap_or(1)
    }

    fn rs_rec(file: &str, name: &str, src: &str) -> DumpRecord {
        mk_rec(
            "rust",
            file,
            name,
            [line_of(src, &format!("fn {name}")), 1],
            src,
        )
    }

    fn ts_rec(file: &str, title: &str, src: &str) -> DumpRecord {
        mk_rec(
            "typescript",
            file,
            title,
            [line_of(src, &format!("\"{title}\"")), 1],
            src,
        )
    }

    #[test]
    fn rust_true_zero_assert_emits() {
        let root = temp_root("rs-zero");
        let src = "#[test]\nfn zero_assert() {\n    let _x = 1 + 1;\n}\n";
        write_file(&root, "tests/zero.rs", src);
        let records = vec![rs_rec("tests/zero.rs", "zero_assert", src)];
        let files = vec!["tests/zero.rs".to_string()];
        let findings = find_rs_ts_no_assert(&root, &records, &files);
        assert_eq!(findings.len(), 1);
        let f = &findings[0];
        assert_eq!(f.path, "tests/zero.rs");
        assert_eq!(f.test, "zero_assert");
        assert_eq!(f.line, 2);
        assert_eq!(f.rule, "rs-no-assert");
        assert_eq!(f.hint, HINT);
        assert_eq!(f.category.as_deref(), Some("no-outcome"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rust_should_panic_suppresses() {
        let root = temp_root("rs-panic");
        let src = "#[test]\n#[should_panic(expected = \"boom\")]\nfn panics() {\n    let _x = 1;\n}\n";
        write_file(&root, "tests/panic.rs", src);
        let records = vec![rs_rec("tests/panic.rs", "panics", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rust_assert_eq_suppresses() {
        let root = temp_root("rs-eq");
        let src = "#[test]\nfn eq_assert() {\n    assert_eq!(2 + 2, 4);\n}\n";
        write_file(&root, "tests/eq.rs", src);
        let records = vec![rs_rec("tests/eq.rs", "eq_assert", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rust_approx_macro_suppresses() {
        let root = temp_root("rs-approx");
        let src = "#[test]\nfn approx() {\n    approx::assert_relative_eq!(1.0, 1.0001, epsilon = 0.001);\n}\n";
        write_file(&root, "tests/approx.rs", src);
        let records = vec![rs_rec("tests/approx.rs", "approx", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rust_method_verifier_suppresses() {
        let root = temp_root("rs-hits");
        let src = "#[test]\nfn hits() {\n    let mock = make_mock();\n    mock.assert_hits(1);\n}\n";
        write_file(&root, "tests/hits.rs", src);
        let records = vec![rs_rec("tests/hits.rs", "hits", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rust_fallible_with_try_suppresses() {
        let root = temp_root("rs-try");
        let src = "#[test]\nfn fallible() -> Result<(), String> {\n    let _v = something()?;\n    Ok(())\n}\n";
        write_file(&root, "tests/fallible.rs", src);
        let records = vec![rs_rec("tests/fallible.rs", "fallible", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rust_unwrap_in_unit_test_still_emits() {
        let root = temp_root("rs-unwrap");
        let src = "#[test]\nfn unwrap_only() {\n    let _ = Some(1).unwrap();\n}\n";
        write_file(&root, "tests/unwrap.rs", src);
        let records = vec![rs_rec("tests/unwrap.rs", "unwrap_only", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].rule, "rs-no-assert");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rust_two_hop_helper_suppresses() {
        let root = temp_root("rs-two-hop");
        let src = "fn step(x: i32) -> i32 {\n    assert_eq!(x, 1);\n    x\n}\nfn check(x: i32) -> i32 {\n    step(x)\n}\n#[test]\nfn two_hop() {\n    check(1);\n}\n";
        write_file(&root, "tests/two_hop.rs", src);
        let records = vec![rs_rec("tests/two_hop.rs", "two_hop", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rust_non_asserting_helper_still_emits() {
        let root = temp_root("rs-nonassert");
        let src = "fn build(x: i32) -> i32 {\n    x + 1\n}\n#[test]\nfn uses_build() {\n    let _ = build(1);\n}\n";
        write_file(&root, "tests/nonassert.rs", src);
        let records = vec![rs_rec("tests/nonassert.rs", "uses_build", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].rule, "rs-no-assert");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rust_cross_file_helper_suppresses() {
        let root = temp_root("rs-cross");
        let helper = "pub fn assert_thing(x: i32) {\n    assert_eq!(x, 1);\n}\n";
        let src = "#[test]\nfn cross_file() {\n    crate::helpers::assert_thing(1);\n}\n";
        write_file(&root, "tests/helpers.rs", helper);
        write_file(&root, "tests/cross.rs", src);
        let records = vec![rs_rec("tests/cross.rs", "cross_file", src)];
        let files = vec![
            "tests/helpers.rs".to_string(),
            "tests/cross.rs".to_string(),
        ];
        let findings = find_rs_ts_no_assert(&root, &records, &files);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ts_true_zero_assert_emits() {
        let root = temp_root("ts-zero");
        let src = "test(\"zero assert\", () => {\n  const x = 1 + 1;\n});\n";
        write_file(&root, "tests/zero.test.ts", src);
        let records = vec![ts_rec("tests/zero.test.ts", "zero assert", src)];
        let files = vec!["tests/zero.test.ts".to_string()];
        let findings = find_rs_ts_no_assert(&root, &records, &files);
        assert_eq!(findings.len(), 1);
        let f = &findings[0];
        assert_eq!(f.path, "tests/zero.test.ts");
        assert_eq!(f.test, "zero assert");
        assert_eq!(f.line, 1);
        assert_eq!(f.rule, "ts-no-assert");
        assert_eq!(f.hint, HINT);
        assert_eq!(f.category.as_deref(), Some("no-outcome"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ts_expect_suppresses() {
        let root = temp_root("ts-expect");
        let src = "test(\"expect\", () => {\n  expect(compute()).toBe(1);\n});\n";
        write_file(&root, "tests/expect.test.ts", src);
        let records = vec![ts_rec("tests/expect.test.ts", "expect", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ts_node_assert_suppresses() {
        let root = temp_root("ts-assert");
        let src = "test(\"assert\", () => {\n  assert.strictEqual(compute(), 1);\n});\n";
        write_file(&root, "tests/assert.test.ts", src);
        let records = vec![ts_rec("tests/assert.test.ts", "assert", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ts_fc_assert_suppresses() {
        let root = temp_root("ts-fc");
        let src = "test(\"fc\", () => {\n  fc.assert(fc.property(fc.integer(), (n) => n === n));\n});\n";
        write_file(&root, "tests/fc.test.ts", src);
        let records = vec![ts_rec("tests/fc.test.ts", "fc", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ts_chai_should_suppresses() {
        let root = temp_root("ts-should");
        let src = "test(\"chai should\", () => {\n  x.should.equal(1);\n});\n";
        write_file(&root, "tests/should.test.ts", src);
        let records = vec![ts_rec("tests/should.test.ts", "chai should", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ts_deno_assert_throws_suppresses() {
        let root = temp_root("ts-deno");
        let src = "test(\"deno assert\", () => {\n  assertThrows(() => boom());\n});\n";
        write_file(&root, "tests/deno.test.ts", src);
        let records = vec![ts_rec("tests/deno.test.ts", "deno assert", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ts_two_hop_arrow_helper_suppresses() {
        let root = temp_root("ts-two-hop");
        let src = "const step = (x: number) => {\n  expect(x).toBe(1);\n};\nconst check = (x: number) => step(x);\ntest(\"two hop\", () => {\n  check(1);\n});\n";
        write_file(&root, "tests/two_hop.test.ts", src);
        let records = vec![ts_rec("tests/two_hop.test.ts", "two hop", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ts_non_asserting_helper_still_emits() {
        let root = temp_root("ts-nonassert");
        let src = "const build = (x: number) => x + 1;\ntest(\"uses build\", () => {\n  build(1);\n});\n";
        write_file(&root, "tests/nonassert.test.ts", src);
        let records = vec![ts_rec("tests/nonassert.test.ts", "uses build", src)];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].rule, "ts-no-assert");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ts_cross_file_helper_suppresses() {
        let root = temp_root("ts-cross");
        let helper = "export function checkValue(x: number) {\n  expect(x).toBe(1);\n}\n";
        let src = "import { checkValue } from \"./helpers\";\ntest(\"cross\", () => {\n  checkValue(1);\n});\n";
        write_file(&root, "tests/helpers.ts", helper);
        write_file(&root, "tests/cross.test.ts", src);
        let records = vec![ts_rec("tests/cross.test.ts", "cross", src)];
        let files = vec![
            "tests/helpers.ts".to_string(),
            "tests/cross.test.ts".to_string(),
        ];
        let findings = find_rs_ts_no_assert(&root, &records, &files);
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ts_fallback_uses_normalized_when_file_missing() {
        let root = temp_root("ts-fallback");
        let src = "test(\"test_fn\", () => {\n  const x = 1;\n});\n";
        let records = vec![mk_rec(
            "typescript",
            "tests/missing.test.ts",
            "missing",
            [42, 44],
            src,
        )];
        let findings = find_rs_ts_no_assert(&root, &records, &[]);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].rule, "ts-no-assert");
        let _ = fs::remove_dir_all(&root);
    }
}
