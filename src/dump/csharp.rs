#![allow(clippy::all)]

use super::{
    cap_callees, collect_node_ranges, extract_callee_tokens, is_thin_wrapper, module_fields,
    named_noncomment, node_text, observer_queries, slice_without, sut_fields,
    taint::compute_taint_signals, take_resolved_observers, walk_tree_nodes, AssertionSite, DumpRecord,
    StaticSignals, SutEntry,
};
use super::python::is_non_production_cs;
use crate::rules::ToolError;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;
use tree_sitter::Node;

// ---------------- C# ----------------

#[derive(Clone, Default)]
struct CsTypeHint {
    declared: Option<String>,
    inferred: Option<String>,
}

#[derive(Clone, Debug)]
enum CsReceiver {
    Name(String),
    NewType(String),
    Unknown(String),
}

#[derive(Clone, Debug)]
enum CsCall {
    Member { receiver: CsReceiver, member: String },
    New { type_name: String },
}

struct CsSymbol {
    path: String,
    symbol: String,
    code: String,
    line_span: [usize; 2],
}

struct CsClassDecl {
    methods: HashMap<String, Vec<usize>>,
    properties: HashMap<String, String>,
    property_ids: HashMap<String, usize>,
    field_ids: HashMap<String, usize>,
}

struct CsClassEntry {
    decl_ids: Vec<usize>,
    class_symbol_id: Option<usize>,
    is_interface: bool,
}

struct CsIndex {
    symbols: Vec<CsSymbol>,
    decls: Vec<CsClassDecl>,
    classes: HashMap<String, CsClassEntry>,
    simple_map: HashMap<String, Vec<String>>,
    /// simple interface name -> concrete non-test class full keys
    iface_impls: HashMap<String, Vec<String>>,
}

impl CsIndex {
    fn new() -> Self {
        CsIndex {
            symbols: Vec::new(),
            decls: Vec::new(),
            classes: HashMap::new(),
            simple_map: HashMap::new(),
            iface_impls: HashMap::new(),
        }
    }

    fn add_symbol(&mut self, path: &str, symbol: String, code: String, line_span: [usize; 2]) -> usize {
        let id = self.symbols.len();
        self.symbols.push(CsSymbol { path: path.to_string(), symbol, code, line_span });
        id
    }

    fn ensure_class(&mut self, full: &str, simple: &str, ns: &str) -> &mut CsClassEntry {
        if !self.classes.contains_key(full) {
            let _ = ns;
            self.classes.insert(full.to_string(), CsClassEntry {
                decl_ids: Vec::new(),
                class_symbol_id: None,
                is_interface: false,
            });
            self.simple_map.entry(simple.to_string()).or_default().push(full.to_string());
        }
        self.classes.get_mut(full).unwrap()
    }

    fn resolve_interface_impl(&self, iface_key: &str, ns: &str, usings: &[String]) -> Option<String> {
        let simple = iface_key.rsplit('.').next().unwrap_or(iface_key);
        let impls = self.iface_impls.get(simple)?;
        if impls.is_empty() {
            return None;
        }
        let concrete: Vec<&String> = impls
            .iter()
            .filter(|k| self.classes.get(*k).is_some_and(|e| !e.is_interface))
            .collect();
        if concrete.len() == 1 {
            return Some(concrete[0].clone());
        }
        let scoped: Vec<&&String> = concrete
            .iter()
            .filter(|k| {
                (!ns.is_empty() && k.starts_with(&format!("{ns}.")))
                    || usings.iter().any(|u| k.starts_with(&format!("{u}.")))
            })
            .collect();
        if scoped.len() == 1 {
            return Some((*scoped[0]).clone());
        }
        None
    }

    fn resolve_type(&self, type_name: &str, ns: &str, usings: &[String]) -> Vec<String> {
        let base = cs_base_type_name(type_name);
        if base.is_empty() || base == "var" { return Vec::new(); }
        let mut cands: Vec<String> = Vec::new();
        if base.contains('.') {
            cands.push(base.trim_start_matches("global::").to_string());
        } else {
            if !ns.is_empty() { cands.push(format!("{}.{}", ns, base)); }
            for u in usings {
                cands.push(format!("{}.{}", u, base));
            }
            cands.push(base.clone());
        }
        let mut found = Vec::new();
        for c in &cands {
            if self.classes.contains_key(c) && !found.contains(c) { found.push(c.clone()); }
        }
        if found.is_empty() {
            if let Some(v) = self.simple_map.get(&base) {
                for k in v { if !found.contains(k) { found.push(k.clone()); } }
            }
        }
        // Expand interface types to their unique concrete repo implementation
        let mut expanded = Vec::new();
        for key in found {
            let is_iface = self.classes.get(&key).is_some_and(|e| e.is_interface);
            if is_iface {
                if let Some(impl_key) = self.resolve_interface_impl(&key, ns, usings) {
                    if !expanded.contains(&impl_key) {
                        expanded.push(impl_key);
                    }
                    continue;
                }
            }
            if !expanded.contains(&key) {
                expanded.push(key);
            }
        }
        if expanded.is_empty() {
            if let Some(impl_key) = self.resolve_interface_impl(&base, ns, usings) {
                expanded.push(impl_key);
            }
        }
        expanded
    }

    fn methods_for_type(&self, type_name: &str, ns: &str, usings: &[String], member: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for key in self.resolve_type(type_name, ns, usings) {
            if let Some(entry) = self.classes.get(&key) {
                for did in &entry.decl_ids {
                    if let Some(ids) = self.decls[*did].methods.get(member) {
                        for id in ids { if !out.contains(id) { out.push(*id); } }
                    }
                    if let Some(id) = self.decls[*did].property_ids.get(member) {
                        if !out.contains(id) { out.push(*id); }
                    }
                    if let Some(id) = self.decls[*did].field_ids.get(member) {
                        if !out.contains(id) { out.push(*id); }
                    }
                }
            }
        }
        out
    }

    fn property_type(&self, type_name: &str, ns: &str, usings: &[String], prop: &str) -> Option<String> {
        for key in self.resolve_type(type_name, ns, usings) {
            if let Some(entry) = self.classes.get(&key) {
                for did in &entry.decl_ids {
                    if let Some(t) = self.decls[*did].properties.get(prop) { return Some(t.clone()); }
                }
            }
        }
        None
    }

    fn class_symbols(&self, type_name: &str, ns: &str, usings: &[String]) -> Vec<usize> {
        let mut out = Vec::new();
        for key in self.resolve_type(type_name, ns, usings) {
            if let Some(entry) = self.classes.get(&key) {
                if let Some(id) = entry.class_symbol_id { if !out.contains(&id) { out.push(id); } }
            }
        }
        out
    }
}

fn cs_base_type_name(raw: &str) -> String {
    let mut s: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some(rest) = s.strip_prefix("global::") { s = rest.to_string(); }
    // strip nullable ? and array []
    while s.ends_with('?') || s.ends_with("[]") {
        if s.ends_with('?') { s.pop(); }
        else if s.ends_with("[]") { let n = s.len() - 2; s.truncate(n); }
    }
    // strip generic angle sections
    let mut out = String::new();
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '<' => depth += 1,
            '>' => { if depth > 0 { depth -= 1; } }
            _ => { if depth == 0 { out.push(ch); } }
        }
    }
    out = out.trim_start_matches("ref ").to_string();
    out
}



fn cs_attr_names(method: Node, src: &str) -> Vec<String> {
    crate::csharp::method_attribute_names(method, src)
}

fn is_test_attr(attrs: &[String]) -> bool {
    attrs.iter().any(|a| crate::csharp::is_test_attr_name(a))
}

fn cs_line_span(n: Node) -> [usize; 2] {
    let start = n.start_position().row + 1;
    let end_pos = n.end_position();
    let end = if end_pos.column == 0 && end_pos.row > n.start_position().row { end_pos.row } else { end_pos.row + 1 };
    [start, end.max(start)]
}

pub(super) fn recompute_cs_static_signals(test_code: &str) -> Option<(usize, usize, usize, bool)> {
    let wrapped = format!("class _Wrap {{\n{}\n}}\n", test_code);
    let mut parser = tree_sitter::Parser::new();
    parser.set_language(&tree_sitter_c_sharp::LANGUAGE.into()).ok()?;
    let tree = parser.parse(&wrapped, None)?;
    let root = tree.root_node();
    for n in walk_tree_nodes(root) {
        if n.kind() == "method_declaration" {
            return Some(cs_test_signal_counts(n, &wrapped));
        }
    }
    Some(cs_test_signal_counts(root, &wrapped))
}

fn cs_test_signal_counts(method: Node, src: &str) -> (usize, usize, usize, bool) {
    let mut assertions = 0usize;
    let mut setups = 0usize;
    let mut verifies = 0usize;
    let mut cannot_fail = false;
    let assert_names: HashSet<&str> = [
        "Equal", "NotEqual", "True", "False", "Null", "NotNull", "Same", "NotSame",
        "Throws", "ThrowsAsync", "ThrowsAny", "ThrowsAnyAsync", "DoesNotThrow", "DoesNotThrowAsync",
        "Catch", "CatchAsync", "Contains", "DoesNotContain", "Empty", "NotEmpty",
        "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "StartsWith", "EndsWith",
        "Matches", "Single", "IsType", "IsNotType", "InRange", "NotInRange", "Fail", "Pass",
        "Subset", "ProperSubset", "Superset", "ProperSuperset", "Equivalent", "Collection", "Property",
        // NUnit / MSTest
        "That", "AreEqual", "AreNotEqual", "AreSame", "AreNotSame",
        "IsTrue", "IsFalse", "IsNull", "IsNotNull", "IsEmpty", "IsNotEmpty",
        "IsInstanceOf", "IsNotInstanceOf", "IsInstanceOfType", "IsNotInstanceOfType",
    ].into_iter().collect();
    for n in walk_tree_nodes(method) {
        match n.kind() {
            "invocation_expression" => {
                let func = n.child_by_field_name("function");
                if let Some(f) = func {
                    let (recv, member) = cs_call_member(&f, src);
                    let lrecv = recv.to_lowercase();
                    let is_assert_recv = lrecv == "assert"
                        || lrecv.ends_with(".assert")
                        || lrecv == "stringassert"
                        || lrecv.ends_with(".stringassert")
                        || lrecv == "collectionassert"
                        || lrecv.ends_with(".collectionassert");
                    if is_assert_recv && assert_names.contains(member.as_str()) {
                        assertions += 1;
                    } else if member == "Should"
                        || member.starts_with("ShouldBe")
                        || member.starts_with("ShouldNotBe")
                        || member.starts_with("ShouldThrow")
                        || member.starts_with("ShouldNotThrow")
                        || member.starts_with("ShouldContain")
                        || member.starts_with("ShouldNotContain")
                    {
                        assertions += 1;
                    }
                    if matches!(member.as_str(), "Setup" | "SetupSequence" | "SetupGet" | "SetupSet") {
                        setups += 1;
                    }
                    if matches!(member.as_str(), "Verify" | "VerifyAll" | "VerifyNoOtherCalls" | "VerifySet" | "VerifyGet" | "Received") {
                        verifies += 1;
                    }
                    if recv == "Mock" && member == "Of" { setups += 1; }
                    if is_assert_recv && member == "True" {
                        if let Some(args) = n.child_by_field_name("arguments") {
                            let args_txt = node_text(&args, src);
                            let inner = args_txt.trim_start_matches('(').trim_end_matches(')').trim();
                            if inner == "true" || inner == "true," { cannot_fail = true; }
                        }
                    }
                    if is_assert_recv && member == "False" {
                        if let Some(args) = n.child_by_field_name("arguments") {
                            let args_txt = node_text(&args, src);
                            let inner = args_txt.trim_start_matches('(').trim_end_matches(')').trim();
                            if inner == "false" || inner == "false," { cannot_fail = true; }
                        }
                    }
                }
            }
            "object_creation_expression" => {
                if let Some(t) = n.child_by_field_name("type") {
                    let base = cs_base_type_name(node_text(&t, src));
                    if base == "Mock" || base.starts_with("Mock<") {
                        setups += 1;
                    }
                }
            }
            _ => {}
        }
    }
    (assertions, setups, verifies, cannot_fail)
}

fn cs_call_member(func: &Node, src: &str) -> (String, String) {
    match func.kind() {
        "member_access_expression" => {
            let name = func.child_by_field_name("name").map(|n| node_text(&n, src).to_string()).unwrap_or_default();
            let recv = func.child_by_field_name("expression").map(|n| node_text(&n, src).to_string()).unwrap_or_default();
            (recv, name)
        }
        "identifier" => (String::new(), node_text(func, src).to_string()),
        "generic_name" => {
            let nm = node_text(func, src).split('<').next().unwrap_or("").to_string();
            (String::new(), nm)
        }
        _ => {
            let txt = node_text(func, src);
            if let Some((a, b)) = txt.rsplit_once('.') { (a.to_string(), b.to_string()) } else { (String::new(), txt.to_string()) }
        }
    }
}

fn cs_receiver_from_expr(expr: Node, src: &str) -> CsReceiver {
    match expr.kind() {
        "identifier" => CsReceiver::Name(node_text(&expr, src).to_string()),
        "member_access_expression" => {
            let txt = node_text(&expr, src);
            if let Some(rest) = txt.strip_prefix("this.") {
                if !rest.contains('.') { return CsReceiver::Name(rest.to_string()); }
            }
            if !txt.contains('.') { return CsReceiver::Name(txt.to_string()); }
            CsReceiver::Unknown(txt.to_string())
        }
        "object_creation_expression" => {
            if let Some(t) = expr.child_by_field_name("type") {
                CsReceiver::NewType(cs_base_type_name(node_text(&t, src)))
            } else { CsReceiver::Unknown(node_text(&expr, src).to_string()) }
        }
        "parenthesized_expression" => {
            let kids = named_noncomment(expr);
            if let Some(k) = kids.last() { cs_receiver_from_expr(*k, src) } else { CsReceiver::Unknown(node_text(&expr, src).to_string()) }
        }
        "generic_name" => CsReceiver::Name(node_text(&expr, src).split('<').next().unwrap_or("").to_string()),
        _ => CsReceiver::Unknown(node_text(&expr, src).to_string()),
    }
}

fn extract_cs_calls(method: Node, src: &str) -> Vec<CsCall> {
    let mut out = Vec::new();
    for n in walk_tree_nodes(method) {
        match n.kind() {
            "invocation_expression" => {
                if let Some(func) = n.child_by_field_name("function") {
                    match func.kind() {
                        "member_access_expression" => {
                            let member = func.child_by_field_name("name").map(|x| node_text(&x, src).to_string()).unwrap_or_default();
                            if !member.is_empty() {
                                let recv = func.child_by_field_name("expression").map(|x| cs_receiver_from_expr(x, src))
                                    .unwrap_or_else(|| CsReceiver::Unknown(String::new()));
                                out.push(CsCall::Member { receiver: recv, member });
                            }
                        }
                        "identifier" => {
                            let member = node_text(&func, src).to_string();
                            // simple calls on implicit this / static imports; resolved only if class env has var? ignore
                            out.push(CsCall::Member { receiver: CsReceiver::Name("__simple__".into()), member });
                        }
                        _ => {}
                    }
                }
            }
            "object_creation_expression" => {
                if let Some(t) = n.child_by_field_name("type") {
                    let name = cs_base_type_name(node_text(&t, src));
                    if !name.is_empty() { out.push(CsCall::New { type_name: name }); }
                }
            }
            _ => {}
        }
    }
    out
}

fn extract_cs_member_reads(method: Node, src: &str) -> Vec<CsCall> {
    let mut out = Vec::new();
    for n in walk_tree_nodes(method) {
        if n.kind() != "member_access_expression" {
            continue;
        }
        if let Some(p) = n.parent() {
            if p.kind() == "invocation_expression" {
                if let Some(f) = p.child_by_field_name("function") {
                    if f.id() == n.id() {
                        continue;
                    }
                }
            }
        }
        let member = n
            .child_by_field_name("name")
            .map(|x| node_text(&x, src).split('<').next().unwrap_or("").trim().to_string())
            .unwrap_or_default();
        if member.is_empty() {
            continue;
        }
        let recv = match n.child_by_field_name("expression") {
            Some(e) => cs_receiver_from_expr(e, src),
            None => CsReceiver::Unknown(String::new()),
        };
        out.push(CsCall::Member { receiver: recv, member });
    }
    out
}

fn cs_initializer_new_type(init: Option<Node>, src: &str, declared: Option<&str>) -> Option<String> {
    let n = init?;
    match n.kind() {
        "object_creation_expression" => n.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src))),
        "implicit_object_creation_expression" => declared
            .filter(|d| !d.is_empty() && *d != "var")
            .map(str::to_string),
        "arrow_expression_clause" => {
            for c in named_noncomment(n) {
                if c.kind() == "object_creation_expression" {
                    return c.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src)));
                }
                if c.kind() == "implicit_object_creation_expression" {
                    return declared
                        .filter(|d| !d.is_empty() && *d != "var")
                        .map(str::to_string);
                }
            }
            None
        }
        "block" => {
            for d in walk_tree_nodes(n) {
                if d.kind() == "return_statement" {
                    for rc in named_noncomment(d) {
                        if rc.kind() == "object_creation_expression" {
                            return rc.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src)));
                        }
                        if rc.kind() == "implicit_object_creation_expression" {
                            return declared
                                .filter(|x| !x.is_empty() && *x != "var")
                                .map(str::to_string);
                        }
                    }
                }
            }
            None
        }
        _ => {
            for c in named_noncomment(n) {
                if c.kind() == "object_creation_expression" {
                    return c.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src)));
                }
                if c.kind() == "implicit_object_creation_expression" {
                    return declared
                        .filter(|d| !d.is_empty() && *d != "var")
                        .map(str::to_string);
                }
            }
            None
        }
    }
}

fn cs_lvalue_name(left: Node, src: &str) -> Option<String> {
    match left.kind() {
        "identifier" => Some(node_text(&left, src).to_string()),
        "member_access_expression" => {
            let txt = node_text(&left, src);
            if let Some(rest) = txt.strip_prefix("this.") { return Some(rest.to_string()); }
            left.child_by_field_name("name").map(|n| node_text(&n, src).to_string())
        }
        _ => None,
    }
}

fn cs_scan_assignments(
    node: Node,
    src: &str,
    env: &mut BTreeMap<String, CsTypeHint>,
    factory_returns: &BTreeMap<String, String>,
) {
    for n in walk_tree_nodes(node) {
        if n.kind() == "assignment_expression" {
            let left = n.child_by_field_name("left");
            let right = n.child_by_field_name("right");
            if let (Some(l), Some(r)) = (left, right) {
                if let Some(name) = cs_lvalue_name(l, src) {
                    let declared = env.get(&name).and_then(|h| h.declared.clone());
                    let new_ty = match r.kind() {
                        "object_creation_expression" => r.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src))),
                        "implicit_object_creation_expression" => declared.filter(|d| !d.is_empty() && d != "var"),
                        "invocation_expression" => r.child_by_field_name("function").and_then(|fn_n| {
                            let (_, fm) = cs_call_member(&fn_n, src);
                            factory_returns.get(&fm).cloned()
                        }),
                        _ => None,
                    };
                    if let Some(ty) = new_ty {
                        let e = env.entry(name).or_default();
                        e.inferred = Some(ty);
                    }
                }
            }
        }
    }
}

fn cs_count_data_rows(node: Node, src: &str) -> usize {
    let mut rows = 0usize;
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "yield_statement" => {
                rows += 1;
                continue;
            }
            "array_creation_expression" | "implicit_array_creation_expression" => {
                let txt = node_text(&n, src);
                let is_nested = n.parent().is_some_and(|p| p.kind() == "initializer_expression");
                if is_nested || txt.contains("new object[]") || txt.contains("new[]") {
                    rows += 1;
                    continue;
                }
            }
            _ => {}
        }
        let mut cur = n.walk();
        for c in n.children(&mut cur) {
            stack.push(c);
        }
    }
    rows
}

fn cs_index_data_sources(root: Node, src: &str) -> BTreeMap<String, usize> {
    let mut map: BTreeMap<String, usize> = BTreeMap::new();
    for n in walk_tree_nodes(root) {
        match n.kind() {
            "property_declaration" | "method_declaration" | "field_declaration" => {
                let name = if n.kind() == "field_declaration" {
                    walk_tree_nodes(n)
                        .into_iter()
                        .find(|c| c.kind() == "variable_declarator")
                        .and_then(|d| d.child_by_field_name("name"))
                        .map(|id| node_text(&id, src).to_string())
                } else {
                    n.child_by_field_name("name").map(|id| node_text(&id, src).to_string())
                };
                if let Some(nm) = name {
                    let count = cs_count_data_rows(n, src);
                    if count > 0 {
                        map.entry(nm).and_modify(|v| *v = (*v).max(count)).or_insert(count);
                    }
                }
            }
            "class_declaration" => {
                if let Some(name) = n.child_by_field_name("name").map(|id| node_text(&id, src).to_string()) {
                    let txt = node_text(&n, src);
                    if txt.contains("IEnumerable") || txt.contains("TheoryData") {
                        let count = cs_count_data_rows(n, src);
                        if count > 0 {
                            map.entry(name).and_modify(|v| *v = (*v).max(count)).or_insert(count);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    map
}

fn cs_extract_attr_data_name(attr_txt: &str) -> Option<String> {
    // Handle `nameof(Prop)` or `"Prop"` or `typeof(Cls)`
    if let Some(pos) = attr_txt.find("nameof(") {
        let rest = &attr_txt[pos + "nameof(".len()..];
        let end = rest.find(')')?;
        let name = rest[..end].trim().rsplit('.').next()?.trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    if let Some(pos) = attr_txt.find("typeof(") {
        let rest = &attr_txt[pos + "typeof(".len()..];
        let end = rest.find(')')?;
        let name = rest[..end].trim().rsplit('.').next()?.trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    if let Some(q1) = attr_txt.find('"') {
        let rest = &attr_txt[q1 + 1..];
        let q2 = rest.find('"')?;
        let name = rest[..q2].trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    None
}

fn cs_count_param_cases(method: Node, src: &str, data_sources: &BTreeMap<String, usize>) -> usize {
    let mut total = 0usize;
    let mut cur = method.walk();
    for child in method.children(&mut cur) {
        if child.kind() != "attribute_list" {
            continue;
        }
        let mut acur = child.walk();
        for attr in child.named_children(&mut acur) {
            if attr.kind() != "attribute" {
                continue;
            }
            let full_txt = node_text(&attr, src);
            let name = attr
                .child_by_field_name("name")
                .map(|n| node_text(&n, src).trim().rsplit('.').next().unwrap_or("").trim())
                .unwrap_or("");
            let base = name.strip_suffix("Attribute").unwrap_or(name);
            match base {
                "InlineData" | "TestCase" => total += 1,
                "MemberData" | "ClassData" => {
                    if let Some(target) = cs_extract_attr_data_name(full_txt) {
                        total += data_sources.get(&target).copied().unwrap_or(1);
                    } else {
                        total += 1;
                    }
                }
                _ => {}
            }
        }
    }
    total
}

fn cs_node_has_boundary_literal(method: Node, src: &str) -> bool {
    for n in walk_tree_nodes(method) {
        match n.kind() {
            "integer_literal" => {
                let raw = node_text(&n, src).trim().replace('_', "");
                let stripped = raw.trim_end_matches(|c: char| matches!(c, 'u' | 'U' | 'l' | 'L' | 'm' | 'M'));
                if matches!(stripped, "0" | "1") {
                    return true;
                }
            }
            "prefix_unary_expression" | "unary_expression" => {
                let raw = node_text(&n, src).trim().replace(' ', "");
                if matches!(raw.as_str(), "-1" | "-1L" | "-1m" | "-1.0" | "-1f" | "-1d") {
                    return true;
                }
            }
            "string_literal" | "verbatim_string_literal" => {
                let raw = node_text(&n, src).trim();
                if matches!(raw, "\"\"" | "@\"\"") {
                    return true;
                }
            }
            "null_literal" => return true,
            "member_access_expression" => {
                let raw = node_text(&n, src).trim();
                if matches!(
                    raw,
                    "string.Empty"
                        | "String.Empty"
                        | "int.MaxValue"
                        | "int.MinValue"
                        | "Int32.MaxValue"
                        | "Int32.MinValue"
                        | "double.NaN"
                        | "Double.NaN"
                        | "decimal.Zero"
                        | "Decimal.Zero"
                ) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

struct CsHelperInfo {
    code: String,
    calls: Vec<String>,
    candidate: bool,
    call_sites: Vec<CsCall>,
    member_reads: Vec<CsCall>,
    local_env: BTreeMap<String, CsTypeHint>,
    assertions: usize,
    mock_setups: usize,
    mock_verifies: usize,
    span: [usize; 2],
}

struct CsTestRaw {
    file_path: String,
    namespace: String,
    usings: Vec<String>,
    test_id: String,
    test_selector: String,
    span: [usize; 2],
    normalized: String,
    inlined_helpers: Vec<String>,
    helper_line_spans: Vec<[usize; 2]>,
    local_env: BTreeMap<String, CsTypeHint>,
    calls: Vec<CsCall>,
    member_reads: Vec<CsCall>,
    assertions: usize,
    mock_setups: usize,
    mock_verifies: usize,
    cannot_fail: bool,
    param_case_count: usize,
    test_has_boundary_inputs: bool,
    assertion_sites: Vec<AssertionSite>,
}

fn cs_usings(root: Node, src: &str) -> Vec<String> {
    let mut out = Vec::new();
    for n in walk_tree_nodes(root) {
        if n.kind() == "using_directive" {
            let txt = node_text(&n, src);
            let mut t = txt.trim().trim_end_matches(';').trim().to_string();
            if let Some(rest) = t.strip_prefix("global ") { t = rest.trim().to_string(); }
            if let Some(rest) = t.strip_prefix("using ") { t = rest.trim().to_string(); }
            if let Some(rest) = t.strip_prefix("static ") { t = rest.trim().to_string(); }
            if let Some(rest) = t.strip_prefix("unsafe ") { t = rest.trim().to_string(); }
            if let Some((_, rhs)) = t.split_once('=') { t = rhs.trim().to_string(); }
            t = t.trim_matches('"').to_string();
            if t.contains(' ') { t = t.split_whitespace().last().unwrap_or("").to_string(); }
            if !t.is_empty() && t.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.') {
                out.push(t);
            }
        }
    }
    out
}

fn cs_namespace_name(node: Node, src: &str) -> String {
    if let Some(n) = node.child_by_field_name("name") {
        node_text(&n, src).split_whitespace().collect::<Vec<_>>().join("")
    } else {
        let kids = named_noncomment(node);
        kids.first().map(|n| node_text(n, src).split_whitespace().collect::<Vec<_>>().join("")).unwrap_or_default()
    }
}

#[allow(clippy::too_many_arguments)]
fn process_cs_container<'a, 't>(
    container: Node<'a>,
    src: &'a str,
    path: &str,
    comment_ranges: &[(usize, usize)],
    mut ns: String,
    usings: &[String],
    index: &mut CsIndex,
    tests: &mut Vec<CsTestRaw>,
    assert_root: Node<'t>,
    assert_helpers: &HashMap<String, Node<'t>>,
) {
    for child in named_noncomment(container) {
        match child.kind() {
            "file_scoped_namespace_declaration" => {
                let n = cs_namespace_name(child, src);
                if ns.is_empty() { ns = n; } else { ns = format!("{}.{}", ns, n); }
            }
            "namespace_declaration" => {
                let n = cs_namespace_name(child, src);
                let newns = if ns.is_empty() { n } else { format!("{}.{}", ns, n) };
                if let Some(body) = child.child_by_field_name("body") {
                    process_cs_container(body, src, path, comment_ranges, newns, usings, index, tests, assert_root, assert_helpers);
                } else {
                    for c in named_noncomment(child) {
                        if c.kind() == "declaration_list" {
                            process_cs_container(c, src, path, comment_ranges, newns.clone(), usings, index, tests, assert_root, assert_helpers);
                        }
                    }
                }
            }
            "class_declaration" | "struct_declaration" | "record_declaration" | "interface_declaration" => {
                process_cs_type(child, src, path, comment_ranges, &ns, None, usings, index, tests, assert_root, assert_helpers);
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_cs_type<'a, 't>(
    type_node: Node<'a>,
    src: &str,
    path: &str,
    comment_ranges: &[(usize, usize)],
    ns: &str,
    outer: Option<&str>,
    usings: &[String],
    index: &mut CsIndex,
    tests: &mut Vec<CsTestRaw>,
    assert_root: Node<'t>,
    assert_helpers: &HashMap<String, Node<'t>>,
) {
    let name = match type_node.child_by_field_name("name") { Some(n) => node_text(&n, src).to_string(), None => return };
    let display = match outer { Some(o) => format!("{}+{}", o, name), None => name.clone() };
    let full = if ns.is_empty() { display.clone() } else { format!("{}.{}", ns, display) };
    let is_iface = type_node.kind() == "interface_declaration";
    let class_code = strip_cs_comments(src, type_node.start_byte(), type_node.end_byte(), comment_ranges);
    // ensure entry/decl
    let class_symbol_id = {
        let entry = index.ensure_class(&full, &name, ns);
        if is_iface {
            entry.is_interface = true;
        }
        if entry.class_symbol_id.is_none() {
            let id = index.add_symbol(path, display.clone(), class_code, cs_line_span(type_node));
            let entry = index.classes.get_mut(&full).unwrap();
            entry.class_symbol_id = Some(id);
            Some(id)
        } else { None }
    };
    if !is_iface && !is_non_production_cs(path) {
        if let Some(base_list) = type_node
            .child_by_field_name("bases")
            .or_else(|| named_noncomment(type_node).into_iter().find(|c| c.kind() == "base_list"))
        {
            for item in named_noncomment(base_list) {
                let raw = cs_base_type_name(node_text(&item, src));
                let simple_base = raw.rsplit('.').next().unwrap_or(&raw);
                if simple_base.len() >= 2
                    && simple_base.starts_with('I')
                    && simple_base.as_bytes()[1].is_ascii_uppercase()
                {
                    let list = index.iface_impls.entry(simple_base.to_string()).or_default();
                    if !list.contains(&full) {
                        list.push(full.clone());
                    }
                }
            }
        }
    }
    let decl_id = {
        let d = CsClassDecl { methods: HashMap::new(), properties: HashMap::new(), property_ids: HashMap::new(), field_ids: HashMap::new() };
        let id = index.decls.len();
        index.decls.push(d);
        let entry = index.classes.get_mut(&full).unwrap();
        entry.decl_ids.push(id);
        id
    };
    let _ = class_symbol_id;
    let body = match type_node.child_by_field_name("body") {
        Some(b) => b,
        None => {
            for c in named_noncomment(type_node) {
                if c.kind() == "declaration_list" { return finish_cs_type_body(c, type_node, src, path, comment_ranges, ns, &display, &full, &name, decl_id, usings, index, tests, assert_root, assert_helpers); }
            }
            return;
        }
    };
    finish_cs_type_body(body, type_node, src, path, comment_ranges, ns, &display, &full, &name, decl_id, usings, index, tests, assert_root, assert_helpers);
}

#[allow(clippy::too_many_arguments)]
fn finish_cs_type_body<'a, 't>(
    body: Node<'a>,
    _type_node: Node<'a>,
    src: &str,
    path: &str,
    comment_ranges: &[(usize, usize)],
    ns: &str,
    display: &str,
    full: &str,
    _simple: &str,
    decl_id: usize,
    usings: &[String],
    index: &mut CsIndex,
    tests: &mut Vec<CsTestRaw>,
    assert_root: Node<'t>,
    assert_helpers: &HashMap<String, Node<'t>>,
) {
    let mut class_env: BTreeMap<String, CsTypeHint> = BTreeMap::new();
    let mut methods: Vec<Node> = Vec::new();
    let mut ctors: Vec<Node> = Vec::new();
    for child in named_noncomment(body) {
        match child.kind() {
            "method_declaration" => {
                methods.push(child);
            }
            "constructor_declaration" => {
                ctors.push(child);
            }
            "field_declaration" => {
                let mods: HashSet<&str> = named_noncomment(child)
                    .into_iter()
                    .filter(|c| c.kind() == "modifier")
                    .map(|c| node_text(&c, src).trim())
                    .collect();
                let index_field = mods.contains("const") || (mods.contains("static") && mods.contains("readonly"));
                for c in named_noncomment(child) {
                    if c.kind() == "variable_declaration" {
                        let declared = c.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src)));
                        for d in named_noncomment(c) {
                            if d.kind() == "variable_declarator" {
                                let dname = d.child_by_field_name("name").map(|n| node_text(&n, src).to_string());
                                if let Some(nm) = dname {
                                    let mut init_node = None;
                                    let nc = named_noncomment(d);
                                    if nc.len() >= 2 { init_node = Some(nc[nc.len() - 1]); }
                                    let inferred = cs_initializer_new_type(init_node, src, declared.as_deref());
                                    let e = class_env.entry(nm.clone()).or_default();
                                    if let Some(dec) = declared.clone() { if !dec.is_empty() && dec != "var" { e.declared = Some(dec); } }
                                    if let Some(inf) = inferred { e.inferred = Some(inf); }
                                    if index_field {
                                        let fcode = strip_cs_comments(src, child.start_byte(), child.end_byte(), comment_ranges);
                                        let fid = index.add_symbol(path, format!("{}.{}", display, nm), fcode, cs_line_span(child));
                                        index.decls[decl_id].field_ids.entry(nm).or_insert(fid);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            "property_declaration" => {
                let declared = child.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src)));
                let pname = child.child_by_field_name("name").map(|n| node_text(&n, src).to_string());
                if let Some(pn) = pname {
                    if let Some(ref dec) = declared {
                        if !dec.is_empty() && dec != "var" {
                            index.decls[decl_id].properties.entry(pn.clone()).or_insert_with(|| dec.clone());
                        }
                    }
                    let pcode = strip_cs_comments(src, child.start_byte(), child.end_byte(), comment_ranges);
                    let pid = index.add_symbol(path, format!("{}.{}", display, pn.clone()), pcode, cs_line_span(child));
                    index.decls[decl_id].property_ids.entry(pn.clone()).or_insert(pid);
                    let value = child.child_by_field_name("value");
                    let inferred = cs_initializer_new_type(value, src, declared.as_deref());
                    let e = class_env.entry(pn).or_default();
                    if let Some(dec) = declared { if !dec.is_empty() && dec != "var" { e.declared = Some(dec); } }
                    if let Some(inf) = inferred { e.inferred = Some(inf); }
                }
            }
            "class_declaration" | "struct_declaration" | "record_declaration" | "interface_declaration" => {
                process_cs_type(child, src, path, comment_ranges, ns, Some(display), usings, index, tests, assert_root, assert_helpers);
            }
            _ => {}
        }
    }
    let data_sources = cs_index_data_sources(assert_root, src);
    // helper methods map
    let mut helpers: BTreeMap<String, CsHelperInfo> = BTreeMap::new();
    let method_infos: Vec<(Node, String, Vec<String>, bool)> = methods.iter().map(|m| {
        let mname = m.child_by_field_name("name").map(|n| node_text(&n, src).to_string()).unwrap_or_default();
        let attrs = cs_attr_names(*m, src);
        let is_test = is_test_attr(&attrs);
        (m.clone(), mname, attrs, is_test)
    }).collect();

    // Infer return types of test-class factory helpers (Create*/Build* and any helper returning `new Concrete(...)`)
    // BEFORE scanning constructors / [SetUp] / InitializeAsync so `_sut = CreateSut()` resolves to Concrete.
    let mut factory_returns: BTreeMap<String, String> = BTreeMap::new();
    for (m, mname, _attrs, is_test) in &method_infos {
        if *is_test || mname.is_empty() {
            continue;
        }
        let declared_ret = m
            .child_by_field_name("type")
            .or_else(|| m.child_by_field_name("returns"))
            .map(|rt| cs_base_type_name(node_text(&rt, src)))
            .filter(|rty| {
                !rty.is_empty()
                    && !matches!(rty.as_str(), "void" | "Task" | "ValueTask" | "string" | "int" | "bool" | "var")
            });
        // Prefer concrete `new ConcreteType(...)` inside the body over an interface return type
        if let Some(inf) = cs_initializer_new_type(m.child_by_field_name("body"), src, declared_ret.as_deref()) {
            factory_returns.insert(mname.clone(), inf);
        } else if let Some(rty) = declared_ret {
            factory_returns.insert(mname.clone(), rty);
        }
    }

    // Scan constructors, [SetUp]/[OneTimeSetUp]/[TestInitialize], and InitializeAsync for concrete field bindings
    for c in ctors {
        cs_scan_assignments(c, src, &mut class_env, &factory_returns);
    }
    for (m, mname, attrs, is_test) in &method_infos {
        if *is_test {
            continue;
        }
        if mname == "InitializeAsync"
            || attrs.iter().any(|a| a == "SetUp" || a == "OneTimeSetUp" || a == "TestInitialize")
        {
            cs_scan_assignments(*m, src, &mut class_env, &factory_returns);
        }
    }
    for (m, mname, attrs, is_test) in &method_infos {
        if *is_test || mname.is_empty() { continue; }
        if attrs.iter().any(|a| a == "SetUp" || a == "OneTimeSetUp" || a == "TestInitialize") { continue; }
        let code = strip_cs_comments(src, m.start_byte(), m.end_byte(), comment_ranges);
        let calls: Vec<String> = walk_tree_nodes(*m).into_iter().filter_map(|n| {
            if n.kind() == "invocation_expression" {
                let f = n.child_by_field_name("function")?;
                let (recv, member) = cs_call_member(&f, src);
                if recv == "__simple__" || recv == "this" {
                    Some(member)
                } else {
                    None
                }
            } else { None }
        }).collect();
        let lname = mname.to_lowercase();
        let (h_assertions, h_setups, h_verifies, _h_cf) = cs_test_signal_counts(*m, src);
        let has_assert_call = h_assertions > 0
            || h_verifies > 0
            || walk_tree_nodes(*m).into_iter().any(|n| {
                if n.kind() == "invocation_expression" {
                    if let Some(f) = n.child_by_field_name("function") {
                        let (recv, member) = cs_call_member(&f, src);
                        let lr = recv.to_lowercase();
                        lr == "assert"
                            || lr.ends_with(".assert")
                            || member.to_lowercase().starts_with("assert")
                            || member == "AssertClean"
                            || member == "Verify"
                            || member == "Should"
                            || member.starts_with("ShouldBe")
                            || member.starts_with("ShouldNotBe")
                            || member.starts_with("ShouldThrow")
                            || member == "Fail"
                            || member.starts_with("Throws")
                    } else { false }
                } else { false }
            });
        let candidate = lname.contains("assert")
            || lname.contains("verify")
            || lname.contains("check")
            || lname.contains("expect")
            || lname.contains("validate")
            || has_assert_call;
        let call_sites = extract_cs_calls(*m, src);
        let member_reads = extract_cs_member_reads(*m, src);
        let mut h_env: BTreeMap<String, CsTypeHint> = BTreeMap::new();
        cs_scan_assignments(*m, src, &mut h_env, &factory_returns);
        let hspan = [m.start_position().row + 1, m.end_position().row + 1];
        helpers.insert(
            mname.clone(),
            CsHelperInfo {
                code,
                calls,
                candidate,
                call_sites,
                member_reads,
                local_env: h_env,
                assertions: h_assertions,
                mock_setups: h_setups,
                mock_verifies: h_verifies,
                span: hspan,
            },
        );
    }
    // 2-hop transitive propagation: mark helpers that call an asserting helper as candidates.
    for _ in 0..2 {
        let cur_cands: HashSet<String> = helpers
            .iter()
            .filter(|(_, h)| h.candidate)
            .map(|(k, _)| k.clone())
            .collect();
        let mut promoted: Vec<String> = Vec::new();
        for (k, h) in &helpers {
            if !h.candidate && h.calls.iter().any(|c| cur_cands.contains(c)) {
                promoted.push(k.clone());
            }
        }
        if promoted.is_empty() {
            break;
        }
        for k in promoted {
            if let Some(h) = helpers.get_mut(&k) {
                h.candidate = true;
            }
        }
    }

    for (m, mname, _attrs, is_test) in method_infos {
        if mname.is_empty() { continue; }
        let code = strip_cs_comments(src, m.start_byte(), m.end_byte(), comment_ranges);
        let sym_id = index.add_symbol(path, format!("{}.{}", display, mname), code, cs_line_span(m));
        index.decls[decl_id].methods.entry(mname.clone()).or_default().push(sym_id);
        if !is_test { continue; }
        // test record
        let mut local_env = class_env.clone();
        // scan local declarations and assignments in method
        for n in walk_tree_nodes(m) {
            if n.kind() == "local_declaration_statement" {
                for c in named_noncomment(n) {
                    if c.kind() == "variable_declaration" {
                        let declared = c.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src)));
                        for d in named_noncomment(c) {
                            if d.kind() == "variable_declarator" {
                                if let Some(nm) = d.child_by_field_name("name").map(|x| node_text(&x, src).to_string()) {
                                    let nc = named_noncomment(d);
                                    let init = if nc.len() >= 2 { Some(nc[nc.len() - 1]) } else { None };
                                    let mut inferred = cs_initializer_new_type(init, src, declared.as_deref());
                                    if inferred.is_none() {
                                        if let Some(init_n) = init {
                                            if init_n.kind() == "invocation_expression" {
                                                if let Some(fn_n) = init_n.child_by_field_name("function") {
                                                    let (_, fm) = cs_call_member(&fn_n, src);
                                                    inferred = factory_returns.get(&fm).cloned();
                                                }
                                            }
                                        }
                                    }
                                    let e = local_env.entry(nm).or_default();
                                    if let Some(dec) = declared.clone() { if !dec.is_empty() && dec != "var" { e.declared = Some(dec); } }
                                    if let Some(inf) = inferred { e.inferred = Some(inf); }
                                }
                            }
                        }
                    }
                }
            }
        }
        cs_scan_assignments(m, src, &mut local_env, &factory_returns);
        let param_case_count = cs_count_param_cases(m, src, &data_sources);
        let test_has_boundary_inputs = cs_node_has_boundary_literal(m, src);
        let calls = extract_cs_calls(m, src);
        let member_reads = extract_cs_member_reads(m, src);
        // helpers transitive
        let mut inlined: Vec<String> = Vec::new();
        let mut helper_line_spans: Vec<[usize; 2]> = Vec::new();
        let mut queued: VecDeque<String> = VecDeque::new();
        let mut queued_set: HashSet<String> = HashSet::new();
        for c in &calls {
            if let CsCall::Member { receiver: CsReceiver::Name(r), member } = c {
                if r == "__simple__" || r == "this" {
                    if let Some(h) = helpers.get(member) {
                        if h.candidate && queued_set.insert(member.clone()) { queued.push_back(member.clone()); }
                    }
                }
            }
        }
        let mut extra_calls: Vec<CsCall> = Vec::new();
        let mut extra_member_reads: Vec<CsCall> = Vec::new();
        let (mut assertions, mut setups, mut verifies, cannot_fail) = cs_test_signal_counts(m, src);
        while let Some(hname) = queued.pop_front() {
            if let Some(h) = helpers.get(&hname) {
                let hcode = h.code.replace(&mname, "test_fn");
                inlined.push(hcode);
                helper_line_spans.push(h.span);
                assertions += h.assertions;
                setups += h.mock_setups;
                verifies += h.mock_verifies;
                for (ek, ev) in &h.local_env {
                    local_env.entry(ek.clone()).or_insert_with(|| ev.clone());
                }
                for cname in &h.calls {
                    if let Some(h2) = helpers.get(cname) {
                        if h2.candidate && queued_set.insert(cname.clone()) { queued.push_back(cname.clone()); }
                    }
                }
                extra_calls.extend(h.call_sites.clone());
                extra_member_reads.extend(h.member_reads.clone());
            }
        }
        let mut all_calls = calls;
        all_calls.extend(extra_calls);
        let mut all_member_reads = member_reads;
        all_member_reads.extend(extra_member_reads);
        let norm = strip_cs_comments(src, m.start_byte(), m.end_byte(), comment_ranges).replace(&mname, "test_fn");
        let start_line = m.start_position().row + 1;
        let end_pos = m.end_position();
        let end_line = if end_pos.column == 0 && end_pos.row > m.start_position().row { end_pos.row } else { end_pos.row + 1 };
        tests.push(CsTestRaw {
            file_path: path.to_string(),
            namespace: ns.to_string(),
            usings: usings.to_vec(),
            test_id: format!("{}::{}", simple_display_class(display), mname),
            test_selector: format!("{}.{}", full, mname),
            span: [start_line, end_line.max(start_line)],
            normalized: norm,
            inlined_helpers: inlined,
            helper_line_spans,
            local_env,
            calls: all_calls,
            member_reads: all_member_reads,
            assertions,
            mock_setups: setups,
            mock_verifies: verifies,
            cannot_fail,
            param_case_count,
            test_has_boundary_inputs,
            assertion_sites: super::extract_assertion_sites_in_tree(
                "csharp",
                path,
                src,
                assert_root,
                [start_line, end_line.max(start_line)],
                assert_helpers,
            ),
        });
    }
}

fn simple_display_class(display: &str) -> String { display.to_string() }

fn strip_cs_comments(src: &str, start: usize, end: usize, comments: &[(usize, usize)]) -> String {
    slice_without(src, start, end, comments)
}

fn resolve_cs_test(raw: &CsTestRaw, index: &CsIndex, test_files: &HashSet<String>) -> (Vec<SutEntry>, HashMap<(String, String), usize>) {
    let mut class_ids: Vec<usize> = Vec::new();
    let mut member_ids: Vec<usize> = Vec::new();
    let mut id_counts: HashMap<usize, usize> = HashMap::new();
    let mut add_ids = |v: Vec<usize>, out: &mut Vec<usize>| {
        for id in v {
            *id_counts.entry(id).or_insert(0) += 1;
            if !out.contains(&id) { out.push(id); }
        }
    };
    let env = &raw.local_env;
    let all_members: Vec<CsCall> = raw.calls.iter().cloned().chain(raw.member_reads.iter().cloned()).collect();
    for call in &all_members {
        match call {
            CsCall::New { type_name } => {
                let syms = index.class_symbols(type_name, &raw.namespace, &raw.usings);
                add_ids(syms, &mut class_ids);
            }
            CsCall::Member { receiver, member } => {
                match receiver {
                    CsReceiver::NewType(ty) => {
                        let syms = index.methods_for_type(ty, &raw.namespace, &raw.usings, member);
                        add_ids(syms, &mut member_ids);
                    }
                    CsReceiver::Name(name) => {
                        if name == "__simple__" { continue; }
                        let mut resolved = false;
                        if let Some(h) = env.get(name) {
                            // Prefer concrete inferred type over interface declared type
                            let ordered_types: Vec<String> = [h.inferred.clone(), h.declared.clone()]
                                .into_iter()
                                .flatten()
                                .collect();
                            for ty in ordered_types {
                                let syms = index.methods_for_type(&ty, &raw.namespace, &raw.usings, member);
                                if !syms.is_empty() {
                                    add_ids(syms, &mut member_ids);
                                    resolved = true;
                                    break;
                                }
                            }
                        }
                        if !resolved {
                            // maybe property chain: var.prop.method (including ICommand Execute/ExecuteAsync slicing)
                            if let Some((base, prop)) = name.split_once('.') {
                                if let Some(h) = env.get(base) {
                                    let ordered_types: Vec<String> = [h.inferred.clone(), h.declared.clone()]
                                        .into_iter()
                                        .flatten()
                                        .collect();
                                    for ty in ordered_types {
                                        if matches!(member.as_str(), "Execute" | "ExecuteAsync") {
                                            if let Some(stem) = prop.strip_suffix("Command") {
                                                for handler in [
                                                    stem.to_string(),
                                                    format!("{stem}Async"),
                                                    format!("On{stem}"),
                                                    format!("On{stem}Async"),
                                                ] {
                                                    let syms = index.methods_for_type(&ty, &raw.namespace, &raw.usings, &handler);
                                                    if !syms.is_empty() {
                                                        add_ids(syms, &mut member_ids);
                                                        resolved = true;
                                                    }
                                                }
                                            }
                                        }
                                        if !resolved {
                                            if let Some(pt) = index.property_type(&ty, &raw.namespace, &raw.usings, prop) {
                                                let syms = index.methods_for_type(&pt, &raw.namespace, &raw.usings, member);
                                                if !syms.is_empty() { add_ids(syms, &mut member_ids); resolved = true; }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !resolved {
                            // static class call (e.g Calculator.Compute)
                            let syms = index.methods_for_type(name, &raw.namespace, &raw.usings, member);
                            add_ids(syms, &mut member_ids);
                        }
                    }
                    CsReceiver::Unknown(txt) => {
                        let simple = txt.strip_prefix("this.").unwrap_or(txt);
                        if !simple.contains('.') {
                            if let Some(h) = env.get(simple) {
                                let ordered_types: Vec<String> = [h.inferred.clone(), h.declared.clone()]
                                    .into_iter()
                                    .flatten()
                                    .collect();
                                for ty in ordered_types {
                                    let syms = index.methods_for_type(&ty, &raw.namespace, &raw.usings, member);
                                    if !syms.is_empty() {
                                        add_ids(syms, &mut member_ids);
                                        break;
                                    }
                                }
                            }
                        } else if let Some((base, prop)) = simple.split_once('.') {
                            if let Some(h) = env.get(base) {
                                let ordered_types: Vec<String> = [h.inferred.clone(), h.declared.clone()]
                                    .into_iter()
                                    .flatten()
                                    .collect();
                                for ty in ordered_types {
                                    if matches!(member.as_str(), "Execute" | "ExecuteAsync") {
                                        if let Some(stem) = prop.strip_suffix("Command") {
                                            for handler in [
                                                stem.to_string(),
                                                format!("{stem}Async"),
                                                format!("On{stem}"),
                                                format!("On{stem}Async"),
                                            ] {
                                                let syms = index.methods_for_type(&ty, &raw.namespace, &raw.usings, &handler);
                                                if !syms.is_empty() {
                                                    add_ids(syms, &mut member_ids);
                                                }
                                            }
                                        }
                                    }
                                    if let Some(pt) = index.property_type(&ty, &raw.namespace, &raw.usings, prop) {
                                        let syms = index.methods_for_type(&pt, &raw.namespace, &raw.usings, member);
                                        if !syms.is_empty() {
                                            add_ids(syms, &mut member_ids);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut map: HashMap<(String, String), SutEntry> = HashMap::new();
    let mut counts: HashMap<(String, String), usize> = HashMap::new();
    // Resolve member symbols first so we can scope class constructors to invoked members.
    for id in member_ids {
        if let Some(sym) = index.symbols.get(id) {
            if test_files.contains(&sym.path) || is_non_production_cs(&sym.path) { continue; }
            let key = (sym.path.clone(), sym.symbol.clone());
            *counts.entry(key.clone()).or_insert(0) += *id_counts.get(&id).unwrap_or(&0);
            map.entry(key).or_insert_with(|| SutEntry {
                path: sym.path.clone(), symbol: sym.symbol.clone(), code: sym.code.clone(), line_span: sym.line_span,
            });
        }
    }
    for id in class_ids {
        if let Some(sym) = index.symbols.get(id) {
            if test_files.contains(&sym.path) || is_non_production_cs(&sym.path) { continue; }
            let prefix = format!("{}.", sym.symbol);
            let has_member = map.keys().any(|(p, s)| p == &sym.path && s.starts_with(&prefix));
            if has_member {
                continue;
            }
            let key = (sym.path.clone(), sym.symbol.clone());
            *counts.entry(key.clone()).or_insert(0) += *id_counts.get(&id).unwrap_or(&0);
            map.entry(key).or_insert_with(|| SutEntry {
                path: sym.path.clone(), symbol: sym.symbol.clone(), code: sym.code.clone(), line_span: sym.line_span,
            });
        }
    }
    let mut out: Vec<SutEntry> = map.into_values().collect();
    out.sort_by(|a, b| (a.path.as_str(), a.symbol.as_str()).cmp(&(b.path.as_str(), b.symbol.as_str())));
    (out, counts)
}

fn cs_referenced_types(tests: &[CsTestRaw]) -> HashSet<String> {
    let mut types: HashSet<String> = HashSet::new();
    let push_ty = |raw: &str, out: &mut HashSet<String>| {
        let base = cs_base_type_name(raw);
        let simple = base.rsplit('.').next().unwrap_or(&base);
        if simple.len() >= 3 && simple != "var" {
            out.insert(simple.to_string());
        }
    };
    for t in tests {
        for h in t.local_env.values() {
            if let Some(d) = &h.declared { push_ty(d, &mut types); }
            if let Some(i) = &h.inferred { push_ty(i, &mut types); }
        }
        for c in t.calls.iter().chain(t.member_reads.iter()) {
            match c {
                CsCall::New { type_name } => push_ty(type_name, &mut types),
                CsCall::Member { receiver: CsReceiver::NewType(ty), .. } => push_ty(ty, &mut types),
                CsCall::Member { receiver: CsReceiver::Name(name), .. } if name != "__simple__" => {
                    push_ty(name, &mut types);
                }
                _ => {}
            }
        }
    }
    types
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
    use rayon::prelude::*;
    let mut records: Vec<DumpRecord> = Vec::new();
    let mut cs_index = CsIndex::new();
    let mut cs_tests: Vec<CsTestRaw> = Vec::new();
    let parse_paths: Vec<String> = match target_tests {
        Some(tset) => {
            // Phase 1: parse target test files only to gather referenced types.
            let mut test_only_index = CsIndex::new();
            let mut test_raws: Vec<CsTestRaw> = Vec::new();
            let mut target_list: Vec<&String> = all_files
                .iter()
                .filter(|p| p.ends_with(".cs") && tset.contains(*p))
                .collect();
            target_list.sort();
            for path in &target_list {
                let full = root.join(path);
                let bytes = fs::read(&full).map_err(|e| ToolError(format!("{}: {}", path, e)))?;
                let text_owned = String::from_utf8_lossy(&bytes).into_owned();
                let src = text_owned.strip_prefix('\u{feff}').unwrap_or(&text_owned).to_string();
                let tree = match crate::csharp::parse_tree(&src) { Some(t) => t, None => continue };
                let rootnode = tree.root_node();
                let usings = cs_usings(rootnode, &src);
                let comments = collect_node_ranges(rootnode, "comment");
                let assert_helpers = super::collect_assertion_helpers("csharp", rootnode, &src);
                process_cs_container(
                    rootnode, &src, path, &comments, String::new(), &usings,
                    &mut test_only_index, &mut test_raws, rootnode, &assert_helpers,
                );
            }
            let ref_types = cs_referenced_types(&test_raws);
            let ref_vec: Vec<String> = ref_types.into_iter().collect();
            let candidates: Vec<&String> = all_files
                .iter()
                .filter(|p| {
                    p.ends_with(".cs")
                        && !tset.contains(*p)
                        && !is_non_production_cs(p)
                })
                .collect();
            let mut matched_prod: Vec<String> = candidates
                .par_iter()
                .filter_map(|p| {
                    if extra_prod.is_some_and(|ep| ep.contains(*p)) {
                        return Some((*p).clone());
                    }
                    let stem = p.rsplit('/').next().unwrap_or(p).strip_suffix(".cs").unwrap_or("");
                    if ref_vec.iter().any(|t| stem == t.as_str() || stem.ends_with(t.as_str())) {
                        return Some((*p).clone());
                    }
                    if ref_vec.is_empty() {
                        return None;
                    }
                    let bytes = fs::read(root.join(p)).ok()?;
                    let text = std::str::from_utf8(&bytes).ok()?;
                    if ref_vec.iter().any(|t| {
                        (text.contains("class ")
                            || text.contains("record ")
                            || text.contains("struct ")
                            || text.contains("interface "))
                            && super::contains_ident(text, t)
                    }) {
                        Some((*p).clone())
                    } else {
                        None
                    }
                })
                .collect();
            matched_prod.extend(target_list.into_iter().cloned());
            matched_prod.sort();
            matched_prod.dedup();
            matched_prod
        }
        None => all_files.iter().filter(|p| p.ends_with(".cs")).cloned().collect(),
    };
    for path in &parse_paths {
        let full = root.join(path);
        let bytes = fs::read(&full).map_err(|e| ToolError(format!("{}: {}", path, e)))?;
        let text_owned = String::from_utf8_lossy(&bytes).into_owned();
        let src = text_owned.strip_prefix('\u{feff}').unwrap_or(&text_owned).to_string();
        let tree = match crate::csharp::parse_tree(&src) { Some(t) => t, None => continue };
        let rootnode = tree.root_node();
        let usings = cs_usings(rootnode, &src);
        let comments = collect_node_ranges(rootnode, "comment");
        let assert_helpers = super::collect_assertion_helpers("csharp", rootnode, &src);
        process_cs_container(
            rootnode,
            &src,
            path,
            &comments,
            String::new(),
            &usings,
            &mut cs_index,
            &mut cs_tests,
            rootnode,
            &assert_helpers,
        );
    }
    cs_tests.retain(|t| crate::csharp::is_csharp_test_file(&t.file_path));
    let cs_test_files: HashSet<String> = cs_tests.iter().map(|t| t.file_path.clone()).collect();
    for raw in &cs_tests {
        let (mut resolved_sut, sut_counts) = resolve_cs_test(raw, &cs_index, &cs_test_files);
        let mut raw_callees: Vec<SutEntry> = Vec::new();
        for entry in &resolved_sut {
            if !is_thin_wrapper(&entry.code) {
                continue;
            }
            let owner_cls = entry.symbol.split_once('.').map(|(c, _)| c);
            for tok in extract_callee_tokens(&entry.code) {
                if entry.symbol == tok || entry.symbol.ends_with(&format!(".{tok}")) {
                    continue;
                }
                if let Some(cls) = owner_cls {
                    for mid in cs_index.methods_for_type(cls, &raw.namespace, &raw.usings, &tok) {
                        let sym = &cs_index.symbols[mid];
                        if !cs_test_files.contains(&sym.path) && !is_non_production_cs(&sym.path) {
                            raw_callees.push(SutEntry {
                                path: sym.path.clone(),
                                symbol: sym.symbol.clone(),
                                code: sym.code.clone(),
                                line_span: sym.line_span,
                            });
                        }
                    }
                }
            }
        }
        let queries = observer_queries(&raw.normalized, &resolved_sut, &raw_callees, &["Assert.", "Should(", "Verify("]);
        raw_callees.extend(take_resolved_observers(&mut resolved_sut, &queries));
        for q in queries {
            for entry in &resolved_sut {
                let Some(cls) = entry.symbol.split_once('.').map(|(c, _)| c) else { continue };
                for sym in &cs_index.symbols {
                    if sym.path == entry.path && sym.symbol == format!("{cls}.{q}") {
                        raw_callees.push(SutEntry {
                            path: sym.path.clone(),
                            symbol: sym.symbol.clone(),
                            code: sym.code.clone(),
                            line_span: sym.line_span,
                        });
                    }
                }
                let Some(cls) = entry.symbol.split_once('.').map(|(c, _)| c) else { continue };
                for mid in cs_index.methods_for_type(cls, &raw.namespace, &raw.usings, &q) {
                    let sym = &cs_index.symbols[mid];
                    if sym.path == entry.path || !cs_test_files.contains(&sym.path) {
                        raw_callees.push(SutEntry {
                            path: sym.path.clone(),
                            symbol: sym.symbol.clone(),
                            code: sym.code.clone(),
                            line_span: sym.line_span,
                        });
                    }
                }
            }
        }
        let resolved_sut_callees = cap_callees(&resolved_sut, raw_callees);
        let (module_ids, module_id, module_resolved) = module_fields(&resolved_sut, &raw.file_path);
        let (sut_file_path, sut_line_span) = sut_fields(&resolved_sut, &sut_counts, &module_id, module_resolved);
        let static_signals = StaticSignals {
            assertions: raw.assertions,
            mock_setups: raw.mock_setups,
            mock_verifies: raw.mock_verifies,
            cannot_fail: raw.cannot_fail,
            rules: Vec::new(),
        };
        let mut taint_signals = compute_taint_signals(
            "csharp",
            &raw.normalized,
            &raw.inlined_helpers,
            &resolved_sut,
            &resolved_sut_callees,
            sut_file_path.as_deref(),
            &static_signals,
        );
        taint_signals.param_case_count = raw.param_case_count;
        taint_signals.test_has_boundary_inputs |= raw.test_has_boundary_inputs;
        records.push(DumpRecord {
            schema_version: 2,
            extractor_version: crate::dump::CURRENT_EXTRACTOR_VERSION.to_string(),
            repo_id: repo_id.to_string(),
            test_id: raw.test_id.clone(),
            test_selector: raw.test_selector.clone(),
            language: "csharp".into(),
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
            static_signals,
            taint_signals,
            assertion_sites: raw.assertion_sites.clone(),
        });
    }

    Ok(records)
}

pub(super) fn extract_records_from_str(file_path: &str, src: &str, repo_id: &str) -> Vec<DumpRecord> {
    let Some(tree) = crate::csharp::parse_tree(src) else { return Vec::new(); };
    let rootnode = tree.root_node();
    let usings = cs_usings(rootnode, src);
    let comments = collect_node_ranges(rootnode, "comment");
    let mut index = CsIndex::new();
    let mut tests: Vec<CsTestRaw> = Vec::new();
    let assert_helpers = super::collect_assertion_helpers("csharp", rootnode, src);
    process_cs_container(
        rootnode,
        src,
        file_path,
        &comments,
        String::new(),
        &usings,
        &mut index,
        &mut tests,
        rootnode,
        &assert_helpers,
    );
    let test_files: HashSet<String> = tests.iter().map(|t| t.file_path.clone()).collect();
    let mut records = Vec::new();
    for raw in &tests {
        let (resolved_sut, sut_counts) = resolve_cs_test(raw, &index, &test_files);
        let resolved_sut_callees: Vec<SutEntry> = Vec::new();
        let (module_ids, module_id, module_resolved) = module_fields(&resolved_sut, &raw.file_path);
        let (sut_file_path, sut_line_span) = sut_fields(&resolved_sut, &sut_counts, &module_id, module_resolved);
        let static_signals = StaticSignals {
            assertions: raw.assertions,
            mock_setups: raw.mock_setups,
            mock_verifies: raw.mock_verifies,
            cannot_fail: raw.cannot_fail,
            rules: Vec::new(),
        };
        let mut taint_signals = compute_taint_signals(
            "csharp",
            &raw.normalized,
            &raw.inlined_helpers,
            &resolved_sut,
            &resolved_sut_callees,
            sut_file_path.as_deref(),
            &static_signals,
        );
        taint_signals.param_case_count = raw.param_case_count;
        taint_signals.test_has_boundary_inputs |= raw.test_has_boundary_inputs;
        records.push(DumpRecord {
            schema_version: 2,
            extractor_version: crate::dump::CURRENT_EXTRACTOR_VERSION.to_string(),
            repo_id: repo_id.to_string(),
            test_id: raw.test_id.clone(),
            test_selector: raw.test_selector.clone(),
            language: "csharp".into(),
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
            static_signals,
            taint_signals,
            assertion_sites: raw.assertion_sites.clone(),
        });
    }
    records
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    struct TestTempDir(std::path::PathBuf);
    impl TestTempDir {
        fn new() -> Self {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "ta_cs_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn param_case_count_inline_data_and_boundary_inputs() {
        let src = r#"
public class MathTests {
    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(42)]
    public void Computes(int x) {
        Assert.Equal(x, x);
    }
}
"#;
        let recs = extract_records_from_str("Tests/MathTests.cs", src, "r");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].taint_signals.param_case_count, 3);
        assert!(recs[0].taint_signals.test_has_boundary_inputs);
    }

    #[test]
    fn param_case_count_member_data_yield_rows() {
        let src = r#"
public class MemberDataTests {
    public static IEnumerable<object[]> Cases() {
        yield return new object[] { 10, 20 };
        yield return new object[] { 30, 40 };
        yield return new object[] { 50, 60 };
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void HandlesCases(int a, int b) {
        Assert.Equal(a + b, b + a);
    }
}
"#;
        let recs = extract_records_from_str("Tests/MemberDataTests.cs", src, "r");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].taint_signals.param_case_count, 3);
    }

    #[test]
    fn param_case_count_class_data_and_boundary_constants() {
        let src = r#"
public class BadInputs : IEnumerable<object[]> {
    public IEnumerator<object[]> GetEnumerator() {
        yield return new object[] { string.Empty };
        yield return new object[] { int.MaxValue };
    }
}
public class ClassDataTests {
    [Theory]
    [ClassData(typeof(BadInputs))]
    public void Rejects(object v) {
        Assert.NotNull(v);
    }
}
"#;
        let recs = extract_records_from_str("Tests/ClassDataTests.cs", src, "r");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].taint_signals.param_case_count, 2);
    }

    #[test]
    fn di_field_binding_target_typed_new_and_factory_helper() {
        let dir = TestTempDir::new();
        let prod = dir.path().join("src/OrderService.cs");
        let test = dir.path().join("tests/OrderServiceTests.cs");
        fs::create_dir_all(prod.parent().unwrap()).unwrap();
        fs::create_dir_all(test.parent().unwrap()).unwrap();
        fs::write(
            &prod,
            r#"
namespace App {
    public interface IOrderService { int Total(); }
    public class OrderService : IOrderService {
        public int Total() => 42;
    }
}
"#,
        )
        .unwrap();
        fs::write(
            &test,
            r#"
using App;
namespace App.Tests {
    public class OrderServiceTests {
        private readonly IOrderService _sut;
        private readonly OrderService _direct = new();
        public OrderServiceTests() {
            _sut = CreateSut();
        }
        private IOrderService CreateSut() => new OrderService();

        [Fact]
        public void Totals() {
            _sut.Total().Should().Be(42);
            _direct.Total().Should().Be(42);
        }
    }
}
"#,
        )
        .unwrap();
        let files = vec!["src/OrderService.cs".to_string(), "tests/OrderServiceTests.cs".to_string()];
        let recs = collect_records(dir.path(), "r", &files).unwrap();
        assert_eq!(recs.len(), 1);
        assert!(
            recs[0].resolved_sut.iter().any(|s| s.symbol == "OrderService.Total"),
            "resolved_sut={:?}",
            recs[0].resolved_sut
        );
    }

    #[test]
    fn icommand_execute_slices_to_backing_handler_on_viewmodel() {
        let dir = TestTempDir::new();
        let prod = dir.path().join("src/SetupViewModel.cs");
        let test = dir.path().join("tests/SetupViewModelTests.cs");
        fs::create_dir_all(prod.parent().unwrap()).unwrap();
        fs::create_dir_all(test.parent().unwrap()).unwrap();
        fs::write(
            &prod,
            r#"
namespace App {
    public class SetupViewModel {
        public ICommand AddSetupVersionCommand { get; }
        public void AddSetupVersion() { }
    }
}
"#,
        )
        .unwrap();
        fs::write(
            &test,
            r#"
using App;
namespace App.Tests {
    public class SetupViewModelTests {
        private SetupViewModel _vm;
        public async Task InitializeAsync() {
            _vm = new SetupViewModel();
        }
        [Fact]
        public void AddsVersion() {
            _vm.AddSetupVersionCommand.Execute(null);
            Assert.True(true);
        }
    }
}
"#,
        )
        .unwrap();
        let files = vec!["src/SetupViewModel.cs".to_string(), "tests/SetupViewModelTests.cs".to_string()];
        let recs = collect_records(dir.path(), "r", &files).unwrap();
        assert_eq!(recs.len(), 1);
        assert!(
            recs[0].resolved_sut.iter().any(|s| s.symbol == "SetupViewModel.AddSetupVersion"),
            "resolved_sut={:?}",
            recs[0].resolved_sut
        );
        assert!(recs[0].taint_signals.test_has_boundary_inputs);
    }

    #[test]
    fn nsubstitute_received_counts_as_mock_verify() {
        let src = r#"
public class SubTests {
    [Fact]
    public void Saves() {
        _repo.Received(1).Save(Arg.Is<Order>(o => o.Total == 42));
    }
}
"#;
        let recs = extract_records_from_str("Tests/SubTests.cs", src, "r");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].static_signals.mock_verifies, 1);
        assert_eq!(recs[0].taint_signals.mock_verify_predicate_count, 1);
    }
}
