use crate::discover::discover_all_files;
use crate::pyast::*;
use crate::pyparse::{ast_from_tree, parse_python_tree};
use crate::rules::{is_python_test_file, PythonModule, Scanner, ToolError, EXTERNAL_ROOTS};
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;
use std::rc::Rc;
use tree_sitter::Node;

#[derive(Clone, Debug, Serialize)]
pub struct DumpRecord {
    pub repo_id: String,
    pub test_id: String,
    pub test_selector: String,
    pub language: String,
    pub file_path: String,
    pub span: [usize; 2],
    pub test_code_normalized: String,
    pub inlined_helpers: Vec<String>,
    pub resolved_sut: Vec<SutEntry>,
    pub module_ids: Vec<String>,
    pub module_id: String,
    pub module_resolved: bool,
    pub sut_file_path: Option<String>,
    pub sut_line_span: Option<[usize; 2]>,
    pub static_signals: StaticSignals,
}

#[derive(Clone, Debug, Serialize)]
pub struct SutEntry {
    pub path: String,
    pub symbol: String,
    pub code: String,
    pub line_span: [usize; 2],
}

#[derive(Clone, Debug, Serialize)]
pub struct StaticSignals {
    pub assertions: usize,
    pub mock_setups: usize,
    pub mock_verifies: usize,
    pub cannot_fail: bool,
    pub rules: Vec<String>,
}

struct PySourceFile {
    path: String,
    src: String,
    ast: Rc<PyNode>,
    module: Rc<PythonModule>,
    comment_ranges: Vec<(usize, usize)>,
    docstring_ranges: Vec<(usize, usize)>,
}

impl PySourceFile {
    fn load(root: &Path, rel: &str) -> Result<Option<Rc<PySourceFile>>, ToolError> {
        let full = root.join(rel);
        let bytes = fs::read(&full).map_err(|e| ToolError(format!("{}: {}", rel, e)))?;
        let text_owned = String::from_utf8_lossy(&bytes).into_owned();
        let src = text_owned.strip_prefix('\u{feff}').unwrap_or(&text_owned).to_string();
        let tree = match parse_python_tree(&src) { Some(t) => t, None => return Ok(None) };
        let ast = match ast_from_tree(tree.root_node(), &src) { Some(a) => a, None => return Ok(None) };
        let roots = tree.root_node();
        let comment_ranges = collect_node_ranges(roots, "comment");
        let docstring_ranges = collect_py_docstring_ranges(roots);
        let module = Rc::new(PythonModule::new(rel.to_string(), ast.clone()));
        let _ = tree;
        Ok(Some(Rc::new(PySourceFile { path: rel.to_string(), src, ast, module, comment_ranges, docstring_ranges })))
    }
}

fn collect_node_ranges(root: Node, kind: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n.kind() == kind { out.push((n.start_byte(), n.end_byte())); }
        let mut cur = n.walk();
        for c in n.children(&mut cur) {
            // avoid leaf traversal overhead? still fine
            stack.push(c);
        }
    }
    out.sort();
    out
}

fn named_noncomment<'t>(n: Node<'t>) -> Vec<Node<'t>> {
    let mut out = Vec::new();
    let mut cur = n.walk();
    for c in n.named_children(&mut cur) {
        if c.kind() != "comment" && c.kind() != "line_continuation" { out.push(c); }
    }
    out
}

fn collect_py_docstring_ranges(root: Node) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        let k = n.kind();
        if k == "module" {
            let kids = named_noncomment(n);
            if let Some(first) = kids.first() {
                if is_string_stmt(*first) { out.push((first.start_byte(), first.end_byte())); }
            }
        } else if k == "function_definition" || k == "class_definition" {
            let mut block: Option<Node> = n.child_by_field_name("body");
            if block.is_none() {
                for c in named_noncomment(n) {
                    if c.kind() == "block" { block = Some(c); break; }
                }
            }
            if let Some(b) = block {
                let kids = named_noncomment(b);
                if let Some(first) = kids.first() {
                    if is_string_stmt(*first) { out.push((first.start_byte(), first.end_byte())); }
                }
            }
        }
        let mut cur = n.walk();
        for c in n.children(&mut cur) { stack.push(c); }
    }
    out.sort();
    out
}

fn is_string_stmt(n: Node) -> bool {
    if n.kind() != "expression_statement" { return false; }
    let kids = named_noncomment(n);
    if let Some(first) = kids.first() {
        return first.kind() == "string" || first.kind() == "concatenated_string";
    }
    false
}

fn slice_without(source: &str, start: usize, end: usize, ranges: &[(usize, usize)]) -> String {
    let mut rs: Vec<(usize, usize)> = ranges.iter().filter_map(|(a, b)| {
        let s = (*a).max(start);
        let e = (*b).min(end);
        if e > s { Some((s, e)) } else { None }
    }).collect();
    rs.sort();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in rs {
        if let Some(last) = merged.last_mut() {
            if a <= last.1 { last.1 = last.1.max(b); continue; }
        }
        merged.push((a, b));
    }
    let mut out = String::new();
    let mut pos = start;
    for (a, b) in merged {
        if a > pos { out.push_str(&source[pos..a]); }
        pos = b.max(pos);
    }
    if pos < end { out.push_str(&source[pos..end]); }
    out
}

fn normalize_python_code(sf: &PySourceFile, start: usize, end: usize, orig_test_name: &str) -> String {
    let mut ranges = sf.comment_ranges.clone();
    ranges.extend(sf.docstring_ranges.iter().copied());
    let raw = slice_without(&sf.src, start, end, &ranges);
    let repl = if orig_test_name.is_empty() { raw } else { raw.replace(orig_test_name, "test_fn") };
    repl
}

fn strip_python_comments(sf_src: &str, start: usize, end: usize, comments: &[(usize, usize)]) -> String {
    slice_without(sf_src, start, end, comments)
}

fn py_module_in(root: &Path, base: &str, rel: &str) -> Option<String> {
    let stem = if base.is_empty() { rel.to_string() } else { format!("{}/{}", base, rel) };
    [format!("{}.py", stem), format!("{}/__init__.py", stem)].into_iter().find(|c| root.join(c).is_file())
}

fn resolve_py_module(root: &Path, source_roots: &[String], from_path: &str, dotted_name: &str) -> Option<String> {
    let rel = dotted_name.trim_start_matches('.').replace('.', "/");
    if dotted_name.starts_with('.') {
        return py_module_in(root, "", &rel);
    }
    let dirs: Vec<&str> = from_path.split('/').collect();
    let dirs = &dirs[..dirs.len().saturating_sub(1)];
    if let Some(hit) = (0..=dirs.len()).rev().find_map(|i| py_module_in(root, &dirs[..i].join("/"), &rel)) {
        return Some(hit);
    }
    if EXTERNAL_ROOTS.contains(&rel.split('/').next().unwrap_or("")) {
        return None;
    }
    // Outside the test's own directories only an unambiguous closest import root counts.
    let hits: Vec<(usize, String)> = source_roots.iter().filter_map(|base| {
        let shared = base.split('/').zip(dirs.iter()).take_while(|(a, b)| a == *b).count();
        py_module_in(root, base, &rel).map(|hit| (shared, hit))
    }).collect();
    let closest = hits.iter().map(|h| h.0).max()?;
    let mut best = hits.into_iter().filter(|h| h.0 == closest);
    match (best.next(), best.next()) {
        (Some((_, hit)), None) => Some(hit),
        _ => None,
    }
}

/// Directories a test run would put on sys.path: above each outermost package, and every src/.
fn py_source_roots(root: &Path, files: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for path in files.iter().filter(|p| p.ends_with(".py") && !is_non_production_py(p)) {
        let parts: Vec<&str> = path.split('/').collect();
        let mut depth = parts.len() - 1;
        while depth > 0 && root.join(parts[..depth].join("/")).join("__init__.py").is_file() {
            depth -= 1;
        }
        let src = parts[..parts.len() - 1].iter().position(|part| *part == "src").map(|i| i + 1);
        for d in [Some(depth), src].into_iter().flatten().filter(|d| *d > 0) {
            out.push(parts[..d].join("/"));
        }
    }
    out.sort();
    out.dedup();
    out
}

fn is_non_production_py(path: &str) -> bool {
    if is_python_test_file(path) { return true; }
    let parts: Vec<&str> = path.split('/').collect();
    let name = parts.last().copied().unwrap_or(path);
    if name == "conftest.py" { return true; }
    if parts.iter().any(|seg| *seg == "tests" || *seg == "test") { return true; }
    let lower = name.to_lowercase();
    lower.contains("helper") || lower.contains("fixture") || lower.contains("support") || lower.contains("conftest")
}

fn is_non_production_cs(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').collect();
    if parts.iter().any(|seg| *seg == "tests" || *seg == "test") { return true; }
    let name = parts.last().copied().unwrap_or(path).to_lowercase();
    name.contains("test") || name.contains("helper") || name.contains("fixture")
}

struct PySymbol {
    path: String,
    symbol: String,
    code: String,
    line_span: [usize; 2],
    is_class: bool,
    class_name: Option<String>,
}

struct PyClassSyms {
    methods: HashMap<String, usize>,
}

struct PyModuleSyms {
    imports: HashMap<String, String>,
    top: HashMap<String, usize>,
    classes: HashMap<String, PyClassSyms>,
}

struct PyProdIndex {
    source_roots: Vec<String>,
    symbols: Vec<PySymbol>,
    modules: HashMap<String, PyModuleSyms>,
}

impl PyProdIndex {
    fn build(root: &Path, files: &[String]) -> Result<Self, ToolError> {
        let mut index = PyProdIndex { source_roots: py_source_roots(root, files), symbols: Vec::new(), modules: HashMap::new() };
        for path in files {
            if !path.ends_with(".py") || is_non_production_py(path) { continue; }
            let sf = match PySourceFile::load(root, path)? { Some(s) => s, None => continue };
            index.add_module(&sf);
        }
        Ok(index)
    }

    fn add_symbol(&mut self, path: &str, symbol: String, code: String, line_span: [usize; 2], is_class: bool, class_name: Option<String>) -> usize {
        let id = self.symbols.len();
        self.symbols.push(PySymbol { path: path.to_string(), symbol, code, line_span, is_class, class_name });
        id
    }

    fn add_module(&mut self, sf: &PySourceFile) {
        let mut mod_syms = PyModuleSyms { imports: py_import_bindings(&sf.module), top: HashMap::new(), classes: HashMap::new() };
        let body = match &sf.ast.kind { PyKind::Module { body } => body, _ => return };
        for node in body {
            match &node.kind {
                PyKind::FunctionDef { name, .. } => {
                    let code = strip_python_comments(&sf.src, node.start_byte, node.end_byte, &sf.comment_ranges);
                    let start_line = match &node.kind { PyKind::FunctionDef { full_start_line, .. } => *full_start_line, _ => node.line };
                    let id = self.add_symbol(&sf.path, name.clone(), code, [start_line, node.end_line.max(start_line)], false, None);
                    mod_syms.top.entry(name.clone()).or_insert(id);
                }
                PyKind::ClassDef { name, body: cbody, .. } => {
                    let full_start = node.start_byte;
                    let cls_code = strip_python_comments(&sf.src, full_start, node.end_byte, &sf.comment_ranges);
                    let cls_start = match &node.kind { PyKind::ClassDef { full_start_line, .. } => *full_start_line, _ => node.line };
                    let class_id = self.add_symbol(&sf.path, name.clone(), cls_code, [cls_start, node.end_line.max(cls_start)], true, Some(name.clone()));
                    let mut methods = HashMap::new();
                    for item in cbody {
                        if let PyKind::FunctionDef { name: mname, .. } = &item.kind {
                            let mcode = strip_python_comments(&sf.src, item.start_byte, item.end_byte, &sf.comment_ranges);
                            let mstart = match &item.kind { PyKind::FunctionDef { full_start_line, .. } => *full_start_line, _ => item.line };
                            let mid = self.add_symbol(&sf.path, format!("{}.{}", name, mname), mcode, [mstart, item.end_line.max(mstart)], false, Some(name.clone()));
                            methods.entry(mname.clone()).or_insert(mid);
                        }
                    }
                    mod_syms.classes.insert(name.clone(), PyClassSyms { methods });
                    mod_syms.top.entry(name.clone()).or_insert(class_id);
                }
                _ => {}
            }
        }
        self.modules.insert(sf.path.clone(), mod_syms);
    }

    fn resolve_dotted(&self, root: &Path, from_path: &str, full: &str) -> Vec<usize> {
        self.resolve_dotted_at(root, from_path, full, 0)
    }

    fn resolve_dotted_at(&self, root: &Path, from_path: &str, full: &str, hops: usize) -> Vec<usize> {
        let clean = full.trim_start_matches('.');
        if clean.is_empty() { return Vec::new(); }
        let parts: Vec<&str> = clean.split('.').collect();
        for k in (1..=parts.len()).rev() {
            let prefix = parts[..k].join(".");
            let Some(path) = resolve_py_module(root, &self.source_roots, from_path, &prefix) else { continue; };
            let Some(ms) = self.modules.get(&path) else { continue; };
            if k == parts.len() { continue; }
            let rem = &parts[k..];
            let first = rem[0];
            if let Some(&top_id) = ms.top.get(first) {
                if rem.len() == 1 {
                    return vec![top_id];
                }
                if self.symbols[top_id].is_class {
                    if let Some(cls) = ms.classes.get(first) {
                        if let Some(&mid) = cls.methods.get(rem[1]) {
                            return vec![mid];
                        }
                    }
                }
            }
            if let Some(target) = ms.imports.get(first).filter(|_| hops < 4 && !ms.top.contains_key(first)) {
                let full = std::iter::once(target.as_str()).chain(rem[1..].iter().copied()).collect::<Vec<_>>().join(".");
                return self.resolve_dotted_at(root, &path, &full, hops + 1);
            }
            // if path matched but symbol not found, don't fall back to shorter package guesses here
            return Vec::new();
        }
        Vec::new()
    }
}

fn py_import_bindings(module: &PythonModule) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for (local, (target, member)) in &module.imports {
        let base = target.trim_start_matches('.').to_string();
        let prefix = match member {
            Some(m) => format!("{}.{}", base, m),
            None => base,
        };
        out.insert(local.clone(), prefix);
    }
    out
}

fn expand_dotted_imports(dotted: &str, bindings: &HashMap<String, String>) -> Option<String> {
    if dotted.is_empty() { return None; }
    let mut it = dotted.split('.');
    let head = it.next()?;
    let prefix = bindings.get(head)?;
    let rest: Vec<&str> = it.collect();
    if rest.is_empty() { Some(prefix.clone()) } else { Some(format!("{}.{}", prefix, rest.join("."))) }
}

fn py_dotted(node: &PyNode) -> String { dotted(node) }

fn is_fixture_node(node: &PyNode) -> bool {
    if let PyKind::FunctionDef { decorators, .. } = &node.kind {
        decorators.iter().any(|d| {
            let text = match &d.kind { PyKind::Call { func, .. } => dotted(func), _ => dotted(d) };
            text.split('.').last().unwrap_or("") == "fixture"
        })
    } else { false }
}

fn py_fn_name(node: &PyNode) -> Option<&str> {
    if let PyKind::FunctionDef { name, .. } = &node.kind { Some(name) } else { None }
}

fn py_call_names(node: &PyNode) -> Vec<String> {
    let mut out = Vec::new();
    for sub in walk_bfs(node) {
        if let PyKind::Call { func, .. } = &sub.kind {
            let n = match &func.kind {
                PyKind::Name { id, .. } => id.clone(),
                PyKind::Attribute { value, attr } => {
                    if let PyKind::Name { id, .. } = &value.kind {
                        if id == "self" || id == "cls" { attr.clone() } else { String::new() }
                    } else { String::new() }
                }
                _ => String::new(),
            };
            if !n.is_empty() { out.push(n); }
        }
    }
    out
}

fn py_node_has_assertionish(node: &PyNode) -> bool {
    for sub in walk_bfs(node) {
        match &sub.kind {
            PyKind::Assert { .. } => return true,
            PyKind::Raise { .. } => return true,
            PyKind::Call { .. } => {
                let n = call_name(sub);
                if n.starts_with("assert") || matches!(n.as_str(), "verify" | "check" | "expect" | "validate" | "fail" | "raises" | "warns") {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn is_helper_candidate(name: &str, node: &PyNode) -> bool {
    if is_fixture_node(node) { return true; }
    let lname = name.to_lowercase();
    lname.contains("assert") || lname.contains("verify") || lname.contains("check")
        || lname.contains("expect") || lname.contains("validate")
        || py_node_has_assertionish(node)
}

fn py_all_params(node: &PyNode) -> Vec<String> {
    if let PyKind::FunctionDef { params, posonly, kwonly, vararg, kwarg, .. } = &node.kind {
        let mut out = Vec::new();
        out.extend(params.iter().cloned());
        out.extend(posonly.iter().cloned());
        out.extend(kwonly.iter().cloned());
        if let Some(v) = vararg { out.push(v.clone()); }
        if let Some(v) = kwarg { out.push(v.clone()); }
        out
    } else { Vec::new() }
}

struct PyDefs {
    file: Rc<PySourceFile>,
    map: HashMap<String, Rc<PyNode>>,
}

fn collect_py_defs(file: &Rc<PySourceFile>, owner: Option<&Rc<PyNode>>) -> PyDefs {
    let mut map = HashMap::new();
    let body = match &file.ast.kind { PyKind::Module { body } => body, _ => return PyDefs { file: file.clone(), map } };
    for node in body {
        if let PyKind::FunctionDef { name, .. } = &node.kind {
            if !name.starts_with("test") || is_fixture_node(node) {
                map.entry(name.clone()).or_insert_with(|| node.clone());
            }
        } else if let PyKind::ClassDef { body: cbody, .. } = &node.kind {
            for item in cbody {
                if let PyKind::FunctionDef { name: mname, .. } = &item.kind {
                    map.entry(mname.clone()).or_insert_with(|| item.clone());
                }
            }
        }
    }
    if let Some(o) = owner {
        if let PyKind::ClassDef { body: cbody, .. } = &o.kind {
            for item in cbody {
                if let PyKind::FunctionDef { name, .. } = &item.kind {
                    map.entry(name.clone()).or_insert_with(|| item.clone());
                }
            }
        }
    }
    PyDefs { file: file.clone(), map }
}

fn py_test_entries(file: &Rc<PySourceFile>) -> Vec<(String, Rc<PyNode>, Option<Rc<PyNode>>)> {
    let mut out = Vec::new();
    let body = match &file.ast.kind { PyKind::Module { body } => body, _ => return out };
    for node in body {
        match &node.kind {
            PyKind::FunctionDef { name, .. } if name.starts_with("test") && !is_fixture_node(node) => {
                out.push((name.clone(), node.clone(), None));
            }
            PyKind::ClassDef { name: cname, body: cbody, .. } => {
                for item in cbody {
                    if let PyKind::FunctionDef { name, .. } = &item.kind {
                        if name.starts_with("test") && !is_fixture_node(item) {
                            out.push((format!("{}::{}", cname, name), item.clone(), Some(node.clone())));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

const PY_SETUP_METHODS: &[&str] = &["setUp", "setUpClass", "asyncSetUp", "setup", "setup_method", "setup_class"];

type PyScope = (Rc<PySourceFile>, Rc<PyNode>);

struct PyHelperCollector<'a> {
    source_roots: Vec<String>,
    root: &'a Path,
    cache: HashMap<String, Option<Rc<PySourceFile>>>,
    conftest_cache: HashMap<String, Option<Rc<PySourceFile>>>,
}

impl<'a> PyHelperCollector<'a> {
    fn new(root: &'a Path, source_roots: Vec<String>) -> Self { PyHelperCollector { source_roots, root, cache: HashMap::new(), conftest_cache: HashMap::new() } }

    fn load(&mut self, rel: &str) -> Option<Rc<PySourceFile>> {
        if let Some(v) = self.cache.get(rel) { return v.clone(); }
        let loaded = PySourceFile::load(self.root, rel).ok().flatten();
        self.cache.insert(rel.to_string(), loaded.clone());
        loaded
    }

    fn conftests(&mut self, path: &str) -> Vec<Rc<PySourceFile>> {
        let parts: Vec<&str> = path.split('/').collect();
        let dirparts = &parts[..parts.len().saturating_sub(1)];
        let mut out = Vec::new();
        for i in (0..=dirparts.len()).rev() {
            let mut cparts = dirparts[..i].to_vec();
            cparts.push("conftest.py");
            let cand = cparts.join("/");
            if !self.root.join(&cand).is_file() { continue; }
            if let Some(v) = self.conftest_cache.get(&cand) {
                if let Some(f) = v { out.push(f.clone()); }
                continue;
            }
            let loaded = PySourceFile::load(self.root, &cand).ok().flatten();
            self.conftest_cache.insert(cand, loaded.clone());
            if let Some(f) = loaded { out.push(f); }
        }
        out
    }

    fn collect_for_test(
        &mut self,
        test_file: &Rc<PySourceFile>,
        test_node: &Rc<PyNode>,
        owner: Option<&Rc<PyNode>>,
        bindings: &HashMap<String, String>,
    ) -> Vec<String> {
        let local_defs = collect_py_defs(test_file, owner);
        let conftests = self.conftests(&test_file.path);
        let conftest_defs: Vec<PyDefs> = conftests.iter().map(|c| collect_py_defs(c, None)).collect();
        let mut seen: HashSet<(String, usize)> = HashSet::new();
        let mut out: Vec<String> = Vec::new();
        let mut queue: VecDeque<(Rc<PySourceFile>, Rc<PyNode>)> = VecDeque::new();
        let mut queued: HashSet<(String, usize)> = HashSet::new();
        let test_orig_name = py_fn_name(test_node).unwrap_or("").to_string();

        // fixture params
        for p in py_all_params(test_node) {
            if p == "self" || p == "cls" { continue; }
            let mut found: Option<(Rc<PySourceFile>, Rc<PyNode>)> = None;
            if let Some(n) = local_defs.map.get(&p) {
                if is_fixture_node(n) { found = Some((local_defs.file.clone(), n.clone())); }
            }
            if found.is_none() {
                for (cf, cd) in test_file_conftest_pairs(&test_file.path, &conftests, &conftest_defs) {
                    if let Some(n) = cf.map.get(&p) {
                        if is_fixture_node(n) { found = Some((cd.clone(), n.clone())); break; }
                    }
                }
            }
            if let Some((f, n)) = found {
                let key = (f.path.clone(), n.start_byte);
                if queued.insert(key) { queue.push_back((f, n)); }
            }
        }

        let mut call_stack: VecDeque<(Rc<PySourceFile>, Rc<PyNode>, HashMap<String, String>)> = VecDeque::new();
        call_stack.push_back((test_file.clone(), test_node.clone(), bindings.clone()));

        while let Some((cur_file, cur_node, cur_bind)) = call_stack.pop_front() {
            for cname in py_call_names(&cur_node) {
                let mut found: Option<(Rc<PySourceFile>, Rc<PyNode>)> = None;
                if let Some(n) = local_defs.map.get(&cname) {
                    if is_helper_candidate(&cname, n) && !n.name_starts_test_py() {
                        found = Some((local_defs.file.clone(), n.clone()));
                    }
                }
                if found.is_none() {
                    for (cf, cd) in test_file_conftest_pairs(&test_file.path, &conftests, &conftest_defs) {
                        if let Some(n) = cf.map.get(&cname) {
                            if is_helper_candidate(&cname, n) {
                                found = Some((cd.clone(), n.clone())); break;
                            }
                        }
                    }
                }
                if found.is_none() {
                    // imported helper from repo module (test support)
                    if let Some(target) = expand_dotted_imports(&cname, &cur_bind) {
                        if let Some((modpath, member)) = split_module_and_symbol(self.root, &self.source_roots, &cur_file.path, &target) {
                            if is_non_production_py(&modpath) || modpath.ends_with(".py") {
                                if let Some(hf) = self.load(&modpath) {
                                    if let Some(n) = collect_py_defs(&hf, None).map.get(&member) {
                                        if is_helper_candidate(&member, n) {
                                            found = Some((hf.clone(), n.clone()));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some((f, n)) = found {
                    let key = (f.path.clone(), n.start_byte);
                    if queued.insert(key.clone()) {
                        queue.push_back((f, n));
                    }
                }
            }
        }

        while let Some((f, n)) = queue.pop_front() {
            let key = (f.path.clone(), n.start_byte);
            if !seen.insert(key) { continue; }
            let norm = normalize_python_code(&f, n.full_start_byte_py(), n.end_byte, &test_orig_name);
            out.push(norm);
            // transitive calls and fixture params in helper
            let defs = collect_py_defs(&f, None);
            let cdefs: Vec<PyDefs> = self.conftests(&f.path).iter().map(|c| collect_py_defs(c, None)).collect();
            let cfts = self.conftests(&f.path);
            for p in py_all_params(&n) {
                if p == "self" || p == "cls" { continue; }
                if let Some(d) = defs.map.get(&p) {
                    if is_fixture_node(d) {
                        let k = (defs.file.path.clone(), d.start_byte);
                        if queued.insert(k) { queue.push_back((defs.file.clone(), d.clone())); }
                    }
                }
                for (ci, cfile) in cfts.iter().enumerate() {
                    if let Some(d) = cdefs.get(ci).and_then(|cd| cd.map.get(&p)) {
                        if is_fixture_node(d) {
                            let k = (cfile.path.clone(), d.start_byte);
                            if queued.insert(k) { queue.push_back((cfile.clone(), d.clone())); }
                        }
                    }
                }
            }
            for cname in py_call_names(&n) {
                if let Some(d) = defs.map.get(&cname) {
                    if is_helper_candidate(&cname, d) && !d.name_starts_test_py() {
                        let k = (defs.file.path.clone(), d.start_byte);
                        if queued.insert(k) { queue.push_back((defs.file.clone(), d.clone())); }
                    }
                }
                for (ci, cfile) in cfts.iter().enumerate() {
                    if let Some(d) = cdefs.get(ci).and_then(|cd| cd.map.get(&cname)) {
                        if is_helper_candidate(&cname, d) {
                            let k = (cfile.path.clone(), d.start_byte);
                            if queued.insert(k) { queue.push_back((cfile.clone(), d.clone())); }
                        }
                    }
                }
            }
        }
        out
    }
}

impl<'a> PyHelperCollector<'a> {
    /// The test, then setup methods, fixtures and helpers it reaches. Used for SUT resolution only.
    fn call_scopes(&mut self, test_file: &Rc<PySourceFile>, test_node: &Rc<PyNode>, owner: Option<&Rc<PyNode>>) -> Vec<PyScope> {
        let conftests = self.conftests(&test_file.path);
        let conftest_defs: Vec<PyDefs> = conftests.iter().map(|c| collect_py_defs(c, None)).collect();
        let mut queue: Vec<PyScope> = vec![(test_file.clone(), test_node.clone())];
        let mut own: HashMap<String, Rc<PyNode>> = HashMap::new();
        let mut classes: Vec<Rc<PyNode>> = owner.into_iter().cloned().collect();
        let mut next = 0;
        while next < classes.len() {
            let class = classes[next].clone();
            next += 1;
            let PyKind::ClassDef { body, bases, .. } = &class.kind else { continue };
            for item in body {
                if let Some(name) = py_fn_name(item) {
                    own.entry(name.to_string()).or_insert_with(|| item.clone());
                }
            }
            if let PyKind::Module { body: top } = &test_file.ast.kind {
                for base in bases {
                    let name = py_dotted(base);
                    let found = top.iter().find(|n| matches!(&n.kind, PyKind::ClassDef { name: c, .. } if *c == name));
                    if let Some(found) = found {
                        if !classes.iter().any(|c| c.start_byte == found.start_byte) { classes.push(found.clone()); }
                    }
                }
            }
        }
        for name in PY_SETUP_METHODS {
            if let Some(n) = own.get(*name) { queue.push((test_file.clone(), n.clone())); }
        }
        let mut seen: HashSet<(String, usize)> = queue.iter().map(|(f, n)| (f.path.clone(), n.start_byte)).collect();
        let mut i = 0;
        while i < queue.len() {
            let (file, node) = queue[i].clone();
            i += 1;
            let defs = collect_py_defs(&file, None);
            let bind = py_import_bindings(&file.module);
            let params = py_all_params(&node).into_iter().map(|p| (p, true));
            let calls = py_call_names(&node).into_iter().map(|c| (c, false));
            for (name, is_param) in params.chain(calls) {
                let mine = own.get(&name).map(|n| (test_file.clone(), n.clone()));
                let found = mine
                    .or_else(|| defs.map.get(&name).map(|n| (defs.file.clone(), n.clone())))
                    .or_else(|| conftest_defs.iter().find_map(|d| d.map.get(&name).map(|n| (d.file.clone(), n.clone()))))
                    .or_else(|| {
                        let target = expand_dotted_imports(&name, &bind)?;
                        let (module, member) = split_module_and_symbol(self.root, &self.source_roots, &file.path, &target)?;
                        if !is_non_production_py(&module) { return None; }
                        let support = self.load(&module)?;
                        let n = collect_py_defs(&support, None).map.get(&member).cloned()?;
                        Some((support, n))
                    });
                if let Some((f, n)) = found {
                    // a parameter names a fixture; a plain call never re-enters a test
                    if (is_param && !is_fixture_node(&n)) || n.name_starts_test_py() { continue; }
                    if seen.insert((f.path.clone(), n.start_byte)) { queue.push((f, n)); }
                }
            }
        }
        queue
    }
}

fn test_file_conftest_pairs<'a>(
    _path: &str,
    conftests: &'a [Rc<PySourceFile>],
    defs: &'a [PyDefs],
) -> Vec<(&'a PyDefs, &'a Rc<PySourceFile>)> {
    defs.iter().zip(conftests.iter()).map(|(d, c)| (d, c)).collect()
}

fn split_module_and_symbol(root: &Path, source_roots: &[String], from_path: &str, dotted: &str) -> Option<(String, String)> {
    let clean = dotted.trim_start_matches('.');
    let parts: Vec<&str> = clean.split('.').collect();
    for k in (1..=parts.len()).rev() {
        let prefix = parts[..k].join(".");
        if let Some(path) = resolve_py_module(root, source_roots, from_path, &prefix) {
            if k < parts.len() {
                return Some((path, parts[k..].join(".")));
            }
        }
    }
    None
}

trait PyNodeExt {
    fn name_starts_test_py(&self) -> bool;
    fn full_start_byte_py(&self) -> usize;
}
impl PyNodeExt for PyNode {
    fn name_starts_test_py(&self) -> bool {
        if let PyKind::FunctionDef { name, .. } = &self.kind { name.starts_with("test") } else { false }
    }
    fn full_start_byte_py(&self) -> usize {
        match &self.kind {
            PyKind::FunctionDef { full_start_byte, .. } => *full_start_byte,
            PyKind::ClassDef { full_start_byte, .. } => *full_start_byte,
            _ => self.start_byte,
        }
    }
}

/// The name a type is remembered under: locals as themselves, attributes of the test object as self.x.
fn py_var_key(target: &PyNode) -> Option<String> {
    match &target.kind {
        PyKind::Name { id, .. } => Some(id.clone()),
        PyKind::Attribute { value, attr } => match &value.kind {
            PyKind::Name { id, .. } if id == "self" || id == "cls" => Some(format!("self.{}", attr)),
            _ => None,
        },
        _ => None,
    }
}

fn py_call_analysis(root: &Path, scopes: &[PyScope], index: &PyProdIndex) -> Vec<usize> {
    let mut resolved: Vec<usize> = Vec::new();
    // self.x attributes and the class each fixture or helper returns
    let mut shared: HashMap<String, (String, String)> = HashMap::new();
    // first pass learns types (callees before callers), second records calls
    for record in [false, true] {
    for (sf, scope_node) in scopes.iter().rev() {
        let bind = py_import_bindings(&sf.module);
        let mut var_types = shared.clone();
        // assignment pre-pass
        for sub in walk_bfs(scope_node.as_ref()) {
            match &sub.kind {
                PyKind::Assign { targets, value } => {
                    if let Some(cls) = infer_py_class_expr(root, &sf.path, value, &bind, &var_types, index) {
                        for t in targets {
                            if let Some(key) = py_var_key(t) {
                                var_types.insert(key, cls.clone());
                            }
                        }
                    }
                }
                PyKind::AnnAssign { target, annotation, value } => {
                    let mut cls = None;
                    if let Some(v) = value {
                        cls = infer_py_class_expr(root, &sf.path, v, &bind, &var_types, index);
                    }
                    if cls.is_none() {
                        if let Some(a) = annotation {
                            cls = resolve_py_type_expr(root, &sf.path, a, &bind, index);
                        }
                    }
                    if let Some(cls) = cls {
                        if let Some(key) = py_var_key(target) {
                            var_types.insert(key, cls);
                        }
                    }
                }
                PyKind::With { items, .. } => {
                    for (ctx, opt) in items {
                        if let Some(o) = opt {
                            if let PyKind::Name { id, .. } = &o.kind {
                                if let Some(cls) = infer_py_class_expr(root, &sf.path, ctx, &bind, &var_types, index) {
                                    var_types.insert(id.clone(), cls);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        for (key, cls) in &var_types {
            if key.starts_with("self.") { shared.insert(key.clone(), cls.clone()); }
        }
        if let Some(name) = py_fn_name(scope_node) {
            let returned = walk_bfs(scope_node.as_ref()).into_iter().find_map(|sub| {
                let value = match &sub.kind {
                    PyKind::Return { value } => value.as_ref()?,
                    // a yield statement
                    PyKind::ExprStmt { value } => match &value.kind {
                        PyKind::Other { children } if children.len() == 1 => &children[0],
                        _ => return None,
                    },
                    _ => return None,
                };
                infer_py_class_expr(root, &sf.path, value, &bind, &var_types, index)
            });
            if let Some(cls) = returned { shared.insert(name.to_string(), cls); }
        }
        if !record { continue; }
        for sub in walk_bfs(scope_node.as_ref()) {
            if let PyKind::Call { func, .. } = &sub.kind {
                let mut ids: Vec<usize> = Vec::new();
                // direct dotted name resolution
                let func_dotted = py_dotted(func);
                if !func_dotted.is_empty() {
                    if let Some(expanded) = expand_dotted_imports(&func_dotted, &bind) {
                        ids.extend(index.resolve_dotted(root, &sf.path, &expanded));
                    }
                }
                // receiver attribute call on tracked variable/new/class
                if let PyKind::Attribute { value, attr } = &func.kind {
                    if let Some((path, cls)) = infer_py_class_expr(root, &sf.path, value, &bind, &var_types, index) {
                        if let Some(ms) = index.modules.get(&path) {
                            if let Some(cs) = ms.classes.get(&cls) {
                                if let Some(&mid) = cs.methods.get(attr) {
                                    ids.push(mid);
                                }
                            }
                        }
                    }
                    // imported module attribute already handled by expand_dotted_imports on full dotted
                }
                for id in ids {
                    if let Some(sym) = index.symbols.get(id) {
                        if !is_non_production_py(&sym.path) {
                            resolved.push(id);
                        }
                    }
                }
            }
        }
    }
    }
    resolved
}

fn resolve_py_type_expr(root: &Path, from_path: &str, expr: &PyNode, bind: &HashMap<String, String>, index: &PyProdIndex) -> Option<(String, String)> {
    let d = py_dotted(expr);
    if d.is_empty() { return None; }
    let expanded = expand_dotted_imports(&d, bind).unwrap_or(d);
    for id in index.resolve_dotted(root, from_path, &expanded) {
        if let Some(sym) = index.symbols.get(id) {
            if sym.is_class {
                if let Some(cls) = &sym.class_name {
                    return Some((sym.path.clone(), cls.clone()));
                }
            }
        }
    }
    None
}

fn infer_py_class_expr(
    root: &Path,
    from_path: &str,
    expr: &PyNode,
    bind: &HashMap<String, String>,
    var_types: &HashMap<String, (String, String)>,
    index: &PyProdIndex,
) -> Option<(String, String)> {
    match &expr.kind {
        PyKind::Call { func, .. } => {
            // constructor of class
            resolve_py_call_class(root, from_path, func, bind, var_types, index)
        }
        PyKind::Name { id, .. } => {
            if let Some(v) = var_types.get(id) { return Some(v.clone()); }
            // class name used as expression
            let expanded = expand_dotted_imports(id, bind).unwrap_or_else(|| id.clone());
            for sid in index.resolve_dotted(root, from_path, &expanded) {
                if let Some(sym) = index.symbols.get(sid) {
                    if sym.is_class {
                        if let Some(cls) = &sym.class_name { return Some((sym.path.clone(), cls.clone())); }
                    }
                }
            }
            None
        }
        PyKind::Attribute { .. } => {
            if let Some(v) = py_var_key(expr).and_then(|key| var_types.get(&key)) { return Some(v.clone()); }
            let d = py_dotted(expr);
            let expanded = expand_dotted_imports(&d, bind).unwrap_or(d);
            for sid in index.resolve_dotted(root, from_path, &expanded) {
                if let Some(sym) = index.symbols.get(sid) {
                    if sym.is_class {
                        if let Some(cls) = &sym.class_name { return Some((sym.path.clone(), cls.clone())); }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn resolve_py_call_class(
    root: &Path,
    from_path: &str,
    func: &PyNode,
    bind: &HashMap<String, String>,
    var_types: &HashMap<String, (String, String)>,
    index: &PyProdIndex,
) -> Option<(String, String)> {
    let d = py_dotted(func);
    if !d.is_empty() {
        if let Some(expanded) = expand_dotted_imports(&d, bind) {
            for sid in index.resolve_dotted(root, from_path, &expanded) {
                if let Some(sym) = index.symbols.get(sid) {
                    if sym.is_class {
                        if let Some(cls) = &sym.class_name { return Some((sym.path.clone(), cls.clone())); }
                    }
                }
            }
        }
    }
    // maybe func is Name variable class? or call on variable e.g factory()
    if let PyKind::Name { id, .. } = &func.kind {
        if let Some(v) = var_types.get(id) { return Some(v.clone()); }
    }
    // self.make_x() returns what the helper make_x returns
    if let Some(name) = py_var_key(func).and_then(|key| key.strip_prefix("self.").map(str::to_string)) {
        if let Some(v) = var_types.get(&name) { return Some(v.clone()); }
    }
    None
}

fn build_sut_entries(index: &PyProdIndex, ids: &[usize]) -> (Vec<SutEntry>, HashMap<(String, String), usize>) {
    let mut map: HashMap<(String, String), SutEntry> = HashMap::new();
    let mut counts: HashMap<(String, String), usize> = HashMap::new();
    for id in ids {
        if let Some(sym) = index.symbols.get(*id) {
            let key = (sym.path.clone(), sym.symbol.clone());
            *counts.entry(key.clone()).or_insert(0) += 1;
            map.entry(key).or_insert_with(|| SutEntry {
                path: sym.path.clone(), symbol: sym.symbol.clone(), code: sym.code.clone(), line_span: sym.line_span,
            });
        }
    }
    let mut out: Vec<SutEntry> = map.into_values().collect();
    out.sort_by(|a, b| (a.path.as_str(), a.symbol.as_str()).cmp(&(b.path.as_str(), b.symbol.as_str())));
    (out, counts)
}

fn sut_fields(resolved: &[SutEntry], counts: &HashMap<(String, String), usize>, module_id: &str, module_resolved: bool) -> (Option<String>, Option<[usize; 2]>) {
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
        if replace { best = Some((e, c)); }
    }
    let span = best.map(|(e, _)| e.line_span);
    (file, span)
}

fn module_fields(resolved: &[SutEntry], file_path: &str) -> (Vec<String>, String, bool) {
    if resolved.is_empty() {
        return (vec![file_path.to_string()], file_path.to_string(), false);
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut ids: Vec<String> = Vec::new();
    for e in resolved {
        *counts.entry(e.path.clone()).or_insert(0) += 1;
        if !ids.contains(&e.path) { ids.push(e.path.clone()); }
    }
    ids.sort();
    let mut best = ids[0].clone();
    let mut best_n = *counts.get(&best).unwrap_or(&0);
    for p in ids.iter().skip(1) {
        let n = *counts.get(p).unwrap_or(&0);
        if n > best_n || (n == best_n && p < &best) {
            best = p.clone(); best_n = n;
        }
    }
    (ids, best, true)
}

fn simple_signals_python(test_node: &Rc<PyNode>, helpers: &[Rc<PyNode>], rules: Vec<String>) -> StaticSignals {
    let mut assertions = 0usize;
    let mut setups = 0usize;
    let mut verifies = 0usize;
    let fn_nodes: Vec<&PyNode> = walk_bfs(test_node.as_ref());
    let mut all_nodes: Vec<&PyNode> = fn_nodes.clone();
    for h in helpers { all_nodes.extend(walk_bfs(h.as_ref())); }
    let wiring_calls = ["assert_called", "assert_called_once", "assert_called_with", "assert_called_once_with", "assert_any_call", "assert_has_calls", "assert_not_called", "assert_awaited", "assert_awaited_once", "assert_awaited_with", "assert_awaited_once_with", "assert_any_await", "assert_has_awaits", "assert_not_awaited"];
    let wiring_reads = ["call_count", "called", "call_args", "call_args_list", "mock_calls", "method_calls", "await_count", "awaited", "await_args"];
    for n in &all_nodes {
        match &n.kind {
            PyKind::Assert { test, .. } => {
                assertions += 1;
                for sub in walk_bfs(test.as_ref()) {
                    if let PyKind::Attribute { attr, .. } = &sub.kind {
                        if wiring_reads.contains(&attr.as_str()) { verifies += 1; break; }
                    }
                }
            }
            PyKind::Raise { exc: Some(e), .. } => {
                let target = if let PyKind::Call { func, .. } = &e.kind { func.as_ref() } else { e.as_ref() };
                let dt = dotted(target);
                let last = dt.split('.').last().unwrap_or("");
                if last == "AssertionError" || last == "Failed" || dt.ends_with("fail.Exception") { assertions += 1; }
            }
            PyKind::Call { func, args, .. } => {
                let name = call_name(n);
                if wiring_calls.contains(&name.as_str()) { assertions += 1; verifies += 1; }
                else if matches!(name.as_str(), "Mock" | "MagicMock" | "AsyncMock") { setups += 1; }
                else if name == "patch" || (name == "object" && dotted(func).ends_with("patch.object")) { setups += 1; }
                else if name == "setattr" && dotted(func).starts_with("monkeypatch") { setups += 1; }
                else if name.starts_with("assert") && name != "assertTrue" || (dotted(func).starts_with("self.") && name.starts_with("assert")) {
                    assertions += 1;
                } else if name == "raises" || name == "warns" || dotted(func).ends_with("pytest.raises") || dotted(func).ends_with("pytest.warns") || name == "fail" || dotted(func).ends_with("pytest.fail") {
                    assertions += 1;
                } else if name == "wait_for" || name == "wait_until" || name == "find" {
                    if args.len() >= 2 || name == "find" { assertions += 1; }
                } else if name.starts_with("assert") || name.starts_with("expect") || name.starts_with("validate") || name == "verify" || name == "check" {
                    assertions += 1;
                }
                // side_effect AssertionError / check kw / fail
                for (k, v) in match &n.kind { PyKind::Call { keywords, .. } => keywords, _ => unreachable!() } {
                    if k.as_deref() == Some("side_effect") || k.as_deref() == Some("check") {
                        assertions += 1;
                        let _ = v;
                    }
                }
            }
            _ => {}
        }
    }
    // cannot_fail from test nodes only
    let cf = crate::rules::cannot_fail_line(&fn_nodes).is_some();
    let mut r = rules;
    r.sort();
    r.dedup();
    StaticSignals { assertions, mock_setups: setups, mock_verifies: verifies, cannot_fail: cf, rules: r }
}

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
}

struct CsClassEntry {
    decl_ids: Vec<usize>,
    class_symbol_id: Option<usize>,
}

struct CsIndex {
    symbols: Vec<CsSymbol>,
    decls: Vec<CsClassDecl>,
    classes: HashMap<String, CsClassEntry>,
    simple_map: HashMap<String, Vec<String>>,
}

impl CsIndex {
    fn new() -> Self { CsIndex { symbols: Vec::new(), decls: Vec::new(), classes: HashMap::new(), simple_map: HashMap::new() } }

    fn add_symbol(&mut self, path: &str, symbol: String, code: String, line_span: [usize; 2]) -> usize {
        let id = self.symbols.len();
        self.symbols.push(CsSymbol { path: path.to_string(), symbol, code, line_span });
        id
    }

    fn ensure_class(&mut self, full: &str, simple: &str, ns: &str) -> &mut CsClassEntry {
        if !self.classes.contains_key(full) {
            let _ = ns;
            self.classes.insert(full.to_string(), CsClassEntry {
                decl_ids: Vec::new(), class_symbol_id: None,
            });
            self.simple_map.entry(simple.to_string()).or_default().push(full.to_string());
        }
        self.classes.get_mut(full).unwrap()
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
        found
    }

    fn methods_for_type(&self, type_name: &str, ns: &str, usings: &[String], member: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for key in self.resolve_type(type_name, ns, usings) {
            if let Some(entry) = self.classes.get(&key) {
                for did in &entry.decl_ids {
                    if let Some(ids) = self.decls[*did].methods.get(member) {
                        for id in ids { if !out.contains(id) { out.push(*id); } }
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

fn node_text<'a>(n: &Node, src: &'a str) -> &'a str { &src[n.byte_range()] }

fn walk_tree_nodes<'a>(root: Node<'a>) -> Vec<Node<'a>> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        out.push(n);
        let mut cur = n.walk();
        let children: Vec<Node> = n.children(&mut cur).collect();
        for c in children.into_iter().rev() { stack.push(c); }
    }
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

fn cs_test_signal_counts(method: Node, src: &str) -> (usize, usize, usize, bool) {
    let mut assertions = 0usize;
    let mut setups = 0usize;
    let mut verifies = 0usize;
    let mut cannot_fail = false;
    let assert_names: HashSet<&str> = ["Equal", "NotEqual", "True", "False", "Null", "NotNull", "Same", "NotSame", "Throws", "ThrowsAsync", "Contains", "DoesNotContain", "Empty", "NotEmpty", "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "StartsWith", "EndsWith", "Matches", "Single", "Empty", "IsType", "IsNotType", "InRange", "NotInRange", "Fail", "Pass", "Subset", "ProperSubset", "Superset", "ProperSuperset", "Equivalent", "Collection", "Property"].into_iter().collect();
    for n in walk_tree_nodes(method) {
        match n.kind() {
            "invocation_expression" => {
                let func = n.child_by_field_name("function");
                if let Some(f) = func {
                    let (recv, member) = cs_call_member(&f, src);
                    let lrecv = recv.to_lowercase();
                    let is_assert_recv = lrecv == "assert" || lrecv.ends_with(".assert");
                    if is_assert_recv && assert_names.contains(member.as_str()) {
                        assertions += 1;
                    }
                    if matches!(member.as_str(), "Setup" | "SetupSequence" | "SetupGet" | "SetupSet") {
                        setups += 1;
                    }
                    if matches!(member.as_str(), "Verify" | "VerifyAll" | "VerifyNoOtherCalls" | "VerifySet" | "VerifyGet") {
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
                    if base == "Mock" || base.starts_with("Mock<") || base.starts_with("Mock") {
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

fn cs_initializer_new_type(init: Option<Node>, src: &str) -> Option<String> {
    let n = init?;
    match n.kind() {
        "object_creation_expression" => n.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src))),
        "arrow_expression_clause" => {
            for c in named_noncomment(n) {
                if c.kind() == "object_creation_expression" {
                    return c.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src)));
                }
            }
            None
        }
        _ => {
            for c in named_noncomment(n) {
                if c.kind() == "object_creation_expression" {
                    return c.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src)));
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

fn cs_scan_assignments(node: Node, src: &str, env: &mut HashMap<String, CsTypeHint>) {
    for n in walk_tree_nodes(node) {
        if n.kind() == "assignment_expression" {
            let left = n.child_by_field_name("left");
            let right = n.child_by_field_name("right");
            if let (Some(l), Some(r)) = (left, right) {
                if let Some(name) = cs_lvalue_name(l, src) {
                    let new_ty = match r.kind() {
                        "object_creation_expression" => r.child_by_field_name("type").map(|t| cs_base_type_name(node_text(&t, src))),
                        "implicit_object_creation_expression" => None,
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

struct CsHelperInfo {
    code: String,
    calls: Vec<String>,
    candidate: bool,
    call_sites: Vec<CsCall>,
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
    local_env: HashMap<String, CsTypeHint>,
    calls: Vec<CsCall>,
    assertions: usize,
    mock_setups: usize,
    mock_verifies: usize,
    cannot_fail: bool,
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

fn process_cs_container<'a>(
    container: Node<'a>,
    src: &'a str,
    path: &str,
    comment_ranges: &[(usize, usize)],
    mut ns: String,
    usings: &[String],
    index: &mut CsIndex,
    tests: &mut Vec<CsTestRaw>,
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
                    process_cs_container(body, src, path, comment_ranges, newns, usings, index, tests);
                } else {
                    for c in named_noncomment(child) {
                        if c.kind() == "declaration_list" {
                            process_cs_container(c, src, path, comment_ranges, newns.clone(), usings, index, tests);
                        }
                    }
                }
            }
            "class_declaration" | "struct_declaration" | "record_declaration" | "interface_declaration" => {
                process_cs_type(child, src, path, comment_ranges, &ns, None, usings, index, tests);
            }
            _ => {}
        }
    }
}

fn process_cs_type(
    type_node: Node,
    src: &str,
    path: &str,
    comment_ranges: &[(usize, usize)],
    ns: &str,
    outer: Option<&str>,
    usings: &[String],
    index: &mut CsIndex,
    tests: &mut Vec<CsTestRaw>,
) {
    let name = match type_node.child_by_field_name("name") { Some(n) => node_text(&n, src).to_string(), None => return };
    let display = match outer { Some(o) => format!("{}+{}", o, name), None => name.clone() };
    let full = if ns.is_empty() { display.clone() } else { format!("{}.{}", ns, display) };
    let class_code = strip_cs_comments(src, type_node.start_byte(), type_node.end_byte(), comment_ranges);
    // ensure entry/decl
    let class_symbol_id = {
        let entry = index.ensure_class(&full, &name, ns);
        if entry.class_symbol_id.is_none() {
            let id = index.add_symbol(path, display.clone(), class_code, cs_line_span(type_node));
            let entry = index.classes.get_mut(&full).unwrap();
            entry.class_symbol_id = Some(id);
            Some(id)
        } else { None }
    };
    let decl_id = {
        let d = CsClassDecl { methods: HashMap::new(), properties: HashMap::new() };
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
                if c.kind() == "declaration_list" { return finish_cs_type_body(c, type_node, src, path, comment_ranges, ns, &display, &full, &name, decl_id, usings, index, tests); }
            }
            return;
        }
    };
    finish_cs_type_body(body, type_node, src, path, comment_ranges, ns, &display, &full, &name, decl_id, usings, index, tests);
}

#[allow(clippy::too_many_arguments)]
fn finish_cs_type_body(
    body: Node,
    _type_node: Node,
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
) {
    let mut class_env: HashMap<String, CsTypeHint> = HashMap::new();
    let mut methods: Vec<Node> = Vec::new();
    for child in named_noncomment(body) {
        match child.kind() {
            "method_declaration" => {
                methods.push(child);
                let attrs = cs_attr_names(child, src);
                if attrs.iter().any(|a| a == "SetUp" || a == "OneTimeSetUp" || a == "TestInitialize") {
                    cs_scan_assignments(child, src, &mut class_env);
                }
            }
            "constructor_declaration" => {
                cs_scan_assignments(child, src, &mut class_env);
            }
            "field_declaration" => {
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
                                    let inferred = cs_initializer_new_type(init_node, src);
                                    let e = class_env.entry(nm).or_default();
                                    if let Some(dec) = declared.clone() { if !dec.is_empty() && dec != "var" { e.declared = Some(dec); } }
                                    if let Some(inf) = inferred { e.inferred = Some(inf); }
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
                    let value = child.child_by_field_name("value");
                    let inferred = cs_initializer_new_type(value, src);
                    let e = class_env.entry(pn).or_default();
                    if let Some(dec) = declared { if !dec.is_empty() && dec != "var" { e.declared = Some(dec); } }
                    if let Some(inf) = inferred { e.inferred = Some(inf); }
                }
            }
            "class_declaration" | "struct_declaration" | "record_declaration" | "interface_declaration" => {
                process_cs_type(child, src, path, comment_ranges, ns, Some(display), usings, index, tests);
            }
            _ => {}
        }
    }
    // helper methods map
    let mut helpers: HashMap<String, CsHelperInfo> = HashMap::new();
    let method_infos: Vec<(Node, String, Vec<String>, bool)> = methods.iter().map(|m| {
        let mname = m.child_by_field_name("name").map(|n| node_text(&n, src).to_string()).unwrap_or_default();
        let attrs = cs_attr_names(*m, src);
        let is_test = is_test_attr(&attrs);
        (m.clone(), mname, attrs, is_test)
    }).collect();
    for (m, mname, attrs, is_test) in &method_infos {
        if *is_test || mname.is_empty() { continue; }
        if attrs.iter().any(|a| a == "SetUp" || a == "OneTimeSetUp" || a == "TestInitialize") { continue; }
        let code = strip_cs_comments(src, m.start_byte(), m.end_byte(), comment_ranges);
        let calls: Vec<String> = walk_tree_nodes(*m).into_iter().filter_map(|n| {
            if n.kind() == "invocation_expression" {
                let f = n.child_by_field_name("function")?;
                if f.kind() == "identifier" { Some(node_text(&f, src).to_string()) } else { None }
            } else { None }
        }).collect();
        let lname = mname.to_lowercase();
        let has_assert_call = walk_tree_nodes(*m).into_iter().any(|n| {
            if n.kind() == "invocation_expression" {
                if let Some(f) = n.child_by_field_name("function") {
                    let (recv, member) = cs_call_member(&f, src);
                    let lr = recv.to_lowercase();
                    lr == "assert" || lr.ends_with(".assert") || member.to_lowercase().starts_with("assert")
                        || member == "Verify" || member == "Should"
                } else { false }
            } else { false }
        });
        let candidate = lname.contains("assert") || lname.contains("verify") || lname.contains("check")
            || lname.contains("expect") || lname.contains("validate") || has_assert_call;
        let call_sites = extract_cs_calls(*m, src);
        helpers.insert(mname.clone(), CsHelperInfo { code, calls, candidate, call_sites });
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
                                    let inferred = cs_initializer_new_type(init, src);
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
        cs_scan_assignments(m, src, &mut local_env);
        let calls = extract_cs_calls(m, src);
        // helpers transitive
        let mut inlined: Vec<String> = Vec::new();
        let mut queued: VecDeque<String> = VecDeque::new();
        let mut queued_set: HashSet<String> = HashSet::new();
        for c in &calls {
            if let CsCall::Member { receiver: CsReceiver::Name(r), member } = c {
                if r == "__simple__" {
                    if let Some(h) = helpers.get(member) {
                        if h.candidate && queued_set.insert(member.clone()) { queued.push_back(member.clone()); }
                    }
                }
            }
        }
        let mut extra_calls: Vec<CsCall> = Vec::new();
        while let Some(hname) = queued.pop_front() {
            if let Some(h) = helpers.get(&hname) {
                let hcode = h.code.replace(&mname, "test_fn");
                inlined.push(hcode);
                for cname in &h.calls {
                    if let Some(h2) = helpers.get(cname) {
                        if h2.candidate && queued_set.insert(cname.clone()) { queued.push_back(cname.clone()); }
                    }
                }
                extra_calls.extend(h.call_sites.clone());
            }
        }
        let mut all_calls = calls;
        all_calls.extend(extra_calls);
        let (assertions, setups, verifies, cannot_fail) = cs_test_signal_counts(m, src);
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
            local_env,
            calls: all_calls,
            assertions,
            mock_setups: setups,
            mock_verifies: verifies,
            cannot_fail,
        });
    }
}

fn simple_display_class(display: &str) -> String { display.to_string() }

fn strip_cs_comments(src: &str, start: usize, end: usize, comments: &[(usize, usize)]) -> String {
    slice_without(src, start, end, comments)
}

fn resolve_cs_test(raw: &CsTestRaw, index: &CsIndex, test_files: &HashSet<String>) -> (Vec<SutEntry>, HashMap<(String, String), usize>) {
    let mut ids: Vec<usize> = Vec::new();
    let mut id_counts: HashMap<usize, usize> = HashMap::new();
    let mut add_ids = |v: Vec<usize>, out: &mut Vec<usize>| {
        for id in v {
            *id_counts.entry(id).or_insert(0) += 1;
            if !out.contains(&id) { out.push(id); }
        }
    };
    let env = &raw.local_env;
    for call in &raw.calls {
        match call {
            CsCall::New { type_name } => {
                let syms = index.class_symbols(type_name, &raw.namespace, &raw.usings);
                add_ids(syms, &mut ids);
            }
            CsCall::Member { receiver, member } => {
                match receiver {
                    CsReceiver::NewType(ty) => {
                        let syms = index.methods_for_type(ty, &raw.namespace, &raw.usings, member);
                        add_ids(syms, &mut ids);
                    }
                    CsReceiver::Name(name) => {
                        if name == "__simple__" { continue; }
                        let mut resolved = false;
                        if let Some(h) = env.get(name) {
                            for ty in [h.declared.clone(), h.inferred.clone()].into_iter().flatten() {
                                let syms = index.methods_for_type(&ty, &raw.namespace, &raw.usings, member);
                                if !syms.is_empty() {
                                    add_ids(syms, &mut ids);
                                    resolved = true;
                                }
                            }
                        }
                        if !resolved {
                            // maybe property chain: var.prop.method
                            if let Some((base, prop)) = name.split_once('.') {
                                if let Some(h) = env.get(base) {
                                    for ty in [h.declared.clone(), h.inferred.clone()].into_iter().flatten() {
                                        if let Some(pt) = index.property_type(&ty, &raw.namespace, &raw.usings, prop) {
                                            let syms = index.methods_for_type(&pt, &raw.namespace, &raw.usings, member);
                                            if !syms.is_empty() { add_ids(syms, &mut ids); resolved = true; }
                                        }
                                    }
                                }
                            }
                        }
                        if !resolved {
                            // static class call (e.g Calculator.Compute)
                            let syms = index.methods_for_type(name, &raw.namespace, &raw.usings, member);
                            add_ids(syms, &mut ids);
                        }
                    }
                    CsReceiver::Unknown(txt) => {
                        let simple = txt.strip_prefix("this.").unwrap_or(txt);
                        if !simple.contains('.') {
                            if let Some(h) = env.get(simple) {
                                for ty in [h.declared.clone(), h.inferred.clone()].into_iter().flatten() {
                                    let syms = index.methods_for_type(&ty, &raw.namespace, &raw.usings, member);
                                    add_ids(syms, &mut ids);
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
    for id in ids {
        if let Some(sym) = index.symbols.get(id) {
            if test_files.contains(&sym.path) || is_non_production_cs(&sym.path) { continue; }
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

// ---------------- top-level record building ----------------

pub fn build_records(root: &Path, repo_id: &str) -> Result<Vec<DumpRecord>, ToolError> {
    let all_files = discover_all_files(root)?;
    let py_index = PyProdIndex::build(root, &all_files)?;

    let mut records: Vec<DumpRecord> = Vec::new();
    let mut helper_collector = PyHelperCollector::new(root, py_index.source_roots.clone());

    // Python files
    for path in &all_files {
        if !path.ends_with(".py") || !is_python_test_file(path) { continue; }
        let sf = match PySourceFile::load(root, path)? { Some(x) => x, None => continue };
        let entries = py_test_entries(&sf);
        if entries.is_empty() { continue; }
        let mut scanner = Scanner::new(root);
        let findings = scanner.scan_file(path)?;
        let mut rules_by_test: HashMap<String, Vec<String>> = HashMap::new();
        for f in findings {
            rules_by_test.entry(f.test.clone()).or_default().push(f.rule.clone());
        }
        let bindings = py_import_bindings(&sf.module);
        for (test_id, fn_node, owner) in entries {
            let orig_name = py_fn_name(&fn_node).unwrap_or("").to_string();
            let span_start = match &fn_node.kind { PyKind::FunctionDef { full_start_line, .. } => *full_start_line, _ => fn_node.line };
            let span_end = fn_node.end_line.max(span_start);
            let full_start_byte = match &fn_node.kind { PyKind::FunctionDef { full_start_byte, .. } => *full_start_byte, _ => fn_node.start_byte };
            let normalized = normalize_python_code(&sf, full_start_byte, fn_node.end_byte, &orig_name);
            // helper nodes collected for inlined helpers + signals
            let helper_sources = helper_collector.collect_for_test(&sf, &fn_node, owner.as_ref(), &bindings);
            // For call resolution include same-file helper/fixture nodes referenced; approximate: gather local helper params & callable local defs that were included by scanning test + local defs
            let mut helper_nodes: Vec<(Rc<PySourceFile>, Rc<PyNode>)> = Vec::new();
            {
                let local_defs = collect_py_defs(&sf, owner.as_ref());
                let mut seen_names: HashSet<String> = HashSet::new();
                let mut q: VecDeque<String> = VecDeque::new();
                for c in py_call_names(&fn_node) { q.push_back(c); }
                for p in py_all_params(&fn_node) { if let Some(d) = local_defs.map.get(&p) { if is_fixture_node(d) { q.push_back(p); } } }
                while let Some(cn) = q.pop_front() {
                    if !seen_names.insert(cn.clone()) { continue; }
                    if let Some(d) = local_defs.map.get(&cn) {
                        if is_helper_candidate(&cn, d) {
                            helper_nodes.push((local_defs.file.clone(), d.clone()));
                            for c2 in py_call_names(d) { q.push_back(c2); }
                            for p2 in py_all_params(d) { if let Some(d2) = local_defs.map.get(&p2) { if is_fixture_node(d2) { q.push_back(p2); } } }
                        }
                    }
                }
            }
            let scopes = helper_collector.call_scopes(&sf, &fn_node, owner.as_ref());
            let resolved_ids = py_call_analysis(root, &scopes, &py_index);
            let (resolved_sut, sut_counts) = build_sut_entries(&py_index, &resolved_ids);
            let (module_ids, module_id, module_resolved) = module_fields(&resolved_sut, path);
            let (sut_file_path, sut_line_span) = sut_fields(&resolved_sut, &sut_counts, &module_id, module_resolved);
            let rules = rules_by_test.get(&test_id).cloned().unwrap_or_default();
            let signals = simple_signals_python(&fn_node, &helper_nodes.iter().map(|(_, n)| n.clone()).collect::<Vec<_>>(), rules);
            records.push(DumpRecord {
                repo_id: repo_id.to_string(),
                test_selector: format!("{}::{}", path, test_id),
                test_id,
                language: "python".into(),
                file_path: path.clone(),
                span: [span_start, span_end],
                test_code_normalized: normalized,
                inlined_helpers: helper_sources,
                resolved_sut,
                module_ids,
                module_id,
                module_resolved,
                sut_file_path,
                sut_line_span,
                static_signals: signals,
            });
        }
    }

    // C# files: parse each .cs once
    let mut cs_index = CsIndex::new();
    let mut cs_tests: Vec<CsTestRaw> = Vec::new();
    for path in &all_files {
        if !path.ends_with(".cs") { continue; }
        let full = root.join(path);
        let bytes = fs::read(&full).map_err(|e| ToolError(format!("{}: {}", path, e)))?;
        let text_owned = String::from_utf8_lossy(&bytes).into_owned();
        let src = text_owned.strip_prefix('\u{feff}').unwrap_or(&text_owned).to_string();
        let tree = match crate::csharp::parse_tree(&src) { Some(t) => t, None => continue };
        let rootnode = tree.root_node();
        let usings = cs_usings(rootnode, &src);
        let comments = collect_node_ranges(rootnode, "comment");
        process_cs_container(rootnode, &src, path, &comments, String::new(), &usings, &mut cs_index, &mut cs_tests);
    }
    cs_tests.retain(|t| crate::csharp::is_csharp_test_file(&t.file_path));
    let cs_test_files: HashSet<String> = cs_tests.iter().map(|t| t.file_path.clone()).collect();
    for raw in &cs_tests {
        let (resolved_sut, sut_counts) = resolve_cs_test(raw, &cs_index, &cs_test_files);
        let (module_ids, module_id, module_resolved) = module_fields(&resolved_sut, &raw.file_path);
        let (sut_file_path, sut_line_span) = sut_fields(&resolved_sut, &sut_counts, &module_id, module_resolved);
        records.push(DumpRecord {
            repo_id: repo_id.to_string(),
            test_id: raw.test_id.clone(),
            test_selector: raw.test_selector.clone(),
            language: "csharp".into(),
            file_path: raw.file_path.clone(),
            span: raw.span,
            test_code_normalized: raw.normalized.clone(),
            inlined_helpers: raw.inlined_helpers.clone(),
            resolved_sut,
            module_ids,
            module_id,
            module_resolved,
            sut_file_path,
            sut_line_span,
            static_signals: StaticSignals {
                assertions: raw.assertions,
                mock_setups: raw.mock_setups,
                mock_verifies: raw.mock_verifies,
                cannot_fail: raw.cannot_fail,
                rules: Vec::new(),
            },
        });
    }
    // sort records by file path then source span/test id for stable output? process order already Python then C#; spec not explicit.
    // Reference output order likely sorted paths (Python and C# mixed). Sort by file_path then span start then test_id.
    records.sort_by(|a, b| (a.file_path.as_str(), a.span[0], a.test_id.as_str()).cmp(&(b.file_path.as_str(), b.span[0], b.test_id.as_str())));
    Ok(records)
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
        assert!(rec.resolved_sut.iter().any(|s| s.path == "pkg/service.py" && s.symbol == "Calc"));
        assert!(rec.resolved_sut.iter().any(|s| s.path == "pkg/service.py" && s.symbol == "Calc.add" && !s.code.contains("internal comment")));
        assert!(rec.resolved_sut.iter().any(|s| s.path == "pkg/service.py" && s.symbol == "run"));
        assert_eq!(rec.module_id, "pkg/service.py");
        assert_eq!(rec.module_ids, vec!["pkg/service.py".to_string()]);
        assert!(rec.module_resolved);
        assert!(!rec.static_signals.rules.contains(&"py-no-assert".to_string()));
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
}
