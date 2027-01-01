#![allow(clippy::all)]

use super::{
    cap_callees, collect_node_ranges, extract_callee_tokens, is_thin_wrapper, module_fields,
    named_noncomment, observer_queries, slice_without, sut_fields, taint::compute_taint_signals,
    take_resolved_observers, AssertionSite, DumpRecord, StaticSignals, SutEntry,
};
use crate::pyast::*;
use crate::pyparse::{ast_from_tree, parse_python_tree};
use crate::rules::{is_python_test_file, PythonModule, Scanner, ToolError, EXTERNAL_ROOTS};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;
use std::rc::Rc;
use tree_sitter::Node;

struct PySourceFile {
    path: String,
    src: String,
    ast: Rc<PyNode>,
    module: Rc<PythonModule>,
    comment_ranges: Vec<(usize, usize)>,
    docstring_ranges: Vec<(usize, usize)>,
}

impl PySourceFile {
    fn from_src(rel: &str, src: String) -> Option<Rc<PySourceFile>> {
        let tree = parse_python_tree(&src)?;
        let ast = ast_from_tree(tree.root_node(), &src)?;
        let roots = tree.root_node();
        let comment_ranges = collect_node_ranges(roots, "comment");
        let docstring_ranges = collect_py_docstring_ranges(roots);
        let module = Rc::new(PythonModule::new(rel.to_string(), ast.clone()));
        Some(Rc::new(PySourceFile { path: rel.to_string(), src, ast, module, comment_ranges, docstring_ranges }))
    }

    fn load(root: &Path, rel: &str) -> Result<Option<Rc<PySourceFile>>, ToolError> {
        let full = root.join(rel);
        let bytes = fs::read(&full).map_err(|e| ToolError(format!("{}: {}", rel, e)))?;
        let text_owned = String::from_utf8_lossy(&bytes).into_owned();
        let src = text_owned.strip_prefix('\u{feff}').unwrap_or(&text_owned).to_string();
        Ok(Self::from_src(rel, src))
    }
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

pub(super) fn is_non_production_cs(path: &str) -> bool {
    if crate::diff::is_generated_or_ignored_path(path) {
        return true;
    }
    let parts: Vec<String> = path.split('/').map(|s| s.to_lowercase()).collect();
    if parts.iter().any(|seg| {
        seg == "tests"
            || seg == "test"
            || seg.ends_with(".tests")
            || seg.ends_with(".unittests")
            || seg.ends_with(".integrationtests")
    }) {
        return true;
    }
    let name = parts.last().map(String::as_str).unwrap_or(path);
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
                PyKind::Assign { targets, .. } => {
                    for t in targets {
                        if let PyKind::Name { id, .. } = &t.kind {
                            let code = strip_python_comments(&sf.src, node.start_byte, node.end_byte, &sf.comment_ranges);
                            let span = [node.line, node.end_line.max(node.line)];
                            let sid = self.add_symbol(&sf.path, id.clone(), code, span, false, None);
                            mod_syms.top.entry(id.clone()).or_insert(sid);
                        }
                    }
                }
                PyKind::AnnAssign { target, .. } => {
                    if let PyKind::Name { id, .. } = &target.kind {
                        let code = strip_python_comments(&sf.src, node.start_byte, node.end_byte, &sf.comment_ranges);
                        let span = [node.line, node.end_line.max(node.line)];
                        let sid = self.add_symbol(&sf.path, id.clone(), code, span, false, None);
                        mod_syms.top.entry(id.clone()).or_insert(sid);
                    }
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
    ) -> (Vec<String>, Vec<[usize; 2]>) {
        let local_defs = collect_py_defs(test_file, owner);
        let conftests = self.conftests(&test_file.path);
        let conftest_defs: Vec<PyDefs> = conftests.iter().map(|c| collect_py_defs(c, None)).collect();
        let mut seen: HashSet<(String, usize)> = HashSet::new();
        let mut out: Vec<String> = Vec::new();
        let mut spans: Vec<[usize; 2]> = Vec::new();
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
            if f.path == test_file.path {
                spans.push([n.line, n.end_line.max(n.line)]);
            }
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
        (out, spans)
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

fn infer_py_tuple_expr(
    root: &Path,
    from_path: &str,
    expr: &PyNode,
    bind: &HashMap<String, String>,
    var_types: &HashMap<String, (String, String)>,
    shared_tuple: &HashMap<String, Vec<Option<(String, String)>>>,
    index: &PyProdIndex,
) -> Option<Vec<Option<(String, String)>>> {
    match &expr.kind {
        PyKind::Tuple { elts } | PyKind::List { elts } => {
            let inferred: Vec<Option<(String, String)>> = elts
                .iter()
                .map(|e| infer_py_class_expr(root, from_path, e, bind, var_types, index))
                .collect();
            if inferred.iter().any(|x| x.is_some()) {
                Some(inferred)
            } else {
                None
            }
        }
        PyKind::Call { func, .. } => {
            if let PyKind::Name { id, .. } = &func.kind {
                if let Some(v) = shared_tuple.get(id) {
                    return Some(v.clone());
                }
            }
            if let Some(name) = py_var_key(func).and_then(|key| key.strip_prefix("self.").map(str::to_string)) {
                if let Some(v) = shared_tuple.get(&name) {
                    return Some(v.clone());
                }
            }
            None
        }
        PyKind::Name { id, .. } => shared_tuple.get(id).cloned(),
        _ => None,
    }
}

fn py_call_analysis(root: &Path, scopes: &[PyScope], index: &PyProdIndex) -> Vec<usize> {
    let mut resolved: Vec<usize> = Vec::new();
    let mut instantiated_classes: Vec<usize> = Vec::new();
    let mut resolved_method_classes: HashSet<(String, String)> = HashSet::new();
    // self.x attributes and the class each fixture or helper returns
    let mut shared: HashMap<String, (String, String)> = HashMap::new();
    let mut shared_tuple: HashMap<String, Vec<Option<(String, String)>>> = HashMap::new();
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
                    } else if let Some(tup) = infer_py_tuple_expr(root, &sf.path, value, &bind, &var_types, &shared_tuple, index) {
                        for t in targets {
                            if let PyKind::Tuple { elts } | PyKind::List { elts } = &t.kind {
                                for (elt, maybe_cls) in elts.iter().zip(tup.iter()) {
                                    if let (Some(key), Some(cls)) = (py_var_key(elt), maybe_cls) {
                                        var_types.insert(key, cls.clone());
                                    }
                                }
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
            let mut ret_cls: Option<(String, String)> = None;
            let mut ret_tup: Option<Vec<Option<(String, String)>>> = None;
            for sub in walk_bfs(scope_node.as_ref()) {
                let value = match &sub.kind {
                    PyKind::Return { value } => match value.as_ref() {
                        Some(v) => v,
                        None => continue,
                    },
                    // a yield statement
                    PyKind::ExprStmt { value } => match &value.kind {
                        PyKind::Other { children } if children.len() == 1 => &children[0],
                        _ => continue,
                    },
                    _ => continue,
                };
                if ret_cls.is_none() {
                    ret_cls = infer_py_class_expr(root, &sf.path, value, &bind, &var_types, index);
                }
                if ret_tup.is_none() {
                    ret_tup = infer_py_tuple_expr(root, &sf.path, value, &bind, &var_types, &shared_tuple, index);
                }
                if ret_cls.is_some() && ret_tup.is_some() {
                    break;
                }
            }
            if let Some(cls) = ret_cls { shared.insert(name.to_string(), cls); }
            if let Some(tup) = ret_tup { shared_tuple.insert(name.to_string(), tup); }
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
                        if is_non_production_py(&sym.path) {
                            continue;
                        }
                        if sym.is_class {
                            // Slice class instantiations to __init__ (or __new__) rather than the
                            // full class body; track for pure field-only dataclass fallback below.
                            instantiated_classes.push(id);
                            if let Some(cls_name) = sym.class_name.as_deref() {
                                if let Some(cs) = index.modules.get(&sym.path).and_then(|ms| ms.classes.get(cls_name)) {
                                    if let Some(&init_id) = cs.methods.get("__init__").or_else(|| cs.methods.get("__new__")) {
                                        resolved.push(init_id);
                                        resolved_method_classes.insert((sym.path.clone(), cls_name.to_string()));
                                    }
                                }
                            }
                        } else {
                            if let Some(cls_name) = &sym.class_name {
                                resolved_method_classes.insert((sym.path.clone(), cls_name.clone()));
                            }
                            resolved.push(id);
                        }
                    }
                }
            }
        }
        // Resolve module-level constants / config objects and instance @property accesses (not called).
        let mut local_names: HashSet<String> = HashSet::new();
        for p in py_all_params(scope_node.as_ref()) {
            local_names.insert(p);
        }
        for sub in walk_bfs(scope_node.as_ref()) {
            match &sub.kind {
                PyKind::Assign { targets, .. } => {
                    for t in targets {
                        if let Some(k) = py_var_key(t) { local_names.insert(k); }
                    }
                }
                PyKind::AnnAssign { target, .. } => {
                    if let Some(k) = py_var_key(target) { local_names.insert(k); }
                }
                PyKind::For { target, .. } => {
                    if let Some(k) = py_var_key(target) { local_names.insert(k); }
                }
                PyKind::NamedExpr { target, .. } => {
                    if let Some(k) = py_var_key(target) { local_names.insert(k); }
                }
                _ => {}
            }
        }
        let mut call_func_starts: HashSet<usize> = HashSet::new();
        for sub in walk_bfs(scope_node.as_ref()) {
            if let PyKind::Call { func, .. } = &sub.kind {
                call_func_starts.insert(func.start_byte);
            }
        }
        for sub in walk_bfs(scope_node.as_ref()) {
            let mut candidates: Vec<String> = Vec::new();
            match &sub.kind {
                PyKind::Name { id, ctx } if *ctx == Ctx::Load => {
                    if !call_func_starts.contains(&sub.start_byte) && !local_names.contains(id) {
                        candidates.push(expand_dotted_imports(id, &bind).unwrap_or_else(|| id.clone()));
                    }
                }
                PyKind::Attribute { value, attr } => {
                    if !call_func_starts.contains(&sub.start_byte) {
                        // Tracked instance property access (e.g. `store.revision` -> `@property def revision`).
                        if let Some((path, cls)) = infer_py_class_expr(root, &sf.path, value, &bind, &var_types, index) {
                            if !is_non_production_py(&path) {
                                if let Some(&mid) = index
                                    .modules
                                    .get(&path)
                                    .and_then(|ms| ms.classes.get(&cls))
                                    .and_then(|cs| cs.methods.get(attr))
                                {
                                    resolved_method_classes.insert((path, cls));
                                    resolved.push(mid);
                                }
                            }
                        }
                        let d = py_dotted(sub);
                        if !d.is_empty() {
                            candidates.push(expand_dotted_imports(&d, &bind).unwrap_or(d));
                        }
                    }
                }
                _ => {}
            }
            for cand in candidates {
                for id in index.resolve_dotted(root, &sf.path, &cand) {
                    if let Some(sym) = index.symbols.get(id) {
                        if !sym.is_class && !is_non_production_py(&sym.path) {
                            if let Some(cls_name) = &sym.class_name {
                                resolved_method_classes.insert((sym.path.clone(), cls_name.clone()));
                            }
                            resolved.push(id);
                        }
                    }
                }
            }
        }
    }
    }
    // Fall back to the class symbol when no member (__init__, method, or property) resolved
    // for the instantiated class, matching C# class_ids fallback so dataclasses with helper
    // methods or dunder-only usage never drop to an empty SUT.
    for class_id in instantiated_classes {
        if let Some(sym) = index.symbols.get(class_id) {
            if let Some(cls_name) = sym.class_name.as_deref() {
                if !resolved_method_classes.contains(&(sym.path.clone(), cls_name.to_string())) {
                    resolved.push(class_id);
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


fn build_filtered_py_index(
    root: &Path,
    all_files: &[String],
    target_tests: &HashSet<String>,
    extra_prod: Option<&HashSet<String>>,
) -> Result<(PyProdIndex, HashMap<String, Rc<PySourceFile>>), ToolError> {
    let source_roots = py_source_roots(root, all_files);
    let mut loaded_tests: HashMap<String, Rc<PySourceFile>> = HashMap::new();
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();
    let mut queued: HashSet<String> = HashSet::new();
    let mut seen_conftest: HashSet<String> = HashSet::new();

    if let Some(ep) = extra_prod {
        for p in ep {
            if p.ends_with(".py") && !is_non_production_py(p) && queued.insert(p.clone()) {
                queue.push_back((p.clone(), 0));
            }
        }
    }

    let enqueue_imports = |sf: &PySourceFile, depth: usize, root: &Path, source_roots: &[String], queue: &mut VecDeque<(String, usize)>, queued: &mut HashSet<String>| {
        if depth > 1 {
            return;
        }
        for (target, _member) in sf.module.imports.values() {
            if let Some(resolved) = resolve_py_module(root, source_roots, &sf.path, target) {
                if !is_non_production_py(&resolved) && queued.insert(resolved.clone()) {
                    queue.push_back((resolved, depth));
                }
            } else if let Some((head, _)) = target.rsplit_once('.') {
                if let Some(resolved) = resolve_py_module(root, source_roots, &sf.path, head) {
                    if !is_non_production_py(&resolved) && queued.insert(resolved.clone()) {
                        queue.push_back((resolved, depth));
                    }
                }
            }
        }
    };

    for path in all_files {
        if !path.ends_with(".py") || !target_tests.contains(path) || !is_python_test_file(path) {
            continue;
        }
        let Some(sf) = PySourceFile::load(root, path)? else { continue };
        enqueue_imports(&sf, 0, root, &source_roots, &mut queue, &mut queued);
        let parts: Vec<&str> = path.split('/').collect();
        let dirparts = &parts[..parts.len().saturating_sub(1)];
        for i in (0..=dirparts.len()).rev() {
            let mut cparts = dirparts[..i].to_vec();
            cparts.push("conftest.py");
            let cand = cparts.join("/");
            if root.join(&cand).is_file() && seen_conftest.insert(cand.clone()) {
                if let Some(cf) = PySourceFile::load(root, &cand)? {
                    enqueue_imports(&cf, 0, root, &source_roots, &mut queue, &mut queued);
                }
            }
        }
        loaded_tests.insert(path.clone(), sf);
    }

    // Bounded BFS: direct imports (depth=0) + 1-hop re-exports (depth=1), capped at 128 modules.
    let mut index = PyProdIndex {
        source_roots,
        symbols: Vec::new(),
        modules: HashMap::new(),
    };
    let mut loaded_count = 0usize;
    while let Some((prod_path, depth)) = queue.pop_front() {
        if loaded_count >= 128 {
            break;
        }
        let Some(sf) = PySourceFile::load(root, &prod_path)? else { continue };
        loaded_count += 1;
        if depth == 0 {
            enqueue_imports(&sf, 1, root, &index.source_roots, &mut queue, &mut queued);
        }
        index.add_module(&sf);
    }
    Ok((index, loaded_tests))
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
    let (py_index, preloaded_tests) = match target_tests {
        Some(tset) => build_filtered_py_index(root, all_files, tset, extra_prod)?,
        None => (PyProdIndex::build(root, all_files)?, HashMap::new()),
    };
    let mut records: Vec<DumpRecord> = Vec::new();
    let mut helper_collector = PyHelperCollector::new(root, py_index.source_roots.clone());
    let mut scanner = Scanner::new(root);
    // Python files
    for path in all_files {
        if !path.ends_with(".py") || !is_python_test_file(path) { continue; }
        if let Some(tset) = target_tests {
            if !tset.contains(path) {
                continue;
            }
        }
        let sf = match preloaded_tests.get(path) {
            Some(s) => s.clone(),
            None => match PySourceFile::load(root, path)? { Some(x) => x, None => continue },
        };
        let entries = py_test_entries(&sf);
        if entries.is_empty() { continue; }
        let findings = scanner.scan_file(path)?;
        let mut rules_by_test: HashMap<String, Vec<String>> = HashMap::new();
        for f in findings {
            rules_by_test.entry(f.test.clone()).or_default().push(f.rule.clone());
        }
        let bindings = py_import_bindings(&sf.module);
        let assertion_tree = super::parse_assertion_tree("python", path, &sf.src);
        let assertion_helpers = assertion_tree
            .as_ref()
            .map(|t| super::collect_assertion_helpers("python", t.root_node(), &sf.src));
        for (test_id, fn_node, owner) in entries {
            let orig_name = py_fn_name(&fn_node).unwrap_or("").to_string();
            let span_start = match &fn_node.kind { PyKind::FunctionDef { full_start_line, .. } => *full_start_line, _ => fn_node.line };
            let span_end = fn_node.end_line.max(span_start);
            let full_start_byte = match &fn_node.kind { PyKind::FunctionDef { full_start_byte, .. } => *full_start_byte, _ => fn_node.start_byte };
            let normalized = normalize_python_code(&sf, full_start_byte, fn_node.end_byte, &orig_name);
            // helper nodes collected for inlined helpers + signals
            let (helper_sources, helper_line_spans) = helper_collector.collect_for_test(&sf, &fn_node, owner.as_ref(), &bindings);
            // For call resolution include same-file helper/fixture nodes referenced; approximate: gather local helper params & callable local defs that were included by scanning test + local defs
            let mut helper_nodes: Vec<(Rc<PySourceFile>, Rc<PyNode>)> = Vec::new();
            {
                let local_defs = collect_py_defs(&sf, owner.as_ref());
                let mut is_cand: HashSet<String> = local_defs
                    .map
                    .iter()
                    .filter(|(k, d)| is_helper_candidate(k, d))
                    .map(|(k, _)| k.clone())
                    .collect();
                for _ in 0..2 {
                    let mut add = Vec::new();
                    for (k, d) in &local_defs.map {
                        if !is_cand.contains(k)
                            && !d.name_starts_test_py()
                            && py_call_names(d).iter().any(|c| is_cand.contains(c))
                        {
                            add.push(k.clone());
                        }
                    }
                    if add.is_empty() {
                        break;
                    }
                    is_cand.extend(add);
                }
                let mut seen_names: HashSet<String> = HashSet::new();
                let mut q: VecDeque<String> = VecDeque::new();
                for c in py_call_names(&fn_node) { q.push_back(c); }
                for p in py_all_params(&fn_node) { if let Some(d) = local_defs.map.get(&p) { if is_fixture_node(d) { q.push_back(p); } } }
                while let Some(cn) = q.pop_front() {
                    if !seen_names.insert(cn.clone()) { continue; }
                    if let Some(d) = local_defs.map.get(&cn) {
                        if is_cand.contains(&cn) {
                            helper_nodes.push((local_defs.file.clone(), d.clone()));
                            for c2 in py_call_names(d) { q.push_back(c2); }
                            for p2 in py_all_params(d) { if let Some(d2) = local_defs.map.get(&p2) { if is_fixture_node(d2) { q.push_back(p2); } } }
                        }
                    }
                }
            }
            let scopes = helper_collector.call_scopes(&sf, &fn_node, owner.as_ref());
            let resolved_ids = py_call_analysis(root, &scopes, &py_index);
            let (mut resolved_sut, sut_counts) = build_sut_entries(&py_index, &resolved_ids);
            let mut raw_callees: Vec<SutEntry> = Vec::new();
            for entry in &resolved_sut {
                let Some(ms) = py_index.modules.get(&entry.path) else { continue };
                let owner_cls = entry.symbol.split_once('.').map(|(c, _)| c);
                let thin = is_thin_wrapper(&entry.code);
                if thin {
                    for tok in extract_callee_tokens(&entry.code) {
                        if entry.symbol == tok || entry.symbol.ends_with(&format!(".{tok}")) {
                            continue;
                        }
                        let mut hit_id: Option<usize> = None;
                        if let Some(cls) = owner_cls {
                            hit_id = ms.classes.get(cls).and_then(|c| c.methods.get(&tok).copied());
                        }
                        if hit_id.is_none() {
                            hit_id = ms.top.get(&tok).copied();
                        }
                        if hit_id.is_none() {
                            if let Some(target) = ms.imports.get(&tok) {
                                hit_id = py_index.resolve_dotted(root, &entry.path, target).into_iter().next();
                            }
                        }
                        if let Some(cid) = hit_id {
                            let sym = &py_index.symbols[cid];
                            if !sym.is_class && !is_non_production_py(&sym.path) {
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
                // 1-hop intra-class private callees (e.g. `self._helper(...)`) for sliced class methods.
                if let Some(cls) = owner_cls {
                    if let Some(cs) = ms.classes.get(cls) {
                        let mut priv_tokens: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
                        let bytes = entry.code.as_bytes();
                        let mut idx = 0usize;
                        while idx + 6 < bytes.len() {
                            if bytes[idx..].starts_with(b"self._") || bytes[idx..].starts_with(b"cls._") {
                                let start = if bytes[idx..].starts_with(b"self._") { idx + 5 } else { idx + 4 };
                                let mut end = start;
                                while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                                    end += 1;
                                }
                                let tok = &entry.code[start..end];
                                if tok.starts_with('_') && !tok.starts_with("__") {
                                    priv_tokens.insert(tok.to_string());
                                }
                                idx = end;
                            } else {
                                idx += 1;
                            }
                        }
                        for tok in priv_tokens {
                            if entry.symbol.ends_with(&format!(".{tok}")) {
                                continue;
                            }
                            if let Some(&cid) = cs.methods.get(&tok) {
                                let sym = &py_index.symbols[cid];
                                if !sym.is_class && !is_non_production_py(&sym.path) {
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
            }
            let queries = observer_queries(&normalized, &resolved_sut, &raw_callees, &["assert"]);
            raw_callees.extend(take_resolved_observers(&mut resolved_sut, &queries));
            for q in queries {
                for entry in &resolved_sut {
                    let owner_cls = entry.symbol.split_once('.').map(|(c, _)| c);
                    let Some(ms) = py_index.modules.get(&entry.path) else { continue };
                    let mut hit_id = owner_cls.and_then(|cls| ms.classes.get(cls)).and_then(|c| c.methods.get(&q).copied());
                    if hit_id.is_none() {
                        hit_id = ms.top.get(&q).copied();
                    }
                    if let Some(cid) = hit_id {
                        let sym = &py_index.symbols[cid];
                        if !sym.is_class && !is_non_production_py(&sym.path) {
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
            let (module_ids, module_id, module_resolved) = module_fields(&resolved_sut, path);
            let (sut_file_path, sut_line_span) = sut_fields(&resolved_sut, &sut_counts, &module_id, module_resolved);
            let rules = rules_by_test.get(&test_id).cloned().unwrap_or_default();
            let signals = simple_signals_python(&fn_node, &helper_nodes.iter().map(|(_, n)| n.clone()).collect::<Vec<_>>(), rules);
            let taint_signals = compute_taint_signals(
                "python",
                &normalized,
                &helper_sources,
                &resolved_sut,
                &resolved_sut_callees,
                sut_file_path.as_deref(),
                &signals,
            );
            let assertion_sites: Vec<AssertionSite> = match (&assertion_tree, &assertion_helpers) {
                (Some(t), Some(helpers)) => super::extract_assertion_sites_in_tree(
                    "python",
                    path,
                    &sf.src,
                    t.root_node(),
                    [span_start, span_end],
                    helpers,
                ),
                _ => Vec::new(),
            };
            records.push(DumpRecord {
                schema_version: 2,
                extractor_version: crate::dump::CURRENT_EXTRACTOR_VERSION.to_string(),
                repo_id: repo_id.to_string(),
                test_selector: format!("{}::{}", path, test_id),
                test_id,
                language: "python".into(),
                file_path: path.clone(),
                span: [span_start, span_end],
                test_code_normalized: normalized,
                inlined_helpers: helper_sources,
                helper_line_spans,
                diff_reason: None,
                resolved_sut,
                resolved_sut_callees,
                module_ids,
                module_id,
                module_resolved,
                sut_file_path,
                sut_line_span,
                static_signals: signals,
                taint_signals,
                assertion_sites,
            });
        }
    }


    Ok(records)
}

pub(super) fn extract_records_from_str(file_path: &str, src: &str, repo_id: &str) -> Vec<DumpRecord> {
    let Some(sf) = PySourceFile::from_src(file_path, src.to_string()) else { return Vec::new(); };
    let entries = py_test_entries(&sf);
    if entries.is_empty() { return Vec::new(); }
    let assertion_tree = super::parse_assertion_tree("python", file_path, &sf.src);
    let assertion_helpers = assertion_tree
        .as_ref()
        .map(|t| super::collect_assertion_helpers("python", t.root_node(), &sf.src));
    let mut records: Vec<DumpRecord> = Vec::new();
    for (test_id, fn_node, owner) in entries {
        let orig_name = py_fn_name(&fn_node).unwrap_or("").to_string();
        let span_start = match &fn_node.kind { PyKind::FunctionDef { full_start_line, .. } => *full_start_line, _ => fn_node.line };
        let span_end = fn_node.end_line.max(span_start);
        let full_start_byte = match &fn_node.kind { PyKind::FunctionDef { full_start_byte, .. } => *full_start_byte, _ => fn_node.start_byte };
        let normalized = normalize_python_code(&sf, full_start_byte, fn_node.end_byte, &orig_name);
        let local_defs = collect_py_defs(&sf, owner.as_ref());
        let mut is_cand: HashSet<String> = local_defs
            .map
            .iter()
            .filter(|(k, d)| is_helper_candidate(k, d))
            .map(|(k, _)| k.clone())
            .collect();
        for _ in 0..2 {
            let mut add = Vec::new();
            for (k, d) in &local_defs.map {
                if !is_cand.contains(k)
                    && !d.name_starts_test_py()
                    && py_call_names(d).iter().any(|c| is_cand.contains(c))
                {
                    add.push(k.clone());
                }
            }
            if add.is_empty() {
                break;
            }
            is_cand.extend(add);
        }
        let mut helper_nodes: Vec<Rc<PyNode>> = Vec::new();
        let mut seen_names: HashSet<String> = HashSet::new();
        let mut q: VecDeque<String> = VecDeque::new();
        for c in py_call_names(&fn_node) { q.push_back(c); }
        for p in py_all_params(&fn_node) {
            if let Some(d) = local_defs.map.get(&p) {
                if is_fixture_node(d) {
                    q.push_back(p);
                }
            }
        }
        while let Some(cn) = q.pop_front() {
            if !seen_names.insert(cn.clone()) { continue; }
            if let Some(d) = local_defs.map.get(&cn) {
                if is_cand.contains(&cn) {
                    helper_nodes.push(d.clone());
                    for c2 in py_call_names(d) { q.push_back(c2); }
                    for p2 in py_all_params(d) {
                        if let Some(d2) = local_defs.map.get(&p2) {
                            if is_fixture_node(d2) {
                                q.push_back(p2);
                            }
                        }
                    }
                }
            }
        }
        let helper_sources: Vec<String> = helper_nodes.iter().map(|h| strip_python_comments(&sf.src, h.start_byte, h.end_byte, &sf.comment_ranges)).collect();
        let helper_line_spans: Vec<[usize; 2]> = helper_nodes.iter().map(|h| {
            let st = match &h.kind { PyKind::FunctionDef { full_start_line, .. } => *full_start_line, _ => h.line };
            [st, h.end_line.max(st)]
        }).collect();
        let signals = simple_signals_python(&fn_node, &helper_nodes, Vec::new());
        let assertion_sites = match (&assertion_tree, &assertion_helpers) {
            (Some(t), Some(helpers)) => super::extract_assertion_sites_in_tree(
                "python",
                file_path,
                &sf.src,
                t.root_node(),
                [span_start, span_end],
                helpers,
            ),
            _ => Vec::new(),
        };
        let resolved_sut: Vec<SutEntry> = Vec::new();
        let resolved_sut_callees: Vec<SutEntry> = Vec::new();
        let (module_ids, module_id, module_resolved) = module_fields(&resolved_sut, file_path);
        let (sut_file_path, sut_line_span) = sut_fields(&resolved_sut, &HashMap::new(), &module_id, module_resolved);
        let taint_signals = compute_taint_signals(
            "python",
            &normalized,
            &helper_sources,
            &resolved_sut,
            &resolved_sut_callees,
            sut_file_path.as_deref(),
            &signals,
        );
        records.push(DumpRecord {
            schema_version: 2,
            extractor_version: crate::dump::CURRENT_EXTRACTOR_VERSION.to_string(),
            repo_id: repo_id.to_string(),
            test_selector: format!("{}::{}", file_path, test_id),
            test_id,
            language: "python".into(),
            file_path: file_path.to_string(),
            span: [span_start, span_end],
            test_code_normalized: normalized,
            inlined_helpers: helper_sources,
            helper_line_spans,
            diff_reason: None,
            resolved_sut,
            resolved_sut_callees,
            module_ids,
            module_id,
            module_resolved,
            sut_file_path,
            sut_line_span,
            static_signals: signals,
            taint_signals,
            assertion_sites,
        });
    }
    records
}
