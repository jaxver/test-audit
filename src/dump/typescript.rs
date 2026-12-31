#![warn(clippy::all)]

use super::{
    cap_callees, collect_node_ranges, extract_callee_tokens, is_skipped_build_dir, is_thin_wrapper,
    line_span, module_fields, named_noncomment, node_text, observer_queries, read_utf8_strip_bom,
    slice_without, sut_fields, taint::compute_taint_signals, take_resolved_observers, walk_tree_nodes,
    AssertionSite, DumpRecord, StaticSignals, SutEntry,
};
use crate::rules::ToolError;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use tree_sitter::{Node, Parser, Tree};

const SKIP_DIRS: &[&str] = &["node_modules", "dist", "build", ".next", "coverage", ".git"];
const FILE_TOP_MOCK_MARKERS: &[&str] = &[
    "vi.mock(",
    "jest.mock(",
    "vi.doMock(",
    "jest.doMock(",
    "vi.hoisted(",
    "vi.spyOn(",
    "jest.spyOn(",
    "vi.stubGlobal(",
    "vi.stubEnv(",
    "beforeEach(",
    "beforeAll(",
];

fn is_ts_ext(path: &str) -> bool {
    !path.ends_with(".d.ts")
        && (path.ends_with(".ts")
            || path.ends_with(".tsx")
            || path.ends_with(".mts")
            || path.ends_with(".cts"))
}

fn is_ts_source(path: &str) -> bool {
    is_ts_ext(path) && !is_skipped_build_dir(path, SKIP_DIRS)
}

fn is_non_prod_ts(path: &str) -> bool {
    if is_ts_test_file(path) {
        return true;
    }
    let lower = path.to_lowercase();
    lower.contains("/__mocks__/")
        || lower.starts_with("__mocks__/")
        || lower.contains("/fixtures/")
        || lower.starts_with("fixtures/")
        || lower.contains(".mock.")
        || lower.contains(".fixture.")
        || lower.contains(".fixtures.")
        || lower.ends_with(".d.ts")
}

fn is_ts_test_file(path: &str) -> bool {
    if !is_ts_source(path) {
        return false;
    }
    let parts: Vec<&str> = path.split('/').collect();
    if parts
        .iter()
        .any(|seg| matches!(*seg, "__tests__" | "tests" | "test"))
    {
        return true;
    }
    let name = parts.last().copied().unwrap_or(path);
    [
        ".test.ts",
        ".test.tsx",
        ".test.mts",
        ".test.cts",
        ".spec.ts",
        ".spec.tsx",
        ".spec.mts",
        ".spec.cts",
    ]
    .iter()
    .any(|suf| name.ends_with(suf))
}

fn parse_ts_tree(src: &str, path: &str) -> Option<Tree> {
    let mut parser = Parser::new();
    let lang = if path.ends_with(".tsx") {
        tree_sitter_typescript::LANGUAGE_TSX
    } else {
        tree_sitter_typescript::LANGUAGE_TYPESCRIPT
    };
    parser.set_language(&lang.into()).ok()?;
    parser.parse(src, None)
}

fn strip_ts_comments(src: &str, start: usize, end: usize, comments: &[(usize, usize)]) -> String {
    slice_without(src, start, end, comments)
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

fn is_string_like(node: Node) -> bool {
    matches!(node.kind(), "string" | "template_string")
}

/// Classify a callee expression like `it`, `test.only`, `describe.skip`, or `it.each(...)`.
fn classify_bdd_callee(func: Node, src: &str) -> Option<(&'static str, Option<String>)> {
    match func.kind() {
        "identifier" => match node_text(&func, src).trim() {
            "it" | "test" => Some(("test", None)),
            "describe" | "context" | "suite" => Some(("describe", None)),
            _ => None,
        },
        "member_expression" => {
            let obj = func
                .child_by_field_name("object")
                .map(|o| node_text(&o, src).trim())
                .unwrap_or("");
            let prop = func
                .child_by_field_name("property")
                .map(|p| node_text(&p, src).trim())
                .unwrap_or("");
            let kind = match obj {
                "it" | "test" => "test",
                "describe" | "context" | "suite" => "describe",
                _ => return None,
            };
            if matches!(prop, "skip" | "todo") {
                return None;
            }
            if matches!(prop, "only" | "concurrent" | "fails") {
                Some((kind, None))
            } else {
                None
            }
        }
        "call_expression" => {
            // Curried `it.each([...])("title", fn)` or `describe.each([...])("title", fn)`
            let inner_fn = func.child_by_field_name("function")?;
            if inner_fn.kind() == "member_expression" {
                let obj = inner_fn
                    .child_by_field_name("object")
                    .map(|o| node_text(&o, src).trim())
                    .unwrap_or("");
                let prop = inner_fn
                    .child_by_field_name("property")
                    .map(|p| node_text(&p, src).trim())
                    .unwrap_or("");
                if prop == "each" {
                    let kind = match obj {
                        "it" | "test" => "test",
                        "describe" | "context" | "suite" => "describe",
                        _ => return None,
                    };
                    return Some((kind, Some("each".to_string())));
                }
            }
            None
        }
        _ => None,
    }
}

fn callback_body_node<'t>(args: Node<'t>) -> Option<Node<'t>> {
    let kids = named_noncomment(args);
    for k in kids.iter().skip(1) {
        if matches!(k.kind(), "arrow_function" | "function_expression" | "function") {
            return k.child_by_field_name("body");
        }
    }
    None
}

fn ts_import_bindings(root: Node, src: &str) -> Vec<(String, String, Option<String>)> {
    // (local_name, specifier, imported_member_or_none_for_default_or_star)
    let mut out = Vec::new();
    for child in named_noncomment(root) {
        if child.kind() == "import_statement" {
            let Some(source_node) = child.child_by_field_name("source") else {
                continue;
            };
            let spec = unquote(node_text(&source_node, src));
            if spec.is_empty() {
                continue;
            }
            for clause in named_noncomment(child) {
                if clause.kind() != "import_clause" {
                    continue;
                }
                for item in named_noncomment(clause) {
                    match item.kind() {
                        "identifier" => {
                            let local = node_text(&item, src).trim().to_string();
                            out.push((local, spec.clone(), Some("default".into())));
                        }
                        "namespace_import" => {
                            for sub in named_noncomment(item) {
                                if sub.kind() == "identifier" {
                                    out.push((node_text(&sub, src).trim().to_string(), spec.clone(), None));
                                }
                            }
                        }
                        "named_imports" => {
                            for spec_item in named_noncomment(item) {
                                if spec_item.kind() == "import_specifier" {
                                    let imported = spec_item
                                        .child_by_field_name("name")
                                        .map(|n| node_text(&n, src).trim().to_string());
                                    let local = spec_item
                                        .child_by_field_name("alias")
                                        .map(|n| node_text(&n, src).trim().to_string())
                                        .or_else(|| imported.clone());
                                    if let (Some(loc), Some(imp)) = (local, imported) {
                                        out.push((loc, spec.clone(), Some(imp)));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        } else if matches!(child.kind(), "lexical_declaration" | "variable_statement") {
            // `const foo = require('./foo')` or `const { a } = require('./foo')`
            for decl in named_noncomment(child) {
                if decl.kind() != "variable_declarator" {
                    continue;
                }
                let Some(val) = decl.child_by_field_name("value") else {
                    continue;
                };
                if val.kind() != "call_expression" {
                    continue;
                }
                let is_req = val
                    .child_by_field_name("function")
                    .is_some_and(|f| node_text(&f, src).trim() == "require");
                if !is_req {
                    continue;
                }
                let Some(args) = val.child_by_field_name("arguments") else {
                    continue;
                };
                let first = named_noncomment(args).into_iter().next();
                let Some(spec_node) = first.filter(|n| is_string_like(*n)) else {
                    continue;
                };
                let spec = unquote(node_text(&spec_node, src));
                let Some(name_node) = decl.child_by_field_name("name") else {
                    continue;
                };
                if name_node.kind() == "identifier" {
                    out.push((node_text(&name_node, src).trim().to_string(), spec, None));
                } else if name_node.kind() == "object_pattern" {
                    for prop in named_noncomment(name_node) {
                        match prop.kind() {
                            "shorthand_property_identifier_pattern" => {
                                let nm = node_text(&prop, src).trim().to_string();
                                out.push((nm.clone(), spec.clone(), Some(nm)));
                            }
                            "pair_pattern" => {
                                let key = prop
                                    .child_by_field_name("key")
                                    .map(|k| node_text(&k, src).trim().to_string());
                                let val_n = prop
                                    .child_by_field_name("value")
                                    .map(|v| node_text(&v, src).trim().to_string());
                                if let (Some(k), Some(v)) = (key, val_n) {
                                    out.push((v, spec.clone(), Some(k)));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    out
}

fn normalize_rel_path(base_dir: &str, spec: &str) -> String {
    let mut parts: Vec<&str> = base_dir.split('/').filter(|s| !s.is_empty()).collect();
    for seg in spec.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

fn strip_jsonc_comments(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    out
}

fn load_tsconfig_paths(root: &Path) -> Vec<(String, Vec<String>)> {
    let mut rules: Vec<(String, Vec<String>)> = Vec::new();
    for cfg in ["tsconfig.json", "tsconfig.base.json"] {
        let full = root.join(cfg);
        let Ok(raw) = std::fs::read_to_string(&full) else {
            continue;
        };
        let cleaned = strip_jsonc_comments(&raw);
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&cleaned) else {
            continue;
        };
        let Some(co) = val.get("compilerOptions") else {
            continue;
        };
        let base_url = co
            .get("baseUrl")
            .and_then(|v| v.as_str())
            .unwrap_or(".")
            .trim_start_matches("./")
            .trim_end_matches('/');
        if let Some(paths) = co.get("paths").and_then(|v| v.as_object()) {
            for (pat, targets) in paths {
                let Some(arr) = targets.as_array() else { continue };
                let tlist: Vec<String> = arr
                    .iter()
                    .filter_map(|x| x.as_str())
                    .map(|t| {
                        let clean = t.trim_start_matches("./");
                        if base_url.is_empty() || base_url == "." {
                            clean.to_string()
                        } else {
                            format!("{base_url}/{clean}")
                        }
                    })
                    .collect();
                if !tlist.is_empty() {
                    rules.push((pat.clone(), tlist));
                }
            }
        }
    }
    rules
}

fn resolve_ts_specifier(
    from_file: &str,
    spec: &str,
    prod_files: &HashSet<String>,
    ts_paths: &[(String, Vec<String>)],
) -> Option<String> {
    let try_stem = |stem: &str| -> Option<String> {
        let stripped = stem
            .strip_suffix(".js")
            .or_else(|| stem.strip_suffix(".mjs"))
            .or_else(|| stem.strip_suffix(".cjs"))
            .or_else(|| stem.strip_suffix(".jsx"))
            .unwrap_or(stem);
        let candidates = [
            stem.to_string(),
            format!("{stripped}.ts"),
            format!("{stripped}.tsx"),
            format!("{stripped}.mts"),
            format!("{stripped}.cts"),
            format!("{stripped}/index.ts"),
            format!("{stripped}/index.tsx"),
        ];
        for c in &candidates {
            if prod_files.contains(c) {
                return Some(c.clone());
            }
        }
        None
    };

    if spec.starts_with("./") || spec.starts_with("../") {
        let dir = from_file.rsplit_once('/').map_or("", |(d, _)| d);
        let stem = normalize_rel_path(dir, spec);
        return try_stem(&stem);
    }

    for (pat, targets) in ts_paths {
        if let Some(prefix) = pat.strip_suffix('*') {
            if let Some(rest) = spec.strip_prefix(prefix) {
                for tgt in targets {
                    let mapped = tgt.replace('*', rest);
                    let norm = normalize_rel_path("", &mapped);
                    if let Some(hit) = try_stem(&norm) {
                        return Some(hit);
                    }
                }
            }
        } else if pat == spec {
            for tgt in targets {
                let norm = normalize_rel_path("", tgt);
                if let Some(hit) = try_stem(&norm) {
                    return Some(hit);
                }
            }
        }
    }

    let stem = if let Some(rest) = spec.strip_prefix("@/") {
        format!("src/{rest}")
    } else {
        let rest = spec.strip_prefix("~/")?;
        format!("src/{rest}")
    };
    if let Some(hit) = try_stem(&stem) {
        return Some(hit);
    }
    let stripped = stem
        .strip_suffix(".js")
        .or_else(|| stem.strip_suffix(".mjs"))
        .or_else(|| stem.strip_suffix(".cjs"))
        .or_else(|| stem.strip_suffix(".jsx"))
        .unwrap_or(&stem);
    let suffix = format!("/{stem}");
    for f in prod_files {
        if f.contains(&suffix) || f.ends_with(&format!("/{stripped}.ts")) || f.ends_with(&format!("/{stripped}.tsx")) {
            return Some(f.clone());
        }
    }
    None
}

struct TsSymbol {
    path: String,
    symbol: String,
    code: String,
    line_span: [usize; 2],
}

struct TsProdIndex {
    symbols: Vec<TsSymbol>,
    files: HashSet<String>,
    file_top: HashMap<String, HashMap<String, usize>>,
    file_default: HashMap<String, usize>,
    file_methods: HashMap<(String, String), HashMap<String, usize>>,
    /// (file, exported_name) -> (target_spec, orig_name)
    file_reexports: HashMap<String, HashMap<String, (String, String)>>,
    /// file -> Vec<target_spec> for `export * from '...'`
    file_star_exports: HashMap<String, Vec<String>>,
    /// file -> local_name -> (target_spec, member_opt)
    file_imports: HashMap<String, HashMap<String, (String, Option<String>)>>,
    ts_paths: Vec<(String, Vec<String>)>,
}

impl TsProdIndex {
    fn build(root: &Path, all_files: &[String]) -> Result<Self, ToolError> {
        let mut idx = Self {
            symbols: Vec::new(),
            files: HashSet::new(),
            file_top: HashMap::new(),
            file_default: HashMap::new(),
            file_methods: HashMap::new(),
            file_reexports: HashMap::new(),
            file_star_exports: HashMap::new(),
            file_imports: HashMap::new(),
            ts_paths: load_tsconfig_paths(root),
        };
        for path in all_files {
            if !is_ts_source(path) || is_non_prod_ts(path) {
                continue;
            }
            let src = read_utf8_strip_bom(root, path)?;
            let Some(tree) = parse_ts_tree(&src, path) else {
                continue;
            };
            let comments = collect_node_ranges(tree.root_node(), "comment");
            idx.files.insert(path.clone());
            let mut imps = HashMap::new();
            for (loc, spec, mem) in ts_import_bindings(tree.root_node(), &src) {
                imps.insert(loc, (spec, mem));
            }
            idx.file_imports.insert(path.clone(), imps);
            for child in named_noncomment(tree.root_node()) {
                if child.kind() == "export_statement" {
                    // Record barrel re-exports (`export { a, b as c } from './x'` and `export * from './y'`)
                    if let Some(source_node) = child.child_by_field_name("source") {
                        let spec = unquote(node_text(&source_node, &src));
                        if !spec.is_empty() {
                            let txt = node_text(&child, &src);
                            if txt.trim_start().starts_with("export *") || txt.trim_start().starts_with("export type *") {
                                idx.file_star_exports.entry(path.clone()).or_default().push(spec);
                            } else {
                                for sub in named_noncomment(child) {
                                    if sub.kind() == "export_clause" {
                                        for es in named_noncomment(sub) {
                                            if es.kind() == "export_specifier" {
                                                let orig = es.child_by_field_name("name").map(|n| node_text(&n, &src).trim().to_string());
                                                let alias = es
                                                    .child_by_field_name("alias")
                                                    .map(|n| node_text(&n, &src).trim().to_string())
                                                    .or_else(|| orig.clone());
                                                if let (Some(o), Some(a)) = (orig, alias) {
                                                    idx.file_reexports
                                                        .entry(path.clone())
                                                        .or_default()
                                                        .insert(a, (spec.clone(), o));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let is_def = node_text(&child, &src).trim_start().starts_with("export default");
                    let decl = child
                        .child_by_field_name("declaration")
                        .or_else(|| child.child_by_field_name("value"));
                    match decl {
                        Some(d) => idx.index_decl(path, &src, &comments, d, is_def),
                        None => continue,
                    }
                } else {
                    idx.index_decl(path, &src, &comments, child, false);
                }
            }
        }
        Ok(idx)
    }

    fn resolve_export_symbol(&self, file: &str, member: &str, hops: usize) -> Option<usize> {
        if hops > 3 {
            return None;
        }
        if let Some(id) = self.file_top.get(file).and_then(|m| m.get(member)).copied() {
            return Some(id);
        }
        if let Some((spec, orig)) = self.file_reexports.get(file).and_then(|m| m.get(member)) {
            if let Some(target_file) = resolve_ts_specifier(file, spec, &self.files, &self.ts_paths) {
                if let Some(id) = self.resolve_export_symbol(&target_file, orig, hops + 1) {
                    return Some(id);
                }
            }
        }
        if let Some(stars) = self.file_star_exports.get(file) {
            for spec in stars {
                if let Some(target_file) = resolve_ts_specifier(file, spec, &self.files, &self.ts_paths) {
                    if let Some(id) = self.resolve_export_symbol(&target_file, member, hops + 1) {
                        return Some(id);
                    }
                }
            }
        }
        None
    }

    fn add_symbol(&mut self, path: &str, symbol: String, code: String, span: [usize; 2]) -> usize {
        let id = self.symbols.len();
        self.symbols.push(TsSymbol {
            path: path.to_string(),
            symbol,
            code,
            line_span: span,
        });
        id
    }

    fn index_decl(
        &mut self,
        path: &str,
        src: &str,
        comments: &[(usize, usize)],
        node: Node,
        is_default: bool,
    ) {
        match node.kind() {
            "function_declaration" | "generator_function_declaration" => {
                let name = node
                    .child_by_field_name("name")
                    .map(|n| node_text(&n, src).trim().to_string())
                    .unwrap_or_else(|| "default".into());
                let code = strip_ts_comments(src, node.start_byte(), node.end_byte(), comments);
                let id = self.add_symbol(path, name.clone(), code, line_span(node));
                self.file_top
                    .entry(path.to_string())
                    .or_default()
                    .entry(name)
                    .or_insert(id);
                if is_default {
                    self.file_default.insert(path.to_string(), id);
                }
            }
            "class_declaration" => {
                let Some(name) = node
                    .child_by_field_name("name")
                    .map(|n| node_text(&n, src).trim().to_string())
                else {
                    return;
                };
                let code = strip_ts_comments(src, node.start_byte(), node.end_byte(), comments);
                let cid = self.add_symbol(path, name.clone(), code, line_span(node));
                self.file_top
                    .entry(path.to_string())
                    .or_default()
                    .entry(name.clone())
                    .or_insert(cid);
                if is_default {
                    self.file_default.insert(path.to_string(), cid);
                }
                if let Some(body) = node.child_by_field_name("body") {
                    for member in named_noncomment(body) {
                        if member.kind() == "method_definition" {
                            let Some(mname) = member
                                .child_by_field_name("name")
                                .map(|n| node_text(&n, src).trim().to_string())
                            else {
                                continue;
                            };
                            let mcode = strip_ts_comments(src, member.start_byte(), member.end_byte(), comments);
                            let mid = self.add_symbol(
                                path,
                                format!("{name}.{mname}"),
                                mcode,
                                line_span(member),
                            );
                            self.file_methods
                                .entry((path.to_string(), name.clone()))
                                .or_default()
                                .entry(mname)
                                .or_insert(mid);
                        }
                    }
                }
            }
            "lexical_declaration" | "variable_statement" => {
                for decl in named_noncomment(node) {
                    if decl.kind() != "variable_declarator" {
                        continue;
                    }
                    let Some(name_n) = decl.child_by_field_name("name") else {
                        continue;
                    };
                    if name_n.kind() != "identifier" {
                        continue;
                    }
                    let name = node_text(&name_n, src).trim().to_string();
                    if name.is_empty() {
                        continue;
                    }
                    let code = strip_ts_comments(src, node.start_byte(), node.end_byte(), comments);
                    let id = self.add_symbol(path, name.clone(), code, line_span(node));
                    self.file_top
                        .entry(path.to_string())
                        .or_default()
                        .entry(name)
                        .or_insert(id);
                    if is_default {
                        self.file_default.insert(path.to_string(), id);
                    }
                }
            }
            "enum_declaration" => {
                let Some(name) = node
                    .child_by_field_name("name")
                    .map(|n| node_text(&n, src).trim().to_string())
                else {
                    return;
                };
                let code = strip_ts_comments(src, node.start_byte(), node.end_byte(), comments);
                let id = self.add_symbol(path, name.clone(), code, line_span(node));
                self.file_top
                    .entry(path.to_string())
                    .or_default()
                    .entry(name)
                    .or_insert(id);
                if is_default {
                    self.file_default.insert(path.to_string(), id);
                }
            }
            _ => {}
        }
    }
}

fn collect_file_top_mocks(root: Node, src: &str, comments: &[(usize, usize)]) -> Vec<(String, [usize; 2])> {
    let mut out = Vec::new();
    for child in named_noncomment(root) {
        if !matches!(
            child.kind(),
            "expression_statement" | "lexical_declaration" | "variable_statement"
        ) {
            continue;
        }
        // Never capture whole `describe(...)` / `it(...)` / `test(...)` suites as file-top setup
        if child.kind() == "expression_statement" {
            if let Some(call) = named_noncomment(child).into_iter().next().filter(|n| n.kind() == "call_expression") {
                if let Some(func) = call.child_by_field_name("function") {
                    if classify_bdd_callee(func, src).is_some() {
                        continue;
                    }
                }
            }
        }
        let code = strip_ts_comments(src, child.start_byte(), child.end_byte(), comments);
        if FILE_TOP_MOCK_MARKERS.iter().any(|m| code.contains(m)) {
            let span = [child.start_position().row + 1, child.end_position().row + 1];
            out.push((code, span));
        }
    }
    out
}

fn collect_local_ts_helpers<'t>(root: Node<'t>, src: &'t str) -> HashMap<String, (Node<'t>, Vec<String>)> {
    let mut map = HashMap::new();
    for child in named_noncomment(root) {
        match child.kind() {
            "function_declaration" => {
                if let Some(name) = child.child_by_field_name("name").map(|n| node_text(&n, src).trim().to_string()) {
                    let calls = extract_simple_ts_calls(child, src);
                    map.insert(name, (child, calls));
                }
            }
            "lexical_declaration" | "variable_statement" => {
                for decl in named_noncomment(child) {
                    if decl.kind() != "variable_declarator" {
                        continue;
                    }
                    let (Some(name_n), Some(val)) = (decl.child_by_field_name("name"), decl.child_by_field_name("value")) else {
                        continue;
                    };
                    if name_n.kind() == "identifier" && matches!(val.kind(), "arrow_function" | "function_expression" | "function") {
                        let name = node_text(&name_n, src).trim().to_string();
                        let calls = extract_simple_ts_calls(val, src);
                        map.insert(name, (child, calls));
                    }
                }
            }
            _ => {}
        }
    }
    map
}

fn extract_simple_ts_calls(node: Node, src: &str) -> Vec<String> {
    let mut out = Vec::new();
    for n in walk_tree_nodes(node) {
        if n.kind() == "call_expression" {
            if let Some(f) = n.child_by_field_name("function") {
                if f.kind() == "identifier" {
                    out.push(node_text(&f, src).trim().to_string());
                }
            }
        }
    }
    out
}

fn is_ts_helper_candidate(name: &str, code: &str) -> bool {
    let lname = name.to_lowercase();
    if ["assert", "check", "verify", "expect", "helper", "setup", "render", "make", "build", "create"]
        .iter()
        .any(|k| lname.contains(k))
    {
        return true;
    }
    ["expect(", "assert(", "assert.", "vi.", "jest."]
        .iter()
        .any(|k| code.contains(k))
}

fn count_ts_signals(test_node: Node, file_top_mocks: &[String], helpers: &[String], src: &str) -> StaticSignals {
    let mut assertions = 0usize;
    let mut mock_setups = 0usize;
    let mut mock_verifies = 0usize;
    let mut cannot_fail = false;

    for n in walk_tree_nodes(test_node) {
        if n.kind() != "call_expression" {
            continue;
        }
        let Some(func) = n.child_by_field_name("function") else {
            continue;
        };
        let ftxt = node_text(&func, src).trim();
        if matches!(ftxt, "expect" | "expectTypeOf" | "assert") || ftxt.starts_with("assert.") {
            assertions += 1;
        }
        if matches!(
            ftxt,
            "vi.mock"
                | "jest.mock"
                | "vi.fn"
                | "jest.fn"
                | "vi.spyOn"
                | "jest.spyOn"
                | "vi.doMock"
                | "jest.doMock"
                | "vi.stubGlobal"
                | "vi.stubEnv"
        ) {
            mock_setups += 1;
        }
        if func.kind() == "member_expression" {
            let prop = func
                .child_by_field_name("property")
                .map(|p| node_text(&p, src).trim())
                .unwrap_or("");
            if prop.starts_with("mockReturnValue")
                || prop.starts_with("mockResolvedValue")
                || prop.starts_with("mockRejectedValue")
                || prop.starts_with("mockImplementation")
            {
                mock_setups += 1;
            }
            if prop.starts_with("toHaveBeenCalled") || prop.starts_with("toHaveReturned") {
                mock_verifies += 1;
            }
            if matches!(prop, "toBe" | "toEqual" | "toStrictEqual") {
                if let Some(obj) = func.child_by_field_name("object") {
                    if obj.kind() == "call_expression" {
                        let inner_fn = obj
                            .child_by_field_name("function")
                            .map(|f| node_text(&f, src).trim())
                            .unwrap_or("");
                        if inner_fn == "expect" {
                            let lhs = first_arg_text(obj, src);
                            let rhs = first_arg_text(n, src);
                            if let (Some(l), Some(r)) = (lhs, rhs) {
                                if is_ts_literal(&l) && l == r {
                                    cannot_fail = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let setup_markers = [
        "vi.mock(",
        "jest.mock(",
        "vi.fn(",
        "jest.fn(",
        "vi.spyOn(",
        "jest.spyOn(",
        "vi.doMock(",
        "jest.doMock(",
        "vi.stubGlobal(",
        "vi.stubEnv(",
        "mockReturnValue",
        "mockResolvedValue",
        "mockRejectedValue",
        "mockImplementation",
    ];
    for text in file_top_mocks.iter().chain(helpers.iter()) {
        for m in setup_markers {
            mock_setups += text.matches(m).count();
        }
    }

    StaticSignals {
        assertions,
        mock_setups,
        mock_verifies,
        cannot_fail,
        rules: Vec::new(),
    }
}

fn first_arg_text(call: Node, src: &str) -> Option<String> {
    let args = call.child_by_field_name("arguments")?;
    let first = named_noncomment(args).into_iter().next()?;
    Some(node_text(&first, src).trim().to_string())
}

fn is_ts_literal(s: &str) -> bool {
    if matches!(s, "true" | "false" | "null" | "undefined") {
        return true;
    }
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        return true;
    }
    s.parse::<f64>().is_ok()
}

fn strip_ts_type_name(raw: &str) -> String {
    let s = raw.trim();
    s.split('<').next().unwrap_or(s).trim().to_string()
}

fn normalize_ts_test_code(
    src: &str,
    call: Node,
    title_node: Node,
    raw_title: &str,
    comments: &[(usize, usize)],
) -> String {
    let start = call.start_byte();
    let end = call.end_byte();
    let tstart = title_node.start_byte();
    let tend = title_node.end_byte();
    let before = strip_ts_comments(src, start, tstart, comments);
    let after = strip_ts_comments(src, tend, end, comments);
    let mut norm = format!("{before}\"test_fn\"{after}");
    if raw_title.len() > 8 {
        norm = norm.replace(raw_title, "test_fn");
    }
    norm
}

struct TsCallInfo {
    free_calls: Vec<String>,
    member_calls: Vec<(String, String)>,
    new_types: Vec<String>,
    jsx_components: Vec<String>,
    var_types: HashMap<String, String>,
    ident_refs: Vec<String>,
}

fn extract_ts_call_info(node: Node, src: &str) -> TsCallInfo {
    let mut free_calls = Vec::new();
    let mut member_calls = Vec::new();
    let mut new_types = Vec::new();
    let mut jsx_components = Vec::new();
    let mut var_types = HashMap::new();
    let mut ident_refs = Vec::new();

    for n in walk_tree_nodes(node) {
        match n.kind() {
            "identifier" => {
                let txt = node_text(&n, src).trim().to_string();
                if !txt.is_empty() && !ident_refs.contains(&txt) {
                    ident_refs.push(txt);
                }
            }
            "variable_declarator" => {
                let name = n
                    .child_by_field_name("name")
                    .filter(|x| x.kind() == "identifier")
                    .map(|x| node_text(&x, src).trim().to_string());
                let declared = n.child_by_field_name("type").map(|t| {
                    let txt = node_text(&t, src).trim().trim_start_matches(':').trim();
                    strip_ts_type_name(txt)
                });
                let inferred = n.child_by_field_name("value").and_then(|v| {
                    if v.kind() == "new_expression" {
                        v.child_by_field_name("constructor")
                            .map(|c| strip_ts_type_name(node_text(&c, src)))
                    } else {
                        None
                    }
                });
                if let Some(nm) = name {
                    if let Some(ty) = declared.or(inferred).filter(|t| !t.is_empty()) {
                        var_types.insert(nm, ty);
                    }
                }
            }
            "new_expression" => {
                if let Some(ctor) = n.child_by_field_name("constructor") {
                    let ty = strip_ts_type_name(node_text(&ctor, src));
                    if !ty.is_empty() {
                        new_types.push(ty);
                    }
                }
            }
            "call_expression" => {
                if let Some(func) = n.child_by_field_name("function") {
                    match func.kind() {
                        "identifier" => free_calls.push(node_text(&func, src).trim().to_string()),
                        "member_expression" => {
                            let obj = func
                                .child_by_field_name("object")
                                .map(|o| node_text(&o, src).trim().to_string())
                                .unwrap_or_default();
                            let prop = func
                                .child_by_field_name("property")
                                .map(|p| node_text(&p, src).trim().to_string())
                                .unwrap_or_default();
                            if !obj.is_empty() && !prop.is_empty() {
                                member_calls.push((obj, prop));
                            }
                        }
                        _ => {}
                    }
                }
            }
            "jsx_opening_element" | "jsx_self_closing_element" => {
                if let Some(name_n) = n.child_by_field_name("name") {
                    let comp = node_text(&name_n, src).trim().to_string();
                    if comp.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                        jsx_components.push(comp);
                    }
                }
            }
            _ => {}
        }
    }

    TsCallInfo {
        free_calls,
        member_calls,
        new_types,
        jsx_components,
        var_types,
        ident_refs,
    }
}

fn resolve_ts_binding_symbol(
    local: &str,
    bindings: &HashMap<String, (String, Option<String>)>,
    idx: &TsProdIndex,
) -> Option<usize> {
    let (file, member) = bindings.get(local)?;
    match member.as_deref() {
        Some("default") => idx
            .file_default
            .get(file)
            .copied()
            .or_else(|| idx.resolve_export_symbol(file, local, 0)),
        Some(m) => idx.resolve_export_symbol(file, m, 0),
        None => None,
    }
}

fn resolve_ts_test(
    info: &TsCallInfo,
    bindings: &HashMap<String, (String, Option<String>)>,
    idx: &TsProdIndex,
) -> (Vec<SutEntry>, HashMap<(String, String), usize>) {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    let mut add = |id: usize| {
        *counts.entry(id).or_insert(0) += 1;
    };

    let mut early_ids: HashSet<usize> = HashSet::new();
    for name in info.free_calls.iter().chain(info.new_types.iter()).chain(info.jsx_components.iter()) {
        if let Some(id) = resolve_ts_binding_symbol(name, bindings, idx) {
            early_ids.insert(id);
            add(id);
        }
    }
    for name in &info.ident_refs {
        if let Some(id) = resolve_ts_binding_symbol(name, bindings, idx) {
            if early_ids.insert(id) {
                add(id);
            }
        }
    }

    for (obj, prop) in &info.member_calls {
        // Namespace import `ns.fn()` or direct imported class `Foo.staticMethod()`
        if let Some((file, member)) = bindings.get(obj) {
            if member.is_none() {
                if let Some(id) = idx.file_top.get(file).and_then(|top| top.get(prop)).copied() {
                    add(id);
                    continue;
                }
            } else {
                let class_name = member.as_deref().unwrap_or(obj);
                let resolved_cls = if class_name == "default" { obj } else { class_name };
                if let Some(mid) = idx
                    .file_methods
                    .get(&(file.clone(), resolved_cls.to_string()))
                    .and_then(|m| m.get(prop))
                    .copied()
                {
                    add(mid);
                    continue;
                }
            }
        }
        // Instance method `x.method()` where `x = new Foo()` or `x: Foo`
        if let Some(ty) = info.var_types.get(obj) {
            if let Some((file, member)) = bindings.get(ty) {
                let class_name = member.as_deref().filter(|m| *m != "default").unwrap_or(ty);
                if let Some(mid) = idx
                    .file_methods
                    .get(&(file.clone(), class_name.to_string()))
                    .and_then(|m| m.get(prop))
                    .copied()
                {
                    add(mid);
                }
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

#[allow(clippy::too_many_arguments)]
fn walk_ts_tests<'t>(
    node: Node<'t>,
    src: &str,
    path: &str,
    repo_id: &str,
    comments: &[(usize, usize)],
    suite_stack: &[String],
    file_top_mocks: &[(String, [usize; 2])],
    local_helpers: &HashMap<String, (Node<'t>, Vec<String>)>,
    bindings: &HashMap<String, (String, Option<String>)>,
    idx: &TsProdIndex,
    assert_root: Node<'t>,
    assert_helpers: &HashMap<String, Node<'t>>,
    out: &mut Vec<DumpRecord>,
) {
    if node.kind() == "call_expression" {
        if let (Some(func), Some(args)) = (node.child_by_field_name("function"), node.child_by_field_name("arguments")) {
            if let Some((kind, _)) = classify_bdd_callee(func, src) {
                let first_arg = named_noncomment(args).into_iter().next();
                if let Some(title_node) = first_arg.filter(|n| is_string_like(*n)) {
                    let raw_title = unquote(node_text(&title_node, src));
                    if kind == "describe" {
                        if let Some(body) = callback_body_node(args) {
                            let mut next_stack = suite_stack.to_vec();
                            if !raw_title.is_empty() {
                                next_stack.push(raw_title);
                            }
                            let mut next_mocks = file_top_mocks.to_vec();
                            for child in named_noncomment(body) {
                                if child.kind() == "expression_statement" {
                                    let txt = strip_ts_comments(src, child.start_byte(), child.end_byte(), comments);
                                    if txt.contains("beforeEach(") || txt.contains("beforeAll(") {
                                        let span = [child.start_position().row + 1, child.end_position().row + 1];
                                        next_mocks.push((txt, span));
                                    }
                                }
                            }
                            for child in named_noncomment(body) {
                                walk_ts_tests(
                                    child,
                                    src,
                                    path,
                                    repo_id,
                                    comments,
                                    &next_stack,
                                    &next_mocks,
                                    local_helpers,
                                    bindings,
                                    idx,
                                    assert_root,
                                    assert_helpers,
                                    out,
                                );
                            }
                            return;
                        }
                    } else if kind == "test" {
                        let test_id = if suite_stack.is_empty() {
                            raw_title.clone()
                        } else {
                            format!("{} > {raw_title}", suite_stack.join(" > "))
                        };
                        let test_selector = format!("{path}::{test_id}");
                        let normalized = normalize_ts_test_code(src, node, title_node, &raw_title, comments);
                        let call_info = extract_ts_call_info(node, src);

                        // Inlined helpers: file-top mocks/setup + transitively called local helpers
                        let mut inlined_helpers: Vec<String> = file_top_mocks.iter().map(|(s, _)| s.clone()).collect();
                        let mut helper_line_spans: Vec<[usize; 2]> = file_top_mocks.iter().map(|(_, sp)| *sp).collect();
                        let mut local_helper_codes = Vec::new();
                        let mut seen: HashSet<String> = HashSet::new();
                        let mut queue: VecDeque<String> = call_info.free_calls.iter().cloned().collect();
                        while let Some(cname) = queue.pop_front() {
                            if !seen.insert(cname.clone()) {
                                continue;
                            }
                            if let Some((hnode, hcalls)) = local_helpers.get(&cname) {
                                let mut hcode = strip_ts_comments(src, hnode.start_byte(), hnode.end_byte(), comments);
                                let hspan = [hnode.start_position().row + 1, hnode.end_position().row + 1];
                                if raw_title.len() > 8 {
                                    hcode = hcode.replace(&raw_title, "test_fn");
                                }
                                if is_ts_helper_candidate(&cname, &hcode) {
                                    local_helper_codes.push(hcode.clone());
                                    helper_line_spans.push(hspan);
                                    inlined_helpers.push(hcode);
                                    for sub in hcalls {
                                        queue.push_back(sub.clone());
                                    }
                                }
                            }
                        }

                        let (mut resolved_sut, sut_counts) = resolve_ts_test(&call_info, bindings, idx);
                        let raw_test_txt = node_text(&node, src);
                        let is_type_only = (raw_test_txt.contains("expectTypeOf(")
                            || raw_test_txt.contains("expectTypeOf<")
                            || raw_test_txt.contains("assertType(")
                            || raw_test_txt.contains("assertType<"))
                            && !raw_test_txt.contains("expect(")
                            && !raw_test_txt.contains("assert(")
                            && !raw_test_txt.contains("assert.")
                            && resolved_sut.is_empty();
                        if is_type_only {
                            return;
                        }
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
                                let mut hit_id: Option<usize> = None;
                                if let Some(cls) = owner_cls {
                                    hit_id = idx
                                        .file_methods
                                        .get(&(entry.path.clone(), cls.to_string()))
                                        .and_then(|m| m.get(&tok).copied());
                                }
                                if hit_id.is_none() {
                                    hit_id = idx.resolve_export_symbol(&entry.path, &tok, 0);
                                }
                                if hit_id.is_none() {
                                    if let Some((spec, mem)) = idx.file_imports.get(&entry.path).and_then(|m| m.get(&tok)) {
                                        if let Some(tfile) = resolve_ts_specifier(&entry.path, spec, &idx.files, &idx.ts_paths) {
                                            let sym_name = mem.as_deref().unwrap_or(&tok);
                                            hit_id = idx.resolve_export_symbol(&tfile, sym_name, 0);
                                        }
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
                        let queries = observer_queries(&normalized, &resolved_sut, &raw_callees, &["expect(", "assert"]);
                        raw_callees.extend(take_resolved_observers(&mut resolved_sut, &queries));
                        for q in queries {
                            for entry in &resolved_sut {
                                let cls = entry.symbol.split_once('.').map(|(c, _)| c);
                                let mut hit_id = cls
                                    .and_then(|c| idx.file_methods.get(&(entry.path.clone(), c.to_string())))
                                    .and_then(|m| m.get(&q).copied());
                                if hit_id.is_none() {
                                    hit_id = idx.resolve_export_symbol(&entry.path, &q, 0);
                                }
                                if let Some(cid) = hit_id {
                                    let sym = &idx.symbols[cid];
                                    if sym.path == entry.path {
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
                        let (sut_file_path, sut_line_span) =
                            sut_fields(&resolved_sut, &sut_counts, &module_id, module_resolved);
                        let mock_codes: Vec<String> = file_top_mocks.iter().map(|(s, _)| s.clone()).collect();
                        let static_signals = count_ts_signals(node, &mock_codes, &local_helper_codes, src);
                        let assert_lang = if path.ends_with(".tsx") { "tsx" } else { "typescript" };
                        let assertion_sites: Vec<AssertionSite> = super::extract_assertion_sites_in_tree(
                            assert_lang,
                            path,
                            src,
                            assert_root,
                            [node.start_position().row + 1, node.end_position().row + 1],
                            assert_helpers,
                        );
                        let taint_signals = compute_taint_signals(
                            "typescript",
                            &normalized,
                            &inlined_helpers,
                            &resolved_sut,
                            &resolved_sut_callees,
                            sut_file_path.as_deref(),
                            &static_signals,
                        );

                        out.push(DumpRecord {
                            schema_version: 2,
                            extractor_version: crate::dump::CURRENT_EXTRACTOR_VERSION.to_string(),
                            repo_id: repo_id.to_string(),
                            test_id,
                            test_selector,
                            language: "typescript".into(),
                            file_path: path.to_string(),
                            span: line_span(node),
                            test_code_normalized: normalized,
                            inlined_helpers,
                            helper_line_spans,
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
                            assertion_sites,
                        });
                        return;
                    }
                }
            }
        }
    }

    for child in named_noncomment(node) {
        walk_ts_tests(
            child,
            src,
            path,
            repo_id,
            comments,
            suite_stack,
            file_top_mocks,
            local_helpers,
            bindings,
            idx,
            assert_root,
            assert_helpers,
            out,
        );
    }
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
            let ts_paths = load_tsconfig_paths(root);
            let known: HashSet<String> = all_files
                .iter()
                .filter(|p| is_ts_source(p) && !is_non_prod_ts(p) && !crate::diff::is_generated_or_ignored_path(p))
                .cloned()
                .collect();
            let mut needed: HashSet<String> = HashSet::new();
            if let Some(ep) = extra_prod {
                for p in ep {
                    if known.contains(p) {
                        needed.insert(p.clone());
                    }
                }
            }
            for p in tset {
                if !is_ts_test_file(p) {
                    continue;
                }
                if let Ok(src) = read_utf8_strip_bom(root, p) {
                    if let Some(tree) = parse_ts_tree(&src, p) {
                        for (_loc, spec, _mem) in ts_import_bindings(tree.root_node(), &src) {
                            if let Some(target) = resolve_ts_specifier(p, &spec, &known, &ts_paths) {
                                needed.insert(target);
                            }
                        }
                    }
                }
            }
            filtered_files = all_files
                .iter()
                .filter(|p| needed.contains(*p))
                .cloned()
                .collect();
            &filtered_files
        }
        None => all_files,
    };
    let idx = TsProdIndex::build(root, index_files)?;
    let mut records = Vec::new();
    for path in all_files {
        if !is_ts_test_file(path) {
            continue;
        }
        if let Some(tset) = target_tests {
            if !tset.contains(path) {
                continue;
            }
        }
        let src = read_utf8_strip_bom(root, path)?;
        let Some(tree) = parse_ts_tree(&src, path) else {
            continue;
        };
        let root_node = tree.root_node();
        let comments = collect_node_ranges(root_node, "comment");
        let file_top_mocks = collect_file_top_mocks(root_node, &src, &comments);
        let local_helpers = collect_local_ts_helpers(root_node, &src);
        let assert_lang = if path.ends_with(".tsx") { "tsx" } else { "typescript" };
        let assert_helpers = super::collect_assertion_helpers(assert_lang, root_node, &src);

        let mut bindings: HashMap<String, (String, Option<String>)> = HashMap::new();
        for (local, spec, member) in ts_import_bindings(root_node, &src) {
            if let Some(target_file) = resolve_ts_specifier(path, &spec, &idx.files, &idx.ts_paths) {
                bindings.insert(local, (target_file, member));
            }
        }
        walk_ts_tests(
            root_node,
            &src,
            path,
            repo_id,
            &comments,
            &[],
            &file_top_mocks,
            &local_helpers,
            &bindings,
            &idx,
            root_node,
            &assert_helpers,
            &mut records,
        );
    }
    Ok(records)
}

pub(super) fn extract_records_from_str(file_path: &str, src: &str, repo_id: &str) -> Vec<DumpRecord> {
    let Some(tree) = parse_ts_tree(src, file_path) else { return Vec::new(); };
    let root_node = tree.root_node();
    let comments = collect_node_ranges(root_node, "comment");
    let file_top_mocks = collect_file_top_mocks(root_node, src, &comments);
    let local_helpers = collect_local_ts_helpers(root_node, src);
    let assert_lang = if file_path.ends_with(".tsx") { "tsx" } else { "typescript" };
    let assert_helpers = super::collect_assertion_helpers(assert_lang, root_node, src);
    let bindings: HashMap<String, (String, Option<String>)> = HashMap::new();
    let idx = TsProdIndex {
        symbols: Vec::new(),
        files: HashSet::new(),
        file_top: HashMap::new(),
        file_default: HashMap::new(),
        file_methods: HashMap::new(),
        file_reexports: HashMap::new(),
        file_star_exports: HashMap::new(),
        file_imports: HashMap::new(),
        ts_paths: Vec::new(),
    };
    let mut records = Vec::new();
    walk_ts_tests(
        root_node,
        src,
        file_path,
        repo_id,
        &comments,
        &[],
        &file_top_mocks,
        &local_helpers,
        &bindings,
        &idx,
        root_node,
        &assert_helpers,
        &mut records,
    );
    records
}
