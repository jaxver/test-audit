use crate::pyast::*;
use std::rc::Rc;
use tree_sitter::{Node, Parser};

const STATEMENT_KINDS: &[&str] = &[
    "expression_statement", "assert_statement", "return_statement", "raise_statement",
    "delete_statement", "pass_statement", "break_statement", "continue_statement",
    "global_statement", "nonlocal_statement", "import_statement", "import_from_statement",
    "future_import_statement", "if_statement", "for_statement", "while_statement",
    "try_statement", "with_statement", "function_definition", "class_definition",
    "decorated_definition", "match_statement", "type_alias_statement", "exec_statement",
    "print_statement", "except_clause", "else_clause", "elif_clause", "finally_clause",
    "case_clause",
];

fn is_comment_kind(k: &str) -> bool { k == "comment" || k == "line_continuation" }

fn start_line(n: Node) -> usize { n.start_position().row + 1 }
fn end_line(n: Node) -> usize {
    let s = n.start_position();
    let e = n.end_position();
    if e.column == 0 && e.row > s.row { e.row.max(1) } else { e.row + 1 }
}
fn span_start_byte(n: Node) -> usize { n.start_byte() }
fn span_end_byte(n: Node) -> usize { n.end_byte() }
fn text<'a>(n: &Node, src: &'a str) -> &'a str { &src[n.byte_range()] }

fn named_children<'t>(n: Node<'t>) -> Vec<Node<'t>> {
    let mut cur = n.walk();
    let mut out = Vec::new();
    for c in n.named_children(&mut cur) {
        if !is_comment_kind(c.kind()) { out.push(c); }
    }
    out
}

fn all_children<'t>(n: Node<'t>) -> Vec<Node<'t>> {
    let mut cur = n.walk();
    let mut out = Vec::new();
    for c in n.children(&mut cur) {
        if !is_comment_kind(c.kind()) { out.push(c); }
    }
    out
}

pub fn parse_python_tree(src: &str) -> Option<tree_sitter::Tree> {
    let mut parser = Parser::new();
    let lang = tree_sitter_python::LANGUAGE;
    if parser.set_language(&lang.into()).is_err() { return None; }
    parser.parse(src, None)
}

pub fn parse_python(src: &str) -> Option<Rc<PyNode>> {
    let tree = parse_python_tree(src)?;
    ast_from_tree(tree.root_node(), src)
}

pub fn ast_from_tree(root: Node, src: &str) -> Option<Rc<PyNode>> {
    if root.has_error() { return None; }
    let body = conv_block_like(root, src);
    Some(mk(PyKind::Module { body }, start_line(root), end_line(root), span_start_byte(root), span_end_byte(root)))
}

fn conv_block_like(node: Node, src: &str) -> Vec<Rc<PyNode>> {
    let mut out = Vec::new();
    for c in named_children(node) {
        if let Some(st) = conv_stmt(c, src) { out.push(st); }
    }
    out
}

fn conv_block(node: Node, src: &str) -> Vec<Rc<PyNode>> {
    let mut out = Vec::new();
    for c in named_children(node) {
        if c.kind() == "block" {
            out.extend(conv_block(c, src));
        } else if let Some(st) = conv_stmt(c, src) {
            out.push(st);
        }
    }
    out
}

fn body_of(node: Node, src: &str) -> Vec<Rc<PyNode>> {
    if let Some(b) = node.child_by_field_name("body") {
        if b.kind() == "block" { return conv_block(b, src); }
        if let Some(st) = conv_stmt(b, src) { return vec![st]; }
    }
    for c in named_children(node) {
        if c.kind() == "block" { return conv_block(c, src); }
    }
    Vec::new()
}

fn dotted_text(node: Node, src: &str) -> String {
    let k = node.kind();
    if k == "identifier" || k == "keyword_identifier" {
        return text(&node, src).to_string();
    }
    let kids = named_children(node);
    if kids.is_empty() {
        return text(&node, src).trim().to_string();
    }
    if k == "dotted_name" || k == "qualified_name" {
        return kids.iter().map(|c| dotted_text(*c, src)).collect::<Vec<_>>().join(".");
    }
    kids.iter().map(|c| dotted_text(*c, src)).collect::<Vec<_>>().join("")
}

fn conv_stmt(node: Node, src: &str) -> Option<Rc<PyNode>> {
    let line = start_line(node);
    let eline = end_line(node);
    let sb = span_start_byte(node);
    let eb = span_end_byte(node);
    let kind = node.kind();
    match kind {
        "decorated_definition" => conv_decorated(node, src),
        "function_definition" => Some(conv_function(node, src, Vec::new(), line, sb)),
        "class_definition" => Some(conv_class(node, src, Vec::new(), line, sb)),
        "import_statement" => {
            let mut names = Vec::new();
            for c in named_children(node) {
                match c.kind() {
                    "aliased_import" => {
                        let name_node = c.child_by_field_name("name").or_else(|| named_children(c).first().copied());
                        let alias_node = c.child_by_field_name("alias").or_else(|| named_children(c).last().copied());
                        let module = name_node.map(|n| dotted_text(n, src)).unwrap_or_default();
                        let alias = alias_node.map(|n| text(&n, src).to_string());
                        names.push((alias, module));
                    }
                    "dotted_name" => {
                        let full = dotted_text(c, src);
                        names.push((None, full));
                    }
                    _ => {}
                }
            }
            Some(mk(PyKind::Import { names }, line, eline, sb, eb))
        }
        "import_from_statement" => {
            let module_node = node.child_by_field_name("module_name");
            let mut level = 0usize;
            let mut module: Option<String> = None;
            if let Some(m) = module_node {
                if m.kind() == "relative_import" {
                    let mut dots = 0;
                    let mut dotted: Option<String> = None;
                    for c in named_children(m) {
                        if c.kind() == "import_prefix" {
                            dots += text(&c, src).matches('.').count();
                        } else if c.kind() == "dotted_name" {
                            dotted = Some(dotted_text(c, src));
                        } else if text(&c, src).contains('.') && c.kind() != "import_prefix" && dotted.is_none() {
                            // fallback
                            dots += text(&c, src).matches('.').count();
                        }
                    }
                    if dots == 0 { dots = text(&m, src).matches('.').count(); }
                    level = dots;
                    module = dotted;
                } else {
                    module = Some(dotted_text(m, src));
                }
            }
            let mut names = Vec::new();
            for c in named_children(node) {
                if Some(c.id()) == module_node.map(|m| m.id()) { continue; }
                match c.kind() {
                    "aliased_import" => {
                        let n1 = c.child_by_field_name("name").or_else(|| named_children(c).first().copied());
                        let a1 = c.child_by_field_name("alias").or_else(|| named_children(c).last().copied());
                        let orig = n1.map(|n| dotted_text(n, src)).unwrap_or_default();
                        let alias = a1.map(|n| text(&n, src).to_string()).unwrap_or_else(|| orig.clone());
                        names.push((alias, orig));
                    }
                    "dotted_name" | "identifier" => {
                        let n = dotted_text(c, src);
                        names.push((n.clone(), n));
                    }
                    "wildcard_import" => names.push(("*".into(), "*".into())),
                    _ => {}
                }
            }
            Some(mk(PyKind::ImportFrom { module, level, names }, line, eline, sb, eb))
        }
        "future_import_statement" => {
            let mut names = Vec::new();
            for c in named_children(node) {
                match c.kind() {
                    "aliased_import" => {
                        let n1 = c.child_by_field_name("name").or_else(|| named_children(c).first().copied());
                        let a1 = c.child_by_field_name("alias").or_else(|| named_children(c).last().copied());
                        let orig = n1.map(|n| dotted_text(n, src)).unwrap_or_default();
                        let alias = a1.map(|n| text(&n, src).to_string()).unwrap_or_else(|| orig.clone());
                        names.push((alias, orig));
                    }
                    "dotted_name" => { let n = dotted_text(c, src); names.push((n.clone(), n)); }
                    _ => {}
                }
            }
            Some(mk(PyKind::ImportFrom { module: Some("__future__".into()), level: 0, names }, line, eline, sb, eb))
        }
        "assert_statement" => {
            let kids = named_children(node);
            let test = kids.first().map(|n| conv_expr(*n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            let msg = kids.get(1).map(|n| conv_expr(*n, src, Ctx::Load));
            Some(mk(PyKind::Assert { test, msg }, line, eline, sb, eb))
        }
        "expression_statement" => {
            let kids = named_children(node);
            if kids.is_empty() { return None; }
            if kids.len() == 1 {
                let k = kids[0].kind();
                if k == "assignment" || k == "augmented_assignment" {
                    return conv_assignment(kids[0], src);
                }
                let e = conv_expr(kids[0], src, Ctx::Load);
                return Some(mk(PyKind::ExprStmt { value: e }, line, eline, sb, eb));
            }
            let elts: Vec<Rc<PyNode>> = kids.iter().map(|n| conv_expr(*n, src, Ctx::Load)).collect();
            let tup = mk(PyKind::Tuple { elts }, line, eline, sb, eb);
            Some(mk(PyKind::ExprStmt { value: tup }, line, eline, sb, eb))
        }
        "assignment" => conv_assignment(node, src),
        "augmented_assignment" => {
            let left = node.child_by_field_name("left").map(|n| conv_target(n, src))
                .unwrap_or_else(|| mk(PyKind::Name { id: String::new(), ctx: Ctx::Store }, line, eline, sb, eb));
            let right = node.child_by_field_name("right").map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            Some(mk(PyKind::AugAssign { target: left, value: right }, line, eline, sb, eb))
        }
        "return_statement" => {
            let kids = named_children(node);
            let value = if kids.is_empty() { None } else if kids.len() == 1 {
                Some(conv_expr_list(kids[0], src))
            } else {
                let elts: Vec<Rc<PyNode>> = kids.iter().map(|n| conv_expr(*n, src, Ctx::Load)).collect();
                Some(mk(PyKind::Tuple { elts }, line, eline, sb, eb))
            };
            Some(mk(PyKind::Return { value }, line, eline, sb, eb))
        }
        "raise_statement" => {
            let cause_node = node.child_by_field_name("cause");
            let mut exc = None;
            for c in named_children(node) {
                if Some(c.id()) == cause_node.map(|n| n.id()) { continue; }
                if c.kind() == "expression_list" {
                    exc = Some(conv_expr_list(c, src));
                } else {
                    exc = Some(conv_expr(c, src, Ctx::Load));
                }
                break;
            }
            let cause = cause_node.map(|n| conv_expr(n, src, Ctx::Load));
            Some(mk(PyKind::Raise { exc, cause }, line, eline, sb, eb))
        }
        "delete_statement" => {
            let mut targets = Vec::new();
            for c in named_children(node) {
                if c.kind() == "expression_list" {
                    for e in named_children(c) { targets.push(conv_target(e, src)); }
                } else { targets.push(conv_target(c, src)); }
            }
            Some(mk(PyKind::Delete { targets }, line, eline, sb, eb))
        }
        "with_statement" => {
            let is_async = all_children(node).iter().any(|c| c.kind() == "async" || text(c, src) == "async");
            let mut items = Vec::new();
            for c in named_children(node) {
                if c.kind() == "with_clause" {
                    for item in named_children(c) {
                        if item.kind() != "with_item" { continue; }
                        let val_node = item.child_by_field_name("value").or_else(|| named_children(item).first().copied());
                        if let Some(vn) = val_node {
                            if vn.kind() == "as_pattern" {
                                let kids = named_children(vn);
                                let ctx_expr = kids.first().map(|n| conv_expr(*n, src, Ctx::Load))
                                    .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
                                let opt = kids.get(1).map(|n| conv_target(*n, src));
                                items.push((ctx_expr, opt));
                            } else {
                                items.push((conv_expr(vn, src, Ctx::Load), None));
                            }
                        }
                    }
                }
            }
            let body = body_of(node, src);
            Some(mk(PyKind::With { items, body, is_async }, line, eline, sb, eb))
        }
        "if_statement" => {
            let test_node = node.child_by_field_name("condition").or_else(|| named_children(node).first().copied());
            let test = test_node.map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            let mut body = Vec::new();
            if let Some(c) = node.child_by_field_name("consequence") {
                if c.kind() == "block" { body = conv_block(c, src); }
                else if let Some(st) = conv_stmt(c, src) { body.push(st); }
            } else {
                for c in named_children(node) {
                    if c.kind() == "block" { body = conv_block(c, src); break; }
                }
            }
            let mut else_body: Vec<Rc<PyNode>> = Vec::new();
            let mut elifs: Vec<Node> = Vec::new();
            for c in named_children(node) {
                if c.kind() == "elif_clause" { elifs.push(c); }
                else if c.kind() == "else_clause" { else_body = body_of(c, src); }
            }
            let mut orelse = else_body;
            for e in elifs.into_iter().rev() {
                let et = e.child_by_field_name("condition").or_else(|| named_children(e).first().copied())
                    .map(|n| conv_expr(n, src, Ctx::Load))
                    .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, start_line(e), end_line(e), e.start_byte(), e.end_byte()));
                let eb_body = body_of(e, src);
                let nested = mk(PyKind::If { test: et, body: eb_body, orelse }, start_line(e), end_line(e), e.start_byte(), e.end_byte());
                orelse = vec![nested];
            }
            Some(mk(PyKind::If { test, body, orelse }, line, eline, sb, eb))
        }
        "for_statement" => {
            let left = node.child_by_field_name("left")
                .map(|n| conv_target(n, src))
                .unwrap_or_else(|| mk(PyKind::Name { id: String::new(), ctx: Ctx::Store }, line, eline, sb, eb));
            let right = node.child_by_field_name("right")
                .map(|n| conv_expr_list(n, src))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            let body = body_of(node, src);
            let mut orelse = Vec::new();
            for c in named_children(node) {
                if c.kind() == "else_clause" { orelse = body_of(c, src); }
            }
            Some(mk(PyKind::For { target: left, iter: right, body, orelse }, line, eline, sb, eb))
        }
        "try_statement" => {
            let mut body = Vec::new();
            if let Some(b) = node.child_by_field_name("body") {
                body = conv_block(b, src);
            } else {
                for c in named_children(node) {
                    if c.kind() == "block" { body = conv_block(c, src); break; }
                }
            }
            let mut handlers = Vec::new();
            let mut orelse = Vec::new();
            let mut finalbody = Vec::new();
            for c in named_children(node) {
                match c.kind() {
                    "except_clause" => handlers.push(conv_except(c, src)),
                    "else_clause" => orelse = body_of(c, src),
                    "finally_clause" => finalbody = body_of(c, src),
                    _ => {}
                }
            }
            Some(mk(PyKind::Try { body, handlers, orelse, finalbody }, line, eline, sb, eb))
        }
        "while_statement" => {
            let mut children = Vec::new();
            for c in named_children(node) {
                match c.kind() {
                    "block" => children.extend(conv_block(c, src)),
                    "else_clause" => children.extend(body_of(c, src)),
                    _ => children.push(conv_expr(c, src, Ctx::Load)),
                }
            }
            Some(mk(PyKind::Other { children }, line, eline, sb, eb))
        }
        "match_statement" => {
            let mut children = Vec::new();
            for c in named_children(node) {
                if c.kind() == "block" {
                    children.extend(conv_block(c, src));
                } else if c.kind() == "case_clause" {
                    for cc in named_children(c) {
                        if cc.kind() == "block" { children.extend(conv_block(cc, src)); }
                        else { children.push(conv_expr(cc, src, Ctx::Load)); }
                    }
                } else {
                    children.push(conv_expr(c, src, Ctx::Load));
                }
            }
            Some(mk(PyKind::Other { children }, line, eline, sb, eb))
        }
        "pass_statement" | "break_statement" | "continue_statement" | "global_statement" | "nonlocal_statement" => {
            Some(mk(PyKind::Other { children: Vec::new() }, line, eline, sb, eb))
        }
        _ => {
            if STATEMENT_KINDS.contains(&kind) || kind == "block" {
                let mut children = Vec::new();
                for c in named_children(node) {
                    if c.kind() == "block" { children.extend(conv_block(c, src)); }
                    else if STATEMENT_KINDS.contains(&c.kind()) {
                        if let Some(st) = conv_stmt(c, src) { children.push(st); }
                    } else {
                        children.push(conv_expr(c, src, Ctx::Load));
                    }
                }
                Some(mk(PyKind::Other { children }, line, eline, sb, eb))
            } else {
                None
            }
        }
    }
}

fn conv_except(node: Node, src: &str) -> Rc<PyNode> {
    let line = start_line(node);
    let eline = end_line(node);
    let mut children = Vec::new();
    let mut name = None;
    let alias_node = node.child_by_field_name("alias");
    let mut body = Vec::new();
    for c in named_children(node) {
        if c.kind() == "block" {
            body = conv_block(c, src);
        } else if Some(c.id()) == alias_node.map(|a| a.id()) {
            let nm = text(&c, src).trim().to_string();
            if !nm.is_empty() { name = Some(nm); }
        } else {
            children.push(conv_expr(c, src, Ctx::Load));
        }
    }
    if name.is_none() {
        if let Some(a) = alias_node {
            let nm = text(&a, src).trim().to_string();
            if !nm.is_empty() { name = Some(nm); }
        }
    }
    mk(PyKind::ExceptHandler { name, children, body }, line, eline, node.start_byte(), node.end_byte())
}

fn conv_assignment(node: Node, src: &str) -> Option<Rc<PyNode>> {
    let line = start_line(node);
    let eline = end_line(node);
    let sb = node.start_byte();
    let eb = node.end_byte();
    let left_node = node.child_by_field_name("left");
    let right_node = node.child_by_field_name("right");
    let type_node = node.child_by_field_name("type");
    // Flatten chained assignments: a = b = value
    if type_node.is_none() {
        if let Some(r) = right_node {
            if r.kind() == "assignment" && r.child_by_field_name("type").is_none() {
                let mut targets = Vec::new();
                if let Some(l) = left_node { targets.push(conv_target(l, src)); }
                if let Some(inner) = conv_assignment(r, src) {
                    if let PyKind::Assign { targets: mut inner_t, value } = inner.kind.clone() {
                        targets.append(&mut inner_t);
                        return Some(mk(PyKind::Assign { targets, value }, line, eline, sb, eb));
                    } else {
                        return Some(inner);
                    }
                }
            }
        }
    }
    let left = left_node.map(|n| conv_target(n, src))
        .unwrap_or_else(|| mk(PyKind::Name { id: String::new(), ctx: Ctx::Store }, line, eline, sb, eb));
    let value = right_node.map(|n| conv_expr(n, src, Ctx::Load));
    let annotation = type_node.map(|n| conv_expr(n, src, Ctx::Load));
    if type_node.is_some() || annotation.is_some() {
        Some(mk(PyKind::AnnAssign { target: left, annotation, value }, line, eline, sb, eb))
    } else {
        let v = value.unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
        Some(mk(PyKind::Assign { targets: vec![left], value: v }, line, eline, sb, eb))
    }
}

fn conv_decorated(node: Node, src: &str) -> Option<Rc<PyNode>> {
    let full_line = start_line(node);
    let full_byte = node.start_byte();
    let mut decorators = Vec::new();
    let mut def_node: Option<Node> = None;
    for c in named_children(node) {
        if c.kind() == "decorator" {
            let expr = named_children(c).into_iter().next();
            if let Some(e) = expr {
                decorators.push(conv_expr(e, src, Ctx::Load));
            }
        } else if c.kind() == "function_definition" || c.kind() == "class_definition" {
            def_node = Some(c);
        }
    }
    if let Some(d) = def_node {
        if d.kind() == "function_definition" {
            Some(conv_function(d, src, decorators, full_line, full_byte))
        } else {
            Some(conv_class(d, src, decorators, full_line, full_byte))
        }
    } else {
        None
    }
}

fn conv_function(node: Node, src: &str, decorators: Vec<Rc<PyNode>>, full_start_line: usize, full_start_byte: usize) -> Rc<PyNode> {
    let line = start_line(node);
    let eline = end_line(node);
    let sb = node.start_byte();
    let eb = node.end_byte();
    let name = node.child_by_field_name("name").map(|n| text(&n, src).to_string()).unwrap_or_default();
    let is_async = all_children(node).iter().any(|c| c.kind() == "async" || text(c, src) == "async");
    let mut params = Vec::new();
    let mut posonly = Vec::new();
    let mut kwonly = Vec::new();
    let mut vararg = None;
    let mut kwarg = None;
    let mut extras = Vec::new();
    if let Some(p) = node.child_by_field_name("parameters") {
        parse_params(p, src, &mut params, &mut posonly, &mut kwonly, &mut vararg, &mut kwarg, &mut extras);
    }
    if let Some(ret) = node.child_by_field_name("return_type") {
        extras.push(conv_expr(ret, src, Ctx::Load));
    }
    let body = body_of(node, src);
    mk(PyKind::FunctionDef {
        name, is_async, decorators, params, posonly, kwonly, vararg, kwarg, extras, body,
        full_start_line: full_start_line.min(line), full_start_byte,
    }, line, eline, sb, eb)
}

#[allow(clippy::too_many_arguments)]
fn parse_params(node: Node, src: &str, params: &mut Vec<String>, posonly: &mut Vec<String>,
                kwonly: &mut Vec<String>, vararg: &mut Option<String>, kwarg: &mut Option<String>,
                extras: &mut Vec<Rc<PyNode>>) {
    let mut in_kwonly = false;
    for c in named_children(node) {
        match c.kind() {
            "positional_separator" => {
                if posonly.is_empty() {
                    posonly.append(params);
                }
            }
            "keyword_separator" => { in_kwonly = true; }
            "identifier" | "keyword_identifier" => {
                let nm = text(&c, src).to_string();
                if in_kwonly { kwonly.push(nm); } else { params.push(nm); }
            }
            "default_parameter" | "typed_default_parameter" | "typed_parameter" => {
                let name_field = c.child_by_field_name("name");
                if let Some(nf) = name_field {
                    if nf.kind() == "identifier" || nf.kind() == "keyword_identifier" {
                        let nm = text(&nf, src).to_string();
                        if in_kwonly { kwonly.push(nm); } else { params.push(nm); }
                    } else if nf.kind() == "list_splat_pattern" || nf.kind() == "dictionary_splat_pattern" {
                        let inner = named_children(nf).into_iter().next();
                        if let Some(ix) = inner {
                            let nm = text(&ix, src).to_string();
                            if nf.kind().starts_with("list") { *vararg = Some(nm); in_kwonly = true; }
                            else { *kwarg = Some(nm); }
                        }
                    }
                } else {
                    // maybe first named child is identifier or splat pattern
                    if let Some(first) = named_children(c).into_iter().next() {
                        if first.kind() == "identifier" || first.kind() == "keyword_identifier" {
                            let nm = text(&first, src).to_string();
                            if in_kwonly { kwonly.push(nm); } else { params.push(nm); }
                        } else if first.kind() == "list_splat_pattern" || first.kind() == "dictionary_splat_pattern" {
                            if let Some(ix) = named_children(first).into_iter().next() {
                                let nm = text(&ix, src).to_string();
                                if first.kind().starts_with("list") { *vararg = Some(nm); in_kwonly = true; }
                                else { *kwarg = Some(nm); }
                            }
                        }
                    }
                }
                if let Some(v) = c.child_by_field_name("value") {
                    extras.push(conv_expr(v, src, Ctx::Load));
                }
                if let Some(t) = c.child_by_field_name("type") {
                    extras.push(conv_expr(t, src, Ctx::Load));
                }
            }
            "list_splat_pattern" => {
                if let Some(ix) = named_children(c).into_iter().next() {
                    *vararg = Some(text(&ix, src).to_string());
                }
                in_kwonly = true;
            }
            "dictionary_splat_pattern" => {
                if let Some(ix) = named_children(c).into_iter().next() {
                    *kwarg = Some(text(&ix, src).to_string());
                }
            }
            "list_pattern" | "tuple_pattern" => {
                // rare Python 3 tuple params are invalid; bind names
                for x in walk_ts(c) {
                    if x.kind() == "identifier" {
                        let nm = text(&x, src).to_string();
                        if in_kwonly { kwonly.push(nm); } else { params.push(nm); }
                    }
                }
            }
            _ => {}
        }
    }
}

fn conv_class(node: Node, src: &str, decorators: Vec<Rc<PyNode>>, full_start_line: usize, full_start_byte: usize) -> Rc<PyNode> {
    let line = start_line(node);
    let eline = end_line(node);
    let name = node.child_by_field_name("name").map(|n| text(&n, src).to_string()).unwrap_or_default();
    let mut bases = Vec::new();
    if let Some(sups) = node.child_by_field_name("superclasses") {
        for c in named_children(sups) {
            if c.kind() == "keyword_argument" {
                if let Some(v) = c.child_by_field_name("value") { bases.push(conv_expr(v, src, Ctx::Load)); }
            } else if c.kind() == "list_splat" || c.kind() == "dictionary_splat" {
                if let Some(e) = named_children(c).into_iter().next() { bases.push(conv_expr(e, src, Ctx::Load)); }
            } else {
                bases.push(conv_expr(c, src, Ctx::Load));
            }
        }
    }
    let body = body_of(node, src);
    mk(PyKind::ClassDef {
        name, decorators, bases, body,
        full_start_line: full_start_line.min(line), full_start_byte,
    }, line, eline, node.start_byte(), node.end_byte())
}

fn conv_expr_list(node: Node, src: &str) -> Rc<PyNode> {
    if node.kind() == "expression_list" || node.kind() == "pattern_list" {
        let elts: Vec<Rc<PyNode>> = named_children(node).iter().map(|n| conv_expr(*n, src, Ctx::Load)).collect();
        let l = start_line(node);
        mk(PyKind::Tuple { elts }, l, end_line(node), node.start_byte(), node.end_byte())
    } else {
        conv_expr(node, src, Ctx::Load)
    }
}

fn conv_target(node: Node, src: &str) -> Rc<PyNode> {
    let line = start_line(node);
    let eline = end_line(node);
    let sb = node.start_byte();
    let eb = node.end_byte();
    match node.kind() {
        "identifier" | "keyword_identifier" => mk(PyKind::Name { id: text(&node, src).to_string(), ctx: Ctx::Store }, line, eline, sb, eb),
        "attribute" => {
            let obj = node.child_by_field_name("object").or_else(|| node.child_by_field_name("value"))
                .or_else(|| named_children(node).first().copied());
            let attr = node.child_by_field_name("attribute").map(|n| text(&n, src).to_string())
                .or_else(|| named_children(node).last().map(|n| text(n, src).to_string())).unwrap_or_default();
            let val = obj.map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Name { id: String::new(), ctx: Ctx::Load }, line, eline, sb, eb));
            mk(PyKind::Attribute { value: val, attr }, line, eline, sb, eb)
        }
        "subscript" => conv_subscript(node, src),
        "pattern_list" | "expression_list" | "tuple_pattern" | "list_pattern" | "list" | "tuple" => {
            let elts: Vec<Rc<PyNode>> = named_children(node).iter().filter(|n| {
                !matches!(n.kind(), "list_splat_pattern" | "list_splat" | "dictionary_splat_pattern") && n.kind() != ","
            }).map(|n| conv_target(*n, src)).collect();
            let mut all = elts;
            for n in named_children(node) {
                if matches!(n.kind(), "list_splat_pattern" | "list_splat") {
                    if let Some(inner) = named_children(n).into_iter().next() {
                        all.push(mk(PyKind::Starred { value: conv_target(inner, src) }, start_line(n), end_line(n), n.start_byte(), n.end_byte()));
                    }
                }
            }
            match node.kind() {
                "list_pattern" | "list" => mk(PyKind::List { elts: all }, line, eline, sb, eb),
                _ => mk(PyKind::Tuple { elts: all }, line, eline, sb, eb),
            }
        }
        "list_splat_pattern" | "list_splat" | "parenthesized_list_splat" => {
            if let Some(inner) = named_children(node).into_iter().next() {
                mk(PyKind::Starred { value: conv_target(inner, src) }, line, eline, sb, eb)
            } else { mk(PyKind::Starred { value: mk(PyKind::Name { id: String::new(), ctx: Ctx::Store }, line, eline, sb, eb) }, line, eline, sb, eb) }
        }
        "as_pattern" | "as_pattern_target" => {
            let kids = named_children(node);
            if let Some(last) = kids.last() { conv_target(*last, src) }
            else { mk(PyKind::Name { id: String::new(), ctx: Ctx::Store }, line, eline, sb, eb) }
        }
        "parenthesized_expression" => {
            if let Some(inner) = named_children(node).into_iter().next() { conv_target(inner, src) }
            else { mk(PyKind::Name { id: String::new(), ctx: Ctx::Store }, line, eline, sb, eb) }
        }
        "typed_parameter" | "default_parameter" | "typed_default_parameter" => {
            if let Some(n) = node.child_by_field_name("name") { conv_target(n, src) }
            else { mk(PyKind::Name { id: String::new(), ctx: Ctx::Store }, line, eline, sb, eb) }
        }
        _ => conv_expr(node, src, Ctx::Store),
    }
}

fn op_from_source(s: &str) -> CmpOp {
    match s.split_whitespace().collect::<Vec<_>>().join(" ").as_str() {
        "<" => CmpOp::Lt,
        "<=" => CmpOp::LtE,
        ">" => CmpOp::Gt,
        ">=" => CmpOp::GtE,
        "==" => CmpOp::Eq,
        "!=" | "<>" => CmpOp::NotEq,
        "in" => CmpOp::In,
        "not in" => CmpOp::NotIn,
        "is" => CmpOp::Is,
        "is not" => CmpOp::IsNot,
        _ => CmpOp::Eq,
    }
}

pub fn conv_expr(node: Node, src: &str, ctx: Ctx) -> Rc<PyNode> {
    let line = start_line(node);
    let eline = end_line(node);
    let sb = node.start_byte();
    let eb = node.end_byte();
    match node.kind() {
        "identifier" | "keyword_identifier" => mk(PyKind::Name { id: text(&node, src).to_string(), ctx }, line, eline, sb, eb),
        "integer" => {
            let raw = text(&node, src).replace('_', "");
            let t = raw.trim_end_matches(['l', 'L', 'j', 'J']);
            let val = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                i64::from_str_radix(h, 16).unwrap_or(0)
            } else if let Some(o) = t.strip_prefix("0o").or_else(|| t.strip_prefix("0O")) {
                i64::from_str_radix(o, 8).unwrap_or(0)
            } else if let Some(b) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
                i64::from_str_radix(b, 2).unwrap_or(0)
            } else {
                t.parse::<i64>().unwrap_or_else(|_| t.parse::<f64>().unwrap_or(0.0) as i64)
            };
            mk(PyKind::Constant { value: Const::Int(val) }, line, eline, sb, eb)
        }
        "float" => {
            let raw = text(&node, src).replace('_', "");
            let t = raw.trim_end_matches(['j', 'J']);
            let val = t.parse::<f64>().unwrap_or(0.0);
            mk(PyKind::Constant { value: Const::Float(val) }, line, eline, sb, eb)
        }
        "true" => mk(PyKind::Constant { value: Const::Bool(true) }, line, eline, sb, eb),
        "false" => mk(PyKind::Constant { value: Const::Bool(false) }, line, eline, sb, eb),
        "none" => mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb),
        "ellipsis" => mk(PyKind::Constant { value: Const::Ellipsis }, line, eline, sb, eb),
        "string" => conv_string(node, src),
        "concatenated_string" => conv_concatenated_string(node, src),
        "parenthesized_expression" => {
            if let Some(inner) = named_children(node).into_iter().next() {
                conv_expr(inner, src, ctx)
            } else {
                mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb)
            }
        }
        "tuple" => {
            let elts: Vec<Rc<PyNode>> = named_children(node).iter().map(|c| conv_collection_elt(*c, src)).collect();
            mk(PyKind::Tuple { elts }, line, eline, sb, eb)
        }
        "list" => {
            let elts: Vec<Rc<PyNode>> = named_children(node).iter().map(|c| conv_collection_elt(*c, src)).collect();
            mk(PyKind::List { elts }, line, eline, sb, eb)
        }
        "set" => {
            let elts: Vec<Rc<PyNode>> = named_children(node).iter().map(|c| conv_collection_elt(*c, src)).collect();
            mk(PyKind::Set { elts }, line, eline, sb, eb)
        }
        "dictionary" => {
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for c in named_children(node) {
                match c.kind() {
                    "pair" => {
                        let k = c.child_by_field_name("key").or_else(|| named_children(c).first().copied())
                            .map(|n| conv_expr(n, src, Ctx::Load))
                            .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
                        let v = c.child_by_field_name("value").or_else(|| named_children(c).last().copied())
                            .map(|n| conv_expr(n, src, Ctx::Load))
                            .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
                        keys.push(Some(k));
                        values.push(v);
                    }
                    "dictionary_splat" => {
                        let v = named_children(c).into_iter().next()
                            .map(|n| conv_expr(n, src, Ctx::Load))
                            .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
                        keys.push(None);
                        values.push(v);
                    }
                    _ => {}
                }
            }
            mk(PyKind::Dict { keys, values }, line, eline, sb, eb)
        }
        "call" => conv_call(node, src),
        "attribute" => {
            let obj = node.child_by_field_name("object").or_else(|| node.child_by_field_name("value"))
                .or_else(|| named_children(node).first().copied());
            let attr = node.child_by_field_name("attribute").map(|n| text(&n, src).to_string())
                .or_else(|| named_children(node).last().map(|n| text(n, src).to_string())).unwrap_or_default();
            let val = obj.map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Name { id: String::new(), ctx: Ctx::Load }, line, eline, sb, eb));
            mk(PyKind::Attribute { value: val, attr }, line, eline, sb, eb)
        }
        "subscript" => conv_subscript(node, src),
        "slice" => {
            let children = named_children(node).iter().map(|n| conv_expr(*n, src, Ctx::Load)).collect();
            mk(PyKind::Other { children }, line, eline, sb, eb)
        }
        "unary_operator" => {
            let op_text = node.child_by_field_name("operator").map(|n| text(&n, src).to_string())
                .unwrap_or_else(|| text(&node, src).chars().next().map(|c| c.to_string()).unwrap_or_default());
            let op = match op_text.as_str() {
                "-" => "USub".to_string(),
                "+" => "UAdd".to_string(),
                "~" => "Invert".to_string(),
                x => x.to_string(),
            };
            let operand_node = node.child_by_field_name("argument").or_else(|| named_children(node).last().copied());
            let operand = operand_node.map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            mk(PyKind::UnaryOp { op, operand }, line, eline, sb, eb)
        }
        "not_operator" => {
            let operand_node = node.child_by_field_name("argument").or_else(|| named_children(node).last().copied());
            let operand = operand_node.map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            mk(PyKind::UnaryOp { op: "Not".into(), operand }, line, eline, sb, eb)
        }
        "boolean_operator" => {
            let left_node = node.child_by_field_name("left").or_else(|| named_children(node).first().copied());
            let right_node = node.child_by_field_name("right").or_else(|| named_children(node).last().copied());
            let op_text = node.child_by_field_name("operator").map(|n| text(&n, src).to_string())
                .unwrap_or_else(|| {
                    if text(&node, src).contains(" and ") { "and".into() } else { "or".into() }
                });
            let op = if op_text.trim() == "and" { BoolOpKind::And } else { BoolOpKind::Or };
            let mut values: Vec<Rc<PyNode>> = Vec::new();
            if let Some(ln) = left_node {
                if ln.kind() == "boolean_operator" {
                    if let Some(lop) = ln.child_by_field_name("operator") {
                        if text(&lop, src).trim() == op_text.trim() {
                            if let PyKind::BoolOp { values: lv, .. } = conv_expr(ln, src, Ctx::Load).kind.clone() {
                                values.extend(lv);
                            } else { values.push(conv_expr(ln, src, Ctx::Load)); }
                        } else { values.push(conv_expr(ln, src, Ctx::Load)); }
                    } else { values.push(conv_expr(ln, src, Ctx::Load)); }
                } else {
                    values.push(conv_expr(ln, src, Ctx::Load));
                }
            }
            if let Some(rn) = right_node {
                if rn.kind() == "boolean_operator" {
                    if let Some(rop) = rn.child_by_field_name("operator") {
                        if text(&rop, src).trim() == op_text.trim() && left_node.map(|l| l.kind() == "parenthesized_expression") != Some(true) {
                            if let PyKind::BoolOp { values: rv, .. } = conv_expr(rn, src, Ctx::Load).kind.clone() {
                                values.extend(rv);
                            } else { values.push(conv_expr(rn, src, Ctx::Load)); }
                        } else { values.push(conv_expr(rn, src, Ctx::Load)); }
                    } else { values.push(conv_expr(rn, src, Ctx::Load)); }
                } else {
                    values.push(conv_expr(rn, src, Ctx::Load));
                }
            }
            mk(PyKind::BoolOp { op, values }, line, eline, sb, eb)
        }
        "comparison_operator" => {
            let ops_nodes: Vec<Node> = named_children(node);
            if ops_nodes.is_empty() {
                return mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb);
            }
            let left = conv_expr(ops_nodes[0], src, Ctx::Load);
            let mut ops = Vec::new();
            let mut comparators = Vec::new();
            for i in 1..ops_nodes.len() {
                let prev = ops_nodes[i - 1];
                let cur = ops_nodes[i];
                let between = &src[prev.end_byte()..cur.start_byte()];
                let opstr = between.trim();
                ops.push(op_from_source(opstr));
                comparators.push(conv_expr(cur, src, Ctx::Load));
            }
            mk(PyKind::Compare { left, ops, comparators }, line, eline, sb, eb)
        }
        "binary_operator" => {
            let left_node = node.child_by_field_name("left").or_else(|| named_children(node).first().copied());
            let right_node = node.child_by_field_name("right").or_else(|| named_children(node).last().copied());
            let op = node.child_by_field_name("operator").map(|n| text(&n, src).trim().to_string())
                .unwrap_or_else(|| {
                    // derive from between children
                    if let (Some(l), Some(r)) = (left_node, right_node) {
                        src[l.end_byte()..r.start_byte()].trim().to_string()
                    } else { String::new() }
                });
            let left = left_node.map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            let right = right_node.map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            mk(PyKind::BinOp { left, op, right }, line, eline, sb, eb)
        }
        "conditional_expression" => {
            let kids = named_children(node);
            let body = kids.first().map(|n| conv_expr(*n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            let test = kids.get(1).map(|n| conv_expr(*n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            let orelse = kids.get(2).map(|n| conv_expr(*n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            mk(PyKind::IfExp { test, body, orelse }, line, eline, sb, eb)
        }
        "lambda" | "lambda_within_for_in_clause" => {
            let mut params = Vec::new();
            let mut posonly = Vec::new();
            let mut kwonly = Vec::new();
            let mut vararg = None;
            let mut kwarg = None;
            let mut extras = Vec::new();
            if let Some(p) = node.child_by_field_name("parameters") {
                parse_params(p, src, &mut params, &mut posonly, &mut kwonly, &mut vararg, &mut kwarg, &mut extras);
            }
            let body = node.child_by_field_name("body").map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            mk(PyKind::Lambda { params, posonly, kwonly, vararg, kwarg, extras, body }, line, eline, sb, eb)
        }
        "named_expression" => {
            let name_node = node.child_by_field_name("name").or_else(|| named_children(node).first().copied());
            let value_node = node.child_by_field_name("value").or_else(|| named_children(node).last().copied());
            let target = name_node.map(|n| conv_target(n, src))
                .unwrap_or_else(|| mk(PyKind::Name { id: String::new(), ctx: Ctx::Store }, line, eline, sb, eb));
            let value = value_node.map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            mk(PyKind::NamedExpr { target, value }, line, eline, sb, eb)
        }
        "list_comprehension" | "set_comprehension" | "dictionary_comprehension" | "generator_expression" => {
            let mut children = Vec::new();
            for c in named_children(node) {
                match c.kind() {
                    "for_in_clause" => children.push(conv_for_in_clause(c, src)),
                    "if_clause" => {
                        if let Some(e) = named_children(c).into_iter().next() {
                            children.push(conv_expr(e, src, Ctx::Load));
                        }
                    }
                    "pair" => {
                        let mut k = Vec::new();
                        if let Some(n) = c.child_by_field_name("key").or_else(|| named_children(c).first().copied()) {
                            k.push(conv_expr(n, src, Ctx::Load));
                        }
                        if let Some(n) = c.child_by_field_name("value").or_else(|| named_children(c).last().copied()) {
                            k.push(conv_expr(n, src, Ctx::Load));
                        }
                        children.push(mk(PyKind::Other { children: k }, start_line(c), end_line(c), c.start_byte(), c.end_byte()));
                    }
                    _ => children.push(conv_expr(c, src, Ctx::Load)),
                }
            }
            mk(PyKind::Other { children }, line, eline, sb, eb)
        }
        "for_in_clause" => conv_for_in_clause(node, src),
        "list_splat" | "list_splat_pattern" | "parenthesized_list_splat" => {
            let inner = named_children(node).into_iter().next().map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb));
            mk(PyKind::Starred { value: inner }, line, eline, sb, eb)
        }
        "dictionary_splat" => {
            let children = named_children(node).iter().map(|n| conv_expr(*n, src, Ctx::Load)).collect();
            mk(PyKind::Other { children }, line, eline, sb, eb)
        }
        "await" | "yield" | "expression_list" | "pattern_list" | "pair" | "keyword_argument" => {
            let mut children = Vec::new();
            for c in named_children(node) {
                // keyword_argument name field should not become a Name
                if node.kind() == "keyword_argument" && Some(c.id()) == node.child_by_field_name("name").map(|n| n.id()) {
                    continue;
                }
                if c.kind() == "block" { children.extend(conv_block(c, src)); }
                else { children.push(conv_expr(c, src, Ctx::Load)); }
            }
            mk(PyKind::Other { children }, line, eline, sb, eb)
        }
        "as_pattern" | "as_pattern_target" => {
            let kids = named_children(node);
            if let Some(first) = kids.first() {
                conv_expr(*first, src, Ctx::Load)
            } else {
                mk(PyKind::Constant { value: Const::None }, line, eline, sb, eb)
            }
        }
        "interpolation" => {
            let kids = named_children(node);
            let mut children = Vec::new();
            for c in kids {
                if c.kind() == "format_specifier" {
                    for ic in walk_ts(c) {
                        if ic.kind() == "interpolation" {
                            if let Some(e) = named_children(ic).into_iter().next() {
                                children.push(conv_expr(e, src, Ctx::Load));
                            }
                        }
                    }
                } else if c.kind() != "type_conversion" {
                    children.push(conv_expr(c, src, Ctx::Load));
                }
            }
            mk(PyKind::Other { children }, line, eline, sb, eb)
        }
        "type" => {
            let children = named_children(node).iter().map(|n| conv_expr(*n, src, Ctx::Load)).collect();
            mk(PyKind::Other { children }, line, eline, sb, eb)
        }
        _ => {
            // generic fallback: convert named children as expressions
            let mut children = Vec::new();
            for c in named_children(node) {
                if c.kind() == "block" { children.extend(conv_block(c, src)); }
                else if STATEMENT_KINDS.contains(&c.kind()) {
                    if let Some(st) = conv_stmt(c, src) { children.push(st); }
                } else { children.push(conv_expr(c, src, ctx)); }
            }
            mk(PyKind::Other { children }, line, eline, sb, eb)
        }
    }
}

fn walk_ts<'t>(node: Node<'t>) -> Vec<Node<'t>> {
    let mut out = Vec::new();
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        out.push(n);
        let mut cur = n.walk();
        for c in n.named_children(&mut cur) {
            if !is_comment_kind(c.kind()) { stack.push(c); }
        }
    }
    out
}

fn conv_for_in_clause(node: Node, src: &str) -> Rc<PyNode> {
    let line = start_line(node);
    let eline = end_line(node);
    let mut children = Vec::new();
    let left = node.child_by_field_name("left");
    let kids = named_children(node);
    if let Some(l) = left {
        children.push(conv_target(l, src));
    }
    for c in kids {
        if Some(c.id()) == left.map(|l| l.id()) { continue; }
        children.push(conv_expr(c, src, Ctx::Load));
    }
    mk(PyKind::Other { children }, line, eline, node.start_byte(), node.end_byte())
}

fn conv_collection_elt(node: Node, src: &str) -> Rc<PyNode> {
    match node.kind() {
        "list_splat" | "parenthesized_list_splat" => {
            let inner = named_children(node).into_iter().next().map(|n| conv_expr(n, src, Ctx::Load))
                .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, start_line(node), end_line(node), node.start_byte(), node.end_byte()));
            mk(PyKind::Starred { value: inner }, start_line(node), end_line(node), node.start_byte(), node.end_byte())
        }
        "keyword_argument" => conv_expr(node, src, Ctx::Load),
        _ => conv_expr(node, src, Ctx::Load),
    }
}

fn conv_call(node: Node, src: &str) -> Rc<PyNode> {
    let line = start_line(node);
    let eline = end_line(node);
    let sb = node.start_byte();
    let eb = node.end_byte();
    let func_node = node.child_by_field_name("function").or_else(|| named_children(node).first().copied());
    let func = func_node.map(|n| conv_expr(n, src, Ctx::Load))
        .unwrap_or_else(|| mk(PyKind::Name { id: String::new(), ctx: Ctx::Load }, line, eline, sb, eb));
    let mut args = Vec::new();
    let mut kwargs: Vec<(Option<String>, Rc<PyNode>)> = Vec::new();
    if let Some(argnode) = node.child_by_field_name("arguments") {
        if argnode.kind() == "argument_list" {
            for c in named_children(argnode) {
                match c.kind() {
                    "keyword_argument" => {
                        let name = c.child_by_field_name("name").map(|n| text(&n, src).to_string());
                        let val_node = c.child_by_field_name("value").or_else(|| named_children(c).last().copied());
                        if let Some(v) = val_node {
                            kwargs.push((name, conv_expr(v, src, Ctx::Load)));
                        }
                    }
                    "list_splat" => {
                        let inner = named_children(c).into_iter().next().map(|n| conv_expr(n, src, Ctx::Load))
                            .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, start_line(c), end_line(c), c.start_byte(), c.end_byte()));
                        args.push(mk(PyKind::Starred { value: inner }, start_line(c), end_line(c), c.start_byte(), c.end_byte()));
                    }
                    "dictionary_splat" => {
                        let inner = named_children(c).into_iter().next().map(|n| conv_expr(n, src, Ctx::Load))
                            .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, start_line(c), end_line(c), c.start_byte(), c.end_byte()));
                        kwargs.push((None, inner));
                    }
                    "parenthesized_list_splat" => {
                        let inner = named_children(c).into_iter().next().map(|n| conv_expr(n, src, Ctx::Load))
                            .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, start_line(c), end_line(c), c.start_byte(), c.end_byte()));
                        args.push(mk(PyKind::Starred { value: inner }, start_line(c), end_line(c), c.start_byte(), c.end_byte()));
                    }
                    _ => args.push(conv_expr(c, src, Ctx::Load)),
                }
            }
        } else {
            args.push(conv_expr(argnode, src, Ctx::Load));
        }
    }
    mk(PyKind::Call { func, args, keywords: kwargs }, line, eline, sb, eb)
}

fn conv_subscript(node: Node, src: &str) -> Rc<PyNode> {
    let line = start_line(node);
    let eline = end_line(node);
    let value_node = node.child_by_field_name("value").or_else(|| named_children(node).first().copied());
    let value = value_node.map(|n| conv_expr(n, src, Ctx::Load))
        .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, line, eline, node.start_byte(), node.end_byte()));
    let mut slice = Vec::new();
    for c in named_children(node) {
        if Some(c.id()) == value_node.map(|n| n.id()) { continue; }
        slice.push(conv_expr(c, src, Ctx::Load));
    }
    mk(PyKind::Subscript { value, slice }, line, eline, node.start_byte(), node.end_byte())
}

fn strip_prefix_quotes(raw: &str) -> (String, String, char, bool) {
    // returns (prefix lowercase, content, quote_char, triple)
    let bytes = raw.as_bytes();
    let mut i = 0;
    let mut prefix = String::new();
    while i < bytes.len() && (bytes[i] as char).is_ascii_alphabetic() {
        prefix.push((bytes[i] as char).to_ascii_lowercase());
        i += 1;
    }
    if i >= bytes.len() { return (prefix, String::new(), '\'', false); }
    let quote = bytes[i] as char;
    let mut q = 1;
    if i + 2 < bytes.len() && bytes[i + 1] as char == quote && bytes[i + 2] as char == quote { q = 3; }
    let start = i + q;
    let mut end = raw.len();
    if end >= start + q && raw.as_bytes()[end - 1] as char == quote {
        // check triple
        if q == 1 || (end >= start + 3 && raw[end - 3..end] == quote.to_string().repeat(3)) {
            end -= q;
        }
    }
    let content = if start <= end && end <= raw.len() { raw[start..end].to_string() } else { String::new() };
    (prefix, content, quote, q == 3)
}

fn decode_escapes(content: &str, raw: bool) -> String {
    if raw { return content.to_string(); }
    let mut out = String::new();
    let chars: Vec<char> = content.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c != '\\' { out.push(c); i += 1; continue; }
        if i + 1 >= chars.len() { out.push('\\'); break; }
        let n = chars[i + 1];
        match n {
            '\n' => { i += 2; }
            '\r' => { if i + 2 < chars.len() && chars[i + 2] == '\n' { i += 3; } else { i += 2; } }
            '\\' => { out.push('\\'); i += 2; }
            '\'' => { out.push('\''); i += 2; }
            '"' => { out.push('"'); i += 2; }
            'a' => { out.push('\u{7}'); i += 2; }
            'b' => { out.push('\u{8}'); i += 2; }
            'f' => { out.push('\u{c}'); i += 2; }
            'n' => { out.push('\n'); i += 2; }
            'r' => { out.push('\r'); i += 2; }
            't' => { out.push('\t'); i += 2; }
            'v' => { out.push('\u{b}'); i += 2; }
            '0'..='7' => {
                let mut val = 0u32;
                let mut k = 0;
                while i + 1 + k < chars.len() && k < 3 && ('0'..='7').contains(&chars[i + 1 + k]) {
                    val = val * 8 + (chars[i + 1 + k] as u32 - '0' as u32);
                    k += 1;
                }
                if let Some(ch) = char::from_u32(val) { out.push(ch); }
                i += 1 + k;
            }
            'x' => {
                if i + 3 < chars.len() {
                    let h: String = chars[i + 2..i + 4].iter().collect();
                    if let Ok(v) = u32::from_str_radix(&h, 16) {
                        if let Some(ch) = char::from_u32(v) { out.push(ch); }
                        i += 4; continue;
                    }
                }
                out.push('\\'); out.push('x'); i += 2;
            }
            'u' => {
                if i + 5 < chars.len() {
                    let h: String = chars[i + 2..i + 6].iter().collect();
                    if let Ok(v) = u32::from_str_radix(&h, 16) {
                        if let Some(ch) = char::from_u32(v) { out.push(ch); }
                        i += 6; continue;
                    }
                }
                out.push('\\'); out.push('u'); i += 2;
            }
            'U' => {
                if i + 9 < chars.len() {
                    let h: String = chars[i + 2..i + 10].iter().collect();
                    if let Ok(v) = u32::from_str_radix(&h, 16) {
                        if let Some(ch) = char::from_u32(v) { out.push(ch); }
                        i += 10; continue;
                    }
                }
                out.push('\\'); out.push('U'); i += 2;
            }
            other => { out.push('\\'); out.push(other); i += 2; }
        }
    }
    out
}

fn decode_string_literal(raw: &str) -> (String, bool) {
    let (prefix, content, _quote, _triple) = strip_prefix_quotes(raw);
    let is_raw = prefix.contains('r');
    let is_bytes = prefix.contains('b');
    (decode_escapes(&content, is_raw), is_bytes)
}

fn conv_string(node: Node, src: &str) -> Rc<PyNode> {
    let line = start_line(node);
    let eline = end_line(node);
    let raw = text(&node, src);
    let (prefix, _, _, _) = strip_prefix_quotes(raw);
    let is_f = prefix.contains('f');
    if !is_f {
        let (val, is_bytes) = decode_string_literal(raw);
        if is_bytes {
            return mk(PyKind::Constant { value: Const::Bytes(val.into_bytes()) }, line, eline, node.start_byte(), node.end_byte());
        }
        return mk(PyKind::Constant { value: Const::Str(val) }, line, eline, node.start_byte(), node.end_byte());
    }
    let is_raw = prefix.contains('r');
    let mut values: Vec<Rc<PyNode>> = Vec::new();
    for c in all_children(node) {
        match c.kind() {
            "string_content" | "escape_interpolation" | "escape_sequence" => {
                let seg = decode_escapes(text(&c, src), is_raw).replace("{{", "{").replace("}}", "}");
                if !seg.is_empty() {
                    values.push(mk(PyKind::Constant { value: Const::Str(seg) }, start_line(c), end_line(c), c.start_byte(), c.end_byte()));
                }
            }
            "interpolation" => {
                let kids = named_children(c);
                let mut expr_node = None;
                let mut extra = Vec::new();
                for k in kids {
                    if k.kind() == "format_specifier" {
                        for ic in walk_ts(k) {
                            if ic.kind() == "interpolation" {
                                if let Some(e) = named_children(ic).into_iter().next() {
                                    extra.push(conv_expr(e, src, Ctx::Load));
                                }
                            }
                        }
                    } else if k.kind() != "type_conversion" && expr_node.is_none() {
                        expr_node = Some(k);
                    }
                }
                let val = expr_node.map(|n| conv_expr(n, src, Ctx::Load))
                    .unwrap_or_else(|| mk(PyKind::Constant { value: Const::None }, start_line(c), end_line(c), c.start_byte(), c.end_byte()));
                values.push(mk(PyKind::FormattedValue { value: val, children: extra }, start_line(c), end_line(c), c.start_byte(), c.end_byte()));
            }
            _ => {}
        }
    }
    mk(PyKind::JoinedStr { values }, line, eline, node.start_byte(), node.end_byte())
}

fn conv_concatenated_string(node: Node, src: &str) -> Rc<PyNode> {
    let kids = named_children(node);
    let mut converted: Vec<Rc<PyNode>> = kids.iter().map(|n| conv_string(*n, src)).collect();
    let all_plain_str = converted.iter().all(|n| matches!(&n.kind, PyKind::Constant { value: Const::Str(_) }));
    if all_plain_str {
        let mut joined = String::new();
        for n in &converted {
            if let PyKind::Constant { value: Const::Str(s) } = &n.kind { joined.push_str(s); }
        }
        return mk(PyKind::Constant { value: Const::Str(joined) }, start_line(node), end_line(node), node.start_byte(), node.end_byte());
    }
    let all_plain_bytes = converted.iter().all(|n| matches!(&n.kind, PyKind::Constant { value: Const::Bytes(_) }));
    if all_plain_bytes {
        let mut joined: Vec<u8> = Vec::new();
        for n in &converted {
            if let PyKind::Constant { value: Const::Bytes(s) } = &n.kind { joined.extend(s); }
        }
        return mk(PyKind::Constant { value: Const::Bytes(joined) }, start_line(node), end_line(node), node.start_byte(), node.end_byte());
    }
    let mut values: Vec<Rc<PyNode>> = Vec::new();
    for n in converted.drain(..) {
        match n.kind.clone() {
            PyKind::JoinedStr { values: vs } => values.extend(vs),
            _ => values.push(n),
        }
    }
    mk(PyKind::JoinedStr { values }, start_line(node), end_line(node), node.start_byte(), node.end_byte())
}
