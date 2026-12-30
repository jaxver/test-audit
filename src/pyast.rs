use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ctx { Load, Store, Del }

#[derive(Clone, Debug)]
pub enum Const {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Ellipsis,
}

impl Const {
    pub fn truthy(&self) -> bool {
        match self {
            Const::None => false,
            Const::Bool(b) => *b,
            Const::Int(i) => *i != 0,
            Const::Float(f) => *f != 0.0,
            Const::Str(s) => !s.is_empty(),
            Const::Bytes(b) => !b.is_empty(),
            Const::Ellipsis => true,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self { Const::Str(s) => Some(s), _ => None }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOpKind { And, Or }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp { Eq, NotEq, Lt, LtE, Gt, GtE, Is, IsNot, In, NotIn }

#[derive(Clone, Debug)]
pub struct PyNode {
    pub kind: PyKind,
    pub line: usize,
    pub end_line: usize,
    pub start_byte: usize,
    pub end_byte: usize,
}

#[derive(Clone, Debug)]
pub enum PyKind {
    Module { body: Vec<Rc<PyNode>> },
    FunctionDef {
        name: String,
        is_async: bool,
        decorators: Vec<Rc<PyNode>>,
        params: Vec<String>,
        posonly: Vec<String>,
        kwonly: Vec<String>,
        vararg: Option<String>,
        kwarg: Option<String>,
        extras: Vec<Rc<PyNode>>,
        body: Vec<Rc<PyNode>>,
        full_start_line: usize,
        full_start_byte: usize,
    },
    ClassDef {
        name: String,
        decorators: Vec<Rc<PyNode>>,
        bases: Vec<Rc<PyNode>>,
        body: Vec<Rc<PyNode>>,
        full_start_line: usize,
        full_start_byte: usize,
    },
    Import { names: Vec<(Option<String>, String)> },
    ImportFrom { module: Option<String>, level: usize, names: Vec<(String, String)> },
    Assign { targets: Vec<Rc<PyNode>>, value: Rc<PyNode> },
    AnnAssign { target: Rc<PyNode>, annotation: Option<Rc<PyNode>>, value: Option<Rc<PyNode>> },
    AugAssign { target: Rc<PyNode>, value: Rc<PyNode> },
    NamedExpr { target: Rc<PyNode>, value: Rc<PyNode> },
    With { items: Vec<(Rc<PyNode>, Option<Rc<PyNode>>)>, body: Vec<Rc<PyNode>>, is_async: bool },
    Assert { test: Rc<PyNode>, msg: Option<Rc<PyNode>> },
    Raise { exc: Option<Rc<PyNode>>, cause: Option<Rc<PyNode>> },
    Return { value: Option<Rc<PyNode>> },
    ExprStmt { value: Rc<PyNode> },
    If { test: Rc<PyNode>, body: Vec<Rc<PyNode>>, orelse: Vec<Rc<PyNode>> },
    For { target: Rc<PyNode>, iter: Rc<PyNode>, body: Vec<Rc<PyNode>>, orelse: Vec<Rc<PyNode>> },
    ExceptHandler { name: Option<String>, children: Vec<Rc<PyNode>>, body: Vec<Rc<PyNode>> },
    Try { body: Vec<Rc<PyNode>>, handlers: Vec<Rc<PyNode>>, orelse: Vec<Rc<PyNode>>, finalbody: Vec<Rc<PyNode>> },
    Delete { targets: Vec<Rc<PyNode>> },
    Call { func: Rc<PyNode>, args: Vec<Rc<PyNode>>, keywords: Vec<(Option<String>, Rc<PyNode>)> },
    Attribute { value: Rc<PyNode>, attr: String },
    Name { id: String, ctx: Ctx },
    Constant { value: Const },
    JoinedStr { values: Vec<Rc<PyNode>> },
    FormattedValue { value: Rc<PyNode>, children: Vec<Rc<PyNode>> },
    Tuple { elts: Vec<Rc<PyNode>> },
    List { elts: Vec<Rc<PyNode>> },
    Set { elts: Vec<Rc<PyNode>> },
    Dict { keys: Vec<Option<Rc<PyNode>>>, values: Vec<Rc<PyNode>> },
    BinOp { left: Rc<PyNode>, op: String, right: Rc<PyNode> },
    Compare { left: Rc<PyNode>, ops: Vec<CmpOp>, comparators: Vec<Rc<PyNode>> },
    BoolOp { op: BoolOpKind, values: Vec<Rc<PyNode>> },
    UnaryOp { op: String, operand: Rc<PyNode> },
    Lambda { params: Vec<String>, posonly: Vec<String>, kwonly: Vec<String>, vararg: Option<String>, kwarg: Option<String>, extras: Vec<Rc<PyNode>>, body: Rc<PyNode> },
    Subscript { value: Rc<PyNode>, slice: Vec<Rc<PyNode>> },
    IfExp { test: Rc<PyNode>, body: Rc<PyNode>, orelse: Rc<PyNode> },
    Starred { value: Rc<PyNode> },
    Other { children: Vec<Rc<PyNode>> },
}

pub fn mk(kind: PyKind, line: usize, end_line: usize, start_byte: usize, end_byte: usize) -> Rc<PyNode> {
    Rc::new(PyNode { kind, line, end_line: end_line.max(line), start_byte, end_byte })
}

pub fn node_id(n: &PyNode) -> usize { n as *const PyNode as usize }

impl PyNode {
    pub fn children(&self) -> Vec<&PyNode> {
        let mut out: Vec<&PyNode> = Vec::new();
        match &self.kind {
            PyKind::Module { body } => out.extend(body.iter().map(|x| x.as_ref())),
            PyKind::FunctionDef { extras, body, decorators, .. } => {
                out.extend(extras.iter().map(|x| x.as_ref()));
                out.extend(body.iter().map(|x| x.as_ref()));
                out.extend(decorators.iter().map(|x| x.as_ref()));
            }
            PyKind::ClassDef { bases, body, decorators, .. } => {
                out.extend(bases.iter().map(|x| x.as_ref()));
                out.extend(body.iter().map(|x| x.as_ref()));
                out.extend(decorators.iter().map(|x| x.as_ref()));
            }
            PyKind::Import { .. } | PyKind::ImportFrom { .. } => {}
            PyKind::Assign { targets, value } => {
                out.extend(targets.iter().map(|x| x.as_ref()));
                out.push(value.as_ref());
            }
            PyKind::AnnAssign { target, annotation, value } => {
                out.push(target.as_ref());
                if let Some(a) = annotation { out.push(a.as_ref()); }
                if let Some(v) = value { out.push(v.as_ref()); }
            }
            PyKind::AugAssign { target, value } => {
                out.push(target.as_ref());
                out.push(value.as_ref());
            }
            PyKind::NamedExpr { target, value } => {
                out.push(target.as_ref());
                out.push(value.as_ref());
            }
            PyKind::With { items, body, .. } => {
                for (ctx, opt) in items {
                    out.push(ctx.as_ref());
                    if let Some(o) = opt { out.push(o.as_ref()); }
                }
                out.extend(body.iter().map(|x| x.as_ref()));
            }
            PyKind::Assert { test, msg } => {
                out.push(test.as_ref());
                if let Some(m) = msg { out.push(m.as_ref()); }
            }
            PyKind::Raise { exc, cause } => {
                if let Some(e) = exc { out.push(e.as_ref()); }
                if let Some(c) = cause { out.push(c.as_ref()); }
            }
            PyKind::Return { value } => { if let Some(v) = value { out.push(v.as_ref()); } }
            PyKind::ExprStmt { value } => out.push(value.as_ref()),
            PyKind::If { test, body, orelse } => {
                out.push(test.as_ref());
                out.extend(body.iter().map(|x| x.as_ref()));
                out.extend(orelse.iter().map(|x| x.as_ref()));
            }
            PyKind::For { target, iter, body, orelse } => {
                out.push(target.as_ref());
                out.push(iter.as_ref());
                out.extend(body.iter().map(|x| x.as_ref()));
                out.extend(orelse.iter().map(|x| x.as_ref()));
            }
            PyKind::ExceptHandler { children, body, .. } => {
                out.extend(children.iter().map(|x| x.as_ref()));
                out.extend(body.iter().map(|x| x.as_ref()));
            }
            PyKind::Try { body, handlers, orelse, finalbody } => {
                out.extend(body.iter().map(|x| x.as_ref()));
                out.extend(handlers.iter().map(|x| x.as_ref()));
                out.extend(orelse.iter().map(|x| x.as_ref()));
                out.extend(finalbody.iter().map(|x| x.as_ref()));
            }
            PyKind::Delete { targets } => out.extend(targets.iter().map(|x| x.as_ref())),
            PyKind::Call { func, args, keywords } => {
                out.push(func.as_ref());
                out.extend(args.iter().map(|x| x.as_ref()));
                out.extend(keywords.iter().map(|(_, v)| v.as_ref()));
            }
            PyKind::Attribute { value, .. } => out.push(value.as_ref()),
            PyKind::Name { .. } | PyKind::Constant { .. } => {}
            PyKind::JoinedStr { values } => out.extend(values.iter().map(|x| x.as_ref())),
            PyKind::FormattedValue { value, children } => {
                out.push(value.as_ref());
                out.extend(children.iter().map(|x| x.as_ref()));
            }
            PyKind::Tuple { elts } | PyKind::List { elts } | PyKind::Set { elts } =>
                out.extend(elts.iter().map(|x| x.as_ref())),
            PyKind::Dict { keys, values } => {
                for k in keys.iter().flatten() { out.push(k.as_ref()); }
                out.extend(values.iter().map(|x| x.as_ref()));
            }
            PyKind::BinOp { left, right, .. } => {
                out.push(left.as_ref());
                out.push(right.as_ref());
            }
            PyKind::Compare { left, comparators, .. } => {
                out.push(left.as_ref());
                out.extend(comparators.iter().map(|x| x.as_ref()));
            }
            PyKind::BoolOp { values, .. } => out.extend(values.iter().map(|x| x.as_ref())),
            PyKind::UnaryOp { operand, .. } => out.push(operand.as_ref()),
            PyKind::Lambda { extras, body, .. } => {
                out.extend(extras.iter().map(|x| x.as_ref()));
                out.push(body.as_ref());
            }
            PyKind::Subscript { value, slice } => {
                out.push(value.as_ref());
                out.extend(slice.iter().map(|x| x.as_ref()));
            }
            PyKind::IfExp { test, body, orelse } => {
                out.push(test.as_ref());
                out.push(body.as_ref());
                out.push(orelse.as_ref());
            }
            PyKind::Starred { value } => out.push(value.as_ref()),
            PyKind::Other { children } => out.extend(children.iter().map(|x| x.as_ref())),
        }
        out
    }
}

pub fn walk_bfs<'a>(root: &'a PyNode) -> Vec<&'a PyNode> {
    let mut out: Vec<&'a PyNode> = Vec::new();
    let mut i = 0;
    out.push(root);
    while i < out.len() {
        let node = out[i];
        i += 1;
        out.extend(node.children());
    }
    out
}

pub fn dotted(node: &PyNode) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut cur = node;
    while let PyKind::Attribute { value, attr } = &cur.kind {
        parts.push(attr.clone());
        cur = value;
    }
    match &cur.kind {
        PyKind::Name { id, .. } => parts.push(id.clone()),
        PyKind::Call { func, .. } => parts.push(format!("{}()", dotted(func))),
        _ => return String::new(),
    }
    parts.reverse();
    parts.join(".")
}

pub fn call_name(node: &PyNode) -> String {
    if let PyKind::Call { func, .. } = &node.kind {
        match &func.kind {
            PyKind::Attribute { attr, .. } => attr.clone(),
            PyKind::Name { id, .. } => id.clone(),
            _ => String::new(),
        }
    } else { String::new() }
}

pub fn dump_string(node: &PyNode) -> String {
    let mut s = String::new();
    match &node.kind {
        PyKind::Module { body } => { s.push_str("Module("); for c in body { s.push_str(&dump_string(c)); s.push(','); } s.push(')'); }
        PyKind::FunctionDef { name, params, kwonly, .. } => s.push_str(&format!("FunctionDef({}:{:?}:{:?})", name, params, kwonly)),
        PyKind::ClassDef { name, .. } => s.push_str(&format!("ClassDef({})", name)),
        PyKind::Import { names } => s.push_str(&format!("Import({:?})", names)),
        PyKind::ImportFrom { module, level, names } => s.push_str(&format!("ImportFrom({:?},{:?},{:?})", module, level, names)),
        PyKind::Assign { targets, value } => { s.push_str("Assign("); for t in targets { s.push_str(&dump_string(t)); s.push(','); } s.push_str(&dump_string(value)); s.push(')'); }
        PyKind::AnnAssign { target, value, .. } => { s.push_str("AnnAssign("); s.push_str(&dump_string(target)); if let Some(v)=value { s.push_str(&dump_string(v)); } s.push(')'); }
        PyKind::AugAssign { target, value } => { s.push_str("AugAssign("); s.push_str(&dump_string(target)); s.push_str(&dump_string(value)); s.push(')'); }
        PyKind::NamedExpr { target, value } => { s.push_str("NamedExpr("); s.push_str(&dump_string(target)); s.push_str(&dump_string(value)); s.push(')'); }
        PyKind::With { items, body, .. } => { s.push_str("With("); for (c,o) in items { s.push_str(&dump_string(c)); if let Some(o)=o { s.push_str(&dump_string(o)); } } for b in body { s.push_str(&dump_string(b)); } s.push(')'); }
        PyKind::Assert { test, msg } => { s.push_str("Assert("); s.push_str(&dump_string(test)); if let Some(m)=msg { s.push_str(&dump_string(m)); } s.push(')'); }
        PyKind::Raise { exc, cause } => { s.push_str("Raise("); if let Some(e)=exc { s.push_str(&dump_string(e)); }
            if let Some(c)=cause { s.push_str(&dump_string(c)); } s.push(')'); }
        PyKind::Return { value } => { s.push_str("Return("); if let Some(v)=value { s.push_str(&dump_string(v)); } s.push(')'); }
        PyKind::ExprStmt { value } => { s.push_str("Expr("); s.push_str(&dump_string(value)); s.push(')'); }
        PyKind::If { test, body, orelse } => { s.push_str("If("); s.push_str(&dump_string(test)); for b in body { s.push_str(&dump_string(b)); } for b in orelse { s.push_str(&dump_string(b)); } s.push(')'); }
        PyKind::For { target, iter, body, orelse } => { s.push_str("For("); s.push_str(&dump_string(target)); s.push_str(&dump_string(iter)); for b in body { s.push_str(&dump_string(b)); } for b in orelse { s.push_str(&dump_string(b)); } s.push(')'); }
        PyKind::ExceptHandler { name, children, body } => { s.push_str(&format!("Except({:?},", name)); for c in children { s.push_str(&dump_string(c)); } for b in body { s.push_str(&dump_string(b)); } s.push(')'); }
        PyKind::Try { body, handlers, orelse, finalbody } => { s.push_str("Try("); for b in body { s.push_str(&dump_string(b)); } for h in handlers { s.push_str(&dump_string(h)); } for b in orelse { s.push_str(&dump_string(b)); } for b in finalbody { s.push_str(&dump_string(b)); } s.push(')'); }
        PyKind::Delete { targets } => { s.push_str("Delete("); for t in targets { s.push_str(&dump_string(t)); } s.push(')'); }
        PyKind::Call { func, args, keywords } => {
            s.push_str("Call("); s.push_str(&dump_string(func)); s.push('(');
            for a in args { s.push_str(&dump_string(a)); s.push(','); }
            s.push_str("|kw:");
            for (k,v) in keywords { if let Some(k)=k { s.push_str(k); s.push('='); } s.push_str(&dump_string(v)); s.push(','); }
            s.push_str("))");
        }
        PyKind::Attribute { value, attr } => { s.push_str("Attr("); s.push_str(&dump_string(value)); s.push('.'); s.push_str(attr); s.push(')'); }
        PyKind::Name { id, ctx } => s.push_str(&format!("Name({},{:?})", id, ctx)),
        PyKind::Constant { value } => match value {
            Const::None => s.push_str("Const(None)"),
            Const::Bool(b) => s.push_str(&format!("Const(Bool({}))", b)),
            Const::Int(i) => s.push_str(&format!("Const(Int({}))", i)),
            Const::Float(f) => s.push_str(&format!("Const(Float({:?}))", f)),
            Const::Str(x) => s.push_str(&format!("Const(Str({:?}))", x)),
            Const::Bytes(x) => s.push_str(&format!("Const(Bytes({:?}))", x)),
            Const::Ellipsis => s.push_str("Const(Ellipsis)"),
        },
        PyKind::JoinedStr { values } => { s.push_str("JoinedStr("); for v in values { s.push_str(&dump_string(v)); s.push(','); } s.push(')'); }
        PyKind::FormattedValue { value, children } => { s.push_str("Formatted("); s.push_str(&dump_string(value)); for c in children { s.push_str(&dump_string(c)); } s.push(')'); }
        PyKind::Tuple { elts } => { s.push_str("Tuple("); for e in elts { s.push_str(&dump_string(e)); s.push(','); } s.push(')'); }
        PyKind::List { elts } => { s.push_str("List("); for e in elts { s.push_str(&dump_string(e)); s.push(','); } s.push(')'); }
        PyKind::Set { elts } => { s.push_str("Set("); for e in elts { s.push_str(&dump_string(e)); s.push(','); } s.push(')'); }
        PyKind::Dict { keys, values } => { s.push_str("Dict("); for k in keys { if let Some(k)=k { s.push_str(&dump_string(k)); } else { s.push_str("None"); } s.push(','); } for v in values { s.push_str(&dump_string(v)); s.push(','); } s.push(')'); }
        PyKind::BinOp { left, op, right } => { s.push_str("BinOp("); s.push_str(&dump_string(left)); s.push_str(op); s.push_str(&dump_string(right)); s.push(')'); }
        PyKind::Compare { left, ops, comparators } => { s.push_str("Compare("); s.push_str(&dump_string(left)); for (o,c) in ops.iter().zip(comparators.iter()) { s.push_str(&format!("{:?}",o)); s.push_str(&dump_string(c)); } s.push(')'); }
        PyKind::BoolOp { op, values } => { s.push_str(&format!("BoolOp({:?},", op)); for v in values { s.push_str(&dump_string(v)); s.push(','); } s.push(')'); }
        PyKind::UnaryOp { op, operand } => { s.push_str("Unary("); s.push_str(op); s.push_str(&dump_string(operand)); s.push(')'); }
        PyKind::Lambda { params, kwonly, extras, body, .. } => { s.push_str(&format!("Lambda({:?},{:?},", params, kwonly)); for e in extras { s.push_str(&dump_string(e)); } s.push_str(&dump_string(body)); s.push(')'); }
        PyKind::Subscript { value, slice } => { s.push_str("Subscript("); s.push_str(&dump_string(value)); for x in slice { s.push_str(&dump_string(x)); s.push(','); } s.push(')'); }
        PyKind::IfExp { test, body, orelse } => { s.push_str("IfExp("); s.push_str(&dump_string(test)); s.push_str(&dump_string(body)); s.push_str(&dump_string(orelse)); s.push(')'); }
        PyKind::Starred { value } => { s.push_str("Starred("); s.push_str(&dump_string(value)); s.push(')'); }
        PyKind::Other { children } => { s.push_str("Other("); for c in children { s.push_str(&dump_string(c)); s.push(','); } s.push(')'); }
    }
    s
}

pub fn dump_eq(a: &PyNode, b: &PyNode) -> bool { dump_string(a) == dump_string(b) }

pub fn const_str(node: &PyNode) -> Option<&str> {
    match &node.kind { PyKind::Constant { value: Const::Str(s) } => Some(s), _ => None }
}

pub fn const_int(node: &PyNode) -> Option<i64> {
    match &node.kind { PyKind::Constant { value: Const::Int(i) } => Some(*i), _ => None }
}

pub fn const_bool(node: &PyNode) -> Option<bool> {
    match &node.kind { PyKind::Constant { value: Const::Bool(b) } => Some(*b), _ => None }
}

pub fn const_is_none(node: &PyNode) -> bool {
    matches!(&node.kind, PyKind::Constant { value: Const::None })
}

pub fn const_truthy(node: &PyNode) -> Option<bool> {
    match &node.kind { PyKind::Constant { value } => Some(value.truthy()), _ => None }
}

/// Python `value in (0, False)` for constants (0, False and 0.0 compare equal).
pub fn const_zero_or_false(node: &PyNode) -> bool {
    match &node.kind {
        PyKind::Constant { value } => match value {
            Const::Bool(b) => !*b,
            Const::Int(i) => *i == 0,
            Const::Float(f) => *f == 0.0,
            _ => false,
        },
        _ => false,
    }
}

pub fn const_none_or_false(node: &PyNode) -> bool {
    match &node.kind {
        PyKind::Constant { value } => match value {
            Const::None => true,
            Const::Bool(b) => !*b,
            Const::Int(i) => *i == 0,
            Const::Float(f) => *f == 0.0,
            _ => false,
        },
        _ => false,
    }
}

pub fn ast_unparse_basic(node: &PyNode) -> String {
    match &node.kind {
        PyKind::Constant { value } => match value {
            Const::None => "None".into(),
            Const::Bool(b) => if *b { "True".into() } else { "False".into() },
            Const::Int(i) => i.to_string(),
            Const::Float(f) => {
                if f.fract() == 0.0 && f.is_finite() { format!("{:.1}", f) } else { format!("{}", f) }
            },
            Const::Str(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
            Const::Bytes(b) => format!("b'{}'", String::from_utf8_lossy(b)),
            Const::Ellipsis => "...".into(),
        },
        PyKind::UnaryOp { op, operand } => {
            let inner = ast_unparse_basic(operand);
            if op == "USub" { format!("-{}", inner) } else if op == "UAdd" { format!("+{}", inner) } else if op == "Not" { format!("not {}", inner) } else { format!("{}{}", op, inner) }
        }
        PyKind::Name { id, .. } => id.clone(),
        _ => String::new(),
    }
}

pub fn is_literal_text(node: &PyNode) -> bool {
    matches!(&node.kind, PyKind::Constant { value: Const::Str(_) } | PyKind::JoinedStr { .. })
}

pub fn is_async_node(node: &tree_sitter::Node, src: &str) -> bool {
    let mut cur = node.walk();
    for c in node.children(&mut cur) {
        if c.kind() == "async" || slice_text(&c, src) == "async" { return true; }
    }
    false
}

pub fn slice_text<'a>(node: &tree_sitter::Node, src: &'a str) -> &'a str {
    &src[node.byte_range()]
}
