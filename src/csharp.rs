use tree_sitter::{Node, Parser, Tree};

pub fn parse_tree(src: &str) -> Option<Tree> {
    let mut parser = Parser::new();
    let lang = tree_sitter_c_sharp::LANGUAGE;
    if parser.set_language(&lang.into()).is_err() { return None; }
    parser.parse(src, None)
}

pub fn is_csharp_test_file(path: &str) -> bool {
    if !path.ends_with(".cs") || path.starts_with(".agents/skills/") {
        return false;
    }
    let parts: Vec<&str> = path.split('/').collect();
    let dirs = &parts[..parts.len().saturating_sub(1)];
    if dirs.iter().any(|p| *p == "bin" || *p == "obj") {
        return false;
    }
    dirs.iter().any(|p| *p == "tests" || *p == "Tests" || p.ends_with("Tests"))
}

pub fn walk_nodes<'a>(root: Node<'a>) -> Vec<Node<'a>> {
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

pub fn normalize_attr_name(raw: &str) -> String {
    let raw = raw.trim();
    let last = raw.split('.').next_back().unwrap_or(raw);
    let no_generic = last.split('<').next().unwrap_or(last);
    no_generic.strip_suffix("Attribute").unwrap_or(no_generic).to_string()
}

pub fn is_test_attr_name(normalized: &str) -> bool {
    let n = normalize_attr_name(normalized);
    n.ends_with("Fact") || n.ends_with("Theory") || n.ends_with("TestMethod")
        || n == "Test" || n == "TestCase" || n == "TestCaseSource"
}

pub fn method_attribute_names(method: Node, src: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut cur = method.walk();
    let mut attr_lists: Vec<Node> = Vec::new();
    for child in method.named_children(&mut cur) {
        if child.kind() == "attribute_list" {
            attr_lists.push(child);
        } else if child.kind() == "preproc_if" || child.kind() == "preproc_if_in_attribute_list" {
            for n in walk_nodes(child) {
                if n.kind() == "attribute_list" { attr_lists.push(n); }
            }
        }
    }
    for al in attr_lists {
        for n in walk_nodes(al) {
            if n.kind() == "attribute" {
                if let Some(name_node) = n.child_by_field_name("name") {
                    let raw = &src[name_node.byte_range()];
                    names.push(normalize_attr_name(raw));
                }
            }
        }
    }
    names
}

pub fn count_test_methods_in_csharp(src: &str) -> usize {
    let tree = match parse_tree(src) { Some(t) => t, None => return 0 };
    let mut count = 0usize;
    for n in walk_nodes(tree.root_node()) {
        if n.kind() == "method_declaration" && n.child_by_field_name("body").is_some() {
            if method_attribute_names(n, src).iter().any(|a| is_test_attr_name(a)) {
                count += 1;
            }
        }
    }
    count
}
