use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use tree_sitter::{Node, Tree};

use crate::csharp::{is_csharp_test_file, method_attribute_names, parse_tree, walk_nodes};
use crate::dump::DumpRecord;
use crate::rules::Finding;

const RULE: &str = "cs-no-assert";
const HINT: &str = "nothing can fail this test; assert the outcome, or delete it";
const MAX_HELPER_DEPTH: usize = 4;

#[derive(Clone, Debug)]
struct CallRef {
    receiver: String,
    member: String,
}

#[derive(Clone, Debug)]
struct Helper {
    source: String,
    name: String,
    owner: String,
    calls: Vec<CallRef>,
    groups: Vec<CallRef>,
    direct: bool,
    asserting: bool,
    is_local: bool,
}

struct FileData {
    src: String,
    tree: Tree,
    helpers: Vec<Helper>,
}

struct Pending {
    record_index: usize,
    file: String,
    owner: String,
    calls: Vec<CallRef>,
    groups: Vec<CallRef>,
}

pub fn find_cs_no_assert(root: &Path, records: &[DumpRecord], all_files: &[String]) -> Vec<Finding> {
    let mut files: HashMap<String, FileData> = HashMap::new();
    let mut seen_paths: HashSet<String> = HashSet::new();
    for rec in records {
        if rec.language != "csharp" || !seen_paths.insert(rec.file_path.clone()) {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(root.join(&rec.file_path)) {
            let src = raw.strip_prefix('\u{feff}').unwrap_or(&raw).to_string();
            if let Some(tree) = parse_tree(&src) {
                let helpers = build_helpers(&rec.file_path, &src, tree.root_node());
                files.insert(rec.file_path.clone(), FileData { src, tree, helpers });
            }
        }
    }

    let mut pending: Vec<Pending> = Vec::new();
    for (idx, rec) in records.iter().enumerate() {
        if rec.language != "csharp" {
            continue;
        }
        if let Some(fd) = files.get(&rec.file_path) {
            evaluate_record(idx, rec, fd, &mut pending);
        } else {
            let src = format!("class _W {{\n{}\n}}\n", rec.test_code_normalized);
            if let Some(tree) = parse_tree(&src) {
                let helpers = build_helpers(&rec.file_path, &src, tree.root_node());
                let fd = FileData { src, tree, helpers };
                evaluate_record(idx, rec, &fd, &mut pending);
            }
        }
    }
    if pending.is_empty() {
        return Vec::new();
    }

    let cross = build_cross_helpers(root, all_files, &files);
    let mut out = Vec::new();
    for p in pending {
        if pending_hits_cross(&p, &cross) {
            continue;
        }
        let rec = &records[p.record_index];
        out.push(Finding {
            path: rec.file_path.clone(),
            test: rec.test_id.clone(),
            line: rec.span[0],
            rule: RULE.into(),
            hint: HINT.into(),
            category: Some("no-outcome".into()),
        });
    }
    out
}

fn evaluate_record(idx: usize, rec: &DumpRecord, fd: &FileData, pending: &mut Vec<Pending>) {
    let Some(method) = find_test_method(fd.tree.root_node(), rec, &fd.src) else {
        return;
    };
    let attrs = method_attribute_names(method, &fd.src);
    if attrs.iter().any(|a| a == "ExpectedException" || a.ends_with("ExpectedException")) {
        return;
    }
    let owner = enclosing_owner(method, &fd.src);
    let body = method.child_by_field_name("body").unwrap_or(method);
    let (calls, groups, direct) = extract_call_info(body, &fd.src, &owner);
    if direct || refs_hit_helpers(&calls, &groups, &fd.helpers) {
        return;
    }
    pending.push(Pending {
        record_index: idx,
        file: rec.file_path.clone(),
        owner,
        calls,
        groups,
    });
}

fn build_helpers(path: &str, src: &str, root: Node) -> Vec<Helper> {
    let mut helpers = collect_helpers(path, src, root);
    propagate_helpers(&mut helpers);
    helpers
}

fn collect_helpers(path: &str, src: &str, root: Node) -> Vec<Helper> {
    let mut out = Vec::new();
    for n in walk_nodes(root) {
        let (is_local, method) = match n.kind() {
            "method_declaration" => {
                let attrs = method_attribute_names(n, src);
                if attrs.iter().any(|a| crate::csharp::is_test_attr_name(a)) {
                    continue;
                }
                (false, n)
            }
            "local_function_statement" => (true, n),
            _ => continue,
        };
        let Some(name_node) = method.child_by_field_name("name") else {
            continue;
        };
        let name = node_text(name_node, src).trim().to_string();
        if name.is_empty() {
            continue;
        }
        let owner = enclosing_owner(method, src);
        let body = method.child_by_field_name("body").unwrap_or(method);
        let (calls, groups, direct) = extract_call_info(body, src, &owner);
        out.push(Helper {
            source: path.to_string(),
            name,
            owner,
            calls,
            groups,
            direct,
            asserting: direct,
            is_local,
        });
    }
    out
}

fn propagate_helpers(helpers: &mut [Helper]) {
    for _ in 0..MAX_HELPER_DEPTH {
        let prev: Vec<bool> = helpers.iter().map(|h| h.asserting).collect();
        let mut newly = Vec::new();
        for (i, h) in helpers.iter().enumerate() {
            if prev[i] {
                continue;
            }
            let hit_calls = h.calls.iter().any(|c| ref_hits_flags(c, false, helpers, &prev));
            let hit_groups = h.groups.iter().any(|g| ref_hits_flags(g, true, helpers, &prev));
            if hit_calls || hit_groups {
                newly.push(i);
            }
        }
        if newly.is_empty() {
            break;
        }
        for i in newly {
            helpers[i].asserting = true;
        }
    }
}

fn ref_hits_flags(call: &CallRef, group: bool, helpers: &[Helper], flags: &[bool]) -> bool {
    for (h, &is_asserting) in helpers.iter().zip(flags) {
        if !is_asserting || h.name != call.member {
            continue;
        }
        if group || call.receiver.is_empty() {
            return true;
        }
        if !h.owner.is_empty() && call.receiver == h.owner {
            return true;
        }
    }
    false
}

fn refs_hit_helpers(calls: &[CallRef], groups: &[CallRef], helpers: &[Helper]) -> bool {
    for c in calls {
        for h in helpers {
            if !h.asserting || h.name != c.member {
                continue;
            }
            if c.receiver.is_empty() || (!h.owner.is_empty() && c.receiver == h.owner) {
                return true;
            }
        }
    }
    groups.iter().any(|g| helpers.iter().any(|h| h.asserting && h.name == g.member))
}

fn pending_hits_cross(p: &Pending, cross: &[Helper]) -> bool {
    for c in &p.calls {
        for h in cross {
            if !h.asserting || h.source == p.file || h.name != c.member {
                continue;
            }
            if c.receiver.is_empty() || (!h.owner.is_empty() && c.receiver == h.owner) {
                return true;
            }
            if !p.owner.is_empty() && c.receiver == p.owner {
                return true;
            }
        }
    }
    p.groups.iter().any(|g| {
        cross.iter().any(|h| h.asserting && h.source != p.file && h.name == g.member)
    })
}

fn build_cross_helpers(root: &Path, all_files: &[String], files: &HashMap<String, FileData>) -> Vec<Helper> {
    let mut cross: Vec<Helper> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for path in all_files {
        if !is_csharp_test_file(path) || !seen.insert(path.as_str()) {
            continue;
        }
        if let Some(fd) = files.get(path) {
            cross.extend(fd.helpers.iter().filter(|h| !h.is_local).cloned());
        } else if let Ok(raw) = fs::read_to_string(root.join(path)) {
            let src = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
            if let Some(tree) = parse_tree(src) {
                cross.extend(
                    collect_helpers(path, src, tree.root_node())
                        .into_iter()
                        .filter(|h| !h.is_local),
                );
            }
        }
    }
    for h in &mut cross {
        h.asserting = h.direct;
    }
    propagate_helpers(&mut cross);
    cross
}

fn find_test_method<'a>(root: Node<'a>, rec: &DumpRecord, src: &str) -> Option<Node<'a>> {
    let methods: Vec<Node<'a>> = walk_nodes(root)
        .into_iter()
        .filter(|n| n.kind() == "method_declaration")
        .collect();
    if methods.is_empty() {
        return None;
    }
    if let Some(m) = methods
        .iter()
        .find(|m| m.start_position().row + 1 == rec.span[0])
    {
        return Some(*m);
    }
    let short = rec.test_id.rsplit("::").next().unwrap_or(rec.test_id.as_str());
    if let Some(m) = nearest_named(&methods, src, |name| name == short, rec.span[0]) {
        return Some(m);
    }
    if let Some(m) = nearest_named(&methods, src, |name| name == "test_fn", rec.span[0]) {
        return Some(m);
    }
    if methods.len() == 1 {
        return Some(methods[0]);
    }
    None
}

fn nearest_named<'a>(
    methods: &[Node<'a>],
    src: &str,
    matches: impl Fn(&str) -> bool,
    target_line: usize,
) -> Option<Node<'a>> {
    let mut best: Option<(usize, Node<'a>)> = None;
    for m in methods {
        let Some(name_node) = m.child_by_field_name("name") else {
            continue;
        };
        let name = node_text(name_node, src).trim();
        if !matches(name) {
            continue;
        }
        let dist = (m.start_position().row + 1).abs_diff(target_line);
        if best.as_ref().is_none_or(|(d, _)| dist < *d) {
            best = Some((dist, *m));
        }
    }
    best.map(|(_, m)| m)
}

fn enclosing_owner(node: Node, src: &str) -> String {
    let mut cur = node.parent();
    while let Some(p) = cur {
        if matches!(
            p.kind(),
            "class_declaration" | "struct_declaration" | "record_declaration" | "interface_declaration"
        ) {
            if let Some(name) = p.child_by_field_name("name") {
                return node_text(name, src).trim().to_string();
            }
        }
        cur = p.parent();
    }
    String::new()
}

fn extract_call_info(node: Node, src: &str, owner: &str) -> (Vec<CallRef>, Vec<CallRef>, bool) {
    let mut calls = Vec::new();
    let mut groups = Vec::new();
    let mut direct = false;
    for n in walk_nodes(node) {
        if n.kind() != "invocation_expression" {
            continue;
        }
        let Some(func) = n.child_by_field_name("function") else {
            continue;
        };
        if let Some((member, receiver_raw, receiver_key)) = parse_function(func, src, owner) {
            if is_direct_assertion(&member, &receiver_raw) {
                direct = true;
            }
            calls.push(CallRef {
                receiver: receiver_key,
                member,
            });
        }
        if let Some(args) = n.child_by_field_name("arguments") {
            let mut cur = args.walk();
            for arg in args.named_children(&mut cur) {
                collect_method_groups(arg, src, owner, &mut groups);
            }
        }
    }
    (calls, groups, direct)
}

fn parse_function(func: Node, src: &str, owner: &str) -> Option<(String, String, String)> {
    match func.kind() {
        "identifier" => {
            let member = node_text(func, src).trim().to_string();
            if member.is_empty() {
                None
            } else {
                Some((member, String::new(), String::new()))
            }
        }
        "generic_name" => {
            let member = strip_generic(node_text(func, src));
            if member.is_empty() {
                None
            } else {
                Some((member, String::new(), String::new()))
            }
        }
        "member_access_expression" => {
            let name = func.child_by_field_name("name")?;
            let member = strip_generic(node_text(name, src));
            if member.is_empty() {
                return None;
            }
            let expr = func.child_by_field_name("expression");
            let receiver_raw = expr.map(|e| node_text(e, src)).unwrap_or_default().to_string();
            let receiver_key = expr
                .map(|e| receiver_key(e, src, owner))
                .unwrap_or_default();
            Some((member, receiver_raw, receiver_key))
        }
        _ => None,
    }
}

fn collect_method_groups(node: Node, src: &str, owner: &str, out: &mut Vec<CallRef>) {
    if node.kind() == "argument" {
        let name_id = node.child_by_field_name("name").map(|n| n.id());
        let mut cur = node.walk();
        for ch in node.named_children(&mut cur) {
            if Some(ch.id()) == name_id {
                continue;
            }
            collect_method_groups(ch, src, owner, out);
        }
        return;
    }
    match node.kind() {
        "identifier" => out.push(CallRef {
            receiver: String::new(),
            member: node_text(node, src).trim().to_string(),
        }),
        "generic_name" => {
            let member = strip_generic(node_text(node, src));
            if !member.is_empty() {
                out.push(CallRef {
                    receiver: String::new(),
                    member,
                });
            }
        }
        "member_access_expression" => {
            let Some(name) = node.child_by_field_name("name") else {
                return;
            };
            let member = strip_generic(node_text(name, src));
            if member.is_empty() {
                return;
            }
            let receiver = node
                .child_by_field_name("expression")
                .map(|e| receiver_key(e, src, owner))
                .unwrap_or_default();
            out.push(CallRef { receiver, member });
        }
        "parenthesized_expression" => {
            let mut cur = node.walk();
            for ch in node.named_children(&mut cur) {
                collect_method_groups(ch, src, owner, out);
            }
        }
        _ => {}
    }
}

fn is_direct_assertion(member: &str, receiver_raw: &str) -> bool {
    let recv: String = receiver_raw
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    if matches!(recv.as_str(), "assert" | "collectionassert" | "stringassert" | "classicassert")
        || recv.ends_with(".assert")
        || recv.ends_with(".collectionassert")
        || recv.ends_with(".stringassert")
        || recv.ends_with(".classicassert")
    {
        return true;
    }
    if member == "Should" || recv.ends_with("fluentactions") {
        return true;
    }
    const SHOULDLY: &[&str] = &[
        "ShouldBe",
        "ShouldNotBe",
        "ShouldThrow",
        "ShouldNotThrow",
        "ShouldContain",
        "ShouldNotContain",
        "ShouldStartWith",
        "ShouldEndWith",
        "ShouldMatch",
        "ShouldSatisfyAllConditions",
        "ShouldHaveSingleItem",
        "ShouldAllBe",
    ];
    if SHOULDLY.iter().any(|p| member.starts_with(p)) {
        return true;
    }
    if matches!(
        member,
        "Received" | "ReceivedWithAnyArgs" | "DidNotReceive" | "DidNotReceiveWithAnyArgs"
    ) {
        return true;
    }
    if matches!(
        member,
        "Verify" | "VerifyAll" | "VerifyNoOtherCalls" | "VerifySet" | "VerifyGet"
    ) {
        return true;
    }
    (recv == "verifier" || recv.ends_with(".verifier")) && member.starts_with("Verify")
}

fn receiver_key(expr: Node, src: &str, owner: &str) -> String {
    match expr.kind() {
        "identifier" => node_text(expr, src).trim().to_string(),
        "generic_name" => strip_generic(node_text(expr, src)),
        "this_expression" => owner.to_string(),
        "base_expression" => String::new(),
        "member_access_expression" | "qualified_name" | "alias_qualified_name" => {
            let raw: String = node_text(expr, src)
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            let raw = raw.strip_prefix("global::").unwrap_or(&raw);
            let last = raw.rsplit('.').next().unwrap_or(raw);
            strip_generic(last)
        }
        "predefined_type" => node_text(expr, src).trim().to_string(),
        _ => "#expr".to_string(),
    }
}

fn strip_generic(raw: &str) -> String {
    raw.trim()
        .split('<')
        .next()
        .unwrap_or("")
        .trim()
        .to_string()
}

fn node_text<'a>(node: Node, src: &'a str) -> &'a str {
    &src[node.byte_range()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dump::StaticSignals;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempRepo {
        root: PathBuf,
    }

    impl TempRepo {
        fn new() -> Self {
            let id = NEXT.fetch_add(1, Ordering::SeqCst);
            let root = std::env::temp_dir().join(format!("cs-no-assert-{}-{}", std::process::id(), id));
            fs::create_dir_all(&root).unwrap();
            TempRepo { root }
        }

        fn write(&self, rel: &str, content: &str) {
            let p = self.root.join(rel);
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(p, content).unwrap();
        }
    }

    impl Drop for TempRepo {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn record(file: &str, test_id: &str, line: usize, code: &str) -> DumpRecord {
        DumpRecord {
            schema_version: 3,
            extractor_version: "3.2".into(),
            repo_id: "test".into(),
            test_id: test_id.into(),
            test_selector: test_id.into(),
            language: "csharp".into(),
            file_path: file.into(),
            span: [line, line],
            test_code_normalized: code.into(),
            inlined_helpers: Vec::new(),
            helper_line_spans: Vec::new(),
            diff_reason: None,
            resolved_sut: Vec::new(),
            resolved_sut_callees: Vec::new(),
            module_ids: Vec::new(),
            module_id: String::new(),
            module_resolved: false,
            sut_file_path: None,
            sut_line_span: None,
            static_signals: StaticSignals {
                assertions: 0,
                mock_setups: 0,
                mock_verifies: 0,
                cannot_fail: false,
                rules: Vec::new(),
            },
            taint_signals: Default::default(),
            assertion_sites: Vec::new(),
        }
    }

    fn method_line(src: &str, needle: &str) -> usize {
        let lines: Vec<&str> = src.lines().collect();
        let mut idx = lines.iter().position(|l| l.contains(needle)).unwrap();
        while idx > 0 && lines[idx - 1].trim_start().starts_with('[') {
            idx -= 1;
        }
        idx + 1
    }

    fn findings(repo: &TempRepo, recs: &[DumpRecord], all_files: &[String]) -> Vec<Finding> {
        find_cs_no_assert(&repo.root, recs, all_files)
    }

    #[test]
    fn emits_for_zero_assertion_with_early_return() {
        let repo = TempRepo::new();
        let src = r#"
using Xunit;

public class ZeroTests
{
    [Fact]
    public void DoesNothing()
    {
        var x = 1;
        if (x > 0) return;
        x++;
    }
}
"#;
        repo.write("Tests/ZeroTests.cs", src);
        let line = method_line(src, "DoesNothing");
        let recs = vec![record("Tests/ZeroTests.cs", "ZeroTests::DoesNothing", line, "")];
        let got = findings(&repo, &recs, &["Tests/ZeroTests.cs".to_string()]);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].rule, "cs-no-assert");
        assert_eq!(got[0].category.as_deref(), Some("no-outcome"));
        assert_eq!(got[0].path, "Tests/ZeroTests.cs");
        assert_eq!(got[0].test, "ZeroTests::DoesNothing");
        assert_eq!(got[0].line, line);
    }

    #[test]
    fn suppresses_throws_generic_and_does_not_match() {
        let repo = TempRepo::new();
        let src = r#"
using Xunit;

public class AssertTests
{
    [Fact]
    public void ThrowsGeneric()
    {
        Assert.Throws<InvalidOperationException>(() => new System.Uri("bad://"));
    }

    [Fact]
    public void DoesNotMatch()
    {
        Assert.DoesNotMatch("foo", "bar");
    }
}
"#;
        repo.write("Tests/AssertTests.cs", src);
        let recs = vec![
            record(
                "Tests/AssertTests.cs",
                "AssertTests::ThrowsGeneric",
                method_line(src, "ThrowsGeneric"),
                "",
            ),
            record(
                "Tests/AssertTests.cs",
                "AssertTests::DoesNotMatch",
                method_line(src, "DoesNotMatch"),
                "",
            ),
        ];
        assert!(findings(&repo, &recs, &["Tests/AssertTests.cs".to_string()]).is_empty());
    }

    #[test]
    fn suppresses_fluent_assertions() {
        let repo = TempRepo::new();
        let src = r#"
using FluentAssertions;

public class FluentTests
{
    [Fact]
    public void ShouldBe()
    {
        var value = 1;
        value.Should().Be(1);
    }

    [Fact]
    public async Task Invoking()
    {
        await FluentActions.Invoking(() => new object()).Should().ThrowAsync<System.Exception>();
    }
}
"#;
        repo.write("Tests/FluentTests.cs", src);
        let recs = vec![
            record(
                "Tests/FluentTests.cs",
                "FluentTests::ShouldBe",
                method_line(src, "ShouldBe"),
                "",
            ),
            record(
                "Tests/FluentTests.cs",
                "FluentTests::Invoking",
                method_line(src, " Invoking()"),
                "",
            ),
        ];
        assert!(findings(&repo, &recs, &["Tests/FluentTests.cs".to_string()]).is_empty());
    }

    #[test]
    fn suppresses_shouldly_nsubstitute_moq_and_expected_exception() {
        let repo = TempRepo::new();
        let src = r#"
public class LibraryIdiomTests
{
    [Fact]
    public void Shouldly()
    {
        var value = 1;
        value.ShouldBe(1);
    }

    [Fact]
    public void NSubstitute()
    {
        var mock = Make();
        mock.Received(1).Work();
    }

    [Fact]
    public void Moq()
    {
        var mock = Make();
        mock.Verify(x => x.Work());
    }

    [ExpectedException(typeof(ArgumentException))]
    public void Expected()
    {
        var x = 1;
    }
}
"#;
        repo.write("Tests/LibraryIdiomTests.cs", src);
        let recs = vec![
            record(
                "Tests/LibraryIdiomTests.cs",
                "LibraryIdiomTests::Shouldly",
                method_line(src, "Shouldly"),
                "",
            ),
            record(
                "Tests/LibraryIdiomTests.cs",
                "LibraryIdiomTests::NSubstitute",
                method_line(src, "NSubstitute"),
                "",
            ),
            record(
                "Tests/LibraryIdiomTests.cs",
                "LibraryIdiomTests::Moq",
                method_line(src, "void Moq"),
                "",
            ),
            record(
                "Tests/LibraryIdiomTests.cs",
                "LibraryIdiomTests::Expected",
                method_line(src, "void Expected"),
                "",
            ),
        ];
        assert!(findings(&repo, &recs, &["Tests/LibraryIdiomTests.cs".to_string()]).is_empty());
    }

    #[test]
    fn suppresses_two_hop_same_file_helper() {
        let repo = TempRepo::new();
        let src = r#"
public class HelperTests
{
    [Fact]
    public void UsesHelper()
    {
        var heading = "x";
        AssertHeadingFits(heading);
    }

    private void AssertHeadingFits(string heading)
    {
        AssertFits(heading);
    }

    private static void AssertFits(string heading)
    {
        Assert.True(heading.Length > 0);
    }
}
"#;
        repo.write("Tests/HelperTests.cs", src);
        let recs = vec![record(
            "Tests/HelperTests.cs",
            "HelperTests::UsesHelper",
            method_line(src, "void UsesHelper"),
            "",
        )];
        assert!(findings(&repo, &recs, &["Tests/HelperTests.cs".to_string()]).is_empty());
    }

    #[test]
    fn suppresses_generic_same_file_helper() {
        let repo = TempRepo::new();
        let src = r#"
public class GenericHelperTests
{
    [Fact]
    public void UsesGeneric()
    {
        RoundTrip<MyDto>("x");
    }

    private void RoundTrip<T>(T value)
    {
        Assert.Equal(value, value);
    }
}
"#;
        repo.write("Tests/GenericHelperTests.cs", src);
        let recs = vec![record(
            "Tests/GenericHelperTests.cs",
            "GenericHelperTests::UsesGeneric",
            method_line(src, "void UsesGeneric"),
            "",
        )];
        assert!(findings(&repo, &recs, &["Tests/GenericHelperTests.cs".to_string()]).is_empty());
    }

    #[test]
    fn suppresses_method_group_callback_helper() {
        let repo = TempRepo::new();
        let src = r#"
public class CallbackTests
{
    [Fact]
    public void UsesCallback()
    {
        WithShell(RunCheckAsync);
    }

    private static void WithShell(System.Func<System.Threading.Tasks.Task> callback)
    {
    }

    private static async System.Threading.Tasks.Task RunCheckAsync()
    {
        Assert.True(true);
    }
}
"#;
        repo.write("Tests/CallbackTests.cs", src);
        let recs = vec![record(
            "Tests/CallbackTests.cs",
            "CallbackTests::UsesCallback",
            method_line(src, "void UsesCallback"),
            "",
        )];
        assert!(findings(&repo, &recs, &["Tests/CallbackTests.cs".to_string()]).is_empty());
    }

    #[test]
    fn suppresses_cross_file_asserting_helper() {
        let repo = TempRepo::new();
        let test_src = r#"
public class CrossTests
{
    [Fact]
    public void UsesCrossHelper()
    {
        TestHelpers.AssertValid(1);
    }
}
"#;
        let helper_src = r#"
public static class TestHelpers
{
    public static void AssertValid(int value)
    {
        Assert.True(value > 0);
    }
}
"#;
        repo.write("Tests/CrossTests.cs", test_src);
        repo.write("Tests/TestHelpers.cs", helper_src);
        let recs = vec![record(
            "Tests/CrossTests.cs",
            "CrossTests::UsesCrossHelper",
            method_line(test_src, "void UsesCrossHelper"),
            "",
        )];
        let all = vec![
            "Tests/CrossTests.cs".to_string(),
            "Tests/TestHelpers.cs".to_string(),
        ];
        assert!(findings(&repo, &recs, &all).is_empty());
    }

    #[test]
    fn emits_when_cross_file_helper_has_no_assertions() {
        let repo = TempRepo::new();
        let test_src = r#"
public class ViewTests
{
    [Fact]
    public void CapturesPng()
    {
        ViewTestHost.CapturePng(1);
    }
}
"#;
        let helper_src = r#"
public static class ViewTestHost
{
    public static void CapturePng(int value)
    {
        var bytes = value + 1;
    }
}
"#;
        repo.write("Tests/ViewTests.cs", test_src);
        repo.write("Tests/ViewTestHost.cs", helper_src);
        let recs = vec![record(
            "Tests/ViewTests.cs",
            "ViewTests::CapturesPng",
            method_line(test_src, "void CapturesPng"),
            "",
        )];
        let all = vec![
            "Tests/ViewTests.cs".to_string(),
            "Tests/ViewTestHost.cs".to_string(),
        ];
        let got = findings(&repo, &recs, &all);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].rule, "cs-no-assert");
        assert_eq!(got[0].category.as_deref(), Some("no-outcome"));
    }
}
