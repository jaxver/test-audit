#![warn(clippy::all)]

mod csharp;
mod python;
mod rust;
mod typescript;

use crate::discover::discover_all_files;
use crate::rules::ToolError;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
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

pub(super) fn collect_node_ranges(root: Node, kind: &str) -> Vec<(usize, usize)> {
    collect_node_ranges_multi(root, &[kind])
}

pub(super) fn collect_node_ranges_multi(root: Node, kinds: &[&str]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if kinds.contains(&n.kind()) {
            out.push((n.start_byte(), n.end_byte()));
        }
        let mut cur = n.walk();
        for c in n.children(&mut cur) {
            stack.push(c);
        }
    }
    out.sort();
    out
}

pub(super) fn named_noncomment<'t>(n: Node<'t>) -> Vec<Node<'t>> {
    let mut out = Vec::new();
    let mut cur = n.walk();
    for c in n.named_children(&mut cur) {
        if !matches!(c.kind(), "comment" | "line_comment" | "block_comment" | "line_continuation") {
            out.push(c);
        }
    }
    out
}

pub(super) fn slice_without(
    source: &str,
    start: usize,
    end: usize,
    ranges: &[(usize, usize)],
) -> String {
    let mut rs: Vec<(usize, usize)> = ranges
        .iter()
        .filter_map(|(a, b)| {
            let s = (*a).max(start);
            let e = (*b).min(end);
            if e > s {
                Some((s, e))
            } else {
                None
            }
        })
        .collect();
    rs.sort();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in rs {
        if let Some(last) = merged.last_mut() {
            if a <= last.1 {
                last.1 = last.1.max(b);
                continue;
            }
        }
        merged.push((a, b));
    }
    let mut out = String::new();
    let mut pos = start;
    for (a, b) in merged {
        if a > pos {
            out.push_str(&source[pos..a]);
        }
        pos = b.max(pos);
    }
    if pos < end {
        out.push_str(&source[pos..end]);
    }
    out
}

pub(super) fn walk_tree_nodes<'a>(root: Node<'a>) -> Vec<Node<'a>> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        out.push(n);
        let mut cur = n.walk();
        let children: Vec<Node> = n.children(&mut cur).collect();
        for c in children.into_iter().rev() {
            stack.push(c);
        }
    }
    out
}

pub(super) fn node_text<'a>(n: &Node, src: &'a str) -> &'a str {
    &src[n.byte_range()]
}

pub(super) fn line_span(n: Node) -> [usize; 2] {
    let start = n.start_position().row + 1;
    let end_pos = n.end_position();
    let end = if end_pos.column == 0 && end_pos.row > n.start_position().row {
        end_pos.row
    } else {
        end_pos.row + 1
    };
    [start, end.max(start)]
}

pub(super) fn is_skipped_build_dir(path: &str, skip: &[&str]) -> bool {
    path.split('/').any(|seg| skip.contains(&seg))
}

pub(super) fn read_utf8_strip_bom(root: &Path, rel: &str) -> Result<String, ToolError> {
    let full = root.join(rel);
    let bytes = fs::read(&full).map_err(|e| ToolError(format!("{rel}: {e}")))?;
    let text_owned = String::from_utf8_lossy(&bytes).into_owned();
    Ok(text_owned
        .strip_prefix('\u{feff}')
        .unwrap_or(&text_owned)
        .to_string())
}

pub(super) fn replace_ident(src: &str, ident: &str, repl: &str) -> String {
    if ident.is_empty() {
        return src.to_string();
    }
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = src[pos..].find(ident) {
        let start = pos + rel;
        let end = start + ident.len();
        let before_ok = start == 0 || !is_word(bytes[start - 1]);
        let after_ok = end == bytes.len() || !is_word(bytes[end]);
        out.push_str(&src[pos..start]);
        if before_ok && after_ok {
            out.push_str(repl);
        } else {
            out.push_str(ident);
        }
        pos = end;
    }
    out.push_str(&src[pos..]);
    out
}

pub(super) fn sut_fields(
    resolved: &[SutEntry],
    counts: &HashMap<(String, String), usize>,
    module_id: &str,
    module_resolved: bool,
) -> (Option<String>, Option<[usize; 2]>) {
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
        if replace {
            best = Some((e, c));
        }
    }
    let span = best.map(|(e, _)| e.line_span);
    (file, span)
}

pub(super) fn module_fields(resolved: &[SutEntry], file_path: &str) -> (Vec<String>, String, bool) {
    if resolved.is_empty() {
        return (vec![file_path.to_string()], file_path.to_string(), false);
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut ids: Vec<String> = Vec::new();
    for e in resolved {
        *counts.entry(e.path.clone()).or_insert(0) += 1;
        if !ids.contains(&e.path) {
            ids.push(e.path.clone());
        }
    }
    ids.sort();
    let mut best = ids[0].clone();
    let mut best_n = *counts.get(&best).unwrap_or(&0);
    for p in ids.iter().skip(1) {
        let n = *counts.get(p).unwrap_or(&0);
        if n > best_n || (n == best_n && p < &best) {
            best = p.clone();
            best_n = n;
        }
    }
    (ids, best, true)
}

pub fn build_records(root: &Path, repo_id: &str) -> Result<Vec<DumpRecord>, ToolError> {
    let all_files = discover_all_files(root)?;
    let mut records = Vec::new();
    records.extend(python::collect_records(root, repo_id, &all_files)?);
    records.extend(csharp::collect_records(root, repo_id, &all_files)?);
    records.extend(rust::collect_records(root, repo_id, &all_files)?);
    records.extend(typescript::collect_records(root, repo_id, &all_files)?);
    records.sort_by(|a, b| {
        (a.file_path.as_str(), a.span[0], a.test_id.as_str()).cmp(&(
            b.file_path.as_str(),
            b.span[0],
            b.test_id.as_str(),
        ))
    });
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

    #[test]
    fn dump_pairs_rust_unit_and_integration_tests() {
        let root = temp_repo("rs-dump");
        write_file(
            &root,
            "src/calc.rs",
            "pub struct Calc {\n    pub base: i32,\n}\nimpl Calc {\n    pub fn new(base: i32) -> Self { Self { base } }\n    // add comment\n    pub fn add(&self, x: i32) -> i32 { self.base + x }\n}\npub fn double(x: i32) -> i32 { x * 2 }\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n    fn assert_eq_val(got: i32, want: i32) {\n        // helper comment\n        assert_eq!(got, want);\n    }\n    /// doc comment\n    #[test]\n    fn adds_correctly() {\n        let c = Calc::new(10);\n        assert_eq_val(c.add(5), 15);\n        assert_eq!(double(3), 6);\n    }\n    #[tokio::test]\n    async fn trivial_true() {\n        assert!(true);\n    }\n}\n",
        );
        write_file(
            &root,
            "tests/integration.rs",
            "use mycrate::calc::double;\n#[test]\nfn integrates_double() {\n    assert_eq!(double(4), 8);\n}\n",
        );
        let records = build_records(&root, "rs-repo").unwrap();
        let unit = records
            .iter()
            .find(|r| r.test_id == "tests::adds_correctly")
            .expect("rust unit record");
        assert_eq!(unit.language, "rust");
        assert_eq!(unit.test_selector, "calc::tests::adds_correctly");
        assert!(unit.test_code_normalized.contains("fn test_fn()"));
        assert!(!unit.test_code_normalized.contains("adds_correctly"));
        assert!(!unit.test_code_normalized.contains("doc comment"));
        assert!(unit.inlined_helpers.iter().any(|h| h.contains("assert_eq_val") && !h.contains("helper comment")));
        assert!(unit.resolved_sut.iter().any(|s| s.path == "src/calc.rs" && s.symbol == "Calc.add"));
        assert!(unit.resolved_sut.iter().any(|s| s.path == "src/calc.rs" && s.symbol == "double"));
        assert!(unit.module_resolved);
        assert_eq!(unit.module_id, "src/calc.rs");
        assert_eq!(unit.sut_file_path.as_deref(), Some("src/calc.rs"));
        assert!(unit.static_signals.assertions >= 1);

        let trivial = records
            .iter()
            .find(|r| r.test_id == "tests::trivial_true")
            .expect("trivial rust test");
        assert!(trivial.static_signals.cannot_fail);

        let integ = records
            .iter()
            .find(|r| r.test_id == "integrates_double")
            .expect("integration record");
        assert_eq!(integ.test_selector, "integration::integrates_double");
        assert!(integ.resolved_sut.iter().any(|s| s.path == "src/calc.rs" && s.symbol == "double"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn dump_pairs_typescript_and_tsx_vitest_with_mocks() {
        let root = temp_repo("ts-dump");
        write_file(
            &root,
            "src/math.ts",
            "export class Adder {\n  // method comment\n  add(a: number, b: number): number { return a + b; }\n}\nexport function mul(a: number, b: number): number {\n  return a * b;\n}\n",
        );
        write_file(
            &root,
            "src/Widget.tsx",
            "export function Widget(props: { label: string }) {\n  return <div>{props.label}</div>;\n}\n",
        );
        write_file(
            &root,
            "src/__tests__/math.test.ts",
            "import { describe, it, expect, vi } from 'vitest';\nimport { Adder, mul } from '../math';\n// top mock comment\nvi.mock('../telemetry', () => ({ track: vi.fn() }));\n\ndescribe('math suite', () => {\n  it('computes sum and product correctly', () => {\n    // inline comment\n    const a = new Adder();\n    expect(a.add(2, 3)).toBe(5);\n    expect(mul(2, 4)).toBe(8);\n  });\n  it('always passes tautology', () => {\n    expect(true).toBe(true);\n  });\n});\n",
        );
        write_file(
            &root,
            "src/__tests__/Widget.spec.tsx",
            "import { describe, it, expect } from 'vitest';\nimport { Widget } from '../Widget';\ndescribe('Widget', () => {\n  it('renders label', () => {\n    const el = <Widget label=\"ok\" />;\n    expect(el).toBeTruthy();\n  });\n});\n",
        );
        let records = build_records(&root, "ts-repo").unwrap();
        let rec = records
            .iter()
            .find(|r| r.test_id == "math suite > computes sum and product correctly")
            .expect("ts record");
        assert_eq!(rec.language, "typescript");
        assert_eq!(rec.test_selector, "src/__tests__/math.test.ts::math suite > computes sum and product correctly");
        assert!(rec.test_code_normalized.contains("\"test_fn\""));
        assert!(!rec.test_code_normalized.contains("computes sum and product correctly"));
        assert!(!rec.test_code_normalized.contains("inline comment"));
        assert!(rec.inlined_helpers.iter().any(|h| h.contains("vi.mock(") && !h.contains("top mock comment")));
        assert!(rec.resolved_sut.iter().any(|s| s.path == "src/math.ts" && s.symbol == "Adder.add"));
        assert!(rec.resolved_sut.iter().any(|s| s.path == "src/math.ts" && s.symbol == "mul"));
        assert!(rec.module_resolved);
        assert_eq!(rec.sut_file_path.as_deref(), Some("src/math.ts"));
        assert!(rec.sut_line_span.is_some());
        assert!(rec.static_signals.assertions >= 2);
        assert!(rec.static_signals.mock_setups >= 1);

        let taut = records
            .iter()
            .find(|r| r.test_id == "math suite > always passes tautology")
            .expect("tautology record");
        assert!(taut.static_signals.cannot_fail);

        let tsx = records
            .iter()
            .find(|r| r.test_id == "Widget > renders label")
            .expect("tsx record");
        assert_eq!(tsx.language, "typescript");
        assert!(tsx.resolved_sut.iter().any(|s| s.path == "src/Widget.tsx" && s.symbol == "Widget"));
        let _ = fs::remove_dir_all(&root);
    }
}
