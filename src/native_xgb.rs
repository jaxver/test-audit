#![warn(clippy::all)]
//! Pure-Rust Tier-1 scorer for the v2.1 direct_xgb bundle (36 v21_clean features).

use crate::dump::DumpRecord;
use crate::model::ModelFinding;
use crate::pyast::{self, BoolOpKind, CmpOp, PyKind, PyNode};
use crate::pyparse;
use crate::rules::ToolError;
use regex::Regex;
use serde::{Deserialize, Deserializer};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

pub const V21_CLEAN_FEATURE_NAMES: [&str; 36] = [
    "base_assertions", "base_mock_setups", "base_mock_verifies", "base_cannot_fail",
    "or_assert_strong", "or_assert_weak", "or_assert_value", "or_raises",
    "or_raises_unchecked", "or_always_true", "or_try_swallow", "or_strong_ratio",
    "or_weak_ratio", "or_raises_ratio", "or_sut_calls_unasserted_ratio", "or_n_stmts",
    "al_has_helpers", "al_has_sut_code", "al_sut_symbol_ratio", "al_mock_targets_sut",
    "al_mock_targets_ratio", "al_assert_mentions_sut", "al_assert_mentions_ratio",
    "al_ident_jaccard", "al_ident_overlap", "taint_mock_passthrough_count",
    "taint_mock_passthrough_ratio", "taint_untouched_literal_count", "taint_sut_ret_value_count",
    "taint_sut_ret_smoke_count", "taint_mock_targets_resolved_sut",
    "taint_mock_verify_only_oracle", "taint_sut_return_arity_vs_asserted",
    "clean_ret_value_per_sut_branch", "clean_asserts_per_sut_line", "clean_test_to_sut_ratio",
];

#[derive(Debug, Deserialize)]
pub struct NativeBundle {
    pub schema_version: u32,
    pub feature_names: Vec<String>,
    pub calibrators: Vec<NativeCalibrator>,
    #[serde(default, deserialize_with = "de_opt_tau")]
    pub tau_block: Option<f64>,
    #[serde(default, deserialize_with = "de_opt_tau")]
    pub tau_audit: Option<f64>,
    #[serde(default)]
    pub tau_by_language: HashMap<String, LangThresholds>,
    pub models: Vec<NativeModelTreeSet>,
}

#[derive(Debug, Deserialize)]
pub struct NativeCalibrator {
    pub kind: String,
    pub coef: f64,
    pub intercept: f64,
}

#[derive(Debug, Default, Deserialize)]
pub struct LangThresholds {
    #[serde(default, deserialize_with = "de_opt_tau")]
    pub tau_block: Option<f64>,
    #[serde(default, deserialize_with = "de_opt_tau")]
    pub tau_audit: Option<f64>,
}

#[derive(Debug, Deserialize)]
pub struct NativeModelTreeSet {
    pub base_score: f64,
    pub trees: Vec<CompactTree>,
}

#[derive(Debug, Deserialize)]
pub struct CompactTree {
    pub left_children: Vec<i32>,
    pub right_children: Vec<i32>,
    pub split_indices: Vec<i32>,
    pub split_conditions: Vec<f64>,
    pub default_left: Vec<i32>,
}

fn de_opt_tau<'de, D>(d: D) -> Result<Option<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    let v = Option::<serde_json::Value>::deserialize(d)?;
    Ok(match v {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Number(n)) => n.as_f64(),
        Some(serde_json::Value::Object(m)) => m.get("threshold").and_then(|x| x.as_f64()),
        _ => None,
    })
}

pub struct NativeModel {
    bundle: NativeBundle,
    feature_map: Vec<usize>,
    base_margins: Vec<f64>,
}

impl NativeModel {
    pub fn from_path(path: &Path) -> Result<Self, ToolError> {
        if !path.is_file() {
            return Err(ToolError(format!("model bundle not found: {}", path.display())));
        }
        let text = fs::read_to_string(path)
            .map_err(|e| ToolError(format!("model bundle read failed: {}", e)))?;
        let bundle: NativeBundle = serde_json::from_str(&text)
            .map_err(|e| ToolError(format!("model bundle parse failed: {}", e)))?;
        Self::from_bundle(bundle)
    }

    fn from_bundle(bundle: NativeBundle) -> Result<Self, ToolError> {
        if bundle.schema_version != 2 {
            return Err(ToolError(format!("unsupported model bundle schema_version: {}", bundle.schema_version)));
        }
        if bundle.feature_names.len() != 36 {
            return Err(ToolError(format!("model bundle must name 36 features, got {}", bundle.feature_names.len())));
        }
        let mut feature_map = Vec::with_capacity(36);
        for name in &bundle.feature_names {
            match V21_CLEAN_FEATURE_NAMES.iter().position(|n| n == name) {
                Some(i) => feature_map.push(i),
                None => return Err(ToolError(format!("unknown model feature: {}", name))),
            }
        }
        for c in &bundle.calibrators {
            if c.kind != "platt" {
                return Err(ToolError(format!("unsupported calibrator kind: {}", c.kind)));
            }
        }
        if bundle.models.is_empty() || bundle.models.len() != bundle.calibrators.len() {
            return Err(ToolError(format!(
                "model bundle models ({}) and calibrators ({}) must be non-empty and equal",
                bundle.models.len(), bundle.calibrators.len()
            )));
        }
        let mut base_margins = Vec::with_capacity(bundle.models.len());
        for m in &bundle.models {
            let bs = m.base_score;
            if !(bs > 0.0 && bs < 1.0) {
                return Err(ToolError(format!("invalid base_score: {}", bs)));
            }
            base_margins.push((bs / (1.0 - bs)).ln());
        }
        Ok(Self { bundle, feature_map, base_margins })
    }

    fn margin(&self, model_idx: usize, x: &[f32]) -> f64 {
        let m = &self.bundle.models[model_idx];
        let mut sum = self.base_margins[model_idx];
        for t in &m.trees {
            let mut node = 0usize;
            while t.left_children[node] != -1 {
                let feat = t.split_indices[node] as usize;
                let val = x[feat];
                // XGBoost compares float32 feature values against float32 split thresholds.
                let go_left = if val.is_nan() {
                    t.default_left[node] != 0
                } else {
                    val < t.split_conditions[node] as f32
                };
                node = if go_left { t.left_children[node] as usize } else { t.right_children[node] as usize };
            }
            sum += t.split_conditions[node];
        }
        sum
    }

    pub fn score_record(&self, rec: &DumpRecord) -> f64 {
        let feats = extract_v21_clean_features(rec);
        let mut x = [0f32; 36];
        for (i, &src_idx) in self.feature_map.iter().enumerate() {
            x[i] = feats[src_idx];
        }
        let mut total = 0.0f64;
        for (k, cal) in self.bundle.calibrators.iter().enumerate() {
            let margin = self.margin(k, &x);
            let p = 1.0 / (1.0 + (-(cal.coef * margin + cal.intercept)).exp());
            total += p;
        }
        total / self.bundle.calibrators.len() as f64
    }

    pub fn tier_for(&self, language: &str, p: f64) -> &'static str {
        let (tau_block, tau_audit) = match self.bundle.tau_by_language.get(language) {
            Some(lt) => (lt.tau_block.or(self.bundle.tau_block), lt.tau_audit.or(self.bundle.tau_audit)),
            None => (self.bundle.tau_block, self.bundle.tau_audit),
        };
        if let Some(tb) = tau_block {
            if p >= tb { return "block"; }
        }
        if let Some(ta) = tau_audit {
            if p >= ta { return "audit"; }
        }
        "ok"
    }

    pub fn evaluate(&self, records: &[DumpRecord]) -> Vec<ModelFinding> {
        records.iter().map(|rec| {
            let p = self.score_record(rec);
            let tier = self.tier_for(&rec.language, p);
            ModelFinding {
                file_path: rec.file_path.clone(),
                test_id: rec.test_id.clone(),
                defect_probability: p,
                category: "model-audit".to_string(),
                tier: tier.to_string(),
            }
        }).collect()
    }
}

// ---------------------------------------------------------------------------
// 36-feature extractor (parity with ml/serve_endpoint.py::v2_feature_dict)
// ---------------------------------------------------------------------------

thread_local! {
    static RE_CACHE: RefCell<HashMap<String, Regex>> = RefCell::new(HashMap::new());
}

fn cached_re(p: &str) -> Regex {
    RE_CACHE.with(|cell| {
        let mut map = cell.borrow_mut();
        if let Some(r) = map.get(p) {
            return r.clone();
        }
        let r = Regex::new(p).unwrap_or_else(|e| panic!("bad regex {}: {}", p, e));
        map.insert(p.to_string(), r.clone());
        r
    })
}

fn re_count(p: &str, text: &str) -> usize {
    cached_re(p).find_iter(text).count()
}

fn py_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('\\');
            out.push(ch);
        }
    }
    out
}

fn sym_alt(syms: &[String]) -> Option<String> {
    if syms.is_empty() {
        None
    } else {
        Some(syms.iter().map(|s| py_escape(s)).collect::<Vec<_>>().join("|"))
    }
}

const KEYWORDS: &str = concat!(
    "def class return if else elif for while in and or not is None True False import from as with try except ",
    "finally raise pass break continue lambda yield global nonlocal assert del async await self cls this var let const ",
    "function new public private protected static void async await string number boolean true false null undefined ",
    "expect it test describe function return from import export type interface enum struct impl fn pub mut use mod crate ",
    "Self Option Some Result Ok Err unwrap expect assert_eq assert_ne matches"
);

fn idents(text: &str) -> HashSet<String> {
    let kw: HashSet<&str> = KEYWORDS.split_whitespace().collect();
    let mut out = HashSet::new();
    for m in cached_re(r"[A-Za-z_][A-Za-z0-9_]{2,}").find_iter(text) {
        let tok = m.as_str().to_lowercase();
        if !kw.contains(tok.as_str()) {
            out.insert(tok);
        }
    }
    out
}

fn sut_symbols(rec: &DumpRecord) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in &rec.resolved_sut {
        let sym = s.symbol.rsplit('.').next().unwrap_or("").to_string();
        if !sym.is_empty() && !out.contains(&sym) {
            out.push(sym);
        }
    }
    out
}

fn sut_modules(rec: &DumpRecord) -> HashSet<String> {
    let ext_re = cached_re(r"\.(py|cs|ts|tsx|js|jsx|rs)$");
    let mut mods: HashSet<String> = HashSet::new();
    for s in &rec.resolved_sut {
        let p = s.path.as_str();
        let stem = ext_re.replace(p, "").into_owned();
        mods.insert(stem.replace('/', "."));
        mods.insert(stem.clone());
        if let Some(last) = stem.split('/').next_back() {
            mods.insert(last.to_string());
        }
    }
    mods.retain(|m| !m.is_empty());
    mods
}

const WEAK_TS: [&str; 7] = [
    "toBeTruthy", "toBeFalsy", "toBeDefined", "toBeUndefined", "toBeNull", "toBeInstanceOf", "toHaveBeenCalled",
];
const STRONG_TS: [&str; 18] = [
    "toBe", "toEqual", "toStrictEqual", "toContain", "toMatch", "toThrow", "toHaveLength", "toHaveProperty",
    "toBeCloseTo", "toMatchSnapshot", "toMatchInlineSnapshot", "toHaveBeenCalledWith", "toBeGreaterThan",
    "toBeLessThan", "toHaveBeenLastCalledWith", "toHaveBeenNthCalledWith", "rejects", "resolves",
];
const STRONG_CS: [&str; 22] = [
    "Assert.Equal", "Assert.NotEqual", "Assert.StrictEqual", "Assert.Equivalent", "Assert.Contains",
    "Assert.Matches", "Assert.Throws", "Assert.ThrowsAsync", "Assert.Empty", "Assert.NotEmpty", "Assert.Count",
    "Assert.InRange", "Assert.Single", ".Should().Be", ".Should().Equal", ".Should().Contain", ".Should().Match",
    ".Should().Throw", ".Should().HaveCount", ".Should().BeEquivalentTo", ".Should().BeTrue", ".Should().BeFalse",
];
const WEAK_CS: [&str; 7] = [
    "Assert.True", "Assert.False", "Assert.NotNull", "Assert.Null", "Assert.IsType", "Assert.IsAssignableFrom",
    "Assert.ObjectHasProperty",
];

#[derive(Default)]
struct RawCounts {
    asserts: f64,
    assert_strong: f64,
    assert_weak: f64,
    assert_value: f64,
    raises: f64,
    raises_unchecked: f64,
    always_true: f64,
    try_swallow: f64,
    sut_calls: f64,
    sut_calls_unasserted: f64,
    n_stmts: f64,
    assert_mentions_sut: f64,
    mock_targets_sut: f64,
}

fn csharp_features(test: &str, syms: &[String]) -> RawCounts {
    let mut f = RawCounts { asserts: re_count(r"\bAssert\.\w+|\.Should\(\)", test) as f64, ..Default::default() };
    for m in STRONG_CS { f.assert_strong += test.matches(m).count() as f64; }
    for m in WEAK_CS { f.assert_weak += test.matches(m).count() as f64; }
    f.asserts = f.asserts.max(f.assert_strong + f.assert_weak);
    f.assert_value = f.assert_strong;
    f.raises = re_count(r"Assert\.Throws(Async)?\b|\.Should\(\)\.Throw", test) as f64;
    let checked = re_count(r"WithMessage|ParamName|Message", test) as f64;
    f.raises_unchecked = (f.raises - checked).max(0.0);
    f.try_swallow = re_count(r"catch\s*(\([^)]*\))?\s*\{\s*\}", test) as f64;
    if let Some(alt) = sym_alt(syms) {
        let sym_re = format!(r"\b({})\b", alt);
        let re = cached_re(&sym_re);
        for l in test.lines() {
            if (l.contains("Assert.") || l.contains(".Should()")) && re.is_match(l) {
                f.assert_mentions_sut += 1.0;
            }
        }
        f.mock_targets_sut = re_count(&format!(r"(?:Mock|Substitute\.For|new Mock)<\s*({})\s*>", alt), test) as f64;
        f.sut_calls = re_count(&format!(r"\b({})\s*[.(]", alt), test) as f64;
    }
    f.n_stmts = test.matches(';').count() as f64;
    f.always_true = re_count(r"Assert\.True\(\s*true\s*\)", test) as f64;
    f.sut_calls_unasserted = (f.sut_calls - f.assert_mentions_sut).max(0.0);
    f
}

fn typescript_features(test: &str, syms: &[String], mods: &HashSet<String>) -> RawCounts {
    let mut f = RawCounts::default();
    for m in STRONG_TS { f.assert_strong += re_count(&format!(r"\.{}\b", m), test) as f64; }
    for m in WEAK_TS { f.assert_weak += re_count(&format!(r"\.{}\b", m), test) as f64; }
    f.assert_strong += re_count(r"\bassert\.(?:equal|strictEqual|deepEqual|deepStrictEqual|ok|throws|match)\b", test) as f64;
    let expect_assert = re_count(r"\bexpect\s*\(|\bassert\b", test) as f64;
    f.asserts = expect_assert.max(f.assert_strong + f.assert_weak);
    f.assert_value = f.assert_strong;
    f.raises = re_count(r"\.toThrow(Error)?\b", test) as f64;
    f.raises_unchecked = re_count(r"\.toThrow(Error)?\s*\(\s*\)", test) as f64;
    f.try_swallow = re_count(r"catch\s*(\([^)]*\))?\s*\{\s*\}", test) as f64;
    if let Some(alt) = sym_alt(syms) {
        let sym_re = cached_re(&format!(r"\b({})\b", alt));
        for l in test.lines() {
            if (l.contains("expect(") || l.contains("assert")) && sym_re.is_match(l) {
                f.assert_mentions_sut += 1.0;
            }
        }
        f.sut_calls = re_count(&format!(r"\b({})\s*\(", alt), test) as f64;
    }
    let mut targets: Vec<String> = Vec::new();
    for cap in cached_re(r#"(?:vi|jest)\.(?:mock|spyOn)\(\s*['"]([^'"]+)['"]"#).captures_iter(test) {
        if let Some(m) = cap.get(1) { targets.push(m.as_str().to_string()); }
    }
    for cap in cached_re(r#"(?:vi|jest)\.spyOn\(\s*\w+\s*,\s*['"](\w+)['"]"#).captures_iter(test) {
        if let Some(m) = cap.get(1) { targets.push(m.as_str().to_string()); }
    }
    for t in &targets {
        let mod_hit = mods.iter().any(|m| !m.is_empty() && (t.contains(m) || m.contains(t)));
        if mod_hit || syms.contains(t) {
            f.mock_targets_sut += 1.0;
        }
    }
    f.n_stmts = (test.matches(';').count() + re_count(r"\bexpect\s*\(", test)) as f64;
    f.always_true = re_count(r"expect\(\s*true\s*\)\.toBe\(\s*true\s*\)", test) as f64;
    f.sut_calls_unasserted = (f.sut_calls - f.assert_mentions_sut).max(0.0);
    f
}

fn rust_features(test: &str, syms: &[String]) -> RawCounts {
    let mut f = RawCounts::default();
    f.assert_strong = (re_count(r"\bassert_eq!|\bassert_ne!", test)
        + re_count(r"\bassert!\s*\([^)]*(?:==|!=|contains\(|matches!\()", test)) as f64;
    f.assert_weak = (re_count(r"\bassert!\s*\([^)]*\.(?:is_ok|is_err|is_some|is_none|is_empty)\(", test)
        + re_count(r"\.(?:unwrap|expect)\(", test)
        + re_count(r"\bassert!\s*\(\s*\w+\s*\)", test)) as f64;
    f.asserts = (re_count(r"\bassert(?:_eq|_ne)?!", test) as f64).max(f.assert_strong + f.assert_weak);
    f.assert_value = f.assert_strong;
    f.raises = re_count(r"#\[should_panic", test) as f64;
    f.raises_unchecked = f.raises;
    f.try_swallow = test.matches("catch_unwind").count() as f64;
    if let Some(alt) = sym_alt(syms) {
        let sym_re = cached_re(&format!(r"\b({})\b", alt));
        for l in test.lines() {
            if l.contains("assert") && sym_re.is_match(l) {
                f.assert_mentions_sut += 1.0;
            }
        }
        f.sut_calls = re_count(&format!(r"\b({})\s*\(", alt), test) as f64;
    }
    f.mock_targets_sut = 0.0;
    f.n_stmts = (test.matches(';').count() + re_count(r"(?m);\s*$|^\s*assert", test)) as f64;
    f.always_true = re_count(r"assert!\s*\(\s*true\s*\)", test) as f64;
    f.sut_calls_unasserted = (f.sut_calls - f.assert_mentions_sut).max(0.0);
    f
}

fn is_comment_kind(k: &str) -> bool {
    k == "comment" || k == "line_continuation"
}

fn named_children_no_comments<'t>(n: tree_sitter::Node<'t>) -> Vec<tree_sitter::Node<'t>> {
    let mut cur = n.walk();
    n.named_children(&mut cur).filter(|c| !is_comment_kind(c.kind())).collect()
}

fn count_python_stmts(root: tree_sitter::Node) -> usize {
    let mut count = 0usize;
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        match n.kind() {
            "expression_statement" => {
                let kids = named_children_no_comments(n);
                count += kids.len().max(1);
            }
            "function_definition" | "class_definition" | "return_statement" | "delete_statement"
            | "type_alias_statement" | "for_statement" | "while_statement" | "if_statement"
            | "elif_clause" | "with_statement" | "match_statement" | "raise_statement"
            | "try_statement" | "assert_statement" | "import_statement" | "import_from_statement"
            | "future_import_statement" | "global_statement" | "nonlocal_statement"
            | "pass_statement" | "break_statement" | "continue_statement" => {
                count += 1;
            }
            _ => {}
        }
        let mut cur = n.walk();
        for c in n.children(&mut cur) {
            stack.push(c);
        }
    }
    count
}

fn count_python_try_swallow(root: tree_sitter::Node) -> usize {
    let mut count = 0usize;
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n.kind() == "try_statement" {
            let mut handlers: Vec<tree_sitter::Node> = Vec::new();
            let mut is_star = false;
            let mut cur = n.walk();
            for c in n.named_children(&mut cur) {
                match c.kind() {
                    "except_clause" => handlers.push(c),
                    "except_group_clause" => is_star = true,
                    _ => {}
                }
            }
            if !is_star && !handlers.is_empty() {
                let mut ok = true;
                for h in handlers {
                    let kids = named_children_no_comments(h);
                    let body = kids.into_iter().find(|c| c.kind() == "block");
                    let Some(body) = body else { ok = false; break; };
                    let stmts = named_children_no_comments(body);
                    if stmts.is_empty() { continue; }
                    for s in stmts {
                        if !matches!(s.kind(), "pass_statement" | "return_statement" | "continue_statement" | "break_statement") {
                            ok = false;
                        }
                    }
                }
                if ok { count += 1; }
            }
        }
        let mut cur = n.walk();
        for c in n.children(&mut cur) {
            stack.push(c);
        }
    }
    count
}

fn parse_python_source(test: &str) -> Option<(String, tree_sitter::Tree)> {
    if let Some(t) = pyparse::parse_python_tree(test) {
        if !t.root_node().has_error() {
            return Some((test.to_string(), t));
        }
    }
    let dedented: String = test.split('\n')
        .map(|l| if let Some(rest) = l.strip_prefix("    ") { rest } else { l })
        .collect::<Vec<_>>()
        .join("\n");
    if let Some(t) = pyparse::parse_python_tree(&dedented) {
        if !t.root_node().has_error() {
            return Some((dedented, t));
        }
    }
    None
}

fn python_features(test: &str, syms: &[String], mods: &HashSet<String>) -> Option<RawCounts> {
    let (src, tree) = parse_python_source(test)?;
    let root = tree.root_node();
    let ast = pyparse::ast_from_tree(root, &src)?;
    let sym_re = sym_alt(syms).map(|alt| cached_re(&format!(r"\b({})\b", alt)));

    let mut f = RawCounts {
        n_stmts: count_python_stmts(root) as f64,
        try_swallow: count_python_try_swallow(root) as f64,
        ..Default::default()
    };

    let all = pyast::walk_bfs(&ast);
    let mut by_id: HashMap<usize, &PyNode> = HashMap::with_capacity(all.len());
    for n in &all {
        by_id.insert(pyast::node_id(n), *n);
    }
    let mut parents: HashMap<usize, usize> = HashMap::with_capacity(all.len());
    for n in &all {
        let pid = pyast::node_id(n);
        for c in n.children() {
            parents.insert(pyast::node_id(c), pid);
        }
    }

    for node in &all {
        match &node.kind {
            PyKind::Assert { test: expr, .. } => {
                f.asserts += 1.0;
                let truthy_const = matches!(&expr.kind, PyKind::Constant { value } if value.truthy());
                let or_truthy = matches!(
                    &expr.kind,
                    PyKind::BoolOp { op: BoolOpKind::Or, values }
                        if values.iter().any(|v| matches!(&v.kind, PyKind::Constant { value } if value.truthy()))
                );
                if truthy_const || or_truthy { f.always_true += 1.0; }
                let subtree = pyast::walk_bfs(expr);
                let compares: Vec<&&PyNode> = subtree.iter().filter(|n| matches!(n.kind, PyKind::Compare { .. })).collect();
                let mut self_cmp = false;
                for c in &compares {
                    if let PyKind::Compare { left, comparators, .. } = &c.kind {
                        if comparators.len() == 1 && pyast::dump_eq(left, &comparators[0]) {
                            self_cmp = true;
                        }
                    }
                }
                if self_cmp { f.always_true += 1.0; }
                let has_call = subtree.iter().any(|n| matches!(n.kind, PyKind::Call { .. }));
                if !compares.is_empty() && has_call && !self_cmp {
                    f.assert_value += 1.0;
                }
                let mut is_weak = compares.is_empty()
                    || matches!(expr.kind, PyKind::Name { .. } | PyKind::Attribute { .. } | PyKind::Call { .. } | PyKind::Subscript { .. });
                for c in &compares {
                    if let PyKind::Compare { ops, comparators, .. } = &c.kind {
                        if !ops.is_empty()
                            && ops.iter().all(|o| matches!(o, CmpOp::Is | CmpOp::IsNot))
                            && comparators.iter().any(|x| pyast::const_is_none(x))
                        {
                            is_weak = true;
                        }
                    }
                }
                if matches!(&expr.kind, PyKind::UnaryOp { op, operand } if op == "Not" && matches!(operand.kind, PyKind::Call { .. })) {
                    is_weak = true;
                }
                let is_const = matches!(expr.kind, PyKind::Constant { .. });
                if is_weak && !self_cmp && !is_const {
                    f.assert_weak += 1.0;
                } else if !self_cmp {
                    f.assert_strong += 1.0;
                }
                if let Some(re) = &sym_re {
                    let text = &src[node.start_byte..node.end_byte];
                    if re.is_match(text) { f.assert_mentions_sut += 1.0; }
                }
            }
            PyKind::With { is_async, .. } => {
                if *is_async { continue; }
                let ctx = &src[node.start_byte..node.end_byte];
                if ctx.contains("raises") || ctx.contains("assertRaises") {
                    f.raises += 1.0;
                    if !ctx.contains("match=") && !ctx.contains("assertRaisesRegex") {
                        f.raises_unchecked += 1.0;
                    }
                }
            }
            PyKind::Call { func, .. } => {
                let name: &str = match &func.kind {
                    PyKind::Name { id, .. } => id.as_str(),
                    PyKind::Attribute { attr, .. } => attr.as_str(),
                    _ => "",
                };
                if !name.is_empty() && syms.iter().any(|s| s == name) {
                    f.sut_calls += 1.0;
                    let mut cur = parents.get(&pyast::node_id(node)).copied();
                    let mut in_assert = false;
                    while let Some(pid) = cur {
                        if let Some(p) = by_id.get(&pid) {
                            if matches!(p.kind, PyKind::Assert { .. }) {
                                in_assert = true;
                                break;
                            }
                        }
                        cur = parents.get(&pid).copied();
                    }
                    if !in_assert { f.sut_calls_unasserted += 1.0; }
                }
                if matches!(name, "patch" | "setattr" | "spy" | "object") {
                    let text = &src[node.start_byte..node.end_byte];
                    let mod_hit = mods.iter().any(|m| !m.is_empty() && text.contains(m.as_str()));
                    let sym_hit = sym_re.as_ref().map(|re| re.is_match(text)).unwrap_or(false);
                    if mod_hit || sym_hit { f.mock_targets_sut += 1.0; }
                }
            }
            _ => {}
        }
    }
    Some(f)
}

fn extract_v21_clean_features_f64(rec: &DumpRecord) -> [f64; 36] {
    let test = rec.test_code_normalized.as_str();
    let helpers = rec.inlined_helpers.join("\n");
    let text = format!("{}\n{}", test, helpers);
    let sig = &rec.static_signals;
    let syms = sut_symbols(rec);
    let mods = sut_modules(rec);
    let f = match rec.language.as_str() {
        "python" => python_features(test, &syms, &mods).unwrap_or_else(|| csharp_features(test, &syms)),
        "typescript" => typescript_features(test, &syms, &mods),
        "rust" => rust_features(test, &syms),
        _ => csharp_features(test, &syms),
    };
    let sut_code = rec.resolved_sut.iter().map(|s| s.code.as_str()).collect::<Vec<_>>().join("\n");
    let asserts = f.asserts.max(1.0);
    let hits = match sym_alt(&syms) {
        Some(alt) => re_count(&format!(r"\b({})\b", alt), &text) as f64,
        None => 0.0,
    };
    let ti = idents(&text);
    let si = idents(&sut_code);
    let shared = ti.intersection(&si).count() as f64;
    let union = (ti.len() + si.len()) as f64 - shared;
    let taint = &rec.taint_signals;
    let sut_lines = sut_code.lines().filter(|l| !l.trim().is_empty()).count() as f64;
    let helper_text = rec.inlined_helpers.join("\n");
    let test_text = if helper_text.is_empty() {
        test.to_string()
    } else {
        format!("{}\n{}", test, helper_text)
    };
    let mut out = [0f64; 36];
    out[0] = (sig.assertions as f64).ln_1p();
    out[1] = (sig.mock_setups as f64).ln_1p();
    out[2] = (sig.mock_verifies as f64).ln_1p();
    out[3] = if sig.cannot_fail { 1.0 } else { 0.0 };
    out[4] = f.assert_strong.ln_1p();
    out[5] = f.assert_weak.ln_1p();
    out[6] = f.assert_value.ln_1p();
    out[7] = f.raises.ln_1p();
    out[8] = f.raises_unchecked.ln_1p();
    out[9] = f.always_true.ln_1p();
    out[10] = f.try_swallow.ln_1p();
    out[11] = f.assert_strong / asserts;
    out[12] = f.assert_weak / asserts;
    out[13] = f.raises / asserts;
    out[14] = f.sut_calls_unasserted / f.sut_calls.max(1.0);
    out[15] = f.n_stmts.ln_1p();
    out[16] = if helpers.is_empty() { 0.0 } else { 1.0 };
    out[17] = if sut_code.is_empty() { 0.0 } else { 1.0 };
    out[18] = hits / asserts;
    out[19] = f.mock_targets_sut.ln_1p();
    out[20] = f.mock_targets_sut / (sig.mock_setups as f64).max(1.0);
    out[21] = f.assert_mentions_sut.ln_1p();
    out[22] = f.assert_mentions_sut / asserts;
    out[23] = shared / union.max(1.0);
    out[24] = shared / (ti.len() as f64).max(1.0);
    out[25] = (taint.mock_passthrough_assert_count as f64).ln_1p();
    out[26] = taint.mock_passthrough_ratio;
    out[27] = (taint.untouched_literal_assert_count as f64).ln_1p();
    out[28] = (taint.sut_ret_value_assert_count as f64).ln_1p();
    out[29] = (taint.sut_ret_smoke_assert_count as f64).ln_1p();
    out[30] = if taint.mock_targets_resolved_sut { 1.0 } else { 0.0 };
    out[31] = if taint.mock_verify_only_oracle { 1.0 } else { 0.0 };
    out[32] = taint.sut_return_arity_vs_asserted;
    out[33] = (taint.sut_ret_value_assert_count as f64) / (taint.sut_branch_count as f64).max(1.0);
    out[34] = (sig.assertions as f64) / sut_lines.max(1.0);
    out[35] = (test_text.chars().count() as f64) / (sut_code.chars().count() as f64).max(1.0);
    out
}

pub fn extract_v21_clean_features(rec: &DumpRecord) -> [f32; 36] {
    let raw = extract_v21_clean_features_f64(rec);
    let mut out = [0f32; 36];
    for (i, v) in raw.iter().enumerate() {
        out[i] = *v as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn rejects_unknown_feature_names() {
        let bundle = NativeBundle {
            schema_version: 2,
            feature_names: vec!["nope".to_string(); 36],
            calibrators: vec![NativeCalibrator { kind: "platt".into(), coef: 1.0, intercept: 0.0 }],
            tau_block: None,
            tau_audit: None,
            tau_by_language: HashMap::new(),
            models: vec![NativeModelTreeSet { base_score: 0.5, trees: vec![] }],
        };
        assert!(NativeModel::from_bundle(bundle).is_err());
    }

    #[test]
    #[ignore]
    fn parity_from_env() {
        let bundle = std::env::var("TEST_NATIVE_BUNDLE").expect("TEST_NATIVE_BUNDLE");
        let input = std::env::var("TEST_PARITY_INPUT").expect("TEST_PARITY_INPUT");
        let model = NativeModel::from_path(Path::new(&bundle)).expect("load bundle");
        let text = fs::read_to_string(&input).expect("read input");
        let recs: Vec<DumpRecord> = text.lines().filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("DumpRecord line")).collect();
        for (i, rec) in recs.iter().enumerate() {
            let p = model.score_record(rec);
            let tier = model.tier_for(&rec.language, p);
            println!("SCORE {{\"i\":{},\"score\":{:.12},\"tier\":\"{}\"}}", i, p, tier);
        }
        if let Ok(bench) = std::env::var("TEST_PARITY_BENCH") {
            let n: usize = bench.parse().unwrap_or(500);
            let t0 = Instant::now();
            let mut acc = 0.0f64;
            for k in 0..n {
                acc += model.score_record(&recs[k % recs.len()]);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("BENCH {{\"n\":{},\"ms\":{:.3},\"tests_per_s\":{:.1},\"acc\":{:.6}}}",
                n, ms, n as f64 / (ms / 1000.0), acc);
        }
    }

    #[test]
    #[ignore]
    fn features_from_env() {
        let input = std::env::var("TEST_PARITY_INPUT").expect("TEST_PARITY_INPUT");
        let text = fs::read_to_string(&input).expect("read input");
        let recs: Vec<DumpRecord> = text.lines().filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("DumpRecord line")).collect();
        for (i, rec) in recs.iter().enumerate() {
            let f = extract_v21_clean_features_f64(rec);
            let parts: Vec<String> = f.iter().map(|v| format!("{}", v)).collect();
            println!("FEATURES {{\"i\":{},\"f\":[{}]}}", i, parts.join(","));
        }
    }
}
