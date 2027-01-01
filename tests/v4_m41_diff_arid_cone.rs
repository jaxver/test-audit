use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use test_audit::arid::{classify_arid, classify_site_role, AridReason};
use test_audit::cone::{analyze_workspace_cone, ConeConfig};
use test_audit::diff_hunks::{
    enumerate_ast_candidates_for_file, is_test_path, language_for_path, partition_diff,
    select_diff_sites, DiffHunkSelectionConfig, DiffPartition, DiffSelectionResult,
};
use test_audit::verdict::{ConeCompleteness, SelectedDiffSite, SiteRole};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("v4_m41_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn git(dir: &Path, args: &[&str]) -> bool {
    Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn selection(prod: &[(&str, u32, u32)], tests: &[(&str, u32, u32)], delta_t: &str) -> DiffSelectionResult {
    let mut prod_hunks = BTreeMap::new();
    for (p, a, b) in prod {
        prod_hunks.insert((*p).to_string(), vec![[*a, *b]]);
    }
    let mut test_hunks = BTreeMap::new();
    for (p, a, b) in tests {
        test_hunks.insert((*p).to_string(), vec![[*a, *b]]);
    }
    DiffSelectionResult {
        partition: DiffPartition {
            prod_hunks,
            test_hunks,
            deleted_test_files: Vec::new(),
            delta_t_text: delta_t.to_string(),
        },
        selected_sites: vec![SelectedDiffSite {
            site_id: 1,
            file_path: prod[0].0.to_string(),
            language: language_for_path(prod[0].0).unwrap().to_string(),
            line: prod[0].1 as usize,
            col: 1,
            byte_span: [0, 1],
            op: "relational-flip".to_string(),
            before: "a < b".to_string(),
            after: "a <= b".to_string(),
            symbol: "calc".to_string(),
            role: SiteRole::Standard,
            survival_score: 0.5,
        }],
        arid_suppressed: 0,
        total_candidates_before_line_cap: 1,
    }
}

#[test]
fn arid_filter_and_guard_classifier() {
    assert_eq!(
        classify_arid("python", "logger.info(\"x\")", "", "", "f", ""),
        Some(AridReason::DiagnosticsOrTelemetry)
    );
    assert_eq!(
        classify_arid("csharp", "var list = new List<int>(16);", "", "", "f", ""),
        Some(AridReason::CapacityOrAllocationHint)
    );
    assert_eq!(
        classify_arid("typescript", "await work().ConfigureAwait(false);", "", "", "f", ""),
        Some(AridReason::AsyncOrFormattingPlumbing)
    );
    assert_eq!(
        classify_arid("python", "if len(x) <= 0:", "== 0", "<= 0", "f", ""),
        Some(AridReason::DefensiveTautology)
    );
    assert_eq!(
        classify_arid("rust", "let t = x.unwrap_or_else(Uuid::new_v4);", "", "", "f", ""),
        Some(AridReason::ClockOrIdFallback)
    );
    assert_eq!(
        classify_arid("csharp", "if (_cache.TryGetValue(key, out var v)) return v;", "", "", "f", ""),
        Some(AridReason::ReadThroughCache)
    );
    assert_eq!(
        classify_arid(
            "python",
            "rule_path = Path(__file__).resolve().parents[2] / '.cfg' / 'rule.json'",
            "Path(__file__).resolve().parents[2] / '.cfg' / 'rule.json'",
            "Path(__file__).resolve().parents[2] * '.cfg' / 'rule.json'",
            "f",
            ""
        ),
        Some(AridReason::PathCompositionOperator)
    );
    // Numeric division in Python is NOT suppressed as PathCompositionOperator.
    assert_eq!(
        classify_arid("python", "ratio = total / count", "total / count", "total * count", "f", ""),
        None
    );
    // Floating-point epsilon strictness flip IS suppressed; arithmetic shift is NOT.
    assert_eq!(
        classify_arid(
            "csharp",
            "return Math.Abs(x - y) <= Epsilon;",
            "Math.Abs(x - y) <= Epsilon",
            "Math.Abs(x - y) < Epsilon",
            "f",
            ""
        ),
        Some(AridReason::FloatEpsilonBoundary)
    );
    assert_eq!(
        classify_arid(
            "csharp",
            "return x < Max - 1e-6;",
            "Max - 1e-6",
            "Max + 1e-6",
            "f",
            ""
        ),
        None
    );
    assert_eq!(
        classify_arid(
            "csharp",
            "services.AddSingleton<IFoo, Foo>();",
            "",
            "",
            "Configure",
            ""
        ),
        Some(AridReason::DeclarativeWiringOrUiLayout)
    );
    // Python f-string Path composition and string concatenation `+` -> `-` are suppressed.
    assert_eq!(
        classify_arid(
            "python",
            "p = worker_directory() / f\"{module_name}.py\"",
            "worker_directory() / f\"{module_name}.py\"",
            "worker_directory() * f\"{module_name}.py\"",
            "load",
            ""
        ),
        Some(AridReason::PathCompositionOperator)
    );
    assert_eq!(
        classify_arid(
            "python",
            "text = json.dumps(payload, indent=2) + \"\\n\"",
            "json.dumps(payload, indent=2) + \"\\n\"",
            "json.dumps(payload, indent=2) - \"\\n\"",
            "write_baseline",
            ""
        ),
        Some(AridReason::StringConcatOperator)
    );
    // Numeric `+` -> `-` is NOT suppressed as StringConcatOperator.
    assert_eq!(
        classify_arid("python", "total = a + b", "a + b", "a - b", "f", ""),
        None
    );
    // Avalonia declarative property wiring and C# setter no-op guards without PropertyChanged tests.
    assert_eq!(
        classify_arid(
            "csharp",
            "public static readonly StyledProperty<double> ScaleProperty = AvaloniaProperty.Register<View, double>(nameof(Scale));",
            "",
            "",
            "",
            ""
        ),
        Some(AridReason::DeclarativeWiringOrUiLayout)
    );
    assert_eq!(
        classify_arid(
            "csharp",
            "if (EqualityComparer<int>.Default.Equals(_x, value)) return;",
            "EqualityComparer<int>.Default.Equals(_x, value)",
            "!EqualityComparer<int>.Default.Equals(_x, value)",
            "set",
            "Assert.Equal(5, vm.X);"
        ),
        Some(AridReason::DeclarativeWiringOrUiLayout)
    );
    assert_eq!(
        classify_arid(
            "csharp",
            "if (EqualityComparer<int>.Default.Equals(_x, value)) return;",
            "EqualityComparer<int>.Default.Equals(_x, value)",
            "!EqualityComparer<int>.Default.Equals(_x, value)",
            "set",
            "vm.PropertyChanged += (_, _) => raised++;"
        ),
        None
    );
    assert_eq!(classify_arid("rust", "let y = x * 2;", "", "", "f", ""), None);

    assert_eq!(
        classify_site_role("csharp", "if (value == null) return;", "", ""),
        SiteRole::DefensiveGuard
    );
    assert_eq!(
        classify_site_role("python", "if idx >= len(items):", "    raise ValueError()", ""),
        SiteRole::DefensiveGuard
    );
    assert_eq!(
        classify_site_role("typescript", "if (!input) throw new Error(\"x\");", "", ""),
        SiteRole::DefensiveGuard
    );
    assert_eq!(
        classify_site_role("rust", "let total = a + b;", "", ""),
        SiteRole::Standard
    );
}

#[test]
fn language_and_test_path_classification() {
    assert_eq!(language_for_path("a/b.py"), Some("python"));
    assert_eq!(language_for_path("A/B.cs"), Some("csharp"));
    assert_eq!(language_for_path("a/b.rs"), Some("rust"));
    assert_eq!(language_for_path("a/b.tsx"), Some("typescript"));
    assert_eq!(language_for_path("a/b.md"), None);
    assert!(is_test_path("tests/test_a.py"));
    assert!(is_test_path("pkg/tests/foo.rs"));
    assert!(is_test_path("src/App.Tests/BarTests.cs"));
    assert!(is_test_path("web/src/__tests__/x.test.tsx"));
    assert!(!is_test_path("src/app.py"));
    assert!(!is_test_path("src/lib.rs"));
}

#[test]
fn ast_candidates_cover_all_languages_and_drop_arid() {
    let py = "def calc(x):\n    if x is None:\n        return 0\n    y = x + 1\n    logging.info(\"%d\", x + 1)\n    return y\n";
    let (cands, supp) = enumerate_ast_candidates_for_file("python", "src/calc.py", py, &[[1, 10]], "");
    assert!(cands.iter().any(|c| c.op == "arith-flip"));
    assert!(cands.iter().any(|c| c.op == "return-constant"));
    assert!(supp >= 1);

    let rs = "fn calc(x: i32) -> i32 {\n    if x < 3 {\n        return x + 1;\n    }\n    x\n}\n#[cfg(test)]\nmod tests {\n    fn t() { if 1 < 2 { } }\n}\n";
    let (cands, _) = enumerate_ast_candidates_for_file("rust", "src/lib.rs", rs, &[[1, 12]], "");
    assert!(cands.iter().any(|c| c.op == "relational-flip"));
    assert!(cands.iter().all(|c| !c.line_text.contains("mod tests")));

    let cs = "public class Calc {\n  public int Run(int x) {\n    if (x == null) return 0;\n    return x + 1;\n  }\n}\n";
    let (cands, _) = enumerate_ast_candidates_for_file("csharp", "src/Calc.cs", cs, &[[1, 6]], "");
    assert!(cands.iter().any(|c| c.op == "relational-flip"));
    assert!(cands.iter().any(|c| c.role == SiteRole::DefensiveGuard));

    let ts = "export function calc(x: number) {\n  if (!x) { return 0; }\n  return x < 3 ? x + 1 : 0;\n}\n";
    let (cands, _) = enumerate_ast_candidates_for_file("typescript", "src/calc.ts", ts, &[[1, 4]], "");
    assert!(cands.iter().any(|c| c.op == "relational-flip"));
}

fn write_and_commit(root: &Path, files: &[(&str, &str)]) {
    for (rel, content) in files {
        let path = root.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, content).unwrap();
    }
    git(root, &["add", "-A"]);
    git(root, &["commit", "-qm", "update"]);
}

#[test]
fn two_pass_sha256_determinism_on_multi_language_repo() {
    let dir = temp_dir("determinism");
    assert!(git(&dir, &["init", "-q"]));
    git(&dir, &["config", "user.email", "test@example.com"]);
    git(&dir, &["config", "user.name", "Test"]);
    write_and_commit(
        &dir,
        &[
            ("src/calc.py", "def calc(x):\n    return x\n"),
            ("tests/test_calc.py", "from calc import calc\n\ndef test_calc():\n    assert calc(1) == 1\n"),
            ("src/lib.rs", "pub fn calc(x: i32) -> i32 {\n    x\n}\n"),
            ("src/Calc.cs", "public class Calc {\n  public int Run(int x) { return x; }\n}\n"),
            ("src/web.ts", "export function calc(x: number) { return x; }\n"),
        ],
    );
    write_and_commit(
        &dir,
        &[
            ("src/calc.py", "def calc(x):\n    if x < 0:\n        return 0\n    y = x + 1\n    return y\n"),
            ("tests/test_calc.py", "from calc import calc\n\ndef test_calc():\n    assert calc(-1) == 0\n    assert calc(2) == 3\n"),
            ("src/lib.rs", "pub fn calc(x: i32) -> i32 {\n    if x < 0 { return 0; }\n    x + 1\n}\n"),
            ("src/Calc.cs", "public class Calc {\n  public int Run(int x) {\n    if (x < 0) return 0;\n    return x + 1;\n  }\n}\n"),
            ("src/web.ts", "export function calc(x: number) {\n  if (x < 0) return 0;\n  return x + 1;\n}\n"),
        ],
    );

    let partition = partition_diff(&dir, "HEAD~1", false, true).unwrap();
    assert!(partition.prod_hunks.len() >= 4);
    assert!(partition.test_hunks.contains_key("tests/test_calc.py"));
    assert!(!partition.delta_t_text.is_empty());

    let ranker_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("v32_site_ranker_bundle.json");
    let cfg = DiffHunkSelectionConfig {
        max_diff_mutants: 10,
        site_ranker_path: Some(ranker_path),
        language_filter: None,
    };
    let run1 = select_diff_sites(&dir, &partition, &cfg).unwrap();
    let run2 = select_diff_sites(&dir, &partition, &cfg).unwrap();
    let json1 = serde_json::to_string(&run1.selected_sites).unwrap();
    let json2 = serde_json::to_string(&run2.selected_sites).unwrap();
    assert!(!run1.selected_sites.is_empty());
    assert_eq!(json1.as_bytes(), json2.as_bytes());
    for (i, s) in run1.selected_sites.iter().enumerate() {
        assert_eq!(s.site_id, (i + 1) as u32);
        assert!(!s.before.is_empty());
        assert_ne!(s.before, s.after);
    }
    // At most one mutant per changed (file, line).
    let mut seen = BTreeSet::new();
    for s in &run1.selected_sites {
        assert!(seen.insert((s.file_path.clone(), s.line)));
    }
    let hash = |bytes: &[u8]| -> Option<String> {
        let mut child = Command::new("sha256sum")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .ok()?;
        child.stdin.as_mut()?.write_all(bytes).ok()?;
        let out = child.wait_with_output().ok()?;
        if !out.status.success() {
            return None;
        }
        Some(String::from_utf8_lossy(&out.stdout).split_whitespace().next()?.to_string())
    };
    if let (Some(h1), Some(h2)) = (hash(json1.as_bytes()), hash(json2.as_bytes())) {
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cone_traces_siblings_and_reports_partial_on_filtering() {
    let dir = temp_dir("cone");
    let files = [
        ("src/a.rs", "use crate::b;\npub fn a() { b::b(); }\n"),
        ("src/b.rs", "pub fn b() -> i32 {\n    1 < 2 as i32\n}\npub fn brand_new_symbol() {}\n"),
        ("tests/test_b.rs", "use crate::b;\nfn t() { assert_eq!(b::b(), 1); }\n"),
        ("tests/e2e/flow_e2e.rs", "use crate::b;\nfn e2e() { assert_eq!(b::b(), 1); }\n"),
    ];
    write_and_commit(&dir, &files);
    let all_files: Vec<String> = files.iter().map(|(p, _)| (*p).to_string()).collect();
    let sel = selection(&[("src/b.rs", 1, 4)], &[("tests/test_b.rs", 1, 2)], "assert_eq!(b::b(), 1)");
    let mut delta_ids = BTreeMap::new();
    delta_ids.insert("rust".to_string(), vec!["test_b".to_string()]);
    let analysis = analyze_workspace_cone(
        &dir,
        &all_files,
        &sel,
        &delta_ids,
        &ConeConfig::default(),
    )
    .unwrap();
    assert!(analysis.trace_test_files.contains("tests/test_b.rs"));
    assert_eq!(analysis.language_plans.len(), 1);
    let plan = &analysis.language_plans[0];
    assert_eq!(plan.language, "rust");
    assert_eq!(plan.gate_budget_ms, 60_000);
    assert!(plan.delta_test_ids.contains(&"test_b".to_string()));
    assert!(matches!(
        analysis.completeness_by_language.get("rust"),
        Some(ConeCompleteness::Complete)
    ));
    assert!(analysis
        .newly_added_unreferenced_symbols
        .contains(&("src/b.rs".to_string(), "brand_new_symbol".to_string())));

    let filtered = analyze_workspace_cone(
        &dir,
        &all_files,
        &sel,
        &delta_ids,
        &ConeConfig {
            exclude_e2e: true,
            max_test_targets: 64,
            language_filter: None,
            gate_budget_ms: 5_000,
        },
    )
    .unwrap();
    assert!(matches!(
        filtered.completeness_by_language.get("rust"),
        Some(ConeCompleteness::Partial { .. })
    ));
    let _ = fs::remove_dir_all(&dir);
}
