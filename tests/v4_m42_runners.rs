use std::fs;
use std::path::{Path, PathBuf};
use test_audit::runners::python::{resolve_zygote_py, run_python_gate};
use test_audit::runners::rust::run_rust_gate;
use test_audit::verdict::{
    CellOutcome, ConeCompleteness, DiffSiteVerdict, InconclusiveReason, LanguageGatePlan,
    SelectedDiffSite, SiteRole,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "testaudit_m42_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[allow(clippy::too_many_arguments)]
fn site(
    site_id: u32,
    file_path: &str,
    line: usize,
    op: &str,
    before: &str,
    after: &str,
    role: SiteRole,
    survival_score: f64,
) -> SelectedDiffSite {
    SelectedDiffSite {
        site_id,
        file_path: file_path.to_string(),
        language: "rust".to_string(),
        line,
        col: 5,
        byte_span: [0, 0],
        op: op.to_string(),
        before: before.to_string(),
        after: after.to_string(),
        symbol: "sut".to_string(),
        role,
        survival_score,
    }
}

fn gate_plan(
    language: &str,
    sites: Vec<SelectedDiffSite>,
    trace_test_files: Vec<String>,
) -> LanguageGatePlan {
    LanguageGatePlan {
        language: language.to_string(),
        sites,
        trace_test_files,
        stage_a_test_files: Vec::new(),
        stage_b_test_files: Vec::new(),
        delta_s_files: Vec::new(),
        delta_test_ids: Vec::new(),
        cone: ConeCompleteness::Complete,
        gate_budget_ms: 60_000,
    }
}

fn result_for(
    output: &test_audit::verdict::LanguageGateOutput,
    site_id: u32,
) -> &test_audit::verdict::SiteGateResult {
    output
        .site_results
        .iter()
        .find(|r| r.site.site_id == site_id)
        .unwrap()
}

#[test]
fn rust_gate_temp_crate_verdicts_and_source_restore() {
    let root = temp_dir("rust_crate");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"gatecrate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_src = "pub fn is_adult(age: i32) -> bool {\n    age >= 18\n}\n\npub fn label() -> i32 {\n    0\n}\n\npub fn pick(v: &[i32]) -> i32 {\n    v[0]\n}\n\npub fn first(v: &[i32]) -> i32 {\n    if v.is_empty() {\n        return 0;\n    }\n    v[0]\n}\n\npub fn unused_site(x: i32) -> i32 {\n    x + 100\n}\n";
    let test_src = "use gatecrate::{first, is_adult, label, pick};\n\n#[test]\nfn killed_assert() {\n    assert_eq!(is_adult(18), true);\n}\n\n#[test]\nfn survived_smoke() {\n    let _ = label();\n}\n\n#[test]\nfn crash_only() {\n    assert_eq!(pick(&[7]), 7);\n}\n\n#[test]\nfn guard_unwrap() {\n    assert_eq!(first(&[]), 0);\n}\n";
    fs::write(root.join("src/lib.rs"), lib_src).unwrap();
    fs::write(root.join("tests/gate.rs"), test_src).unwrap();

    let sites = vec![
        site(
            1,
            "src/lib.rs",
            2,
            "relational-flip",
            "age >= 18",
            "age > 18",
            SiteRole::Standard,
            10.0,
        ),
        site(2, "src/lib.rs", 6, "constant-flip", "0", "1", SiteRole::Standard, 9.0),
        site(3, "src/lib.rs", 10, "constant-flip", "0", "1", SiteRole::Standard, 8.0),
        site(
            4,
            "src/lib.rs",
            14,
            "negate-condition",
            "v.is_empty()",
            "!(v.is_empty())",
            SiteRole::DefensiveGuard,
            7.0,
        ),
        site(5, "src/lib.rs", 21, "constant-flip", "100", "101", SiteRole::Standard, 6.0),
    ];
    let plan = gate_plan("rust", sites, vec!["tests/gate.rs".to_string()]);
    let output = run_rust_gate(&root, &plan);

    let killed = result_for(&output, 1);
    assert!(matches!(
        &killed.verdict,
        DiffSiteVerdict::Killed { killer_test, .. } if killer_test == "killed_assert"
    ));

    let survived = result_for(&output, 2);
    assert_eq!(
        survived.verdict,
        DiffSiteVerdict::PseudoTestedSurvived {
            reached_count: 1,
            probes_run: 1,
        }
    );

    let crash_only = result_for(&output, 3);
    assert_eq!(
        crash_only.verdict,
        DiffSiteVerdict::PseudoTestedCrashOnly {
            reached_count: 1,
            crashing_test: "crash_only".to_string(),
        }
    );

    let guard = result_for(&output, 4);
    assert!(matches!(&guard.verdict, DiffSiteVerdict::Killed { .. }));
    assert!(guard.probes.iter().any(|p| matches!(
        p.outcome,
        CellOutcome::AssertKill {
            via_guard_fallthrough: true
        }
    )));

    let uncovered = result_for(&output, 5);
    assert_eq!(uncovered.verdict, DiffSiteVerdict::UncoveredInScopedSuite);
    assert!(uncovered.probes.is_empty());

    assert_eq!(fs::read_to_string(root.join("src/lib.rs")).unwrap(), lib_src);
    assert_eq!(
        fs::read_to_string(root.join("tests/gate.rs")).unwrap(),
        test_src
    );
}

#[test]
fn python_gate_temp_project_verdicts_and_missing_runtime() {
    let root = temp_dir("python_proj");
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::write(
        root.join("calc.py"),
        "def is_adult(age):\n    return age >= 18\n\ndef label(x):\n    return 0\n",
    )
    .unwrap();
    fs::write(
        root.join("tests/test_calc.py"),
        "from calc import is_adult, label\n\ndef test_adult():\n    assert is_adult(18) is True\n\ndef test_label():\n    assert label(1) in (0, 1)\n",
    )
    .unwrap();
    let mut sites = vec![
        site(
            1,
            "calc.py",
            2,
            "relational-flip",
            "age >= 18",
            "age > 18",
            SiteRole::Standard,
            1.0,
        ),
        site(2, "calc.py", 5, "constant-flip", "0", "1", SiteRole::Standard, 0.5),
    ];
    for s in &mut sites {
        s.language = "python".to_string();
    }
    let plan = gate_plan("python", sites, vec!["tests/test_calc.py".to_string()]);
    assert!(resolve_zygote_py(&root).is_file());
    let output = run_python_gate(&root, &plan, None);
    assert!(matches!(
        &result_for(&output, 1).verdict,
        DiffSiteVerdict::Killed { killer_test, .. } if killer_test.ends_with("test_adult")
    ));
    assert_eq!(
        result_for(&output, 2).verdict,
        DiffSiteVerdict::PseudoTestedSurvived {
            reached_count: 1,
            probes_run: 1,
        }
    );
    assert!(!output.test_traces.is_empty());
    assert!(output.diagnostics.iter().any(|d| d == "Threads=1"));

    let missing = run_python_gate(&root, &plan, Some(Path::new("definitely-not-a-python")));
    assert!(missing.site_results.iter().all(|r| matches!(
        &r.verdict,
        DiffSiteVerdict::VerificationInconclusive {
            reason: InconclusiveReason::MissingRuntimeEnv
        }
    )));
}
