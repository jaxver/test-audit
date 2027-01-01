use std::fs;
use std::path::PathBuf;

use test_audit::runners::csharp::{
    canary_diagnostic, canary_required, choose_test_projects, classify_canary_result,
    classify_csharp_assembly, classify_csharp_exception, run_csharp_gate, CanaryOutcome,
    CsharpAssemblyKind,
};
use test_audit::runners::ts::{map_ts_exception, run_ts_gate};
use test_audit::verdict::{
    classify_delta_test, classify_raw_outcome, CellOutcome, ConeCompleteness, DeltaTestVerdict,
    DiffSiteVerdict, LanguageGatePlan, RawProbeOutcome, SelectedDiffSite, SiteRole,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "testaudit_m43_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn site(
    id: u32,
    file: &str,
    before: &str,
    after: &str,
    symbol: &str,
    role: SiteRole,
    source: &str,
) -> SelectedDiffSite {
    let pos = source.find(before).unwrap_or(0);
    SelectedDiffSite {
        site_id: id,
        file_path: file.to_string(),
        language: "csharp".to_string(),
        line: 1,
        col: pos + 1,
        byte_span: [pos, pos + before.len()],
        op: "replace".to_string(),
        before: before.to_string(),
        after: after.to_string(),
        symbol: symbol.to_string(),
        role,
        survival_score: 1.0,
    }
}

#[test]
fn classify_csharp_assembly_marks_stateful_and_ui_and_unit_projects() {
    assert_eq!(
        classify_csharp_assembly(
            r#"<Project><PackageReference Include="Avalonia.Desktop" /></Project>"#,
            &["public class T { }"]
        ),
        CsharpAssemblyKind::StatefulOrUi
    );
    assert_eq!(
        classify_csharp_assembly("<Project><UseWPF>true</UseWPF></Project>", &[]),
        CsharpAssemblyKind::StatefulOrUi
    );
    assert_eq!(
        classify_csharp_assembly("<Project><Reference Include=\"System.Windows\" /></Project>", &[]),
        CsharpAssemblyKind::StatefulOrUi
    );
    assert_eq!(
        classify_csharp_assembly(
            "<Project><OutputType>Exe</OutputType></Project>",
            &["public class T : IClassFixture<Db> { }"]
        ),
        CsharpAssemblyKind::StatefulOrUi
    );
    assert_eq!(
        classify_csharp_assembly(
            "<Project></Project>",
            &["public class T : ICollectionFixture<Db> { }"]
        ),
        CsharpAssemblyKind::StatefulOrUi
    );
    assert_eq!(
        classify_csharp_assembly(
            "<Project></Project>",
            &["[CollectionDefinition(\"db\")] public class C { }"]
        ),
        CsharpAssemblyKind::StatefulOrUi
    );
    assert_eq!(
        classify_csharp_assembly(
            "<Project></Project>",
            &["public class T { static int _counter; void Run() { _counter++; } }"]
        ),
        CsharpAssemblyKind::StatefulOrUi
    );
    assert_eq!(
        classify_csharp_assembly(
            "<Project><OutputType>Exe</OutputType></Project>",
            &["public class T { public void Run() { Assert.Equal(1, 1); } }"]
        ),
        CsharpAssemblyKind::StatelessUnit
    );
}

#[test]
fn classify_csharp_exception_attribution_and_guard_fallthrough() {
    assert_eq!(
        classify_csharp_exception(None, false),
        RawProbeOutcome::Passed
    );
    assert_eq!(
        classify_csharp_exception(Some("Xunit.Sdk.TrueException"), false),
        RawProbeOutcome::AssertionFailure
    );
    assert_eq!(
        classify_csharp_exception(Some("NUnit.Framework.AssertionException"), false),
        RawProbeOutcome::AssertionFailure
    );
    assert_eq!(
        classify_csharp_exception(Some("AssertFailedException"), false),
        RawProbeOutcome::AssertionFailure
    );
    assert_eq!(
        classify_csharp_exception(Some("FluentAssertions.Execution.AssertionFailedException"), false),
        RawProbeOutcome::AssertionFailure
    );
    assert_eq!(
        classify_csharp_exception(Some("Shouldly.ShouldAssertException"), false),
        RawProbeOutcome::AssertionFailure
    );
    for guard in [
        "System.NullReferenceException",
        "System.ArgumentNullException",
        "System.ArgumentOutOfRangeException",
        "System.IndexOutOfRangeException",
    ] {
        assert_eq!(
            classify_csharp_exception(Some(guard), false),
            RawProbeOutcome::GuardedDownstreamException
        );
    }
    assert_eq!(
        classify_csharp_exception(Some("System.InvalidOperationException"), false),
        RawProbeOutcome::OtherCrash
    );
    assert_eq!(
        classify_csharp_exception(Some("Xunit.Sdk.TrueException"), true),
        RawProbeOutcome::TimedOut
    );
    assert_eq!(
        classify_raw_outcome(
            SiteRole::DefensiveGuard,
            RawProbeOutcome::GuardedDownstreamException
        ),
        CellOutcome::AssertKill {
            via_guard_fallthrough: true
        }
    );
    assert_eq!(
        classify_raw_outcome(
            SiteRole::Standard,
            RawProbeOutcome::GuardedDownstreamException
        ),
        CellOutcome::CrashOrTimeout
    );
}

#[test]
fn canary_state_machine_triggers_on_non_pass_and_every_eight_survivors() {
    assert!(canary_required(RawProbeOutcome::AssertionFailure, 0));
    assert!(canary_required(RawProbeOutcome::OtherCrash, 0));
    assert!(canary_required(RawProbeOutcome::TimedOut, 0));
    assert!(!canary_required(RawProbeOutcome::Passed, 1));
    assert!(!canary_required(RawProbeOutcome::Passed, 7));
    assert!(canary_required(RawProbeOutcome::Passed, 8));
    assert_eq!(classify_canary_result(true), CanaryOutcome::Clean);
    assert_eq!(classify_canary_result(false), CanaryOutcome::Poisoned);
    let diag = canary_diagnostic("Tests.PoisonTest", 3);
    assert!(diag.contains("canary_poison_respawn"));
    assert!(diag.contains("Tests.PoisonTest"));
    assert!(diag.contains("worker=3"));
}

#[test]
fn ts_exception_mapping_attributes_assertions_type_errors_and_crashes() {
    assert_eq!(map_ts_exception(None, false), RawProbeOutcome::Passed);
    assert_eq!(
        map_ts_exception(Some("AssertionError"), false),
        RawProbeOutcome::AssertionFailure
    );
    assert_eq!(
        map_ts_exception(Some("JestAssertionError"), false),
        RawProbeOutcome::AssertionFailure
    );
    assert_eq!(
        map_ts_exception(Some("TypeError"), false),
        RawProbeOutcome::GuardedDownstreamException
    );
    assert_eq!(
        map_ts_exception(Some("RangeError"), false),
        RawProbeOutcome::OtherCrash
    );
    assert_eq!(map_ts_exception(Some("TypeError"), true), RawProbeOutcome::TimedOut);
    assert_eq!(
        classify_raw_outcome(
            SiteRole::DefensiveGuard,
            map_ts_exception(Some("TypeError"), false)
        ),
        CellOutcome::AssertKill {
            via_guard_fallthrough: true
        }
    );
    assert_eq!(
        classify_raw_outcome(
            SiteRole::Standard,
            map_ts_exception(Some("TypeError"), false)
        ),
        CellOutcome::CrashOrTimeout
    );
}

#[test]
fn csharp_gate_detects_canary_poison_respawns_and_restores_files() {
    let root = temp_dir("cs_canary");
    let csproj = r#"<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net11.0</TargetFramework>
    <Nullable>disable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
    <AssemblyName>App</AssemblyName>
  </PropertyGroup>
</Project>
"#;
    let prod = "namespace Demo;
public static class Poison { public static bool Flag; }
public static class Calc {
    public static int Compute(int x) { return x * 2; }
}
";
    let tests = r#"using System;
using Demo;
namespace Xunit.Sdk { public class XunitException : Exception { public XunitException(string m) : base(m) {} } }
public static class Tests {
    public static void PoisonTest() {
        if (__TaSchemata.ActiveMutantId == 1) { Poison.Flag = true; }
        int r = Calc.Compute(3);
        if (Poison.Flag) throw new Xunit.Sdk.XunitException("poisoned");
        if (r != 6) throw new Xunit.Sdk.XunitException("killed");
        __TaSchemata.RecordProdHit();
        __TaSchemata.RecordAssertHit();
    }
}
public static class Program {
    public static int Main(string[] args) {
        if (Environment.GetEnvironmentVariable("TA_WARM_WORKER") == "1") {
            return TaWarmHost.RunInteractive(typeof(Program).Assembly);
        }
        return 1;
    }
}
"#;
    fs::write(root.join("App.csproj"), csproj).unwrap();
    fs::write(root.join("Prod.cs"), prod).unwrap();
    fs::write(root.join("Tests.cs"), tests).unwrap();

    let plan = LanguageGatePlan {
        language: "csharp".to_string(),
        sites: vec![site(
            1,
            "Prod.cs",
            "x * 2",
            "x * 3",
            "Calc.Compute",
            SiteRole::Standard,
            prod,
        )],
        trace_test_files: vec!["Tests.cs".to_string()],
        stage_a_test_files: Vec::new(),
        stage_b_test_files: Vec::new(),
        delta_s_files: Vec::new(),
        delta_test_ids: vec!["Tests.PoisonTest".to_string()],
        cone: ConeCompleteness::Complete,
        gate_budget_ms: 30_000,
    };
    let output = run_csharp_gate(&root, &plan).expect("csharp gate");
    assert_eq!(output.site_results.len(), 1);
    assert!(
        matches!(
            &output.site_results[0].verdict,
            DiffSiteVerdict::Killed { killer_test, .. } if killer_test == "Tests.PoisonTest"
        ),
        "unexpected verdict: {:?} diagnostics={:?}",
        output.site_results[0].verdict,
        output.diagnostics
    );
    assert!(
        output
            .diagnostics
            .iter()
            .any(|d| d.contains("canary_poison_respawn")),
        "expected canary poison diagnostic, got {:?}",
        output.diagnostics
    );
    assert_eq!(output.test_traces.len(), 1);
    let trace = &output.test_traces[0];
    assert!(trace.passed);
    assert_eq!(trace.assertions_executed, 1);
    assert!(trace.prod_frames_hit >= 1);
    assert!(trace.reached_site_ids.contains(&1));
    assert_eq!(
        classify_delta_test(false, Some(trace)),
        DeltaTestVerdict::Ok
    );
    assert_eq!(fs::read_to_string(root.join("Prod.cs")).unwrap(), prod);
    assert!(!root.join("TaSchemata.g.cs").exists());
    assert!(!root.join("TaWarmHost.g.cs").exists());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn ts_gate_proves_killed_survived_guard_fallthrough_and_silent_early_return() {
    let root = temp_dir("ts_gate");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::write(root.join("package.json"), r#"{"type":"module"}"#).unwrap();

    let killed_src = "export function f(x: number): number {
  return x * 2;
}
";
    let survive_src = "export function f(x) {
  return x * 2;
}
";
    let guard_src = "export function g(x) {
  return x + 1;
}
";
    let silent_src = "export function f(x) {
  return x * 2;
}
";
    fs::write(root.join("src/killed.ts"), killed_src).unwrap();
    fs::write(root.join("src/survive.mjs"), survive_src).unwrap();
    fs::write(root.join("src/guard.mjs"), guard_src).unwrap();
    fs::write(root.join("src/silent.mjs"), silent_src).unwrap();

    let tests_src = r#"import assert from 'node:assert/strict';
import { f as killedF } from '../src/killed.ts';
import { f as surviveF } from '../src/survive.mjs';
import { g as guardG } from '../src/guard.mjs';
import { f as silentF } from '../src/silent.mjs';

export function killedTest() {
  assert.equal(killedF(3), 6);
}

export function surviveTest() {
  assert.ok(surviveF(2) > 0);
}

export function guardTest() {
  assert.equal(guardG(1), 2);
}

export function silentTest() {
  if (true) return;
  assert.equal(silentF(1), 2);
}
"#;
    fs::write(root.join("tests/gate.test.mjs"), tests_src).unwrap();

    let site_defs = vec![
        site(
            1,
            "src/killed.ts",
            "x * 2",
            "x * 3",
            "f",
            SiteRole::Standard,
            killed_src,
        ),
        site(
            2,
            "src/survive.mjs",
            "x * 2",
            "x * 3",
            "f",
            SiteRole::Standard,
            survive_src,
        ),
        site(
            3,
            "src/guard.mjs",
            "x + 1",
            "x.nope()",
            "g",
            SiteRole::DefensiveGuard,
            guard_src,
        ),
    ];
    let plan = LanguageGatePlan {
        language: "ts".to_string(),
        sites: site_defs,
        trace_test_files: vec!["tests/gate.test.mjs".to_string()],
        stage_a_test_files: Vec::new(),
        stage_b_test_files: Vec::new(),
        delta_s_files: Vec::new(),
        delta_test_ids: vec![
            "tests/gate.test.mjs::killedTest".to_string(),
            "tests/gate.test.mjs::surviveTest".to_string(),
            "tests/gate.test.mjs::guardTest".to_string(),
            "tests/gate.test.mjs::silentTest".to_string(),
        ],
        cone: ConeCompleteness::Complete,
        gate_budget_ms: 30_000,
    };
    let output = run_ts_gate(&root, &plan).expect("ts gate");
    assert_eq!(output.site_results.len(), 3);

    assert!(
        matches!(
            &output.site_results[0].verdict,
            DiffSiteVerdict::Killed { killer_test, .. } if killer_test == "tests/gate.test.mjs::killedTest"
        ),
        "site1 verdict: {:?} diagnostics={:?}",
        output.site_results[0].verdict,
        output.diagnostics
    );
    assert_eq!(
        output.site_results[1].verdict,
        DiffSiteVerdict::PseudoTestedSurvived {
            reached_count: 1,
            probes_run: 1
        }
    );
    assert!(
        matches!(
            &output.site_results[2].verdict,
            DiffSiteVerdict::Killed { killer_test, .. } if killer_test == "tests/gate.test.mjs::guardTest"
        ),
        "site3 verdict: {:?}",
        output.site_results[2].verdict
    );
    let guard_probe = &output.site_results[2].probes[0];
    assert_eq!(
        guard_probe.outcome,
        CellOutcome::AssertKill {
            via_guard_fallthrough: true
        }
    );

    let silent_trace = output
        .test_traces
        .iter()
        .find(|t| t.test_id == "tests/gate.test.mjs::silentTest")
        .expect("silent trace");
    assert_eq!(
        classify_delta_test(false, Some(silent_trace)),
        DeltaTestVerdict::SilentEarlyReturn {
            prod_frames_hit: 0,
            assertions_executed: 0
        }
    );
    let killed_trace = output
        .test_traces
        .iter()
        .find(|t| t.test_id == "tests/gate.test.mjs::killedTest")
        .expect("killed trace");
    assert_eq!(
        classify_delta_test(false, Some(killed_trace)),
        DeltaTestVerdict::Ok
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn choose_test_projects_ranks_unit_assembly_before_ui_and_batches_multiple() {
    let root = temp_dir("cs_multi_proj");
    fs::create_dir_all(root.join("Core")).unwrap();
    fs::create_dir_all(root.join("SharedTests")).unwrap();
    fs::create_dir_all(root.join("UiTests")).unwrap();
    fs::create_dir_all(root.join("LinkedTests")).unwrap();

    fs::write(
        root.join("Core/Core.csproj"),
        "<Project Sdk=\"Microsoft.NET.Sdk\"></Project>",
    )
    .unwrap();
    fs::write(
        root.join("Core/Scale.cs"),
        "public static class Scale { public static int F(int x) => x * 2; }\n",
    )
    .unwrap();
    fs::write(
        root.join("SharedTests/Shared.Tests.csproj"),
        "<Project Sdk=\"Microsoft.NET.Sdk\"><ItemGroup><ProjectReference Include=\"..\\Core\\Core.csproj\" /><Compile Include=\"..\\LinkedTests\\**\\*.cs\" /></ItemGroup><ItemGroup><PackageReference Include=\"xunit.v3\" /><PackageReference Include=\"Avalonia.Headless\" /></ItemGroup></Project>",
    )
    .unwrap();
    fs::write(
        root.join("UiTests/Port.Tests.csproj"),
        "<Project Sdk=\"Microsoft.NET.Sdk\"><ItemGroup><ProjectReference Include=\"..\\Core\\Core.csproj\" /><PackageReference Include=\"Avalonia.Headless.XUnit\" /></ItemGroup></Project>",
    )
    .unwrap();
    fs::write(root.join("LinkedTests/ScaleTests.cs"), "public class ScaleTests {}").unwrap();
    for i in 1..=5 {
        fs::write(
            root.join(format!("UiTests/PreviewTests{i}.cs")),
            format!("public class PreviewTests{i} {{}}"),
        )
        .unwrap();
    }

    let projects = vec![
        root.join("Core/Core.csproj"),
        root.join("UiTests/Port.Tests.csproj"),
        root.join("SharedTests/Shared.Tests.csproj"),
    ];
    let s = site(
        1,
        "Core/Scale.cs",
        "x * 2",
        "x * 3",
        "Scale.F",
        SiteRole::Standard,
        "public static class Scale { public static int F(int x) => x * 2; }\n",
    );
    let (selected, skipped) = choose_test_projects(
        &projects,
        &root,
        &[
            "LinkedTests/ScaleTests.cs".to_string(),
            "UiTests/PreviewTests1.cs".to_string(),
            "UiTests/PreviewTests2.cs".to_string(),
            "UiTests/PreviewTests3.cs".to_string(),
            "UiTests/PreviewTests4.cs".to_string(),
            "UiTests/PreviewTests5.cs".to_string(),
        ],
        &[s],
        3,
    );
    assert!(skipped.is_empty());
    assert_eq!(selected.len(), 2);
    assert_eq!(
        selected[0].file_name().unwrap().to_str().unwrap(),
        "Shared.Tests.csproj"
    );
    assert_eq!(
        selected[1].file_name().unwrap().to_str().unwrap(),
        "Port.Tests.csproj"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn ts_gate_resolves_tsconfig_path_aliases_extensionless_ts_and_css_stubs() {
    let root = temp_dir("ts_aliases");
    fs::create_dir_all(root.join("src/utils")).unwrap();
    fs::create_dir_all(root.join("tests")).unwrap();
    fs::write(root.join("package.json"), r#"{"type":"module"}"#).unwrap();
    fs::write(
        root.join("tsconfig.json"),
        r#"{
  // Comment and alias mapping
  "compilerOptions": {
    "baseUrl": ".",
    "paths": {
      "@/*": ["src/*"],
    }
  }
}"#,
    )
    .unwrap();
    let calc_src = "import './styles.css';\nexport function double(x: number): number {\n  return x * 2;\n}\n";
    fs::write(root.join("src/utils/styles.css"), ".box { color: red; }\n").unwrap();
    fs::write(root.join("src/utils/calc.ts"), calc_src).unwrap();
    fs::write(
        root.join("tests/calc.test.ts"),
        "import assert from 'node:assert/strict';\nimport { double } from '@/utils/calc';\nexport function aliasTest() {\n  assert.equal(double(4), 8);\n}\n",
    )
    .unwrap();

    let plan = LanguageGatePlan {
        language: "typescript".to_string(),
        sites: vec![site(
            1,
            "src/utils/calc.ts",
            "x * 2",
            "x * 3",
            "double",
            SiteRole::Standard,
            calc_src,
        )],
        trace_test_files: vec!["tests/calc.test.ts".to_string()],
        stage_a_test_files: vec!["tests/calc.test.ts".to_string()],
        stage_b_test_files: Vec::new(),
        delta_s_files: vec!["src/utils/calc.ts".to_string()],
        delta_test_ids: vec!["tests/calc.test.ts::aliasTest".to_string()],
        cone: ConeCompleteness::Complete,
        gate_budget_ms: 30_000,
    };
    let output = run_ts_gate(&root, &plan).expect("ts alias gate");
    assert_eq!(output.site_results.len(), 1);
    assert!(
        matches!(
            &output.site_results[0].verdict,
            DiffSiteVerdict::Killed { killer_test, .. } if killer_test == "tests/calc.test.ts::aliasTest"
        ),
        "verdict={:?} diags={:?}",
        output.site_results[0].verdict,
        output.diagnostics
    );
    let _ = fs::remove_dir_all(&root);
}
