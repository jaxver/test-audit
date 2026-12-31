import json
import sys
from pathlib import Path

ML = Path(__file__).resolve().parent.parent / "ml"
sys.path.insert(0, str(ML))
sys.path.insert(0, str(ML / "mining"))

import csharp_mutator as cm  # noqa: E402
import rust_mutator as rm  # noqa: E402
import rust_schemata as rs  # noqa: E402
import schemata_batch as sb  # noqa: E402


class _FakeProc:
    def __init__(self, rc, out="", err=""):
        self.returncode = rc
        self.stdout = out
        self.stderr = err


def test_csharp_group_builds_once_and_fail_fast(tmp_path, monkeypatch):
    work = tmp_path / "repo"
    (work / "App").mkdir(parents=True)
    (work / "App" / "Calc.cs").write_text("class Calc {\n  int F() {\n    return 1;\n  }\n}\n", encoding="utf-8")
    proj = work / "App" / "App.csproj"
    proj.write_text("<Project/>", encoding="utf-8")
    build_calls = {"n": 0}

    recs = [
        {"language": "csharp", "file_path": "tests/CalcTests.cs", "test_id": "App.CalcTests::test_weak_a",
         "test_selector": "App.CalcTests.test_weak_a", "sut_file_path": "App/Calc.cs", "sut_line_span": [2, 3], "span": [1, 3]},
        {"language": "csharp", "file_path": "tests/CalcTests.cs", "test_id": "App.CalcTests::test_weak_b",
         "test_selector": "App.CalcTests.test_weak_b", "sut_file_path": "App/Calc.cs", "sut_line_span": [2, 3], "span": [4, 6]},
        {"language": "csharp", "file_path": "tests/CalcTests.cs", "test_id": "App.CalcTests::test_strong",
         "test_selector": "App.CalcTests.test_strong", "sut_file_path": "App/Calc.cs", "sut_line_span": [2, 3], "span": [7, 9]},
    ]

    def fake_mutants(src, span):
        return [
            {"line": 2, "op": "return-default", "before": "return 1;", "after": "return 0;", "is_vb": True},
            {"line": 3, "op": "return-default", "before": "return 2;", "after": "return 0;", "is_vb": True},
        ]

    def fake_schemata(src, mutants):
        entries = [dict(m, slot=i + 1) for i, m in enumerate(mutants)]
        return src + "\n// schemata\n", entries

    def fake_run(args, cwd=None, timeout_sec=60, extra_env=None):
        if "build" in args:
            build_calls["n"] += 1
            return _FakeProc(0)
        env = extra_env or {}
        mid = env.get(cm.MUTANT_ENV_VAR)
        if mid == "-1":
            Path(env[cm.COV_FILE_ENV_VAR]).write_text("2\n3\n", encoding="utf-8")
            return _FakeProc(0, "Passed!")
        flt = args[args.index("--filter") + 1]
        if "strong" in flt:
            return _FakeProc(1, "Assert.Equal() Failure")
        return _FakeProc(0, "Passed!")

    monkeypatch.setattr(cm, "_find_project_for_test", lambda w, rel: proj)
    monkeypatch.setattr(cm, "pick_linux_tfm", lambda p: None)
    monkeypatch.setattr(cm, "_select_cs_sut_span", lambda rec: ([2, 3], None))
    monkeypatch.setattr(cm, "generate_cs_mutants", fake_mutants)
    monkeypatch.setattr(cm, "generate_cs_schemata", fake_schemata)
    monkeypatch.setattr(cm, "MSBUILD_FAST_FLAGS", [])
    monkeypatch.setattr(cm, "_run_dotnet", fake_run)
    monkeypatch.setattr(cm, "_dotnet_test_passed", lambda out, rc: rc == 0)
    monkeypatch.setattr(cm, "classify_dotnet_outcome", lambda rc, out, test_file="", test_span=None: "A" if "Assert" in out else ("S" if rc == 0 else "C"))

    res = sb.group_verify_csharp(recs, work, timeout_sec=30, max_mutants=5, fail_fast=True)
    assert build_calls["n"] == 1
    weak_a = res[("tests/CalcTests.cs", "App.CalcTests::test_weak_a")]
    weak_b = res[("tests/CalcTests.cs", "App.CalcTests::test_weak_b")]
    strong = res[("tests/CalcTests.cs", "App.CalcTests::test_strong")]
    assert weak_a["label"] == "DEFECT", weak_a
    assert weak_a["stats"]["S"] >= 2 and weak_a["stats"]["A"] == 0
    assert weak_b["label"] == "DEFECT", weak_b
    assert strong["label"] == "OK", strong
    assert strong["reason"] == "FAST_ASSERT_KILL"
    assert strong["stats"]["early_exit"] is True
    assert strong["stats"]["mutants_run"] == 1


def test_rust_group_compiles_once_and_fail_fast(tmp_path, monkeypatch):
    work = tmp_path / "repo"
    (work / "src").mkdir(parents=True)
    (work / "src" / "lib.rs").write_text("pub fn f() -> i32 { 1 }\n", encoding="utf-8")
    compile_calls = {"n": 0}

    def mutant(i):
        return {"file": "src/lib.rs", "span": {"start": {"line": 1}}, "genre": "FnValue", "replacement": str(i)}

    mutants_a = [mutant(1), mutant(2)]

    recs = [
        {"language": "rust", "file_path": "tests/calc.rs", "test_id": "t::weak_a", "test_selector": "t::weak_a",
         "sut_file_path": "src/lib.rs", "sut_line_span": [1, 1], "span": [1, 2]},
        {"language": "rust", "file_path": "tests/calc.rs", "test_id": "t::weak_b", "test_selector": "t::weak_b",
         "sut_file_path": "src/lib.rs", "sut_line_span": [1, 1], "span": [3, 4]},
        {"language": "rust", "file_path": "tests/calc.rs", "test_id": "t::strong", "test_selector": "t::strong",
         "sut_file_path": "src/lib.rs", "sut_line_span": [1, 1], "span": [5, 6]},
    ]

    monkeypatch.setattr(rm, "has_cargo_subcommand", lambda name: True)
    monkeypatch.setattr(rm, "collect_llvm_cov_lines", lambda *a, **k: {"src/lib.rs": {1}})
    monkeypatch.setattr(rm, "build_cargo_mutants_cmd", lambda *a, **k: ["cargo", "mutants"])
    monkeypatch.setattr(sb, "_run_cmd", lambda cmd, cwd, timeout: _FakeProc(0, json.dumps(mutants_a)))
    monkeypatch.setattr(rs, "detect_crate_root", lambda w, sut: (w, "src/lib.rs"))
    monkeypatch.setattr(rs, "crate_package_name", lambda p: None)

    def fake_compile(w, sut_file, mutants, test_selector, timeout_sec, build_jobs):
        compile_calls["n"] += 1
        arms = [rs.ArmRange(slot=i + 1, start_line=1, end_line=1, mutant=m) for i, m in enumerate(mutants)]
        return True, arms, ["bin"]

    def fake_slots(w, executables, arms, test_selector, timeout_sec, build_jobs, test_file, test_span):
        if "strong" in test_selector:
            out = [rs.SchemataOutcome(arms[0].mutant, "CaughtMutant", "A", 0.0)]
            if len(arms) > 1:
                out.append(rs.SchemataOutcome(arms[1].mutant, "MissedMutant", None, 0.0))
            return out
        return [rs.SchemataOutcome(a.mutant, "MissedMutant", None, 0.0) for a in arms]

    monkeypatch.setattr(sb, "_rust_compile", fake_compile)
    monkeypatch.setattr(sb, "_rust_run_slots", fake_slots)

    res = sb.group_verify_rust(recs, work, timeout_sec=30, max_mutants=5, fail_fast=True)
    assert compile_calls["n"] == 1
    weak_a = res[("tests/calc.rs", "t::weak_a")]
    weak_b = res[("tests/calc.rs", "t::weak_b")]
    strong = res[("tests/calc.rs", "t::strong")]
    assert weak_a["label"] == "DEFECT", weak_a
    assert weak_a["stats"]["S"] >= 2 and weak_a["stats"]["A"] == 0
    assert weak_b["label"] == "DEFECT", weak_b
    assert strong["label"] == "OK", strong
    assert strong["reason"] == "FAST_ASSERT_KILL"
    assert strong["stats"]["early_exit"] is True
    assert strong["stats"]["mutants_run"] == 1


def test_rank_key_block_above_audit():
    import verify_top_k as vtk

    block = {"file_path": "a.py", "test_id": "t1", "defect_probability": 0.1, "tier": "block"}
    audit = {"file_path": "a.py", "test_id": "t2", "defect_probability": 0.9, "tier": "audit"}
    ok = {"file_path": "a.py", "test_id": "t3", "defect_probability": 0.99, "tier": "ok"}
    plain = {"file_path": "a.py", "test_id": "t4", "defect_probability": 0.5}
    ranked = sorted([audit, ok, block, plain], key=lambda r: vtk._rank_key(r, {}), reverse=True)
    assert [r.get("tier") for r in ranked] == ["block", "audit", "ok", None]
    scores = {("a.py", "s1"): (0.1, "block"), ("a.py", "s2"): (0.9, "audit")}
    r1 = {"file_path": "a.py", "test_id": "s1", "test_selector": "s1"}
    r2 = {"file_path": "a.py", "test_id": "s2", "test_selector": "s2"}
    assert sorted([r2, r1], key=lambda r: vtk._rank_key(r, scores), reverse=True)[0] is r1
